"""Train the DDQN agent on Super Mario Bros.

All hyperparameters live in config.yaml — edit that file, not this one.

Run:  python train.py                    # uses config.yaml
      python train.py my_experiment.yaml # uses a custom config
Then: python verify.py submission/final.pt
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

from agent import ACTIONS, GreedyPolicy, load_agent, save_policy
from config import load_config
from ddqn import DDQNAgent
from mario_env import current_life, make_env, play_game, seed_everything


class EpsilonPolicy(GreedyPolicy):
    """Greedy policy with a small exploration rate. The emulator and the greedy policy are both deterministic,
    so repeated greedy games are identical; a little epsilon makes extra eval games informative."""

    def __init__(self, agent, actions, eps):
        super().__init__(agent, actions)
        self.eps = eps

    def act(self, obs):
        if np.random.rand() < self.eps:
            self.prev_action = int(np.random.randint(self.agent.action_dim))
        else:
            self.prev_action = self.agent.select_action(obs, self.prev_action, step=0, exploit_only=True)
        return self.prev_action


class MultiStartEnv:
    """One env per start stage; each reset() continues in a randomly chosen one.

    Used with training.start_stages (a list). With one_stage=True and a single start, the agent would only
    ever see that one stage and forget the rest; rotating starts keeps every listed stage in the buffer.
    Envs are built once (each stores its start savestate) and swapped on reset, so switching is free."""

    def __init__(self, stages, one_stage, actions):
        self.stages = list(stages)
        self.envs = [make_env(start=s, one_stage=one_stage, actions=actions) for s in self.stages]
        self.current = self.envs[0]

    def reset(self):
        self.current = self.envs[np.random.randint(len(self.envs))]
        return self.current.reset()

    def step(self, action):
        return self.current.step(action)

    @property
    def unwrapped(self):          # lets current_life() / get_emulator() reach the active emulator
        return self.current.unwrapped

    def close(self):
        for e in self.envs:
            e.close()


def make_train_env(t, actions):
    """training.start_stages (list) → MultiStartEnv; otherwise the original single-start env."""
    stages = t.get("start_stages")
    if stages:
        return MultiStartEnv(stages, t["one_stage"], actions)
    return make_env(start=t["start_stage"], one_stage=t["one_stage"], actions=actions)


def evaluate(agent, actions, n_games, eval_eps):
    """Game 1 is fully greedy (identical to verify.py). Games 2..n use epsilon-greedy with eval_eps."""
    with torch.no_grad():
        greedy = play_game(GreedyPolicy(agent, actions), actions)
        noisy = [play_game(EpsilonPolicy(agent, actions, eval_eps), actions) for _ in range(max(0, n_games - 1))]
    games = [greedy] + noisy
    stages = np.array([g["stages_cleared"] for g in games], dtype=float)
    max_x = np.array([g["max_x"] for g in games], dtype=float)
    return {
        "stages_cleared": greedy["stages_cleared"],
        "last_stage": greedy["last_stage"],
        "max_x": greedy["max_x"],
        "game_steps": greedy["steps"],
        "eval_stages_mean": float(stages.mean()),
        "eval_stages_std": float(stages.std()),
        "eval_stages_max": float(stages.max()),
        "eval_max_x_mean": float(max_x.mean()),
    }


def distill_hl_gauss(agent, teacher, actions, t):
    """Warm-start the HL-Gauss agent from a regression teacher (pretrained.pt).

    Loading pretrained.pt into the HL-Gauss net leaves the output layer random, so every action starts at the
    middle of the bin range (~295) and the pretrained policy is lost. To make the comparison with the baseline fair,
    fit the HL-Gauss net to the teacher's Q-values (all actions) on states the teacher visits, using the HL-Gauss
    loss itself. These env steps are not counted in total_steps and the rewards are not used."""
    from hl_gauss import compute_hl_gauss_loss

    n_collect = int(t.get("distill_collect", 5000))
    n_updates = int(t.get("distill_updates", 3000))
    batch_size = int(t.get("distill_batch_size", 64))
    collect_eps = 0.1
    dev, hl = agent.cfg.device, agent.hl_config
    t0 = time.time()

    # 1. States visited by the teacher (epsilon-greedy for some diversity)
    env = make_train_env(t, actions)
    obs, _ = env.reset()
    prev = 0
    states = np.empty((n_collect, 4, 64, 84), np.uint8)
    prevs = np.empty(n_collect, np.int64)
    for i in range(n_collect):
        s = np.asarray(obs)
        states[i], prevs[i] = s, prev
        if np.random.rand() < collect_eps:
            a = int(np.random.randint(agent.action_dim))
        else:
            a = teacher.select_action(s, prev, step=0, exploit_only=True)
        obs, _, terminated, truncated, _ = env.step(a)
        prev = a
        if terminated or truncated:
            obs, _ = env.reset()
            prev = 0
    env.close()

    S = torch.as_tensor(states, device=dev)
    P = torch.as_tensor(prevs, device=dev)
    with torch.no_grad():
        teacher_q = torch.cat([teacher.net(S[i:i + 256], P[i:i + 256], model="online")
                               for i in range(0, n_collect, 256)])

    # 2. Fit the HL-Gauss distribution of every action to the teacher's Q-value
    opt = torch.optim.Adam(agent.net.online.parameters(), lr=agent.cfg.lr)
    for u in range(1, n_updates + 1):
        idx = torch.randint(n_collect, (batch_size,), device=dev)
        logits = agent.net.forward_logits(S[idx], P[idx], model="online")          # (B, A, bins)
        loss = compute_hl_gauss_loss(logits.reshape(-1, hl.num_bins), teacher_q[idx].reshape(-1), hl)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.net.online.parameters(), agent.cfg.grad_clip)
        opt.step()
    agent.sync_target()

    # 3. How close is the student to the teacher?
    with torch.no_grad():
        student_q = torch.cat([agent.net(S[i:i + 256], P[i:i + 256], model="online")
                               for i in range(0, n_collect, 256)])
    agree = (student_q.argmax(1) == teacher_q.argmax(1)).float().mean().item()
    mae = (student_q - teacher_q).abs().mean().item()
    print(f"[distill] {n_collect} states, {n_updates} updates, final loss={loss.item():.4f} | "
          f"greedy-action agreement={agree:.1%} | Q MAE={mae:.2f} "
          f"(teacher Q mean={teacher_q.mean().item():.1f}, student={student_q.mean().item():.1f}) "
          f"({time.time() - t0:.0f}s)", flush=True)
    del S, P, teacher_q, student_q


def train_agent(cfg):
    """cfg: SimpleNamespace from load_config() with .agent, .hl_gauss, .training"""
    t = cfg.training
    agent_cfg = cfg.agent
    out_dir = Path(t["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    init = t["init_checkpoint"]
    if init:
        agent, actions = load_agent(init, agent_cfg, device=agent_cfg.device, hl_config=cfg.hl_gauss)
    else:
        agent, actions = DDQNAgent((4, 64, 84), len(ACTIONS), agent_cfg, hl_config=cfg.hl_gauss), ACTIONS

    if init and agent_cfg.use_hl_gauss and int(t.get("distill_updates", 0)) > 0:
        teacher, _ = load_agent(init, device=agent_cfg.device)   # the original regression network
        distill_hl_gauss(agent, teacher, actions, t)
        del teacher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    env = make_train_env(t, actions)
    obs, info = env.reset()
    state, prev_action = np.asarray(obs), 0
    flag_bonus = float(t.get("flag_bonus", 500.0))
    prev_cleared = 0
    print(f"Training flag bonus: {flag_bonus}; device: {agent_cfg.device}", flush=True)

    total_steps = int(t["total_steps"])
    eval_every = int(t["eval_every"])
    snapshot_every = int(t["snapshot_every"])
    eval_games = int(t.get("eval_games", 1))
    eval_eps = float(t.get("eval_epsilon", 0.02))

    # Live progress CSV — one row per eval, flushed immediately so you can tail it.
    # The first 6 columns keep their order so check_progress.sh still works.
    columns = ["step", "stages_cleared", "last_stage", "max_x", "game_steps", "elapsed_min",
               "eval_stages_mean", "eval_stages_std", "eval_stages_max", "eval_max_x_mean",
               "loss", "q_mean", "target_mean", "epsilon", "episodes", "train_return_mean", "steps_per_sec",
               "clip_low_frac", "clip_high_frac", "target_min", "target_max"]
    logs = {c: [] for c in columns}
    csv_file = open(out_dir / "progress.csv", "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(columns)
    csv_file.flush()

    # Running sums of learn() metrics and training-episode returns, reset after each eval
    # clip_*_frac are averaged like loss; target_min/max are the extremes over the whole window.
    metric_sums = {"loss": 0.0, "q_mean": 0.0, "target_mean": 0.0, "clip_low_frac": 0.0, "clip_high_frac": 0.0}
    target_min, target_max = float("inf"), float("-inf")
    n_updates = 0
    episode_return, episode_returns, episodes = 0.0, [], 0

    t_start = time.time()

    # Step-0 eval: the starting policy (after distillation for HL-Gauss)
    e0 = evaluate(agent, actions, eval_games, eval_eps)
    row0 = dict(e0, step=0, elapsed_min=0.0, loss=float("nan"), q_mean=float("nan"), target_mean=float("nan"),
                epsilon=agent.epsilon(0), episodes=0, train_return_mean=float("nan"), steps_per_sec=float("nan"),
                clip_low_frac=float("nan"), clip_high_frac=float("nan"),
                target_min=float("nan"), target_max=float("nan"))
    for c in columns:
        logs[c].append(row0[c])
    csv_writer.writerow([row0[c] for c in columns])
    csv_file.flush()
    print(f"[step       0] greedy: stages={e0['stages_cleared']} last={e0['last_stage']} max_x={e0['max_x']} "
          f"(starting policy)", flush=True)

    t_window = time.time()
    for step in range(1, total_steps + 1):
        action = agent.select_action(state, prev_action, step=step)
        life_before = current_life(env)
        obs, reward, terminated, truncated, info = env.step(action)
        cleared = int(info["stages_cleared"])
        new_clears = cleared - prev_cleared
        if new_clears > 0:
            original_reward = reward
            reward += (flag_bonus - 500.0) * new_clears
            print(f"STAGE CLEARED | step={step} | raw={original_reward:.2f} | adjusted={reward:.2f}", flush=True)
        prev_cleared = cleared
        next_state = np.asarray(obs)
        life_after = current_life(env)
        life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        agent.store(state, prev_action, action, reward, next_state, terminated or life_lost)
        state, prev_action = next_state, action
        episode_return += float(reward)

        if step % agent_cfg.learn_every == 0:
            m = agent.learn()
            if m is not None:
                for k in metric_sums:
                    metric_sums[k] += m[k]
                target_min, target_max = min(target_min, m["target_min"]), max(target_max, m["target_max"])
                n_updates += 1
        if terminated or truncated:
            obs, info = env.reset()
            prev_cleared = 0
            state, prev_action = np.asarray(obs), 0
            episode_returns.append(episode_return)
            episode_return, episodes = 0.0, episodes + 1

        if step % eval_every == 0:
            sps = eval_every / max(1e-9, time.time() - t_window)   # training speed, excludes eval time
            e = evaluate(agent, actions, eval_games, eval_eps)
            row = dict(e,
                       step=step,
                       elapsed_min=round((time.time() - t_start) / 60, 1),
                       **{k: (v / n_updates if n_updates else float("nan")) for k, v in metric_sums.items()},
                       epsilon=agent.epsilon(step),
                       episodes=episodes,
                       train_return_mean=float(np.mean(episode_returns)) if episode_returns else float("nan"),
                       steps_per_sec=round(sps, 1),
                       target_min=target_min if n_updates else float("nan"),
                       target_max=target_max if n_updates else float("nan"))
            for c in columns:
                logs[c].append(row[c])
            csv_writer.writerow([row[c] for c in columns])
            csv_file.flush()
            print(f"[step {step:>7}] greedy: stages={e['stages_cleared']} last={e['last_stage']} "
                  f"max_x={e['max_x']} | {eval_games} games: stages={e['eval_stages_mean']:.2f}"
                  f"±{e['eval_stages_std']:.2f} | loss={row['loss']:.4f} q={row['q_mean']:.2f} "
                  f"tgt={row['target_mean']:.2f} [{row['target_min']:.0f},{row['target_max']:.0f}] "
                  f"clip lo/hi={row['clip_low_frac']:.2%}/{row['clip_high_frac']:.2%} "
                  f"eps={row['epsilon']:.3f} | {sps:.0f} steps/s "
                  f"({row['elapsed_min']:.0f}min)", flush=True)
            metric_sums = dict.fromkeys(metric_sums, 0.0)
            target_min, target_max = float("inf"), float("-inf")
            n_updates, episode_returns = 0, []
            t_window = time.time()
        if step % snapshot_every == 0:
            save_policy(agent, out_dir / f"step_{step:07d}.pt", actions)

    csv_file.close()
    env.close()
    return agent, actions, logs


if __name__ == "__main__":
    import json, shutil

    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    cfg = load_config(config_path)
    seed_everything(int(cfg.training["seed"]))

    out_dir = Path(cfg.training["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save a copy of the config alongside results for reproducibility
    if config_path:
        shutil.copy2(config_path, out_dir / "config.yaml")

    agent, actions, logs = train_agent(cfg)
    save_policy(agent, out_dir / "final.pt", actions)

    # Save learning curves as JSON for easy plotting later
    with open(out_dir / "curves.json", "w") as f:
        json.dump(logs, f, indent=2)

    print("Saved", (out_dir / "final.pt").resolve())
    print("Curves", (out_dir / "curves.json").resolve())
