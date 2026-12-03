"""How heavy-tailed are our TD errors?  Decides proportional vs rank-based prioritization for PER.

For each checkpoint: play N steps over the training levels with the training environment (same reward incl. the
+500 stage bonus, same stall kill, one level per episode, Shayan's step-balanced level choice), epsilon-greedy with
the epsilon the agent had at that point of training, and the same terminal rule as ml_train.py. Store everything in
a replay buffer large enough to keep it all, then compute delta for every stored transition with plr.py's
episode_td_errors: the agent's own Double DQN target, clipped to the HL-Gauss support, minus the online estimate.

Approximation: checkpoints hold only the online network, so the target network = the online network here (during
training the target lags the online network by at most sync_every = 2000 updates).

Reports per checkpoint:
  * |delta| quantiles, overall and by transition kind (stage clear = reward >= 400, terminal = other done, other)
  * the share of sampling probability held by the top 0.1% / 1% / 10% of transitions under
      proportional  P ~ (|delta| + eps)^alpha,   alpha = 0.6 (paper, Table 3)
      rank-based    P ~ (1 / rank)^alpha,        alpha = 0.7 (paper, Table 3)
    and the ratio max P / median P (proportional)
  * the effective sample size 1 / sum(P^2), as a fraction of N

Usage (from the repo root, on a GPU node):
    python per_delta_stats.py results_multilevel_plr/gen_hl_plr_b0.1_r0.1_seed1/step_0100000.pt \\
        results_multilevel_plr/gen_hl_plr_b0.1_r0.1_seed1/step_0500000.pt \\
        results_multilevel_plr/gen_hl_plr_b0.1_r0.1_seed1/final.pt --steps 30000 --csv per_delta_stats.csv
"""
import argparse
import csv
import re
import time
from pathlib import Path

import numpy as np

QUANTILES = (0.5, 0.9, 0.99, 0.999, 1.0)
TOP_SHARES = (0.001, 0.01, 0.1)


def checkpoint_epsilon(path: Path, agent) -> tuple[int | None, float]:
    """Epsilon the agent had when the checkpoint was saved: step from step_XXXXXXX.pt, or total_steps from the run's
    config.yaml for final.pt; eps_end if neither is known."""
    m = re.fullmatch(r"step_(\d+)\.pt", path.name)
    step = int(m.group(1)) if m else None
    if step is None and (path.parent / "config.yaml").exists():
        import yaml
        step = int(yaml.safe_load(open(path.parent / "config.yaml"))["training"]["total_steps"])
    return step, (agent.epsilon(step) if step is not None else agent.cfg.eps_end)


def load(path: Path, capacity: int, device: str):
    import torch
    from agent import load_agent
    from ddqn import AgentConfig
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = AgentConfig(**dict(saved["agent_cfg"], device=device, buffer_capacity=capacity))
    agent, actions = load_agent(path, cfg=cfg, device=device)        # target network synced to online
    agent.net.eval()
    return agent, actions


def collect(agent, actions, levels, steps: int, eps: float):
    """Fill the agent's buffer with `steps` transitions, exactly as ml_train.py stores them."""
    from mario_env import current_life
    from ml_train import LevelSampler
    env = LevelSampler(levels, "step_balanced", actions)
    obs, _ = env.reset()
    state, prev_action = np.asarray(obs), 0
    for _ in range(steps):
        if np.random.rand() < eps:
            action = int(np.random.randint(len(actions)))
        else:
            action = agent.select_action(state, prev_action, step=0, exploit_only=True)
        life_before = current_life(env)
        obs, reward, terminated, truncated, info = env.step(action)
        next_state = np.asarray(obs)
        life_after = current_life(env)
        life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        agent.store(state, prev_action, action, reward, next_state, terminated or life_lost)
        state, prev_action = next_state, action
        if terminated or truncated:
            obs, _ = env.reset()
            state, prev_action = np.asarray(obs), 0
    env.close()


def top_share(p: np.ndarray, frac: float) -> float:
    k = max(1, int(round(frac * len(p))))
    return float(np.sort(p)[::-1][:k].sum() / p.sum())


def analyse(name: str, delta: np.ndarray, reward: np.ndarray, done: np.ndarray, eps_prio: float = 1e-6) -> list[dict]:
    a = np.abs(delta)
    kinds = {"all": np.ones(len(a), bool), "stage_clear": reward >= 400,
             "terminal": (done > 0) & (reward < 400), "other": (done == 0) & (reward < 400)}
    rows = []
    for kind, mask in kinds.items():
        if mask.any():
            q = np.quantile(a[mask], QUANTILES)
            rows.append(dict(checkpoint=name, kind=kind, n=int(mask.sum()),
                             **{f"q{int(x * 1000) / 10:g}": round(float(v), 3) for x, v in zip(QUANTILES, q)}))
    n = len(a)
    prop = (a + eps_prio) ** 0.6
    prop /= prop.sum()
    rank = np.empty(n)
    rank[np.argsort(-a, kind="stable")] = np.arange(1, n + 1)
    rnk = (1.0 / rank) ** 0.7
    rnk /= rnk.sum()
    for label, p in (("proportional_a0.6", prop), ("rank_a0.7", rnk)):
        row = dict(checkpoint=name, kind=label, n=n, ess_frac=round(float(1.0 / (p ** 2).sum() / n), 4),
                   max_over_median=round(float(p.max() / np.median(p)), 1))
        row.update({f"top{f * 100:g}%": round(top_share(p, f), 4) for f in TOP_SHARES})
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--steps", type=int, default=30_000, help="transitions collected per checkpoint")
    parser.add_argument("--levels", default="train", help="ml_eval.py --levels syntax; default: the 15 train levels")
    parser.add_argument("--eps", type=float, help="override epsilon (default: the checkpoint's training epsilon)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", help="also write all rows to this CSV")
    args = parser.parse_args()

    from mario_env import DEVICE, seed_everything
    from ml_eval import resolve_levels
    from plr import episode_td_errors
    levels = resolve_levels(args.levels)
    all_rows = []
    for path in args.checkpoints:
        seed_everything(args.seed)
        t0 = time.time()
        agent, actions = load(path, capacity=args.steps + 16, device=DEVICE)
        step, eps = checkpoint_epsilon(path, agent)
        eps = args.eps if args.eps is not None else eps
        collect(agent, actions, levels, args.steps, eps)
        slots = np.arange(len(agent.buffer))
        delta, done = episode_td_errors(agent, slots)
        reward = agent.buffer.records["scalars"][slots, 0].astype(np.float64)
        name = f"{path.parent.name}/{path.name}"
        rows = analyse(name, delta, reward, done)
        all_rows += rows
        print(f"\n== {name}  (training step {step}, epsilon {eps:.3f}, {len(slots)} transitions, "
              f"{time.time() - t0:.0f} s)")
        print(f"{'|delta|':<12}{'n':>7}" + "".join(f"{'q' + format(x * 100, 'g'):>10}" for x in QUANTILES))
        for r in rows[:-2]:
            print(f"{r['kind']:<12}{r['n']:>7}" + "".join(f"{r[k]:>10}" for k in r if k.startswith("q")))
        print(f"{'priority':<20}" + "".join(f"{'top ' + format(f * 100, 'g') + '%':>10}" for f in TOP_SHARES)
              + f"{'max/med':>10}{'ESS/N':>9}")
        for r in rows[-2:]:
            print(f"{r['kind']:<20}" + "".join(f"{r['top' + format(f * 100, 'g') + '%']:>10}" for f in TOP_SHARES)
                  + f"{r['max_over_median']:>10}{r['ess_frac']:>9}")
    if args.csv:
        fields = list(dict.fromkeys(k for r in all_rows for k in r))
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
