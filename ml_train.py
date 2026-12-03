"""Multi-level training for the generalization study (Member 2).

Trains one experiment from ml_levels.EXPERIMENTS with one seed, from scratch. It reuses Member 1's implementation
unchanged: ddqn.DDQNAgent (HL-Gauss or SmoothL1 loss), hl_gauss.py, config.load_config and agent.save_policy.
The inner loop (action selection, storing transitions, lost life = terminal, learn cadence) is the same as
train.py. What is new:
  * LevelSampler: every episode is ONE level (one_stage=True). The next level is the one with the fewest training
    steps so far (step_balanced, default) or a uniformly random one (uniform)
  * evaluation on every level separately (ml_eval.LevelEvaluator) instead of a single game from 1-1
  * per-level training statistics
  * PLRLevelSampler (--sampling plr): Prioritized Level Replay (plr.py) on top of LevelSampler, which is unchanged
  * PERAgent (--replay per): prioritized experience replay (per.py) on top of DDQNAgent, which is unchanged.
    PLR and PER are independent switches: any of the 4 combinations runs with the same command

Usage:
    python ml_train.py --experiment s_run --seed 1                 # needs status: final in the hparams file
    python ml_train.py --experiment smoke --seed 1 --smoke         # tiny run to test the pipeline
    python ml_train.py --list                                      # experiments and their levels
    python ml_train.py --experiment gen_hl_plr --seed 1 --tag b0.1_r0.1   # PLR run -> results_multilevel_plr/
    python ml_train.py --experiment gen_hl_per --seed 1                   # PER run -> results_multilevel_per/

Outputs in <out-root>/<experiment>_seed<seed>/ (with --tag: <experiment>_<tag>_seed<seed>/). PLR and PER runs always
carry the name tokens _plr and _per, in that order, added if the experiment's name lacks them:
    config.yaml       the resolved config actually used (hyperparameters + levels); load_config() reads it
    progress.csv      one row per eval: aggregate per-split eval metrics + learning diagnostics
    eval_levels.csv   one row per (eval step, level, game): completed, max_x, steps   -> ml_summarize.py
    level_stats.csv   one row per (eval step, training level): steps, episodes, mean return, clears in the window
    step_XXXXXXX.pt, final.pt   (agent.save_policy format; verify.py and ml_eval.py can load them)
    plr_stats.csv     PLR runs only: one row per scored episode (score, then every level's P_replay, staleness,
                      samples and score). Large (~5 MB per 1M steps), so not tracked in git
    plr_levels.csv    PLR runs only: one row per (eval step, training level), at the steps of level_stats.csv:
                      score, mean score in the window, P_replay, staleness, episodes sampled (total, window)
    per_stats.csv     PER runs only: one row per eval step: beta, priorities (running max, min, quantiles, max),
                      effective sample size / N, IS weights in the window (mean, min)
"""
import argparse
import csv
import re
import sys
import time
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

import ml_levels as L
from ml_eval import EVAL_COLUMNS, LevelEvaluator, resolve_levels

DEFAULT_HPARAMS = Path(__file__).parent / "config" / "multilevel" / "hparams.yaml"


# ---------------------------------------------------------------------------
# Training environment: one env per level, one level per episode
# ---------------------------------------------------------------------------

class LevelSampler:
    """Same interface as train.MultiStartEnv (reset / step / unwrapped / close), but it chooses the next level
    step-balanced by default. Uniform episode sampling would spend most of the budget on levels the agent already
    survives for long; step-balanced gives every level the same number of environment steps."""

    def __init__(self, levels, mode, actions):
        from mario_env import make_env
        if mode not in ("step_balanced", "uniform"):
            raise ValueError(f"unknown level_sampling {mode!r}")
        self.levels, self.mode = list(levels), mode
        self.envs = {lvl: make_env(start=lvl, one_stage=True, actions=actions) for lvl in self.levels}
        self.steps = dict.fromkeys(self.levels, 0)       # cumulative environment steps per level
        self.episodes = dict.fromkeys(self.levels, 0)    # cumulative episodes per level
        self.level, self.current = None, None

    def _choose(self):
        if self.mode == "uniform":
            return self.levels[np.random.randint(len(self.levels))]
        fewest = min(self.steps.values())
        candidates = [lvl for lvl in self.levels if self.steps[lvl] == fewest]
        return candidates[np.random.randint(len(candidates))]

    def reset(self):
        self.level = self._choose()
        self.current = self.envs[self.level]
        self.episodes[self.level] += 1
        return self.current.reset()

    def step(self, action):
        self.steps[self.level] += 1
        return self.current.step(action)

    @property
    def unwrapped(self):          # lets mario_env.current_life() reach the active emulator
        return self.current.unwrapped

    def close(self):
        for env in self.envs.values():
            env.close()


class PLRLevelSampler(LevelSampler):
    """Prioritized Level Replay (plr.py) on top of LevelSampler, which is reused unchanged.

    * An unseen level is chosen by LevelSampler's own step-balanced rule, applied to the unseen levels only.
    * The episode that just ended is scored inside reset(): the training loop calls reset() right after that
      episode's last store() and learn() and before anything else, so the score uses the current networks and the
      next level is chosen with it. The episode cut off by the end of training is never scored.
    * plr_stats.csv: one row per scored episode, then the distribution the next replay draw would use.
    * plr_levels.csv: a snapshot of every level at the steps where ml_train writes level_stats.csv (0, every
      eval_every steps, and the last step). The snapshot of step N is taken when step N is fully processed: at the
      next step() call, or in close() after the last step, so episodes that ended at step N are included."""

    def __init__(self, levels, actions, agent, plr_cfg, out_dir, eval_every, total_steps):
        from plr import LevelPrioritizer
        super().__init__(levels, "step_balanced", actions)      # LevelSampler accepts only its own two modes
        self.mode = "plr"
        self.agent, self.plr_cfg = agent, plr_cfg
        self.prioritizer = LevelPrioritizer(self.levels, plr_cfg["temperature"], plr_cfg["staleness"],
                                            self._choose_unseen)
        self.episode_start = None           # replay-buffer slot of the current episode's first transition
        self.episode_level_steps = 0        # self.steps[level] when the current episode started
        columns = ["episode", "env_step", "level", "length", "score", "score_sec"]
        for prefix in ("p", "stale", "samples", "score"):
            columns += [f"{prefix}_{lvl}" for lvl in self.levels]
        self.stats = CsvLog(Path(out_dir) / "plr_stats.csv", columns)
        self.eval_every, self.total_steps = int(eval_every), int(total_steps)
        self.env_steps = 0                  # equals ml_train's loop step after each step() call
        self.pending_snapshot = None        # step whose snapshot is written once that step is fully processed
        self.window = {lvl: dict(samples=0, scores=[]) for lvl in self.levels}
        self.levels_log = CsvLog(Path(out_dir) / "plr_levels.csv", PLR_LEVELS_COLUMNS)
        self._snapshot(0)

    def _choose_unseen(self, unseen):
        """LevelSampler's unmodified step-balanced rule, run on a view that holds only the unseen levels."""
        view = SimpleNamespace(mode="step_balanced", levels=list(unseen), steps={lvl: self.steps[lvl] for lvl in unseen})
        return LevelSampler._choose(view)

    def _choose(self):
        level = self.prioritizer.sample()
        self.window[level]["samples"] += 1
        return level

    def step(self, action):
        if self.pending_snapshot is not None:
            self._snapshot(self.pending_snapshot)
        out = super().step(action)
        self.env_steps += 1
        if self.env_steps % self.eval_every == 0 or self.env_steps == self.total_steps:
            self.pending_snapshot = self.env_steps
        return out

    def _snapshot(self, step):
        pr = self.prioritizer
        p_next = pr.next_replay_distribution()
        rows = []
        for i, lvl in enumerate(self.levels):
            seen, w = bool(pr.seen[i]), self.window[lvl]
            rows.append(dict(step=step, level=lvl, seen=int(seen),
                             score=f"{pr.scores[i]:.6g}" if seen else "",
                             score_window_mean=f"{np.mean(w['scores']):.6g}" if w["scores"] else "",
                             p_replay=f"{p_next[i]:.4g}",
                             staleness=int(pr.episode_count + 1 - pr.timestamps[i]) if seen else "",
                             samples=int(pr.samples[i]), samples_window=w["samples"]))
        self.levels_log.write(rows)
        self.window = {lvl: dict(samples=0, scores=[]) for lvl in self.levels}
        self.pending_snapshot = None

    def reset(self):
        if self.episode_start is not None:
            self._score_finished_episode()
        out = super().reset()               # chooses the next level through _choose(), with the newest score
        self.episode_start = self.agent.buffer.cursor
        self.episode_level_steps = self.steps[self.level]
        return out

    def _score_finished_episode(self):
        from plr import score_episode
        level, buffer, pr = self.level, self.agent.buffer, self.prioritizer
        length = self.steps[level] - self.episode_level_steps
        if length < 1 or (buffer.cursor - self.episode_start) % buffer.capacity != length:
            raise RuntimeError(f"PLR: the episode on {level} has {length} steps, but the replay buffer moved from "
                               f"slot {self.episode_start} to {buffer.cursor} (capacity {buffer.capacity})")
        t0 = time.time()
        score = score_episode(self.agent, self.episode_start, length, self.plr_cfg)
        seconds = time.time() - t0
        pr.update(level, score)
        self.window[level]["scores"].append(score)
        p_next = pr.next_replay_distribution()
        stale = pr.episode_count + 1 - pr.timestamps
        row = dict(episode=pr.episode_count, env_step=sum(self.steps.values()), level=level, length=length,
                   score=f"{score:.6g}", score_sec=f"{seconds:.4f}")
        for i, lvl in enumerate(self.levels):
            seen = bool(pr.seen[i])
            row[f"p_{lvl}"] = f"{p_next[i]:.4g}"
            row[f"stale_{lvl}"] = int(stale[i]) if seen else ""
            row[f"samples_{lvl}"] = int(pr.samples[i])
            row[f"score_{lvl}"] = f"{pr.scores[i]:.6g}" if seen else ""
        self.stats.write([row])

    def close(self):
        if self.pending_snapshot is not None:
            self._snapshot(self.pending_snapshot)
        self.stats.close()
        self.levels_log.close()
        super().close()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def _number(value):
    """YAML 1.1 reads '1e-4' as a string; convert numeric strings back to numbers."""
    if isinstance(value, str):
        try:
            return int(value) if value.lstrip("-").isdigit() else float(value)
        except ValueError:
            return value
    return value


def build_config(args) -> tuple[dict, Path]:
    """Resolve hyperparameters + experiment into one config dict in Member 1's schema (training / agent /
    hl_gauss), plus a 'multilevel' section that load_config() ignores."""
    from ddqn import AgentConfig

    raw = yaml.safe_load(open(args.hparams))
    exp = L.EXPERIMENTS[args.experiment]
    status = raw.get("status")
    if status != "final" and not (args.smoke or args.force):
        sys.exit(f"Hyperparameters in {args.hparams} are '{status}', not 'final'. Waiting for the sweep: fill them "
                 f"in and set 'status: final' (use --smoke for a pipeline test, --force to override).")

    t, ml = dict(raw["training"]), dict(raw["multilevel"])
    agent_keys = {f.name for f in fields(AgentConfig)}
    agent = {k: _number(v) for k, v in raw["agent"].items() if k in agent_keys}
    hl = {k: _number(v) for k, v in raw["hl_gauss"].items() if k != "enabled"}

    total_steps = int(args.steps or _number(t["total_steps"]) * exp["steps_mult"])
    eval_every, snapshot_every = int(_number(t["eval_every"])), int(_number(t["snapshot_every"]))
    eval_levels = resolve_levels(ml["eval_sets"])
    eval_max_steps, fullgame = int(_number(ml["eval_max_steps"])), bool(ml["fullgame_eval"])
    if args.smoke:      # a few minutes: tiny budget and buffer, 3 eval levels, short eval games, no full game
        total_steps, eval_every, snapshot_every = args.steps or 3_000, 1_500, 1_500
        agent["min_buffer_size"] = 500
        eval_levels = [exp["train"][0], L.VAL[0], L.TEST_LEVELS[0]]
        eval_max_steps, fullgame = 500, False

    sampling = args.sampling or exp.get("sampling") or ml["level_sampling"]
    plr_cfg = None
    if sampling == "plr":
        from plr import validate_plr_config
        if "plr" not in raw:
            sys.exit(f"level_sampling is 'plr' but {args.hparams} has no 'plr' section")
        plr_cfg = validate_plr_config({k: _number(v) for k, v in raw["plr"].items()})
    replay = args.replay or exp.get("replay") or ml.get("replay", "uniform")
    per_cfg = None
    if replay == "per":
        from per import validate_per_config
        if "per" not in raw:
            sys.exit(f"replay is 'per' but {args.hparams} has no 'per' section")
        per_cfg = validate_per_config({k: _number(v) for k, v in raw["per"].items()})
    out_root = args.out_root or ("results_multilevel_smoke" if args.smoke else
                                 "results_multilevel_per" if replay == "per" else
                                 "results_multilevel_plr" if sampling == "plr" else "results_multilevel")
    tokens = args.experiment.split("_")
    if "plr" in tokens and sampling != "plr":
        sys.exit(f"{args.experiment} is a PLR experiment; it cannot run with level_sampling {sampling!r}")
    if "per" in tokens and replay != "per":
        sys.exit(f"{args.experiment} is a PER experiment; it cannot run with replay {replay!r}")
    # PLR and PER runs always carry the tokens plr and per (in that order), so ml_summarize.py never groups them
    # with another configuration
    name = "_".join([tok for tok in tokens if tok not in ("plr", "per")]
                     + (["plr"] if sampling == "plr" else []) + (["per"] if replay == "per" else []))
    run_name = f"{name}_{args.tag}_seed{args.seed}" if args.tag else f"{name}_seed{args.seed}"
    out_dir = Path(out_root) / run_name
    config = {
        "training": {
            "total_steps": total_steps, "eval_every": eval_every, "snapshot_every": snapshot_every,
            "seed": int(args.seed), "init_checkpoint": None, "output_dir": str(out_dir),
            "start_stage": exp["train"][0], "one_stage": True,
        },
        "agent": agent,
        "hl_gauss": dict(hl, enabled=exp["method"] == "hlgauss"),
        "multilevel": {
            "experiment": args.experiment, "run_name": run_name, "method": exp["method"], "note": exp["note"],
            "train_levels": list(exp["train"]), "eval_levels": eval_levels,
            "level_sampling": sampling,
            "eval_epsilon_games": int(_number(ml["eval_epsilon_games"])), "eval_epsilon": float(ml["eval_epsilon"]),
            "eval_max_steps": eval_max_steps, "fullgame_eval": fullgame,
            "hparams_file": str(args.hparams), "hparams_status": status, "smoke": bool(args.smoke),
        },
    }
    if plr_cfg is not None:
        config["multilevel"]["plr"] = plr_cfg
    if per_cfg is not None:
        config["multilevel"]["replay"] = replay
        config["multilevel"]["per"] = per_cfg
    if args.tag:
        config["multilevel"]["tag"] = args.tag
    if float(agent.get("eps_start", 0)) != 1.0 and not args.force:
        sys.exit("eps_start must be 1.0 when training from scratch (use --force to override)")
    return config, out_dir


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

PROGRESS_COLUMNS = ["step", "elapsed_min", "eval_min",
                    "train_completion", "train_max_x", "val_completion", "val_max_x",
                    "test_completion", "test_max_x", "fullgame_stages", "fullgame_max_x",
                    "loss", "q_mean", "target_mean", "clip_low_frac", "clip_high_frac", "target_min", "target_max",
                    "epsilon", "episodes", "train_return_mean", "train_clears", "steps_per_sec"]
LEVEL_STATS_COLUMNS = ["step", "level", "steps_total", "steps", "episodes", "return_mean", "clears"]
METRIC_KEYS = ("loss", "q_mean", "target_mean", "clip_low_frac", "clip_high_frac")
PLR_LEVELS_COLUMNS = ["step", "level", "seen", "score", "score_window_mean", "p_replay", "staleness",
                      "samples", "samples_window"]


class CsvLog:
    def __init__(self, path, columns):
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=columns, extrasaction="ignore")
        self.writer.writeheader()
        self.file.flush()

    def write(self, rows):
        self.writer.writerows(rows)
        self.file.flush()

    def close(self):
        self.file.close()


def _split_summary(rows, split_name):
    greedy = [r for r in rows if r["game"] == "greedy" and r["split"] == split_name]
    if not greedy:
        return float("nan"), float("nan")
    return (float(np.mean([r["completed"] for r in greedy])), float(np.mean([r["max_x"] for r in greedy])))


def train(cfg, ml: dict, out_dir: Path):
    import torch
    from agent import ACTIONS, GreedyPolicy, save_policy
    from ddqn import DDQNAgent
    from mario_env import current_life, play_game

    t = cfg.training
    run_name, actions = ml["run_name"], ACTIONS
    if ml.get("replay", "uniform") == "per":
        from per import PERAgent
        agent = PERAgent((4, 64, 84), len(actions), cfg.agent, hl_config=cfg.hl_gauss, per_cfg=ml["per"],
                         total_steps=int(t["total_steps"]), eval_every=int(t["eval_every"]), out_dir=out_dir)
    else:
        agent = DDQNAgent((4, 64, 84), len(actions), cfg.agent, hl_config=cfg.hl_gauss)   # from scratch
    if ml["level_sampling"] == "plr":
        env = PLRLevelSampler(ml["train_levels"], actions, agent, ml["plr"], out_dir,
                              int(t["eval_every"]), int(t["total_steps"]))
    else:
        env = LevelSampler(ml["train_levels"], ml["level_sampling"], actions)
    evaluator = LevelEvaluator(ml["eval_levels"], actions, ml["eval_max_steps"])

    progress = CsvLog(out_dir / "progress.csv", PROGRESS_COLUMNS)
    eval_log = CsvLog(out_dir / "eval_levels.csv", EVAL_COLUMNS)
    level_log = CsvLog(out_dir / "level_stats.csv", LEVEL_STATS_COLUMNS)

    total_steps, eval_every, snapshot_every = int(t["total_steps"]), int(t["eval_every"]), int(t["snapshot_every"])
    t_start = time.time()

    def new_window():
        return dict(metric_sums=dict.fromkeys(METRIC_KEYS, 0.0), n_updates=0,
                    target_min=float("inf"), target_max=float("-inf"), returns=[], t0=time.time(),
                    level={lvl: dict(steps=0, episodes=0, returns=[], clears=0) for lvl in ml["train_levels"]})

    def run_eval(step, w):
        t_eval = time.time()
        window_steps = sum(s["steps"] for s in w["level"].values())
        sps = window_steps / max(1e-9, t_eval - w["t0"])                      # training speed, excludes eval
        rows = evaluator.evaluate(agent, actions, ml["eval_epsilon_games"], ml["eval_epsilon"],
                                  run=run_name, step=step)
        eval_log.write(rows)
        full = None
        if ml["fullgame_eval"]:
            with torch.no_grad():
                full = play_game(GreedyPolicy(agent, actions), actions)
        n = w["n_updates"]
        row = dict(step=step, elapsed_min=round((time.time() - t_start) / 60, 1),
                   eval_min=round((time.time() - t_eval) / 60, 2),
                   fullgame_stages=full["stages_cleared"] if full else float("nan"),
                   fullgame_max_x=full["max_x"] if full else float("nan"),
                   **{k: (v / n if n else float("nan")) for k, v in w["metric_sums"].items()},
                   target_min=w["target_min"] if n else float("nan"),
                   target_max=w["target_max"] if n else float("nan"),
                   epsilon=agent.epsilon(step), episodes=sum(env.episodes.values()),
                   train_return_mean=float(np.mean(w["returns"])) if w["returns"] else float("nan"),
                   train_clears=sum(s["clears"] for s in w["level"].values()),
                   steps_per_sec=round(sps, 1))
        for split_name in ("train", "val", "test"):
            row[f"{split_name}_completion"], row[f"{split_name}_max_x"] = _split_summary(rows, split_name)
        progress.write([row])
        level_log.write([dict(step=step, level=lvl, steps_total=env.steps[lvl], steps=s["steps"],
                              episodes=s["episodes"], clears=s["clears"],
                              return_mean=float(np.mean(s["returns"])) if s["returns"] else float("nan"))
                         for lvl, s in w["level"].items()])
        print(f"[{run_name} step {step:>8}] completion train/val/test="
              f"{row['train_completion']:.2f}/{row['val_completion']:.2f}/{row['test_completion']:.2f} "
              f"max_x val/test={row['val_max_x']:.0f}/{row['test_max_x']:.0f} | full game: "
              f"{row['fullgame_stages']} stages | loss={row['loss']:.4f} q={row['q_mean']:.1f} "
              f"clip lo/hi={row['clip_low_frac']:.2%}/{row['clip_high_frac']:.2%} eps={row['epsilon']:.3f} | "
              f"{sps:.0f} steps/s, eval {row['eval_min']:.1f} min ({row['elapsed_min']:.0f} min)", flush=True)

    # Step-0 evaluation: the random initial network
    w = new_window()
    run_eval(0, w)

    w = new_window()
    obs, info = env.reset()
    state, prev_action, episode_return = np.asarray(obs), 0, 0.0
    for step in range(1, total_steps + 1):
        # --- identical to train.py ---
        action = agent.select_action(state, prev_action, step=step)
        life_before = current_life(env)
        obs, reward, terminated, truncated, info = env.step(action)
        next_state = np.asarray(obs)
        life_after = current_life(env)
        life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        agent.store(state, prev_action, action, reward, next_state, terminated or life_lost)
        state, prev_action = next_state, action
        episode_return += float(reward)
        level_window = w["level"][env.level]
        level_window["steps"] += 1

        if step % cfg.agent.learn_every == 0:
            m = agent.learn()
            if m is not None:
                for k in METRIC_KEYS:
                    w["metric_sums"][k] += m[k]
                w["target_min"] = min(w["target_min"], m["target_min"])
                w["target_max"] = max(w["target_max"], m["target_max"])
                w["n_updates"] += 1
        if terminated or truncated:
            level_window["episodes"] += 1
            level_window["returns"].append(episode_return)
            level_window["clears"] += int(bool(info.get("flag_get", False)))
            w["returns"].append(episode_return)
            obs, info = env.reset()
            state, prev_action, episode_return = np.asarray(obs), 0, 0.0

        if step % eval_every == 0 or step == total_steps:
            run_eval(step, w)
            w = new_window()
        if step % snapshot_every == 0:
            save_policy(agent, out_dir / f"step_{step:07d}.pt", actions)

    save_policy(agent, out_dir / "final.pt", actions)
    for log in (progress, eval_log, level_log):
        log.close()
    evaluator.close()
    env.close()
    (out_dir / "DONE").write_text("ok\n")          # launchers skip runs that have this marker
    print("Saved", (out_dir / "final.pt").resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=list(L.EXPERIMENTS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--hparams", type=Path, default=DEFAULT_HPARAMS)
    parser.add_argument("--out-root", default=None,
                        help="default: results_multilevel (results_multilevel_smoke with --smoke, "
                             "results_multilevel_per with PER, results_multilevel_plr with PLR only)")
    parser.add_argument("--sampling", choices=["step_balanced", "uniform", "plr"], help="override level_sampling")
    parser.add_argument("--replay", choices=["uniform", "per"],
                        help="override replay (per = prioritized experience replay)")
    parser.add_argument("--tag", help="added to the run name: <experiment>_<tag>_seed<N> (letters, digits, '.', '_')")
    parser.add_argument("--overwrite", action="store_true", help="allow restarting a finished run (DONE marker)")
    parser.add_argument("--steps", type=int, help="override total_steps (e.g. for a quick timing test)")
    parser.add_argument("--smoke", action="store_true", help="tiny pipeline test; allowed while hparams are pending")
    parser.add_argument("--force", action="store_true", help="run even if hparams are pending or eps_start != 1")
    parser.add_argument("--list", action="store_true", help="list experiments and exit")
    args = parser.parse_args()
    if args.list:
        L._print_overview()
        return
    if not args.experiment:
        parser.error("--experiment is required")
    if args.tag is not None and (not re.fullmatch(r"[A-Za-z0-9._]+", args.tag) or "_seed" in args.tag):
        parser.error("--tag may contain only letters, digits, '.' and '_', and not '_seed'")

    config, out_dir = build_config(args)
    # A finished run is never restarted by accident. Smoke runs are exempt: smoke_multilevel.sh reruns them.
    if (out_dir / "DONE").exists() and not (args.smoke or out_dir.parent.name == "results_multilevel_smoke"):
        if not args.overwrite:
            sys.exit(f"{out_dir} is a finished run (DONE marker); use --overwrite to restart it")
        (out_dir / "DONE").unlink()       # restarted on request: no longer finished
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / "config.yaml"
    with open(config_path, "w") as f:
        f.write(f"# Resolved by ml_train.py for {config['multilevel']['run_name']} "
                f"({config['multilevel']['note']})\n")
        yaml.safe_dump(config, f, sort_keys=False)

    from config import load_config          # Member 1's loader builds AgentConfig / HLGaussConfig
    from mario_env import seed_everything
    cfg = load_config(config_path)
    assert cfg.training["init_checkpoint"] is None, "multi-level runs always train from scratch"
    seed_everything(int(cfg.training["seed"]))
    ml = config["multilevel"]
    print(f"{ml['run_name']}: {ml['note']} | {ml['method']} | {cfg.training['total_steps']:,} steps | "
          f"{ml['level_sampling']} over {len(ml['train_levels'])} levels: {' '.join(ml['train_levels'])} | "
          f"eval on {len(ml['eval_levels'])} levels | hparams {ml['hparams_status']}", flush=True)
    train(cfg, ml, out_dir)


if __name__ == "__main__":
    main()
