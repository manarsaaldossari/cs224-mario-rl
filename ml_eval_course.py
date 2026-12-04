"""Evaluate our checkpoints with the group's shared metric, so our numbers line up with the IMPALA results.

The game loop and metric come unchanged from the group's script Evaluate_Mario_IMPALA_checkpoints.py
(play_attempt, FINISH_X, GROUPS, stage_summary, group_summary). Only the checkpoint loading is ours, because our
checkpoints are HL-Gauss/DDQN agents, not the recurrent IMPALA policy. Per stage and attempt:
  distance_px         furthest x reached minus the start x (pipe levels 1-2, 2-2, 4-2, 7-2 count the
                      surface part after the exit pipe)
  normalized_progress distance_px / (flagpole or axe x minus start x), 1.0 if the stage was cleared
  cleared             1 if the flag/axe was reached
One life, greedy actions, no training bonuses or stall kill, at most 3000 decisions (the in-game timer ends
a stuck game first). Greedy play is deterministic, so one attempt per stage is an exact measurement.

Groups: the shared script's groups, "training" (the run's own training levels) and "untrained" (the other
stages of the 32), plus our split (train / val / test, 29 non-maze levels) for our tables.

    python ml_eval_course.py results_multilevel/*/final.pt --out results_multilevel_eval/course_metric
    python ml_eval_course.py results_multilevel/gen_hl_seed1/step_*.pt --out /tmp/gen_hl_steps --jobs 8
    python ml_eval_course.py ref:scripted ref:random --out results_multilevel_eval/course_metric_reference
    python ml_eval_course.py --regroup results_multilevel_eval/course_metric     # groups.csv from stages.csv

"ref:scripted" and "ref:random" play the reference policies from ml_eval.py instead of a checkpoint (random: 5
sampled attempts per stage, seeds 42-46).
"""
import argparse
import csv
import os
import re
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

OUR_GROUPS = {"ours: train (15)": None, "ours: val (2)": None, "ours: test (12)": None, "ours: all 29": None}


def run_name(path: Path):
    if str(path).startswith("ref:"):
        return f"ref_{str(path)[4:]}", "final"
    m = re.match(r"step_(\d+)\.pt$", path.name)
    return path.parent.name, (int(m.group(1)) if m else "final")


def groups_for(run):
    import ml_levels as L
    import Evaluate_Mario_IMPALA_checkpoints as shared
    exp = run.rsplit("_seed", 1)[0]
    train = tuple(L.spec(exp)["train"]) if exp in L.EXPERIMENTS or exp in L.REPRO else ()
    groups = dict(shared.GROUPS)
    if train:
        groups["training"] = train
        groups["untrained"] = tuple(s for s in shared.STAGES if s not in train)
    groups.update({"ours: train (15)": tuple(L.TRAIN), "ours: val (2)": tuple(L.VAL),
                   "ours: test (12)": tuple(L.TEST_LEVELS), "ours: all 29": tuple(L.EVAL_LEVELS)})
    return exp, groups


class SharedPolicy:
    """The shared play_attempt calls policy.act(obs, reward); our policies take only the observation."""

    def __init__(self, policy):
        self.policy, self.actions = policy, policy.actions

    def reset(self):
        self.policy.reset()

    def act(self, obs, reward=0.0):
        return self.policy.act(np.asarray(obs))


def evaluate_checkpoint(job):
    path, max_steps, seed = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    import Evaluate_Mario_IMPALA_checkpoints as shared
    from agent import load_policy
    from mario_env import make_env

    run, step = run_name(Path(path))
    exp, groups = groups_for(run)
    attempts_per_stage, mode = 1, "greedy"
    if path == "ref:scripted":
        from agent import ACTIONS
        from ml_eval import ScriptedRunJumpPolicy
        policy = SharedPolicy(ScriptedRunJumpPolicy(ACTIONS))
    elif path == "ref:random":
        from agent import ACTIONS
        from ml_eval import RandomPolicy
        policy, attempts_per_stage, mode = SharedPolicy(RandomPolicy(ACTIONS)), 5, "sampling"
    else:
        policy = SharedPolicy(load_policy(Path(path)))
    surface_env = make_env(start="1-1", one_stage=True, shaped=False)
    surface_env.reset()
    surface_area = shared.loaded_area(surface_env.unwrapped)
    surface_env.close()

    common = {"run": run, "experiment": exp, "step": step, "checkpoint": str(path), "mode": mode, "lives": 1}
    attempts, stages, by_stage = [], [], {}
    for stage in shared.STAGES:
        env = make_env(start=stage, one_stage=True, actions=policy.actions, shaped=False)
        rows = []
        try:
            for attempt in range(1, attempts_per_stage + 1):
                result = shared.play_attempt(env, policy, stage, seed + attempt - 1, 1, max_steps, surface_area)
                result.pop("action_sequence")
                rows.append({**common, "stage": stage, "attempt": attempt, "seed": seed + attempt - 1, **result})
        finally:
            env.close()
        attempts += rows
        by_stage[stage] = shared.stage_summary(rows)
        stages.append({**common, "stage": stage, **by_stage[stage]})
    group_rows = [{**common, "group": g, "stages": ",".join(m), **shared.group_summary([by_stage[s] for s in m])}
                  for g, m in groups.items()]
    return attempts, stages, group_rows


def regroup(folder: Path):
    """Rebuild groups.csv from stages.csv (after a change to the groups), without replaying."""
    import Evaluate_Mario_IMPALA_checkpoints as shared
    stages = list(csv.DictReader((folder / "stages.csv").open()))
    by_ckpt = {}
    for r in stages:
        by_ckpt.setdefault(r["checkpoint"], []).append(r)
    rows = []
    for ckpt, rs in by_ckpt.items():
        first = rs[0]
        common = {k: first[k] for k in ("run", "experiment", "step", "checkpoint", "mode", "lives")}
        by_stage = {r["stage"]: {k: float(r[k]) for k in ("attempts", "clears", "mean_distance_px",
                                                          "mean_normalized_progress")} for r in rs}
        for g, m in groups_for(first["run"])[1].items():
            rows.append({**common, "group": g, "stages": ",".join(m), **shared.group_summary([by_stage[s] for s in m])})
    with (folder / "groups.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"rebuilt {folder}/groups.csv ({len(by_ckpt)} checkpoints)")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--regroup":
        return regroup(Path(sys.argv[2]))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", help=".pt files, or ref:scripted / ref:random")
    parser.add_argument("--out", type=Path, required=True, help="folder for attempts.csv, stages.csv, groups.csv")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps-per-life", type=int, default=3000)
    args = parser.parse_args()

    jobs = [(str(p), args.max_steps_per_life, args.seed) for p in args.checkpoints]   # str() keeps "ref:..."
    out = {"attempts": [], "stages": [], "groups": []}
    with get_context("spawn").Pool(args.jobs) as pool:
        for i, (a, s, g) in enumerate(pool.imap(evaluate_checkpoint, jobs), 1):
            out["attempts"] += a; out["stages"] += s; out["groups"] += g
            allg = next(r for r in g if r["group"] == "all")
            print(f"[{i}/{len(jobs)}] {a[0]['run']} {a[0]['step']}: all-32 progress "
                  f"{100 * allg['mean_stage_normalized_progress']:.1f}%, clears {allg['clears']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        with (args.out / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {args.out}/attempts.csv, stages.csv, groups.csv")


if __name__ == "__main__":
    main()
