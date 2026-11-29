"""Per-level evaluation for the multi-level study.

Every level is played on its own. The episode starts at that level and ends at the flag/axe or at the first death:
make_env(start=level, one_stage=True, shaped=False), which turns off the training-only reward bonuses and the
stall kill. This is the course metric: "x-distance and level completion on a held-out level".

The emulator and a greedy policy are both deterministic, so one greedy game per level is an exact measurement;
variance across models comes from training seeds. Optional epsilon games (train.EpsilonPolicy, from Member 1's
code) add a robustness number.

As a library (used by ml_train.py):
    evaluator = LevelEvaluator(levels, actions)
    rows = evaluator.evaluate(agent, actions, run="s_run_seed1", step=50000)

As a script (transfer matrix, other members' checkpoints, reference policies). Rows are appended to --out:
    python ml_eval.py results_multilevel/s_run_seed1/final.pt --levels all --out results_multilevel_eval/s_run.csv
    python ml_eval.py path/to/member1/final.pt --name member1_hl_seed1 --levels heldout --out results_multilevel_eval/member1.csv
    python ml_eval.py --reference random --games 5 --levels all --out results_multilevel_eval/reference.csv
    python ml_eval.py --reference scripted --levels all --out results_multilevel_eval/reference.csv

--levels takes a comma-separated mix of set names (all, train, val, test, heldout, era, unseen, novel_enemy, remake)
and single levels, e.g. "val,test" or "1-1,4-2".
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np

import ml_levels as L

EVAL_COLUMNS = ["run", "step", "level", "split", "category", "type", "era", "game",
                "completed", "max_x", "steps", "timeout"]
DEFAULT_MAX_STEPS = 10_000   # safety cap per level game; without the stall kill the in-game timer ends a stuck game


def resolve_levels(spec: str) -> list[str]:
    named = {
        "all": L.EVAL_LEVELS, "train": L.TRAIN, "val": L.VAL, "test": L.TEST_LEVELS,
        "heldout": L.HELDOUT_LEVELS, "era": L.ERA_MATRIX["early"] + L.ERA_MATRIX["late"], **L.TEST,
    }
    levels = []
    for token in (t.strip() for t in spec.split(",") if t.strip()):
        if token in named:
            levels += named[token]
        elif token in L.LEVEL_INFO:
            levels.append(token)
        else:
            raise ValueError(f"unknown level or set: {token!r}")
    return list(dict.fromkeys(levels))          # dedupe, keep order


def make_row(run, step, level, game, result) -> dict:
    return dict(run=run, step=step, level=level, split=L.split(level), category=L.category(level),
                type=L.level_type(level), era=L.level_era(level), game=game, **result)


class LevelEvaluator:
    """Plays a policy on each level separately. One evaluation env per level is built on first use and reused
    (building an env stores the level's start state, so rebuilding it every eval would waste time)."""

    def __init__(self, levels, actions, max_steps: int = DEFAULT_MAX_STEPS):
        self.levels, self.actions, self.max_steps = list(levels), actions, int(max_steps)
        self._envs = {}

    def _env(self, level):
        if level not in self._envs:
            from mario_env import make_env
            self._envs[level] = make_env(start=level, one_stage=True, actions=self.actions, shaped=False)
        return self._envs[level]

    def play(self, policy, level) -> dict:
        """One game on one level: completed (0/1), max_x reached in that level, steps, timeout (hit the cap)."""
        from mario_env import StageTracker   # course logic: x-glitch filtering and completion detection
        env = self._env(level)
        obs, info = env.reset()
        policy.reset()
        tracker = StageTracker(info)
        start = tracker.stage
        max_x, steps, done = 0, 0, False
        while not done and steps < self.max_steps:
            obs, _, terminated, truncated, info = env.step(int(policy.act(np.asarray(obs))))
            done = terminated or truncated
            steps += 1
            tracker.update(info)
            if tracker.stage == start:
                max_x = max(max_x, tracker.max_x)
        # one_stage=True: the only stage that can be cleared is the start stage
        return dict(completed=int(tracker.cleared > 0), max_x=int(max_x), steps=steps, timeout=int(not done))

    def evaluate_policies(self, policies, run="", step=0) -> list[dict]:
        """policies: list of (game_name, policy). Every policy plays every level once."""
        rows = []
        for level in self.levels:
            for game, policy in policies:
                rows.append(make_row(run, step, level, game, self.play(policy, level)))
        return rows

    def evaluate(self, agent, actions, eps_games=0, eps=0.02, run="", step=0) -> list[dict]:
        """Greedy game (same policy as verify.py) plus `eps_games` epsilon-greedy games on every level."""
        import torch
        from agent import GreedyPolicy
        from train import EpsilonPolicy
        policies = [("greedy", GreedyPolicy(agent, actions))]
        policies += [(f"eps{i}", EpsilonPolicy(agent, actions, eps)) for i in range(1, eps_games + 1)]
        with torch.no_grad():
            return self.evaluate_policies(policies, run=run, step=step)

    def close(self):
        for env in self._envs.values():
            env.close()
        self._envs = {}


# ---------------------------------------------------------------------------
# Reference policies (no training): the floor every trained model must beat
# ---------------------------------------------------------------------------

class RandomPolicy:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        pass

    def act(self, obs):
        return int(np.random.randint(len(self.actions)))


class ScriptedRunJumpPolicy:
    """Hold right+B (run) and jump periodically. A must be released to jump again, so the pattern alternates
    right+A+B (hold jump) with right+B (release). Shows how far naive running gets on each level."""

    def __init__(self, actions, jump_steps=8, release_steps=2):
        run_jump, run = ["right", "A", "B"], ["right", "B"]
        if run_jump not in actions or run not in actions:
            raise ValueError("action set has no right+A+B / right+B")
        self.actions = actions
        self.pattern = [actions.index(run_jump)] * jump_steps + [actions.index(run)] * release_steps
        self.t = 0

    def reset(self):
        self.t = 0

    def act(self, obs):
        action = self.pattern[self.t % len(self.pattern)]
        self.t += 1
        return action


def append_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def checkpoint_step(path: Path):
    m = re.fullmatch(r"step_(\d+)\.pt", path.name)
    return int(m.group(1)) if m else "final"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="*", help="checkpoint .pt files (agent.save_policy format)")
    parser.add_argument("--reference", choices=["random", "scripted"], help="evaluate a reference policy instead")
    parser.add_argument("--levels", default="all", help="levels or sets (default: all 29 non-maze levels)")
    parser.add_argument("--games", type=int, default=1,
                        help="games per level for --reference random (greedy/scripted are deterministic: 1)")
    parser.add_argument("--eps-games", type=int, default=0, help="extra epsilon-greedy games per level")
    parser.add_argument("--eps", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--name", help="run label (default: the checkpoint's folder name)")
    parser.add_argument("--out", required=True, help="CSV to append rows to")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if bool(args.checkpoints) == bool(args.reference):
        parser.error("give checkpoint(s) or --reference, not both")

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")      # evaluate on CPU, like verify.py
    from agent import ACTIONS, load_policy
    from mario_env import seed_everything
    seed_everything(args.seed)
    levels = resolve_levels(args.levels)

    if args.reference:
        evaluator = LevelEvaluator(levels, ACTIONS, args.max_steps)
        if args.reference == "random":
            policies = [(f"random{i}", RandomPolicy(ACTIONS)) for i in range(1, args.games + 1)]
        else:
            policies = [("greedy", ScriptedRunJumpPolicy(ACTIONS))]
        rows = evaluator.evaluate_policies(policies, run=args.name or f"ref_{args.reference}", step=0)
        evaluator.close()
        append_rows(args.out, rows)
        print(f"{args.reference}: {len(rows)} games on {len(levels)} levels -> {args.out}")
        return

    for ckpt in map(Path, args.checkpoints):
        policy = load_policy(ckpt)
        evaluator = LevelEvaluator(levels, policy.actions, args.max_steps)
        run = args.name or ckpt.parent.name
        rows = evaluator.evaluate(policy.agent, policy.actions, args.eps_games, args.eps,
                                  run=run, step=checkpoint_step(ckpt))
        evaluator.close()
        append_rows(args.out, rows)
        greedy = [r for r in rows if r["game"] == "greedy"]
        print(f"{run} ({ckpt.name}): cleared {sum(r['completed'] for r in greedy)}/{len(greedy)} levels -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
