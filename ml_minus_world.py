"""Evaluate checkpoints (and reference policies) on the Minus World ("World -1").

The Minus World is reached in the real game through a wall-clip glitch in 1-2 that leaves an out-of-range world
number in RAM. Here we load it directly: while building the env, the world/level/area numbers that
gym-super-mario-bros writes to RAM to pick a stage are replaced by WorldNumber = 0x23 (the HUD shows world 0x24,
a blank tile, so it reads "WORLD -1"), LevelNumber = 0 and AreaNumber = 0. The game then computes the area pointer
from the out-of-range world number exactly as after the glitch.

What it is: an underwater level whose area pointer (0x01), layout and enemies are those of 7-2. The only difference
is that the pipe at the end leads back to the start, so the level loops until the timer runs out or Mario dies.
(Checked with rendered frames: identical to 7-2 except the HUD.) In this study 7-2 is a test level, the
"harder remake" of training level 2-2.

Metric: distance in pixels (x position) before the game ends, the same x-distance as the per-level evaluation.
If Mario loops, distance keeps adding up over the loops. One episode = one life, greedy actions,
no stall kill (shaped=False), the in-game timer (400) or --max-steps ends it.

Usage:
    python ml_minus_world.py results_multilevel/gen_hl_seed*/final.pt --references --out results_multilevel_eval/minus_world.csv
    python ml_minus_world.py results_multilevel/gen_hl_seed1/final.pt --gif minus_world_gen_hl_seed1.gif --out /tmp/x.csv
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

COLUMNS = ["run", "level", "game", "distance", "max_x_first_loop", "loops", "steps", "end", "time_left"]
LOOP_DROP = 1000      # an x drop this large while alive in the same stage = back at the start (the loop)


def make_minus_env(render_mode=None):
    from gym_super_mario_bros import SuperMarioBrosEnv
    from mario_env import make_env

    def write_minus_world(self):
        self.ram[0x075f] = 0x23   # WorldNumber: displayed as world 0x24 = blank tile -> "-1"
        self.ram[0x075c] = 0      # LevelNumber
        self.ram[0x0760] = 0      # AreaNumber

    original = SuperMarioBrosEnv._write_stage
    SuperMarioBrosEnv._write_stage = write_minus_world   # used while the env saves its start state
    try:
        env = make_env(start="1-1", one_stage=True, shaped=False, render_mode=render_mode)
    finally:
        SuperMarioBrosEnv._write_stage = original
    assert env.unwrapped.ram[0x075f] == 0x23 and env.unwrapped.ram[0x074e] == 0, "minus world did not load"
    return env


def play(env, policy, max_steps, frames=None):
    from mario_env import StageTracker   # x-glitch filtering, same as ml_eval
    obs, info = env.reset()
    policy.reset()
    tracker = StageTracker(info)
    start_stage = tracker.stage
    done, steps, loops, done_dist, seg_max, first_loop_max, prev_x = False, 0, 0, 0, 0, None, None
    while not done and steps < max_steps:
        obs, _, terminated, truncated, info = env.step(int(policy.act(np.asarray(obs))))
        done = terminated or truncated
        steps += 1
        tracker.update(info)
        if tracker.stage != start_stage:
            break
        x = tracker._previous_x if tracker._previous_x is not None else 0
        if prev_x is not None and x < prev_x - LOOP_DROP and not done:
            loops += 1
            done_dist += seg_max
            first_loop_max = seg_max if first_loop_max is None else first_loop_max
            seg_max = 0
        seg_max, prev_x = max(seg_max, x), x
        if frames is not None and steps % 2 == 0:
            frames.append(env.unwrapped.screen.copy())
    end = "timeout_cap" if not done else ("time_up" if int(info.get("time", 1)) == 0 else
                                          "flag" if info.get("flag_get") else "death")
    return dict(distance=done_dist + seg_max, max_x_first_loop=first_loop_max if first_loop_max is not None else seg_max,
                loops=loops, steps=steps, end=end, time_left=int(info.get("time", -1)))


def play_level(level, policy, max_steps):
    """Same game on a normal level (for the 7-2 cross-check)."""
    from mario_env import make_env
    env = make_env(start=level, one_stage=True, shaped=False)
    r = play(env, policy, max_steps)
    env.close()
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="*")
    parser.add_argument("--references", action="store_true", help="also play the scripted and random policies")
    parser.add_argument("--random-games", type=int, default=5)
    parser.add_argument("--also", default="7-2", help="comma-separated normal levels to replay for comparison")
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--gif", help="save a GIF of the first checkpoint's minus-world game")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import torch
    from agent import ACTIONS, GreedyPolicy, load_policy
    from mario_env import seed_everything
    from ml_eval import RandomPolicy, ScriptedRunJumpPolicy
    seed_everything(0)
    also = [l for l in args.also.split(",") if l]

    games = []
    for i, ckpt in enumerate(map(Path, args.checkpoints)):
        loaded = load_policy(ckpt)
        games.append((ckpt.parent.name, "greedy", GreedyPolicy(loaded.agent, loaded.actions), i == 0 and args.gif))
    if args.references:
        games.append(("ref_scripted", "greedy", ScriptedRunJumpPolicy(ACTIONS), False))
        games += [("ref_random", f"random{i}", RandomPolicy(ACTIONS), False) for i in range(1, args.random_games + 1)]

    env = make_minus_env(render_mode="rgb_array" if args.gif else None)
    rows = []
    with torch.no_grad():
        for run, game, policy, gif in games:
            frames = [] if gif else None
            r = play(env, policy, args.max_steps, frames)
            rows.append(dict(run=run, level="minus", game=game, **r))
            print(f"{run:16s} {game:8s} minus world: distance {r['distance']:5d} px, loops {r['loops']}, "
                  f"{r['steps']} steps, end={r['end']}, time left {r['time_left']}", flush=True)
            if frames:
                from PIL import Image
                ims = [Image.fromarray(f) for f in frames]
                ims[0].save(args.gif, save_all=True, append_images=ims[1:], duration=66, loop=0, optimize=True)
                print(f"   gif -> {args.gif} ({len(ims)} frames)")
            for level in also:
                r2 = play_level(level, policy, args.max_steps)
                rows.append(dict(run=run, level=level, game=game, **r2))
                print(f"{'':16s} {'':8s} {level}: distance {r2['distance']:5d} px, end={r2['end']}", flush=True)
    env.close()
    new = not Path(args.out).exists()
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
