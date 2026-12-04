"""Play a trained checkpoint on one or more levels and print how far it gets; optionally save a GIF.

Meant for trying a downloaded model without training one (see "Pretrained models" in README.md). Each level is played
once on its own, greedily, with one life and no training-only reward bonuses or stall kill: the same games as the
evaluation (ml_eval.py). Progress and distance are computed as in the group's shared metric (ml_summarize.py).

Usage:
    python ml_play.py gen_hl_models/gen_hl_seed3/final.pt                          # 1-1
    python ml_play.py gen_hl_models/gen_hl_seed3/final.pt --levels 1-1,4-2 --gif play.gif
    python ml_play.py gen_hl_models/gen_hl_seed3/final.pt --levels test            # the 12 test levels

--levels takes single levels and the set names of ml_eval.py (all, train, val, test, ...). With --gif and several
levels, one GIF per level is written (play_1-1.gif, play_4-2.gif, ...).
"""
import argparse
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


def play(env, policy, max_steps, frames=None):
    """One game on the env's level: completed (0/1), furthest x in that level, steps."""
    from mario_env import StageTracker
    obs, info = env.reset()
    policy.reset()
    tracker = StageTracker(info)
    start = tracker.stage
    max_x, steps, done = 0, 0, False
    while not done and steps < max_steps:
        obs, _, terminated, truncated, info = env.step(int(policy.act(np.asarray(obs))))
        done = terminated or truncated
        steps += 1
        tracker.update(info)
        if tracker.stage == start:
            max_x = max(max_x, tracker.max_x)
        if frames is not None and steps % 2 == 0:
            frames.append(env.unwrapped.screen.copy())
    return dict(completed=int(tracker.cleared > 0), max_x=int(max_x), steps=steps)


def save_gif(frames, path):
    from PIL import Image
    images = [Image.fromarray(f) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=66, loop=0, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="a .pt checkpoint, e.g. gen_hl_models/gen_hl_seed3/final.pt")
    parser.add_argument("--levels", default="1-1", help="levels or set names (default: 1-1)")
    parser.add_argument("--gif", help="save a GIF of the game (one file per level if several levels)")
    parser.add_argument("--max-steps", type=int, default=10_000, help="safety cap per game")
    args = parser.parse_args()

    import torch
    from agent import load_policy
    from mario_env import make_env, seed_everything
    from ml_eval import resolve_levels
    from ml_summarize import COURSE_END, START_X, distance, progress

    seed_everything(0)
    policy = load_policy(args.checkpoint)
    levels = resolve_levels(args.levels)
    gif = Path(args.gif) if args.gif else None

    print(f"{'level':>6} {'progress':>9} {'distance':>12} {'cleared':>8} {'steps':>6}")
    results = []
    with torch.no_grad():
        for level in levels:
            env = make_env(start=level, one_stage=True, actions=policy.actions, shaped=False,
                           render_mode="rgb_array" if gif else None)
            frames = [] if gif else None
            try:
                r = play(env, policy, args.max_steps, frames)
            finally:
                env.close()
            row = dict(level=level, **r)
            results.append(progress(row))
            length = COURSE_END[level] - START_X
            print(f"{level:>6} {100 * progress(row):>8.0f}% {distance(row):>5.0f}/{length:<5d}px "
                  f"{'yes' if r['completed'] else 'no':>8} {r['steps']:>6}", flush=True)
            if frames:
                path = gif if len(levels) == 1 else gif.with_name(f"{gif.stem}_{level}{gif.suffix}")
                save_gif(frames, path)
                print(f"{'':>6} gif -> {path} ({len(frames)} frames)")
    if len(levels) > 1:
        print(f"{'mean':>6} {100 * sum(results) / len(results):>8.0f}%")


if __name__ == "__main__":
    main()
