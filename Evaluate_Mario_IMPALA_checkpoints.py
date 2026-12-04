"""Evaluate Mario IMPALA checkpoints and write attempts, stages, and groups CSVs."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import fmean, pstdev

import torch

# Reuse the training ROM, controller mapping, and recurrent policy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Super_Mario_DQN"))
from agent import load_policy
from mario_env import make_env, seed_everything, validate_actions

STAGES = tuple(f"{world}-{level}" for world in range(1, 9) for level in range(1, 5))
GROUPS = {
    "all": STAGES,
    "run and jump": ("3-1", "4-1", "4-2", "6-1", "7-1", "8-1", "8-2", "8-3"),
    "athletic": ("4-3", "5-3", "7-3"),
    "castle": ("3-4", "5-4"),
    "underwater": ("7-2",),
    "early stage": ("3-4", "4-1", "4-2", "4-3"),
    "late stage": ("6-1", "7-1", "7-3", "8-2", "8-3"),
    "remake": ("5-3", "5-4"),
    "validation": ("3-1", "8-1"),
    "new layout": ("3-4", "4-2", "4-3", "7-1", "8-3"),
    "test: harder remake": ("5-3", "5-4", "7-2", "7-3"),
}

# Flagpole / axe object x coordinates in the course ROM, ordered by world and level.
# 1-2, 2-2, 4-2, and 7-2 finish in the 1-1 surface area after exiting a pipe.
FINISH_X = dict(zip(STAGES, (
    3168, 3168, 2432, 2256, 3200, 3168, 3600, 2256,
    3200, 3344, 2416, 2256, 3600, 3168, 2352, 2768,
    3184, 3200, 2432, 2256, 2976, 3456, 2672, 2256,
    2864, 3168, 3600, 3280, 6016, 3456, 3424, 4816,
)))
PIPE_EXIT_X = {"1-2": 2656, "2-2": 3024, "4-2": 2992, "7-2": 3024}
SURFACE_ENTRY_X = 11 * 256
AREA_DATA_LOW, LIFE_COUNTER = 0x00E7, 0x075A


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, help="folder searched recursively for .pt, .pth, and .ckpt files")
    parser.add_argument("--output", type=Path, required=True, help="new folder for the three CSV reports")
    parser.add_argument("--mode", choices=("greedy", "sampling"), default="greedy")
    parser.add_argument("--attempts", type=positive_int, default=1, help="attempts per stage in sampling mode")
    parser.add_argument("--lives", type=positive_int, default=1, help="lives per attempt")
    parser.add_argument("--training-stages", type=Path,
                        help="JSON mapping checkpoint-relative paths to training-stage arrays")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps-per-life", type=positive_int, default=3000,
                        help="policy decisions allowed per life")
    args = parser.parse_args(argv)
    if args.mode == "greedy" and args.attempts != 1:
        parser.error("--attempts greater than 1 requires --mode sampling")
    if not 0 <= args.seed <= 2**32 - args.attempts:
        parser.error("--seed and all attempt seeds must be in [0, 2**32 - 1]")
    if args.lives > 128:
        parser.error("--lives must be at most 128")
    return args


def training_stages(checkpoint_name, overrides, flags):
    stages = overrides.get(checkpoint_name, flags.get("start", ""))
    if isinstance(stages, str):
        stages = [stage.strip() for stage in stages.split(",") if stage.strip()]
    if (not isinstance(stages, list) or not stages
            or any(not isinstance(stage, str) or stage not in STAGES for stage in stages)
            or len(set(stages)) != len(stages)):
        raise ValueError(f"{checkpoint_name}: supply the distinct training stages in --training-stages")
    return tuple(stages)


def loaded_area(base):
    # The active area-data address stays constant when the game queues a pipe destination.
    return base._read_mem(AREA_DATA_LOW) | base._read_mem(AREA_DATA_LOW + 1) << 8


@torch.inference_mode()
def play_attempt(env, policy, stage, seed, lives, max_steps_per_life, surface_area):
    seed_everything(seed)
    obs, info = env.reset(seed=seed)
    policy.reset()
    base = env.unwrapped
    if lives > 1:
        base.ram[LIFE_COUNTER] = lives - 1
    stage_id = tuple(map(int, stage.split("-")))
    start_area = loaded_area(base)
    start_x = int(info["x_pos"])
    finish_x = FINISH_X[stage]
    pipe_x = PIPE_EXIT_X.get(stage)
    course_end_x = finish_x if pipe_x is None else pipe_x + finish_x - SURFACE_ENTRY_X
    if course_end_x <= start_x:
        raise ValueError(f"{stage}: finish x must be beyond reset x")

    furthest_x = max_raw_x = final_raw_x = start_x
    reward, steps_on_life, steps, lives_used = 0.0, 0, 0, 1
    lives_remaining = lives - 1
    cleared = False
    action_sequence = []
    while True:
        action = int(policy.act(obs, reward))
        obs, reward, terminated, truncated, info = env.step(action)
        action_sequence.append(action)
        steps += 1
        steps_on_life += 1
        if (int(info["world"]), int(info["stage"])) != stage_id:
            reason = "left stage"
            break

        final_raw_x = int(info["x_pos"])
        area = loaded_area(base)
        if 0 <= final_raw_x < 32768:
            max_raw_x = max(max_raw_x, final_raw_x)
            if area == start_area:
                stage_x = final_raw_x if pipe_x is None else min(final_raw_x, pipe_x)
                furthest_x = max(furthest_x, stage_x)
            elif pipe_x is not None and area == surface_area and final_raw_x >= SURFACE_ENTRY_X:
                furthest_x = max(furthest_x, pipe_x + final_raw_x - SURFACE_ENTRY_X)

        if info.get("flag_get", False):
            cleared, reason = True, "clear"
            break
        if terminated or truncated:
            reason = "truncated" if truncated else "out of lives"
            break
        if lives > 1:
            current_life = base._read_mem(LIFE_COUNTER)
            if current_life < lives_remaining:
                lives_remaining = current_life
                lives_used = lives - current_life
                steps_on_life = 0
                policy.reset()
                reward = 0.0
        if steps_on_life >= max_steps_per_life:
            reason = "decision limit"
            break

    distance = max(0, furthest_x - start_x)
    progress = 1.0 if cleared else min(distance / (course_end_x - start_x), 1.0)
    return {
        "start_x": start_x, "final_x": final_raw_x, "max_raw_x": max_raw_x,
        "furthest_course_x": furthest_x, "course_end_x": course_end_x,
        "stage_distance_px": course_end_x - start_x, "distance_px": distance,
        "normalized_progress": progress, "cleared": int(cleared), "lives_used": lives_used,
        "decisions": steps, "ending": reason,
        "action_sequence": json.dumps(action_sequence, separators=(",", ":")),
    }


def stage_summary(attempts):
    distance = [row["distance_px"] for row in attempts]
    progress = [row["normalized_progress"] for row in attempts]
    clears = sum(row["cleared"] for row in attempts)
    return {
        "attempts": len(attempts), "clears": clears, "clear_rate": clears / len(attempts),
        "mean_distance_px": fmean(distance), "std_distance_px": pstdev(distance),
        "mean_normalized_progress": fmean(progress), "std_normalized_progress": pstdev(progress),
    }


def group_summary(stages):
    attempts = sum(row["attempts"] for row in stages)
    clears = sum(row["clears"] for row in stages)
    return {
        "stage_count": len(stages), "attempts": attempts, "clears": clears,
        "clear_rate": clears / attempts,
        "mean_stage_distance_px": fmean(row["mean_distance_px"] for row in stages),
        "mean_stage_normalized_progress": fmean(row["mean_normalized_progress"] for row in stages),
    }


def evaluate(args):
    if not args.checkpoints.is_dir():
        raise ValueError(f"checkpoint folder does not exist: {args.checkpoints}")
    paths = sorted(p for p in args.checkpoints.rglob("*")
                   if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".ckpt"})
    if not paths:
        raise ValueError("no checkpoints found")
    if args.output.exists():
        raise ValueError(f"output folder already exists: {args.output}")
    overrides = json.loads(args.training_stages.read_text(encoding="utf-8")) if args.training_stages else {}
    names = {path.relative_to(args.checkpoints).as_posix() for path in paths}
    if not isinstance(overrides, dict) or set(overrides) - names:
        raise ValueError("--training-stages must map paths relative to the checkpoint folder to stage arrays")
    torch.set_num_threads(1)
    surface_env = make_env(start="1-1", one_stage=True, shaped=False)
    try:
        surface_env.reset()
        surface_area = loaded_area(surface_env.unwrapped)
    finally:
        surface_env.close()
    all_attempts, all_stages, all_groups = [], [], []
    for path in paths:
        name = path.relative_to(args.checkpoints).as_posix()
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        train = training_stages(name, overrides, ckpt["flags"])
        validate_actions(ckpt["actions"])
        policy = load_policy(path, greedy=args.mode == "greedy")
        common = {"checkpoint": name, "mode": args.mode, "lives": args.lives}
        action_mapping = json.dumps(policy.actions, separators=(",", ":"))
        by_stage = {}
        for stage in STAGES:
            env = make_env(start=stage, one_stage=args.lives == 1, actions=policy.actions, shaped=False)
            attempts = []
            try:
                for attempt in range(1, args.attempts + 1):
                    seed = args.seed + attempt - 1
                    result = play_attempt(env, policy, stage, seed, args.lives, args.max_steps_per_life, surface_area)
                    attempts.append({**common, "stage": stage, "attempt": attempt, "seed": seed,
                                     **result, "action_mapping": action_mapping})
            finally:
                env.close()
            all_attempts.extend(attempts)
            by_stage[stage] = stage_summary(attempts)
            all_stages.append({**common, "stage": stage, **by_stage[stage]})
        for group, members in {**GROUPS, "training": train}.items():
            result = group_summary([by_stage[stage] for stage in members])
            all_groups.append({**common, "group": group, "stages": ",".join(members), **result})
        print(f"Evaluated {name} on {len(STAGES)} stages", flush=True)

    args.output.mkdir(parents=True)
    for filename, rows in (("attempts.csv", all_attempts), ("stages.csv", all_stages), ("groups.csv", all_groups)):
        with (args.output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    try:
        evaluate(args)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
