"""Robustness evaluation on World 1-1: structural edits and perturbations, for the final checkpoint selection.

Conditions (fixed in CONDITIONS below, identical for every model):
  original                1-1 as is, 5 games (greedy and deterministic, so the 5 games are identical)
  enemies/pipes/gaps/     modified 1-1 (patched ROM copy), 5 seeded variants per family, one game each:
  combined                enemy types and positions; pipe heights and positions; wider gaps; all three at once
  sticky p                original 1-1, repeat the previous executed action with probability p, 30 seeded games
  noise eps               original 1-1, replace the chosen action by a random one with probability eps, 30 games
  drop q                  original 1-1, the observation frame is not updated with probability q, 30 games
  delay D                 original 1-1, 0..D raw no-input frames (uniform, seeded) before the agent takes control

Every game: greedy policy (agent.load_policy), one life, ends at the flag or the first death (as in ml_eval.py).
Metrics per game: completed, max_x, progress = max_x / 3168 (ROM finish of 1-1, ml_level_lengths.json), capped at 100%.
The summary reports each condition's mean and its change against the model's own `original` result.

With sticky actions or action noise, the network's previous-action input is the action actually executed.

Usage:
    python perturb_eval.py CKPT [CKPT ...] [--name NAME ...] [--out results_perturb] [--workers 8]
    python perturb_eval.py --summary results_perturb            # table from all CSVs in the folder
    python perturb_eval.py --levels results_perturb/levels      # pictures of the modified levels + beatable check
    python perturb_eval.py --check CKPT                          # `original` must equal ml_eval.py on 1-1
"""
import argparse
import csv
import hashlib
import heapq
import itertools
import json
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

LEVEL = '1-1'
FAMILIES = ('enemies', 'pipes', 'gaps', 'combined')
VARIANT_SEEDS = (1, 2, 3, 4, 5)
TRIAL_SEEDS = tuple(range(1, 31))
CONDITIONS = ([('original', 'original', 0)]
              + [(f'{fam}_s{s}', fam, s) for fam in FAMILIES for s in VARIANT_SEEDS]
              + [(f'sticky_{p}', 'sticky', p) for p in (0.1, 0.25)]
              + [(f'noise_{e}', 'noise', e) for e in (0.05, 0.1)]
              + [(f'drop_{q}', 'drop', q) for q in (0.02, 0.05, 0.1, 0.25)]
              + [(f'delay_{d}', 'delay', d) for d in (15, 30, 60, 120)])
ROM_CACHE = Path(tempfile.gettempdir()) / 'perturb_eval_roms'   # patched ROM copies stay out of the repo
COLUMNS = ['model', 'ckpt', 'level', 'family', 'condition', 'strength', 'trial', 'seed',
           'completed', 'max_x', 'progress', 'steps', 'timeout']

# ---------------------------------------------------------------------------------------------- ROM patching
# The course ROM keeps 1-1's layout as SMB1 area objects (2 bytes each, ends with 0xFD) and its enemies as
# enemy objects (2 bytes, 3 for an area pointer, ends with 0xFF). Byte 1 = column (high nibble), row (low nibble);
# byte 2 bit 7 = "next page". Edits change values in place and never add bytes, so no other level moves.
BASE_ROM_MD5 = '9e1a6e778a231091060ba5e9029b9a2f'
LEVEL_DATA = bytes.fromhex('5021078147245700')   # header + first objects of 1-1's area data
ENEMY_DATA = bytes.fromhex('1ec2006b068b86')     # first entries of 1-1's enemy data
SINGLE_ENEMIES = (0x00, 0x02, 0x03, 0x06)        # green koopa, buzzy beetle, red koopa, goomba
GROUP_ENEMIES = (0x37, 0x38, 0x3B, 0x3C)         # 2 or 3 goombas, 2 or 3 green koopas


def base_rom() -> bytes:
    from nes_py import fastmario
    rom = (Path(fastmario.__file__).with_name('fastmario_data') / 'downsample.nes').read_bytes()
    if hashlib.md5(rom).hexdigest() != BASE_ROM_MD5:
        sys.exit('unexpected course ROM: the 1-1 offsets below were checked for nes_py 9.0.1+cs224f26.4 only')
    return rom


def _find_once(rom, pattern):
    at = rom.find(pattern)
    assert at >= 0 and rom.find(pattern, at + 1) < 0, 'level data not found exactly once'
    return at


def level_objects(rom):
    """[(offset, page, column, row)] for 1-1's area objects (after the 2-byte header)."""
    i, page, out = _find_once(rom, LEVEL_DATA) + 2, 0, []
    while rom[i] != 0xFD:
        if rom[i + 1] & 0x80:
            page += 1
        if rom[i] & 15 == 0xD and not rom[i + 1] & 0x40:   # page-select object
            page = rom[i + 1] & 0x1F
        out.append((i, page, rom[i] >> 4, rom[i] & 15))
        i += 2
    return out


def enemy_objects(rom):
    """[(offset, page, column, row)] for 1-1's enemies (area pointers and page selects skipped)."""
    i, page, out = _find_once(rom, ENEMY_DATA), 0, []
    while rom[i] != 0xFF:
        row = rom[i] & 15
        if rom[i + 1] & 0x80:
            page += 1
        if row == 0xE:                    # area pointer, 3 bytes
            i += 3
            continue
        if row == 0xF:                    # page select
            page = rom[i + 1] & 0x1F
        else:
            out.append((i, page, rom[i] >> 4, row))
        i += 2
    return out


def _shift_columns(rom, objs, rng, max_shift):
    """Move each object by up to max_shift columns within its page, keeping the order inside the page."""
    for page in sorted({o[1] for o in objs}):
        group = [o for o in objs if o[1] == page]
        cols = sorted(int(np.clip(o[2] + rng.integers(-max_shift, max_shift + 1), 0, 15)) for o in group)
        for (off, _, _, row), col in zip(group, cols):
            rom[off] = col << 4 | row


def _edit_enemies(rom, rng):
    enemies = enemy_objects(rom)
    for off, _, _, _ in enemies:
        kind = rom[off + 1] & 0x3F
        pool = GROUP_ENEMIES if kind in GROUP_ENEMIES else SINGLE_ENEMIES
        rom[off + 1] = rom[off + 1] & 0xC0 | int(rng.choice(pool))
    _shift_columns(rom, enemies, rng, 3)


def _edit_pipes(rom, rng):
    objs = level_objects(rom)
    pipes = [o for o in objs if o[3] < 0xC and rom[o[0] + 1] >> 4 & 7 == 7]
    for off, _, _, _ in pipes:                    # height h in 2..4 (1-1's own range), bottom stays on the ground
        h = int(rng.integers(2, 5))
        rom[off] = rom[off] & 0xF0 | (11 - h)
        rom[off + 1] = rom[off + 1] & 0xF8 | (h - 1)
    for k, (off, page, col, row) in enumerate(objs):   # move pipes, staying between their neighbours in the page
        if (off, page, col, row) not in pipes:
            continue
        same = [rom[o[0]] >> 4 for o in objs if o[1] == page and o[0] != off]   # current columns
        lo = max([c for c in same if c <= col], default=0)
        hi = min([c for c in same if c >= col], default=15)
        new = int(np.clip(col + rng.integers(-2, 3), lo, hi))
        rom[off] = new << 4 | rom[off] & 15


def _edit_gaps(rom, rng):
    for off, _, _, row in level_objects(rom):
        if row == 0xC and rom[off + 1] & 0x70 == 0:   # hole object, width = low nibble + 1
            width = min((rom[off + 1] & 15) + 1 + int(rng.integers(1, 3)), 5)
            rom[off + 1] = rom[off + 1] & 0xF0 | (width - 1)


EDITS = {'enemies': (_edit_enemies,), 'pipes': (_edit_pipes,), 'gaps': (_edit_gaps,),
         'combined': (_edit_enemies, _edit_pipes, _edit_gaps)}


def patched_rom(family: str, seed: int) -> bytes:
    rom = bytearray(base_rom())
    rng = np.random.default_rng([FAMILIES.index(family), seed])
    for edit in EDITS[family]:
        edit(rom, rng)
    return bytes(rom)


def rom_path(family: str, seed: int, cache: Path) -> str:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f'{LEVEL}_{family}_s{seed}.nes'
    data = patched_rom(family, seed)
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)
    return str(path)

# ------------------------------------------------------------------------------------------ environment, play


def make_eval_env(actions, rom=None, noop_max=0, drop=0.0, render=False):
    """mario_env.make_env('1-1', one_stage=True, shaped=False), plus a ROM path, start delays and frame drops."""
    import gymnasium as gym
    from nes_py.course_state import CourseFrameStack
    from nes_py.fastmario import FastMarioEnv
    from mario_env import validate_actions

    class FrameDrop(gym.Wrapper):
        """With probability q the new frame is dropped: the agent sees the previous frame again (below the stack)."""
        def __init__(self, env, q):
            super().__init__(env)
            self.q, self.rng, self.last = q, np.random.default_rng(0), None

        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            self.last = obs
            return obs, info

        def step(self, action):
            obs, r, term, trunc, info = self.env.step(action)
            if self.rng.random() >= self.q:
                self.last = obs
            return self.last, r, term, trunc, info

    env = FastMarioEnv(actions=validate_actions(actions), target=(1, 1), native_grayscale=True, native_resize=True,
                       skip_hidden_pixels=not render, native_frameskip=True, course_reward=True, shaped=False,
                       uint8_observation=True, skip_animations=True, render_mode=None, fast_ppu=True,
                       rom_path=rom, noop_max=noop_max)
    if drop:
        env = FrameDrop(env, drop)
    return CourseFrameStack(env, stack_size=4, padding_type='reset')


def play(env, policy, family, strength, seed, max_steps):
    """One game. Same loop as ml_eval.LevelEvaluator.play, with the action perturbations applied in between."""
    from mario_env import StageTracker
    rng = np.random.default_rng([zlib.crc32(f'{family}_{strength}'.encode()), seed])
    if family == 'drop':
        env.env.rng = np.random.default_rng([zlib.crc32(b'drop'), seed])
    obs, info = env.reset(seed=seed) if family == 'delay' else env.reset()
    policy.reset()
    tracker, executed = StageTracker(info), 0
    start, max_x, steps, done = tracker.stage, 0, 0, False
    n_actions = len(policy.actions)
    while not done and steps < max_steps:
        chosen = int(policy.act(np.asarray(obs)))
        u, random_action = rng.random(), int(rng.integers(n_actions))   # drawn every step: same stream for all models
        if family == 'sticky' and steps > 0 and u < strength:
            chosen = executed
        elif family == 'noise' and u < strength:
            chosen = random_action
        executed = chosen
        if hasattr(policy, 'prev_action'):
            policy.prev_action = executed
        obs, _, terminated, truncated, info = env.step(executed)
        done = terminated or truncated
        steps += 1
        tracker.update(info)
        if tracker.stage == start:
            max_x = max(max_x, tracker.max_x)
    return dict(completed=int(tracker.cleared > 0), max_x=int(max_x), steps=steps, timeout=int(not done))


def level_length() -> int:
    return int(json.loads((Path(__file__).with_name('ml_level_lengths.json')).read_text())[LEVEL])


def run_conditions(ckpt, name, conditions, cache, device='cpu'):
    """All games of the given conditions for one checkpoint; returns CSV rows."""
    import torch
    from agent import load_policy
    from ml_eval import DEFAULT_MAX_STEPS
    torch.set_num_threads(1)
    policy, length, rows = load_policy(ckpt, device=device), level_length(), []
    for cond, family, strength in conditions:
        if family in FAMILIES:
            env, seeds = make_eval_env(policy.actions, rom=rom_path(family, strength, cache)), [strength]
        else:
            env = make_eval_env(policy.actions, noop_max=strength if family == 'delay' else 0,
                                drop=strength if family == 'drop' else 0.0)
            seeds = VARIANT_SEEDS if family == 'original' else TRIAL_SEEDS
        for trial, seed in enumerate(seeds, 1):
            res = play(env, policy, family, strength, seed, DEFAULT_MAX_STEPS)
            rows.append(dict(model=name, ckpt=str(ckpt), level=LEVEL, family=family, condition=cond,
                             strength=strength, trial=trial, seed=seed,
                             progress=round(100 * min(res['max_x'] / length, 1.0), 2), **res))
        env.close()
    return rows


def _job(args):
    return run_conditions(*args)

# --------------------------------------------------------------------------------------------------- summary


def summarize(paths):
    rows = []
    for p in paths:
        for f in ([p] if p.is_file() else sorted(p.glob('*.csv'))):
            with open(f, newline='') as fh:
                rows += [r for r in csv.DictReader(fh) if 'condition' in r]
    if not rows:
        sys.exit('no result rows found')
    stats = {}
    for r in rows:
        stats.setdefault((r['model'], r['condition']), []).append((float(r['completed']), float(r['max_x']),
                                                                    float(r['progress'])))
    order = {c[0]: i for i, c in enumerate(CONDITIONS)}
    print(f'{"model":34s} {"condition":14s} {"n":>3s} {"compl%":>7s} {"max_x":>7s} {"progress%":>12s} '
          f'{"d_compl":>8s} {"d_prog":>7s}')
    for model in sorted({k[0] for k in stats}):
        base = np.array(stats.get((model, 'original'), [(np.nan,) * 3])).mean(0)
        for cond in sorted({k[1] for k in stats if k[0] == model}, key=lambda c: order.get(c, 99)):
            a = np.array(stats[(model, cond)])
            c, x, p = 100 * a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean()
            print(f'{model:34s} {cond:14s} {len(a):3d} {c:7.1f} {x:7.0f} {p:6.1f}±{a[:, 2].std():4.1f} '
                  f'{c - 100 * base[0]:+8.1f} {p - base[2]:+7.1f}')
        fams = {}
        for cond in stats:
            if cond[0] == model and cond[1] != 'original':
                fams.setdefault(next(c[1] for c in CONDITIONS if c[0] == cond[1]), []).extend(stats[cond])
        for fam, vals in fams.items():
            a = np.array(vals)
            print(f'{model:34s} {"ALL " + fam:14s} {len(a):3d} {100 * a[:, 0].mean():7.1f} {a[:, 1].mean():7.0f} '
                  f'{a[:, 2].mean():6.1f}±{a[:, 2].std():4.1f} {100 * (a[:, 0].mean() - base[0]):+8.1f} '
                  f'{a[:, 2].mean() - base[2]:+7.1f}')
        print()

# ------------------------------------------------------------------------- modified levels: pictures, beatable

# Macros of the action list COURSE_MOVEMENT: 0 NOOP, 1 right, 2 right+A, 3 right+B, 4 right+A+B, 6 left.
_MACROS = ([[3] + [4] * k for k in (3, 6, 10, 16)] + [[3] * k for k in (3, 8)] + [[1] + [2] * k for k in (4, 10)]
           + [[0] * 6, [6] * 4, [3] + [6] * 3 + [4] * 8])


def solve(env, budget=3000):
    """Best-first search over action macros (with emulator snapshots): (cleared, furthest x, action path)."""
    def run(seq):
        for a in seq:
            _, _, term, trunc, info = env.step(a)
            if term or trunc:
                return info, True
        return info, False
    _, info = env.reset()
    count, seen, best, best_path, n = itertools.count(), set(), 0, [], 0
    heap = [(-info['x_pos'], next(count), env.snapshot(), [])]
    while heap and n < budget:
        _, _, snap, path = heapq.heappop(heap)
        n += 1
        for seq in _MACROS:
            env.restore(snap)
            info, done = run(seq)
            if done:
                if info.get('flag_get'):
                    return True, int(info['x_pos']), path + seq
                continue
            key = (info['x_pos'] // 4, info['y_pos'] // 8, int(env.unwrapped.ram[0x57]))
            if key not in seen:
                seen.add(key)
                if info['x_pos'] > best:
                    best, best_path = int(info['x_pos']), path + seq
                heapq.heappush(heap, (-info['x_pos'], next(count), env.snapshot(), path + seq))
    return False, best, best_path


def show_levels(out: Path):
    """For `original` and every structural variant: is it beatable (search), and a picture of the whole level."""
    from PIL import Image
    from nes_py.fastmario import COURSE_MOVEMENT
    out.mkdir(parents=True, exist_ok=True)
    actions = [list(a) for a in COURSE_MOVEMENT]
    for family, seed in [('original', 0)] + [(f, s) for f in FAMILIES for s in VARIANT_SEEDS]:
        rom = None if family == 'original' else rom_path(family, seed, ROM_CACHE)
        env = make_eval_env(actions, rom=rom, render=True)
        ok, x, path = solve(env)
        env.reset()
        base, strip = env.unwrapped, np.zeros((240, 3500, 3), np.uint8)
        for a in [None] + path:                      # replay the path and paste each frame at the camera position
            if a is not None and any(env.step(a)[2:4]):
                break
            cam = int(base.ram[0x071A]) * 256 + int(base.ram[0x071C])
            if cam + 256 <= strip.shape[1]:
                strip[:, cam:cam + 256] = np.asarray(base.screen)
        name = 'original' if family == 'original' else f'{family}_s{seed}'
        Image.fromarray(strip).save(out / f'{name}.png')
        print(f'{name:14s} beatable={ok!s:5s} furthest_x={x}')
        env.close()

# ----------------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ckpts', nargs='*', type=Path)
    ap.add_argument('--name', nargs='*', help='model names (default: checkpoint folder name)')
    ap.add_argument('--out', type=Path, default=Path('results_perturb'))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--only', help='comma-separated families, e.g. sticky,noise (default: all)')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--summary', nargs='*', type=Path)
    ap.add_argument('--levels', type=Path)
    ap.add_argument('--check', type=Path)
    args = ap.parse_args()

    if args.summary is not None:
        return summarize(args.summary or [args.out])
    if args.levels:
        return show_levels(args.levels)
    if args.check:
        from agent import load_policy
        from ml_eval import LevelEvaluator
        policy = load_policy(args.check)
        ref = LevelEvaluator([LEVEL], policy.actions).play(policy, LEVEL)
        got = run_conditions(args.check, 'check', CONDITIONS[:1], ROM_CACHE)
        same = all({k: r[k] for k in ref} == ref for r in got)
        print('ml_eval:', ref, '\nperturb_eval original x5:', [{k: r[k] for k in ref} for r in got])
        sys.exit(0 if same else 'MISMATCH')
    if not args.ckpts:
        ap.error('give checkpoints, or --summary/--levels/--check')
    names = args.name or [c.parent.name if c.stem == 'final' else f'{c.parent.name}_{c.stem}' for c in args.ckpts]
    if len(names) != len(args.ckpts):
        ap.error('--name needs one name per checkpoint')
    only = set(args.only.split(',')) | {'original'} if args.only else None
    conds = [c for c in CONDITIONS if only is None or c[1] in only]
    args.out.mkdir(parents=True, exist_ok=True)
    for ckpt, name in zip(args.ckpts, names):
        dest = args.out / f'{name}.csv'
        if dest.exists() and not args.overwrite:
            sys.exit(f'{dest} exists; use --overwrite or another --name')
        jobs = [(ckpt, name, [c], ROM_CACHE) for c in conds]
        if args.workers > 1:
            import multiprocessing as mp
            with mp.get_context('spawn').Pool(args.workers) as pool:
                rows = [r for part in pool.map(_job, jobs) for r in part]
        else:
            rows = [r for job in jobs for r in _job(job)]
        with open(dest, 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f'wrote {dest} ({len(rows)} games)')
    summarize([args.out / f'{n}.csv' for n in names])


if __name__ == '__main__':
    main()
