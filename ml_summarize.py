"""Result tables for the multi-level study, built from per-level evaluation rows.

Reads every CSV with the ml_eval.EVAL_COLUMNS header found in the given files and folders (recursively): the
eval_levels.csv of training runs and the CSVs written by ml_eval.py (reference policies, other members' models).

Usage:
    python ml_summarize.py results_multilevel                          # Table A: per test category (default)
    python ml_summarize.py results_multilevel results_multilevel_eval  # include references / other checkpoints
    python ml_summarize.py results_multilevel --by type                # Table B: type-transfer matrix (held-out levels)
    python ml_summarize.py results_multilevel --by era                 # Table C: era matrix (ERA_MATRIX levels)
    python ml_summarize.py results_multilevel --by level               # every level separately
    python ml_summarize.py results_multilevel --only s_run,s_run_base,gen_hl,gen_base   # Table D rows
Options:
    --step N      use the evaluation at training step N instead of the last one
    --metric distance   pixels from the start instead of % of the course
    --csv FILE    also write the table in long format

Each cell is "value ± std (completion)": the mean over the column's levels, averaged over seeds (± std over seeds),
followed by the completion rate (%). Only greedy games are used. Two metrics (--metric), both defined exactly as in
the group's shared evaluation script (Evaluate_Mario_IMPALA_checkpoints.py, see ml_eval_course.py):
    distance  = max_x - start x (40 on every level), in pixels
    progress  = distance / (flagpole or axe x - start x), capped at 100%; 100% if the level was completed
The flagpole/axe x of each level comes from the course ROM (COURSE_END below). Pipe levels (1-2, 2-2, 4-2, 7-2) end
on a surface area after an exit pipe; their course length is the pipe x plus the surface part, as in the shared script.
max_x is the furthest point reached, not the x at death (a level's progress is how far Mario got).
Run names "<experiment>_seed<N>" are grouped by experiment. Standard library only.
"""
import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import ml_levels as L

REQUIRED = {"run", "step", "level", "game", "completed", "max_x"}

# Copied from the shared script (Evaluate_Mario_IMPALA_checkpoints.py) so this file stays standard library only.
START_X = 40                     # x at reset, the same on every level
_STAGES = [f"{w}-{l}" for w in range(1, 9) for l in range(1, 5)]
FINISH_X = dict(zip(_STAGES, (
    3168, 3168, 2432, 2256, 3200, 3168, 3600, 2256,
    3200, 3344, 2416, 2256, 3600, 3168, 2352, 2768,
    3184, 3200, 2432, 2256, 2976, 3456, 2672, 2256,
    2864, 3168, 3600, 3280, 6016, 3456, 3424, 4816,
)))
PIPE_EXIT_X = {"1-2": 2656, "2-2": 3024, "4-2": 2992, "7-2": 3024}
SURFACE_ENTRY_X = 11 * 256
COURSE_END = {s: FINISH_X[s] if s not in PIPE_EXIT_X else PIPE_EXIT_X[s] + FINISH_X[s] - SURFACE_ENTRY_X
              for s in _STAGES}
FINAL = float("inf")      # step label "final" (ml_eval.py on final.pt) sorts after every numeric step


def find_csvs(paths):
    files = []
    for p in map(Path, paths):
        candidates = [p] if p.is_file() else sorted(p.rglob("*.csv"))
        for f in candidates:
            with open(f, newline="") as fh:
                header = next(csv.reader(fh), [])
            if REQUIRED <= set(header):
                files.append(f)
    return files


def load_rows(files):
    rows = []
    for f in files:
        for r in csv.DictReader(open(f, newline="")):
            r["step"] = FINAL if r["step"] == "final" else float(r["step"])
            r["completed"], r["max_x"] = int(r["completed"]), float(r["max_x"])
            rows.append(r)
    return rows


def distance(row):
    """Pixels travelled from the start, as in the shared script. On a pipe level, x on the surface area after
    the exit pipe (raw x >= SURFACE_ENTRY_X) is mapped onto the course; a completed game counts the full course."""
    level, x = row["level"], row["max_x"]
    if row["completed"]:
        return COURSE_END[level] - START_X
    if level in PIPE_EXIT_X:
        x = PIPE_EXIT_X[level] + x - SURFACE_ENTRY_X if x >= SURFACE_ENTRY_X else min(x, PIPE_EXIT_X[level])
    return max(0.0, min(x, COURSE_END[level]) - START_X)


def progress(row):
    return 1.0 if row["completed"] else distance(row) / (COURSE_END[row["level"]] - START_X)


def split_run(run):
    m = re.fullmatch(r"(.+)_seed(\d+)", run)
    return (m.group(1), int(m.group(2))) if m else (run, 0)


def columns_for(mode):
    """Ordered (column name, level filter) pairs. Filters get (level, experiment)."""
    heldout = set(L.HELDOUT_LEVELS)
    if mode == "category":
        def own(level, exp):
            known = exp in L.EXPERIMENTS or exp in L.REPRO
            return known and level in L.spec(exp)["train"]
        return [("own_train", own)] + [(c, (lambda c: lambda lvl, e: L.category(lvl) == c)(c))
                                       for c in ("val", "unseen", "novel_enemy", "remake")]
    if mode == "type":
        return [(t, (lambda t: lambda lvl, e: lvl in heldout and L.level_type(lvl) == t)(t))
                for t in ("run", "athletic", "castle", "underwater")]
    if mode == "era":
        return [(era, (lambda lv: lambda lvl, e: lvl in lv)(set(levels))) for era, levels in L.ERA_MATRIX.items()] + \
               [("5-3/5-4", lambda lvl, e: lvl in ("5-3", "5-4"))]
    if mode == "split":
        return [(s, (lambda s: lambda lvl, e: L.split(lvl) == s)(s)) for s in ("train", "val", "test")]
    if mode == "level":
        return [(lvl, (lambda x: lambda lvl, e: lvl == x)(lvl)) for lvl in L.EVAL_LEVELS]
    raise ValueError(mode)


def mean_std(xs):
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, sd


def summarize(rows, mode, step=None, only=None, metric="progress"):
    greedy = [r for r in rows if r["game"] == "greedy"]
    by_run = defaultdict(list)
    for r in greedy:
        by_run[r["run"]].append(r)

    # per run: pick the eval step, then per column average over the levels it evaluated
    per_exp = defaultdict(lambda: defaultdict(list))        # exp -> column -> [(value, completion) per seed]
    used_step = {}
    cols = columns_for(mode)
    for run, run_rows in by_run.items():
        exp, _seed = split_run(run)
        if only and exp not in only:
            continue
        target = step if step is not None else max(r["step"] for r in run_rows)
        at_step = {r["level"]: r for r in run_rows if r["step"] == target}
        if not at_step:
            continue
        used_step[run] = target
        for col, keep in cols:
            levels = [lvl for lvl in at_step if keep(lvl, exp)]
            if not levels:
                continue
            prog = [100 * progress(at_step[lvl]) if metric == "progress" else distance(at_step[lvl])
                    for lvl in levels]
            comp = [at_step[lvl]["completed"] for lvl in levels]
            per_exp[exp][col].append((sum(prog) / len(prog), 100 * sum(comp) / len(comp)))

    known = list(L.REPRO) + list(L.EXPERIMENTS)
    order = [e for e in known if e in per_exp] + sorted(e for e in per_exp if e not in known)
    table = []
    for exp in order:
        for col, _ in cols:
            vals = per_exp[exp].get(col, [])
            pm, ps = mean_std([v[0] for v in vals])
            cm, cs = mean_std([v[1] for v in vals])
            table.append(dict(experiment=exp, column=col, n_seeds=len(vals),
                              progress_mean=pm, progress_std=ps, completion_mean=cm, completion_std=cs))
    return table, [c for c, _ in cols], order, used_step


def print_table(table, cols, order):
    cell = {(r["experiment"], r["column"]): r for r in table}
    width = max(16, *(len(c) + 2 for c in cols))
    print(f"{'experiment':<16}{'seeds':>6}  " + "".join(f"{c:>{width}}" for c in cols))
    for exp in order:
        n = max((cell[(exp, c)]["n_seeds"] for c in cols if (exp, c) in cell), default=0)
        line = f"{exp:<16}{n:>6}  "
        for c in cols:
            r = cell.get((exp, c))
            if not r or r["progress_mean"] is None:
                text = "-"
            else:
                text = f"{r['progress_mean']:.0f}±{r['progress_std']:.0f} ({r['completion_mean']:.0f})"
            line += f"{text:>{width}}"
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="result folders and/or CSV files")
    parser.add_argument("--by", default="category", choices=["category", "type", "era", "split", "level"])
    parser.add_argument("--step", type=float, help="evaluation step to use (default: last per run)")
    parser.add_argument("--only", help="comma-separated experiments to show")
    parser.add_argument("--csv", help="write the table in long format")
    parser.add_argument("--metric", default="progress", choices=["progress", "distance"],
                        help="progress: %% of the course (default); distance: pixels from the start")
    args = parser.parse_args()

    files = find_csvs(args.paths)
    if not files:
        sys.exit("no evaluation CSVs found")
    rows = load_rows(files)
    only = set(args.only.split(",")) if args.only else None
    table, cols, order, used_step = summarize(rows, args.by, args.step, only, args.metric)

    steps = sorted({s for s in used_step.values()})
    print(f"{len(files)} files, {len(used_step)} runs, eval step(s): "
          f"{', '.join('final' if s == FINAL else str(int(s)) for s in steps)}")
    unit = "progress % of the course" if args.metric == "progress" else "distance in px from the start"
    print(f"cells: {unit}, mean±std over seeds (completion %), greedy games, by {args.by}\n")
    print_table(table, cols, order)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
