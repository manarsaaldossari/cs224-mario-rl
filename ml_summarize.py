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
    --csv FILE    also write the table in long format
    --lengths     print the level lengths used for normalization

Each cell is "progress ± std (completion)": mean normalized progress (%) over the column's levels, averaged over
seeds (± std over seeds), followed by the completion rate (%). Only greedy games are used.
Normalized progress = max_x / level length, capped at 100%. A level's length is the max_x of any completed game on
it (over all rows read). If no run has ever completed the level, the largest max_x seen is used instead and the
level is marked provisional (*). Lengths can be pinned in ml_level_lengths.json, e.g. {"1-1": 3161}; pinned levels
listed under its "_provisional" key stay marked provisional. The pinned file keeps the % comparable across result
folders. It was built from every run (PDF round, CDF round, reference policies) with
    python ml_summarize.py results_multilevel results_multilevel_pdf results_multilevel_eval --write-lengths
Run names "<experiment>_seed<N>" are grouped by experiment. Standard library only.
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import ml_levels as L

REQUIRED = {"run", "step", "level", "game", "completed", "max_x"}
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


def level_lengths(rows, pinned_path=Path("ml_level_lengths.json")):
    completed, seen = defaultdict(float), defaultdict(float)
    for r in rows:
        seen[r["level"]] = max(seen[r["level"]], r["max_x"])
        if r["completed"]:
            completed[r["level"]] = max(completed[r["level"]], r["max_x"])
    pinned = json.loads(pinned_path.read_text()) if pinned_path and pinned_path.exists() else {}
    pinned_prov = set(pinned.pop("_provisional", []))
    lengths, provisional = {}, set()
    for level in seen:
        if level in pinned:
            lengths[level] = float(pinned[level])
            if level in pinned_prov:
                provisional.add(level)
        elif completed.get(level):
            lengths[level] = completed[level]
        else:
            lengths[level] = max(seen[level], 1.0)
            provisional.add(level)
    return lengths, provisional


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


def summarize(rows, mode, step=None, only=None):
    greedy = [r for r in rows if r["game"] == "greedy"]
    lengths, provisional = level_lengths(rows)
    by_run = defaultdict(list)
    for r in greedy:
        by_run[r["run"]].append(r)

    # per run: pick the eval step, then per column average over the levels it evaluated
    per_exp = defaultdict(lambda: defaultdict(list))        # exp -> column -> [(progress, completion) per seed]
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
            prog = [min(1.0, at_step[lvl]["max_x"] / lengths[lvl]) for lvl in levels]
            comp = [at_step[lvl]["completed"] for lvl in levels]
            per_exp[exp][col].append((100 * sum(prog) / len(prog), 100 * sum(comp) / len(comp)))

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
    return table, [c for c, _ in cols], order, lengths, provisional, used_step


def print_table(table, cols, order, provisional, mode):
    cell = {(r["experiment"], r["column"]): r for r in table}
    col_label = {c: c + ("*" if mode == "level" and c in provisional else "") for c in cols}
    width = max(16, *(len(c) + 2 for c in cols))
    print(f"{'experiment':<16}{'seeds':>6}  " + "".join(f"{col_label[c]:>{width}}" for c in cols))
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
    parser.add_argument("--lengths", action="store_true", help="print level lengths used for normalization")
    parser.add_argument("--write-lengths", action="store_true",
                        help="recompute lengths from the given paths only and pin them in ml_level_lengths.json")
    args = parser.parse_args()

    files = find_csvs(args.paths)
    if not files:
        sys.exit("no evaluation CSVs found")
    rows = load_rows(files)
    if args.write_lengths:
        lengths, provisional = level_lengths(rows, pinned_path=None)
        pinned = {lvl: round(lengths[lvl]) for lvl in L.EVAL_LEVELS if lvl in lengths}
        pinned["_provisional"] = sorted(provisional)
        Path("ml_level_lengths.json").write_text(json.dumps(pinned, indent=1) + "\n")
        print(f"wrote ml_level_lengths.json ({len(pinned) - 1} levels, {len(provisional)} provisional)")
    only = set(args.only.split(",")) if args.only else None
    table, cols, order, lengths, provisional, used_step = summarize(rows, args.by, args.step, only)

    steps = sorted({s for s in used_step.values()})
    print(f"{len(files)} files, {len(used_step)} runs, eval step(s): "
          f"{', '.join('final' if s == FINAL else str(int(s)) for s in steps)}")
    print(f"cells: normalized progress % mean±std over seeds (completion %), greedy games, by {args.by}\n")
    print_table(table, cols, order, provisional, args.by)
    if provisional:
        print(f"\n* provisional length (never completed): {' '.join(sorted(provisional))}")
    if args.lengths:
        print("\nlevel lengths: " + "  ".join(f"{lvl}={lengths[lvl]:.0f}{'*' if lvl in provisional else ''}"
                                             for lvl in L.EVAL_LEVELS if lvl in lengths))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
