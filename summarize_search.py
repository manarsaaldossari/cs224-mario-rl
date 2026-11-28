"""One table for a search: distillation quality, eval performance, training return, clipping.

Usage:  python summarize_search.py results_overnight            # sorted by mean stages over the last 5 evals
        python summarize_search.py results_overnight --csv out.csv

Columns
  agree / MAE  distillation greedy-action agreement and Q error vs pretrained.pt (from the log; HL-Gauss only)
  st0          stages cleared by the greedy game at step 0 (the starting policy; pretrained.pt clears 2)
  mean5 / last5  eval_stages_mean (greedy + epsilon games) over all evals / over the last 5 evals
  greedy2%     share of evals whose greedy game cleared 2+ stages
  ret_last     mean training-episode return in the last eval window
  clip lo/hi   mean share of TD targets below/above the bin support over training
Stdlib only, so it runs with any python3.
"""
import csv
import glob
import math
import re
import sys
from pathlib import Path


def fnum(x):
    try:
        v = float(x)
        return v if not math.isnan(v) else None
    except (TypeError, ValueError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def distill_info(run_name):
    logs = sorted(glob.glob(f"logs/**/{run_name}_*.out", recursive=True))
    if not logs:
        return None, None
    m = re.search(r"agreement=([\d.]+)%.*?Q MAE=([\d.]+)", Path(logs[-1]).read_text(errors="replace"))
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def summarize(run_dir):
    rows = list(csv.DictReader(open(run_dir / "progress.csv")))
    if not rows:
        return None
    evals = rows[1:]
    stages_mean = [fnum(r.get("eval_stages_mean")) for r in evals]
    greedy = [fnum(r["stages_cleared"]) for r in evals]
    agree, mae = distill_info(run_dir.name)
    return {
        "run": run_dir.name.removesuffix("_seed1"),
        "step": int(rows[-1]["step"]),
        "done": (run_dir / "final.pt").exists(),
        "agree": agree, "MAE": mae,
        "st0": fnum(rows[0]["stages_cleared"]),
        "mean5": mean(stages_mean), "last5": mean(stages_mean[-5:]),
        "greedy2%": 100 * mean([1.0 if (g or 0) >= 2 else 0.0 for g in greedy]) if greedy else None,
        "ret_last": fnum(rows[-1].get("train_return_mean")),
        "clip_lo%": 100 * m if (m := mean([fnum(r.get("clip_low_frac")) for r in evals])) is not None else None,
        "clip_hi%": 100 * m if (m := mean([fnum(r.get("clip_high_frac")) for r in evals])) is not None else None,
    }


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    return f"{v:.{nd}f}"


def find_run_dirs(root):
    """Return all run directories under root that contain progress.csv.
    Handles both flat layouts (root/run/progress.csv) and one extra level of
    nesting (root/group/run/progress.csv) so that e.g.
      results_fromscratch/hlgauss   covers all sweep sub-folders at once."""
    dirs = []
    for d in sorted(root.glob("*/")):
        if (d / "progress.csv").exists():
            dirs.append(d)
        else:
            # one extra level (group sub-folder)
            for dd in sorted(d.glob("*/")):
                if (dd / "progress.csv").exists():
                    dirs.append(dd)
    return dirs


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results_overnight")
    out = [s for d in find_run_dirs(root) if (s := summarize(d))]
    out.sort(key=lambda s: (s["last5"] is None, -(s["last5"] or 0), -(s["ret_last"] or 0)))
    cols = ["run", "step", "done", "agree", "MAE", "st0", "mean5", "last5", "greedy2%", "ret_last", "clip_lo%", "clip_hi%"]
    nd = {"agree": 1, "ret_last": 0, "greedy2%": 0, "st0": 0, "clip_lo%": 3, "clip_hi%": 3}
    table = [[fmt(s[c], nd.get(c, 2)) if c != "run" else s[c] for c in cols] for s in out]
    widths = [max(len(c), *(len(r[i]) for r in table)) if table else len(c) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in table:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)))
    print(f"\n{len(out)} runs, sorted by last5 (mean stages over the last 5 evals, greedy + epsilon games).")
    if "--csv" in sys.argv:
        path = sys.argv[sys.argv.index("--csv") + 1]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(out)
        print("Wrote", path)


if __name__ == "__main__":
    main()
