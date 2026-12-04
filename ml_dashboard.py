"""Experiment dashboard: one self-contained HTML page built from the tracked result CSVs.

Reads the per-run files that git carries (config.yaml, eval_levels.csv, progress.csv, level_stats.csv and any
per-family logs such as plr_levels.csv), normalizes evaluation progress exactly as ml_summarize.py does (pinned
lengths from ml_level_lengths.json, greedy games only), embeds everything as JSON in ml_dashboard_template.html and
writes one offline HTML file. All aggregation (mean +- std over seeds, per split / category / type / era / level, any
evaluation step) happens in the page, with ml_summarize.py's rules.

Usage (from the repo root, any Python >= 3.9, standard library only):
    python ml_dashboard.py                      # writes reports/experiments_dashboard.html
    python ml_dashboard.py --verify             # also check the embedded data against ml_summarize.summarize()
    python ml_dashboard.py --out other.html

Extending (a new method or sweep): add a Family to FAMILIES (where its runs live, how to label a group from its config) and,
for a new per-run log file, a Log to LOGS. "per_step" logs have a `step` column; "per_level" logs have `step` and
`level` columns. Every numeric column is embedded and becomes selectable in the page; nothing else needs changing.
Test levels are in the data but hidden in the page until the viewer unlocks them (selection uses validation only).
"""
import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ml_levels as L          # noqa: E402  (split, types, eras: never hard-coded here)
import ml_summarize as S       # noqa: E402  (normalization and grouping: the reference logic)

TEMPLATE = ROOT / "ml_dashboard_template.html"
DEFAULT_OUT = ROOT / "reports" / "experiments_dashboard.html"
PLACEHOLDER = "/*__DASHBOARD_DATA__*/null"


# ---------------------------------------------------------------------------------------------------------------
# Registry: experiment families and per-run log files
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Family:
    id: str
    label: str
    root: str                                   # result folder, relative to the repo root
    groups: Optional[list] = None               # experiment groups to include (None = every group in root)
    match: Callable[[str], bool] = lambda g: True
    params: Callable[[dict], dict] = lambda cfg: {}         # config -> {name: value}, shown in labels and tables
    name: Callable[[str, dict], str] = lambda g, p: g       # (group id, params) -> display label
    short: Optional[Callable[[str, dict], str]] = None      # compact label for narrow places (default: name)
    order: Callable[[dict], tuple] = lambda p: ()           # sort key of a group's params (default: by group id)
    hue: Callable[[dict], tuple] = lambda p: ()             # groups with equal hue(params) share a colour ...
    style: Callable[[dict], object] = lambda p: None        # ... and are told apart by style: first value solid,
                                                            #     second dashed lines / hollow dots


SCORE_NAMES = {"td1": "TD", "gae": "GAE"}               # plr.score -> display name


def _plr_params(cfg):
    plr = cfg.get("multilevel", {}).get("plr", {}) or {}
    return {"β": plr.get("temperature"), "ρ": plr.get("staleness"), "score": SCORE_NAMES.get(plr.get("score"), plr.get("score"))}


def _lr(cfg):
    return {"lr": (cfg.get("agent", {}) or {}).get("lr")}


def fmt_lr(x):
    """1e-4, 2.5e-5 (compact, for labels)."""
    if not isinstance(x, (int, float)):
        return str(x)
    m, e = f"{x:e}".split("e")
    return f"{float(m):g}e{int(e)}"


def _tokens(g):
    return set(g.split("_"))


FAMILIES = [
    Family("baseline", "Step-balanced", "results_multilevel", groups=["gen_hl"], params=lambda c: _lr(c),
           name=lambda g, p: "Step-balanced"),
    Family("plr", "PLR", "results_multilevel_plr", match=lambda g: "plr" in _tokens(g) and "per" not in _tokens(g),
           params=lambda c: {**_plr_params(c), **_lr(c)}, name=lambda g, p: f"PLR {p['score']} β={p['β']} ρ={p['ρ']}",
           short=lambda g, p: f"{p['score']} β={p['β']} ρ={p['ρ']}",
           order=lambda p: (p["score"] != "TD", str(p["score"]), p["β"], p["ρ"]),
           hue=lambda p: (p["β"], p["ρ"]), style=lambda p: p["score"]),
    # PER (prioritized experience replay): compare with gen_hl; PER x PLR: compare with gen_hl_plr (ml_levels.py)
    Family("per", "PER", "results_multilevel_per", match=lambda g: "per" in _tokens(g) and "plr" not in _tokens(g),
           params=_lr, name=lambda g, p: f"PER lr={fmt_lr(p['lr'])}",
           order=lambda p: (-(p["lr"] or 0),), style=lambda p: p["lr"]),
    Family("plr_per", "PLR×PER", "results_multilevel_per", match=lambda g: {"plr", "per"} <= _tokens(g),
           params=lambda c: {**_plr_params(c), **_lr(c)},
           name=lambda g, p: f"PLR×PER β={p['β']} ρ={p['ρ']} lr={fmt_lr(p['lr'])}",
           short=lambda g, p: f"PLR×PER lr={fmt_lr(p['lr'])}",
           order=lambda p: (str(p["score"]), p["β"], p["ρ"], -(p["lr"] or 0)),
           hue=lambda p: (p["β"], p["ρ"], p["score"]), style=lambda p: p["lr"]),
]


@dataclass
class Log:
    file: str
    kind: str                                   # "per_step" | "per_level"
    label: str
    skip: tuple = field(default=())             # columns not to embed


LOGS = [
    Log("progress.csv", "per_step", "Training (progress.csv)",
        skip=("fullgame_stages", "fullgame_max_x")),          # full-game evaluation: not a project criterion
    Log("level_stats.csv", "per_level", "Level sampling (level_stats.csv)"),
    Log("plr_levels.csv", "per_level", "PLR state (plr_levels.csv)"),
    Log("per_stats.csv", "per_step", "PER buffer (per_stats.csv)"),
]


# ---------------------------------------------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------------------------------------------
def parse_simple_yaml(text):
    """The subset ml_train.py writes: nested mappings by indentation, scalars, '- item' lists, '#' comments."""
    def scalar(v):
        v = v.strip()
        if v in ("null", "~", ""):
            return None
        if v in ("true", "false"):
            return v == "true"
        if len(v) > 1 and v[0] == v[-1] and v[0] in "'\"":
            return v[1:-1]
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
        return v

    root = {}
    stack = [(-1, root)]                        # (indent, container)
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    for i, ln in enumerate(lines):
        indent = len(ln) - len(ln.lstrip())
        body = ln.strip()
        item = body.startswith("- ")
        while len(stack) > 1 and (stack[-1][0] > indent or (stack[-1][0] == indent and not
                                  (item and isinstance(stack[-1][1], list)))):   # '- ' items may share the key's indent
            stack.pop()
        parent = stack[-1][1]
        if item:
            if isinstance(parent, list):
                parent.append(scalar(body[2:]))
            continue
        key, _, val = body.partition(":")
        if val.strip():
            parent[key.strip()] = scalar(val)
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        child = [] if nxt.strip().startswith("- ") else {}
        parent[key.strip()] = child
        stack.append((indent, child))
    return root


def number(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return int(x) if x.is_integer() and abs(x) < 2 ** 53 else float(f"{x:.6g}")


def read_log(path, kind, skip=()):
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        return None
    cols = [c for c in rows[0] if c not in ("step", "level", *skip)]
    cols = [c for c in cols if any(number(r[c]) is not None for r in rows)]          # numeric columns only
    steps = sorted({number(r["step"]) for r in rows})
    if kind == "per_step":
        by_step = {number(r["step"]): r for r in rows}
        return {"steps": steps, "cols": {c: [number(by_step[s][c]) for s in steps] for c in cols}}
    levels = list(dict.fromkeys(r["level"] for r in rows))
    cell = {(number(r["step"]), r["level"]): r for r in rows}
    return {"steps": steps, "levels": levels,
            "cols": {c: [[number(cell[(s, lv)][c]) if (s, lv) in cell else None for lv in levels]
                         for s in steps] for c in cols}}


def git_state():
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, timeout=10).stdout.strip()
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, timeout=10).stdout.strip()
        return {"commit": rev or None, "branch": branch or None}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "branch": None}


# ---------------------------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------------------------
def discover():
    """[(family, group id, [run dirs])] in registry order, groups sorted by their params."""
    out = []
    for fam in FAMILIES:
        root = ROOT / fam.root
        if not root.is_dir():
            print(f"  (skip family {fam.id}: no folder {fam.root})")
            continue
        groups = {}
        for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "eval_levels.csv").exists()):
            g, seed = S.split_run(d.name)
            if seed == 0 or (fam.groups is not None and g not in fam.groups) or not fam.match(g):
                continue
            groups.setdefault(g, []).append(d)
        order = fam.groups if fam.groups is not None else sorted(groups)
        if fam.groups is None:                  # order by the family's params, read from each group's first config
            def key(g):
                cfg = groups[g][0] / "config.yaml"
                return (fam.order(fam.params(parse_simple_yaml(cfg.read_text()) if cfg.exists() else {})), g)
            order = sorted(order, key=key)
        out += [(fam, g, sorted(groups[g], key=lambda d: S.split_run(d.name)[1])) for g in order if g in groups]
    return out


def build():
    found = discover()
    if not found:
        sys.exit("no runs found")
    eval_files = [d / "eval_levels.csv" for _, _, dirs in found for d in dirs]
    rows = S.load_rows(eval_files)
    lengths, provisional = S.level_lengths(rows, pinned_path=ROOT / "ml_level_lengths.json")
    unpinned = sorted(set(lengths) - set(json.loads((ROOT / "ml_level_lengths.json").read_text())))
    if unpinned:
        print(f"  warning: levels not in ml_level_lengths.json, lengths depend on the runs read: {unpinned}")

    levels = [dict(id=lv, split=L.split(lv), category=L.category(lv), type=L.level_type(lv), era=L.level_era(lv),
                   length=lengths.get(lv), provisional=lv in provisional) for lv in L.EVAL_LEVELS]
    modes = {mode: [[col, [lv for lv in L.EVAL_LEVELS if keep(lv, "__any__")]] for col, keep in S.columns_for(mode)]
             for mode in ("split", "category", "type", "era", "level")}
    # category's first column depends on the experiment's own training levels: the page fills it per group
    modes["category"][0][1] = "__own_train__"

    by_run = {}
    for r in rows:
        if r["game"] == "greedy":
            by_run.setdefault(r["run"], []).append(r)

    groups, runs = [], []
    hues, styles = {}, {}                       # (family, hue key) -> colour slot 1..; family -> [style values]
    for fam, gid, dirs in found:
        g_runs = []
        cfg0 = None
        for d in dirs:
            cfg = parse_simple_yaml((d / "config.yaml").read_text()) if (d / "config.yaml").exists() else {}
            cfg0 = cfg0 or cfg
            name = d.name
            rr = by_run.get(name, [])
            steps = sorted({int(r["step"]) for r in rr})
            prog = {lv: [None] * len(steps) for lv in L.EVAL_LEVELS}
            comp = {lv: [None] * len(steps) for lv in L.EVAL_LEVELS}
            si = {s: i for i, s in enumerate(steps)}
            for r in rr:
                if r["level"] in prog:
                    i = si[int(r["step"])]
                    prog[r["level"]][i] = round(100 * min(1.0, r["max_x"] / lengths[r["level"]]), 6)
                    comp[r["level"]][i] = r["completed"]
            logs = {}
            for log in LOGS:
                if (d / log.file).exists():
                    logs[log.file] = read_log(d / log.file, log.kind, log.skip)
            runs.append(dict(name=name, group=gid, seed=S.split_run(name)[1], root=fam.root,
                             done=(d / "DONE").exists(), steps=steps, prog=prog, comp=comp, logs=logs,
                             config=cfg))
            g_runs.append(len(runs) - 1)
        params = fam.params(cfg0 or {})
        train = (cfg0 or {}).get("multilevel", {}).get("train_levels") or \
            (L.spec(gid)["train"] if gid in L.EXPERIMENTS else L.TRAIN)
        slot, dash = 0, False
        if fam.id != "baseline":
            slot = hues.setdefault((fam.id, fam.hue(params)), len(hues) + 1)
            sv = styles.setdefault(fam.id, [])
            if fam.style(params) not in sv:
                sv.append(fam.style(params))
            dash = sv.index(fam.style(params)) > 0
        groups.append(dict(id=gid, family=fam.id, label=fam.name(gid, params),
                           short=(fam.short or fam.name)(gid, params), params=params, slot=slot, dash=dash,
                           runs=g_runs, train=list(train)))
    if len(hues) > 8:
        print(f"  warning: {len(hues)} colour groups, the palette has 8; groups beyond the 8th are drawn grey")
    for fam_id, sv in styles.items():
        if len(sv) > 2:
            print(f"  warning: family {fam_id} has {len(sv)} style values {sv}; all but the first are dashed")

    return dict(generated=datetime.now().strftime("%Y-%m-%d %H:%M"), git=git_state(),
                families=[dict(id=f.id, label=f.label, root=f.root) for f in FAMILIES],
                logs=[dict(file=lg.file, kind=lg.kind, label=lg.label) for lg in LOGS],
                levels=levels, modes=modes, val=L.VAL, groups=groups, runs=runs), rows


# ---------------------------------------------------------------------------------------------------------------
# Verification: the page's aggregation rule, re-implemented on the embedded data, against ml_summarize.summarize()
# ---------------------------------------------------------------------------------------------------------------
def aggregate(data, group, levels, step):
    """Mean +- std over seeds of the per-run mean over `levels` at `step` (the rule the page uses)."""
    per_seed_p, per_seed_c = [], []
    for ri in group["runs"]:
        run = data["runs"][ri]
        s = run["steps"][-1] if step is None else step
        if s not in run["steps"]:
            continue
        i = run["steps"].index(s)
        lv = [x for x in levels if run["prog"][x][i] is not None]
        if lv:
            per_seed_p.append(sum(run["prog"][x][i] for x in lv) / len(lv))
            per_seed_c.append(100 * sum(run["comp"][x][i] for x in lv) / len(lv))
    return S.mean_std(per_seed_p), S.mean_std(per_seed_c), len(per_seed_p)


def verify(data, rows):
    gids = {g["id"] for g in data["groups"]}
    checked, skipped, bad = 0, [], []
    steps = sorted({s for r in data["runs"] for s in r["steps"]})
    for mode, cols in data["modes"].items():
        for step in (None, steps[len(steps) // 2]):
            table = S.summarize(rows, mode, step=step, only=gids)[0]
            ref = {(t["experiment"], t["column"]): t for t in table}
            for g in data["groups"]:
                for col, levels in cols:
                    if levels == "__own_train__":
                        levels = g["train"]
                    t = ref.get((g["id"], col))
                    if t is None or t["progress_mean"] is None:
                        skipped.append(f"{mode}/{col}/{g['id']}")
                        continue
                    (pm, ps), (cm, cs), n = aggregate(data, g, levels, step)
                    want = (t["progress_mean"], t["progress_std"], t["completion_mean"], t["completion_std"])
                    if n != t["n_seeds"] or any(abs(a - b) > 1e-4 for a, b in zip((pm, ps, cm, cs), want)):
                        bad.append((mode, step, col, g["id"], (pm, ps, cm, cs, n), want + (t["n_seeds"],)))
                    checked += 1
    print(f"verify: {checked} cells equal to ml_summarize.summarize() (tolerance 1e-4)"
          + (f"; {len(skipped)} cells ml_summarize leaves empty (e.g. {skipped[0]})" if skipped else ""))
    for b in bad[:10]:
        print("  MISMATCH", b)
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output HTML file")
    ap.add_argument("--verify", action="store_true", help="check embedded data against ml_summarize.summarize()")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    os.chdir(ROOT)                  # ml_summarize reads ml_level_lengths.json from the working directory

    data, rows = build()
    n_done = sum(r["done"] for r in data["runs"])
    print(f"{len(data['groups'])} groups, {len(data['runs'])} runs ({n_done} with DONE): "
          + ", ".join(f"{g['id']}×{len(g['runs'])}" for g in data["groups"]))
    if args.verify and not verify(data, rows):
        sys.exit("verify FAILED: page data disagrees with ml_summarize")

    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8")
    if PLACEHOLDER not in html:
        sys.exit(f"template has no {PLACEHOLDER}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace(PLACEHOLDER, payload), encoding="utf-8", newline="\n")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
