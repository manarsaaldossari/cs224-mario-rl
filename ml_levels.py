"""Level split and experiment definitions for the multi-level generalization study.

This file is the single source of truth for:
  * the global train / validation / test split (fixed for every experiment),
  * the type and era of every level,
  * which training levels each experiment uses.

It is pure Python (no torch, no emulator), so the Slurm launcher can call it on a login node:

    python ml_levels.py                 # print the split and every experiment, run the consistency checks
    python ml_levels.py --list must     # "name steps_mult kind" for one tier (must | should | could | all)

The reasons for each level's placement are in README_FULL_PLAN.md (sections 3 and 4).
"""
import argparse

# ---------------------------------------------------------------------------
# Level metadata: level -> (type, era)
#   type: run (overworld + underground) | athletic | castle | underwater | maze
#   era:  early (worlds 1-4) | late (worlds 5-8)
# ---------------------------------------------------------------------------
LEVEL_INFO = {
    "1-1": ("run", "early"), "1-2": ("run", "early"), "1-3": ("athletic", "early"), "1-4": ("castle", "early"),
    "2-1": ("run", "early"), "2-2": ("underwater", "early"), "2-3": ("athletic", "early"), "2-4": ("castle", "early"),
    "3-1": ("run", "early"), "3-2": ("run", "early"), "3-3": ("athletic", "early"), "3-4": ("castle", "early"),
    "4-1": ("run", "early"), "4-2": ("run", "early"), "4-3": ("athletic", "early"), "4-4": ("maze", "early"),
    "5-1": ("run", "late"), "5-2": ("run", "late"), "5-3": ("athletic", "late"), "5-4": ("castle", "late"),
    "6-1": ("run", "late"), "6-2": ("run", "late"), "6-3": ("athletic", "late"), "6-4": ("castle", "late"),
    "7-1": ("run", "late"), "7-2": ("underwater", "late"), "7-3": ("athletic", "late"), "7-4": ("maze", "late"),
    "8-1": ("run", "late"), "8-2": ("run", "late"), "8-3": ("run", "late"), "8-4": ("maze", "late"),
}

# Remake -> original (same layout, more or harder hazards).
REMAKES = {"5-3": "1-3", "6-4": "1-4", "7-2": "2-2", "7-3": "2-3", "5-4": "2-4"}

# ---------------------------------------------------------------------------
# Global split (never changes between experiments)
# ---------------------------------------------------------------------------
TRAIN = ["1-1", "1-2", "1-3", "1-4", "2-1", "2-2", "2-3", "2-4", "3-2", "3-3",   # early
         "5-1", "5-2", "6-2", "6-3", "6-4"]                                      # late
VAL = ["3-1", "8-1"]
TEST = {
    "unseen": ["3-4", "4-2", "4-3", "7-1", "8-3"],      # new layout, known level type and enemies
    "novel_enemy": ["4-1", "6-1", "8-2"],               # Lakitu: never in any training set
    "remake": ["5-3", "5-4", "7-2", "7-3"],             # harder version of a training layout
}
EXCLUDED = ["4-4", "7-4", "8-4"]                        # maze castles: memorization, x_pos loops

TEST_LEVELS = [lvl for levels in TEST.values() for lvl in levels]
HELDOUT_LEVELS = VAL + TEST_LEVELS
EVAL_LEVELS = TRAIN + VAL + TEST_LEVELS                 # the 29 non-maze levels

# Era matrix (Phase 3): only levels that are unseen layouts for BOTH era models.
# 5-3 / 5-4 are remakes of E-Early's 1-3 / 2-4 (reported separately); 7-2 is underwater (neither model swims).
ERA_MATRIX = {
    "early": ["3-4", "4-1", "4-2", "4-3"],
    "late": ["6-1", "7-1", "7-3", "8-2", "8-3"],
}

# ---------------------------------------------------------------------------
# Experiments
#   train      training levels (a subset of TRAIN)
#   method     "hlgauss" (classification loss) or "baseline" (SmoothL1 regression)
#   phase      plan phase (README_FULL_PLAN.md section 4)
#   tier       must | should | could   (compute priority, README section 8)
#   steps_mult multiplier on training.total_steps from the hyperparameter file
#   sampling   optional level_sampling for this experiment (step_balanced | uniform | plr); absent = the
#              hyperparameter file's value. PLR experiments have the name token "plr", so they never share a name.
#   replay     optional replay for this experiment (uniform | per); absent = the hyperparameter file's value.
#              PER experiments have the name token "per".
# ---------------------------------------------------------------------------
S_RUN = ["1-1", "1-2", "2-1", "3-2", "5-1", "5-2", "6-2"]
S_ATH = ["1-3", "2-3", "3-3", "6-3"]
S_CASTLE = ["1-4", "2-4", "6-4"]
ERA_EARLY = ["1-1", "2-1", "3-2", "1-3", "2-4"]         # 3 run (2 day, 1 night) + 1 athletic + 1 castle
ERA_LATE = ["5-1", "5-2", "6-2", "6-3", "6-4"]          # same type mix, worlds 5-6

EXPERIMENTS = {
    # Phase 1: type specialists
    "s_run": dict(train=S_RUN, method="hlgauss", phase=1, tier="must", steps_mult=1,
                  note="Type specialist: Run & Jump (overworld + underground)"),
    "s_ath": dict(train=S_ATH, method="hlgauss", phase=1, tier="must", steps_mult=1,
                  note="Type specialist: Athletic"),
    "s_castle": dict(train=S_CASTLE, method="hlgauss", phase=1, tier="must", steps_mult=1,
                     note="Type specialist: Castle"),
    "s_run_base": dict(train=S_RUN, method="baseline", phase=1, tier="should", steps_mult=1,
                       note="Run & Jump with the regression baseline (middle point of H5)"),
    # Phase 2b: optional merge
    "merge_run_ath": dict(train=S_RUN + S_ATH, method="hlgauss", phase=2, tier="could", steps_mult=1,
                          note="Run & Jump + Athletic merged (interference test)"),
    # Phase 3: era models
    "era_early": dict(train=ERA_EARLY, method="hlgauss", phase=3, tier="must", steps_mult=1,
                      note="Era model: worlds 1-3, matched type mix"),
    "era_late": dict(train=ERA_LATE, method="hlgauss", phase=3, tier="must", steps_mult=1,
                     note="Era model: worlds 5-6, matched type mix"),
    # Phase 4: generalist
    "gen_hl": dict(train=TRAIN, method="hlgauss", phase=4, tier="must", steps_mult=1,
                   note="Generalist, all 15 train levels, HL-Gauss"),
    "gen_base": dict(train=TRAIN, method="baseline", phase=4, tier="must", steps_mult=1,
                     note="Generalist, all 15 train levels, regression baseline"),
    "gen_hl_long": dict(train=TRAIN, method="hlgauss", phase=4, tier="should", steps_mult=3,
                        note="Generalist, HL-Gauss, 3x budget (data per level vs. interference)"),
    # PLR branch: Prioritized Level Replay instead of step-balanced sampling (compare with gen_hl)
    "gen_hl_plr": dict(train=TRAIN, method="hlgauss", phase=4, tier="plr", steps_mult=1, sampling="plr",
                       note="Generalist, all 15 train levels, HL-Gauss, PLR level sampling"),
    # PER branch: prioritized experience replay, alone (compare with gen_hl) and with PLR (compare with gen_hl_plr)
    "gen_hl_per": dict(train=TRAIN, method="hlgauss", phase=4, tier="per", steps_mult=1, replay="per",
                       note="Generalist, all 15 train levels, HL-Gauss, prioritized experience replay"),
    "gen_hl_plr_per": dict(train=TRAIN, method="hlgauss", phase=4, tier="per", steps_mult=1, sampling="plr",
                           replay="per", note="Generalist, all 15 train levels, HL-Gauss, PLR + prioritized "
                                                 "experience replay"),
    # Not part of the study: a tiny multi-type run for smoke tests only
    "smoke": dict(train=["1-1", "1-3", "2-4"], method="hlgauss", phase=0, tier="smoke", steps_mult=1,
                  note="Smoke test only"),
}
TIERS = ("must", "should", "could", "plr", "per")
SAMPLINGS = ("step_balanced", "uniform", "plr")
REPLAYS = ("uniform", "per")

# ---------------------------------------------------------------------------
# Reproductions of Member 1's single-start models (their checkpoints are not available).
# Trained by ml_repro.py with Member 1's train.py and their exact final configs (copied from branch manar-exp):
# start at 1-1, play on through the stages until game over. These models only ever reach the first few
# stages, all of which are in TRAIN, so every held-out level stays unseen. `train` lists the levels they
# effectively train on (used for the "own_train" column).
# ---------------------------------------------------------------------------
REPRO = {
    "m1_hl": dict(config="config/member1_repro/hlgauss_cdf_exp2.yaml", method="hlgauss", phase=1, tier="must",
                  steps_mult=1, train=["1-1", "1-2"],
                  note="Member 1's hlgauss_exp2 with CDF targets and sigma_ratio 1.0 (single start 1-1)"),
    "m1_base": dict(config="config/member1_repro/baseline_exp2.yaml", method="baseline", phase=1, tier="must",
                    steps_mult=1, train=["1-1", "1-2"],
                    note="Member 1's baseline_exp2 (single start 1-1), reproduced"),
}


def level_type(level: str) -> str:
    return LEVEL_INFO[level][0]


def level_era(level: str) -> str:
    return LEVEL_INFO[level][1]


def split(level: str) -> str:
    """train | val | test | excluded"""
    if level in TRAIN:
        return "train"
    if level in VAL:
        return "val"
    if level in TEST_LEVELS:
        return "test"
    return "excluded"


def category(level: str) -> str:
    """train | val | unseen | novel_enemy | remake | excluded"""
    for name, levels in TEST.items():
        if level in levels:
            return name
    return split(level)


def experiments(tier: str = "all") -> list[tuple[str, str]]:
    """(name, kind) of every run of one tier (or all tiers), reproductions first, then plan order.
    kind: "repro" (ml_repro.py) or "ml" (ml_train.py)."""
    runs = [(name, "repro") for name in REPRO] + [(name, "ml") for name in EXPERIMENTS]
    return [(name, kind) for name, kind in runs
            if spec(name)["tier"] in TIERS and (tier == "all" or spec(name)["tier"] == tier)]


def spec(name: str) -> dict:
    """Definition of a multi-level experiment or a reproduction."""
    return EXPERIMENTS[name] if name in EXPERIMENTS else REPRO[name]


def check() -> None:
    """Consistency checks; cheap, so they run on every import."""
    split_levels = TRAIN + VAL + TEST_LEVELS + EXCLUDED
    assert sorted(split_levels) == sorted(LEVEL_INFO), "every level must be in exactly one set"
    assert len(set(split_levels)) == 32, "a level appears in two sets"
    for remake, original in REMAKES.items():
        # leakage rule: if a remake is trained on, its original must not be held out
        if remake in TRAIN:
            assert original in TRAIN, f"{remake} is trained on but its original {original} is held out"
        if original in HELDOUT_LEVELS:
            assert remake not in TRAIN, f"{original} is held out but its remake {remake} is trained on"
    assert not set(REPRO) & set(EXPERIMENTS), "experiment and reproduction names must differ"
    for name, e in {**EXPERIMENTS, **REPRO}.items():
        assert set(e["train"]) <= set(TRAIN), f"{name} trains on a non-train level"
        assert len(set(e["train"])) == len(e["train"]), f"{name} lists a level twice"
        assert e["method"] in ("hlgauss", "baseline"), f"{name}: unknown method"
        assert e.get("sampling", "step_balanced") in SAMPLINGS, f"{name}: unknown sampling"
        assert e.get("replay", "uniform") in REPLAYS, f"{name}: unknown replay"
        tokens = name.split("_")
        assert (e.get("sampling") == "plr") == ("plr" in tokens), f"{name}: PLR runs and only they have the token plr"
        assert (e.get("replay") == "per") == ("per" in tokens), f"{name}: PER runs and only they have the token per"
    assert sorted(map(level_type, ERA_EARLY)) == sorted(map(level_type, ERA_LATE)), "era models must match types"
    assert all(level_era(lvl) == "early" for lvl in ERA_EARLY) and all(level_era(lvl) == "late" for lvl in ERA_LATE)
    for era, levels in ERA_MATRIX.items():
        assert all(lvl in TEST_LEVELS and level_era(lvl) == era for lvl in levels)


check()


def _print_overview() -> None:
    print("Global split")
    print(f"  train ({len(TRAIN)}):       {' '.join(TRAIN)}")
    print(f"  val ({len(VAL)}):          {' '.join(VAL)}")
    for name, levels in TEST.items():
        print(f"  test/{name:<12} {' '.join(levels)}")
    print(f"  excluded:         {' '.join(EXCLUDED)}")
    print("\nReproductions of Member 1's models (ml_repro.py, single start 1-1)")
    for name, e in REPRO.items():
        print(f"  {name:<14} phase {e['phase']}  {e['tier']:<6} {e['method']:<8} x{e['steps_mult']}  {e['config']}")
    print("\nMulti-level experiments (ml_train.py)")
    for name, e in EXPERIMENTS.items():
        print(f"  {name:<14} phase {e['phase']}  {e['tier']:<6} {e['method']:<8} x{e['steps_mult']}  "
              f"{len(e['train']):>2} levels: {' '.join(e['train'])}"
              + (f"  [sampling: {e['sampling']}]" if "sampling" in e else "")
              + (f"  [replay: {e['replay']}]" if "replay" in e else ""))
    print("\nAll consistency checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", metavar="TIER", choices=TIERS + ("all",),
                        help="print 'name steps_mult kind' for every run of this tier (kind: repro | ml)")
    args = parser.parse_args()
    if args.list:
        for name, kind in experiments(args.list):
            print(name, spec(name)["steps_mult"], kind)
    else:
        _print_overview()
