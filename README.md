# Multi-Level Generalization (Member 2): Short Version

> ## ✅ Status: all runs done (CDF version, sigma_ratio 1.0)
> - **Done:** all 33 runs (11 experiments × 3 seeds), including `gen_hl_long` (3M steps). HL-Gauss uses the
>   paper-exact CDF targets from branch `manar-exp-cdf` (`use_cdf: true`). See [Results](#results).
> - **First round:** the earlier PDF version of HL-Gauss (sigma_ratio 1.5) is kept in
>   [`results_multilevel_pdf/`](results_multilevel_pdf/) and compared in section 4.6 of the report. Same conclusions.
> - **Not run:** the optional `merge_run_ath`.
>
> Hyperparameters (Member 1's 3-seed confirmed configuration `hlgauss_exp2`, from branch `manar-exp`):
>
> | Hyperparameter | Value | Swept |
> |---|---|---|
> | `hl_gauss.num_bins` | 51 | 21 / 51 / 101 / 201 / 401 |
> | `hl_gauss.sigma_ratio` | **1.0** (first round, PDF: 1.5) | 0.25 … 2.0 |
> | `hl_gauss.min_value`, `max_value` | -70, 620 | ceiling 200 / 400 / 620 / 900 |
> | `agent.lr` | **1e-4** (baseline too, as in `baseline_exp2`) | 1e-3 / 5e-4 / 2.5e-4 / 1e-4 |
> | `agent.eps_decay` | 0.99999 | 0.9999 / 0.99995 / 0.99999 |
> | `hl_gauss.use_cdf` | **true** (paper-exact CDF targets) | was the PDF version in the first round |
>
> The runs were executed on a single Runpod A100 pod (see [Running without Slurm](#running-without-slurm-runpod)).

**More detail:**

- [RESULTS_MULTILEVEL.md](RESULTS_MULTILEVEL.md): **detailed results**: every table (progress %, distance, completion), the reproduction check, observations
- [reports/multilevel_report.html](reports/multilevel_report.html): visual report of the results (download and open in a browser). Its % figures are outdated (see Results)
- [README_FULL_PLAN.md](README_FULL_PLAN.md): the full plan, with the reasoning behind every choice
- [README_HLGAUSS.md](README_HLGAUSS.md): Member 1's HL-Gauss implementation
- [README_course.md](README_course.md): the course setup

## Pretrained models (skip training)

The trained HL-Gauss generalist (`gen_hl`, the best model on the test levels) is available for download, so you can
run it without training anything:

**[gen_hl_models.zip on Google Drive](https://drive.google.com/file/d/1YA2ZkpG8ilxlFp8szVgKzED7aqJY8aLv/view?usp=share_link)**
(about 380 MB): all 3 training seeds, each with `final.pt` (the model after 1M steps, used for every reported result),
snapshots every 50k steps (`step_XXXXXXX.pt`), and its training logs.

1. Set up the environment as in [README_course.md](README_course.md) and check out this branch (`multilevel-generalization`).
2. Download the zip and unzip it in the repo root, so the models are at `gen_hl_models/gen_hl_seed{1,2,3}/final.pt`.
3. Run a model. For a single model, use `gen_hl_seed3`: it has the best validation score.

```bash
# play levels, print progress / distance / cleared, and save a GIF of each game
python ml_play.py gen_hl_models/gen_hl_seed3/final.pt --levels 1-1,4-2 --gif play.gif
python ml_play.py gen_hl_models/gen_hl_seed3/final.pt --levels test       # the 12 test levels

# full evaluation in the format used for the results tables
python ml_eval.py gen_hl_models/gen_hl_seed3/final.pt --levels all --out my_eval.csv
python ml_summarize.py my_eval.csv --by split

# one continuous game from 1-1 with 3 lives (course check)
python verify.py gen_hl_models/gen_hl_seed3/final.pt
```

In Python: `from agent import load_policy; policy = load_policy("gen_hl_models/gen_hl_seed3/final.pt")`, then
`policy.act(obs)` gives the action for a stacked observation. The checkpoints hold the network and its settings, not
the replay buffer or optimizer, so training cannot be resumed exactly from them.

The scores in the zip's own `README.md` were computed before the flagpole-based metric fix and are too high; the
current numbers are in [RESULTS_MULTILEVEL.md](RESULTS_MULTILEVEL.md) (for example 24% ± 4 on the test levels,
mean of the 3 seeds).

## Results

**Numbers:** use [`RESULTS_MULTILEVEL.md`](RESULTS_MULTILEVEL.md). The visual report below was made before progress was
normalized by the real flagpole positions, so its % figures are too high (for example 40% instead of 24% for `gen_hl`
on the test levels); its rankings and conclusions still hold.

The short visual report, online at https://claude.ai/artifact/2ZJi8yYmUS6rRGoyEb3BqL or in the repo as
[`reports/multilevel_report.html`](reports/multilevel_report.html). GitHub shows HTML as source, so download that file and open it in a browser. It covers:

- the level split and the reason for each group
- what each experiment asks
- the results of every experiment, with charts, against a random and a scripted reference policy
- the 3M-step generalist (`gen_hl_long`) and the PDF vs CDF comparison

For every table and the detailed observations, see [`RESULTS_MULTILEVEL.md`](RESULTS_MULTILEVEL.md).

Headlines (test = the 12 test levels, progress % of the course at the final checkpoint, mean of 3 seeds; distance
in pixels from the start in brackets). Progress uses each level's real flagpole/axe position, as in the group's
shared evaluation script (see Metrics):

- Trained on all 15 levels, HL-Gauss reaches **24%** (728 px) against **14%** (415 px) for the baseline (24% vs 10% on
  the never-seen Lakitu levels). It's the best model on the test levels. A random policy reaches 13% (395 px) and a
  scripted "run and jump" policy 19% (551 px); only 3 of the 11 models beat the scripted policy.
- HL-Gauss beats the baseline at 1 and 15 training levels and ties at 7 run & jump levels.
- 3× the steps (`gen_hl_long`, 3M) improves the training levels (56% → 65%) but not the test levels (24% → 22%;
  flat at about 19–21% since 500k steps). The limit is not data per level.
- PDF vs CDF targets: about the same (mean test progress 17.1% vs 17.0%, averaged over the last 5 evaluations).
- No model clears a test level.

## Goal

Train HL-Gauss Double DQN **from scratch** on **several levels at once** and measure how well it plays **levels it has never seen**.
Also check the paper's main claim: **HL-Gauss helps more than the baseline loss when training is more varied** (paper: 1.8–2.1× on multi-task Atari).

## The split (same for every experiment)

| Set | Early worlds (1–4) | Late worlds (5–8) |
|---|---|---|
| **Train (15)** | 1-1, 1-2, 1-3, 1-4, 2-1, 2-2, 2-3, 2-4, 3-2, 3-3 | 5-1, 5-2, 6-2, 6-3, 6-4 |
| **Validation (2)** | 3-1 | 8-1 |
| **Test: new layout (5)** | 3-4, 4-2, 4-3 | 7-1, 8-3 |
| **Test: never-seen enemy, Lakitu (3)** | 4-1 | 6-1, 8-2 |
| **Test: harder remake (4)** | — | 5-3, 5-4, 7-2, 7-3 |
| **Excluded (3)** | 4-4 | 7-4, 8-4 (mazes need memorization) |

Rules:

- Train and test both contain early **and** late worlds.
- The original of each remake is in train; the remake is in test (except 6-4, whose original 1-4 is also train).
- Validation is only for decisions. Test is looked at only at the end.

The split is defined once, in [`ml_levels.py`](ml_levels.py), and checked automatically every time the file is imported.

## Experiments

| Phase | Experiment (`ml_levels.py` name) | Train levels | Loss | Tier |
|---|---|---|---|---|
| 1 | `m1_hl`: Member 1's final HL-Gauss model, **reproduced** | single start at 1-1 (reaches 1-1, 1-2) | HL-Gauss | must |
| 1 | `m1_base`: Member 1's final baseline, **reproduced** | single start at 1-1 | baseline | must |
| 1 | `s_run`: Run & Jump | 1-1, 1-2, 2-1, 3-2, 5-1, 5-2, 6-2 | HL-Gauss | must |
| 1 | `s_ath`: Athletic | 1-3, 2-3, 3-3, 6-3 | HL-Gauss | must |
| 1 | `s_castle`: Castle | 1-4, 2-4, 6-4 | HL-Gauss | must |
| 1 | `s_run_base` | same as `s_run` | baseline | should |
| 2 | Transfer check | (no training: summarize Phase 1 by type) | — | must |
| 2 | `merge_run_ath` | `s_run` + `s_ath` | HL-Gauss | could |
| 3 | `era_early` | 1-1, 2-1, 3-2, 1-3, 2-4 | HL-Gauss | must |
| 3 | `era_late` | 5-1, 5-2, 6-2, 6-3, 6-4 | HL-Gauss | must |
| 4 | `gen_hl` | all 15 train levels | HL-Gauss | must |
| 4 | `gen_base` | all 15 train levels | baseline | must |
| 4 | `gen_hl_long` | all 15, 3× budget | HL-Gauss | should |

- Each experiment runs with 3 seeds and 1M steps. The required ("must") runs total **27 jobs**.
- Phases 1 and 3 are independent and can run at the same time.
- **Why reproduce Member 1's models?** Their checkpoints aren't available, but they are the single-level reference point for H1 and H5. `ml_repro.py` retrains them with Member 1's **unchanged** `train.py` and their exact final configs ([`config/member1_repro/`](config/member1_repro/), copied from `manar-exp`), then evaluates them per level like every other model. Their original logs are in [`results_member1_original/`](results_member1_original/), so the reproduction can be checked against them.

**Why the era models?** Early and Late models get the same mix of level types. This separates "late levels are a new type" from "later worlds are just harder":

- **Late model beats Early model on late tests:** later worlds need later-world training data.
- **Both models are poor on late tests:** late levels are just harder.
- **No difference:** level type matters, not era.

## What "good" looks like

A model should beat **both** a random policy and Member 1's single-level model (`m1_hl`, reproduced) **on the same unseen levels**. It does not need to clear every level.

- Poor on its **training** levels: the agent failed to learn.
- Good on training levels, poor on **test** levels: the agent memorized layouts instead of generalizing.

## Metrics

Every level is played on its own (from that level's start, until the flag or the first death). For each level, record:

- whether it was completed
- `max_x`, the furthest point reached
- distance = `max_x` − start x (40 on every level), in pixels
- progress = distance / (flagpole or axe x − start x), 100% if completed

The flagpole/axe positions come from the course ROM and match the group's shared evaluation script
(`Evaluate_Mario_IMPALA_checkpoints.py`); `ml_eval_course.py` runs that script's game loop on our checkpoints.

Report the **final checkpoint**, as mean ± std over 3 seeds, per test group and per era.

---

## Code

Member 1's implementation (`ddqn.py`, `hl_gauss.py`, `config.py`, `agent.py`, `train.py`) is **reused unchanged**.
`hl_gauss.py` and `hl_gauss_cdf.py` are taken from branch `manar-exp-cdf`, which adds the paper-exact CDF targets
behind the `use_cdf` flag. The new files are:

| File | What it does |
|---|---|
| [`ml_levels.py`](ml_levels.py) | The split, the type and era of each level, and every experiment's training levels. Self-checks for leakage. Pure Python. |
| [`ml_train.py`](ml_train.py) | Trains one experiment and seed from scratch. One level per episode; the next level is the one with the fewest steps so far. Evaluates every level separately during training. |
| [`ml_repro.py`](ml_repro.py) | Reproduces one of Member 1's models (`m1_hl`, `m1_base`) with their `train.py` and config, then evaluates its snapshots per level |
| [`ml_eval.py`](ml_eval.py) | Per-level evaluation of any checkpoint (ours or Member 1's) and of reference policies (random, scripted run-and-jump) |
| [`ml_summarize.py`](ml_summarize.py) | Result tables from the evaluations stored during training: by test category, type-transfer matrix, era matrix, per level; `--metric progress` (default) or `distance` |
| [`ml_eval_course.py`](ml_eval_course.py) | Evaluates our checkpoints and the reference policies with the group's shared script ([`Evaluate_Mario_IMPALA_checkpoints.py`](Evaluate_Mario_IMPALA_checkpoints.py), unchanged) on all 32 stages: distance, progress and clears per stage and per group. Results in [`results_multilevel_eval/course_metric/`](results_multilevel_eval/course_metric/) |
| [`ml_play.py`](ml_play.py) | Plays a checkpoint on chosen levels, prints progress, distance and clears, and optionally saves a GIF. For trying the [pretrained models](#pretrained-models-skip-training) |
| [`config/multilevel/hparams.yaml`](config/multilevel/hparams.yaml) | Hyperparameters for all multi-level runs (`use_cdf: true`, sigma_ratio 1.0; status final) |
| [`config/member1_repro/`](config/member1_repro/) | Member 1's configs for the reproduction. `m1_hl` now uses `hlgauss_cdf_exp2.yaml` (= their `exp2_cdf`); `hlgauss_exp2.yaml` is the PDF original |
| [`reports/multilevel_report.html`](reports/multilevel_report.html) | Visual report of the results (CDF version, with the PDF comparison). **Its % figures predate the flagpole-based metric and are too high; use `RESULTS_MULTILEVEL.md`** |
| [`run_multilevel.sh`](run_multilevel.sh) | Slurm launcher: one job per (experiment, seed) |
| [`smoke_multilevel.sh`](smoke_multilevel.sh) | Pipeline test (`LOCAL=1` without Slurm) and a timing/memory test |
| [`setup_runpod.sh`](setup_runpod.sh) | One-time environment setup on a Linux GPU machine without Slurm |
| [`run_multilevel_local.sh`](run_multilevel_local.sh) | Runs the experiments on one machine, `PARALLEL` at a time, in the background |
| [`check_multilevel.sh`](check_multilevel.sh) | One status line per run: step, speed, latest eval, ETA |

Each run writes to `results_multilevel/<experiment>_seed<N>/` (all 33 runs, CDF version). The first-round HL-Gauss runs
(PDF version) are in [`results_multilevel_pdf/`](results_multilevel_pdf/); the reference policies are in `results_multilevel_eval/`.
Checkpoints (`*.pt`) are not in git because they are too large.

| File | Contents |
|---|---|
| `config.yaml` | Resolved config |
| `progress.csv` | Per-eval summary, loss, Q, HL-Gauss clip fractions, speed |
| `eval_levels.csv` | One row per level per eval |
| `level_stats.csv` | Training steps, episodes, return and clears per level |
| `step_*.pt`, `final.pt` | Checkpoints |

## How to run

Set up the environment as in [README_course.md](README_course.md). Then:

```bash
# 0. Checks and reference policies
python ml_levels.py                      # print the split and experiments; runs the consistency checks
bash smoke_multilevel.sh                 # pipeline test on the debug partition; look for "SMOKE OK"
TIMING=1 bash smoke_multilevel.sh        # + timing/memory test, used to set HOURS_PER_M
python ml_eval.py --reference random --games 5 --out results_multilevel_eval/reference.csv
python ml_eval.py --reference scripted --out results_multilevel_eval/reference.csv

# 1. Experiments on Slurm (Ibex); for Runpod see the next section
DRY_RUN=1 bash run_multilevel.sh         # preview the 27 "must" jobs
bash run_multilevel.sh                   # submit them (or EXPERIMENTS="s_run s_ath s_castle" for one phase)
TIER=should bash run_multilevel.sh       # optional extras

# 2. Results
python ml_summarize.py results_multilevel results_multilevel_eval              # Table A: by test category
python ml_summarize.py results_multilevel results_multilevel_eval --by type    # Table B: type-transfer matrix
python ml_summarize.py results_multilevel results_multilevel_eval --only era_early,era_late,ref_scripted --by era   # Table C: era matrix
python ml_summarize.py results_multilevel --only m1_hl,m1_base,s_run,s_run_base,gen_hl,gen_base   # Table D
```

## Running without Slurm (Runpod)

```bash
bash setup_runpod.sh                         # .venv with Python 3.13, course deps, sanity checks
LOCAL=1 bash smoke_multilevel.sh             # pipeline test; look for "SMOKE OK"
PARALLEL=12 bash run_multilevel_local.sh     # the 27 "must" runs, 12 at a time (about cores - 2), in the background
bash check_multilevel.sh                     # status + ETA (also: tail -f logs/multilevel/launcher.log)
TIER=should PARALLEL=4 bash run_multilevel_local.sh   # optional extras
```

The runs are CPU-bound (emulator + one gradient step per environment step), so the number of CPU cores sets how many
can run at once. Re-running the launcher skips finished runs; an interrupted run restarts from step 0.

## Check first (each can quietly ruin runs)

1. **HL-Gauss value range.** Member 1 traced targets in [-64, 613] when playing from 1-1. Check `clip_low_frac` and `clip_high_frac` in `progress.csv`: castles and later levels may go outside the range.
2. **Hyperparameters may not transfer.** The sweep is tuned on one start level (1-1, playing on through the stages). Our setting is one-level episodes over many levels.
3. **Budget:** from scratch, 1M steps over many levels is only about 70k–200k steps per level. Expect partial progress rather than level completions.
4. **Stall kill:** the training env kills Mario if he stands still, which may punish the waiting that athletic and castle levels need.
5. **Replay buffer (30k):** small for 15 levels; watch for the agent forgetting levels (`eval_levels.csv` over time).

## Expected results

- Remakes are easiest, new layouts are harder, and the never-seen enemy is hardest.
- Run & Jump levels are easiest. Athletic and Castle levels are harder because the agent must wait.
- The Late model does better on late levels than the Early model.
- The HL-Gauss advantage over the baseline grows from 1 → 7 → 15 training levels.
