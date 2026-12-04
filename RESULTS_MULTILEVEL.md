# Multi-Level Generalization: Results (Member 2)

These are the 33 runs of the study: 11 experiments × 3 seeds, all trained from scratch. Every run uses 1M steps, except `gen_hl_long`, which uses 3M. They use the final hyperparameters in [`config/multilevel/hparams.yaml`](config/multilevel/hparams.yaml).

- **HL-Gauss:** the paper-exact CDF targets (`use_cdf: true`, from branch `manar-exp-cdf`) with sigma_ratio 1.0.
- **First round:** an earlier round used the PDF approximation with sigma_ratio 1.5. Those 21 HL-Gauss runs are in [`results_multilevel_pdf/`](results_multilevel_pdf/), and the PDF vs CDF section compares the two rounds.
- **Hardware:** one A100 80GB PCIe on Runpod, 10 runs at a time sharing the GPU through NVIDIA MPS. A 1M-step run took about 3–3.5 h; the CDF round took about 10.5 h in total.
- **Raw data:** `results_multilevel/<experiment>_seed<N>/`, with `progress.csv`, `eval_levels.csv`, `level_stats.csv` and `config.yaml`. The checkpoints (`final.pt`, plus `step_*.pt` every 50k steps) are not in git because they are too large.
- **Shared-metric evaluation:** every checkpoint (813) and both reference policies replayed with the group's shared script on all 32 stages: [`results_multilevel_eval/course_metric/`](results_multilevel_eval/course_metric/) and [`course_metric_reference/`](results_multilevel_eval/course_metric_reference/) (`attempts.csv`, `stages.csv`, `groups.csv`; made by `ml_eval_course.py`).
- **Visual report:** [reports/multilevel_report.html](reports/multilevel_report.html). Its % figures are outdated (see "Metric" below); the numbers here are current.
- **Reproduce the tables:** see the commands at the end.

## Metric

Every level is played on its own: greedy actions (always the best-rated action), from that level's start, until the flag/axe or the first death. Every number is from the final checkpoint unless stated otherwise, averaged over levels and then over 3 seeds (± std over seeds).

- **Progress (%):** distance / (flagpole or axe x − start x), 100% if the level was completed.
- **Distance (px):** furthest x reached − start x (40 on every level).
- **Completion (%):** the share of games that reached the flag/axe.

These are the definitions of the group's shared evaluation script ([`Evaluate_Mario_IMPALA_checkpoints.py`](Evaluate_Mario_IMPALA_checkpoints.py)). The flagpole/axe positions come from the course ROM; on the pipe levels (1-2, 2-2, 4-2, 7-2) the course includes the surface part after the exit pipe.

> **Correction (December 2026).** Earlier versions divided by a "level length" that, on the 17 levels no model ever finished, was only the furthest point any run had reached (for example 893 px on 1-3, whose flag is at 2432 px). That inflated progress, most on the test levels: `gen_hl` on the 12 test levels drops from 40% to 24%. The x positions themselves were right: the shared script reproduces the stored `max_x` exactly. Rankings and conclusions are unchanged; the gap to the reference policies is smaller (Observation 6).
>
> Using the furthest x rather than the x at death makes no real difference: over the 1,007 deaths of the final checkpoints, the median gap is 0 px and the mean 6 px (0.2 progress points).

## Table A: by test category

`progress ± std (completion)`, in %:

| Experiment | Own train levels | Val | Test: unseen | Test: novel enemy | Test: remake | **All 12 test levels** |
|---|---|---|---|---|---|---|
| `m1_hl`: Member 1 HL-Gauss (CDF) | 88±11 (67) | 8±1 | 9±0 | 10±1 | 20±4 | 13±2 |
| `m1_base`: Member 1 baseline (reproduced) | 73±8 (50) | 6±4 | 8±1 | 8±4 | 11±6 | 9±2 |
| `s_run`: Run & Jump | 68±4 (29) | 22±11 | 12±4 | 20±3 | 15±4 | 15±2 |
| `s_run_base`: Run & Jump, baseline | 65±5 (19) | 17±7 | 15±3 | 15±5 | 14±7 | 15±4 |
| `s_ath`: Athletic | 63±4 (8) | 10±3 | 18±2 | 11±1 | **30±5** | 20±2 |
| `s_castle`: Castle | 95±8 (78) | 10±3 | 20±2 | 14±5 | 17±5 | 18±2 |
| `era_early` | 74±13 (40) | 16±4 | 15±2 | 14±2 | 22±7 | 17±3 |
| `era_late` | 73±6 (27) | 14±3 | 15±4 | 12±3 | 15±1 | 14±1 |
| `gen_hl`: all 15, HL-Gauss | 56±2 (13) | **23±16** | **25±4** | **24±10** | 24±2 | **24±4** |
| `gen_base`: all 15, baseline | 46±2 (2) | 15±4 | 10±1 | 10±2 | 23±5 | 14±1 |
| `gen_hl_long`: all 15, HL-Gauss, 3M steps | 65±3 (16) | 13±7 | 17±6 | **24±13** | 26±3 | 22±3 |
| *Scripted run & jump (reference)* | – | 15 | 19 | 16 | 22 | 19 |
| *Random (reference, 5 games/level)* | – | 10 | 12 | 12 | 16 | 13 |

The same table as distance in pixels, `distance ± std`:

| Experiment | Own train levels | Val | Test: unseen | Test: novel enemy | Test: remake | **All 12 test levels** |
|---|---|---|---|---|---|---|
| `m1_hl` | 2693±321 | 321±88 | 254±3 | 336±29 | 599±143 | 390±56 |
| `m1_base` | 2261±231 | 274±180 | 212±20 | 276±134 | 346±211 | 273±75 |
| `s_run` | 2140±117 | 1020±571 | 328±96 | 651±59 | 451±117 | 450±56 |
| `s_run_base` | 2070±149 | 812±432 | 427±93 | 491±162 | 425±214 | 442±134 |
| `s_ath` | 1780±93 | 433±115 | 486±32 | 378±38 | **917±198** | 603±61 |
| `s_castle` | 2105±180 | 414±124 | 549±49 | 473±177 | 498±185 | 513±74 |
| `era_early` | 2125±431 | 653±107 | 407±62 | 445±64 | 619±241 | 487±106 |
| `era_late` | 2113±165 | 586±128 | 431±118 | 414±104 | 415±34 | 421±32 |
| `gen_hl` | 1601±15 | **1041±921** | **686±72** | **812±367** | 716±45 | **728±122** |
| `gen_base` | 1285±77 | 674±264 | 258±14 | 328±54 | 676±158 | 415±45 |
| `gen_hl_long` | 1834±88 | 447±227 | 469±186 | 808±446 | 729±53 | 640±94 |
| *Scripted* | – | 744 | 505 | 521 | 630 | 551 |
| *Random* | – | 437 | 327 | 407 | 472 | 395 |

- **No model completes a validation or test level**, so the completion figure (0) is left out of those columns.
- **Own-train distances can't be compared across experiments:** each experiment trains on different levels, of different lengths.
- **Pixels and % pick the same leader in every held-out column.**

## Table B: by level type (held-out levels)

Held-out levels are the 14 validation and test levels: 8 run, 3 athletic, 2 castle and 1 underwater. Cells are `progress ± std (distance px)`. The castle and underwater columns rest on only 1–2 levels.

| Experiment | Run | Athletic | Castle | Underwater |
|---|---|---|---|---|
| `m1_hl` | 9±1 (298) | 24±3 (670) | 8±7 (185) | 17±18 (555) |
| `m1_base` | 7±3 (258) | 12±3 (309) | 1±1 (14) | 24±21 (796) |
| `s_run` | 16±4 (614) | 18±3 (540) | 13±12 (292) | 9±8 (317) |
| `s_run_base` | 16±1 (584) | 12±3 (301) | 9±8 (198) | 29±14 (963) |
| `s_ath` | 13±1 (440) | **33±7 (989)** | 20±6 (448) | 21±12 (717) |
| `s_castle` | 15±0 (506) | 21±6 (570) | 19±5 (422) | 11±5 (376) |
| `era_early` | 14±2 (498) | 23±4 (652) | 15±2 (341) | 16±17 (531) |
| `era_late` | 14±2 (482) | 16±2 (452) | 16±1 (349) | 9±8 (313) |
| `gen_hl` | **25±4 (869)** | 24±2 (661) | 22±10 (480) | 27±12 (917) |
| `gen_base` | 10±2 (365) | 24±4 (685) | 15±2 (334) | 21±12 (686) |
| `gen_hl_long` | 18±4 (601) | 22±1 (594) | **24±8 (536)** | 27±12 (917) |
| *Scripted* | 17 (604) | 15 (425) | 19 (430) | **34 (1132)** |
| *Random* | 11 (395) | 15 (416) | 12 (262) | 20 (680) |

## Table C: era matrix (test levels)

`progress ± std (distance px)`:

| Experiment | Early tests (3-4, 4-1, 4-2, 4-3) | Late tests (6-1, 7-1, 7-3, 8-2, 8-3) | Remakes 5-3/5-4 |
|---|---|---|---|
| `era_early` | 12±1 (313) | **18±5 (596)** | **23±1 (541)** |
| `era_late` | **16±4 (469)** | 13±2 (427) | 16±5 (366) |
| *Scripted* | 13 (367) | 21 (633) | 18 (422) |
| *Random* | 12 (347) | 13 (422) | 12 (280) |

## Table D: the long generalist (`gen_hl_long`)

Training is deterministic for a given seed. The first 1M steps of `gen_hl_long` are therefore identical to `gen_hl`, and `gen_hl_long` is `gen_hl` trained for 2M more steps. Rows 1–3 are means over all evaluations in each window (every 50k steps); the last row compares single checkpoints. Cells are `progress % (distance px)`, with completion in brackets where it isn't 0.

| Steps | Own train levels | Test levels (12) | Val |
|---|---|---|---|
| 500k – 1M | 53 (1517 px) | 21 (611 px) | 15 (619 px) |
| 1M – 2M | 58 (1658 px) | 19 (551 px) | 14 (591 px) |
| 2M – 3M | 60 (1710 px) | 19 (555 px) | 12 (433 px) |
| Final checkpoint: 1M (`gen_hl`) → 3M | 56 [13] → 65 [16] (1601 → 1834 px) | 24 → 22 (728 → 640 px) | 23 → 13 (1041 → 447 px) |

## Shared group table

The group compares models with the shared script's groups ([`Evaluate_Mario_IMPALA_checkpoints.py`](Evaluate_Mario_IMPALA_checkpoints.py)). Below are the same groups for our main models:
- **Data:** the final checkpoints, replayed by `ml_eval_course.py` on all 32 stages (the 3 maze castles included).
- **Cells:** mean progress % ± std over our 3 seeds.
- **Group definitions:**
  - "training" means the model's own training levels.
  - "untrained" means the other stages of the 32.
  - Every other group except "all" contains only our held-out levels, so these groups are unseen by our models.

Per-checkpoint values for every model and every group, including distance and clears, are in [`results_multilevel_eval/course_metric/groups.csv`](results_multilevel_eval/course_metric/groups.csv).

| Group (stages) | `gen_hl` | `gen_hl_long` | `gen_base` | `s_ath` | Scripted | Random |
|---|---|---|---|---|---|---|
| all (32) | 37.7 ± 2.1 | 40.3 ± 1.1 | 28.5 ± 0.9 | 22.5 ± 1.0 | 19.0 | 13.3 |
| training | 55.6 ± 1.5 | 64.7 ± 2.7 | 45.8 ± 2.0 | 62.6 ± 3.7 | – | – |
| untrained | 21.9 ± 3.4 | 18.9 ± 1.4 | 13.3 ± 0.4 | 16.7 ± 0.9 | – | – |
| run and jump (8) | 24.7 ± 4.3 | 17.4 ± 3.7 | 9.7 ± 1.6 | 12.9 ± 1.1 | 17.3 | 11.3 |
| athletic (3) | 23.7 ± 2.3 | 21.9 ± 1.1 | 24.3 ± 3.7 | 33.3 ± 6.9 | 15.5 | 14.6 |
| castle (2) | 21.7 ± 10.2 | 24.2 ± 7.8 | 15.1 ± 1.7 | 20.2 ± 5.9 | 19.4 | 11.8 |
| underwater (1) | 27.5 ± 11.7 | 27.5 ± 12.2 | 19.3 ± 9.3 | 21.5 ± 12.4 | 33.9 | 20.4 |
| early stage (4) | 21.7 ± 8.8 | 18.4 ± 4.4 | 12.1 ± 0.7 | 17.1 ± 3.0 | 13.4 | 12.1 |
| late stage (5) | 26.8 ± 4.7 | 20.8 ± 6.7 | 11.7 ± 2.2 | 21.1 ± 5.1 | 20.7 | 13.0 |
| remake (2) | 22.4 ± 1.2 | 28.4 ± 9.8 | 22.3 ± 1.1 | 24.8 ± 2.0 | 18.4 | 12.2 |
| validation (2) | 23.2 ± 16.0 | 9.4 ± 2.3 | 14.6 ± 3.9 | 10.4 ± 2.8 | 14.8 | 10.1 |
| new layout (5) | 24.7 ± 3.7 | 17.3 ± 6.2 | 10.0 ± 0.6 | 17.7 ± 1.6 | 18.5 | 11.7 |
| test: harder remake (4) | 24.4 ± 1.6 | 25.9 ± 2.8 | 22.8 ± 4.3 | 30.4 ± 5.5 | 21.5 | 15.7 |

**Replays differ slightly from the stored evaluations:** in 146 of 20,880 games (0.7%), replaying a checkpoint gives a different result from the evaluation stored during training. The likely cause is the hardware (GPU during training, CPU now), which flips near-tied action choices. The final-checkpoint tables agree within a point (e.g. `gen_hl_long` test: 22 stored, 21.8 replayed).

## Reproduction check: Member 1's models

| | Mean stages cleared, last 5 evals (seeds 1/2/3) | Final greedy game, stages cleared |
|---|---|---|
| HL-Gauss, Member 1 original (PDF, σ 1.5) | 1.56 / 1.68 / 1.76 (mean 1.67) | 2 / 2 / 2 |
| HL-Gauss, reproduced (PDF, σ 1.5; first round) | 1.68 / 1.68 / 1.68 (mean 1.68) | 2 / 2 / 2 |
| **HL-Gauss, CDF, σ 1.0 (`m1_hl`)** | 1.80 / 1.84 / 1.68 (mean 1.77) | 2 / 2 / 2 |
| Baseline, Member 1 original | 0.84 / 1.24 / 1.08 (mean 1.05) | 1 / 2 / 1 |
| **Baseline, reproduced (`m1_base`)** | 1.16 / 1.00 / 1.20 (mean 1.12) | 1 / 1 / 1 |

The exact reproductions (PDF HL-Gauss and the baseline) match Member 1's originals within seed noise, so the code and setup are faithful. The CDF version used from here on does at least as well on Member 1's own task.

## PDF vs CDF

The first round built the HL-Gauss target from the Gaussian's density at each bin centre (PDF, normalized). It used bin width 13.80, σ = 1.5 × 13.80 = 20.7, and centres from -70 to 620. The CDF version uses the probability mass inside each bin, with bin width 13.53, σ = 1.0 × 13.53 = 13.5, and centres from -63.2 to 613.2. The targets and σ changed together, so this compares the two configurations as a whole.

Test-level progress (%) on all 12 test levels. "Last 5" is the mean of the final five evaluations (800k–1M; 600k–1M for `m1_hl`), which smooths out checkpoint noise.

| Experiment | Final: PDF | Final: CDF | Last 5: PDF | Last 5: CDF | Difference (last 5) |
|---|---|---|---|---|---|
| `m1_hl` | 16±1 | 13±2 | 15.9 | 14.9 | −1.1 |
| `s_run` | 14±3 | 15±2 | 15.4 | 13.7 | −1.7 |
| `s_ath` | 20±3 | 20±2 | 18.5 | 18.5 | +0.0 |
| `s_castle` | 17±3 | 18±2 | 16.2 | 15.7 | −0.5 |
| `era_early` | 20±1 | 17±3 | 18.9 | 18.3 | −0.6 |
| `era_late` | 13±2 | 14±1 | 16.3 | 16.4 | +0.1 |
| `gen_hl` | 21±4 | 24±4 | 18.8 | 21.6 | +2.8 |
| **Mean of 7** | 17 | 17 | 17.1 | 17.0 | −0.1 |

In distance, the mean of 7 is 506 px (PDF) vs 502 px (CDF) over the last 5 evaluations.

- **About the same.** Training-level progress is also unchanged on average.
- **Validation looks higher with CDF at the final checkpoint** for every experiment, but the last-5 averages are mixed. Validation has only 2 levels, so we don't read anything into it.
- **The generalist is the only visible difference** (+2.8; seeds 17/20/19 → 23/22/20). That's suggestive, but not conclusive with 3 seeds.
- **Two first-round observations did not survive the rerun.** Both rested on 1–2 levels per cell:
  - the castle specialist leading on held-out castles (PDF 23 vs at most 19 for the others; CDF 19, behind `gen_hl` 22 and `gen_hl_long` 24)
  - the early model leading on early tests (PDF 16 vs 13, CDF 12 vs 16)

## Observations

1. **HL-Gauss beats the baseline at 1 and 15 training levels and ties at 7.** Test progress % (distance px):

   | Training levels | Test: HL-Gauss vs baseline | Last 5 evals | Novel enemy |
   |---|---|---|---|
   | 1 (Member 1) | 13 vs 9 (390 vs 273) | 15 vs 12 | 10 vs 8 |
   | 7 run & jump | 15 vs 15 (450 vs 442) | 14 vs 15 | 20 vs 15 |
   | 15 (`gen_*`) | 24 vs 14 (728 vs 415) | 22 vs 17 | 24 vs 10 |

   At 15 levels the gap is largest on the never-seen Lakitu levels. This agrees with the paper's claim that the classification loss helps with varied training. Once checkpoint noise is smoothed, though, the gap at 15 levels (+5) is close to the gap at 1 level (+3), and at 7 run & jump levels there's no gap. The results don't show "the more levels, the bigger the advantage".
2. **Training on more levels trades training-level skill for generalization.** `gen_hl` is the weakest HL-Gauss model on its own training levels (56%, 13% cleared) but the best on the test levels (24%). With 1M steps over 15 levels, each level gets only about 67k steps.
3. **More steps help the training levels, not new levels (`gen_hl_long`).** At 3M steps (about 200k per level), training-level progress rises from 56% to 65%. Test progress has been flat at about 19–21% since 500k steps; the 24% at 1M was a good checkpoint, not a trend. So the generalist isn't held back by too little data per level, but by interference or memorization. More compute alone won't close the gap. Changes aimed at generalization (more varied starts, augmentation, a larger replay buffer) are the more promising lever. `gen_hl_long` is still the second-best model on the test levels (22%).
4. **Only the athletic specialist clearly transfers to its own type** (33% on held-out athletic levels; every other model reaches at most 24%).
   - The castle specialist doesn't stand out on the 2 held-out castles (19%, against 20–24% for `s_ath`, `gen_hl` and `gen_hl_long`).
   - The run & jump specialist reaches 16% on run levels, about the scripted policy's 17%.
   - `gen_hl` is best on run levels (25%).
5. **Era: late training data doesn't help on late tests.** `era_late` reaches 13% on late tests: below `era_early` (18%) and the scripted policy (21%), and level with random (13%). The same holds in the PDF round (13% vs 20%). This supports "later worlds are harder" over "later worlds need later-world data".
   - The remakes 5-3/5-4 favour `era_early` (23 vs 16), whose training set holds their originals: near transfer works.
   - The early-tests column flips between rounds and has a ±4–6 spread, so treat it as a tie.
6. **Reference policies set a high floor.** On the 12 test levels a random policy reaches 13% and a scripted "hold right + jump" policy 19%.
   - **Above scripted:** only `gen_hl` (24%), `gen_hl_long` (22%) and `s_ath` (20%).
   - **Below scripted:** the other 8 models (9–18%).
   - **At or below random:** `m1_hl` (13%) and `m1_base` (9%).
   - **Underwater:** the scripted policy beats every model on 7-2.
7. **Nobody clears an unseen level**, even with 3M steps. We expected this (README, "Check first" item 3), so the comparisons rely on progress and distance.
8. **The HL-Gauss value range fits.** The clip fractions in `progress.csv` (the share of targets outside the range) are 0 in every CDF run.
9. **Final checkpoints are noisy.** A single evaluation swings by several points (for example, `gen_hl` reads 24% at its final checkpoint and 22% over its last 5). With 3 seeds, only gaps well beyond about 3–5 points should be treated as findings. Choosing checkpoints by validation score would be a natural next step.

**Not run:** `merge_run_ath` (optional). The reference policies are in `results_multilevel_eval/`.

## Commands

```bash
python ml_summarize.py results_multilevel results_multilevel_eval                                        # Table A (+ scripted; random is in course_metric_reference because its games are not greedy)
python ml_summarize.py results_multilevel results_multilevel_eval --metric distance                      # Table A in pixels (--metric works with every command)
python ml_summarize.py results_multilevel results_multilevel_eval --by split                             # "All 12 test levels" column
python ml_summarize.py results_multilevel results_multilevel_eval --by type                              # Table B
python ml_summarize.py results_multilevel results_multilevel_eval --only era_early,era_late,ref_scripted --by era   # Table C
python ml_summarize.py results_multilevel --only gen_hl_long --by split --step 2000000                   # Table D, one step at a time
python ml_summarize.py results_multilevel_pdf --by split                                                 # first round (PDF)
python ml_eval_course.py results_multilevel/*/step_*.pt results_multilevel/*/final.pt --out results_multilevel_eval/course_metric   # shared group metric, every checkpoint (~10 s each)
python ml_eval_course.py ref:scripted ref:random --out results_multilevel_eval/course_metric_reference    # references, shared metric
```
