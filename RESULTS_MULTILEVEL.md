# Multi-Level Generalization: Results (Member 2)

These are the 33 runs of the study: 11 experiments × 3 seeds, all trained from scratch. Every run uses 1M steps, except `gen_hl_long`, which uses 3M. They use the final hyperparameters in [`config/multilevel/hparams.yaml`](config/multilevel/hparams.yaml).

- **HL-Gauss:** the paper-exact CDF targets (`use_cdf: true`, from branch `manar-exp-cdf`) with sigma_ratio 1.0.
- **First round:** an earlier round used the PDF approximation with sigma_ratio 1.5. Those 21 HL-Gauss runs are in [`results_multilevel_pdf/`](results_multilevel_pdf/), and the PDF vs CDF section compares the two rounds.
- **Hardware:** one A100 80GB PCIe on Runpod, 10 runs at a time sharing the GPU through NVIDIA MPS. A 1M-step run took about 3–3.5 h; the CDF round took about 10.5 h in total.
- **Raw data:** `results_multilevel/<experiment>_seed<N>/`, with `progress.csv`, `eval_levels.csv`, `level_stats.csv` and `config.yaml`. The checkpoints (`final.pt`, plus `step_*.pt` every 50k steps) are not in git because they are too large.
- **Visual report:** [reports/multilevel_report.html](reports/multilevel_report.html), also online at https://claude.ai/artifact/2ZJi8yYmUS6rRGoyEb3BqL.
- **Reproduce the tables:** see the commands at the end.

**How to read the cells:** `progress ± std (completion)`.

- **Progress:** how far Mario gets through a level before dying or reaching the flag, as a % of the level's length, averaged over levels and over 3 seeds. The model plays greedily (always its best-rated action) and starts at that level's beginning. Every number is from the final checkpoint unless stated otherwise.
- **Completion:** the % of games where the flag was reached.

> **Caveat:** no model ever finished 17 of the 29 levels, so their lengths are provisional: the furthest point any run reached, across both rounds and the reference policies. Progress on those levels is a lower-bound approximation, so compare models with each other rather than reading the % literally.
>
> **Level lengths:** these are pinned in [`ml_level_lengths.json`](ml_level_lengths.json), so every table (CDF, PDF, references) uses the same lengths. Because of this, the first-round numbers differ by a point or two from the preliminary tables shared earlier.

## Table A: by test category

| Experiment | Own train levels | Val | Test: unseen | Test: novel enemy | Test: remake | **All 12 test levels** |
|---|---|---|---|---|---|---|
| `m1_hl`: Member 1 HL-Gauss (CDF) | 87±12 (67) | 12±2 | 22±0 | 14±1 | 41±5 | 26±2 |
| `m1_base`: Member 1 baseline (reproduced) | 73±7 (50) | 10±6 | 19±1 | 12±5 | 24±8 | 19±3 |
| `s_run`: Run & Jump | 69±4 (29) | 31±16 | 26±5 | 25±2 | 26±3 | 26±3 |
| `s_run_base`: Run & Jump, baseline | 67±5 (19) | 25±11 | 29±5 | 19±6 | 27±9 | 26±6 |
| `s_ath`: Athletic | 80±4 (8) | 15±4 | 35±2 | 15±1 | **54±6** | 36±1 |
| `s_castle`: Castle | 94±8 (78) | 14±4 | 36±2 | 18±6 | 35±5 | 31±2 |
| `era_early` | 86±13 (40) | 22±4 | 29±3 | 18±2 | 43±9 | 31±4 |
| `era_late` | 78±7 (27) | 20±4 | 32±8 | 16±4 | 28±3 | 27±2 |
| `gen_hl`: all 15, HL-Gauss | 61±2 (13) | 33±24 | **41±3** | **31±13** | 47±3 | **40±4** |
| `gen_base`: all 15, baseline | 50±2 (2) | 21±6 | 22±1 | 13±2 | 45±6 | 28±2 |
| `gen_hl_long`: all 15, HL-Gauss, 3M steps | 70±2 (16) | 17±8 | 31±9 | **31±16** | 50±4 | 37±4 |
| *Scripted run & jump (reference)* | – | 22 | 32 | 20 | 38 | 31 |
| *Random (reference, 5 games/level)* | – | 13 | 22 | 17 | 25 | 22 |

No model completes a validation or test level, so the completion figure (0) is left out of those columns.

## Table B: by level type (held-out levels)

Held-out levels are the 14 validation and test levels: 8 run, 3 athletic, 2 castle and 1 underwater. The castle and underwater columns rest on only 1–2 levels.

| Experiment | Run | Athletic | Castle | Underwater |
|---|---|---|---|---|
| `m1_hl` | 14±2 | 59±3 | 14±10 | 24±24 |
| `m1_base` | 12±3 | 37±3 | 3±1 | 33±27 |
| `s_run` | 24±5 | 42±1 | 21±16 | 14±11 |
| `s_run_base` | 23±2 | 34±3 | 15±11 | 40±18 |
| `s_ath` | 20±1 | **72±9** | 31±8 | 30±16 |
| `s_castle` | 21±1 | 53±6 | 29±6 | 16±7 |
| `era_early` | 21±2 | 59±4 | 24±3 | 23±22 |
| `era_late` | 22±4 | 42±7 | 25±2 | 14±11 |
| `gen_hl` | **34±5** | 59±2 | 33±13 | 38±15 |
| `gen_base` | 15±3 | 59±4 | 24±3 | 29±15 |
| `gen_hl_long` | 25±5 | 57±1 | **37±12** | 38±16 |
| *Scripted* | 23 | 41 | 30 | 46 |
| *Random* | 16 | 33 | 22 | 20 |

## Table C: era matrix (test levels)

| Experiment | Early tests (3-4, 4-1, 4-2, 4-3) | Late tests (6-1, 7-1, 7-3, 8-2, 8-3) | Remakes 5-3/5-4 |
|---|---|---|---|
| `era_early` | 27±1 | **24±6** | **61±2** |
| `era_late` | 35±10 | 18±3 | 40±13 |
| *Scripted* | 29 | 24 | 43 |
| *Random* | 23 | 16 | 35 |

## Table D: the long generalist (`gen_hl_long`)

Training is deterministic for a given seed. The first 1M steps of `gen_hl_long` are therefore identical to `gen_hl`, and `gen_hl_long` is `gen_hl` trained for 2M more steps. Rows 1–3 are means over all evaluations in each window (every 50k steps); the last row compares single checkpoints.

| Steps | Own train levels | Test levels (12) | Val |
|---|---|---|---|
| 500k – 1M | 59 | 36 | 21 |
| 1M – 2M | 64 | 33 | 20 |
| 2M – 3M | 66 | 34 | 16 |
| Final checkpoint: 1M (`gen_hl`) → 3M | 61 (13) → 70 (16) | 40 → 37 | 33 → 17 |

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

Test-level progress on all 12 test levels, using the same level lengths for both rounds. "Last 5" is the mean of the final five evaluations (800k–1M; 600k–1M for `m1_hl`), which smooths out checkpoint noise.

| Experiment | Final: PDF | Final: CDF | Last 5: PDF | Last 5: CDF | Difference (last 5) |
|---|---|---|---|---|---|
| `m1_hl` | 30±2 | 26±2 | 29.5 | 28.2 | −1.3 |
| `s_run` | 25±3 | 26±3 | 27.0 | 24.6 | −2.4 |
| `s_ath` | 36±4 | 36±1 | 32.8 | 33.3 | +0.5 |
| `s_castle` | 28±4 | 31±2 | 27.2 | 27.6 | +0.4 |
| `era_early` | 35±2 | 31±4 | 33.8 | 33.3 | −0.5 |
| `era_late` | 25±2 | 27±2 | 28.1 | 29.0 | +0.9 |
| `gen_hl` | 37±5 | 40±4 | 33.2 | 36.9 | +3.7 |
| **Mean of 7** | 31 | 31 | 30.3 | 30.4 | +0.2 |

- **About the same.** Training-level progress is also unchanged on average.
- **Validation looks higher with CDF at the final checkpoint** for every experiment, but the last-5 averages are mixed. Validation has only 2 levels, so we don't read anything into it.
- **The generalist is the only visible difference** (+3.7; seeds 31/35/33 → 39/37/35). That's suggestive, but not conclusive with 3 seeds.
- **Two first-round observations did not survive the rerun.** Both rested on 1–2 levels per cell:
  - the castle specialist leading on held-out castles (PDF 35, CDF 29, with others catching up)
  - the early model leading on early tests (PDF 32 vs 29, CDF 27 vs 35)

## Observations

1. **HL-Gauss beats the baseline at 1 and 15 training levels and ties at 7.**

   | Training levels | Test: HL-Gauss vs baseline | Last 5 evals | Novel enemy |
   |---|---|---|---|
   | 1 (Member 1) | 26 vs 19 | 28 vs 22 | 14 vs 12 |
   | 7 run & jump | 26 vs 26 | 25 vs 26 | 25 vs 19 |
   | 15 (`gen_*`) | 40 vs 28 | 37 vs 30 | 31 vs 13 |

   At 15 levels the gap is largest on the never-seen Lakitu levels. This agrees with the paper's claim that the classification loss helps with varied training. Once checkpoint noise is smoothed, though, the gap at 15 levels (+7) is about the same as at 1 level (+6), and at 7 run & jump levels there's no gap. The results don't show "the more levels, the bigger the advantage".
2. **Training on more levels trades training-level skill for generalization.** `gen_hl` is the weakest HL-Gauss model on its own training levels (61%, 13% cleared) but the best on the test levels (40%). With 1M steps over 15 levels, each level gets only about 67k steps.
3. **More steps help the training levels, not new levels (`gen_hl_long`).** At 3M steps (about 200k per level), training-level progress rises from 61% to 70%. Test progress has been flat at about 33–36% since 500k steps; the 40% at 1M was a good checkpoint, not a trend. So the generalist isn't held back by too little data per level, but by interference or memorization. More compute alone won't close the gap. Changes aimed at generalization (more varied starts, augmentation, a larger replay buffer) are the more promising lever. `gen_hl_long` is still the second-best model on the test levels (37%).
4. **Only the athletic specialist clearly transfers to its own type** (72% on held-out athletic levels; every other model reaches at most 59%).
   - The castle specialist doesn't stand out on the 2 held-out castles (29%, against 31–37% for `s_ath`, `gen_hl` and `gen_hl_long`).
   - The run & jump specialist reaches 24% on run levels, about the scripted policy's 23%.
   - `gen_hl` is best on run levels (34%).
5. **Era: late training data doesn't help on late tests.** `era_late` reaches 18% on late tests: below `era_early` (24%) and the scripted policy (24%), and near random (16%). The same holds in the PDF round (17% vs 25%). This supports "later worlds are harder" over "later worlds need later-world data".
   - The remakes 5-3/5-4 strongly favour `era_early` (61 vs 40), whose training set holds their originals: near transfer works.
   - The early-tests column flips between rounds and has a ±10 spread, so treat it as a tie.
6. **Reference policies set a high floor.** On the 12 test levels a random policy reaches 22% and a scripted "hold right + jump" policy 31%. The best models are `gen_hl` 40%, `gen_hl_long` 37% and `s_ath` 36%. `m1_base` (19%) is the only model below random. Several models are at or below the scripted policy.
7. **Nobody clears an unseen level**, even with 3M steps. We expected this (README, "Check first" item 3), so the comparisons rely on progress.
8. **The HL-Gauss value range fits.** The clip fractions in `progress.csv` (the share of targets outside the range) are 0 in every CDF run.
9. **Final checkpoints are noisy.** A single evaluation swings by several points (for example, `gen_hl` reads 40% at its final checkpoint and 37% over its last 5). With 3 seeds, only gaps well beyond about 5 points should be treated as findings. Choosing checkpoints by validation score would be a natural next step.

**Not run:** `merge_run_ath` (optional). The reference policies are in `results_multilevel_eval/`.

## Commands

```bash
python ml_summarize.py results_multilevel results_multilevel_eval                                        # Table A (+ scripted; random is computed separately because its games are not greedy)
python ml_summarize.py results_multilevel results_multilevel_eval --by split                             # "All 12 test levels" column
python ml_summarize.py results_multilevel results_multilevel_eval --by type                              # Table B
python ml_summarize.py results_multilevel results_multilevel_eval --only era_early,era_late,ref_scripted --by era   # Table C
python ml_summarize.py results_multilevel --only gen_hl_long --by split --step 2000000                   # Table D, one step at a time
python ml_summarize.py results_multilevel_pdf --by split                                                 # first round (PDF), same level lengths
python ml_summarize.py results_multilevel results_multilevel_pdf results_multilevel_eval --write-lengths # rebuild ml_level_lengths.json
```
