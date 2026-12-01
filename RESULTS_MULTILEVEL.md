# Multi-Level Generalization: Results (Member 2)

> **Preliminary: HL-Gauss runs use the earlier PDF targets.** For correctness we are switching HL-Gauss to the
> paper-exact CDF version (branch `manar-exp-cdf`, `use_cdf: true`) and will rerun the 21 HL-Gauss runs. The
> baseline runs and the reference policies don't use HL-Gauss and stay as they are. The two versions give almost
> identical targets, so the numbers should change only slightly, but treat the HL-Gauss rows below as provisional
> until the rerun. The PDF runs are in [`results_multilevel_pdf/`](results_multilevel_pdf/).

These are the 30 runs of the 10 "must" experiments: 3 seeds each, 1M steps each, from scratch. They use the final hyperparameters in [`config/multilevel/hparams.yaml`](config/multilevel/hparams.yaml).

- **Hardware:** one A100 80GB PCIe on Runpod, 10 runs at a time sharing the GPU through NVIDIA MPS. Each run took about 3–3.5 h; all 30 took about 10 h.
- **Raw data:** `results_multilevel_pdf/<experiment>_seed<N>/` for the HL-Gauss runs (PDF version) and `results_multilevel/` for the baselines, with `progress.csv`, `eval_levels.csv`, `level_stats.csv` and `config.yaml`. The `final.pt` checkpoints are not in git because they are too large.
- **Reproduce the tables:** see the commands at the end.

**How to read the cells:** `progress ± std (completion)`.

- **Progress:** how far Mario gets through a level before dying or reaching the flag, as a % of the level's length, averaged over levels and over 3 seeds. The model plays greedily (always its best-rated action) and starts at that level's beginning.
- **Completion:** the % of games where the flag was reached.

> **Caveat:** no model ever finished 19 of the 29 levels, so their lengths are provisional (the furthest point any model reached). Progress on those levels is a lower-bound approximation, so compare models with each other rather than reading the % literally.

## Table A: by test category (final checkpoint)

| Experiment | Own train levels | Val | Test: unseen | Test: novel enemy | Test: remake |
|---|---|---|---|---|---|
| `m1_hl`: Member 1 HL-Gauss (reproduced) | 84±14 (67) | 10±0 | 31±2 | 17±2 | 44±5 |
| `m1_base`: Member 1 baseline (reproduced) | 73±7 (50) | 10±6 | 20±1 | 13±5 | 24±9 |
| `s_run`: Run & Jump | 70±4 (24) | 22±7 | 25±2 | 26±8 | 30±9 |
| `s_run_base`: Run & Jump, baseline | 67±4 (19) | 25±11 | 31±6 | 22±7 | 27±10 |
| `s_ath`: Athletic | 88±8 (33) | 12±3 | 32±7 | 29±15 | 53±8 |
| `s_castle`: Castle | 98±2 (78) | 10±1 | 38±6 | 20±7 | 29±7 |
| `era_early` | 89±5 (40) | 20±8 | 34±7 | 24±8 | 52±4 |
| `era_late` | 73±12 (27) | 11±2 | 29±4 | 17±3 | 32±10 |
| `gen_hl`: all 15, HL-Gauss | 64±5 (7) | 19±2 | **35±4** | **36±17** | **49±4** |
| `gen_base`: all 15, baseline | 51±3 (2) | 21±6 | 23±1 | 15±2 | 47±6 |
| *Scripted run & jump (reference)* | – | 22 | 34 | 23 | 39 |
| *Random (reference, 5 games/level)* | – | 13 | 24 | 19 | 26 |

No model completes a validation or test level, so the completion figure (0) is left out of those columns.

## Table B: by level type (held-out levels)

| Experiment | Run | Athletic | Castle | Underwater |
|---|---|---|---|---|
| `m1_hl` | 17±3 | 64±4 | 27±9 | 16±8 |
| `m1_base` | 13±3 | 38±4 | 3±1 | 33±27 |
| `s_run` | 23±4 | 45±8 | 14±10 | 19±1 |
| `s_run_base` | 26±2 | 35±4 | 15±11 | 40±18 |
| `s_ath` | 23±2 | **78±16** | 25±1 | 20±1 |
| `s_castle` | 20±5 | 47±1 | **35±2** | 19±26 |
| `era_early` | 24±5 | 64±1 | 29±7 | 40±15 |
| `era_late` | 17±3 | 47±11 | 24±1 | 17±25 |
| `gen_hl` | **30±7** | 62±5 | 23±0 | 40±18 |
| `gen_base` | 16±3 | 63±5 | 24±3 | 29±15 |
| *Scripted* | 26 | 42 | 30 | 46 |
| *Random* | 17 | 35 | 22 | 20 |

## Table C: era matrix (test levels)

| Experiment | Early tests (3-4, 4-1, 4-2, 4-3) | Late tests (6-1, 7-1, 7-3, 8-2, 8-3) | Remakes 5-3/5-4 |
|---|---|---|---|
| `era_early` | 33±9 | **30±1** | **62±2** |
| `era_late` | 30±1 | 20±2 | 42±9 |
| *Scripted* | 30 | 29 | 44 |
| *Random* | 24 | 19 | 35 |

## Reproduction check: Member 1's models

| | Mean stages cleared, last 5 evals (seeds 1/2/3) | Final greedy game, stages cleared |
|---|---|---|
| HL-Gauss, Member 1 original | 1.56 / 1.68 / 1.76 (mean 1.67) | 2 / 2 / 2 |
| HL-Gauss, reproduced | 1.68 / 1.68 / 1.68 (mean 1.68) | 2 / 2 / 2 |
| Baseline, Member 1 original | 0.84 / 1.24 / 1.08 (mean 1.05) | 1 / 2 / 1 |
| Baseline, reproduced | 1.16 / 1.00 / 1.20 (mean 1.12) | 1 / 1 / 1 |

The reproduction matches the originals within seed noise, so `m1_hl` and `m1_base` can stand in for Member 1's checkpoints.

## First observations

These are provisional; validation-based decisions and statistics are still to come.

1. **HL-Gauss beats the baseline on unseen levels, and the gap is largest with the most varied training.**

   | Training levels | Unseen: HL-Gauss vs baseline | Novel enemy: HL-Gauss vs baseline |
   |---|---|---|
   | 1 (Member 1) | 31 vs 20 | 17 vs 13 |
   | 15 (`gen_*`) | 35 vs 23 | 36 vs 15 |

   This fits the paper's claim that HL-Gauss helps more when training is more varied. The 7-level Run & Jump pair is the exception: the baseline is as good or better there (31 vs 25 on unseen).
2. **Training on more levels trades training-level skill for generalization.** `gen_hl` is the weakest on its own training levels (64%, 7% cleared) but the best on unseen and novel-enemy levels. With 1M steps over 15 levels, each level gets only about 67k steps.
3. **Specialists transfer best to their own type.**
   - Athletic → athletic: 78
   - Castle → castle: 35, while `s_run` gets only 14 on castles
   - `gen_hl` is best on run-type levels: 30
4. **Era: the early model beats the late model even on late tests** (30 vs 20). This suggests "late levels are just harder", or that the late training levels are harder to learn from in 1M steps. The late model also learned its own training levels less well (73 vs 89).
5. **Reference policies set a high floor.** On the 12 test levels a random policy reaches 23% and a scripted "hold right + jump" policy 33%. The best models are `gen_hl` 40%, `s_ath` 39% and `era_early` 37%. `m1_base` (20%) is the only model below random. Several models are at or below the scripted policy.
6. **Nobody clears an unseen level within 1M steps.** We expected this (README, "Check first" item 3), so the comparisons rely on progress.
7. **The HL-Gauss value range fits.** The clip fractions in `progress.csv` (the share of targets outside the range) are about 0.

**Not run:** `gen_hl_long` (×3 budget, 3M steps) and `merge_run_ath` (optional). The reference policies are in `results_multilevel_eval/`.

The visual report is [reports/multilevel_report.html](reports/multilevel_report.html).

## Commands

```bash
python ml_summarize.py results_multilevel_pdf results_multilevel results_multilevel_eval   # Table A (+ scripted reference; random is computed separately because its games are not greedy)
python ml_summarize.py results_multilevel_pdf results_multilevel --by type                          # Table B
python ml_summarize.py results_multilevel_pdf results_multilevel --only era_early,era_late --by era # Table C
python ml_summarize.py results_multilevel_pdf results_multilevel --by level                         # per level
```
