# Super Mario RL — HL-Gauss DDQN

CS-224 Final Project. We replace the standard SmoothL1 regression loss in DDQN with **HL-Gauss** (Histogram Loss with Gaussian smoothing), a classification-based value learning objective from [Stop Regressing (Imani & White, 2024)](Stop%20Regressing%20.pdf).

> See [`README_course.md`](README_course.md) for the original course setup and submission instructions.

---

## Our files

| File | Description |
|---|---|
| `hl_gauss.py` | HL-Gauss loss: bins, Gaussian targets, cross-entropy |
| `config.py` | Loads `config/*.yaml` into typed dataclasses |
| `config/config.yaml` | Master config (HL-Gauss enabled, 1M steps fine-tuning) |
| `config/config_baseline.yaml` | Same but `hl_gauss.enabled: false` (SmoothL1 baseline) |
| `config/config_hlgauss_scratch.yaml` | HL-Gauss training from random weights |
| `config/config_baseline_scratch.yaml` | Baseline training from random weights |
| `train.py` | Training loop — reads a config yaml, saves checkpoints + progress |
| `summarize_search.py` | Aggregates `progress.csv` files across a sweep |
| `run_*.sh`, `smoke_test.sh`, `check_progress.sh` | Scripts for running experiments, sweeps, and monitoring progress on Ibex (Slurm) |

---

## Approach

Standard DDQN uses SmoothL1 loss to regress Q-values as scalars. HL-Gauss instead:

1. Discretizes the Q-value range `[min_value, max_value]` into `num_bins` evenly-spaced bins
2. Converts each scalar TD target into a Gaussian-smoothed probability distribution over bins
3. Trains the network with categorical cross-entropy
4. Recovers Q-values at inference via the dot product of the softmax output and bin centers

Key hyperparameters (in `config/config.yaml`):

```yaml
hl_gauss:
  enabled: true
  num_bins: 101
  min_value: -10.0
  max_value: 600.0
  sigma_ratio: 0.75   # sigma = sigma_ratio × bin_width (paper default)
```

---

## Running experiments

### Setup

Follow the environment setup in [`README_course.md`](README_course.md).

### Single run

```bash
python train.py                             # uses config/config.yaml
python train.py config/config_baseline.yaml # baseline (SmoothL1)
```

Generated configs are in `configs_generated/`. Monitor with:

```bash
squeue -u $USER
bash check_progress.sh
python summarize_search.py results_hp/
```

---

Checkpoint `.pt` files are excluded from git (too large). Only `config.yaml`, `progress.csv`, and `curves.json` are tracked.
