#!/bin/bash
# =============================================================================
# From-scratch experiment: baseline (3 seeds) + HL-Gauss hyperparameter search
#
# Total: 22 jobs (3 baseline + 19 HL-Gauss), all from random weights.
#
# Folder structure:
#   results_fromscratch/
#     baseline/   seed1  seed2  seed3
#     hlgauss/
#       sigma_sweep/   (0.25, 0.50, 0.75★, 1.00, 1.50, 2.00)
#       bins_sweep/    (21, 101, 201, 401)   — 51 is in sigma_sweep default ★
#       range_sweep/   ([-70,200], [-70,400], [-70,900])
#       lr_sweep/      (1e-4, 5e-4, 1e-3)
#       eps_sweep/     (0.99990, 0.99995)
#       control/       original [-10,600]×101 bins
#
# Default HL-Gauss config (★): bins=51, range=[-70,620], sigma=0.75,
#   lr=2.5e-4, eps_decay=0.99999  — appears as sigma_sweep/sigma_0.75.
#   All other sweeps vary exactly one dimension from this default.
#
# Usage:
#   DRY_RUN=1 bash run_fromscratch.sh          # write configs, do NOT submit
#   bash run_fromscratch.sh                     # submit all 22 jobs
#   ONLY=sigma bash run_fromscratch.sh          # submit only sigma_sweep
#   ONLY=baseline bash run_fromscratch.sh       # submit only baseline
#   SEEDS="1 2" bash run_fromscratch.sh         # override baseline seeds
#
# Monitor:
#   python summarize_search.py results_fromscratch/baseline
#   python summarize_search.py results_fromscratch/hlgauss/sigma_sweep
#   # or all HL-Gauss at once:
#   python summarize_search.py results_fromscratch/hlgauss
# =============================================================================

set -e
cd "$(dirname "$0")"

STEPS=${STEPS:-1000000}
EVAL_EVERY=${EVAL_EVERY:-50000}
EVAL_GAMES=${EVAL_GAMES:-5}
read -r -a BASELINE_SEEDS <<< "${SEEDS:-1 2 3}"
HL_SEED=1

RESULTS_ROOT="results_fromscratch"
CONFIGS_DIR="configs_generated/fromscratch"
LOGS_DIR="logs/fromscratch"
mkdir -p "$CONFIGS_DIR" "$LOGS_DIR"

# 1M steps ≈ 185 min + 20 evals × 5 games ≈ 220 min → pad to 4:30
TIME_LIMIT="04:30:00"

# ---------------------------------------------------------------------------
# Helper: generate one config and optionally submit it
# Args: run_name  out_dir  base_template  method  [key=val ...]
# ---------------------------------------------------------------------------
make_run() {
    local run_name="$1" out_dir="$2" template="$3" method="$4"
    shift 4
    local config_dst="${CONFIGS_DIR}/${run_name}.yaml"

    local sed_args=(
        -e "s|seed: PLACEHOLDER|seed: ${HL_SEED}|"
        -e "s|output_dir: PLACEHOLDER|output_dir: \"${out_dir}\"|"
        -e "s|^\(  total_steps:\).*|\1 ${STEPS}|"
        -e "s|^\(  eval_every:\).*|\1 ${EVAL_EVERY}|"
        -e "s|^\(  snapshot_every:\).*|\1 ${EVAL_EVERY}|"
        -e "s|^\(  eval_games:\).*|\1 ${EVAL_GAMES}|"
    )
    # Apply key=val overrides
    for kv in "$@"; do
        local key="${kv%%=*}" val="${kv#*=}"
        case "$key" in
            lr)        sed_args+=(-e "s|^\(  lr:\).*|\1 ${val}|") ;;
            eps_decay) sed_args+=(-e "s|^\(  eps_decay:\).*|\1 ${val}|") ;;
            num_bins)  sed_args+=(-e "s|^\(  num_bins:\).*|\1 ${val}|") ;;
            min_value) sed_args+=(-e "s|^\(  min_value:\).*|\1 ${val}|") ;;
            max_value) sed_args+=(-e "s|^\(  max_value:\).*|\1 ${val}|") ;;
            sigma_ratio) sed_args+=(-e "s|^\(  sigma_ratio:\).*|\1 ${val}|") ;;
        esac
    done
    sed "${sed_args[@]}" "config/${template}.yaml" > "$config_dst"

    # Sanity
    grep -q "init_checkpoint: null" "$config_dst" || { echo "ERROR: ${config_dst} has a checkpoint!"; exit 1; }
    grep -q "eps_start: 1.0"        "$config_dst" || { echo "ERROR: ${config_dst} eps_start != 1.0"; exit 1; }

    n=$((n + 1))
    if [ -n "$DRY_RUN" ]; then
        printf "[dry] %-50s  %s\n" "$run_name" "$out_dir"
        return
    fi
    mkdir -p "$out_dir"
    echo "Submitting ${run_name}"
    sbatch <<SBATCH_EOF
#!/bin/bash
#SBATCH --job-name=${run_name}
#SBATCH --output=${LOGS_DIR}/${run_name}_%j.out
#SBATCH --error=${LOGS_DIR}/${run_name}_%j.err
#SBATCH --time=${TIME_LIMIT}
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G

cd ~/Courses/RL/Project/final_project-2
source .venv/bin/activate
mkdir -p "${out_dir}"
python train.py "${config_dst}"
SBATCH_EOF
}

# Same helper for baseline (varies seed, not HL-Gauss params)
make_baseline() {
    local seed="$1"
    local run_name="baseline_seed${seed}"
    local out_dir="${RESULTS_ROOT}/baseline/${run_name}"
    local config_dst="${CONFIGS_DIR}/${run_name}.yaml"

    sed -e "s|seed: PLACEHOLDER|seed: ${seed}|" \
        -e "s|output_dir: PLACEHOLDER|output_dir: \"${out_dir}\"|" \
        -e "s|^\(  total_steps:\).*|\1 ${STEPS}|" \
        -e "s|^\(  eval_every:\).*|\1 ${EVAL_EVERY}|" \
        -e "s|^\(  snapshot_every:\).*|\1 ${EVAL_EVERY}|" \
        -e "s|^\(  eval_games:\).*|\1 ${EVAL_GAMES}|" \
        "config/config_baseline_scratch.yaml" > "$config_dst"

    grep -q "init_checkpoint: null" "$config_dst" || { echo "ERROR baseline ${seed} has checkpoint!"; exit 1; }
    grep -q "eps_start: 1.0"        "$config_dst" || { echo "ERROR baseline ${seed} eps_start"; exit 1; }

    n=$((n + 1))
    if [ -n "$DRY_RUN" ]; then
        printf "[dry] %-50s  %s\n" "$run_name" "$out_dir"
        return
    fi
    mkdir -p "$out_dir"
    echo "Submitting ${run_name}"
    sbatch <<SBATCH_EOF
#!/bin/bash
#SBATCH --job-name=${run_name}
#SBATCH --output=${LOGS_DIR}/${run_name}_%j.out
#SBATCH --error=${LOGS_DIR}/${run_name}_%j.err
#SBATCH --time=${TIME_LIMIT}
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G

cd ~/Courses/RL/Project/final_project-2
source .venv/bin/activate
mkdir -p "${out_dir}"
python train.py "${config_dst}"
SBATCH_EOF
}

n=0

# ---------------------------------------------------------------------------
# BASELINE — 3 seeds
# ---------------------------------------------------------------------------
if [ -z "$ONLY" ] || [[ "baseline" =~ $ONLY ]]; then
    for seed in "${BASELINE_SEEDS[@]}"; do
        make_baseline "$seed"
    done
fi

# ---------------------------------------------------------------------------
# HL-GAUSS σ sweep — bins=51, range=[-70,620], vary sigma_ratio
# Default (★): sigma_ratio=0.75
# ---------------------------------------------------------------------------
if [ -z "$ONLY" ] || [[ "sigma" =~ $ONLY ]]; then
    for sigma in 0.25 0.50 0.75 1.00 1.50 2.00; do
        label=$(echo "$sigma" | sed 's/\./_/; s/^0_/0./; s/_0$//')
        name="sigma_${sigma}"
        make_run "${name}_seed${HL_SEED}" \
            "${RESULTS_ROOT}/hlgauss/sigma_sweep/${name}_seed${HL_SEED}" \
            "config_hlgauss_scratch" "hlgauss" \
            "sigma_ratio=${sigma}"
    done
fi

# ---------------------------------------------------------------------------
# HL-GAUSS bins sweep — range=[-70,620], sigma_ratio=0.75, vary bins
# (bins=51 already in sigma_sweep default)
# ---------------------------------------------------------------------------
if [ -z "$ONLY" ] || [[ "bins" =~ $ONLY ]]; then
    for bins in 21 101 201 401; do
        name="bins_${bins}"
        make_run "${name}_seed${HL_SEED}" \
            "${RESULTS_ROOT}/hlgauss/bins_sweep/${name}_seed${HL_SEED}" \
            "config_hlgauss_scratch" "hlgauss" \
            "num_bins=${bins}"
    done
fi

# ---------------------------------------------------------------------------
# HL-GAUSS range sweep — bins=51, sigma_ratio=0.75, vary [min,max]
# ([-70,620] already in sigma_sweep default)
# ---------------------------------------------------------------------------
if [ -z "$ONLY" ] || [[ "range" =~ $ONLY ]]; then
    for spec in "-70:200:-70_200" "-70:400:-70_400" "-70:900:-70_900"; do
        IFS=':' read -r vmin vmax label <<< "$spec"
        name="range_${label}"
        make_run "${name}_seed${HL_SEED}" \
            "${RESULTS_ROOT}/hlgauss/range_sweep/${name}_seed${HL_SEED}" \
            "config_hlgauss_scratch" "hlgauss" \
            "min_value=${vmin}.0" "max_value=${vmax}.0"
    done
fi

# ---------------------------------------------------------------------------
# HL-GAUSS lr sweep — bins=51, range=[-70,620], sigma_ratio=0.75, vary lr
# (lr=2.5e-4 already in sigma_sweep default)
# ---------------------------------------------------------------------------
if [ -z "$ONLY" ] || [[ "lr" =~ $ONLY ]]; then
    for lr in "1.0e-4" "5.0e-4" "1.0e-3"; do
        label=$(echo "$lr" | tr - _)
        name="lr_${label}"
        make_run "${name}_seed${HL_SEED}" \
            "${RESULTS_ROOT}/hlgauss/lr_sweep/${name}_seed${HL_SEED}" \
            "config_hlgauss_scratch" "hlgauss" \
            "lr=${lr}"
    done
fi

# ---------------------------------------------------------------------------
# HL-GAUSS eps_decay sweep — bins=51, range=[-70,620], sigma_ratio=0.75, lr=2.5e-4
# (eps_decay=0.99999 already in sigma_sweep default)
# eps=0.99990 → ε hits 0.05 at ~30k steps
# eps=0.99995 → ε hits 0.05 at ~60k steps
# ---------------------------------------------------------------------------
if [ -z "$ONLY" ] || [[ "eps" =~ $ONLY ]]; then
    for decay in "0.99990" "0.99995"; do
        label=$(echo "$decay" | tr -d '.')
        name="eps_${label}"
        make_run "${name}_seed${HL_SEED}" \
            "${RESULTS_ROOT}/hlgauss/eps_sweep/${name}_seed${HL_SEED}" \
            "config_hlgauss_scratch" "hlgauss" \
            "eps_decay=${decay}"
    done
fi

# ---------------------------------------------------------------------------
# CONTROL — original failed config [-10,600]×101 bins from scratch
# Tests whether the range (not warm-start) was why the original config failed.
# ---------------------------------------------------------------------------
if [ -z "$ONLY" ] || [[ "control" =~ $ONLY ]]; then
    make_run "control_original_seed${HL_SEED}" \
        "${RESULTS_ROOT}/hlgauss/control/control_original_seed${HL_SEED}" \
        "config_hlgauss_scratch" "hlgauss" \
        "num_bins=101" "min_value=-10.0" "max_value=600.0"
fi

# ---------------------------------------------------------------------------
echo ""
echo "${n} runs $([ -n "$DRY_RUN" ] && echo 'configured (dry run)' || echo 'submitted')."
echo "  ${STEPS} steps | eval every ${EVAL_EVERY} × ${EVAL_GAMES} games | HL seed: ${HL_SEED}"
echo ""
echo "Monitor:"
echo "  python summarize_search.py results_fromscratch/baseline"
echo "  python summarize_search.py results_fromscratch/hlgauss/sigma_sweep"
echo "  python summarize_search.py results_fromscratch/hlgauss   # all HL-Gauss"
