#!/bin/bash
# =============================================================================
# Experiment 2 — CDF variant: same as hlgauss_exp2 but with use_cdf: true
#
# Identical to the hlgauss_exp2 portion of run_exp2.sh except:
#   - use_cdf: true  → paper-exact CDF Gaussian smoothing
#   - output: results_fromscratch/hlgauss_cdf_exp2/
#   - configs: configs_generated/exp2_cdf/
#
# Settings (unchanged from hlgauss_exp2):
#   - num_bins: 51, range: [-70, 620], sigma_ratio: 1.50, lr: 1e-4
#   - from scratch (no pretrained.pt), eps_start: 1.0, 1M steps
#
# Usage:
#   DRY_RUN=1 bash run_exp2_cdf.sh     # write configs, do NOT submit
#   bash run_exp2_cdf.sh               # submit all 3 jobs
# =============================================================================

set -e
cd "$(dirname "$0")"

STEPS=${STEPS:-1000000}
EVAL_EVERY=${EVAL_EVERY:-50000}
EVAL_GAMES=${EVAL_GAMES:-5}
SEEDS=(1 2 3)

RESULTS_ROOT="results_fromscratch"
CONFIGS_DIR="configs_generated/exp2_cdf"
LOGS_DIR="logs/exp2_cdf"
mkdir -p "$CONFIGS_DIR" "$LOGS_DIR"

TIME_LIMIT="04:30:00"

n=0

submit_job() {
    local run_name="$1" config_dst="$2" out_dir="$3"
    n=$((n + 1))
    if [ -n "$DRY_RUN" ]; then
        printf "[dry] %-55s  %s\n" "$run_name" "$out_dir"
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

# ---------------------------------------------------------------------------
# HL-GAUSS CDF — lr=1e-4, sigma_ratio=1.50, use_cdf=true — 3 seeds
# ---------------------------------------------------------------------------
for seed in "${SEEDS[@]}"; do
    run_name="hlgauss_cdf_lr1e4_sigma150_seed${seed}"
    out_dir="${RESULTS_ROOT}/hlgauss_cdf_exp2/${run_name}"
    config_dst="${CONFIGS_DIR}/${run_name}.yaml"

    sed \
        -e "s|seed: PLACEHOLDER|seed: ${seed}|" \
        -e "s|output_dir: PLACEHOLDER|output_dir: \"${out_dir}\"|" \
        -e "s|^\(  total_steps:\).*|\1 ${STEPS}|" \
        -e "s|^\(  eval_every:\).*|\1 ${EVAL_EVERY}|" \
        -e "s|^\(  snapshot_every:\).*|\1 ${EVAL_EVERY}|" \
        -e "s|^\(  eval_games:\).*|\1 ${EVAL_GAMES}|" \
        -e "s|^\(  lr:\).*|\1 1.0e-4|" \
        -e "s|^\(  sigma_ratio:\).*|\1 1.50|" \
        -e "s|^\(  use_cdf:\).*|\1 true|" \
        "config/config_hlgauss_scratch.yaml" > "$config_dst"

    # Sanity checks
    grep -q "init_checkpoint: null" "$config_dst" || { echo "ERROR ${run_name}: has checkpoint!"; exit 1; }
    grep -q "eps_start: 1.0"        "$config_dst" || { echo "ERROR ${run_name}: eps_start"; exit 1; }
    grep -q "1.0e-4"                "$config_dst" || { echo "ERROR ${run_name}: lr not set to 1.0e-4"; exit 1; }
    grep -q "1.50"                  "$config_dst" || { echo "ERROR ${run_name}: sigma_ratio not 1.50"; exit 1; }
    grep -q "use_cdf: true"         "$config_dst" || { echo "ERROR ${run_name}: use_cdf not true"; exit 1; }

    submit_job "$run_name" "$config_dst" "$out_dir"
done

# ---------------------------------------------------------------------------
echo ""
echo "${n} runs $([ -n "$DRY_RUN" ] && echo 'configured (dry run)' || echo 'submitted')."
echo "  ${STEPS} steps | eval every ${EVAL_EVERY} × ${EVAL_GAMES} games | use_cdf=true"
echo ""
echo "Monitor:"
echo "  python summarize_search.py results_fromscratch/hlgauss_cdf_exp2"
echo ""
echo "Compare against:"
echo "  python summarize_search.py results_fromscratch/hlgauss_exp2"
