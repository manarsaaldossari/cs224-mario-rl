#!/bin/bash
# =============================================================================
# From-scratch training: baseline (SmoothL1) vs HL-Gauss, 3 seeds each.
#
# Both methods start from random weights (init_checkpoint: null) so the
# comparison is a clean regression-vs-classification test with no warm-start.
#
# HL-Gauss settings come from the overnight search (best run: o01):
#   51 bins, range [-70, 620], sigma_ratio 0.75  → σ ≈ 10.4 (bin_width 13.8)
#
# Usage:
#   bash run_scratch.sh                   # submit all 6 jobs
#   DRY_RUN=1 bash run_scratch.sh         # only write configs, do not submit
#   ONLY=baseline bash run_scratch.sh     # submit only baseline runs
#   ONLY=hlgauss bash run_scratch.sh      # submit only HL-Gauss runs
#   SEEDS="1 2" bash run_scratch.sh       # override seeds (default: 1 2 3)
#
# Results in results_scratch/; logs in logs/scratch/.
# Monitor:  python summarize_search.py results_scratch
# =============================================================================

set -e
cd "$(dirname "$0")"

SEEDS_DEFAULT="1 2 3"
read -r -a SEEDS <<< "${SEEDS:-$SEEDS_DEFAULT}"
STEPS=${STEPS:-1000000}
EVAL_EVERY=${EVAL_EVERY:-50000}
EVAL_GAMES=${EVAL_GAMES:-5}
RESULTS_DIR="results_scratch"
CONFIGS_DIR="configs_generated/scratch"
mkdir -p "$RESULTS_DIR" "$CONFIGS_DIR" logs/scratch

# method | config template | note
METHODS=(
    "baseline|config_baseline_scratch|SmoothL1 regression from scratch"
    "hlgauss|config_hlgauss_scratch|HL-Gauss 51 bins [-70,620] sigma=0.75 from scratch"
)

# 1M steps ≈ 1M/90 steps/s ≈ 185 min + 20 evals × 5 games ≈ 220 min → 4h safe
time_limit="04:30:00"

n=0
for spec in "${METHODS[@]}"; do
    IFS='|' read -r method template note <<< "$spec"
    [ -n "$ONLY" ] && ! [[ "$method" =~ $ONLY ]] && continue

    for seed in "${SEEDS[@]}"; do
        run_name="${method}_scratch_seed${seed}"
        out_dir="${RESULTS_DIR}/${run_name}"
        config_dst="${CONFIGS_DIR}/${run_name}.yaml"

        sed -e "s|seed: PLACEHOLDER|seed: ${seed}|" \
            -e "s|output_dir: PLACEHOLDER|output_dir: \"${out_dir}\"|" \
            -e "s|^\(  total_steps:\).*|\1 ${STEPS}|" \
            -e "s|^\(  eval_every:\).*|\1 ${EVAL_EVERY}|" \
            -e "s|^\(  snapshot_every:\).*|\1 ${EVAL_EVERY}|" \
            -e "s|^\(  eval_games:\).*|\1 ${EVAL_GAMES}|" \
            "config/${template}.yaml" > "$config_dst"

        # Sanity checks
        grep -q "seed: ${seed}" "$config_dst" || { echo "bad seed in ${config_dst}"; exit 1; }
        grep -q "init_checkpoint: null" "$config_dst" || { echo "ERROR: ${config_dst} still has a checkpoint!"; exit 1; }
        grep -q "eps_start: 1.0" "$config_dst" || { echo "ERROR: ${config_dst} eps_start is not 1.0!"; exit 1; }

        n=$((n + 1))
        if [ -n "$DRY_RUN" ]; then
            printf "[dry run] %-36s  %s\n" "$run_name" "$note"
            continue
        fi

        echo "Submitting ${run_name}"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${run_name}
#SBATCH --output=logs/scratch/${run_name}_%j.out
#SBATCH --error=logs/scratch/${run_name}_%j.err
#SBATCH --time=${time_limit}
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G

cd ~/Courses/RL/Project/final_project-2
source .venv/bin/activate
mkdir -p "${out_dir}"
python train.py "${config_dst}"
EOF
    done
done

echo ""
echo "${n} runs $([ -n "$DRY_RUN" ] && echo 'configured (dry run)' || echo 'submitted')."
echo "  ${STEPS} steps, eval every ${EVAL_EVERY} x ${EVAL_GAMES} games."
echo "  Seeds: ${SEEDS[*]}"
echo "Monitor: python summarize_search.py results_scratch"
