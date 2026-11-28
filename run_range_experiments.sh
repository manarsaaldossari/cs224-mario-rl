#!/bin/bash
# =============================================================================
# one_stage × HL-Gauss value-range sweep (3 seeds each)
#
# Usage:  bash run_range_experiments.sh            # submit all runs
#         DRY_RUN=1 bash run_range_experiments.sh  # only write configs
#
# Existing runs already cover one_stage=false:
#   results/baseline_seed*   (SmoothL1)
#   results/hlgauss_seed*    (HL-Gauss, range [-10, 600])
#
# New runs (num_bins = 101 everywhere, so only the range changes):
#   baseline_os1           one_stage=true                     control
#   hlgauss_os1_r-10_600   one_stage=true,  range [-10, 600]  old range
#   hlgauss_os1_r-70_560   one_stage=true,  range [-70, 560]  fits terminal flag target (~514) and deaths (~-59)
#   hlgauss_os0_r-70_620   one_stage=false, range [-70, 620]  fits bootstrapped flag target (~613) and deaths
#
# one_stage=true runs rotate training starts over 1-1, 1-2, 1-3 (training.start_stages); otherwise the agent
# would only ever train on 1-1. Evaluation always plays the full game from 1-1 (same as verify.py).
# =============================================================================

set -e
cd "$(dirname "$0")"

SEEDS=(1 2 3)
RESULTS_DIR="results"
CONFIGS_DIR="configs_generated"
mkdir -p "$RESULTS_DIR" "$CONFIGS_DIR" logs

# name | base method | one_stage | min | max | num_bins | seeds
#   (min/max/num_bins ignored for baseline; "-" num_bins = keep the base config's 101; "-" seeds = 1 2 3)
RUNS=(
    "baseline_os1|baseline|true|-|-|-|-"
    "hlgauss_os1_r-10_600|hlgauss|true|-10.0|600.0|-|-"
    "hlgauss_os1_r-70_560|hlgauss|true|-70.0|560.0|-|-"
    "hlgauss_os0_r-70_620|hlgauss|false|-70.0|620.0|-|-"
    # Range × bins sweep (single seed, one_stage=false): does a tight range that clips the flag beat one
    # that covers it, and do more bins help? Bin widths: 620→6.9 / 2.3, 200→2.7 / 0.9.
    "hlgauss_os0_r-70_620_b101|hlgauss|false|-70.0|620.0|101|1"
    "hlgauss_os0_r-70_620_b301|hlgauss|false|-70.0|620.0|301|1"
    "hlgauss_os0_r-70_200_b101|hlgauss|false|-70.0|200.0|101|1"
    "hlgauss_os0_r-70_200_b301|hlgauss|false|-70.0|200.0|301|1"
)

# ONLY=<regex> submits only matching run names, e.g. the 4-run sweep:
#   ONLY='_b(101|301)$' bash run_range_experiments.sh
n=0
for spec in "${RUNS[@]}"; do
    IFS='|' read -r name method one_stage vmin vmax bins seeds <<< "$spec"
    [ -n "$ONLY" ] && ! [[ "$name" =~ $ONLY ]] && continue
    run_seeds=("${SEEDS[@]}")
    [ "$seeds" != "-" ] && read -r -a run_seeds <<< "$seeds"
    for seed in "${run_seeds[@]}"; do
        run_name="${name}_seed${seed}"
        out_dir="${RESULTS_DIR}/${run_name}"
        config_dst="${CONFIGS_DIR}/${run_name}.yaml"

        sed_args=(-e "s|seed: PLACEHOLDER|seed: ${seed}|"
                  -e "s|output_dir: PLACEHOLDER|output_dir: \"${out_dir}\"|"
                  -e "s|^\(  one_stage:\).*|\1 ${one_stage}|")
        if [ "$one_stage" = "true" ]; then
            sed_args+=(-e "s|^\(  start_stage:.*\)$|\1\n  start_stages: [\"1-1\", \"1-2\", \"1-3\"]   # rotate starts (one_stage)|")
        fi
        if [ "$method" = "hlgauss" ]; then
            sed_args+=(-e "s|^\(  min_value:\).*|\1 ${vmin}|"
                       -e "s|^\(  max_value:\).*|\1 ${vmax}|")
            [ "$bins" != "-" ] && sed_args+=(-e "s|^\(  num_bins:\).*|\1 ${bins}|")
        fi
        sed "${sed_args[@]}" "config/config_${method}.yaml" > "$config_dst"

        # Sanity check: the generated config says what we intended
        grep -q "one_stage: ${one_stage}" "$config_dst" || { echo "bad one_stage in $config_dst"; exit 1; }
        if [ "$method" = "hlgauss" ]; then
            grep -q "min_value: ${vmin}" "$config_dst" && grep -q "max_value: ${vmax}" "$config_dst" \
                || { echo "bad range in $config_dst"; exit 1; }
            if [ "$bins" != "-" ]; then
                grep -q "num_bins: ${bins}" "$config_dst" || { echo "bad num_bins in $config_dst"; exit 1; }
            fi
        fi

        n=$((n + 1))
        if [ -n "$DRY_RUN" ]; then
            echo "[dry run] wrote ${config_dst}"
            continue
        fi
        echo "Submitting ${run_name} → ${out_dir}"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${run_name}
#SBATCH --output=logs/${run_name}_%j.out
#SBATCH --error=logs/${run_name}_%j.err
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G

cd ~/Courses/RL/Project/final_project-2
source .venv/bin/activate
mkdir -p logs "${out_dir}"
python train.py "${config_dst}"
EOF
    done
done

echo ""
echo "${n} runs $([ -n "$DRY_RUN" ] && echo 'configured (dry run)' || echo 'submitted')."
echo "Monitor with:  bash check_progress.sh"
