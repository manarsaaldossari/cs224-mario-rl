#!/bin/bash
# =============================================================================
# HL-Gauss hyperparameter search, phase 1: 20 (v_min, v_max, num_bins) configs, short runs, seed 1.
#
# Usage:  bash run_hparam_search.sh                  # submit all 20
#         DRY_RUN=1 bash run_hparam_search.sh        # only write configs
#         ONLY='^hp(01|18)_' bash run_hparam_search.sh   # submit a subset (regex on run name)
#
# Overridable:  STEPS (default 200000), EVAL_EVERY (default 50000), EVAL_GAMES (default 1), SEED (default 1)
#
# Everything else comes from config/config_hlgauss.yaml (one_stage=false, distillation 5k states / 3k updates,
# sigma = 0.75 x bin width). Read the [distill] line and the clip lo/hi columns in each log:
# out-of-range TD targets are clamped to the support, and clip_low_frac / clip_high_frac say how often.
# Phase 2 (top configs x 3 seeds x 1M steps) is a separate step once phase-1 results are in.
# =============================================================================

set -e
cd "$(dirname "$0")"

STEPS=${STEPS:-200000}
EVAL_EVERY=${EVAL_EVERY:-50000}
EVAL_GAMES=${EVAL_GAMES:-1}
SEED=${SEED:-1}
RESULTS_DIR="results_hp"
CONFIGS_DIR="configs_generated/hp"
mkdir -p "$RESULTS_DIR" "$CONFIGS_DIR" logs/hp

# id | v_min | v_max | num_bins | note
GRID=(
    "01|80.0|130.0|51|narrow: tight around Q mean"
    "02|80.0|130.0|101|narrow: tight, finer"
    "03|80.0|130.0|201|narrow: tight, very fine"
    "04|60.0|160.0|51|narrow: wider margin"
    "05|60.0|160.0|101|narrow: wider margin, fine"
    "06|60.0|160.0|201|narrow: wider margin, very fine"
    "07|0.0|200.0|51|medium: low floor, medium ceiling"
    "08|0.0|200.0|101|medium: same, finer"
    "09|0.0|200.0|201|medium: same, fine"
    "10|50.0|250.0|101|medium: shifted up"
    "11|50.0|250.0|201|medium: shifted up, fine"
    "12|0.0|300.0|101|wide: covers some stage-clear"
    "13|0.0|300.0|201|wide: same, finer"
    "14|0.0|300.0|301|wide: same, fine"
    "15|0.0|600.0|201|wide: full coverage"
    "16|0.0|600.0|301|wide: full, finer"
    "17|0.0|600.0|601|wide: full, fine"
    "18|-10.0|600.0|101|control: original failure"
    "19|-10.0|10.0|51|control: paper's Atari range"
    "20|50.0|150.0|101|narrow: another narrow option"
)

# A run needs ~30 min of training per 200k steps at ~110 steps/s, plus distillation and evals.
time_limit=$(python3 -c "import math; m = math.ceil(${STEPS} / 110 / 60 * 1.5) + 20; print(f'{m // 60:02d}:{m % 60:02d}:00')")

n=0
for spec in "${GRID[@]}"; do
    IFS='|' read -r id vmin vmax bins note <<< "$spec"
    name="hp${id}_r${vmin%.0}_${vmax%.0}_b${bins}"
    [ -n "$ONLY" ] && ! [[ "$name" =~ $ONLY ]] && continue
    run_name="${name}_seed${SEED}"
    out_dir="${RESULTS_DIR}/${run_name}"
    config_dst="${CONFIGS_DIR}/${run_name}.yaml"

    sed -e "s|seed: PLACEHOLDER|seed: ${SEED}|" \
        -e "s|output_dir: PLACEHOLDER|output_dir: \"${out_dir}\"|" \
        -e "s|^\(  total_steps:\).*|\1 ${STEPS}|" \
        -e "s|^\(  eval_every:\).*|\1 ${EVAL_EVERY}|" \
        -e "s|^\(  snapshot_every:\).*|\1 ${EVAL_EVERY}|" \
        -e "s|^\(  eval_games:\).*|\1 ${EVAL_GAMES}|" \
        -e "s|^\(  one_stage:\).*|\1 false|" \
        -e "s|^\(  num_bins:\).*|\1 ${bins}|" \
        -e "s|^\(  min_value:\).*|\1 ${vmin}|" \
        -e "s|^\(  max_value:\).*|\1 ${vmax}|" \
        "config/config_hlgauss.yaml" > "$config_dst"
    sed -i "1i # hp search ${id}: ${note}" "$config_dst"

    for check in "num_bins: ${bins}" "min_value: ${vmin}" "max_value: ${vmax}" "total_steps: ${STEPS}"; do
        grep -q "$check" "$config_dst" || { echo "bad config ${config_dst}: missing '${check}'"; exit 1; }
    done

    n=$((n + 1))
    if [ -n "$DRY_RUN" ]; then
        printf "[dry run] %-26s v=[%6s, %5s] bins=%3s width=%5s  (%s)\n" "$name" "$vmin" "$vmax" "$bins" \
            "$(python3 -c "print(f'{(${vmax} - ${vmin}) / (${bins} - 1):.2f}')")" "$note"
        continue
    fi
    echo "Submitting ${run_name} → ${out_dir}"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${run_name}
#SBATCH --output=logs/hp/${run_name}_%j.out
#SBATCH --error=logs/hp/${run_name}_%j.err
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

echo ""
echo "${n} runs $([ -n "$DRY_RUN" ] && echo 'configured (dry run)' || echo 'submitted'): ${STEPS} steps, eval every ${EVAL_EVERY} (${EVAL_GAMES} game(s)), time limit ${time_limit}."
