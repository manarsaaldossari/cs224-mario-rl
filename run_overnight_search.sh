#!/bin/bash
# =============================================================================
# Overnight HL-Gauss search: 20 single-seed runs, 500k steps, one_stage=false.
#
# Usage:  bash run_overnight_search.sh             # submit all 20
#         DRY_RUN=1 bash run_overnight_search.sh   # only write configs
#         ONLY='^o0[1-5]_' bash run_overnight_search.sh   # subset (regex on run name)
# Then:   python summarize_search.py results_overnight
#
# Evidence it is built on (runs of 27-28 Nov):
#   - TD targets span about [-64, 609]; a floor of -70 never clipped, a ceiling of 200 clipped the flag
#     targets (~0.1%) and those runs learned slowest.
#   - 301 bins raised distillation agreement 69% -> 77%, but no distilled policy started at 2 stages.
#   - Median gap between the best and second-best action is 0.46; sigma = 0.75 x bin width is far larger.
#
# Groups (all HL-Gauss unless noted; default sigma_ratio 0.75, distill_updates 3000):
#   A  bins at full range [-70, 620]           51 / 101 / 201 / 401 / 601
#   B  sigma_ratio at [-70, 620] x 201 bins     0.25 / 0.5 / 1.5            (0.75 = A3)
#   C  distillation length at [-70, 620] x 201  10k / 30k updates           (3k = A3)
#   D  ceiling, floor -70, bin width ~2.3       160 / 300 / 450 / 620       (does clipping the flag hurt?)
#   E  floor, ceiling 620, bin width ~2.3       0 / 60, plus narrow [60, 160]   (does clipping deaths hurt?)
#   F  controls under the same protocol         original [-10, 600] x 101, regression baseline
#   G  combination                              [-70, 620] x 401, sigma 0.5, 30k distillation
# =============================================================================

set -e
cd "$(dirname "$0")"

STEPS=${STEPS:-500000}
EVAL_EVERY=${EVAL_EVERY:-25000}
EVAL_GAMES=${EVAL_GAMES:-5}        # game 1 greedy (= verify.py), games 2-5 with epsilon 0.02
SEED=${SEED:-1}
RESULTS_DIR="results_overnight"
CONFIGS_DIR="configs_generated/overnight"
mkdir -p "$RESULTS_DIR" "$CONFIGS_DIR" logs/overnight

# id | method | v_min | v_max | bins | sigma_ratio | distill_updates | note
GRID=(
    "01|hlgauss|-70.0|620.0|51|0.75|3000|A bins 51 (width 13.8)"
    "02|hlgauss|-70.0|620.0|101|0.75|3000|A bins 101 (width 6.9)"
    "03|hlgauss|-70.0|620.0|201|0.75|3000|A bins 201 (width 3.45)"
    "04|hlgauss|-70.0|620.0|401|0.75|3000|A bins 401 (width 1.73)"
    "05|hlgauss|-70.0|620.0|601|0.75|3000|A bins 601 (width 1.15)"
    "06|hlgauss|-70.0|620.0|201|0.25|3000|B sigma 0.25 x width"
    "07|hlgauss|-70.0|620.0|201|0.5|3000|B sigma 0.5 x width"
    "08|hlgauss|-70.0|620.0|201|1.5|3000|B sigma 1.5 x width"
    "09|hlgauss|-70.0|620.0|201|0.75|10000|C distillation 10k updates"
    "10|hlgauss|-70.0|620.0|201|0.75|30000|C distillation 30k updates"
    "11|hlgauss|-70.0|160.0|101|0.75|3000|D ceiling 160 (clips flag, width 2.3)"
    "12|hlgauss|-70.0|300.0|162|0.75|3000|D ceiling 300 (clips flag, width 2.3)"
    "13|hlgauss|-70.0|450.0|227|0.75|3000|D ceiling 450 (clips flag, width 2.3)"
    "14|hlgauss|-70.0|620.0|301|0.75|3000|D ceiling 620 (covers flag, width 2.3)"
    "15|hlgauss|0.0|620.0|271|0.75|3000|E floor 0 (clips deaths, width 2.3)"
    "16|hlgauss|60.0|620.0|245|0.75|3000|E floor 60 (clips low states, width 2.3)"
    "17|hlgauss|60.0|160.0|101|0.75|3000|E narrow [60,160] (clips both, width 1.0)"
    "18|hlgauss|-10.0|600.0|101|0.75|3000|F control: original range [-10,600] x 101"
    "19|baseline|-|-|-|-|-|F control: regression baseline"
    "20|hlgauss|-70.0|620.0|401|0.5|30000|G combo: 401 bins, sigma 0.5, 30k distillation"
)

time_limit="05:00:00"   # ~500k/90 steps/s = 93 min + evals (21 x 5 games) + up to 5 min distillation

n=0
for spec in "${GRID[@]}"; do
    IFS='|' read -r id method vmin vmax bins sigma distill note <<< "$spec"
    if [ "$method" = "baseline" ]; then
        name="o${id}_baseline"
    else
        name="o${id}_r${vmin%.0}_${vmax%.0}_b${bins}_s${sigma}_d$((distill / 1000))k"
    fi
    [ -n "$ONLY" ] && ! [[ "$name" =~ $ONLY ]] && continue
    run_name="${name}_seed${SEED}"
    out_dir="${RESULTS_DIR}/${run_name}"
    config_dst="${CONFIGS_DIR}/${run_name}.yaml"

    sed_args=(-e "s|seed: PLACEHOLDER|seed: ${SEED}|"
              -e "s|output_dir: PLACEHOLDER|output_dir: \"${out_dir}\"|"
              -e "s|^\(  total_steps:\).*|\1 ${STEPS}|"
              -e "s|^\(  eval_every:\).*|\1 ${EVAL_EVERY}|"
              -e "s|^\(  snapshot_every:\).*|\1 50000|"
              -e "s|^\(  eval_games:\).*|\1 ${EVAL_GAMES}|"
              -e "s|^\(  one_stage:\).*|\1 false|")
    if [ "$method" = "hlgauss" ]; then
        sed_args+=(-e "s|^\(  num_bins:\).*|\1 ${bins}|"
                   -e "s|^\(  min_value:\).*|\1 ${vmin}|"
                   -e "s|^\(  max_value:\).*|\1 ${vmax}|"
                   -e "s|^\(  sigma_ratio:\).*|\1 ${sigma}|"
                   -e "s|^\(  distill_updates:\).*|\1 ${distill}|")
    fi
    sed "${sed_args[@]}" "config/config_${method}.yaml" > "$config_dst"
    sed -i "1i # overnight search ${id}: ${note}" "$config_dst"

    checks=("total_steps: ${STEPS}" "eval_games: ${EVAL_GAMES}" "one_stage: false")
    [ "$method" = "hlgauss" ] && checks+=("num_bins: ${bins}" "min_value: ${vmin}" "max_value: ${vmax}"
                                          "sigma_ratio: ${sigma}" "distill_updates: ${distill}")
    for check in "${checks[@]}"; do
        grep -q "$check" "$config_dst" || { echo "bad config ${config_dst}: missing '${check}'"; exit 1; }
    done

    n=$((n + 1))
    if [ -n "$DRY_RUN" ]; then
        printf "[dry run] %-38s %s\n" "$name" "$note"
        continue
    fi
    echo "Submitting ${run_name}"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${run_name}
#SBATCH --output=logs/overnight/${run_name}_%j.out
#SBATCH --error=logs/overnight/${run_name}_%j.err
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
echo "${n} runs $([ -n "$DRY_RUN" ] && echo 'configured (dry run)' || echo 'submitted'): ${STEPS} steps, eval every ${EVAL_EVERY} x ${EVAL_GAMES} games."
