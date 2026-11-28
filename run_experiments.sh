#!/bin/bash
# =============================================================================
# Launch all 6 experiments on Ibex: 2 methods × 3 seeds
#
# Usage:  bash run_experiments.sh
#
# Each job gets its own GPU, config copy, and output directory.
# Results land in:
#   results/baseline_seed1/   results/hlgauss_seed1/
#   results/baseline_seed2/   results/hlgauss_seed2/
#   results/baseline_seed3/   results/hlgauss_seed3/
# =============================================================================

set -e

SEEDS=(1 2 3)
METHODS=("baseline" "hlgauss")
RESULTS_DIR="results"
CONFIGS_DIR="configs_generated"

mkdir -p "$RESULTS_DIR" "$CONFIGS_DIR"

for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run_name="${method}_seed${seed}"
        out_dir="${RESULTS_DIR}/${run_name}"
        config_src="config/config_${method}.yaml"
        config_dst="${CONFIGS_DIR}/${run_name}.yaml"

        # Patch seed and output_dir into a per-run config copy
        sed -e "s|seed: PLACEHOLDER|seed: ${seed}|" \
            -e "s|output_dir: PLACEHOLDER|output_dir: \"${out_dir}\"|" \
            "$config_src" > "$config_dst"

        echo "Submitting ${run_name} → ${out_dir}"

        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${run_name}
#SBATCH --output=logs/${run_name}_%j.out
#SBATCH --error=logs/${run_name}_%j.err
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

# ---- Activate your environment ----
cd ~/Courses/RL/Project/final_project-2
source .venv/bin/activate
# ------------------------------------

mkdir -p logs "${out_dir}"
python train.py "${config_dst}"
EOF

    done
done

echo ""
echo "Submitted ${#METHODS[@]} × ${#SEEDS[@]} = $(( ${#METHODS[@]} * ${#SEEDS[@]} )) jobs."
echo "Monitor with:  squeue -u \$USER"
echo "Results will be in:  ${RESULTS_DIR}/"
