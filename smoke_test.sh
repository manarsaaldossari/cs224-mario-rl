#!/bin/bash
# =============================================================================
# Smoke test: run both methods for a few thousand steps on the debug partition
# before launching the full 6-job sweep.
#
# Usage:  bash smoke_test.sh
#
# Fits in 10 min (5k steps, no ddqn.py unit checks). Checks: imports, pretrained warm start (incl. HL-Gauss partial load), learning,
# eval, CSV/metric logging, snapshots, final save, verify.py
# reload. Also prints the measured speed and an estimate for 1M steps.
#
# Configs are generated from config/config_<method>.yaml, so they stay in sync
# with the real experiments. Only the step counts are shrunk.
# =============================================================================

set -e

METHODS=("baseline" "hlgauss")
RESULTS_DIR="results_smoke"
CONFIGS_DIR="configs_generated"
STEPS=5000

mkdir -p "$RESULTS_DIR" "$CONFIGS_DIR" logs

for method in "${METHODS[@]}"; do
    run_name="smoke_${method}"
    out_dir="${RESULTS_DIR}/${method}"
    config_dst="${CONFIGS_DIR}/${run_name}.yaml"

    sed -e "s|seed: PLACEHOLDER|seed: 1|" \
        -e "s|output_dir: PLACEHOLDER|output_dir: \"${out_dir}\"|" \
        -e "s|^\(  total_steps:\).*|\1 ${STEPS}|" \
        -e "s|^\(  eval_every:\).*|\1 2_500|" \
        -e "s|^\(  snapshot_every:\).*|\1 2_500|" \
        -e "s|^\(  eval_games:\).*|\1 1|" \
        -e "s|^\(  min_buffer_size:\).*|\1 1_000|" \
        "config/config_${method}.yaml" > "$config_dst"

    echo "Submitting ${run_name} → ${out_dir}"

    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${run_name}
#SBATCH --output=logs/${run_name}_%j.out
#SBATCH --error=logs/${run_name}_%j.err
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --partition=debug

set -e
cd ~/Courses/RL/Project/final_project-2
source .venv/bin/activate
nvidia-smi --query-gpu=name --format=csv,noheader

python train.py "${config_dst}"
python verify.py "${out_dir}/final.pt"   # checkpoint reloads through the submission interface

python - <<'PY'
import csv
rows = list(csv.DictReader(open("${out_dir}/progress.csv")))
sps = float(rows[-1]["steps_per_sec"])
evalmin = (float(rows[-1]["elapsed_min"]) - float(rows[-2]["elapsed_min"])) - 2_500 / sps / 60
print("progress.csv columns:", list(rows[0].keys()))
print(f"SMOKE OK: {sps:.0f} train steps/s -> ~{1e6 / sps / 3600:.1f} h of training for 1M steps "
      f"(+ ~{max(0, evalmin):.1f} min per eval x 20 evals)")
PY
EOF
done

echo ""
echo "Monitor with:  squeue -u \$USER"
echo "Then check:    tail logs/smoke_*.out   (look for 'SMOKE OK')"
