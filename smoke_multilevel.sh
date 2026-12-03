#!/bin/bash
# =============================================================================
# Smoke tests for the multi-level pipeline. They work while the hyperparameters are still pending.
#
#   bash smoke_multilevel.sh               # stage 1 on the debug partition (~10 min)
#   TIMING=1 bash smoke_multilevel.sh      # also stage 2 (timing + memory, ~1 h)
#   LOCAL=1 bash smoke_multilevel.sh       # run stage 1 directly (e.g. inside an interactive GPU session)
#
# Stage 1: the "smoke" experiment (1-1, 1-3, 2-4) and a Member 1 reproduction (train.py), 3k steps each. Checks the split self-checks,
#   level sampling, training, per-level eval, logging, snapshots, reloading final.pt in ml_eval.py and verify.py,
#   a reference policy, and ml_summarize.py.  Look for "SMOKE OK" at the end of the log.
#   PLR: the plr.py self-tests and a PLR run of the smoke experiment (smoke_plr_seed1, next to smoke_seed1).
#   PER: the per.py self-tests and PER runs of the smoke experiment, alone and with PLR (smoke_per_seed1,
#   smoke_plr_per_seed1).
# Stage 2: gen_hl (15 training levels) for 5k steps with the FULL evaluation (29 levels + a full game) at
#   steps 0 and 5000. Measures training speed, evaluation time and memory with 15 training + 29 eval envs.
#   Use steps_per_sec and eval_min in results_multilevel_smoke/gen_hl_seed1/progress.csv to set HOURS_PER_M:
#   hours per 1M ~= 1e6 / steps_per_sec / 3600 + 21 * eval_min / 60  (+ some margin).
# =============================================================================

set -e
cd "$(dirname "$0")"
REPO_DIR="$(pwd)"
VENV=${VENV:-.venv}
OUT="results_multilevel_smoke"
mkdir -p logs/multilevel "$OUT"

STAGE1=$(cat <<EOF
set -e
python ml_levels.py
python ml_train.py --experiment smoke --seed 1 --smoke
python ml_repro.py --experiment m1_hl --seed 1 --smoke --out-root ${OUT}
python ml_eval.py ${OUT}/smoke_seed1/final.pt --levels 1-1,3-1 --max-steps 500 --out ${OUT}/eval_check.csv
python ml_eval.py --reference scripted --levels 1-1 --max-steps 500 --out ${OUT}/eval_check.csv
python verify.py ${OUT}/smoke_seed1/final.pt
python ml_summarize.py ${OUT} --by split
python plr.py
python ml_train.py --experiment smoke --seed 1 --smoke --sampling plr
test -s ${OUT}/smoke_plr_seed1/plr_stats.csv && test -s ${OUT}/smoke_plr_seed1/plr_levels.csv
python per.py
python ml_train.py --experiment smoke --seed 1 --smoke --replay per
python ml_train.py --experiment smoke --seed 1 --smoke --sampling plr --replay per
test -s ${OUT}/smoke_per_seed1/per_stats.csv && test -s ${OUT}/smoke_plr_per_seed1/per_stats.csv && test -s ${OUT}/smoke_plr_per_seed1/plr_levels.csv
echo "SMOKE OK"
EOF
)

STAGE2=$(cat <<EOF
set -e
TIMER=""; [ -x /usr/bin/time ] && TIMER="/usr/bin/time -v"     # peak memory ("Maximum resident set size") in .err
\$TIMER python ml_train.py --experiment gen_hl --seed 1 --force --steps 5000 --out-root ${OUT}
cat ${OUT}/gen_hl_seed1/progress.csv
echo "TIMING OK"
EOF
)

if [ -n "$LOCAL" ]; then
    source "${VENV}/bin/activate"
    bash -c "$STAGE1"
    [ -n "$TIMING" ] && bash -c "$STAGE2"
    exit 0
fi

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=ml_smoke
#SBATCH --output=logs/multilevel/smoke_%j.out
#SBATCH --error=logs/multilevel/smoke_%j.err
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --partition=debug

cd "${REPO_DIR}"
source "${VENV}/bin/activate"
nvidia-smi --query-gpu=name --format=csv,noheader
${STAGE1}
EOF

if [ -n "$TIMING" ]; then
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=ml_timing
#SBATCH --output=logs/multilevel/timing_%j.out
#SBATCH --error=logs/multilevel/timing_%j.err
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:${GPU:-v100}:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

cd "${REPO_DIR}"
source "${VENV}/bin/activate"
nvidia-smi --query-gpu=name --format=csv,noheader
${STAGE2}
EOF
fi

echo "Submitted. Watch: squeue -u \$USER ; then: tail logs/multilevel/smoke_*.out (look for 'SMOKE OK')"
