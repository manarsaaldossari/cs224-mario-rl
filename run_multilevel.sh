#!/bin/bash
# =============================================================================
# Launch the multi-level experiments on Ibex (Slurm): one job per (experiment, seed).
#
# Usage:
#   bash run_multilevel.sh                                   # every "must" run x seeds 1 2 3 (27 jobs)
#   TIER=should bash run_multilevel.sh                       # must | should | could | all
#   EXPERIMENTS="s_run s_ath s_castle" bash run_multilevel.sh   # explicit list (overrides TIER)
#   SEEDS="1 2" bash run_multilevel.sh                       # default: 1 2 3
#   DRY_RUN=1 bash run_multilevel.sh                         # only print what would be submitted
#
# Other overrides:
#   HOURS_PER_M   wall-clock hours per 1M training steps (default 10; set it from the TIMING smoke test)
#   GPU           GPU type for --gres (default v100; empty = any GPU)
#   MEM           memory per job (default 16G)
#   VENV          virtualenv to activate (default .venv)
#   EXTRA_ARGS    passed on to ml_train.py, e.g. EXTRA_ARGS="--sampling uniform"
#   FORCE=1       submit even though the hyperparameters are still pending
#
# Refuses to submit while config/multilevel/hparams.yaml has "status: pending".
# Results: results_multilevel/<experiment>_seed<N>/      Logs: logs/multilevel/
# Monitor: squeue -u $USER   and   python ml_summarize.py results_multilevel --by split
# =============================================================================

set -e
cd "$(dirname "$0")"
REPO_DIR="$(pwd)"
HPARAMS="config/multilevel/hparams.yaml"
PYTHON=${PYTHON:-python3}          # only runs ml_levels.py (pure Python) on the login node
TIER=${TIER:-must}
HOURS_PER_M=${HOURS_PER_M:-10}
GPU=${GPU-v100}
MEM=${MEM:-16G}
VENV=${VENV:-.venv}
read -r -a SEEDS <<< "${SEEDS:-1 2 3}"
GRES="gpu:1"; [ -n "$GPU" ] && GRES="gpu:${GPU}:1"

if ! grep -qE '^status:[[:space:]]*final' "$HPARAMS" && [ -z "$FORCE" ] && [ -z "$DRY_RUN" ]; then
    echo "Hyperparameters in ${HPARAMS} are still pending (waiting for Member 1's sweep)."
    echo "Fill in the PENDING values and set 'status: final' first (DRY_RUN=1 to preview, FORCE=1 to override)."
    exit 1
fi

# "name steps_mult" lines, from the single source of truth
if [ -n "$EXPERIMENTS" ]; then
    ALL=$("$PYTHON" ml_levels.py --list all)
    LIST=""
    for e in $EXPERIMENTS; do
        line=$(awk -v e="$e" '$1 == e' <<< "$ALL")
        [ -z "$line" ] && { echo "unknown experiment: $e (see: python ml_levels.py)"; exit 1; }
        LIST+="${line}"$'\n'
    done
else
    LIST=$("$PYTHON" ml_levels.py --list "$TIER")
fi

mkdir -p logs/multilevel
n=0
while read -r exp mult kind; do
    [ -z "$exp" ] && continue
    hours=$(( HOURS_PER_M * mult ))
    for seed in "${SEEDS[@]}"; do
        run="${exp}_seed${seed}"
        if [ -f "results_multilevel/${run}/DONE" ]; then
            echo "skip ${run} (finished)"
            continue
        fi
        if [ "$kind" = repro ]; then
            cmd="python ml_repro.py --experiment ${exp} --seed ${seed}"
        else
            cmd="python ml_train.py --experiment ${exp} --seed ${seed} ${FORCE:+--force} ${EXTRA_ARGS}"
        fi
        n=$((n + 1))
        if [ -n "$DRY_RUN" ]; then
            printf "[dry run] %-24s %3s h  %s\n" "$run" "$hours" "$cmd"
            continue
        fi
        echo "Submitting ${run} (${hours} h)"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=ml_${run}
#SBATCH --output=logs/multilevel/${run}_%j.out
#SBATCH --error=logs/multilevel/${run}_%j.err
#SBATCH --time=${hours}:00:00
#SBATCH --gres=${GRES}
#SBATCH --cpus-per-task=2
#SBATCH --mem=${MEM}

set -e
cd "${REPO_DIR}"
source "${VENV}/bin/activate"
${cmd}
EOF
    done
done <<< "$LIST"

echo ""
echo "${n} runs $([ -n "$DRY_RUN" ] && echo 'listed (dry run)' || echo 'submitted'). Seeds: ${SEEDS[*]}"
echo "Monitor: squeue -u \$USER ; python ml_summarize.py results_multilevel --by split"
