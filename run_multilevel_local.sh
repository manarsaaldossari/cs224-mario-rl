#!/bin/bash
# =============================================================================
# Run the multi-level experiments on ONE machine without Slurm (e.g. a Runpod pod), PARALLEL runs at a time.
# All runs share the GPU through NVIDIA MPS (started automatically); each run then needs about one CPU core, so
# PARALLEL defaults to the container's CPU quota.
#
#   PARALLEL=12 bash run_multilevel_local.sh             # every "must" run (27), 12 at a time, in the background
#   TIER=should PARALLEL=6 bash run_multilevel_local.sh  # must | should | could | all
#   EXPERIMENTS="s_run s_ath" SEEDS="1 2 3" PARALLEL=6 bash run_multilevel_local.sh
#   DRY_RUN=1 bash run_multilevel_local.sh               # only list the queue
#   EXTRA_ARGS="--sampling uniform" ...                  # passed on to ml_train.py;  FORCE=1 adds --force
#
# Longest runs start first. Runs with a DONE marker are skipped, so re-running this after an
# interruption only redoes unfinished runs (an unfinished run restarts from step 0).
# Survives closing the SSH session (nohup). Logs: logs/multilevel/<run>.log.  Status: bash check_multilevel.sh
# =============================================================================

set -e
cd "$(dirname "$0")"
# CPU cores actually available: containers (e.g. Runpod) report the host's cores in nproc, the quota is in cgroups.
CPUS=$(nproc)
if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r quota period < /sys/fs/cgroup/cpu.max
    [ "$quota" != max ] && CPUS=$(( quota / period ))
fi
PARALLEL=${PARALLEL:-$(( CPUS > 1 ? CPUS : 1 ))}     # with MPS each run uses about one core
TIER=${TIER:-must}
read -r -a SEEDS <<< "${SEEDS:-1 2 3}"
PY=.venv/bin/python
[ -x "$PY" ] || PY=python3

if [ -n "$EXPERIMENTS" ]; then
    ALL=$("$PY" ml_levels.py --list all)
    LIST=""
    for e in $EXPERIMENTS; do
        line=$(awk -v e="$e" '$1 == e' <<< "$ALL")
        [ -z "$line" ] && { echo "unknown experiment: $e (see: python ml_levels.py)"; exit 1; }
        LIST+="${line}"$'\n'
    done
else
    LIST=$("$PY" ml_levels.py --list "$TIER")
fi

mkdir -p logs/multilevel
QUEUE="logs/multilevel/queue_$(date +%Y%m%d_%H%M%S).txt"
# "steps_mult exp seed kind", longest first
while read -r exp mult kind; do
    [ -z "$exp" ] && continue
    for seed in "${SEEDS[@]}"; do
        if [ -f "results_multilevel/${exp}_seed${seed}/DONE" ]; then
            echo "skip ${exp}_seed${seed} (finished)" >&2
            continue
        fi
        echo "$mult $exp $seed $kind"
    done
done <<< "$LIST" | sort -k1,1nr -s | awk '{print $2, $3, $4}' > "$QUEUE"

n=$(wc -l < "$QUEUE" | tr -d ' ')
echo "${n} runs queued, ${PARALLEL} in parallel (queue: ${QUEUE})"
cat "$QUEUE"
if [ -n "$DRY_RUN" ] || [ "$n" -eq 0 ]; then
    rm -f "$QUEUE"
    exit 0
fi

# Many processes on one machine: keep each one single-threaded on the CPU side.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# NVIDIA MPS lets the parallel runs share the GPU concurrently instead of time-slicing between processes.
# Measured on an A100 80GB PCIe with 10 HL-Gauss runs: ~30 steps/s per run without MPS, ~95 with. MPS=0 disables.
if [ "${MPS:-1}" = 1 ] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps}
    export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-log}
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1 || nvidia-cuda-mps-control -d
    echo "NVIDIA MPS enabled (${CUDA_MPS_PIPE_DIRECTORY})"
fi
export ML_PY="$PY" ML_EXTRA="${FORCE:+--force} ${EXTRA_ARGS}"
nohup xargs -P "$PARALLEL" -L 1 bash -c '
    run="$0_seed$1"
    if [ "$2" = repro ]; then cmd=("$ML_PY" ml_repro.py --experiment "$0" --seed "$1")
    else cmd=("$ML_PY" ml_train.py --experiment "$0" --seed "$1" $ML_EXTRA); fi
    echo "$(date "+%F %T") start  $run"
    if "${cmd[@]}" > "logs/multilevel/${run}.log" 2>&1; then
        echo "$(date "+%F %T") done   $run"
    else
        echo "$(date "+%F %T") FAILED $run (see logs/multilevel/${run}.log)"
    fi' < "$QUEUE" >> logs/multilevel/launcher.log 2>&1 &

echo "Started in the background (pid $!). Follow: tail -f logs/multilevel/launcher.log ; bash check_multilevel.sh"
