#!/bin/bash
# =============================================================================
# One line per run: progress, speed, latest eval, status and an ETA.
#   bash check_multilevel.sh                    # results_multilevel/
#   bash check_multilevel.sh results_multilevel_smoke
#   watch -n 60 bash check_multilevel.sh
# Multi-level runs (ml_train.py) show validation/test completion; reproductions of Member 1's models
# (ml_repro.py, train.py's progress.csv) show stages cleared in the full game from 1-1.
# =============================================================================

cd "$(dirname "$0")"
ROOT=${1:-results_multilevel}
printf "%-20s %8s %5s %6s %7s  %-26s %s\n" run step pct sps elapsed "latest eval" status
shopt -s nullglob
for dir in "$ROOT"/*/; do
    run=$(basename "$dir")
    csv="${dir}progress.csv"
    total=$(awk '/^  total_steps:/ {print $2; exit}' "${dir}config.yaml" 2>/dev/null)
    if [ -f "${dir}DONE" ]; then status=done
    elif [ -f "${dir}final.pt" ]; then status=evaluating
    else status=running; fi
    if [ ! -s "$csv" ] || [ "$(wc -l < "$csv")" -lt 2 ]; then
        printf "%-20s %8s\n" "$run" "starting"
        continue
    fi
    python3 - "$csv" "$run" "${total:-1000000}" "$status" <<'PY'
import csv, sys
path, run, total, status = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
last = list(csv.DictReader(open(path)))[-1]
step, elapsed = int(last["step"]), float(last["elapsed_min"])
if "val_completion" in last:      # ml_train.py
    latest = f"val {float(last['val_completion']):.2f} test {float(last['test_completion']):.2f} cleared"
else:                             # train.py (reproduction)
    latest = f"full game: {last['stages_cleared']} stages"
eta = f" ETA ~{(total - step) * elapsed / step / 60:.1f} h" if status == "running" and step > 0 else ""
print(f"{run:<20} {step:>8} {100 * step / total:>4.0f}% {last['steps_per_sec']:>6} {elapsed / 60:>6.1f}h  "
      f"{latest:<26} {status}{eta}")
PY
done
echo ""
n=$(pgrep -fc "ml_train.py|ml_repro.py|train.py" 2>/dev/null)
echo "training processes running: ${n:-0}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
