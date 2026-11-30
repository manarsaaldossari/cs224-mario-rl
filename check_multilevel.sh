#!/bin/bash
# =============================================================================
# One line per multi-level run: progress, speed, latest eval, and an ETA.
#   bash check_multilevel.sh                    # results_multilevel/
#   bash check_multilevel.sh results_multilevel_smoke
#   watch -n 60 bash check_multilevel.sh
# =============================================================================

cd "$(dirname "$0")"
ROOT=${1:-results_multilevel}
printf "%-22s %8s %6s %7s %8s %8s %9s %9s  %s\n" run step pct sps eval_min elapsed val_compl test_compl status
shopt -s nullglob
for dir in "$ROOT"/*/; do
    run=$(basename "$dir")
    csv="${dir}progress.csv"
    total=$(awk '/^  total_steps:/ {print $2; exit}' "${dir}config.yaml" 2>/dev/null)
    if [ ! -s "$csv" ] || [ "$(wc -l < "$csv")" -lt 2 ]; then
        printf "%-22s %8s\n" "$run" "starting"
        continue
    fi
    python3 - "$csv" "$run" "${total:-1000000}" "$([ -f "${dir}final.pt" ] && echo done || echo running)" <<'PY'
import csv, sys
path, run, total, status = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
rows = list(csv.DictReader(open(path)))
last = rows[-1]
step, elapsed = int(last["step"]), float(last["elapsed_min"])
sps = last["steps_per_sec"]
eta = ""
if status == "running" and step > 0:
    eta = f"ETA ~{(total - step) * elapsed / step / 60:.1f} h"
print(f"{run:<22} {step:>8} {100 * step / total:>5.0f}% {sps:>7} {last['eval_min']:>8} {elapsed / 60:>7.1f}h "
      f"{last['val_completion']:>9.4} {last['test_completion']:>9.4}  {status} {eta}")
PY
done
echo ""
pgrep -fc "ml_train.py" >/dev/null && echo "ml_train.py processes running: $(pgrep -fc ml_train.py)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
