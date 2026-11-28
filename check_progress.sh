#!/bin/bash
# =============================================================================
# Check progress of all experiments at a glance
#
# Usage:  bash check_progress.sh
#         watch -n 30 bash check_progress.sh   # auto-refresh every 30s
# =============================================================================

echo "============================================="
echo "  Experiment Progress  ($(date '+%H:%M %b %d'))"
echo "============================================="
echo ""

shopt -s nullglob
dirs=(results/*/)
[ ${#dirs[@]} -eq 0 ] && echo "  (no results yet: jobs still queued or starting)"
for dir in "${dirs[@]}"; do
    name=$(basename "$dir")
    csv="${dir}progress.csv"

    if [ ! -f "$csv" ]; then
        printf "  %-20s  ⏳ not started yet\n" "$name"
        continue
    fi

    # Count eval rows (minus header)
    rows=$(( $(wc -l < "$csv") - 1 ))
    total_evals=21  # step 0 + 1M steps / 50k eval_every

    if [ "$rows" -eq 0 ]; then
        printf "  %-20s  ⏳ running, no evals yet\n" "$name"
        continue
    fi

    # Get last row
    last=$(tail -1 "$csv")
    step=$(echo "$last" | cut -d',' -f1)
    stages=$(echo "$last" | cut -d',' -f2)
    max_x=$(echo "$last" | cut -d',' -f4)
    elapsed=$(echo "$last" | cut -d',' -f6)

    pct=$(( step * 100 / 1000000 ))

    if [ "$rows" -ge "$total_evals" ]; then
        status="✅ done"
    else
        status="🔄 ${pct}%"
    fi

    printf "  %-20s  %s  step=%s  stages=%s  max_x=%s  (%s min)\n" \
        "$name" "$status" "$step" "$stages" "$max_x" "$elapsed"
done

echo ""
echo "SLURM queue:"
squeue -u "$USER" -o "%.10i %.16j %.9T %.10M %R" 2>/dev/null || echo "  (squeue not available)"
