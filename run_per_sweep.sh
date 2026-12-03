#!/bin/bash
# =============================================================================
# PER runs on Ibex (Slurm): one job per (configuration, seed), 1M steps each. Modelled on run_plr_sweep.sh.
#
#   1. gen_hl_per      hparams.yaml defaults (PER alpha 0.6, beta 0.4 -> 1.0, epsilon 1e-6; agent.lr 1e-4)
#   2. gen_hl_per      as 1, agent.lr 2.5e-5 (1e-4 / 4, as in the PER paper)
#   3. gen_hl_plr_per  as 1, PLR temperature (beta) 0.5, staleness (rho) 0.3, score td1
#   4. gen_hl_plr_per  as 3, agent.lr 2.5e-5
#
# Usage:
#   DRY_RUN=1 bash run_per_sweep.sh     # write and check the configs, list the jobs, submit nothing
#   bash run_per_sweep.sh               # submit every unfinished run (12 jobs)
#   SEEDS="1" bash run_per_sweep.sh     # default: 1 2 3
#
# Other overrides: GPU (default v100), CPUS (4), MEM (16G), TIME (10:00:00), VENV (.venv),
#                  FORCE=1 (submit even if hparams.yaml is not 'final').
#
# For each configuration, writes configs_generated/per_sweep/<tag>.yaml: a copy of hparams.yaml in which only the
# values listed in GRID differ (checked below, by diff and by comparing the parsed YAML), then submits
#   python ml_train.py --experiment <exp> --seed S --hparams <that file> --tag <tag> --out-root results_multilevel_per
# Tags use only letters, digits, '.' and '_' (ml_train.py rejects '-'), so lr 1e-4 is written lr0.0001.
# Skips runs that are finished (DONE marker) or already queued/running under the same job name.
# Results: results_multilevel_per/<exp>_<tag>_seed<S>/      Logs: logs/per_sweep/
# Monitor: squeue -u $USER ;  bash check_multilevel.sh results_multilevel_per
# =============================================================================

set -e
cd "$(dirname "$0")"
REPO_DIR="$(pwd)"
BASE="config/multilevel/hparams.yaml"
CONFIGS_DIR="configs_generated/per_sweep"
OUT_ROOT="results_multilevel_per"
GPU=${GPU:-v100}
CPUS=${CPUS:-4}
MEM=${MEM:-16G}
TIME=${TIME:-10:00:00}
VENV=${VENV:-.venv}
read -r -a SEEDS <<< "${SEEDS:-1 2 3}"

# experiment | tag | overrides (section.key=value, space-separated; empty = hparams.yaml as it is)
GRID=(
    "gen_hl_per|lr0.0001|"
    "gen_hl_per|lr0.000025|agent.lr=2.5e-5"
    "gen_hl_plr_per|b0.5_r0.3_lr0.0001|plr.temperature=0.5 plr.staleness=0.3 plr.score=td1"
    "gen_hl_plr_per|b0.5_r0.3_lr0.000025|plr.temperature=0.5 plr.staleness=0.3 plr.score=td1 agent.lr=2.5e-5"
)

if ! grep -qE '^status:[[:space:]]*final' "$BASE" && [ -z "$FORCE" ] && [ -z "$DRY_RUN" ]; then
    echo "${BASE} is not 'status: final' (DRY_RUN=1 to preview, FORCE=1 to override)."
    exit 1
fi

mkdir -p "$CONFIGS_DIR" logs/per_sweep
QUEUED=$(squeue -u "$USER" -h -o "%j" 2>/dev/null || true)

n=0
for spec in "${GRID[@]}"; do
    IFS='|' read -r exp tag overrides <<< "$spec"
    cfg="${CONFIGS_DIR}/${tag}.yaml"

    # Each overridden key must appear exactly once in the base file, as a 2-space-indented line.
    sed_args=()
    for ov in $overrides; do
        key=${ov%%=*}; key=${key#*.}; value=${ov#*=}
        [ "$(grep -cE "^  ${key}:" "$BASE")" = 1 ] || { echo "expected exactly one '  ${key}:' line in ${BASE}"; exit 1; }
        sed_args+=(-e "s|^\(  ${key}:[[:space:]]*\)[^[:space:]#]*|\1${value}|")
    done
    if [ ${#sed_args[@]} -gt 0 ]; then sed "${sed_args[@]}" "$BASE" > "$cfg"; else cp "$BASE" "$cfg"; fi
    sed -i "1i # PER sweep ${exp} ${tag}: copy of ${BASE} with ${overrides:-no changes} (run_per_sweep.sh)" "$cfg"

    # The copy must differ from the base only in the comment line and the listed values.
    n_ov=$(wc -w <<< "$overrides")
    changed=$(diff "$BASE" "$cfg" | grep -c '^>' || true)
    [ "$changed" -le $((n_ov + 1)) ] || { echo "bad config ${cfg}"; diff "$BASE" "$cfg" || true; exit 1; }
    "${PYTHON:-${VENV}/bin/python}" - "$BASE" "$cfg" $overrides <<'PY' || { echo "bad config ${cfg}"; exit 1; }
import sys, yaml
base, cfg = (yaml.safe_load(open(p)) for p in sys.argv[1:3])
for ov in sys.argv[3:]:
    path, value = ov.split("=", 1)
    section, key = path.split(".")
    got = cfg[section][key]
    if key == "score":
        assert got == value, (path, got)
    else:   # must parse as a real float, not a string (hparams.yaml header: write 1.0e-4, not 1e-4)
        assert isinstance(got, float) and got == float(value), (path, got, type(got))
    base[section][key] = got
assert base == cfg, "the copy differs from hparams.yaml outside the listed values"
PY

    for seed in "${SEEDS[@]}"; do
        run="${exp}_${tag}_seed${seed}"
        job="per_${run}"
        if [ -f "${OUT_ROOT}/${run}/DONE" ]; then
            echo "skip ${run} (finished)"
            continue
        fi
        if grep -qxF "$job" <<< "$QUEUED"; then
            echo "skip ${run} (already queued or running)"
            continue
        fi
        cmd="python ml_train.py --experiment ${exp} --seed ${seed} --hparams ${cfg} --tag ${tag} --out-root ${OUT_ROOT} ${FORCE:+--force}"
        n=$((n + 1))
        if [ -n "$DRY_RUN" ]; then
            printf "[dry run] %-44s %s\n" "$run" "$cmd"
            continue
        fi
        echo "Submitting ${run}"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${job}
#SBATCH --output=logs/per_sweep/${run}_%j.out
#SBATCH --error=logs/per_sweep/${run}_%j.err
#SBATCH --time=${TIME}
#SBATCH --gpus=${GPU}:1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEM}

set -e
cd "${REPO_DIR}"
source "${VENV}/bin/activate"
echo "gpu=\$(nvidia-smi --query-gpu=name --format=csv,noheader) node=\$(hostname) cpus=\${SLURM_CPUS_PER_TASK}"
${cmd}
EOF
    done
done

echo ""
echo "${n} runs $([ -n "$DRY_RUN" ] && echo 'listed (dry run)' || echo 'submitted'). Slurm: ${GPU} x1, ${CPUS} CPUs, ${MEM}, ${TIME}"
echo "Monitor: squeue -u \$USER ; bash check_multilevel.sh ${OUT_ROOT}"
