#!/bin/bash
# =============================================================================
# PLR hyperparameter sweep on Ibex (Slurm): one job per (beta, rho, seed) of gen_hl_plr.
# Modelled on run_multilevel.sh; Slurm values set from Jana's own Ibex checks (2026-12-02):
#   V100, 4 CPUs (8 were no faster), 16G (peak ~1.8 GB), 10 h (estimate ~3.5 h per 1M steps;
#   ml_train.py cannot resume, so a run killed at the limit is lost).
#
# Usage:
#   DRY_RUN=1 bash run_plr_sweep.sh     # write and check the configs, list the jobs, submit nothing
#   bash run_plr_sweep.sh               # submit every unfinished run (12 jobs)
#   SEEDS="1" bash run_plr_sweep.sh     # default: 1 2 3
#   SCORE=gae bash run_plr_sweep.sh     # level score: td1 (default) | gae; gae runs are tagged b<beta>_r<rho>_gae
#
# Other overrides: GPU (default v100), CPUS (4), MEM (16G), TIME (10:00:00), VENV (.venv),
#                  FORCE=1 (submit even if hparams.yaml is not 'final').
#
# For each grid point, writes configs_generated/plr_sweep/<tag>.yaml: a copy of hparams.yaml in which only
# plr.temperature (beta), plr.staleness (rho) and plr.score (SCORE) may differ (checked below), then submits
#   python ml_train.py --experiment gen_hl_plr --seed S --hparams <that file> --tag <tag> --out-root results_multilevel_plr
# Skips runs that are finished (DONE marker) or already queued/running under the same job name.
# Results: results_multilevel_plr/gen_hl_plr_<tag>_seed<S>/      Logs: logs/plr_sweep/
# Monitor: squeue -u $USER ;  bash check_multilevel.sh results_multilevel_plr
# =============================================================================

set -e
cd "$(dirname "$0")"
REPO_DIR="$(pwd)"
BASE="config/multilevel/hparams.yaml"
CONFIGS_DIR="configs_generated/plr_sweep"
OUT_ROOT="results_multilevel_plr"
EXP="gen_hl_plr"
GPU=${GPU:-v100}
CPUS=${CPUS:-4}
MEM=${MEM:-16G}
TIME=${TIME:-10:00:00}
VENV=${VENV:-.venv}
SCORE=${SCORE:-td1}
read -r -a SEEDS <<< "${SEEDS:-1 2 3}"
case "$SCORE" in td1|gae) ;; *) echo "SCORE must be td1 or gae, got '${SCORE}'"; exit 1 ;; esac

# beta (plr.temperature) | rho (plr.staleness)
GRID=(
    "0.1|0.1"
    "0.1|0.3"
    "0.5|0.1"
    "0.5|0.3"
)

if ! grep -qE '^status:[[:space:]]*final' "$BASE" && [ -z "$FORCE" ] && [ -z "$DRY_RUN" ]; then
    echo "${BASE} is not 'status: final' (DRY_RUN=1 to preview, FORCE=1 to override)."
    exit 1
fi
for key in score temperature staleness; do
    [ "$(grep -cE "^  ${key}:" "$BASE")" = 1 ] || { echo "expected exactly one '  ${key}:' line in ${BASE}"; exit 1; }
done

mkdir -p "$CONFIGS_DIR" logs/plr_sweep
QUEUED=$(squeue -u "$USER" -h -o "%j" 2>/dev/null || true)

n=0
for spec in "${GRID[@]}"; do
    IFS='|' read -r beta rho <<< "$spec"
    tag="b${beta}_r${rho}"
    note="plr.temperature=${beta}, plr.staleness=${rho}"
    if [ "$SCORE" != td1 ]; then            # td1 keeps the original tags and config files byte for byte
        tag+="_${SCORE}"
        note+=", plr.score=${SCORE}"
    fi
    cfg="${CONFIGS_DIR}/${tag}.yaml"

    sed -e "s|^\(  temperature:[[:space:]]*\)[^[:space:]#]*|\1${beta}|" \
        -e "s|^\(  staleness:[[:space:]]*\)[^[:space:]#]*|\1${rho}|" \
        -e "s|^\(  score:[[:space:]]*\)[^[:space:]#]*|\1${SCORE}|" \
        "$BASE" > "$cfg"
    sed -i "1i # PLR sweep point ${tag}: copy of ${BASE} with ${note} (run_plr_sweep.sh)" "$cfg"

    # The copy must differ from the base only in the comment line and the PLR values set here.
    changed=$(diff "$BASE" "$cfg" | grep -c '^>' || true)
    grep -qE "^  temperature:[[:space:]]*${beta}([[:space:]]|$)" "$cfg" \
        && grep -qE "^  staleness:[[:space:]]*${rho}([[:space:]]|$)" "$cfg" \
        && grep -qE "^  score:[[:space:]]*${SCORE}([[:space:]]|$)" "$cfg" \
        && [ "$changed" -le 4 ] \
        || { echo "bad config ${cfg}"; diff "$BASE" "$cfg" || true; exit 1; }
    "${PYTHON:-${VENV}/bin/python}" - "$BASE" "$cfg" "$beta" "$rho" "$SCORE" <<'PY' || { echo "bad config ${cfg}"; exit 1; }
import sys, yaml
base, cfg = (yaml.safe_load(open(p)) for p in sys.argv[1:3])
beta, rho = float(sys.argv[3]), float(sys.argv[4])
assert float(cfg["plr"]["temperature"]) == beta and float(cfg["plr"]["staleness"]) == rho, cfg["plr"]
assert cfg["plr"]["score"] == sys.argv[5], cfg["plr"]
for key in ("temperature", "staleness", "score"):
    base["plr"][key] = cfg["plr"][key]
assert base == cfg, "the copy differs from hparams.yaml outside plr.temperature / plr.staleness / plr.score"
PY

    for seed in "${SEEDS[@]}"; do
        run="${EXP}_${tag}_seed${seed}"
        job="plr_${run}"
        if [ -f "${OUT_ROOT}/${run}/DONE" ]; then
            echo "skip ${run} (finished)"
            continue
        fi
        if grep -qxF "$job" <<< "$QUEUED"; then
            echo "skip ${run} (already queued or running)"
            continue
        fi
        cmd="python ml_train.py --experiment ${EXP} --seed ${seed} --hparams ${cfg} --tag ${tag} --out-root ${OUT_ROOT} ${FORCE:+--force}"
        n=$((n + 1))
        if [ -n "$DRY_RUN" ]; then
            printf "[dry run] %-32s %s\n" "$run" "$cmd"
            continue
        fi
        echo "Submitting ${run}"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${job}
#SBATCH --output=logs/plr_sweep/${run}_%j.out
#SBATCH --error=logs/plr_sweep/${run}_%j.err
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
echo "${n} runs $([ -n "$DRY_RUN" ] && echo 'listed (dry run)' || echo 'submitted'), score ${SCORE}. Slurm: ${GPU} x1, ${CPUS} CPUs, ${MEM}, ${TIME}"
echo "Monitor: squeue -u \$USER ; bash check_multilevel.sh ${OUT_ROOT}"
