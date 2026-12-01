#!/usr/bin/env bash
# One entry point for offline validation or Slurm-backed annotation.
set -euo pipefail
umask 027
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$PROJECT_ROOT"
MODE=evolve
CONFIG=configs/settings.json
IMAGES=
OUT=
DRY_RUN=0
EXTRA=()
usage() {
  cat <<'EOF'
Usage:
  bash scripts/run.sh [--mode evolve|seed|produce] [--images DIR] [--out NAME]
                      [--config configs/settings.json] [--allow-api] [other CLI options]
  bash scripts/run.sh --mode validate --out output/RUN_NAME
  bash scripts/run.sh --mode viewer --out output/RUN_NAME
  bash scripts/run.sh --dry-run [options]   # print, but do not submit/run

Without --mode, evolve is used. Annotation options are forwarded to the Python CLI.
EOF
}
while (($#)); do
  case "$1" in
    --mode) MODE=${2:?missing mode}; shift 2 ;;
    --config) CONFIG=${2:?missing config}; shift 2 ;;
    --images) IMAGES=${2:?missing image directory}; shift 2 ;;
    --out) OUT=${2:?missing output name}; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
case "$MODE" in evolve|seed|produce|validate|viewer) ;; *) printf 'Invalid mode: %s\n' "$MODE" >&2; exit 2 ;; esac
mapfile -t CONTROL < <(python3 - "$CONFIG" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    value = json.load(stream)
s = value["slurm"]
print(s["conda_env"])
print(s["partition"])
print(s["cpus"])
print(s["memory"])
print(s["time"])
print(s["scheduler"])
print(s["conda_sh"])
PY
)
PYTHON=${CONTROL[0]}/bin/python
if [[ $MODE == validate || $MODE == viewer ]]; then
  [[ -n $OUT ]] || { printf '%s\n' "$MODE requires --out output/RUN_NAME" >&2; exit 2; }
  CMD=("$PYTHON" -B -m huawei_annotator --config "$CONFIG" "$MODE" --run "$OUT")
  [[ $MODE != viewer || -z $IMAGES ]] || CMD+=(--images "$IMAGES")
elif [[ ${CONTROL[5]} == direct || -n ${SLURM_JOB_ID:-} ]]; then
  CMD=("$PYTHON" -B -m huawei_annotator --config "$CONFIG" "$MODE")
  [[ -z $IMAGES ]] || CMD+=(--images "$IMAGES")
  [[ -z $OUT ]] || CMD+=(--out "$OUT")
  CMD+=("${EXTRA[@]}")
else
  CMD=(sbatch --partition="${CONTROL[1]}" --cpus-per-task="${CONTROL[2]}" --mem="${CONTROL[3]}" --time="${CONTROL[4]}"
       --export="ALL,HUAWEI_CONDA_ENV=${CONTROL[0]},HUAWEI_CONDA_SH=${CONTROL[6]}" scripts/annotate.sbatch
       --config "$CONFIG" "$MODE")
  [[ -z $IMAGES ]] || CMD+=(--images "$IMAGES")
  [[ -z $OUT ]] || CMD+=(--out "$OUT")
  CMD+=("${EXTRA[@]}")
fi
if ((DRY_RUN)); then
  printf 'Command:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
else
  exec "${CMD[@]}"
fi
