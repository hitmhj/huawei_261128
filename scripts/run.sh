#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$PROJECT_ROOT"
MODE=evolve
CONFIG=configs/settings.json
ARGS=()
while (($#)); do
  case "$1" in
    --mode) MODE=${2:?missing mode}; shift 2 ;;
    --config) CONFIG=${2:?missing config}; shift 2 ;;
    -h|--help)
      cat <<'EOF'
用法：
  bash scripts/run.sh --allow-api
  bash scripts/run.sh --mode validate --run output/RUN_NAME
  bash scripts/run.sh --mode viewer --run output/RUN_NAME

默认模式为 evolve；seed、produce 等参数会继续传给 Python 命令行。
EOF
      exit 0
      ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
case "$MODE" in
  evolve|seed|produce|validate|viewer) ;;
  *) printf 'Invalid mode: %s\n' "$MODE" >&2; exit 2 ;;
esac
exec python3 -u -B -m huawei_annotator --config "$CONFIG" "$MODE" "${ARGS[@]}"
