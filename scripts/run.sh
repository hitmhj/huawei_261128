#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$PROJECT_ROOT"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python >/dev/null 2>&1; then PYTHON_BIN=python; else PYTHON_BIN=python3; fi
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  printf '找不到 Python，请激活环境或设置 PYTHON_BIN。\n' >&2
  exit 2
fi
"$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "需要 Python 3.10 或以上")'
if [[ "${1:-}" == --check-env ]]; then
  exec "$PYTHON_BIN" -u -B -m huawei_annotator.environment
fi
if (($# == 0)) || [[ "${1:-}" == --interactive ]]; then
  if (($#)); then shift; fi
  exec "$PYTHON_BIN" -u -B -m huawei_annotator.launcher "$@"
fi
MODE=evolve
CONFIG=configs/settings.json
ARGS=()
while (($#)); do
  case "$1" in
    --non-interactive) shift ;;
    --mode) MODE=${2:?missing mode}; shift 2 ;;
    --config) CONFIG=${2:?missing config}; shift 2 ;;
    -h|--help)
      cat <<'EOF'
用法：
  bash start.sh                         # 交互式启动
  bash start.sh --interactive --action export  # 直接进入检查点展示报告向导
  bash start.sh --check-env             # 检查解释器和华为 SDK
  bash scripts/run.sh --allow-api
  bash scripts/run.sh --mode validate --run output/RUN_NAME
  bash scripts/run.sh --mode viewer --run output/RUN_NAME

无参数时进入交互向导；带参数时沿用命令行模式，默认 evolve。
直接编辑 configs/settings.json。默认使用当前 python，找不到时使用 python3。
PYTHON_BIN 可指定环境内的 Python 解释器。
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
exec "$PYTHON_BIN" -u -B -m huawei_annotator --config "$CONFIG" "$MODE" "${ARGS[@]}"
