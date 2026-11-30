#!/usr/bin/env bash
#SBATCH --job-name=huawei-annotate
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -eo pipefail
umask 027
cd -- "${SLURM_SUBMIT_DIR:?submit from the project directory}"
if [[ ! -f huawei_annotator/__main__.py || ! -d logs ]]; then
  printf '%s\n' 'Submit from the project root with a logs/ directory.' >&2
  exit 2
fi
conda_root=${CONDA_ROOT:-"$HOME/miniconda3"}
source "$conda_root/etc/profile.d/conda.sh"
conda activate "${ANNOTATION_CONDA_ENV:-$conda_root/envs/DL}"
set -u
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
printf 'SLURM job ID: %s\nHostname: %s\nStart time: %s\nWorking directory: %s\nCUDA_VISIBLE_DEVICES: %s\n' \
  "$SLURM_JOB_ID" "$(hostname)" "$(date -Is)" "$(pwd -P)" "${CUDA_VISIBLE_DEVICES:-unset}"
python --version
python - <<'PY'
from importlib import metadata
try:
    print(f"PyTorch version: {metadata.version('torch')}")
except metadata.PackageNotFoundError:
    print("PyTorch version: not installed")
print("CUDA availability: not requested (CPU API job)")
PY
exec python -u -m huawei_annotator "$@"
