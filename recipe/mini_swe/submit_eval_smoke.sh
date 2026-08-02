#!/bin/bash
# =============================================================================
# Eval-only smoke for the new score_patch pipeline.
# =============================================================================
# Loads two SWE-bench-Lite instances (one django, one astropy), feeds the
# dataset's gold ``patch`` to ``score_patch``, expects reward == 1.0 for each.
#
# CPU-only (no GPUs needed) — the only work happens inside apptainer
# containers running pytest / runtests.py.
#
# Usage:
#   sbatch recipe/mini_swe/submit_eval_smoke.sh
# =============================================================================

#SBATCH --job-name=mswe-eval-smoke
#SBATCH -A marlowe-m000069-pm05
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euxo pipefail

echo "=============================================="
echo "mini-swe-agent eval-only smoke -- starting"
echo "Job ID:     ${SLURM_JOB_ID:-unknown}"
echo "Node:       ${SLURMD_NODENAME:-unknown}"
echo "=============================================="

source ~/.bashrc
source "$(conda info --base)/etc/profile.d/conda.sh"
MSWE_CONDA_ENV=${MSWE_CONDA_ENV:-/scratch/m000069-pm05/miaolu/conda_env/verl-agent}
conda activate "${MSWE_CONDA_ENV}"

UPSTREAM_VERL="/scratch/m000069-pm05/miaolu/verl"
cd "${UPSTREAM_VERL}"

export PYTHONPATH="${UPSTREAM_VERL}:${PYTHONPATH:-}"
export HF_HOME=/scratch/m000069/miaolu/.cache/huggingface
export SIF_CACHE_DIR=${SIF_CACHE_DIR:-/scratch/m000069-pm05/miaolu/swebench_sifs}
export PYTHONUNBUFFERED=1

echo "Python:        $(which python)"
echo "SIF cache:     ${SIF_CACHE_DIR}"
apptainer --version

# Pre-run zombie cleanup.
apptainer instance list 2>/dev/null | awk '$1 ~ /^mswe_/ {print $1}' \
    | xargs -r -n1 apptainer instance stop || true

# Two instances: one django (parse_log_django code path) + one astropy
# (parse_log_pytest_v2 code path). Both have SIFs cached locally.
python -m recipe.mini_swe.scripts.smoke_eval \
    --instance-id django__django-11099 \
    --instance-id astropy__astropy-12907

EXIT_CODE=$?

# Post-run cleanup.
apptainer instance list 2>/dev/null | awk '$1 ~ /^mswe_/ {print $1}' \
    | xargs -r -n1 apptainer instance stop || true

echo "=============================================="
echo "eval smoke exited with code ${EXIT_CODE}"
echo "=============================================="
exit ${EXIT_CODE}
