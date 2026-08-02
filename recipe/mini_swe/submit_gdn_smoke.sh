#!/bin/bash
#SBATCH --job-name=mswe-gdn-smoke
#SBATCH -A marlowe-m000069-pm05
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#
# Verify fla + causal_conv1d Triton/CUDA kernels load and run on
# verl-agent-qwen3.5's torch 2.10 / cu126 / triton 3.6 stack.
# 1 GPU x 20 minutes is plenty for a kernel smoke.
set -euxo pipefail

source ~/.bashrc
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/m000069-pm05/miaolu/conda_env/verl-agent-qwen3.5

cd /scratch/m000069-pm05/miaolu/verl
export PYTHONPATH=/scratch/m000069-pm05/miaolu/verl:${PYTHONPATH:-}
export PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

python -m recipe.mini_swe.scripts.smoke_gdn_kernels
