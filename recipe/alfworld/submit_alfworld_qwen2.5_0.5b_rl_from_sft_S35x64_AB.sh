#!/bin/bash
# =============================================================================
# ALFWorld RL on Qwen2.5-0.5B starting from the S35x64 A+B SFT'd ckpt
# (downloaded from miaolu3/qwen2.5-0.5b-alfworld-sft-S35x64-AB-16ep on HF).
#
# Mirrors submit_alfworld_qwen2.5_0.5b_rl.sh (the previous from-Instruct RL
# run) but swaps:
#   * actor_rollout_ref.model.path -> the local SFT'd ckpt directory
#   * trainer.experiment_name      -> agent_loop_qwen2.5_0.5b_rl_from_sft_S35x64_AB_16ep
#
# Everything else (lr=1e-6, kl_coef=0.01 low_var_kl, bsz=16, rollout_n=8,
# 2 GPUs, total_epochs=4, test_freq=5, save_freq=15) matches the prior run
# so the comparison is clean.
#
# Usage:
#   sbatch recipe/alfworld/submit_alfworld_qwen2.5_0.5b_rl_from_sft_S35x64_AB.sh
# =============================================================================

#SBATCH --job-name=alfworld-qwen2.5-0.5b-rl-from-sft-S35x64-AB
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -G 2
#SBATCH --cpus-per-task=32
#SBATCH --mem=720G
#SBATCH -A marlowe-m000069-pm05
#SBATCH --qos=medium
#SBATCH --time=24:00:00

set -euo pipefail

echo "=============================================="
echo "ALFWorld RL Qwen2.5-0.5B (from SFT S35x64 A+B 16ep) starting"
echo "Job ID:     ${SLURM_JOB_ID:-local}"
echo "Node:       ${SLURMD_NODENAME:-local}"
echo "GPUs:       ${SLURM_GPUS_ON_NODE:-unknown}"
echo "=============================================="

source ~/.bashrc
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/m000069-pm05/miaolu/conda_env/verl-agent

UPSTREAM_VERL="/scratch/m000069-pm05/miaolu/verl"
ALFWORLD_RECIPE="${UPSTREAM_VERL}/recipe/alfworld"
cd "${UPSTREAM_VERL}"

export PYTHONPATH="${UPSTREAM_VERL}:${PYTHONPATH:-}"
export HF_HOME=/scratch/m000069/miaolu/.cache/huggingface
export ALFWORLD_DATA=${ALFWORLD_DATA:-$HOME/.cache/alfworld}
export PYTHONUNBUFFERED=1
export RAY_agent_register_timeout_ms=300000
export WANDB_ENTITY=miaolu-stanford-university
export WANDB_PROJECT=verl_agent_alfworld

# Local JSONL trajectory dumper
export ALFWORLD_TRAJ_DUMP_DIR="${UPSTREAM_VERL}/trajectories/qwen2.5_0.5b_rl_from_sft_S35x64_AB_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${ALFWORLD_TRAJ_DUMP_DIR}"
echo "Trajectory dump dir: ${ALFWORLD_TRAJ_DUMP_DIR}"

# Starting ckpt = the SFT'd model we just downloaded from HF
SFT_CKPT="${UPSTREAM_VERL}/checkpoints/merged_hf/qwen2.5_0.5b_sft_S35x64_AB_16ep"

echo "Working dir:     $(pwd)"
echo "Python:          $(which python)"
echo "HF_HOME:         ${HF_HOME}"
echo "ALFWORLD_DATA:   ${ALFWORLD_DATA}"
echo "Starting ckpt:   ${SFT_CKPT}"

# Cleanup
echo "--- pre-run cleanup ---"
rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
ray stop --force 2>&1 | tail -5 || true
rm -rf /tmp/ray 2>/dev/null || true
echo "ray: clean"

# Fail-fast checks
test -d "${SFT_CKPT}"                    || { echo "ERROR: SFT ckpt missing: ${SFT_CKPT}"; exit 1; }
test -f "${SFT_CKPT}/config.json"        || { echo "ERROR: SFT ckpt config.json missing: ${SFT_CKPT}/config.json"; exit 1; }
test -f "${SFT_CKPT}/model.safetensors"  || { echo "ERROR: SFT ckpt safetensors missing: ${SFT_CKPT}/model.safetensors"; exit 1; }

python -c "import verl; assert verl.__file__.startswith('${UPSTREAM_VERL}/verl/'), f'wrong verl: {verl.__file__}'; print(f'verl OK: {verl.__file__}')"
python -c "from recipe.alfworld.alfworld_agent_loop import AlfWorldAgentLoop; print('AlfWorldAgentLoop OK')"
python -c "from recipe.alfworld.alfworld_dataset import AlfWorldDataset; print('AlfWorldDataset OK')"
python -c "import vllm, torch, transformers, ray; print(f'vllm={vllm.__version__} torch={torch.__version__} transformers={transformers.__version__} ray={ray.__version__}')"
python -c "
from transformers import AutoConfig
c = AutoConfig.from_pretrained('${SFT_CKPT}', trust_remote_code=True)
print(f'SFT ckpt: {c.model_type} hidden={c.hidden_size} n_layers={c.num_hidden_layers}')
"

GAMEFILES_ROOT="${ALFWORLD_DATA}/json_2.1.1/train"
GAMEFILE_COUNT=$(ls "${GAMEFILES_ROOT}" 2>/dev/null | wc -l)
[ "${GAMEFILE_COUNT}" -gt 0 ] || { echo "ERROR: gamefiles empty"; exit 1; }
echo "alfworld gamefile count: ${GAMEFILE_COUNT}"

mkdir -p /tmp/alfworld_stub
[ -f /tmp/alfworld_stub_train.parquet ] || python -c "import pandas as pd; pd.DataFrame({'x':[0]}).to_parquet('/tmp/alfworld_stub_train.parquet')"
[ -f /tmp/alfworld_stub_val.parquet ]   || python -c "import pandas as pd; pd.DataFrame({'x':[0]}).to_parquet('/tmp/alfworld_stub_val.parquet')"

echo "=============================================="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "=============================================="

# Mirror the prior Qwen2.5-0.5B RL run, only swapping model.path +
# experiment_name. lr=1e-6 / kl_coef=0.01 / bsz=16 / rollout_n=8 are
# inherited unchanged from run_alfworld.sh defaults.
bash "${ALFWORLD_RECIPE}/run_alfworld.sh" \
    actor_rollout_ref.model.path="${SFT_CKPT}" \
    trainer.val_only=False \
    trainer.total_training_steps=null \
    trainer.total_epochs=4 \
    trainer.test_freq=5 \
    trainer.save_freq=15 \
    trainer.resume_mode=auto \
    trainer.experiment_name=agent_loop_qwen2.5_0.5b_rl_from_sft_S35x64_AB_16ep

EXIT_CODE=$?
echo "=============================================="
echo "ALFWorld RL Qwen2.5-0.5B (from SFT S35x64 A+B) exited with code ${EXIT_CODE}"
echo "Trajectory dumps : ${ALFWORLD_TRAJ_DUMP_DIR}"
echo "=============================================="
exit ${EXIT_CODE}
