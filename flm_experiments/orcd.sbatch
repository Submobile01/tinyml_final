#!/bin/bash
#SBATCH --job-name=flm-quant
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-7%2
#SBATCH --output=flm-%A_%a.log
set -euo pipefail

# Submit from the project root after installing requirements-inference.txt.
# FLM_PYTHON may point at an existing compatible CUDA environment.
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${PWD}/.cache/huggingface"
export PYTHONUNBUFFERED=1
PYTHON="${FLM_PYTHON:-${PWD}/.venv-flm311/bin/python}"
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
METHODS=(none w8a8 w4a16 fp8)
STEPS=(32 128)
TASK="${SLURM_ARRAY_TASK_ID:-0}"
"$PYTHON" flm_experiments/sweep.py \
  --samples "${FLM_SAMPLES:-1024}" --steps "${STEPS[$((TASK / 4))]}" \
  --batch-size "${FLM_BATCH_SIZE:-4}" \
  --methods "${METHODS[$((TASK % 4))]}" \
  --output "results/flm/orcd-${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}/task-${TASK}"
