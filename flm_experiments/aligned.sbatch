#!/bin/bash
#SBATCH --job-name=aligned-v2
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=aligned-v2-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/inductor-v2/${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="$PWD/.cache/triton-v2/${SLURM_JOB_ID}"
"$PWD/.venv-protocol311/bin/python" flm_experiments/aligned_dispatch.py "$1"
