#!/bin/bash
#SBATCH --job-name=endpoint-w2
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=endpoint-w2-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/inductor-w2/${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="$PWD/.cache/triton-w2/${SLURM_JOB_ID}"
"$PWD/.venv-protocol311/bin/python" flm_experiments/endpoint_w2.py "$1"
