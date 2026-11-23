#!/bin/bash
#SBATCH --job-name=paired-drift
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=paired-drift-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/inductor-drift/${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="$PWD/.cache/triton-drift/${SLURM_JOB_ID}"
"$PWD/.venv-protocol311/bin/python" flm_experiments/paired_dispatch.py "$1"
