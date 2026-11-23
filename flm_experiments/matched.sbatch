#!/bin/bash
#SBATCH --job-name=matched-quant
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=matched-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${PWD}/.cache/huggingface"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
"${PWD}/.venv-flm311/bin/python" flm_experiments/matched_dispatch.py "$1"
