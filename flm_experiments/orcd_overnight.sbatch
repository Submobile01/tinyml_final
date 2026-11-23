#!/bin/bash
#SBATCH --job-name=flm-overnight
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=flm-overnight-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
PYTHON="${FLM_PYTHON:-${PWD}/.venv-flm311/bin/python}"
CAMPAIGN="${1:?Specify replication, long_steps, or mixed}"
ARGS=()
if [[ "$CAMPAIGN" == mixed ]]; then
  ARGS=(--ranking "results/flm/diagnostics-29603035/sensitivity.json")
fi
"$PYTHON" flm_experiments/overnight.py "$CAMPAIGN" \
  --output "results/flm/overnight-${SLURM_JOB_ID}-${CAMPAIGN}" "${ARGS[@]}"
