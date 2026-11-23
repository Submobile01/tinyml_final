#!/bin/bash
#SBATCH --job-name=flm-diagnostics
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=flm-diagnostics-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PYTHON="${FLM_PYTHON:-${PWD}/.venv-flm311/bin/python}"
export PYTHONUNBUFFERED=1
OUT="results/flm/diagnostics-${SLURM_JOB_ID}"
"$PYTHON" flm_experiments/diagnose.py --method none --steps 8 --output "$OUT/zero_control.json"
for STEPS in 32 128; do
  for METHOD in w8a8 w4a16; do
    "$PYTHON" flm_experiments/diagnose.py --method "$METHOD" --steps "$STEPS" --output "$OUT/${METHOD}_${STEPS}.json"
  done
done
"$PYTHON" flm_experiments/convergence.py --coarse 32 --fine 128 --output "$OUT/convergence_32_128.json"
"$PYTHON" flm_experiments/convergence.py --coarse 128 --fine 512 --output "$OUT/convergence_128_512.json"
"$PYTHON" flm_experiments/sensitivity.py --steps 32 --output "$OUT/sensitivity.json"
