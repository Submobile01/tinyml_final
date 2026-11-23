#!/bin/bash
#SBATCH --job-name=error-quality
#SBATCH --partition=mit_normal
#SBATCH --account=mit_amf_advanced_cpu
#SBATCH --qos=mit_amf_advanced_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=error-quality-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
"$PWD/.venv-protocol311/bin/python" flm_experiments/compare_error_quality.py results/flm/endpoint-w2-v2 results/flm/paired-drift-v1 results/flm/error-quality-v1
