#!/bin/bash
#SBATCH --job-name=w2-report
#SBATCH --partition=mit_normal
#SBATCH --account=mit_amf_advanced_cpu
#SBATCH --qos=mit_amf_advanced_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=endpoint-w2-report-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
"$PWD/.venv-protocol311/bin/python" flm_experiments/analyze_endpoint_w2.py results/flm/endpoint-w2-v2
