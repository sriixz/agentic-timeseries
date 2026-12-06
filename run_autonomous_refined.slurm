#!/bin/bash
#SBATCH --job-name=auto_refined
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --exclude=nekomata01,nekomata02
#SBATCH --output=logs/auto_refined_%j.out
#SBATCH --error=logs/auto_refined_%j.err

set -e

cd ~/agentic-timeseries
source .venv/bin/activate

export PYTHONUNBUFFERED=1

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"

nvidia-smi

python run_autonomous_refined_comparison.py

echo "Finished: $(date)"
