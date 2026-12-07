#!/bin/bash

#SBATCH --job-name=budget-sweep
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

#SBATCH --output=results/budget-sweep-%j.out
#SBATCH --error=results/budget-sweep-%j.err


set -e

cd "$SLURM_SUBMIT_DIR"

# Load the required modules.
module load gcc/9.4
module load python/3.10.5
module load libffi/3.4.2

# Activate the virtual environment.
source .venv/bin/activate

# Reuse our downloaded model.
export HF_HOME="$SLURM_SUBMIT_DIR/.hf-cache"

# Run the COCO budget comparison.
python -m scripts.evaluate_error_budgets