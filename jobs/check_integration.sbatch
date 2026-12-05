#!/bin/bash

#SBATCH --job-name=adaptive-check
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00

#SBATCH --output=results/adaptive-check-%j.out
#SBATCH --error=results/adaptive-check-%j.err


# Stop if a command fails.
set -e

# Move to the repository root.
cd "$SLURM_SUBMIT_DIR"

# Load the software modules.
module load gcc/9.4
module load python/3.10.5
module load libffi/3.4.2

# Activate our Python environment.
source .venv/bin/activate

# Reuse our downloaded Stable Diffusion model files.
export HF_HOME="$SLURM_SUBMIT_DIR/.hf-cache"

# Run the correctness test.
python -m tests.check_integration