#!/bin/bash

#SBATCH --job-name=sd-baseline
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00


#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err


# Stop if a command fails.
set -e

# Move to the directory from which the job was submitted.
cd "$SLURM_SUBMIT_DIR"

# Load the software modules required by our Python environment.
module load gcc/9.4
module load python/3.10.5
module load libffi/3.4.2

# Activate our project's Python environment.
source .venv/bin/activate

# Keep downloaded model files in the Git repository too.
export HF_HOME="$SLURM_SUBMIT_DIR/.hf-cache"

mkdir -p "$HF_HOME"

# Run our Python program.
python src/generate.py