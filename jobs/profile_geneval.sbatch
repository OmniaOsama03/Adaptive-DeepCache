#!/bin/bash

#SBATCH --job-name=geneval-profile
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00

#SBATCH --output=results/geneval-profile-%j.out
#SBATCH --error=results/geneval-profile-%j.err

set -e

cd "$SLURM_SUBMIT_DIR"

# Load the environment used by our original benchmark.
module load gcc/9.4 python/3.10.5 libffi/3.4.2

source .venv/bin/activate

export HF_HOME="$SLURM_SUBMIT_DIR/.hf-cache"

# Collect the profiling traces.
python -m scripts.profile_geneval