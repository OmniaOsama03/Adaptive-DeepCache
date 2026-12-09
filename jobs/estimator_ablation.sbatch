#!/bin/bash

#SBATCH --job-name=estimator-ablation
#SBATCH --account=teach0030
#SBATCH --partition=devel
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00

#SBATCH --output=results/estimator-ablation-%j.out
#SBATCH --error=results/estimator-ablation-%j.err

set -e

# Move to the repository root.
cd "$SLURM_SUBMIT_DIR"

# Load the same Python environment used for our benchmark.
module load gcc/9.4 python/3.10.5 libffi/3.4.2
source .venv/bin/activate

# Analyze the saved feature-change traces.
# No GPU is needed because we are not generating images.
python -m scripts.estimator_ablation