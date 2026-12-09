#!/bin/bash

#SBATCH --job-name=stage7-figures
#SBATCH --account=teach0030
#SBATCH --partition=devel
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:10:00

#SBATCH --output=results/figures-%j.out
#SBATCH --error=results/figures-%j.err

set -e

# Move to the repository root.
cd "$SLURM_SUBMIT_DIR"

# Load our usual Python environment.
module load gcc/9.4 python/3.10.5 libffi/3.4.2

source .venv/bin/activate

# Read the experimental CSVs and generate the figures.
# No GPU is necessary.
python -m scripts.generate_figures