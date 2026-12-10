#!/bin/bash

#SBATCH --job-name=supplement-tables
#SBATCH --account=teach0030
#SBATCH --partition=devel
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00

#SBATCH --output=results/supplement-tables-%j.out
#SBATCH --error=results/supplement-tables-%j.err

set -e

# Move to the repository root.
cd "$SLURM_SUBMIT_DIR"

# Load our usual Python environment.
module load gcc/9.4 python/3.10.5 libffi/3.4.2

source .venv/bin/activate

# Generate the supplementary tables from existing CSVs.
# No GPU is required.
python -m scripts.generate_supplement_tables