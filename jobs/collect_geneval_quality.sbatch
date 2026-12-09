#!/bin/bash
#SBATCH --job-name=geneval-quality
#SBATCH --account=teach0030
#SBATCH --partition=devel
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=results/geneval-quality-%j.out
#SBATCH --error=results/geneval-quality-%j.err

set -e
cd "$SLURM_SUBMIT_DIR"

module load gcc/9.4
module load python/3.10.5
module load libffi/3.4.2
source .venv/bin/activate

# No GPU needed now. I'm using the already-generated images and GenEval scores.
python -m scripts.evaluate_geneval_quality
