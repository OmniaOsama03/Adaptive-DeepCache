#!/bin/bash
#SBATCH --job-name=geneval-bench
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/geneval-bench-%j.out
#SBATCH --error=results/geneval-bench-%j.err

set -e
cd "$SLURM_SUBMIT_DIR"

module load gcc/9.4
module load python/3.10.5
module load libffi/3.4.2

source .venv/bin/activate

export HF_HOME="$SLURM_SUBMIT_DIR/.hf-cache"

# The below is for a pilot run (1 prompt x 3 CFGs x 10 methods = 30 images).
# python -m scripts.run_geneval_benchmark --limit 1 --output-dir results/geneval/pilot

python -m scripts.run_geneval_benchmark --output-dir results/geneval/main
