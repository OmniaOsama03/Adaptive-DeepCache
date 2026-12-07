#!/bin/bash

#SBATCH --job-name=coco-calibration
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

#SBATCH --output=results/coco-calibration-%j.out
#SBATCH --error=results/coco-calibration-%j.err


set -e

cd "$SLURM_SUBMIT_DIR"

# Load the software modules.
module load gcc/9.4
module load python/3.10.5
module load libffi/3.4.2

# Activate our virtual environment.
source .venv/bin/activate

# Reuse our downloaded model.
export HF_HOME="$SLURM_SUBMIT_DIR/.hf-cache"

# Collect the calibration measurements.
python -m scripts.collect_calibration_traces