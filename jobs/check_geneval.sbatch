#!/bin/bash

#SBATCH --job-name=geneval-smoke
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

#SBATCH --output=results/geneval-smoke-%j.out
#SBATCH --error=results/geneval-smoke-%j.err


# Stop if a command fails.
set -e

# Work from our repository root.
cd "$SLURM_SUBMIT_DIR"


# Load the software modules
module load gcc/9.4
module load python/3.10.5
module load libffi/3.4.2


# Reuse downloaded Hugging Face model files.
export HF_HOME="$SLURM_SUBMIT_DIR/.hf-cache"



# Generate the test image
# Activate our Stable Diffusion environment.
source .venv/bin/activate

python -m scripts.generate_geneval_smoke


# Leave the Stable Diffusion environment.
deactivate


# Prepare GenEval
# Activate our separate GenEval environment.
source .venv-geneval/bin/activate


# Download the pretrained object detector if needed.
MODEL_DIR="$SLURM_SUBMIT_DIR/.geneval-models"

MODEL_FILE="$MODEL_DIR/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth"

if [ ! -s "$MODEL_FILE" ]; then

    bash external/geneval/evaluation/download_models.sh "$MODEL_DIR"

fi


# Location of the official Mask2Former configuration.
MODEL_CONFIG="$SLURM_SUBMIT_DIR/external/mmdetection/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"


# Part 3: Run the official GenEval evaluator
echo "Running GenEval evaluation..."

python external/geneval/evaluation/evaluate_images.py \
    results/geneval_smoke \
    --outfile results/geneval_smoke_scores.jsonl \
    --model-path "$MODEL_DIR" \
    --model-config "$MODEL_CONFIG"

# Part 4: Display the result
echo "GenEval evaluation completed!"

python external/geneval/evaluation/summary_scores.py \
    results/geneval_smoke_scores.jsonl