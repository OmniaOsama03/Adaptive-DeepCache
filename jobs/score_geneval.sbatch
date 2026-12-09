#!/bin/bash

#SBATCH --job-name=geneval-score
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

#SBATCH --output=results/geneval-score-%j.out
#SBATCH --error=results/geneval-score-%j.err


# Stop if a command fails.
set -e

cd "$SLURM_SUBMIT_DIR"


# Load the required modules.
module load gcc/9.4
module load python/3.10.5
module load libffi/3.4.2


# Use our separate GenEval environment.
source .venv-geneval/bin/activate


# Input and output directories.
IMAGES_DIR="results/geneval/main/images"
SCORES_DIR="results/geneval/main/geneval_scores"

mkdir -p "$SCORES_DIR"


# Official GenEval evaluation script.
EVALUATOR="external/geneval/evaluation/evaluate_images.py"

# Pretrained detector files.
MODEL_DIR="$PWD/.geneval-models"

MODEL_CONFIG="$PWD/external/mmdetection/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"


# The 10 configurations from our experiment.
CONFIGURATIONS=(
    no_cache
    fixed_2
    fixed_3
    fixed_5
    adaptive_low
    adaptive_medium
    adaptive_high
    guarded_low
    guarded_medium
    guarded_high
)


# The three guidance scales.
GUIDANCE_SCALES=(5.0 7.5 9.0)


# Evaluate every configuration at every guidance scale.
for configuration in "${CONFIGURATIONS[@]}"; do

    for guidance_scale in "${GUIDANCE_SCALES[@]}"; do

        input_dir="$IMAGES_DIR/$configuration/cfg_$guidance_scale"

        output_file="$SCORES_DIR/${configuration}_cfg_${guidance_scale}.jsonl"

        echo "Evaluating $configuration at CFG $guidance_scale" 

        # Skip configurations that were already evaluated (if SLURM interrupts our evaluation, we don't want to repeat everything)
        if [ -f "$output_file" ]; then

            line_count=$(wc -l < "$output_file")

            if [ "$line_count" -eq 120 ]; then
                echo "Already completed. Skipping."
                continue
            fi

        fi # Bash syntax for closing an if statement

        # Run the official GenEval evaluator.
        python "$EVALUATOR" "$input_dir" \
            --outfile "$output_file" \
            --model-path "$MODEL_DIR" \
            --model-config "$MODEL_CONFIG"

        # Verify that all 120 images were evaluated.
        line_count=$(wc -l < "$output_file")

        if [ "$line_count" -ne 120 ]; then

            echo "ERROR: Expected 120 scores, found $line_count."
            exit 1

        fi

        echo "Completed: $configuration, CFG $guidance_scale"

    done

done


echo "All GenEval evaluations completed!"