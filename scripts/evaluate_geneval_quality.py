# This script reads existing images. It never runs Stable Diffusion again.
# Combine GenEval scores, benchmark measurements, and paired image differences.

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image


METHODS = [
    "no_cache", "fixed_2", "fixed_3", "fixed_5",
    "adaptive_low", "adaptive_medium", "adaptive_high",
    "guarded_low", "guarded_medium", "guarded_high",
]

GUIDANCE_SCALES = ["5.0", "7.5", "9.0"]

# Aside from the below fields, detailed step traces are in measurements.csv.
RESULT_COLUMNS = [
    "prompt_id", "category", "prompt", "guidance_scale", "configuration",
    "latency_seconds", "peak_gpu_mb", "cache_tensors_mb",
    "reference_latent_mb", "refresh_count", "controller_seconds",
    "guard_activations", "nsfw_flagged", "group_excluded",
    "geneval_correct_raw", "geneval_correct_clean",
    "geneval_correct_flagged_as_failure", "geneval_reason", "pixel_mae",
]

# Load a CSV as a list of dictionaries.
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))

# Average absolute RGB pixel difference, in the range 0 to 255.
def pixel_mae(reference_path, image_path):
    with Image.open(reference_path) as reference_file:
        reference = np.asarray(reference_file.convert("RGB"), dtype=np.float32)

    with Image.open(image_path) as generated_file:
        generated = np.asarray(generated_file.convert("RGB"), dtype=np.float32)

    if reference.shape != generated.shape:
        raise ValueError(f"Image sizes differ: {reference_path} and {image_path}")

    return float(np.abs(reference - generated).mean())

# Load official GenEval judgments and index them by image path.
def load_scores(scores_directory, expected_prompts):

    scores_by_image = {} # key: generated image's absolute file path, value: corresponding GenEval score

    for method in METHODS: # we have 30 GenEval score files to read.

        for guidance in GUIDANCE_SCALES:
            score_file = scores_directory / f"{method}_cfg_{guidance}.jsonl"

            if not score_file.is_file():
                raise FileNotFoundError(f"Missing GenEval score file: {score_file}")

            with open(score_file, encoding="utf-8") as file:
                scores = [json.loads(line) for line in file if line.strip()]

            if len(scores) != expected_prompts:
                raise ValueError(f"Expected {expected_prompts} scores in {score_file}, got {len(scores)}")

            for score in scores:
                # Resolve relative paths so they match paths in measurements.csv.
                image_path = Path(score["filename"]).resolve()

                if image_path in scores_by_image:
                    raise ValueError(f"Duplicate GenEval score: {image_path}")

                if not isinstance(score.get("correct"), bool):
                    raise ValueError(f"Invalid GenEval correctness value: {image_path}")

                scores_by_image[image_path] = score # associate the image path with its entire GenEval result.

    return scores_by_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/geneval/main"))
    parser.add_argument("--expected-prompts", type=int, default=120)
    args = parser.parse_args()

    root = args.output_dir
    measurements = read_csv(root / "measurements.csv")
    scores = load_scores(root / "geneval_scores", args.expected_prompts)

    # Confirm that every generated image has exactly one matching score.
    expected_count = args.expected_prompts * len(GUIDANCE_SCALES) * len(METHODS)

    if len(measurements) != expected_count:
        raise ValueError(f"Expected {expected_count} measurement rows, got {len(measurements)}")

    measured_paths = [] # a list containing the absolute, resolved file paths of all 3,600 generated images recorded in measurements.csv.

    for row in measurements: # Retrieves the image path from each measurement record and adds it to the list
        image_path = Path(row["image_path"]).resolve()
        measured_paths.append(image_path)

    if len(set(measured_paths)) != expected_count:
        raise ValueError("Duplicate image paths in measurements.csv")
    if set(measured_paths) != set(scores):
        raise ValueError("GenEval scores do not match the measured images exactly")

    # Group all 10 methods for each prompt and guidance scale.
    # so that all 10 caching configurations evaluated using the same prompt and guidance scale are stored together.
    groups = {}

    for row in measurements: # iterate over the measurement records
        if row["nsfw_flagged"] not in ("True", "False"):
            raise ValueError(f"Invalid NSFW flag: {row['image_path']}")

        # Group identifier (a tuple with the prompt ID and guidance scale)    
        # identifies all experiments conducted using (for example) prompt 00001 with a guidance scale of 7.5, regardless of the caching configuration.
        key = (row["prompt_id"], row["guidance_scale"]) 

        if key not in groups:
            groups[key] = {}

        method = row["configuration"] # get the experiment configuration for this measurement row

        if method in groups[key]:
            raise ValueError(f"Duplicate method {method} for {key}")

        groups[key][method] = row

    if len(groups) != args.expected_prompts * len(GUIDANCE_SCALES):
        raise ValueError("Missing prompt and guidance-scale groups")

    # Validate every group before writing any output.
    for key, methods in groups.items():
        if set(methods) != set(METHODS):
            raise ValueError(f"Missing or unexpected methods for {key}")

    combined_results = []
    excluded_groups = []

    for (prompt_id, guidance), group in groups.items(): # iterates through the groups dictionary, retrieving both the key and value of each entry.
        # A group is invalid for quality comparisons if ANY method had its image replaced by Stable Diffusion's safety checker.
        
        flagged_methods = [
            method for method in METHODS
            if group[method]["nsfw_flagged"] == "True"
        ]

        exclude_group = bool(flagged_methods)

        if exclude_group:
            excluded_groups.append({
                "prompt_id": prompt_id,
                "guidance_scale": guidance,
                "category": group["no_cache"]["category"],
                "flagged_methods": ";".join(flagged_methods),
                "flagged_image_count": len(flagged_methods),
            })

        reference_path = Path(group["no_cache"]["image_path"])

        for method in METHODS:
            measurement = group[method] # measurement record for a specific generation configuration within the current group
            score = scores[Path(measurement["image_path"]).resolve()] # get the corresponding GenEval scores

            # Check that GenEval evaluated the correct prompt and category.
            if (score["prompt"] != measurement["prompt"]
                    or score["tag"] != measurement["category"]):
                raise ValueError(f"GenEval metadata mismatch: {measurement['image_path']}")

            flagged = measurement["nsfw_flagged"] == "True"
            raw_correct = score["correct"]

            # PRIMARY ANALYSIS: exclude all 10 methods for safety-flagged groups.
            # No image differences are calculated for an excluded group.
            if exclude_group:
                clean_correct = "" # stores the GenEval correctness judgment (after filtering NSFW images)
                difference = ""

            else:
                clean_correct = raw_correct
                if method == "no_cache":
                    difference = 0.0
                else:
                    difference = pixel_mae(reference_path, measurement["image_path"])

            # SECONDARY: include every group, counting flagged outputs as failures.
            # This is a sensitivity analysis, not an official GenEval score.

            flagged_as_failure = False if flagged else raw_correct

            result = {}
            
            # copying the first 13 specified measurement fields into a new dictionary called result, which we will later extend with the GenEval results and pixel MAE.
            for column in RESULT_COLUMNS[:13]: # retrieves the first 13 column names (indices 0-12).
                result[column] = measurement[column]

            result.update({
                "group_excluded": exclude_group,
                "geneval_correct_raw": raw_correct,
                "geneval_correct_clean": clean_correct,
                "geneval_correct_flagged_as_failure": flagged_as_failure,
                "geneval_reason": score.get("reason", ""),
                "pixel_mae": difference,
            })

            combined_results.append(result)

    # Save the individual observations 
    output_file = root / "quality_results.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(combined_results)

    exclusions_file = root / "excluded_quality_groups.csv"

    with open(exclusions_file, "w", newline="", encoding="utf-8") as file:
        columns = ["prompt_id", "guidance_scale", "category", "flagged_methods", "flagged_image_count"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(excluded_groups)

    # A summary for each of the 10 methods and 3 guidance scales.
    summary_file = root / "quality_summary.csv"
    with open(summary_file, "w", newline="", encoding="utf-8") as file:
        columns = [
            "configuration", "guidance_scale", "total_prompts", "valid_prompts",
            "geneval_accuracy_clean", "mean_pixel_mae_clean",
            "geneval_accuracy_flagged_as_failure",
        ]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for method in METHODS:
            for guidance in GUIDANCE_SCALES:
                rows = [
                    row for row in combined_results
                    if row["configuration"] == method and row["guidance_scale"] == guidance
                ]
                valid = [row for row in rows if not row["group_excluded"]]

                writer.writerow({
                    "configuration": method,
                    "guidance_scale": guidance,
                    "total_prompts": len(rows),
                    "valid_prompts": len(valid),
                    "geneval_accuracy_clean": mean(row["geneval_correct_clean"] for row in valid) if valid else "",
                    "mean_pixel_mae_clean": mean(row["pixel_mae"] for row in valid) if valid else "",
                    "geneval_accuracy_flagged_as_failure": mean(
                        row["geneval_correct_flagged_as_failure"] for row in rows
                    ),
                })

    print(f"Matched groups: {len(groups)}")
    print(f"Safety-flagged images: {sum(row['nsfw_flagged'] == 'True' for row in measurements)}")
    print(f"Excluded groups (at least one flagged image): {len(excluded_groups)}")
    print(f"Valid groups for primary quality comparisons: {len(groups) - len(excluded_groups)}")
    print(f"Saved {len(combined_results)} observations to {output_file}")
    print(f"Saved summaries to {summary_file}")
    print(f"Saved exclusion details to {exclusions_file}")


if __name__ == "__main__":
    main()
