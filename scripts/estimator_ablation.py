# In this script, I compare calibrated and uncalibrated feature-change estimates (uses the existing benchmark traces).

import csv
import json
import math

from pathlib import Path
from statistics import mean


# Experiment settings
RESULTS_DIR = Path("results/geneval/main")
BUDGETS_PATH = Path("data/error_budgets.json")

METHODS = ["guarded_low", "guarded_medium", "guarded_high"]
GUIDANCE_SCALES = ["5.0", "7.5", "9.0"]

MISS_FACTOR = 1.5


def main():

    # Load our original calibration factor, k
    with open(BUDGETS_PATH, encoding="utf-8") as file:
        budgets = json.load(file)

    k = float(budgets["calibration_factor"])

    if not math.isfinite(k) or k <= 0:
        raise ValueError("Invalid calibration factor.")

    # Store each comparison between the two k values here.
    observations = []

    # Initialize the image count for each method and guidance scale.
    image_counts = {}

    for method in METHODS:
        for scale in GUIDANCE_SCALES:
            image_counts[(method, scale)] = 0


    # Read the existing benchmark measurements
    csv_path = RESULTS_DIR / "measurements.csv"

    with open(csv_path, newline="", encoding="utf-8") as file:

        for row in csv.DictReader(file):

            method = row["configuration"]

            # Only guarded configurations recorded observed feature changes during full refreshes.
            if method not in METHODS:
                continue

            scale = row["guidance_scale"]

            image_counts[(method, scale)] += 1

            # Each image has 20 denoising-step records.
            steps = json.loads(row["step_records_json"])

            if len(steps) != 20:
                raise ValueError("Expected 20 step records.")


            # Compare the two estimators (Calibrated and Uncalibrated)
            for step in steps:

                observed = step["observed_change"] # actual change in the internal U-Net features

                # We cannot evaluate prediction accuracy when the actual feature change is unknown.
                if observed is None:
                    continue

                # An observation should only exist after a full refresh, excluding the initial step.
                if not step["refreshed"] or step["step"] == 0:
                    raise ValueError("Unexpected observed feature change.")

                observed = float(observed)

                # This prediction was recorded during inference: calibrated = k * d.
                calibrated = float(step["estimated_change"])

                # Recover d by removing the calibration factor.
                uncalibrated = calibrated / k

                if not all(math.isfinite(value) for value in
                           [observed, calibrated, uncalibrated]):
                    raise ValueError("Invalid feature-change value.")

                # Compare both predictions against the same observed feature change.
                calibrated_error = abs(calibrated - observed)
                uncalibrated_error = abs(uncalibrated - observed)

                # Apply our existing guard's definition of substantial underestimation to see if we have an underestimation.
                calibrated_miss = observed > MISS_FACTOR * calibrated
                uncalibrated_miss = observed > MISS_FACTOR * uncalibrated

                observations.append({
                    "prompt_id": row["prompt_id"],
                    "guidance_scale": scale,
                    "configuration": method,
                    "step": step["step"],
                    "observed_change": observed,
                    "calibrated_prediction": calibrated,
                    "uncalibrated_prediction": uncalibrated,
                    "calibrated_abs_error": calibrated_error,
                    "uncalibrated_abs_error": uncalibrated_error,
                    "calibrated_underestimate": calibrated_miss,
                    "uncalibrated_underestimate": uncalibrated_miss,
                })



    # Check that our benchmark data is complete

    # We generated 120 images for every method/CFG pair.
    for count in image_counts.values():
        if count != 120:
            raise ValueError("Missing or duplicated benchmark images.")

    if not observations:
        raise ValueError("No feature-change observations found.")


    # Save the individual observations

    output_path = RESULTS_DIR / "estimator_ablation_observations.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(observations[0].keys())
        )

        writer.writeheader()
        writer.writerows(observations)



    # Calculate the average prediction errors
    summary_path = RESULTS_DIR / "estimator_ablation_summary.csv"

    with open(summary_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "configuration",
            "guidance_scale",
            "observed_steps",
            "calibrated_mae",
            "uncalibrated_mae",
            "calibrated_underestimate_rate",
            "uncalibrated_underestimate_rate",
        ])

        for method in METHODS:

            for scale in GUIDANCE_SCALES:

                # Compare predictions separately for each method and guidance scale.
                rows = [
                    row for row in observations
                    if row["configuration"] == method
                    and row["guidance_scale"] == scale
                ]

                if not rows:
                    raise ValueError("Missing estimator observations.")

                writer.writerow([
                    method,
                    scale,
                    len(rows),

                    mean(row["calibrated_abs_error"] for row in rows),
                    mean(row["uncalibrated_abs_error"] for row in rows),

                    mean(row["calibrated_underestimate"] for row in rows),
                    mean(row["uncalibrated_underestimate"] for row in rows),
                ])


    print(f"Calibration factor: {k:.6f}")
    print(f"Observed refresh steps analyzed: {len(observations)}")
    print(f"Saved: {output_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()