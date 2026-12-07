import csv
import json
import math

from pathlib import Path
from statistics import median

# Note: This is simply a script that reads our CSV, calculates k (using the median approach), and saves the result.

# Input and output files.
INPUT_PATH = Path("results/coco_calibration_traces.csv")
OUTPUT_PATH = Path("data/controller_calibration.json")


# Store the ratios (k) collected for each caption.
ratios_by_caption = {}

# Remember which refresh interval each caption used.
interval_by_caption = {}

valid_observations = 0


# Read our calibration measurements.
with open(INPUT_PATH, "r", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        # Feature changes are only available at refresh steps.
        if not row["feature_change"]:
            continue

        latent_change = float(row["latent_change"])
        feature_change = float(row["feature_change"])

        # Extra check- our measurements are valid numbers.
        if not math.isfinite(latent_change) or not math.isfinite(feature_change):
            raise ValueError("Invalid calibration measurement.")

        # Avoid dividing by zero or extremely small values.
        if latent_change <= 1e-6:
            continue

        # Calculate the ratio for this observation.
        ratio = feature_change / latent_change

        caption_id = row["annotation_id"]

        if caption_id not in ratios_by_caption:
            ratios_by_caption[caption_id] = []

        ratios_by_caption[caption_id].append(ratio)

        interval_by_caption[caption_id] = int(row["cache_interval"])

        valid_observations += 1


# Calculate one representative ratio per caption.
caption_medians = {}

for caption_id, ratios in ratios_by_caption.items():

    caption_medians[caption_id] = median(ratios)


# Verify that all 50 captions contributed.
assert len(caption_medians) == 50


# Calculate our final calibration factor.
calibration_factor = median(caption_medians.values())


# Examine the results for each refresh interval.
interval_medians = {}

for interval in [2, 3, 4, 5]:

    values = []

    for caption_id, caption_median in caption_medians.items():

        if interval_by_caption[caption_id] == interval:
            values.append(caption_median)

    interval_medians[interval] = median(values)


# Display the results.
print("\n Calibration Results")

print("Captions used:", len(caption_medians))
print("Valid observations:", valid_observations)

print("\nMedian ratio by refresh interval:")

for interval, value in interval_medians.items():
    print(f"Interval {interval}: {value:.4f}")

print("\nFinal calibration factor:", calibration_factor)


# Save the calibration settings.
calibration_data = {
    "calibration_factor": calibration_factor,
    "num_captions": len(caption_medians),
    "valid_observations": valid_observations,
    "source": str(INPUT_PATH),
    "method": "Median per caption, then median across captions"
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

    json.dump(calibration_data, file, indent=4)


print("Saved to:", OUTPUT_PATH)