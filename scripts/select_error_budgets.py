import csv
import json
import numpy as np

from pathlib import Path


# Input and output files
CALIBRATION_PATH = Path("data/controller_calibration.json")
TRACES_PATH = Path("results/coco_calibration_traces.csv")
OUTPUT_PATH = Path("data/error_budgets.json")


# Load our calibrated factor
with open(CALIBRATION_PATH, "r", encoding="utf-8") as file:
    calibration_data = json.load(file)

calibration_factor = calibration_data["calibration_factor"]


# Store the estimated feature changes.
estimated_changes = []


# Read our calibration measurements
with open(TRACES_PATH, "r", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        # Consider steps where cached features were reused
        if row["refreshed"] == "True":
            continue

        # Retrieve the relative latent change
        latent_change = float(row["latent_change"])

        # Estimate the corresponding feature change
        estimated_change = calibration_factor * latent_change

        estimated_changes.append(estimated_change)


# Verify that we collected observations
assert len(estimated_changes) > 0


# Calculate three candidate error budgets.
low_budget = float(np.percentile(estimated_changes, 25))
medium_budget = float(np.percentile(estimated_changes, 50))
high_budget = float(np.percentile(estimated_changes, 75))


# Save our candidate error budgets
budget_data = {
    "calibration_factor": calibration_factor,
    "num_observations": len(estimated_changes),
    "budgets": {
        "low": low_budget,
        "medium": medium_budget,
        "high": high_budget
    }
}


with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(budget_data, file, indent=4)


# Display the results.
print("\n Candidate Error Budgets ")

print("Calibration factor:", calibration_factor)
print("Observations:", len(estimated_changes))

print("\nLow budget:", low_budget)
print("Medium budget:", medium_budget)
print("High budget:", high_budget)

print("\nSaved to:", OUTPUT_PATH)