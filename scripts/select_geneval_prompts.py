import csv
import json
import random

from pathlib import Path


# Dataset settings
RANDOM_SEED = 42
PROMPTS_PER_CATEGORY = 20

INPUT_PATH = Path("data/geneval/evaluation_metadata.jsonl")

OUTPUT_PATH = Path("data/geneval/geneval_subset_120.jsonl")
MANIFEST_PATH = Path("data/geneval/geneval_subset_120.csv")


# The six official GenEval categories.
CATEGORIES = [
    "single_object",
    "two_object",
    "counting",
    "colors", # Correct colour of a single object
    "position",
    "color_attr" # 	Correct assignment of different colors to different objects
]


# Prepare a list for each category.
prompts_by_category = {}

for category in CATEGORIES:
    prompts_by_category[category] = []


# Read the official GenEval metadata.
with open(INPUT_PATH, "r", encoding="utf-8") as file:

    for index, line in enumerate(file):

        metadata = json.loads(line)

        category = metadata["tag"]

        prompts_by_category[category].append({
            "original_index": index,
            "metadata": metadata
        })


# Use a fixed random seed for reproducibility.
rng = random.Random(RANDOM_SEED)

selected_prompts = []


# Randomly select 20 prompts from each category.
for category in CATEGORIES:

    available_prompts = prompts_by_category[category]

    selected = rng.sample( # we select prompts reproducibly.
        available_prompts,
        PROMPTS_PER_CATEGORY
    )

    selected_prompts.extend(selected)


# Preserve the original order of the selected prompts.
def get_original_index(item):
    return item["original_index"]

selected_prompts.sort(key=get_original_index)


# Save the complete metadata for the GenEval evaluator.
with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

    for index, item in enumerate(selected_prompts):

        metadata = item["metadata"].copy()

        # Add our selected prompt's identifiers.
        metadata["prompt_id"] = f"{index:05d}"
        metadata["original_index"] = item["original_index"]

        file.write(json.dumps(metadata) + "\n")


# Save a readable CSV with prompt identifiers.
with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "prompt_id",
            "original_index",
            "category",
            "prompt"
        ]
    )

    writer.writeheader()

    for index, item in enumerate(selected_prompts):

        metadata = item["metadata"]

        writer.writerow({
            "prompt_id": f"{index:05d}", # creates a prompt ID by converting index into a string padded with leading zeros to a minimum length of 5 digit
            "original_index": item["original_index"],
            "category": metadata["tag"],
            "prompt": metadata["prompt"]
        })


# Verify the selection.
assert len(selected_prompts) == 120

print("\n GenEval Dataset Selection:")

print("Total selected prompts:", len(selected_prompts))

for category in CATEGORIES:

    count = sum(
        item["metadata"]["tag"] == category
        for item in selected_prompts
    )

    assert count == PROMPTS_PER_CATEGORY

    print(f"{category}: {count}")

print("\nSaved metadata to:", OUTPUT_PATH)
print("Saved manifest to:", MANIFEST_PATH)