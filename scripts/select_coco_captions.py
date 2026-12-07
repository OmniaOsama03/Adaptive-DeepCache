import csv
import json
import random

from pathlib import Path


# Dataset settings.
NUM_CAPTIONS = 50
RANDOM_SEED = 42

INPUT_PATH = Path("data/captions_val2017.json")
OUTPUT_PATH = Path("data/coco_calibration_50.csv")


# Load the COCO caption annotations.
with open(INPUT_PATH, "r", encoding="utf-8") as file:
    coco_data = json.load(file)


# Group captions according to their image ID.
captions_by_image = {}

for annotation in coco_data["annotations"]:

    image_id = annotation["image_id"]

    if image_id not in captions_by_image:
        captions_by_image[image_id] = []

    captions_by_image[image_id].append(annotation)


# Create a random generator with a fixed seed.
rng = random.Random(RANDOM_SEED)


# Select 50 different images.
image_ids = rng.sample(
    sorted(captions_by_image.keys()),
    NUM_CAPTIONS
)


# Select one caption per image.
selected_captions = []

for image_id in image_ids:

    annotations = captions_by_image[image_id]

    chosen_caption = rng.choice(annotations)

    selected_captions.append({
        "image_id": image_id,
        "annotation_id": chosen_caption["id"],
        "caption": chosen_caption["caption"]
    })


# Save our selected captions.
with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["image_id", "annotation_id", "caption"]
    )

    writer.writeheader()
    writer.writerows(selected_captions)


# Verify the number of selected captions and unique images.
assert len(selected_captions) == NUM_CAPTIONS
assert len(set(image_ids)) == NUM_CAPTIONS


print("Selected captions:", len(selected_captions))
print("Unique images:", len(set(image_ids)))
print("Random seed:", RANDOM_SEED)
print("Saved to:", OUTPUT_PATH)