import csv
import json
import time

from pathlib import Path
from statistics import mean

import numpy as np
import torch

from diffusers import StableDiffusionPipeline, DDIMScheduler

from src import config
from src.cache_controller import RefreshController
from src.error_estimator import FeatureChangeEstimator
from src.adaptive_deepcache import AdaptiveDeepCacheHelper


# Experiment files
CAPTIONS_PATH = Path("data/coco_calibration_50.csv")
BUDGETS_PATH = Path("data/error_budgets.json")

# Note: the original experiment results (before the image filtering) are saved
OUTPUT_PATH = Path("results/coco_budget_comparison_checked.csv")

EXAMPLES_PATH = Path("results/budget_examples_checked")


# Load calibration data
with open(CAPTIONS_PATH, "r", encoding="utf-8") as file:
    captions = list(csv.DictReader(file))

with open(BUDGETS_PATH, "r", encoding="utf-8") as file:
    calibration = json.load(file)

assert len(captions) == 50

calibration_factor = calibration["calibration_factor"]
budgets = calibration["budgets"]


# Load Stable Diffusion
pipeline = StableDiffusionPipeline.from_pretrained(
    config.MODEL_ID,
    torch_dtype=torch.float16,
    use_safetensors=True
).to("cuda")

pipeline.scheduler = DDIMScheduler.from_config(
    pipeline.scheduler.config
)

pipeline.set_progress_bar_config(disable=True)



# Create one adaptive helper for each budget
helpers = {}

for name, budget in budgets.items():

    controller = RefreshController(
        error_budget=budget,
        max_cache_age=5,
        use_guard=False
    )

    estimator = FeatureChangeEstimator(
        calibration_factor=calibration_factor
    )

    helper = AdaptiveDeepCacheHelper(
        pipe=pipeline,
        controller=controller,
        estimator=estimator,
        record_feature_changes=False
    )

    helper.set_params(
        cache_branch_id=config.CACHE_BRANCH_ID
    )

    helpers[name] = helper



# Generate an image and measure latency
def generate_image(prompt, helper=None):

    # Use the same seed for every configuration.
    generator = torch.Generator(device="cuda")
    generator.manual_seed(config.SEED)

    if helper is not None:
        helper.enable()

    try:
        # Wait for previously submitted GPU operations.
        torch.cuda.synchronize()

        start_time = time.perf_counter()

        with torch.inference_mode():

            result = pipeline(
                prompt=prompt,
                generator=generator,
                num_inference_steps=config.NUM_STEPS,
                guidance_scale=config.GUIDANCE_SCALE,
                height=config.IMAGE_HEIGHT,
                width=config.IMAGE_WIDTH,
                output_type="pil"
            )

        torch.cuda.synchronize()

        latency = time.perf_counter() - start_time

    finally:
        if helper is not None:
            helper.disable()

    # Check whether the safety checker flagged the image.
    nsfw_flags = result.nsfw_content_detected

    if nsfw_flags is None:
        raise RuntimeError("Safety checker flags are unavailable.")

    was_flagged = bool(nsfw_flags[0])

    return result.images[0], latency, was_flagged



# Measure differences between generated images
def calculate_image_difference(reference, generated):

    reference_pixels = np.asarray(
        reference,
        dtype=np.float32
    )

    generated_pixels = np.asarray(
        generated,
        dtype=np.float32
    )

    difference = np.abs(reference_pixels - generated_pixels)

    return float(difference.mean())


# Prepare output files
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
EXAMPLES_PATH.mkdir(parents=True, exist_ok=True)


# Warm up the GPU
print("Warming up the GPU...", flush=True)

# Our generate_image() function returns three values (image, latency, flag)
#during warmup, we are only interested in whether the generated image was flagged by the safety checker
_, _, warmup_reference_flagged = generate_image(
    captions[0]["caption"]
)

_, _, warmup_adaptive_flagged = generate_image(
    captions[0]["caption"],
    helpers["medium"]
)

print("Reference warm-up flagged:", warmup_reference_flagged)
print("Adaptive warm-up flagged:", warmup_adaptive_flagged)


# Run the experiment
fieldnames = [
    "image_id",
    "annotation_id",
    "configuration",
    "error_budget",
    "latency_seconds",
    "refresh_count",
    "pixel_mae",
    "nsfw_flagged",
    "mae_excluded"
]

all_results = []

excluded_captions = 0


with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    for index, caption in enumerate(captions):

        prompt = caption["caption"]

        print(
            f"Processing caption {index + 1}/{len(captions)}",
            flush=True
        )

        # Keep the four results (one for each config) for this caption together.
        caption_results = []

        # Generate the reference image without caching.
        reference_image, reference_latency, reference_flagged = generate_image(
            prompt
        )

        caption_results.append({
            "image_id": caption["image_id"],
            "annotation_id": caption["annotation_id"],
            "configuration": "no_cache",
            "error_budget": "",
            "latency_seconds": reference_latency,
            "refresh_count": config.NUM_STEPS,
            "pixel_mae": 0.0,
            "nsfw_flagged": reference_flagged
        })

        # Save an example only if it was not flagged.
        if index == 0 and not reference_flagged:

            reference_image.save(
                EXAMPLES_PATH / "no_cache.png"
            )

        # Evaluate each adaptive error budget.
        for name, helper in helpers.items():

            generated_image, latency, was_flagged = generate_image(
                prompt,
                helper
            )

            image_difference = calculate_image_difference(
                reference_image,
                generated_image
            )

            caption_results.append({
                "image_id": caption["image_id"],
                "annotation_id": caption["annotation_id"],
                "configuration": name,
                "error_budget": budgets[name],
                "latency_seconds": latency,
                "refresh_count": len(helper.refresh_steps),
                "pixel_mae": image_difference,
                "nsfw_flagged": was_flagged
            })

            # Save examples only if they were not flagged.
            if index == 0 and not was_flagged:

                generated_image.save(
                    EXAMPLES_PATH / f"{name}.png"
                )

        # Check whether any of the four images was flagged.
        caption_has_flag = any(
            record["nsfw_flagged"]
            for record in caption_results
        )

        if caption_has_flag:
            excluded_captions += 1

            print(
                f"Caption {index + 1}: excluded from MAE comparison "
                "because at least one image was flagged.",
                flush=True
            )

        # Save all four records.
        for record in caption_results:

            record["mae_excluded"] = caption_has_flag

            # Exclude all configurations for a flagged caption.
            # Keep the latency and refresh measurements.
            if caption_has_flag:
                record["pixel_mae"] = ""

            writer.writerow(record)
            all_results.append(record)

        # Preserve completed results after each caption.
        file.flush()


# Summarize the results
print("\n Corrected Budget Comparison Results:")

print("Total captions:", len(captions))
print("Captions excluded from MAE:", excluded_captions)
print("Captions included in MAE:", len(captions) - excluded_captions)


for name in ["no_cache", "low", "medium", "high"]:

    rows = [
        row for row in all_results
        if row["configuration"] == name
    ]

    average_latency = mean(
        row["latency_seconds"] for row in rows
    )

    average_refreshes = mean(
        row["refresh_count"] for row in rows
    )

    # Use only valid image comparisons.
    valid_differences = [
        row["pixel_mae"]
        for row in rows
        if row["pixel_mae"] != ""
    ]

    print(f"\nConfiguration: {name}")

    print(f"Average latency: {average_latency:.3f} seconds")
    print(f"Average refreshes: {average_refreshes:.2f}")

    if valid_differences:

        average_difference = mean(valid_differences)

        print(f"Average pixel MAE: {average_difference:.3f}")

    else:

        print("Average pixel MAE: No valid comparisons")


print("\nSaved results to:", OUTPUT_PATH)