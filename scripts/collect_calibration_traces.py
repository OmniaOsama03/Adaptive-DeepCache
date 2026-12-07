import csv
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler

from src import config
from src.cache_controller import RefreshController
from src.error_estimator import FeatureChangeEstimator
from src.adaptive_deepcache import AdaptiveDeepCacheHelper


# Input and output files.
INPUT_PATH = Path("data/coco_calibration_50.csv")
OUTPUT_PATH = Path("results/coco_calibration_traces.csv")

# Refresh intervals used during calibration.
CACHE_INTERVALS = [2, 3, 4, 5]


# Load our selected COCO captions.
with open(INPUT_PATH, "r", encoding="utf-8") as file:
    captions = list(csv.DictReader(file))

assert len(captions) == 50


# Load Stable Diffusion once.
pipeline = StableDiffusionPipeline.from_pretrained(
    config.MODEL_ID,
    torch_dtype=torch.float16,
    use_safetensors=True
).to("cuda")


# Use the same DDIM scheduler as our integration tests.
pipeline.scheduler = DDIMScheduler.from_config(
    pipeline.scheduler.config
)


# Create the controller.
controller = RefreshController(
    error_budget=1e6,
    max_cache_age=5,
    use_guard=False
)

# A factor of 1 means the estimator returns raw latent change (d).
estimator = FeatureChangeEstimator(
    calibration_factor=1.0
)

helper = AdaptiveDeepCacheHelper(
    pipe=pipeline,
    controller=controller,
    estimator=estimator
)

helper.set_params(
    cache_branch_id=config.CACHE_BRANCH_ID
)


# Prepare our output CSV.
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "image_id",
    "annotation_id",
    "cache_interval",
    "step",
    "latent_change",
    "feature_change",
    "refreshed"
]


with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    # Generate once for each calibration caption.
    for index, caption_data in enumerate(captions):

        prompt = caption_data["caption"]

        # Distribute prompts across refresh intervals 2, 3, 4, 5.
        cache_interval = CACHE_INTERVALS[index % 4]
        
        # Because our error budget is extremely large, refreshes happen when the cache reaches the specified age.
        # This gives us observations after different amounts of cache reuse.
        controller.max_cache_age = cache_interval

        print(
            f"Processing caption {index + 1}/{len(captions)} "
            f"(interval={cache_interval})",
            flush=True
        )

        # Use the same initial random seed for each prompt.
        generator = torch.Generator(device="cuda")
        generator.manual_seed(config.SEED)

        # Enable our helper before generation.
        helper.enable()

        try:
            with torch.inference_mode():

                pipeline(
                    prompt=prompt,
                    generator=generator,
                    num_inference_steps=config.NUM_STEPS,
                    guidance_scale=config.GUIDANCE_SCALE,
                    height=config.IMAGE_HEIGHT,
                    width=config.IMAGE_WIDTH,
                    output_type="latent"
                )

        finally:
            helper.disable()

        # Verify that every denoising step was recorded.
        assert len(helper.step_records) == config.NUM_STEPS

        # Verify that feature changes were measured at refreshes.
        observed_count = sum(
            record["observed_change"] is not None
            for record in helper.step_records
        )

        expected_count = (config.NUM_STEPS - 1) // cache_interval

        assert observed_count == expected_count

        # Save the recorded measurements.
        for record in helper.step_records:

            writer.writerow({
                "image_id": caption_data["image_id"],
                "annotation_id": caption_data["annotation_id"],
                "cache_interval": cache_interval,
                "step": record["step"],
                "latent_change": record["estimated_change"],
                "feature_change": record["observed_change"],
                "refreshed": record["refreshed"]
            })

        # Save progress after each completed caption.
        file.flush()


print("\nCalibration measurements collected successfully!")
print("Captions processed:", len(captions))
print("Saved to:", OUTPUT_PATH)