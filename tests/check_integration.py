import torch
import csv
from pathlib import Path # helps specify where to save csv

from diffusers import StableDiffusionPipeline, DDIMScheduler
from DeepCache import DeepCacheSDHelper

from src import config
from src.cache_controller import RefreshController
from src.error_estimator import FeatureChangeEstimator
from src.adaptive_deepcache import AdaptiveDeepCacheHelper


def generate_latent(pipeline, helper):

    # Reuse the same seed for both implementations.
    generator = torch.Generator(device="cuda")
    generator.manual_seed(config.SEED)

    helper.enable()

    try:
        with torch.inference_mode():

            result = pipeline(
                prompt=config.PROMPT,
                generator=generator,
                num_inference_steps=config.NUM_STEPS,
                guidance_scale=config.GUIDANCE_SCALE,
                height=config.IMAGE_HEIGHT,
                width=config.IMAGE_WIDTH,
                output_type="latent"
            )

    finally:
        helper.disable()

    return result.images.detach().clone()


# Load Stable Diffusion.
pipeline = StableDiffusionPipeline.from_pretrained(
    config.MODEL_ID,
    torch_dtype=torch.float16,
    use_safetensors=True
).to("cuda")


# Use DDIM for a straightforward denoising-step schedule.
pipeline.scheduler = DDIMScheduler.from_config(
    pipeline.scheduler.config
)


# Test 1: Original DeepCache vs. Adaptive DeepCache
# First: Original fixed DeepCache.
fixed_helper = DeepCacheSDHelper(pipe=pipeline)

fixed_helper.set_params(
    cache_interval=5,
    cache_branch_id=0
)

print("Running original DeepCache...", flush=True)

fixed_latent = generate_latent(pipeline, fixed_helper)


# Second: Our adaptive implementation.
controller = RefreshController(
    error_budget=1e6,
    max_cache_age=5,
    use_guard=False
)

estimator = FeatureChangeEstimator(
    calibration_factor=1.0
)

adaptive_helper = AdaptiveDeepCacheHelper(
    pipe=pipeline,
    controller=controller,
    estimator=estimator
)

adaptive_helper.set_params(cache_branch_id=0)

print("Running adaptive DeepCache...", flush=True)

adaptive_latent = generate_latent(pipeline, adaptive_helper)


# Compare both implementations.
difference = torch.abs(fixed_latent - adaptive_latent)

max_difference = difference.max().item()

print("\n--- Integration Results ---")
print("Maximum latent difference:", max_difference)
print("Adaptive refresh steps:", adaptive_helper.refresh_steps)


# Verify the expected refresh schedule.
assert adaptive_helper.refresh_steps == [0, 5, 10, 15]


# Verify that the outputs match.
assert torch.equal(fixed_latent, adaptive_latent)

print("\nAdaptive integration test PASSED!")


# Test 2: Reliability Guard
# Create a controller with the reliability guard enabled.
guard_controller = RefreshController(
    error_budget=1e6,
    max_cache_age=5,
    miss_factor=0.0,
    use_guard=True
)

guard_estimator = FeatureChangeEstimator(
    calibration_factor=1.0
)

guard_helper = AdaptiveDeepCacheHelper(
    pipe=pipeline,
    controller=guard_controller,
    estimator=guard_estimator
)

guard_helper.set_params(cache_branch_id=0)

print("\nTesting reliability guard...", flush=True)

guard_latent = generate_latent(pipeline, guard_helper)

print("Guarded refresh steps:", guard_helper.refresh_steps)


# With a very large error budget, ordinary refreshes should happen only when the cache reaches age 5.
# With miss_factor=0.0, each ordinary refresh after step 0 should activate the guard if feature change is positive.
# The guard forces exactly one additional refresh,then normal adaptive decisions resume.

expected_steps = [0, 5, 6, 11, 12, 17, 18]

assert guard_helper.refresh_steps == expected_steps, (
    "Reliability guard did not follow the expected schedule."
)

print("Reliability guard test PASSED!")


# Test 3: Logging and reproducibility
print("\nTesting logging and reproducibility...", flush=True)


# Verify that we recorded every denoising step.
assert len(guard_helper.step_records) == config.NUM_STEPS


# Check which steps were forced by the reliability guard.
forced_steps = [
    record["step"]
    for record in guard_helper.step_records
    if record["guard_forced"]
]

assert forced_steps == [6, 12, 18]


# Check which steps activated the reliability guard.
activation_steps = [
    record["step"]
    for record in guard_helper.step_records
    if record["guard_activated"]
]

assert activation_steps == [5, 11, 17]


# Save the recorded information to a CSV file.
output_path = Path("results/guard_trace.csv")

with open(output_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=guard_helper.step_records[0].keys()
    )

    writer.writeheader()
    writer.writerows(guard_helper.step_records)

print("Saved controller records to:", output_path)


# Run the same experiment again using the same helper.
repeated_latent = generate_latent(pipeline, guard_helper)


# Verify that the second run produces the same output.
assert torch.equal(guard_latent, repeated_latent)


# Verify that the refresh schedule was reset correctly.
assert guard_helper.refresh_steps == expected_steps


print("Logging and reproducibility test PASSED!")