# This code is meant to ensure that enabling and disabling the DeepCache feature works- compares the produced latents.

import torch

from diffusers import StableDiffusionPipeline
from DeepCache import DeepCacheSDHelper

from src import config

# Generate the final latent using our configured settings.
def generate_latents(pipeline):
    # Create a new generator with the same seed for every run.
    generator = torch.Generator(device="cuda")
    generator.manual_seed(config.SEED)

    # Run inference without tracking gradients. 
    # disables gradient tracking and some related overhead since we're not training, making it appropriate for inference.
    with torch.inference_mode():
        result = pipeline(
            prompt=config.PROMPT,
            generator=generator,
            num_inference_steps=config.NUM_STEPS,
            guidance_scale=config.GUIDANCE_SCALE,
            height=config.IMAGE_HEIGHT,
            width=config.IMAGE_WIDTH,
            output_type="latent" # We're requesting the latent this time!
        )

    # Return an independent copy of the final latent tensor.
    # .clone() Creates an independent copy of the tensor.
    return result.images.clone()


# Check that the GPU is available.
if not torch.cuda.is_available():
    raise RuntimeError("No GPU available.")


# Load the pretrained Stable Diffusion pipeline.
pipeline = StableDiffusionPipeline.from_pretrained(
    config.MODEL_ID,
    torch_dtype=torch.float16,
    use_safetensors=True
)

pipeline = pipeline.to("cuda")


# Run A: Generate the reference output without caching.
print("Running original inference...")

reference = generate_latents(pipeline)


# Create and configure the DeepCache helper.
helper = DeepCacheSDHelper(pipe=pipeline)

helper.set_params(
    cache_interval=config.CACHE_INTERVAL,
    cache_branch_id=config.CACHE_BRANCH_ID
)


# Run B: Generate an output with caching enabled.
print("Running fixed DeepCache inference...")

helper.enable()

try:
    cached = generate_latents(pipeline)

finally:
    helper.disable()


# Run C: Generate another output after disabling caching.
print("Running restored inference...")

restored = generate_latents(pipeline)


# Compare the original and restored outputs.
restored_diff = torch.abs(reference - restored)

max_restored_diff = restored_diff.max().item() # finds the largest element-wise difference and converts it into a regular Python number (from ternsor/array).

is_equivalent = torch.allclose( # checking whether every corresponding pair of tensor elements satisfies the specified numerical tolerances.
    reference,
    restored,
    atol=1e-3, # absolute tolerance
    rtol=1e-3  # relative tolerance
)


# Compare the original and cached outputs.
cached_diff = torch.abs(reference - cached)

max_cached_diff = cached_diff.max().item()


# Display the results.
print("\n--- Correctness Results ---")

print("Original vs. Restored:")
print("Maximum difference:", max_restored_diff)
print("Numerically equivalent:", is_equivalent)

print("\nOriginal vs. Cached:")
print("Maximum difference:", max_cached_diff)


# Fail the test if ordinary inference was not restored.
assert is_equivalent, "No-cache equivalence test failed!"

print("\nNo-cache equivalence test PASSED!")