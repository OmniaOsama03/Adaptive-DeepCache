from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

import config

# Check that a GPU is available.
if not torch.cuda.is_available():
    raise RuntimeError("No GPU available. Run this program through SLURM.")

print("GPU:", torch.cuda.get_device_name(0))

# Load the pretrained Stable Diffusion pipeline.
pipeline = StableDiffusionPipeline.from_pretrained(
    config.MODEL_ID,
    torch_dtype=torch.float16,
    use_safetensors=True
)

# Move the model to the GPU (model's weights and biases --> VRAM)
pipeline = pipeline.to("cuda")

print("Scheduler:", type(pipeline.scheduler).__name__) # print name of class

# If requested, enable fixed-interval caching
if config.USE_CACHE:
    from DeepCache import DeepCacheSDHelper

    helper = DeepCacheSDHelper(pipe=pipeline) # we're passing the pipeline we already loaded. We're not creating another Stable Diffusion Pipeline.

    helper.set_params(
        cache_interval=config.CACHE_INTERVAL,
        cache_branch_id=config.CACHE_BRANCH_ID
    )

    helper.enable() # the helper modifies the relevant execution behavior of the pipeline to support feature caching.
    print("DeepCache enabled.")

else:
    print("DeepCache disabled.")


# Create a reproducible random generator.
generator = torch.Generator(device="cuda") # RNG on an NVIDIA GPU (for the initial random noise)
generator.manual_seed(config.SEED)

# Generate an image without feature caching.
result = pipeline(
    prompt=config.PROMPT,
    generator=generator,
    num_inference_steps=config.NUM_STEPS,
    guidance_scale=config.GUIDANCE_SCALE,
    height=config.IMAGE_HEIGHT,
    width=config.IMAGE_WIDTH
)

# Restore ordinary inference behavior after generation.
if config.USE_CACHE:
    helper.disable()

# Access the generated image    
image = result.images[0]


# Save the generated image.
output_dir = Path("results")
output_dir.mkdir(parents=True, exist_ok=True)

# Select the output filename based on the caching mode.
if config.USE_CACHE:
    output_name = config.CACHE_OUTPUT_NAME

else:
    output_name = config.OUTPUT_NAME

output_path = output_dir / output_name


image.save(output_path)
print("Image saved to:", output_path)