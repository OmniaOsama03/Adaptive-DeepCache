from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline


# Model and generation settings
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

PROMPT = "A red bicycle parked beside a green tree."

SEED = 42
NUM_STEPS = 20
GUIDANCE_SCALE = 7.5


# Check that a GPU is available.
if not torch.cuda.is_available():
    raise RuntimeError("No GPU available. Run this program through SLURM.")

print("GPU:", torch.cuda.get_device_name(0))


# Load the pretrained Stable Diffusion pipeline.
pipeline = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    use_safetensors=True
)

# Move the model to the GPU (model's weights and biases --> VRAM)
pipeline = pipeline.to("cuda")

print("Scheduler:", type(pipeline.scheduler).__name__) # print name of class


# Create a reproducible random generator.
generator = torch.Generator(device="cuda") # RNG on an NVIDIA GPU (for the initial random noise)
generator.manual_seed(SEED)


# Generate an image without feature caching.
result = pipeline(
    prompt=PROMPT,
    generator=generator,
    num_inference_steps=NUM_STEPS,
    guidance_scale=GUIDANCE_SCALE,
    height=512,
    width=512
)

image = result.images[0]


# Save the generated image.
output_dir = Path("results")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "baseline_test.png"

image.save(output_path)

print("Image saved to:", output_path)