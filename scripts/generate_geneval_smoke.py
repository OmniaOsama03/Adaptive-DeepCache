import json
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler

from src import config


# Input and output paths.
METADATA_PATH = Path("data/geneval/geneval_subset_120.jsonl")
OUTPUT_DIR = Path("results/geneval_smoke/00000")
SAMPLES_DIR = OUTPUT_DIR / "samples"


# Select one GenEval prompt
selected_metadata = None

with open(METADATA_PATH, "r", encoding="utf-8") as file:

    for line in file:

        metadata = json.loads(line)

        # Choose a prompt that requires color evaluation.
        if metadata["tag"] == "colors":

            selected_metadata = metadata
            break


# Verify that we found a suitable prompt.
if selected_metadata is None:
    raise ValueError("No color prompt found in the GenEval subset.")


prompt = selected_metadata["prompt"]

print("Selected prompt:", prompt, flush=True)


# Prepare GenEval's directory structure
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


# Save the complete evaluation metadata.
with open(OUTPUT_DIR / "metadata.jsonl", "w", encoding="utf-8") as file:

    json.dump(selected_metadata, file)
    file.write("\n")


# Load Stable Diffusion
pipeline = StableDiffusionPipeline.from_pretrained(
    config.MODEL_ID,
    torch_dtype=torch.float16,
    use_safetensors=True
).to("cuda")


# Use the same scheduler as our experiments.
pipeline.scheduler = DDIMScheduler.from_config(
    pipeline.scheduler.config
)


# Generate one image
generator = torch.Generator(device="cuda")
generator.manual_seed(config.SEED)


print("Generating image...", flush=True)

with torch.inference_mode():

    result = pipeline(
        prompt=prompt,
        generator=generator,
        num_inference_steps=config.NUM_STEPS,
        guidance_scale=config.GUIDANCE_SCALE,
        height=config.IMAGE_HEIGHT,
        width=config.IMAGE_WIDTH,
        output_type="pil" # PIL Image objects. Python Imaging Library, a library used for opening, manipulating, and saving images in Python (Maintained successor: Pillow)
    )


# Check whether the image was safety-filtered.
nsfw_flags = result.nsfw_content_detected

if nsfw_flags is None:
    raise RuntimeError("Safety checker flags are unavailable.")

if nsfw_flags[0]:
    raise RuntimeError("Smoke-test image was safety-filtered.")


# Save the generated image.
image_path = SAMPLES_DIR / "0000.png"

result.images[0].save(image_path)

print("Generated image saved to:", image_path, flush=True)