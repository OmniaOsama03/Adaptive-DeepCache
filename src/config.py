# Pretrained model
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# Image generation settings
PROMPT = "A red bicycle parked beside a green tree."

SEED = 42

NUM_STEPS = 20

GUIDANCE_SCALE = 7.5

IMAGE_HEIGHT = 512
IMAGE_WIDTH = 512

# Output filename
OUTPUT_NAME = "baseline_test.png"
CACHE_OUTPUT_NAME = "fixed_cache_test.png" # For the DeepCache baseline

# DeepCache settings
USE_CACHE = True

CACHE_INTERVAL = 3
CACHE_BRANCH_ID = 0