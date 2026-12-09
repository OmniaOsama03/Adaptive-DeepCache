"""
Note about running the GenEval benchmark on a GPU Node:
    Use --limit 1 and a separate output directory for a pilot, 
    or omit --limit to evaluate all 120 selected prompts.

    Each method gets the same prompt, seed, sampler, steps and guidance scale.
    Images and measurements are saved after every generation so a job can resume.
"""

import argparse
import csv
import json
import os # Interact with the operating system (files, directories, and environment vars)
import random
import subprocess # Runs external programs or terminal commands from Python (sys.exit() terminates the script)
import sys        # Interacts with the Python interpreter and its runtime environment.	
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from DeepCache import DeepCacheSDHelper
from diffusers import DDIMScheduler, StableDiffusionPipeline

from src import config
from src.adaptive_deepcache import AdaptiveDeepCacheHelper
from src.cache_controller import RefreshController
from src.error_estimator import FeatureChangeEstimator


# Experimental settings 
PROMPTS_PATH = Path("data/geneval/geneval_subset_120.jsonl")   # Our selected 120 prompts, including their full evaluation metadata
BUDGETS_PATH = Path("data/error_budgets.json")          

GUIDANCE_SCALES = [5.0, 7.5, 9.0]
FIXED_INTERVALS = [2, 3, 5]
MAX_CACHE_AGE = 5
MISS_FACTOR = 1.5

# CSV Columns
# Note: original_index helps us map our prompt subset to the original benchmark's indices
COLUMNS = [
    "prompt_id", "original_index", "category", "prompt", "guidance_scale",
    "configuration", "seed", "fixed_interval", "error_budget", "use_guard",
    "latency_seconds", "peak_gpu_mb", "cache_tensors_mb", "reference_latent_mb",
    "refresh_count", "refresh_steps_json", "controller_seconds", "guard_activations",
    "nsfw_flagged", "image_path", "step_records_json",
]

# Return an installed package version (this is for the reproducibility manifest)
def package_version(package_name):
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "unknown"

# Load the prompts by matching the selected prompt IDs to GenEval's full metadata
def load_prompts():

    prompts = []

    with open(PROMPTS_PATH, encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            # Read the identifiers we added to the metadata (our own id)
            prompt_id = record["prompt_id"]
            original_index = record["original_index"]

            # Confirm that prompt IDs follow our original ordering.
            expected_id = f"{len(prompts):05d}"

            if prompt_id != expected_id:
                raise ValueError("Unexpected GenEval prompt ID.")

            # Remove our custom fields from the metadata passed to GenEval. Its original metadata remains unchanged.
            # Our custom identifiers are useful for our experiment, but they aren't part of GenEval's original evaluation requirements.
            metadata = record.copy()

            del metadata["prompt_id"]
            del metadata["original_index"]

            prompts.append({
                "prompt_id": prompt_id,
                "original_index": str(original_index),
                "metadata": metadata
            })

    if len(prompts) != 120:
        raise ValueError("Expected exactly 120 GenEval prompts.")

    return prompts

# Define the 10 experimental configurations: no_cache + cache across different 3 caching intervals + adaptive controller and guided adaptive controller across 3 budget values
def build_configurations(budgets):
    
    configurations = [{"name": "no_cache", "kind": "no_cache"}] # Add the no-cache baseline

    for interval in FIXED_INTERVALS: # Add the 3 fixed interval baselinea

        configurations.append({
            "name": f"fixed_{interval}",
            "kind": "fixed",
            "interval": interval,
        })

    for use_guard in (False, True):   # Add both the adaptive controller and gaurded adaptive controller (each with 3 budget values)

        for budget_name in ("low", "medium", "high"):

            prefix = "guarded" if use_guard else "adaptive"

            configurations.append({
                "name": f"{prefix}_{budget_name}",
                "kind": "adaptive",
                "budget": float(budgets[budget_name]),
                "use_guard": use_guard,
            })

    assert len(configurations) == 10
    return configurations

# Where needed, create the caching helper for Stable Diffusion (None means no caching)
def make_helper(pipeline, specification, calibration_factor):

    method = specification["kind"]

    if method == "no_cache": 
        return None

    if method == "fixed":

        helper = DeepCacheSDHelper(pipe=pipeline)

        helper.set_params(
            cache_interval=specification["interval"],
            cache_branch_id=config.CACHE_BRANCH_ID,
        )

        return helper #Return because controller isn't needed for fixed interval configs

    controller = RefreshController(

        error_budget=specification["budget"],
        max_cache_age=MAX_CACHE_AGE,
        miss_factor=MISS_FACTOR,
        use_guard=specification["use_guard"],
    )

    estimator = FeatureChangeEstimator(calibration_factor=calibration_factor)

    # Only the guarded method needs observed feature-change measurements.
    helper = AdaptiveDeepCacheHelper(
        pipe=pipeline,
        controller=controller,
        estimator=estimator,
        record_feature_changes=specification["use_guard"],
    )

    helper.set_params(cache_branch_id=config.CACHE_BRANCH_ID)
    return helper

# Calculate how much GPU memory is occupied by the underlying storage of a collection of tensors (because we need to measure the memory occupied by DeepCache's cached features.)
# Count unique CUDA storage bytes inside tensors, lists and dictionaries (Shared storage is counted once, even if several tensors reference it.)
def cuda_tensor_storage_bytes(value, seen=None):

    # value: the object whose tensor storage we want to measure.
    # seen: A set containing the memory addresses we have already counted.

    if seen is None:
        seen = set()

    if torch.is_tensor(value): # check if the provided object is a tensor
        if not value.is_cuda: # If the tensor is not stored in CUDA memory, we ignore it.
            return 0

        # Retrieve the underlying storage and its address
        storage = value.untyped_storage() # Retrieves the underlying storage containing the tensor's numerical data.
        address = storage.data_ptr()      # Returns the memory address of the beginning of that storage.
        
        if address in seen: # Avoids counting the same memory twice
            return 0

        seen.add(address)

        return storage.nbytes()

    total_bytes = 0

    if isinstance(value, dict): 
        for item in value.values():
            total_bytes += cuda_tensor_storage_bytes(item, seen) # Recursion

    elif isinstance(value, (tuple, list)):
        for item in value:
            total_bytes += cuda_tensor_storage_bytes(item, seen) # Recursion

    return total_bytes

# Runs the full image generation pipeline once and return some performance metrics
def generate_image(pipeline, prompt, guidance_scale, specification, helper):
    
    # A new generator ensures every method starts from the same random seed.
    generator = torch.Generator(device="cuda")
    generator.manual_seed(config.SEED)

    if helper is not None:
        helper.enable()

    try:
        # Time the ENTIRE pipeline (text encoding, U-Net, VAE, safety checker).
        # Note: File saving is excluded from this measurement.
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats() # reset the peak memory statistics before each image generation so that we can measure the maximum GPU memory allocated by PyTorch during that specific generation
        
        start_time = time.perf_counter()

        with torch.inference_mode():
            result = pipeline(
                prompt=prompt,
                generator=generator,
                num_inference_steps=config.NUM_STEPS,
                guidance_scale=guidance_scale,
                height=config.IMAGE_HEIGHT,
                width=config.IMAGE_WIDTH,
                output_type="pil", # return the generated image as a PIL Image object, rather than a NumPy array or latent tensor.
            )

        torch.cuda.synchronize()

        latency_seconds = time.perf_counter() - start_time
        peak_gpu_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) # returns memory usage in bytes so convert to megabytes

        if result.nsfw_content_detected is None:
            raise RuntimeError("The Stable Diffusion safety flags are unavailable.")

        nsfw_flagged = bool(result.nsfw_content_detected[0])

        # Gather refresh decisions and cache memory. 
        # Fixed DeepCache has a known interval; adaptive methods record their actual refresh steps.
        method = specification["kind"]

        if method == "no_cache":
            refresh_steps = list(range(config.NUM_STEPS))
            step_records = []
            cache_mb = 0.0 # Nothing was cached
            reference_latent_mb = 0.0 # Nothing was cached

        elif method == "fixed":
            interval = specification["interval"]
            refresh_steps = list(range(0, config.NUM_STEPS, interval))
            step_records = []
            cache_bytes = cuda_tensor_storage_bytes(helper.cached_output)
            cache_mb = cache_bytes / (1024 ** 2)
            reference_latent_mb = 0.0 # No reference latent stored

        else:
            refresh_steps = list(helper.refresh_steps)
            step_records = list(helper.step_records)
            cache_bytes = cuda_tensor_storage_bytes(helper.cached_output)
            latent_bytes = cuda_tensor_storage_bytes(helper.estimator.last_refresh_latent)
            cache_mb = cache_bytes / (1024 ** 2)
            reference_latent_mb = latent_bytes / (1024 ** 2)

            # Refuse to record an incomplete controller trace.
            if len(step_records) != config.NUM_STEPS:
                raise RuntimeError("Unexpected number of adaptive step records.")
                
            for record in step_records:
                if "decision_seconds" not in record or "update_seconds" not in record:
                    raise RuntimeError(
                        "Add decision_seconds and update_seconds timing to "
                        "AdaptiveDeepCacheHelper first."
                    )

        # Controller overhead comes from timing fields recorded at each step.
        # These are wall-clock times and may include CUDA synchronization.
        step_times = []
        guard_activations = 0

        for record in step_records:
            step_time = record.get("decision_seconds", 0.0) + record.get(
                "update_seconds", 0.0
            )
            step_times.append(step_time)
            if record.get("guard_activated"):
                guard_activations += 1

        controller_seconds = sum(step_times)

        measurements = {
            "latency_seconds": latency_seconds,
            "peak_gpu_mb": peak_gpu_mb,
            "cache_tensors_mb": cache_mb,
            "reference_latent_mb": reference_latent_mb,
            "refresh_count": len(refresh_steps),
            "refresh_steps_json": json.dumps(refresh_steps),
            "controller_seconds": controller_seconds,
            "guard_activations": guard_activations,
            "nsfw_flagged": nsfw_flagged,
            "step_records_json": json.dumps(step_records),
        }

        return result.images[0], measurements

    finally:
        # Restore the normal pipeline even when something goes wrong.
        if helper is not None:
            helper.disable()

# creates a record of the experimental setup so that we know exactly which software, hardware, model version and configurations were used to produce our results.
def make_manifest(configurations, calibration_factor):
    
    try:
        # Retrieve the Git commit
        # executes the following terminal command from Python: git rev-parse HEAD 
        # record which committed version of our code we are using.
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,  # return output as strings rather than bytes
            stderr=subprocess.DEVNULL, # suppresses error messages from the command.
        ).strip()

    except (subprocess.CalledProcessError, FileNotFoundError): # Handles situations where the command fails or Git is unavailable.
        git_commit = "unknown"

    model_cache_id = "models--" + config.MODEL_ID.replace("/", "--")
    cache_folder = Path(os.environ.get("HF_HOME", ".hf-cache"))
    model_ref = cache_folder / "hub" / model_cache_id / "refs" / "main"
    model_revision = model_ref.read_text().strip() if model_ref.exists() else "unknown"

    # Keep these keys and their values identical to the original manifest.
    return {
        "model_id": config.MODEL_ID,
        "model_revision": model_revision,
        "git_commit": git_commit,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "diffusers_version": package_version("diffusers"),
        "deepcache_version": package_version("DeepCache"),
        "gpu": torch.cuda.get_device_name(0),
        "scheduler": "DDIMScheduler",
        "steps": config.NUM_STEPS,
        "resolution": [config.IMAGE_HEIGHT, config.IMAGE_WIDTH],
        "seed": config.SEED,
        "guidance_scales": GUIDANCE_SCALES,
        "cache_branch_id": config.CACHE_BRANCH_ID,
        "max_cache_age": MAX_CACHE_AGE,
        "miss_factor": MISS_FACTOR,
        "calibration_factor": calibration_factor,
        "configurations": configurations,
        "prompts_file": str(PROMPTS_PATH),
        "prompt_count": 120,
    }

# Save the run settings, or check that an existing run matches them.
def prepare_output_directory(output_root, manifest):
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "run_manifest.json"

    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as file:
            previous_manifest = json.load(file)
        if previous_manifest != manifest:
            raise RuntimeError(
                "Experiment settings changed. Use a new output directory, "
                "rather than mixing results from different setups."
            )
    else:
        with open(manifest_path, "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
            file.write("\n")

# Find completed images so rerunning the job will skip them.
def load_completed_rows(csv_path):
    completed = set()
    if not csv_path.exists():
        return completed

    with open(csv_path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            key = (row["prompt_id"], row["guidance_scale"], row["configuration"])
            if key in completed:
                raise RuntimeError(f"Duplicate benchmark result: {key}")
            if not Path(row["image_path"]).is_file():
                raise RuntimeError(f"Missing image for a saved result: {row['image_path']}")
            completed.add(key)

    return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=120,
        help="How many selected prompts to run (default: all 120).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/geneval/main"),
    )
    arguments = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Use a GPU SLURM allocation.")
    if not 1 <= arguments.limit <= 120:
        raise ValueError("--limit must be between 1 and 120.")

    prompts = load_prompts()
    with open(BUDGETS_PATH, encoding="utf-8") as file:
        calibration = json.load(file)
    calibration_factor = float(calibration["calibration_factor"])
    configurations = build_configurations(calibration["budgets"])

    # Load Stable Diffusion only once; helpers share the same pipeline.
    pipeline = StableDiffusionPipeline.from_pretrained(
        config.MODEL_ID,
        torch_dtype=torch.float16,
        use_safetensors=True,
    ).to("cuda")
    pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    pipeline.set_progress_bar_config(disable=True)

    manifest = make_manifest(configurations, calibration_factor)
    prepare_output_directory(arguments.output_dir, manifest)

    helpers = {}
    for specification in configurations:
        name = specification["name"]
        helpers[name] = make_helper(pipeline, specification, calibration_factor)

    csv_path = arguments.output_dir / "measurements.csv"
    completed = load_completed_rows(csv_path)

    # These warm-ups are not included in the measurement CSV.
    print("Warming up the no-cache, fixed, adaptive, and guarded paths...", flush=True)
    for method_name in ("no_cache", "fixed_2", "adaptive_medium", "guarded_medium"):
        specification = next(
            item for item in configurations if item["name"] == method_name
        )
        generate_image(
            pipeline,
            config.PROMPT,
            config.GUIDANCE_SCALE,
            specification,
            helpers[method_name],
        )

    new_images = 0
    skipped_images = 0

    with open(csv_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        if file.tell() == 0:
            writer.writeheader()
            file.flush()

        for scale_index, guidance_scale in enumerate(GUIDANCE_SCALES):
            guidance_text = str(guidance_scale)

            for prompt in prompts[:arguments.limit]:
                metadata = prompt["metadata"]
                prompt_id = prompt["prompt_id"]

                # Randomize method order, but reproducibly. Image seeds stay 42.
                ordered_methods = configurations.copy()
                shuffle_seed = 42 + scale_index * 10000 + int(prompt_id)
                random.Random(shuffle_seed).shuffle(ordered_methods)

                for specification in ordered_methods:
                    method_name = specification["name"]
                    key = (prompt_id, guidance_text, method_name)
                    if key in completed:
                        skipped_images += 1
                        continue

                    # GenEval expects metadata.jsonl beside a samples folder.
                    prompt_folder = (
                        arguments.output_dir / "images" / method_name
                        / f"cfg_{guidance_text}" / prompt_id
                    )
                    samples_folder = prompt_folder / "samples"
                    samples_folder.mkdir(parents=True, exist_ok=True)
                    metadata_path = prompt_folder / "metadata.jsonl"
                    image_path = samples_folder / "0000.png"

                    image, measurements = generate_image(
                        pipeline,
                        metadata["prompt"],
                        guidance_scale,
                        specification,
                        helpers[method_name],
                    )

                    # Save files AFTER the timed generation. Rename only when
                    # the PNG is completely written to disk.
                    with open(metadata_path, "w", encoding="utf-8") as metadata_file:
                        json.dump(metadata, metadata_file)
                        metadata_file.write("\n")

                    temporary_image = samples_folder / "0000.temp.png"
                    image.save(temporary_image)
                    temporary_image.replace(image_path)

                    row = {
                        "prompt_id": prompt_id,
                        "original_index": prompt["original_index"],
                        "category": metadata["tag"],
                        "prompt": metadata["prompt"],
                        "guidance_scale": guidance_text,
                        "configuration": method_name,
                        "seed": config.SEED,
                        "fixed_interval": specification.get("interval", ""),
                        "error_budget": specification.get("budget", ""),
                        "use_guard": specification.get("use_guard", False),
                        "image_path": str(image_path),
                    }
                    row.update(measurements)
                    writer.writerow(row)
                    file.flush()  # Preserve progress if SLURM interrupts the job.
                    completed.add(key)
                    new_images += 1

                print(
                    f"CFG {guidance_text}: prompt {int(prompt_id) + 1}/{arguments.limit} done",
                    flush=True,
                )

    print(f"Finished. New images: {new_images}; previously completed: {skipped_images}.")
    print(f"Measurements: {csv_path}")


if __name__ == "__main__":
    main()
