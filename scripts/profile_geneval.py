import csv
import json
from pathlib import Path
from statistics import mean

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from torch.profiler import ProfilerActivity, profile

from src import config

# Reuse our existing benchmark functions so that we don't need to write them again
from scripts.run_geneval_benchmark import (
    BUDGETS_PATH,
    build_configurations,
    generate_image,
    load_prompts,
    make_helper,
)

# Experiment settings
OUTPUT_DIR = Path("results/geneval/main/profiling")

METHODS = [
    "no_cache",
    "fixed_3",
    "adaptive_medium",
    "guarded_medium",
]

GUIDANCE_SCALE = 7.5
NUMBER_OF_PROMPTS = 3 # per config


#  Select three prompts, one from each of three GenEval categories
def choose_prompts():

    selected = []
    categories = set()

    for item in load_prompts():

        category = item["metadata"]["tag"]

        # Avoid selecting multiple prompts from the same category.
        if category not in categories:
            selected.append(item)
            categories.add(category)

        if len(selected) == NUMBER_OF_PROMPTS:
            break

    if len(selected) != NUMBER_OF_PROMPTS:
        raise ValueError("Could not find three different GenEval categories.")

    return selected


# Helper for saving CSV files. Saves a list of dictionaries as a CSV file
def write_csv(path, rows):

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

# Main profiling experiment
def main():

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")

    # Load the same calibration used in our benchmark.
    with open(BUDGETS_PATH, encoding="utf-8") as file:
        calibration = json.load(file)

    k = float(calibration["calibration_factor"])

    configurations = build_configurations(calibration["budgets"])
    prompts = choose_prompts()

    # Load the same Stable Diffusion model and scheduler.
    pipeline = StableDiffusionPipeline.from_pretrained(
        config.MODEL_ID,
        torch_dtype=torch.float16,
        use_safetensors=True
    ).to("cuda")

    pipeline.scheduler = DDIMScheduler.from_config(
        pipeline.scheduler.config
    )

    pipeline.set_progress_bar_config(disable=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Store the measurements and summaries.
    run_rows = []
    summary_rows = []
    top_operator_rows = []

    # Profile each caching configuration
    for name in METHODS:

        # Find the corresponding configuration.
        for item in configurations:
            if item["name"] == name:
                specification = item
                break
        else:
            raise StopIteration("Configuration not found.")

        helper = make_helper(pipeline, specification, k)

        # Warm up the method before profiling.
        # Warm-up results are not recorded.
        first_prompt = prompts[0]["metadata"]["prompt"]

        generate_image(
            pipeline,
            first_prompt,
            GUIDANCE_SCALE,
            specification,
            helper
        )

        method_runs = []

        # Accumulate GPU operation times across the three prompts.
        # Times are stored in microseconds.
        operator_totals = {}


        # Profile the three selected prompts
        for item in prompts:

            prompt_id = item["prompt_id"]
            metadata = item["metadata"]

            print(
                f"Profiling {name}, prompt {prompt_id} "
                f"({metadata['tag']})",
                flush=True
            )

            # Record CPU and GPU operations during generation.
            with profile(
                activities=[ # The things we monitor
                    ProfilerActivity.CPU,
                    ProfilerActivity.CUDA
                ],
                record_shapes=False,
                profile_memory=True

            ) as recorded:
                # This function uses the same seed and inference settings as our original benchmark.
                _, measurements = generate_image(
                    pipeline,
                    metadata["prompt"],
                    GUIDANCE_SCALE,
                    specification,
                    helper
                )

                torch.cuda.synchronize() # forces the CPU to wait until the submitted GPU work has completed.


            # Save the detailed profiling trace
            filename = f"{name}_prompt_{prompt_id}"

            trace_path = OUTPUT_DIR / f"{filename}_trace.json"

            recorded.export_chrome_trace(str(trace_path))

            # Group profiler events by operation name.
            events = recorded.key_averages()

            # Save a readable table of the most expensive operations.
            table = events.table(
                sort_by="self_cuda_time_total",
                row_limit=20
            )

            table_path = OUTPUT_DIR / f"{filename}_operators.txt"

            table_path.write_text(
                table + "\n",
                encoding="utf-8"
            )


            # Collect GPU operation statistics

            # Self CUDA time measures time spent executing GPU
            # operations, excluding time attributed to nested operations.
            # It is not the same as end-to-end generation latency.
            cuda_us = 0 # in micro

            for event in events:
                cuda_us += event.self_cuda_time_total


            if cuda_us <= 0:
                raise RuntimeError(
                    "No CUDA operations were captured by the profiler."
                )

            # Accumulate operation times across the three prompts (averaging comes later).
            for event in events:

                if event.self_cuda_time_total > 0:

                    operation = event.key

                    operator_totals[operation] = (
                        operator_totals.get(operation, 0.0)
                        + event.self_cuda_time_total
                    )


            # Record this generation's measurements
            row = {
                "configuration": name,
                "prompt_id": prompt_id,
                "category": metadata["tag"],
                "guidance_scale": GUIDANCE_SCALE,
                "profiled_latency_s": measurements["latency_seconds"],
                "self_cuda_time_ms": cuda_us / 1000, 
                "peak_gpu_mb": measurements["peak_gpu_mb"],
                "refresh_count": measurements["refresh_count"],
                "controller_seconds": measurements["controller_seconds"],
            }

            run_rows.append(row)
            method_runs.append(row)



        # Summarize this configuration
        # Calculate averages across its three prompts.
        latencies = []
        cuda_times = []
        peak_memories = []
        refresh_counts = []
        controller_times = []

        for row in method_runs:
            latencies.append(row["profiled_latency_s"])
            cuda_times.append(row["self_cuda_time_ms"])
            peak_memories.append(row["peak_gpu_mb"])
            refresh_counts.append(row["refresh_count"])
            controller_times.append(row["controller_seconds"])

        # Calculate and store the average measurements across the three prompts.
        summary_rows.append({
            "configuration": name,
            "number_of_prompts": len(method_runs),
            "mean_profiled_latency_s": mean(latencies),
            "mean_self_cuda_time_ms": mean(cuda_times),
            "mean_peak_gpu_mb": mean(peak_memories),
            "mean_refresh_count": mean(refresh_counts),
            "mean_controller_seconds": mean(controller_times),
        })


        # Identify the most expensive GPU operations
        total_us = sum(operator_totals.values()) # total cumulative self CUDA time of all recorded operations across all three image generations, in microseconds.

        # Sort operations from most to least GPU time.
        sorted_operators = sorted(
            operator_totals.items(),
            key=lambda pair: pair[1],
            reverse=True
        )

        # Keep the top 10 operations.
        for operation, time_us in sorted_operators[:10]:

            top_operator_rows.append({
                "configuration": name,
                "operation": operation,

                # Average time per generated image.
                "mean_self_cuda_time_ms": (
                    time_us / 1000 / len(method_runs)
                ),

                # Percentage of the method's total recorded
                # self CUDA operation time.
                "percent_of_self_cuda_time": (
                    100 * time_us / total_us
                ),
            })


    # Save the final summaries
    write_csv(
        OUTPUT_DIR / "profiling_runs.csv",
        run_rows
    )

    write_csv(
        OUTPUT_DIR / "profiling_summary.csv",
        summary_rows
    )

    write_csv(
        OUTPUT_DIR / "profiling_top_operators.csv",
        top_operator_rows
    )

    # Print a short summary to the SLURM output
    print("\nProfiling summary (three prompts per method):")

    for row in summary_rows:

        print(
            f"{row['configuration']}: "
            f"GPU operations {row['mean_self_cuda_time_ms']:.1f} ms, "
            f"peak GPU memory {row['mean_peak_gpu_mb']:.0f} MB, "
            f"refreshes {row['mean_refresh_count']:.1f}"
        )

    print(f"\nSaved traces and summaries in {OUTPUT_DIR}")

    print("Profiling complete!")


if __name__ == "__main__":
    main()