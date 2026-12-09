"""Check a completed Stage 6 benchmark without using a GPU.

This script verifies files and measurement consistency. It does not compute
GenEval accuracy or exclude NSFW images from quality comparisons; Stage 6.4
does those tasks using the saved safety flags.
"""

import argparse
import csv
import json
from pathlib import Path


# The exact ten methods and three guidance settings from our experiment.
EXPECTED_METHODS = {
    "no_cache",
    "fixed_2", "fixed_3", "fixed_5",
    "adaptive_low", "adaptive_medium", "adaptive_high",
    "guarded_low", "guarded_medium", "guarded_high",
}
GUIDANCE_SCALES = {"5.0", "7.5", "9.0"}
NUM_STEPS = 20


def check_result(row):
    """Check one generation's saved image and measurement fields."""
    image_path = Path(row["image_path"])
    metadata_path = image_path.parent.parent / "metadata.jsonl"

    assert image_path.is_file(), f"Missing image: {image_path}"
    assert metadata_path.is_file(), f"Missing metadata: {metadata_path}"

    refresh_count = int(row["refresh_count"])
    assert 0 < refresh_count <= NUM_STEPS
    assert float(row["latency_seconds"]) > 0
    assert float(row["peak_gpu_mb"]) > 0

    refresh_steps = json.loads(row["refresh_steps_json"])
    assert len(refresh_steps) == refresh_count
    assert refresh_steps[0] == 0

    method_name = row["configuration"]
    if method_name == "no_cache":
        assert refresh_count == NUM_STEPS

    elif method_name.startswith("fixed_"):
        interval = int(row["fixed_interval"])
        expected_steps = list(range(0, NUM_STEPS, interval))
        assert refresh_steps == expected_steps

    else:
        # Adaptive and guarded methods record one trace entry per step.
        step_records = json.loads(row["step_records_json"])
        assert len(step_records) == NUM_STEPS
        assert float(row["controller_seconds"]) >= 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/geneval/pilot")
    )
    parser.add_argument("--expected-prompts", type=int, default=1)
    arguments = parser.parse_args()

    csv_path = arguments.output_dir / "measurements.csv"
    with open(csv_path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    expected_rows = arguments.expected_prompts * 3 * 10
    if len(rows) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} rows, got {len(rows)}.")

    # Check which methods exist for each (prompt, guidance) pair.
    # Unlike the old count-only check, this also catches duplicate methods.
    methods_by_group = {}
    for row in rows:
        assert row["guidance_scale"] in GUIDANCE_SCALES
        assert row["configuration"] in EXPECTED_METHODS

        group = (row["prompt_id"], row["guidance_scale"])
        if group not in methods_by_group:
            methods_by_group[group] = set()

        assert row["configuration"] not in methods_by_group[group], (
            f"Duplicate method for {group}: {row['configuration']}"
        )
        methods_by_group[group].add(row["configuration"])
        check_result(row)

    # Every selected prompt must have all three scales and all ten methods.
    prompt_ids = {row["prompt_id"] for row in rows}
    assert len(prompt_ids) == arguments.expected_prompts
    for prompt_id in prompt_ids:
        for guidance_scale in GUIDANCE_SCALES:
            group = (prompt_id, guidance_scale)
            assert methods_by_group.get(group) == EXPECTED_METHODS, (
                f"Missing or unexpected methods for {group}"
            )

    safety_flagged = 0
    for row in rows:
        if row["nsfw_flagged"] == "True":
            safety_flagged += 1

    print(f"PASS: {len(rows)} results; each prompt/CFG has 10 methods.")
    print("Images, metadata, timings, refresh schedules and traces found.")
    print("Safety flagged images:", safety_flagged)


if __name__ == "__main__":
    main()
