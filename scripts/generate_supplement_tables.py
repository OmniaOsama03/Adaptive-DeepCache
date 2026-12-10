from pathlib import Path

import pandas as pd


RESULTS_DIR = Path("results/geneval/main")
OUTPUT_DIR = Path("figures/supplement_tables")

METHODS = [
    "no_cache",
    "fixed_2", "fixed_3", "fixed_5",
    "adaptive_low", "adaptive_medium", "adaptive_high",
    "guarded_low", "guarded_medium", "guarded_high",
]

BUDGETS = ["low", "medium", "high"]

# Write one reproducible table, including its column headings.
def save_table(table, filename):
    path = OUTPUT_DIR / filename
    table.to_csv(path, index=False, float_format="%.8f")
    print(f"Saved: {path}", flush=True)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load performance and quality separately: quality CSV has no latency columns.
    measurements = pd.read_csv(RESULTS_DIR / "measurements.csv")
    quality = pd.read_csv(RESULTS_DIR / "quality_results.csv")
    observations = pd.read_csv(
        RESULTS_DIR / "estimator_ablation_observations.csv"
    )

    # Each of the ten methods produced 360 images. Excluding every method
    # in a safety-flagged group leaves 327 quality comparisons per method.
    assert len(measurements) == 3600, "Unexpected benchmark row count."
    assert len(quality) == 3600, "Unexpected quality row count."
    clean = quality.loc[~quality["group_excluded"]]
    assert len(clean) == 3270, "Unexpected number of clean quality rows."

    # S1: All configurations (performance uses all generations).
    performance = measurements.groupby("configuration").agg(
        latency_s=("latency_seconds", "mean"),
        refreshes=("refresh_count", "mean"),
        peak_gpu_mib=("peak_gpu_mb", "mean"),
        controller_s=("controller_seconds", "mean"),
        latency_sd_s=("latency_seconds", "std"),
        guard_activations=("guard_activations", "mean"),
    )
    performance["latency_p95_s"] = measurements.groupby(
        "configuration"
    )["latency_seconds"].quantile(0.95)

    image_quality = clean.groupby("configuration").agg(
        geneval_accuracy=("geneval_correct_clean", "mean"),
        paired_rgb_mae=("pixel_mae", "mean"),
    )

    main_results = performance.join(image_quality).loc[METHODS].copy()
    baseline_s = main_results.loc["no_cache", "latency_s"]
    main_results["speedup"] = baseline_s / main_results["latency_s"]
    main_results["geneval_accuracy_pct"] = (
        100 * main_results["geneval_accuracy"]
    )
    save_table(main_results.reset_index(), "S1_all_methods.csv")

    # S2: Guidance-scale results. Latency and refresh counts belong to
    # measurements.csv, whereas GenEval accuracy belongs to quality_results.csv.
    by_cfg = measurements.groupby(["configuration", "guidance_scale"]).agg(
        latency_s=("latency_seconds", "mean"),
        refreshes=("refresh_count", "mean"),
    )
    clean_cfg = clean.groupby(["configuration", "guidance_scale"])
    by_cfg["geneval_accuracy_pct"] = (
        100 * clean_cfg["geneval_correct_clean"].mean()
    )
    by_cfg["matched_groups"] = clean_cfg.size()
    by_cfg = by_cfg.reset_index()
    by_cfg["configuration"] = pd.Categorical(
        by_cfg["configuration"], categories=METHODS, ordered=True
    )
    by_cfg = by_cfg.sort_values(["configuration", "guidance_scale"])
    save_table(by_cfg, "S2_by_cfg.csv")

    # S3: Category-level accuracy and sample sizes for all ten methods.
    categories = clean.groupby(["category", "configuration"]).agg(
        accuracy=("geneval_correct_clean", "mean"),
        matched_groups=("geneval_correct_clean", "size"),
    ).reset_index()
    categories["accuracy_pct"] = 100 * categories["accuracy"]
    save_table(categories, "S3_by_category.csv")

    # S4: Keep all groups and treat individually safety-flagged images
    # as incorrect. Compare with the primary matched-clean convention.
    safety = quality.groupby("configuration").agg(
        safety_flags=("nsfw_flagged", "sum"),
        flagged_as_failure=("geneval_correct_flagged_as_failure", "mean"),
    )
    safety["matched_clean_accuracy_pct"] = main_results["geneval_accuracy_pct"]
    safety["flagged_as_failure_pct"] = 100 * safety["flagged_as_failure"]
    save_table(safety.loc[METHODS].reset_index(), "S4_safety_sensitivity.csv")

    # S5: Guarded minus unguarded for each identical error budget.
    guard_rows = []
    for budget in BUDGETS:
        unguarded = main_results.loc[f"adaptive_{budget}"]
        guarded = main_results.loc[f"guarded_{budget}"]
        guard_rows.append({
            "budget": budget,
            "delta_latency_ms": 1000 * (guarded.latency_s - unguarded.latency_s),
            "delta_refreshes": guarded.refreshes - unguarded.refreshes,
            "delta_rgb_mae": guarded.paired_rgb_mae - unguarded.paired_rgb_mae,
            "delta_accuracy_pp": (
                guarded.geneval_accuracy_pct - unguarded.geneval_accuracy_pct
            ),
            "guard_activations_per_image": guarded.guard_activations,
        })
    save_table(pd.DataFrame(guard_rows), "S5_guard_ablation.csv")

    # S6: Compare estimator predictions at observed guarded refreshes only.
    estimator_rows = []
    for method in ["guarded_low", "guarded_medium", "guarded_high", "all"]:
        if method == "all":
            selected = observations
        else:
            selected = observations.loc[
                observations["configuration"] == method
            ]
        estimator_rows.append({
            "method": method,
            "observed_refresh_steps": len(selected),
            "calibrated_mae": selected["calibrated_abs_error"].mean(),
            "uncalibrated_mae": selected["uncalibrated_abs_error"].mean(),
            "calibrated_severe_underestimate_pct": (
                100 * selected["calibrated_underestimate"].mean()
            ),
            "uncalibrated_severe_underestimate_pct": (
                100 * selected["uncalibrated_underestimate"].mean()
            ),
        })
    save_table(pd.DataFrame(estimator_rows), "S6_estimator_ablation.csv")

    # S7: Latency variability and recorded controller intervals.
    # The ms columns correspond directly to the units in supplementary Table S7.
    variability = main_results[[
        "latency_sd_s", "latency_p95_s", "controller_s", "refreshes"
    ]].copy()
    variability["latency_sd_ms"] = 1000 * variability["latency_sd_s"]
    variability["controller_ms"] = 1000 * variability["controller_s"]
    save_table(variability.reset_index(), "S7_latency_variability.csv")

    # S8: Representative profiler measurements (three prompts per method).
    profiling = pd.read_csv(RESULTS_DIR / "profiling/profiling_summary.csv")
    operators = pd.read_csv(RESULTS_DIR / "profiling/profiling_top_operators.csv")
    convolutions = operators.loc[
        operators["operation"] == "aten::cudnn_convolution",
        ["configuration", "mean_self_cuda_time_ms"],
    ].rename(columns={
        "mean_self_cuda_time_ms": "convolution_self_cuda_ms"
    })
    profiling = profiling.merge(
        convolutions, on="configuration", how="left", validate="one_to_one"
    )
    assert profiling["convolution_self_cuda_ms"].notna().all()
    save_table(profiling, "S8_profiling.csv")

    print("All eight supplementary tables generated successfully.", flush=True)


if __name__ == "__main__":
    main()
