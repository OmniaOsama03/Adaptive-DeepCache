from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening a window.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Paths and visual settings
RESULTS = Path("results/geneval/main")
OUTPUT = Path("figures")

OUTPUT.mkdir(parents=True, exist_ok=True)

# Different shades & marker shapes distinguish caching families.
METHODS = {
    "no_cache": ("No cache", "#334155", "*"),

    "fixed_2": ("Fixed 2", "#13A1A2", "s"),
    "fixed_3": ("Fixed 3", "#087E83", "s"),
    "fixed_5": ("Fixed 5", "#07585C", "s"),

    "adaptive_low": ("Adaptive low", "#E8A765", "o"),
    "adaptive_medium": ("Adaptive medium", "#D97732", "o"),
    "adaptive_high": ("Adaptive high", "#AA531E", "o"),

    "guarded_low": ("Guarded low", "#B49AD7", "^"),
    "guarded_medium": ("Guarded medium", "#8661B4", "^"),
    "guarded_high": ("Guarded high", "#573888", "^"),
}

INK = "#243348"
GRID = "#E2E8F0"


# Common figure formatting (Apply the same formatting to all figures.)
def new_chart(title):
    figure, axis = plt.subplots(
        figsize=(10.5, 6),
        facecolor="white"
    )

    # Leave room on the right for the legend.
    figure.subplots_adjust(
        left=0.11,
        right=0.74,
        top=0.85,
        bottom=0.20
    )

    axis.set_facecolor("#F8FAFC")

    axis.set_title(
        title,
        loc="left",
        fontsize=16,
        weight="bold",
        color=INK,
        pad=18
    )

    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=INK)

    # Remove unnecessary borders.
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    axis.spines["left"].set_color(GRID)
    axis.spines["bottom"].set_color(GRID)

    return figure, axis

# Plot all ten configurations using consistent colors.
def draw_methods(axis, summary, x_name, y_name, multiplier=1):
    for name, (label, color, marker) in METHODS.items():

        x = summary.loc[name, x_name]
        y = summary.loc[name, y_name] * multiplier

        axis.scatter(
            x,
            y,
            label=label,
            color=color,
            marker=marker,
            s=185 if name == "no_cache" else 95,
            edgecolor="white",
            linewidth=1.2,
            zorder=3
        )

    # Put the legend outside the chart to avoid overlaps.
    axis.legend(
        title="Configuration",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.01),
        frameon=False,
        fontsize=9,
        title_fontsize=10,
        labelspacing=0.8
    )

# Save a PNG and a vector PDF of each figure.
def save_chart(figure, filename, note):

    # Explain important experimental conditions below the chart.
    figure.text(
        0.11,
        0.055,
        note,
        fontsize=8.5,
        color="#64748B"
    )

    figure.savefig(
        OUTPUT / f"{filename}.png",
        dpi=300,
        facecolor="white"
    )

    figure.savefig(
        OUTPUT / f"{filename}.pdf",
        facecolor="white"
    )

    plt.close(figure)

# Quality versus latency
def plot_tradeoff(
    summary, y_name, y_label, title, filename, note, percent=False
):
    """Plot image quality or pixel MAE against latency."""

    figure, axis = new_chart(title)

    # Convert accuracy from a proportion to a percentage.
    multiplier = 100 if percent else 1

    draw_methods(
        axis,
        summary,
        "latency_seconds",
        y_name,
        multiplier
    )

    axis.set_xlabel(
        "Mean end-to-end latency (seconds)  ↓",
        color=INK
    )

    axis.set_ylabel(y_label, color=INK)

    axis.set_xlim(0.40, 1.36)

    if percent:
        axis.set_ylim(31, 48)
    else:
        axis.set_ylim(-2, 29)

    save_chart(figure, filename, note)


# Main function
def main():

    # Load our original experimental measurements.
    measurements = pd.read_csv(
        RESULTS / "measurements.csv"
    )

    quality = pd.read_csv(
        RESULTS / "quality_results.csv"
    )

    # Keep all generations for performance measurements.
    # For image quality, exclude groups containing NSFW images.
    clean = quality.loc[~quality["group_excluded"]]

    # Calculate average latency, refresh count, and memory.
    performance = measurements.groupby("configuration").agg(
        latency_seconds=("latency_seconds", "mean"),
        refresh_count=("refresh_count", "mean"),
        peak_gpu_mb=("peak_gpu_mb", "mean"),
        controller_seconds=("controller_seconds", "mean")
    )

    # Calculate quality metrics using only valid matched groups.
    image_quality = clean.groupby("configuration").agg(
        geneval_accuracy=("geneval_correct_clean", "mean"),
        pixel_mae=("pixel_mae", "mean")
    )

    # Combine performance and quality into one summary.
    summary = performance.join(image_quality)

    # Keep methods in a consistent order.
    summary = summary.loc[list(METHODS)]

    # Calculate speedup relative to uncached inference.
    baseline_latency = summary.loc[
        "no_cache", "latency_seconds"
    ]

    summary["speedup_vs_no_cache"] = (
        baseline_latency / summary["latency_seconds"]
    )

    # Save the main results table for reproducibility.
    summary.to_csv(
        OUTPUT / "main_results_summary.csv",
        float_format="%.6f"
    )

    # Count the matched groups used for each metric.
    clean_groups = clean[
        ["prompt_id", "guidance_scale"]
    ].drop_duplicates().shape[0]

    total_groups = measurements[
        ["prompt_id", "guidance_scale"]
    ].drop_duplicates().shape[0]

    quality_note = (
        f"Quality: {clean_groups} matched safety-clean prompt–CFG groups. "
        f"Latency: all {total_groups} groups."
    )

    # Figure 1: Compositional accuracy vs. latency
    plot_tradeoff(
        summary,
        "geneval_accuracy",
        "GenEval accuracy (%)  ↑",
        "Compositional accuracy versus latency",
        "quality_vs_latency",
        quality_note,
        percent=True
    )


    # Figure 2: Pixel MAE vs. latency
    plot_tradeoff(
        summary,
        "pixel_mae",
        "Paired RGB pixel MAE (0–255)  ↓",
        "Image difference versus latency",
        "pixel_mae_vs_latency",
        quality_note
    )


    # Figure 3: Refresh count vs. latency
    # Fit a linear relationship using ONLY fixed-cache methods.
    fixed = summary.loc[
        ["fixed_2", "fixed_3", "fixed_5"]
    ]

    slope, intercept = np.polyfit(
        fixed["refresh_count"],
        fixed["latency_seconds"],
        1
    )

    figure, axis = new_chart(
        "Refresh frequency versus latency"
    )

    # Draw the fitted relationship.
    x = np.linspace(4, 20, 100)

    axis.plot(
        x,
        intercept + slope * x,
        "--",
        color="#94A3B8",
        linewidth=2
    )

    draw_methods(
        axis,
        summary,
        "refresh_count",
        "latency_seconds"
    )

    # Display the fitted equation.
    axis.text(
        0.04,
        0.95,
        f"Fixed-interval fit: T = {intercept:.3f} "
        f"+ {slope:.4f} × refreshes",
        transform=axis.transAxes,
        va="top",
        fontsize=10,
        color=INK,
        bbox=dict(
            facecolor="white",
            edgecolor=GRID,
            boxstyle="round,pad=0.5"
        )
    )

    axis.set_xlabel(
        "Mean full refreshes per 20 denoising steps",
        color=INK
    )

    axis.set_ylabel(
        "Mean end-to-end latency (seconds)  ↓",
        color=INK
    )

    axis.set_xlim(3, 22)
    axis.set_ylim(0.40, 1.38)

    save_chart(
        figure,
        "refresh_vs_latency",
        "Dashed line fitted to fixed intervals 2, 3, and 5 only."
    )


    # Figure 4: Estimator predictions vs. observations
    observations = pd.read_csv(
        RESULTS / "estimator_ablation_observations.csv"
    )

    # Average the observed and estimated changes at each step.
    by_step = observations.groupby("step").agg(
        observed=("observed_change", "mean"),
        calibrated=("calibrated_prediction", "mean"),
        uncalibrated=("uncalibrated_prediction", "mean")
    )

    figure, axis = new_chart(
        "Feature-change estimates across denoising steps"
    )

    series = [
        (
            "observed",
            "Observed at refresh",
            "#334155",
            "o"
        ),
        (
            "calibrated",
            "Calibrated estimate (k × d)",
            "#087E83",
            "s"
        ),
        (
            "uncalibrated",
            "Uncalibrated estimate (d)",
            "#D97732",
            "^"
        )
    ]

    for column, label, color, marker in series:

        axis.plot(
            by_step.index,
            by_step[column],
            label=label,
            color=color,
            marker=marker,
            linewidth=2.5,
            markersize=5.5
        )

    axis.set_xlabel(
        "Denoising step (0–19)",
        color=INK
    )

    axis.set_ylabel(
        "Relative feature-change proxy",
        color=INK
    )

    axis.set_xticks(range(2, 20))
    axis.set_ylim(bottom=0)

    axis.legend(
        title="Feature change",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.01),
        frameon=False,
        fontsize=9
    )

    save_chart(
        figure,
        "estimator_vs_observed_by_step",
        "Observed only at guarded full-refresh steps; "
        "sample counts vary by step."
    )

    print(f"Saved four figures (PNG + PDF) and one table in {OUTPUT}/")

    print(
        f"Fixed-interval fit: T = {intercept:.4f} "
        f"+ {slope:.4f} × refreshes"
    )


if __name__ == "__main__":
    main()