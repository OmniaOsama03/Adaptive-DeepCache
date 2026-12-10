# When Should a Diffusion U-Net Refresh?
### An Empirical Study of Feature Caching

This repository contains an implementation and evaluation of **adaptive feature caching for Stable Diffusion 1.5**. It extends [DeepCache](https://github.com/horseee/DeepCache) with a controller that decides when to recompute cached U-Net features.

The controller uses the change in the input latent as an inexpensive estimate of feature change. We calibrate that estimate on COCO captions and test three error budgets. We also evaluate an optional **reliability guard**: if a full cache refresh reveals substantial underestimation in feature changes, the guard requests one additional full refresh at the next denoising step.

Our evaluation compares uncached inference, fixed-interval DeepCache, adaptive caching, and adaptive caching with the guard. The goal is to measure the tradeoff among **image quality, end-to-end latency, refresh frequency, and GPU memory**.

To work with the project, clone its Git repository and enter the project directory:

```bash
git clone https://github.com/OmniaOsama03/Adaptive-DeepCache
cd Adaptive-DeepCache
```

Note: The commands below assume this directory is the repository root.

## 1. Main results and experimental settings

The main experiment contains **3,600 image generations**: 120 GenEval prompts × 3 classifier-free guidance (CFG) scales × 10 configurations. The six GenEval categories each contribute 20 prompts. The 50 COCO calibration captions are separate from the GenEval evaluation prompts.

| Item | Setting |
| --- | --- |
| Model | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Recorded model revision | `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` |
| GPU used | NVIDIA Tesla V100-PCIE-32GB |
| Python / PyTorch / CUDA | 3.10.5 / 2.3.1+cu118 / 11.8 |
| Diffusers / DeepCache | 0.29.2 / 0.1.1 |
| Scheduler and precision | DDIM, FP16 |
| Generation | 20 steps, 512 × 512 pixels, seed 42 |
| CFG scales | 5.0, 7.5, 9.0 |
| Fixed-cache intervals | 2, 3, 5 steps |
| Adaptive error budgets | Low 0.193992; medium 0.323048; high 0.619134 |
| Calibrated estimator factor | `k = 4.250644087155512` |
| Cache boundary / maximum age | DeepCache branch 0 / 5 steps |
| Guard threshold | Observed feature change > 1.5 × estimate |

The complete recorded configuration, including the Git commit and package versions, is in [`results/geneval/main/run_manifest.json`](results/geneval/main/run_manifest.json). Use it when comparing a new run with the results reported in the paper.

## 2. Repository organization

| Path | Purpose |
| --- | --- |
| `src/` | Adaptive DeepCache helper, refresh controller, feature-change estimator, and configuration. |
| `tests/` | Unit checks and GPU correctness/integration checks. |
| `scripts/` | Calibration, benchmarking, GenEval result processing, ablations, profiling, and figure/table generation. |
| `jobs/` | SLURM jobs used on the Almesbar HPC cluster. |
| `data/coco_calibration_50.csv` | The fixed COCO calibration caption selection. |
| `data/controller_calibration.json`, `data/error_budgets.json` | Calibrated controller parameters used in evaluation. |
| `data/geneval/geneval_subset_120.jsonl` | Selected prompts with the original GenEval evaluation metadata. |
| `results/geneval/main/measurements.csv` | Per-generation latency, memory, refresh schedules, safety flags, and controller traces. |
| `results/geneval/main/geneval_scores/` | Raw GenEval evaluator outputs, separated by method and CFG scale. |
| `results/geneval/main/quality_results.csv` | Per-generation compositional judgments and paired pixel differences. |
| `results/geneval/main/profiling/` | Profiling summaries, full profiling traces, operator tables.|
| `figures/` | Figures and numerical summary tables. |


## 3. Quick reproduction: figures and supplementary tables

**This is the shortest path if you only want to reproduce the reported plots and numerical tables. It does not run the diffusion model or require a GPU.**

Run these commands **from the repository root** on Almesbar, after setting up the main Python environment in Section 4:

```bash
sbatch jobs/generate_figures.sbatch
sbatch jobs/generate_supplement_tables.sbatch
```

The scripts read the saved `measurements.csv`, `quality_results.csv`, and estimator-ablation files. They write:

- `figures/quality_vs_latency.png` and `.pdf`
- `figures/pixel_mae_vs_latency.png` and `.pdf`
- `figures/refresh_vs_latency.png` and `.pdf`
- `figures/estimator_vs_observed_by_step.png` and `.pdf`
- `figures/main_results_summary.csv`
- `figures/supplement_tables/S1_all_methods.csv` through `S8_profiling.csv`


## 4. Main Python environment

The experiments were run on Khalifa University's **Almesbar HPC cluster**. Commands below use its module names, SLURM partitions, and course account.

Load the modules and create the main environment once:

```bash
module load gcc/9.4 python/3.10.5 libffi/3.4.2
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu118
```

`requirements.txt` includes the inference dependencies and the libraries needed to generate the experimental figures and tables.


## 5. Check the implementation

The small unit checks are:

```bash
python -m tests.check_controller
python -m tests.check_estimator
python -m tests.check_feature_change
```

They do not require a GPU. The GPU checks use existing SLURM jobs:

```bash
sbatch jobs/check_equivalence.sbatch
sbatch jobs/check_integration.sbatch
```

`check_equivalence` verifies that enabling and then disabling DeepCache restores the uncached computation. `check_integration` checks the adaptive helper against fixed DeepCache for an identical refresh schedule and also tests guard behavior. 

## 6. Reproduce the full experiment from scratch (GPU required)

The following steps reproduce the full experimental workflow, including calibration, image generation, GenEval scoring, and analysis.

### Step A - Calibration (COCO)

To reproduce the calibration procedure, follow these steps in order:

```bash
# The caption selection script reads data/captions_val2017.json.
# Skip this first command if you want to keep the committed 50-caption selection.
python -m scripts.select_coco_captions

# Run the GPU calibration job. After it finishes, compute k and budgets
# in a short CPU allocation (not simultaneously with the collection job).
sbatch jobs/collect_calibration.sbatch
```

After the calibration job has **completed successfully**, run:

```bash
python -m scripts.calibrate_estimator
python -m scripts.select_error_budgets
```

These steps produce `results/coco_calibration_traces.csv`, `data/controller_calibration.json`, and `data/error_budgets.json`. The separate budget comparison is optional:

```bash
sbatch jobs/evaluate_budgets.sbatch
```
### Step B - Set up the official GenEval evaluator

The official evaluation needs a **separate Python environment** because it uses a different PyTorch/MMCV/MMDetection stack:

```bash
sbatch jobs/setup_geneval.sbatch
```

This job creates `.venv-geneval/`, clones GenEval into `external/geneval/`, checks out MMDetection v2.28.2 into `external/mmdetection/`, and installs the evaluation dependencies. Its important pinned packages include PyTorch 2.0.1 (CUDA 11.8), MMCV 1.7.2, and MMDetection 2.28.2. The job also checks that the Python imports work.

Run the one-image smoke test after setup completes:

```bash
sbatch jobs/check_geneval.sbatch
```

The smoke test generates one image, downloads the GenEval detector weights if needed into `.geneval-models/`, and invokes the official evaluator. 


### Step C - Select evaluation prompts (optional)

The `data/geneval/geneval_subset_120.jsonl` in the repo already contains the 120 selected prompts and is what the benchmark reads. It was produced from `data/geneval/evaluation_metadata.jsonl` with:

```bash
python -m scripts.select_geneval_prompts
```

The selection uses random seed 42, with 20 prompts from each of six categories. 

### Step D - Generate the images and benchmark measurements

For a small pilot, edit the existing `jobs/benchmark_geneval.sbatch` to use its commented pilot command:

```bash
python -m scripts.run_geneval_benchmark \
    --limit 1 --output-dir results/geneval/pilot
```

For the full 120-prompt evaluation, restore the job's existing main command and submit:

```bash
sbatch jobs/benchmark_geneval.sbatch
```

This generates 3,600 images and writes `results/geneval/main/measurements.csv` and `run_manifest.json`. The script saves progress after each generation and skips completed records **only if their corresponding image files still exist**.

After the benchmark completes, validate the generated files and refresh traces (this checker needs the PNGs):

```bash
python -m scripts.check_geneval_benchmark \
    --output-dir results/geneval/main --expected-prompts 120
```

The check should report **3,600 results**, ten methods per prompt/CFG group, and the expected files present.

### Step E - Score images with GenEval

Once all images exist and the GenEval environment/model weights are ready:

```bash
sbatch jobs/score_geneval.sbatch
```

This calls the official GenEval evaluator on all ten configurations and all three CFG scales, saving **30 JSONL score files** in `results/geneval/main/geneval_scores/`. It requires the generated images and the downloaded detector weights.

### Step F - Evaluate quality, ablations, and profiling

After the GenEval scoring job finishes, calculate matched compositional accuracy and paired image differences:

```bash
sbatch jobs/collect_geneval_quality.sbatch
```

The estimator-ablation analysis reads saved refresh traces; it does not regenerate images:

```bash
sbatch jobs/estimator_ablation.sbatch
```

Profiling is a separate, small **GPU** experiment using three representative prompts:

```bash
sbatch jobs/profile_geneval.sbatch
```

Finally, regenerate the figures and supplementary tables using the two jobs from Section 3.


Note: This README was written based on the tested Almesbar workflow. If a cluster does not provide the same SLURM account, partitions, or V100 GPU, the job scripts should be adjusted before rerunning inference.
