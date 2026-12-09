#!/bin/bash

#SBATCH --job-name=geneval-setup
#SBATCH --account=teach0030
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00

#SBATCH --output=results/geneval-setup-%j.out
#SBATCH --error=results/geneval-setup-%j.err


# Stop if any command fails.
set -e

# Work from our repository root.
cd "$SLURM_SUBMIT_DIR"


# Load the software modules.
module load gcc/9.4
module load python/3.10.5
module load libffi/3.4.2


# Download the official evaluation code.
mkdir -p external

if [ ! -d external/geneval ]; then
    git clone https://github.com/djghosh13/geneval.git external/geneval
fi


# Download the compatible MMDetection implementation.
if [ ! -d external/mmdetection ]; then
    git clone --depth 1 --branch v2.28.2 \
        https://github.com/open-mmlab/mmdetection.git \
        external/mmdetection
fi


# Create a separate Python environment.
python -m venv .venv-geneval

# Activate the new environment.
source .venv-geneval/bin/activate


# Install the basic Python tools.
python -m pip install --upgrade pip wheel "setuptools<81"


# Install PyTorch with CUDA 11.8 support.
python -m pip install \
    torch==2.0.1 \
    torchvision==0.15.2 \
    --index-url https://download.pytorch.org/whl/cu118


# Install supporting packages.
python -m pip install \
    numpy==1.23.5 \
    opencv-python-headless==4.8.1.78 \
    addict==2.4.0 \
    yapf==0.40.1 \
    pyyaml \
    packaging


# Install a precompiled MMCV version compatible with PyTorch 2.0.
python -m pip install \
    --no-deps \
    --only-binary=:all: \
    mmcv-full==1.7.2 \
    -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html


# Install the remaining GenEval evaluation dependencies.
python -m pip install \
    open-clip-torch==2.26.1 \
    clip-benchmark==1.6.2 \
    pandas==2.0.3 \
    numpy==1.23.5


# Install MMDetection from the downloaded repository.
python -m pip install --no-build-isolation -e external/mmdetection


python -c "import torch, cv2, mmcv, mmdet, open_clip, clip_benchmark; from mmdet.apis import init_detector; print('GenEval dependencies imported successfully!')"

printenv SLURM_JOB_ID

echo "GenEval environment setup completed!"