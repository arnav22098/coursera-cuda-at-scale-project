# CUDA at Scale Independent Project

This project implements a GPU-accelerated batch image processing pipeline for the Coursera GPU assignment. It processes hundreds of small images in one execution using PyTorch GPU tensor operations backed by CUDA. The workflow generates a synthetic dataset, transfers the image batch to the GPU, converts every image to grayscale, applies Sobel edge detection, and saves both benchmark logs and visual artifacts.

The repository structure and submission flow were aligned with the course template repository so the final project has the same kind of reviewer-friendly layout: a clear README, runnable commands, input data, output data, and proof artifacts.

## Overview

The project follows the "many small inputs" path from the assignment prompt. In one run, it generates 512 images and processes the whole batch on the GPU. The goal is to show that the program performs real GPU work on a non-trivial amount of data and produces submission-ready evidence.

## Why this meets the assignment

- Uses **real GPU computation**, not CPU-only or CPU-multithreaded code.
- Processes **512 small images** in one run, which satisfies the "many small inputs" path from the assignment prompt.
- Includes a **CLI**, support files, reproducible data generation, and proof-of-execution artifacts.
- Uses **GPU library calls on CUDA tensors**, which the assignment explicitly allows.

## Project structure

- `src/generate_dataset.py`: creates a reproducible synthetic dataset of PNG images
- `src/run_pipeline.py`: runs the GPU image pipeline and records timing artifacts
- `Makefile`: template-style build/run entry point for Linux-based grading environments
- `run.sh`: one-command Linux runner for the Coursera lab environment
- `run.ps1`: one-command Windows runner
- `data/input/`: generated input images
- `data/output/`: processed output images
- `artifacts/execution_log.txt`: benchmark log for the final run
- `artifacts/benchmark_summary.json`: machine-readable timing summary
- `artifacts/sample_results.png`: before/after proof image
- `PROJECT_DESCRIPTION.md`: short write-up for submission text

## Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

The program requires:

- Python 3.10+
- An NVIDIA GPU
- CUDA-capable PyTorch installation

## How to run

### Linux / Coursera lab

Install dependencies first:

```bash
pip install -r requirements.txt
```

```bash
chmod +x run.sh
./run.sh
```

Or use the template-style entry point:

```bash
make run
```

### Windows PowerShell

Install dependencies first:

```powershell
pip install -r requirements.txt
```

```powershell
./run.ps1
```

### Manual commands

```bash
python src/generate_dataset.py --output-dir data/input --num-images 512 --width 256 --height 256 --seed 22098
python src/run_pipeline.py --input-dir data/input --output-dir data/output --artifacts-dir artifacts --save-count 12 --cpu-benchmark-images 64
```

## CLI details

Generate a different dataset size:

```bash
python src/generate_dataset.py --output-dir data/input --num-images 800 --width 192 --height 192
```

Run the GPU pipeline with a different CPU benchmark subset:

```bash
python src/run_pipeline.py --input-dir data/input --output-dir data/output --artifacts-dir artifacts --save-count 20 --cpu-benchmark-images 32
```

## Make Targets

```bash
make help
make dataset
make run
make clean
```

## GPU computation

The core computation happens on CUDA tensors in two stages:

1. Batched RGB-to-grayscale conversion on the GPU
2. Batched Sobel filtering on the GPU using `torch.nn.functional.conv2d`

That means the full dataset is processed as a GPU batch rather than one image at a time on the CPU.

## Outputs to submit

For the Coursera submission, use:

1. Your public repository URL
2. `artifacts/execution_log.txt`
3. `artifacts/sample_results.png`
4. The text from `PROJECT_DESCRIPTION.md`

The generated artifacts do not need to be committed to the repository. They can be uploaded separately as the proof-of-execution zip for Coursera.

## Template Reference

I used the course template as a structural reference for the final repository layout and run flow:

- [CUDA course project template commit](https://github.com/PascaleCourseraCourses/CUDAatScaleForTheEnterpriseCourseProjectTemplate/commit/45591b5fd56d27eba6d49878ec6606cecfa2bada)

## Notes

- The dataset is synthetic so the project stays fully reproducible inside the repository.
- The CPU baseline is included only for comparison; the assignment requirement is satisfied by the CUDA pipeline itself.
