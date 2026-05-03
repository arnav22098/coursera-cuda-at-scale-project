PYTHON ?= python3
INPUT_DIR := data/input
OUTPUT_DIR := data/output
ARTIFACTS_DIR := artifacts
NUM_IMAGES ?= 512
WIDTH ?= 256
HEIGHT ?= 256
SAVE_COUNT ?= 12
CPU_BENCHMARK_IMAGES ?= 64

.PHONY: all build run clean help dataset

all: run

build:
	@echo "Nothing to compile for this Python/CUDA project."
	@echo "Install dependencies with: pip install -r requirements.txt"

dataset:
	$(PYTHON) src/generate_dataset.py --output-dir $(INPUT_DIR) --num-images $(NUM_IMAGES) --width $(WIDTH) --height $(HEIGHT) --seed 22098

run: dataset
	$(PYTHON) src/run_pipeline.py --input-dir $(INPUT_DIR) --output-dir $(OUTPUT_DIR) --artifacts-dir $(ARTIFACTS_DIR) --save-count $(SAVE_COUNT) --cpu-benchmark-images $(CPU_BENCHMARK_IMAGES)

clean:
	$(PYTHON) -c "from pathlib import Path; import shutil; [shutil.rmtree(str(p)) if p.is_dir() else p.unlink() for p in Path('$(OUTPUT_DIR)').glob('*')]; [p.unlink() for p in Path('$(ARTIFACTS_DIR)').glob('*') if p.is_file()]"

help:
	@echo "Available make commands:"
	@echo "  make build    - Show dependency/install guidance."
	@echo "  make dataset  - Generate the synthetic image dataset."
	@echo "  make run      - Generate data and run the GPU pipeline."
	@echo "  make clean    - Remove generated outputs and artifacts."
	@echo "  make help     - Display this help message."
