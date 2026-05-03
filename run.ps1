$ErrorActionPreference = "Stop"

python src/generate_dataset.py `
  --output-dir data/input `
  --num-images 512 `
  --width 256 `
  --height 256 `
  --seed 22098

python src/run_pipeline.py `
  --input-dir data/input `
  --output-dir data/output `
  --artifacts-dir artifacts `
  --save-count 12 `
  --cpu-benchmark-images 64
