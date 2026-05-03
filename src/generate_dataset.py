from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def build_base_pattern(index: int, width: int, height: int) -> np.ndarray:
    rng = np.random.default_rng(22098 + index)
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    red = 255.0 * np.clip(0.45 + 0.35 * np.sin((index % 7 + 1) * np.pi * xx), 0.0, 1.0)
    green = 255.0 * np.clip(0.4 + 0.4 * np.cos((index % 5 + 2) * np.pi * yy), 0.0, 1.0)
    blue = 255.0 * np.clip(0.3 + 0.5 * np.sin(np.pi * (xx + yy) * (index % 4 + 1)), 0.0, 1.0)

    image = np.stack([red, green, blue], axis=-1).astype(np.uint8)
    noise = rng.integers(0, 28, size=image.shape, dtype=np.uint8)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    return image


def decorate_image(image: np.ndarray, index: int) -> Image.Image:
    rng = np.random.default_rng(44000 + index)
    pil_image = Image.fromarray(image, mode="RGB")
    draw = ImageDraw.Draw(pil_image)
    width, height = pil_image.size

    for _ in range(7):
        x0 = int(rng.integers(0, width - 40))
        y0 = int(rng.integers(0, height - 40))
        x1 = int(rng.integers(x0 + 20, min(width, x0 + 120)))
        y1 = int(rng.integers(y0 + 20, min(height, y0 + 120)))
        color = tuple(int(v) for v in rng.integers(0, 256, size=3))
        draw.rectangle([x0, y0, x1, y1], outline=color, width=int(rng.integers(2, 5)))

    for _ in range(5):
        x0 = int(rng.integers(0, width - 50))
        y0 = int(rng.integers(0, height - 50))
        radius = int(rng.integers(12, 40))
        color = tuple(int(v) for v in rng.integers(0, 256, size=3))
        draw.ellipse([x0, y0, x0 + 2 * radius, y0 + 2 * radius], outline=color, width=3)

    for _ in range(8):
        start = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        end = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        color = tuple(int(v) for v in rng.integers(0, 256, size=3))
        draw.line([start, end], fill=color, width=int(rng.integers(1, 4)))

    return pil_image


def generate_dataset(output_dir: Path, num_images: int, width: int, height: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for index in range(num_images):
        base_image = build_base_pattern(index, width, height)
        final_image = decorate_image(base_image, index)
        final_image.save(output_dir / f"input_{index:04d}.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic image dataset for CUDA batch processing.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory where the input PNG files are stored.")
    parser.add_argument("--num-images", type=int, default=512, help="Number of images to generate.")
    parser.add_argument("--width", type=int, default=256, help="Image width in pixels.")
    parser.add_argument("--height", type=int, default=256, help="Image height in pixels.")
    parser.add_argument("--seed", type=int, default=22098, help="Unused compatibility seed argument for reproducibility.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_dataset(args.output_dir, args.num_images, args.width, args.height)
    print(f"Generated {args.num_images} images in {args.output_dir}")


if __name__ == "__main__":
    main()
