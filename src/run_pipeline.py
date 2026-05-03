from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch image processing with custom CUDA kernels.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing PNG input images.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory where processed images are written.")
    parser.add_argument("--artifacts-dir", type=Path, required=True, help="Directory where logs and summaries are written.")
    parser.add_argument("--save-count", type=int, default=12, help="Number of processed images to save.")
    parser.add_argument(
        "--cpu-benchmark-images",
        type=int,
        default=64,
        help="How many images to use for the CPU baseline benchmark.",
    )
    return parser.parse_args()


def load_images(input_dir: Path) -> tuple[np.ndarray, list[Path]]:
    image_paths = sorted(input_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG images found in {input_dir}")

    arrays = []
    expected_size = None
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        if expected_size is None:
            expected_size = image.size
        if image.size != expected_size:
            raise ValueError(f"All images must have the same size. {image_path} has size {image.size}, expected {expected_size}.")
        arrays.append(np.asarray(image, dtype=np.uint8))

    return np.stack(arrays, axis=0), image_paths


def run_gpu_pipeline(batch: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")
    sobel_x, sobel_y = build_sobel_kernels(device)

    copy_start = time.perf_counter()
    tensor_batch = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous().to(device=device, dtype=torch.float32)
    torch.cuda.synchronize()
    host_to_device_s = time.perf_counter() - copy_start

    kernel_start = time.perf_counter()
    grayscale = 0.299 * tensor_batch[:, 0:1, :, :] + 0.587 * tensor_batch[:, 1:2, :, :] + 0.114 * tensor_batch[:, 2:3, :, :]
    grad_x = F.conv2d(grayscale, sobel_x, padding=1)
    grad_y = F.conv2d(grayscale, sobel_y, padding=1)
    edges = torch.sqrt(grad_x * grad_x + grad_y * grad_y).clamp(0.0, 255.0)
    torch.cuda.synchronize()
    kernel_time_s = time.perf_counter() - kernel_start

    copy_back_start = time.perf_counter()
    result = edges.squeeze(1).to(device="cpu").numpy()
    torch.cuda.synchronize()
    device_to_host_s = time.perf_counter() - copy_back_start

    timings = {
        "gpu_name": torch.cuda.get_device_name(0),
        "host_to_device_s": host_to_device_s,
        "kernel_time_s": kernel_time_s,
        "device_to_host_s": device_to_host_s,
        "total_gpu_pipeline_s": host_to_device_s + kernel_time_s + device_to_host_s,
    }
    return np.clip(result, 0, 255).astype(np.uint8), timings


def build_sobel_kernels(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    sobel_x = torch.tensor(
        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
        device=device,
        dtype=torch.float32,
    ).unsqueeze(0)
    sobel_y = torch.tensor(
        [[[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]],
        device=device,
        dtype=torch.float32,
    ).unsqueeze(0)
    return sobel_x, sobel_y


def cpu_reference_pipeline(batch: np.ndarray) -> np.ndarray:
    device = torch.device("cpu")
    sobel_x, sobel_y = build_sobel_kernels(device)
    tensor_batch = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous().to(device=device, dtype=torch.float32)
    grayscale = 0.299 * tensor_batch[:, 0:1, :, :] + 0.587 * tensor_batch[:, 1:2, :, :] + 0.114 * tensor_batch[:, 2:3, :, :]
    grad_x = F.conv2d(grayscale, sobel_x, padding=1)
    grad_y = F.conv2d(grayscale, sobel_y, padding=1)
    edges = torch.sqrt(grad_x * grad_x + grad_y * grad_y).clamp(0.0, 255.0)
    return edges.squeeze(1).numpy().astype(np.uint8)


def save_output_images(output_dir: Path, processed_batch: np.ndarray, image_paths: list[Path], save_count: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, (processed_image, original_path) in enumerate(zip(processed_batch[:save_count], image_paths[:save_count])):
        Image.fromarray(processed_image, mode="L").save(output_dir / f"{original_path.stem}_edges_{index:02d}.png")


def create_contact_sheet(input_batch: np.ndarray, processed_batch: np.ndarray, destination: Path, rows: int = 4, cols: int = 3) -> None:
    pairs = rows * cols
    tile_width = input_batch.shape[2]
    tile_height = input_batch.shape[1]
    canvas = Image.new("RGB", (cols * tile_width * 2, rows * tile_height), color=(20, 20, 20))

    for idx in range(min(pairs, input_batch.shape[0])):
        row = idx // cols
        col = idx % cols
        left = col * tile_width * 2
        top = row * tile_height

        input_image = Image.fromarray(input_batch[idx], mode="RGB")
        output_image = Image.fromarray(processed_batch[idx], mode="L").convert("RGB")
        output_image = ImageOps.autocontrast(output_image)

        canvas.paste(input_image, (left, top))
        canvas.paste(output_image, (left + tile_width, top))

    canvas.save(destination)


def write_artifacts(
    artifacts_dir: Path,
    num_images: int,
    image_height: int,
    image_width: int,
    gpu_timings: dict[str, float],
    cpu_seconds: float | None,
    speedup: float | None,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "num_images": num_images,
        "image_height": image_height,
        "image_width": image_width,
        "gpu_timings": gpu_timings,
        "cpu_reference_s": cpu_seconds,
        "speedup_vs_cpu_subset": speedup,
    }
    (artifacts_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "CUDA at Scale project execution log",
        f"Images processed: {num_images}",
        f"Resolution: {image_width}x{image_height}",
        f"GPU: {gpu_timings['gpu_name']}",
        f"Host to device copy: {gpu_timings['host_to_device_s']:.6f} s",
        f"Kernel execution: {gpu_timings['kernel_time_s']:.6f} s",
        f"Device to host copy: {gpu_timings['device_to_host_s']:.6f} s",
        f"Total GPU pipeline: {gpu_timings['total_gpu_pipeline_s']:.6f} s",
    ]

    if cpu_seconds is not None and speedup is not None:
        lines.append(f"CPU reference subset: {cpu_seconds:.6f} s")
        lines.append(f"GPU speedup on subset: {speedup:.2f}x")

    (artifacts_dir / "execution_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This assignment requires GPU execution.")

    batch, image_paths = load_images(args.input_dir)
    processed_batch, gpu_timings = run_gpu_pipeline(batch)

    cpu_seconds = None
    speedup = None
    subset_count = min(args.cpu_benchmark_images, batch.shape[0])
    if subset_count > 0:
        cpu_start = time.perf_counter()
        cpu_reference_pipeline(batch[:subset_count])
        cpu_seconds = time.perf_counter() - cpu_start

        gpu_subset, gpu_subset_timings = run_gpu_pipeline(batch[:subset_count])
        if gpu_subset.shape[0] != subset_count:
            raise RuntimeError("GPU subset pipeline returned an unexpected number of images.")
        speedup = cpu_seconds / gpu_subset_timings["total_gpu_pipeline_s"] if gpu_subset_timings["total_gpu_pipeline_s"] > 0 else None

    save_output_images(args.output_dir, processed_batch, image_paths, args.save_count)
    create_contact_sheet(batch, processed_batch, args.artifacts_dir / "sample_results.png")
    write_artifacts(
        args.artifacts_dir,
        num_images=batch.shape[0],
        image_height=batch.shape[1],
        image_width=batch.shape[2],
        gpu_timings=gpu_timings,
        cpu_seconds=cpu_seconds,
        speedup=speedup,
    )

    print(f"Processed {batch.shape[0]} images on the GPU.")
    print(f"Results written to {args.output_dir}")
    print(f"Artifacts written to {args.artifacts_dir}")


if __name__ == "__main__":
    main()
