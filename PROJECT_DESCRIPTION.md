# Short Project Description

I built a GPU-accelerated batch image processing program for the CUDA at Scale independent project. The program generates a reproducible dataset of 512 small RGB images and processes the entire batch in a single execution using PyTorch CUDA tensor operations. The pipeline first converts each image from RGB to grayscale on the GPU and then applies Sobel edge detection to highlight image structure.

I chose the "many small inputs" version of the assignment because it demonstrates how GPU acceleration can be used to process a large batch of independent image tasks efficiently. Instead of running one image at a time on the CPU, the program launches a 3D CUDA grid where the x and y dimensions represent pixel locations and the z dimension represents the image index in the batch.

The repository includes the full code, a one-command runner, generated outputs, and proof-of-execution artifacts. The final run stores timing data in `artifacts/execution_log.txt`, a structured timing summary in `artifacts/benchmark_summary.json`, and a visual before/after contact sheet in `artifacts/sample_results.png`.

Key lessons from the project:

- GPU programming works especially well for image operations where the same computation is applied to many pixels independently.
- Batch execution matters because moving many small tasks into a single GPU launch reduces CPU-side overhead.
- Even simple kernels like grayscale conversion and Sobel filtering are enough to show meaningful parallelism when applied across hundreds of images.
