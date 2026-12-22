# CUDA Kernel Development & GPU Performance Optimization

Custom CUDA kernels for linear-forward and ReLU-backward operations, developed and benchmarked on an NVIDIA A100 GPU.

## Overview

This project explores CUDA kernel optimization techniques for improving the performance of neural-network operations while maintaining numerical correctness.

The project focuses on two kernels:

- FP32 Linear Forward
- ReLU Backward

## Performance

### Linear Forward

- Baseline latency: **527.9 ms**
- Optimized latency: **10.6 ms**
- Speedup: **50×**
- Achieved **68.7% of cuBLAS performance**

Optimization techniques include:

- Shared-memory tiling
- Register blocking
- Coalesced weight loading
- Double buffering
- Shared-memory padding to reduce bank conflicts

### ReLU Backward

- Baseline latency: **0.563 ms**
- Optimized latency: **0.449 ms**
- Speedup: **1.25×**
- Achieved **100.6% of PyTorch performance**

Optimization techniques include:

- `float4` vectorized memory access
- Removal of unnecessary synchronization
- Improved memory-access efficiency

## Validation

Numerical correctness was validated across multiple input sizes and memory alignments against reference implementations.

## Environment

- NVIDIA A100 GPU
- CUDA C/C++
- Python
- PyTorch
- Linux

## Source Code

- `linear_forward.cu` — optimized FP32 linear-forward kernel
- `relu_backward.cu` — optimized ReLU-backward kernel
