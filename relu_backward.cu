// ReLU backward: grad_input[i] = grad_output[i] if input[i] > 0, else 0
//
// This is the naive kernel from Project 1. It is correct, and this operation
// is limited by memory bandwidth, not arithmetic. Make it move bytes as fast
// as the GPU allows: you may change the kernel, add kernels and helper
// functions, and change how relu_backward launches them. Keep the signature
// of relu_backward: bindings.cpp and benchmark.py call it.
//
// Rules: no PyTorch math (torch::where, torch::relu, at::threshold_backward, ...).

// ReLU backward: optimized CUDA implementation

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void relu_backward_scalar_kernel(
    const float* __restrict__ grad_output,
    const float* __restrict__ input,
    float* __restrict__ grad_input,
    int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        grad_input[idx] =
            input[idx] > 0.0f ? grad_output[idx] : 0.0f;
    }
}

__global__ void relu_backward_float4_kernel(
    const float4* __restrict__ grad_output,
    const float4* __restrict__ input,
    float4* __restrict__ grad_input,
    int n4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n4) {
        float4 x = input[idx];
        float4 g = grad_output[idx];

        float4 out;

        out.x = x.x > 0.0f ? g.x : 0.0f;
        out.y = x.y > 0.0f ? g.y : 0.0f;
        out.z = x.z > 0.0f ? g.z : 0.0f;
        out.w = x.w > 0.0f ? g.w : 0.0f;

        grad_input[idx] = out;
    }
}

torch::Tensor relu_backward(
    torch::Tensor grad_output,
    torch::Tensor input)
{
    TORCH_CHECK(
        grad_output.is_cuda() && input.is_cuda(),
        "tensors must be on the GPU");

    TORCH_CHECK(
        input.scalar_type() == torch::kFloat32,
        "tensors must be float32");

    const int size = input.numel();

    auto grad_output_contig = grad_output.contiguous();
    auto input_contig = input.contiguous();
    auto grad_input = torch::empty_like(input_contig);

    const float* grad_ptr =
        grad_output_contig.data_ptr<float>();

    const float* input_ptr =
        input_contig.data_ptr<float>();

    float* output_ptr =
        grad_input.data_ptr<float>();

    constexpr int threads = 256;

    bool aligned =
        (reinterpret_cast<uintptr_t>(grad_ptr) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(input_ptr) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(output_ptr) % 16 == 0);

    if (aligned && size >= 4) {

        int n4 = size / 4;

        int blocks =
            (n4 + threads - 1) / threads;

        relu_backward_float4_kernel<<<blocks, threads>>>(
            reinterpret_cast<const float4*>(grad_ptr),
            reinterpret_cast<const float4*>(input_ptr),
            reinterpret_cast<float4*>(output_ptr),
            n4);

        int remaining = size - n4 * 4;

        if (remaining > 0) {

            relu_backward_scalar_kernel<<<1, 32>>>(
                grad_ptr + n4 * 4,
                input_ptr + n4 * 4,
                output_ptr + n4 * 4,
                remaining);
        }

    } else {

        int blocks =
            (size + threads - 1) / threads;

        relu_backward_scalar_kernel<<<blocks, threads>>>(
            grad_ptr,
            input_ptr,
            output_ptr,
            size);
    }

    return grad_input;
}
