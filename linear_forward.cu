// Linear forward: output[b, o] = sum_i input[b, i] * weight[o, i] + bias[o]
//
//   input  (batch_size, input_size)   row-major
//   weight (output_size, input_size)  row-major, as in torch.nn.Linear
//   bias   (output_size)
//   output (batch_size, output_size)  row-major
//
// This is the naive kernel from Project 1. It is correct but slow. Make it as
// fast as you can: you may change the kernel, add kernels and helper
// functions, and change how linear_forward launches them. Keep the signature
// of linear_forward: bindings.cpp and benchmark.py call it.
//
// Rules: FP32 arithmetic on CUDA cores only. No cuBLAS, cuDNN, CUTLASS,
// tensor cores (wmma/mma), TF32, or PyTorch math (torch::matmul, at::addmm, ...).

// Linear forward using shared-memory tiled FP32 GEMM
// output[b,o] = sum_i input[b,i] * weight[o,i] + bias[o]

// Linear forward - register blocked shared-memory GEMM
// FP32 CUDA cores only

// Linear forward - coalesced weight loads + register blocking
// FP32 CUDA cores only

// Linear forward V9
// Double-buffered shared memory + 8x4 register blocking
// FP32 CUDA cores only

// Linear forward V10
// Double-buffered shared memory + 8x4 register blocking
// Padded shared memory to reduce bank conflicts
// FP32 CUDA cores only

#include <torch/extension.h>
#include <cuda_runtime.h>

#define BM 128
#define BN 128
#define BK 16
#define TM 8
#define TN 4

__global__ void linear_forward_v10(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M,
    int K,
    int N)
{
    // Padding added to shared-memory dimensions.
    __shared__ float As[2][BM][BK + 1];
    __shared__ float Bs[2][BK][BN + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // 32 x 16 = 512 threads.
    const int tid = ty * 32 + tx;

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    float acc[TM][TN] = {0.0f};

    int current = 0;

    // --------------------------------------------------
    // Load first K tile into buffer 0
    // --------------------------------------------------

#pragma unroll
    for (int load = 0; load < 4; ++load)
    {
        int idx = tid + load * 512;

        int local_m = idx / BK;
        int local_k = idx % BK;

        int gm = block_row + local_m;
        int gk = local_k;

        As[current][local_m][local_k] =
            (gm < M && gk < K)
                ? input[gm * K + gk]
                : 0.0f;
    }

#pragma unroll
    for (int load = 0; load < 4; ++load)
    {
        int idx = tid + load * 512;

        int local_n = idx / BK;
        int local_k = idx % BK;

        int gn = block_col + local_n;
        int gk = local_k;

        Bs[current][local_k][local_n] =
            (gn < N && gk < K)
                ? weight[gn * K + gk]
                : 0.0f;
    }

    __syncthreads();

    // --------------------------------------------------
    // Main K loop
    // --------------------------------------------------

    for (int kb = 0; kb < K; kb += BK)
    {
        const int next = current ^ 1;
        const int next_kb = kb + BK;

        // ----------------------------------------------
        // Compute using current shared-memory tile
        // ----------------------------------------------

#pragma unroll
        for (int k = 0; k < BK; ++k)
        {
            float ar[TM];
            float br[TN];

#pragma unroll
            for (int i = 0; i < TM; ++i)
            {
                ar[i] =
                    As[current][ty * TM + i][k];
            }

#pragma unroll
            for (int j = 0; j < TN; ++j)
            {
                br[j] =
                    Bs[current][k][tx * TN + j];
            }

#pragma unroll
            for (int i = 0; i < TM; ++i)
            {
#pragma unroll
                for (int j = 0; j < TN; ++j)
                {
                    acc[i][j] =
                        fmaf(
                            ar[i],
                            br[j],
                            acc[i][j]);
                }
            }
        }

        // ----------------------------------------------
        // Load next tile into alternate shared buffer
        // ----------------------------------------------

        if (next_kb < K)
        {
#pragma unroll
            for (int load = 0; load < 4; ++load)
            {
                int idx = tid + load * 512;

                int local_m = idx / BK;
                int local_k = idx % BK;

                int gm = block_row + local_m;
                int gk = next_kb + local_k;

                As[next][local_m][local_k] =
                    (gm < M && gk < K)
                        ? input[gm * K + gk]
                        : 0.0f;
            }

#pragma unroll
            for (int load = 0; load < 4; ++load)
            {
                int idx = tid + load * 512;

                int local_n = idx / BK;
                int local_k = idx % BK;

                int gn = block_col + local_n;
                int gk = next_kb + local_k;

                Bs[next][local_k][local_n] =
                    (gn < N && gk < K)
                        ? weight[gn * K + gk]
                        : 0.0f;
            }
        }

        __syncthreads();

        current = next;
    }

    // --------------------------------------------------
    // Store output + bias
    // --------------------------------------------------

#pragma unroll
    for (int i = 0; i < TM; ++i)
    {
        int row =
            block_row + ty * TM + i;

#pragma unroll
        for (int j = 0; j < TN; ++j)
        {
            int col =
                block_col + tx * TN + j;

            if (row < M && col < N)
            {
                output[row * N + col] =
                    acc[i][j] + bias[col];
            }
        }
    }
}


torch::Tensor linear_forward(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias)
{
    TORCH_CHECK(
        input.is_cuda() &&
        weight.is_cuda() &&
        bias.is_cuda(),
        "tensors must be on the GPU");

    TORCH_CHECK(
        input.scalar_type() == torch::kFloat32,
        "tensors must be float32");

    const int M = input.size(0);
    const int K = input.size(1);
    const int N = weight.size(0);

    auto input_contig =
        input.contiguous();

    auto weight_contig =
        weight.contiguous();

    auto bias_contig =
        bias.contiguous();

    auto output =
        torch::empty(
            {M, N},
            input.options());

    // 512 threads/block.
    // Each thread computes 8 x 4 outputs.
    dim3 block(32, 16);

    dim3 grid(
        (N + BN - 1) / BN,
        (M + BM - 1) / BM);

    linear_forward_v10<<<grid, block>>>(
        input_contig.data_ptr<float>(),
        weight_contig.data_ptr<float>(),
        bias_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N);

    return output;
}
