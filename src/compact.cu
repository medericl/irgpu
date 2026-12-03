#include <cuda_runtime.h>

#include "cuda_error_checking.cuh"

void scan(int* data, int n, cudaStream_t stream);

// mask[i] = 1 if in[i] != -27 else 0
__global__ void kernel_mask(const int* in, int* mask, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        mask[i] = (in[i] != -27);
}

// sort the values ​​into the correct index, ignoring the -27
__global__ void kernel_out(const int* in, const int* mask_index, int* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n)
        return;

    int val = in[i];
    int index = mask_index[i] - 1;
    if (val != -27)
    {
        out[index] = val;
    }
}

// read in in and write the right ouput in out
// exemple:
//   in : [ 10  20  -27  -27  30  40  -27  50 ]
//   mask : [  1   1    0    0   1   1    0   1 ] // kernel_mask(in)
//   mask   : [  1   2    2    2   3   4    4   5 ] // scan(mask)
//   out : [ 10  20  30  40  50 ] // kernel_out(in, mask)
void compact_gpu(const int* in, int* out, int n, cudaStream_t stream)
{
    if (n == 0)
        return;

    const int threads = 1024;
    const int blocs = (n + threads - 1) / threads;
    int* mask;
    CUDA_CHECK(cudaMallocAsync(&mask, n * sizeof(int), stream));

    kernel_mask<<<blocs, threads, 0, stream>>>(in, mask, n);
    CUDA_CHECK(cudaGetLastError());

    scan(mask, n, stream);

    kernel_out<<<blocs, threads, 0, stream>>>(in, mask, out, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFreeAsync(mask, stream));
}
