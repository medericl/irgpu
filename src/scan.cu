#include <cuda_runtime.h>

#include "cuda_error_checking.cuh"

// Scan one block in shared memory (Kogge-Stone)
template <typename T>
__device__ void block_scan(T* sh)
{
    int tid = threadIdx.x;
    for (int offset = 1; offset < blockDim.x; offset *= 2)
    {
        T val = 0;
        if (tid >= offset)
            val = sh[tid - offset];
        __syncthreads();
        sh[tid] += val;
        __syncthreads();
    }

}

// scan each block locally
__global__ void kernel_scan_local(int* data, int n, int* block_sums)
{
    __shared__ int sh[1024];
    int tid = threadIdx.x; // index shared memory
    int gid = blockIdx.x * blockDim.x + threadIdx.x; // index global memory

    // shared memory init
    if (gid < n)
        sh[tid] = data[gid];
    else
        sh[tid] = 0; // effet de boards

    __syncthreads();

    block_scan(sh);

    // copy to global memory
    if (gid < n)
        data[gid] = sh[tid];

    // write the last thread of the bloc in block_sums
    if (tid == blockDim.x - 1) 
        block_sums[blockIdx.x] = sh[tid];

}

__global__ void kernel_add_offset(int* data, int n, int* block_sums)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x; // global
    if (blockIdx.x > 0 && gid < n)
        data[gid] += block_sums[blockIdx.x - 1];
}

void scan(int* data, int n, cudaStream_t stream)
{
    if (n == 0)
        return;

    const int threads = 1024;
    const int blocs = (n + threads - 1) / threads;
    int* block_sums;
    CUDA_CHECK(cudaMallocAsync(&block_sums, blocs * sizeof(int), stream));

    // scan each block locally
    kernel_scan_local<<<blocs, threads, 0, stream>>>(data, n, block_sums);
    CUDA_CHECK(cudaGetLastError());

    if (blocs > 1)
    {
        // scan the block_sums
        scan(block_sums, blocs, stream);

        // add the offset to data
        kernel_add_offset<<<blocs, threads, 0, stream>>>(data, n, block_sums);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaFreeAsync(block_sums, stream));
}
