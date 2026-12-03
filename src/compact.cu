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
        sh[tid] = 0; // out of bounds: neutral value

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

void scan_block_sums(int* data, int n, cudaStream_t stream)
{
    const int threads = 1024;
    const int blocs = (n + threads - 1) / threads;
    int* block_sums;
    CUDA_CHECK(cudaMallocAsync(&block_sums, blocs * sizeof(int), stream));

    kernel_scan_local<<<blocs, threads, 0, stream>>>(data, n, block_sums);

    CUDA_CHECK(cudaGetLastError());

    if (blocs > 1)
    {
        // scan the block_sums
        scan_block_sums(block_sums, blocs, stream);

        // add the offset to data
        kernel_add_offset<<<blocs, threads, 0, stream>>>(data, n, block_sums);

        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaFreeAsync(block_sums, stream));
}

__global__ void kernel_add_offset_out(int* data, int* index_scan, int* out, int n, int* block_sums)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x; // global
    if (gid >= n)
        return;

    int offset = 0;
    if (blockIdx.x > 0)
        offset = block_sums[blockIdx.x - 1];

    int val = data[gid];
    int index = index_scan[gid] + offset - 1;

    if (val != -27)
    {
        out[index] = val;
    }
}

// mask and scan each block locally
__global__ void kernel_mask_scan_local(int* data, int* index_scan, int n, int* block_sums)
{
    __shared__ int sh[1024];
    int tid = threadIdx.x; // index shared memory
    int gid = blockIdx.x * blockDim.x + threadIdx.x; // index global memory

    // shared memory init
    if (gid < n)
        sh[tid] = data[gid] != -27;
    else
        sh[tid] = 0; // out of bounds: neutral value

    __syncthreads();

    block_scan(sh);

    // copy to global memory
    if (gid < n)
        index_scan[gid] = sh[tid];

    // write the last thread of the bloc in block_sums
    if (tid == blockDim.x - 1)
        block_sums[blockIdx.x] = sh[tid];

}


void compact_gpu(int* in, int* out, int n, cudaStream_t stream)
{
    if (n == 0)
        return;

    int* index_scan;
    CUDA_CHECK(cudaMallocAsync(&index_scan, n * sizeof(int), stream));

    const int threads = 1024;
    const int blocs = (n + threads - 1) / threads;
    int* block_sums;
    CUDA_CHECK(cudaMallocAsync(&block_sums, blocs * sizeof(int), stream));

    // execute the mask and scan
    kernel_mask_scan_local<<<blocs, threads, 0, stream>>>(in, index_scan, n, block_sums);

    CUDA_CHECK(cudaGetLastError());

    if (blocs > 1)
    {
        // scan the block_sums
        scan_block_sums(block_sums, blocs, stream);
    }

    // final position = local scan + block offset, then scatter valid pixels
    kernel_add_offset_out<<<blocs, threads, 0, stream>>>(in, index_scan, out, n, block_sums);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFreeAsync(index_scan, stream));
    CUDA_CHECK(cudaFreeAsync(block_sums, stream));
}
