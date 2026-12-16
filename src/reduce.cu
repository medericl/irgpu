#include "reduce.cuh"
#include "cuda_error_checking.cuh"

#include <cuda/atomic>

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_SIZE = 256;
constexpr int MAX_BLOCKS = 256;

__device__ int warp_reduce(int val)
{
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(~0, val, offset);
    return val;
}

__global__ void kernel_reduce(const int* pixels, int n, unsigned long long* total)
{
    const int gid = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    const int nb_vec = n / 4;

    int sum = 0;
    for (int i = gid; i < nb_vec; i += BLOCK_SIZE * gridDim.x)
    {
        const int4 val = reinterpret_cast<const int4*>(pixels)[i];
        sum += val.x + val.y + val.z + val.w;
    }

    if (gid < n % 4)
        sum += pixels[nb_vec * 4 + gid];

    sum = warp_reduce(sum);

    if (threadIdx.x % WARP_SIZE == 0)
    {
        cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> result(*total);
        result.fetch_add(sum, cuda::memory_order_relaxed);
    }
}

void reduce_gpu(const int* d_pixels, int n, unsigned long long* d_total, cudaStream_t stream)
{
    CUDA_CHECK(cudaMemsetAsync(d_total, 0, sizeof(unsigned long long), stream));
    if (n <= 0)
        return;

    const int nb_vec = (n + 3) / 4;
    const int needed = (nb_vec + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int blocks = needed < MAX_BLOCKS ? needed : MAX_BLOCKS;

    kernel_reduce<<<blocks, BLOCK_SIZE, 0, stream>>>(d_pixels, n, d_total);
    CUDA_CHECK(cudaGetLastError());
}
