#include "equalize.cuh"
#include "cuda_error_checking.cuh"

#include <cmath>

// 1+2. Map de correction (+1, -5, +3, -8) fusionnee avec l'histogramme 256 bins
__global__ void kernel_fix_and_histogram(int* pixels, int n, int* hist)
{
    __shared__ int sh_hist[256];

    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        sh_hist[i] = 0;
    __syncthreads();

    const int deltas[4] = {1, -5, 3, -8};
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    {
        int val = pixels[i] + deltas[i & 3];
        pixels[i] = val;
        if (val >= 0 && val < 256)
            atomicAdd(&sh_hist[val], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        if (sh_hist[i] > 0)
            atomicAdd(&hist[i], sh_hist[i]);
}

// 3. Scan inclusif de l'histogramme (1 bloc de 256 threads) en warp-shuffle + cdf_min
__global__ void kernel_scan_hist(int* hist, int* cdf_min)
{
    __shared__ int sh_warp[8];
    __shared__ int sh_cdf[256];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    int val = hist[tid];

    // Scan intra-warp
    for (int offset = 1; offset < 32; offset *= 2)
    {
        int n = __shfl_up_sync(0xffffffff, val, offset);
        if (lane >= offset)
            val += n;
    }

    if (lane == 31)
        sh_warp[warp] = val;
    __syncthreads();

    // Scan des 8 sommes de warp dans le warp 0
    if (warp == 0)
    {
        int w = (tid < 8) ? sh_warp[tid] : 0;
        for (int offset = 1; offset < 8; offset *= 2)
        {
            int n = __shfl_up_sync(0xffffffff, w, offset);
            if (lane >= offset)
                w += n;
        }
        if (tid < 8)
            sh_warp[tid] = w;
    }
    __syncthreads();

    if (warp > 0)
        val += sh_warp[warp - 1];

    sh_cdf[tid] = val;
    hist[tid] = val;
    __syncthreads();

    // Premiere valeur non nulle du scan = cdf_min
    if (val > 0 && (tid == 0 || sh_cdf[tid - 1] == 0))
        *cdf_min = val;
}

// 4. Egalisation d'histogramme
__global__ void kernel_equalize(int* pixels, int n, const int* cdf, const int* cdf_min)
{
    __shared__ int sh_cdf[256];
    sh_cdf[threadIdx.x] = cdf[threadIdx.x];
    int min_val = *cdf_min;
    __syncthreads();

    int denom = n - min_val;
    if (denom <= 0)
        return;

    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n)
    {
        int p = pixels[gid];
        if (p >= 0 && p < 256)
            pixels[gid] = static_cast<int>(roundf(((sh_cdf[p] - min_val) / static_cast<float>(denom)) * 255.0f));
    }
}

void equalize_gpu(int* d_pixels, int image_size, int* d_hist, int* d_cdf_min, cudaStream_t stream)
{
    if (image_size <= 0)
        return;

    const int threads = 256;
    const int blocks = (image_size + threads - 1) / threads;
    const int blocks_hist = blocks < 256 ? blocks : 256;

    CUDA_CHECK(cudaMemsetAsync(d_hist, 0, 256 * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(d_cdf_min, 0, sizeof(int), stream));

    kernel_fix_and_histogram<<<blocks_hist, threads, 0, stream>>>(d_pixels, image_size, d_hist);
    CUDA_CHECK(cudaGetLastError());

    kernel_scan_hist<<<1, 256, 0, stream>>>(d_hist, d_cdf_min);
    CUDA_CHECK(cudaGetLastError());

    kernel_equalize<<<blocks, threads, 0, stream>>>(d_pixels, image_size, d_hist, d_cdf_min);
    CUDA_CHECK(cudaGetLastError());
}
