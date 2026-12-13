#include "equalize.cuh"
#include "cuda_error_checking.cuh"

#include <cmath>

// 1. Map de correction des pixels (+1, -5, +3, -8 selon i % 4)
__global__ void kernel_fix_pixels(int* pixels, int n)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n)
        return;

    int mod = gid % 4;
    if (mod == 0)
        pixels[gid] += 1;
    else if (mod == 1)
        pixels[gid] -= 5;
    else if (mod == 2)
        pixels[gid] += 3;
    else
        pixels[gid] -= 8;
}

// 2. Histogramme 256 bins avec shared memory (output privatization)
__global__ void kernel_histogram(const int* pixels, int n, int* hist)
{
    __shared__ int sh_hist[256];

    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        sh_hist[i] = 0;
    __syncthreads();

    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    {
        int val = pixels[i];
        if (val >= 0 && val < 256)
            atomicAdd(&sh_hist[val], 1);
    }
    __syncthreads(); // obligatoire avant de flush vers la global memory

    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        if (sh_hist[i] > 0)
            atomicAdd(&hist[i], sh_hist[i]);
}

// 3. Scan inclusif de l'histogramme (1 bloc de 256 threads) + cdf_min
__global__ void kernel_scan_hist(int* hist, int* cdf_min)
{
    __shared__ int sh[256];
    int tid = threadIdx.x;

    sh[tid] = hist[tid];
    __syncthreads();

    // Kogge-Stone
    for (int offset = 1; offset < 256; offset *= 2)
    {
        int val = 0;
        if (tid >= offset)
            val = sh[tid - offset];
        __syncthreads();
        sh[tid] += val;
        __syncthreads();
    }

    hist[tid] = sh[tid];

    // Premiere valeur non nulle du scan = cdf_min
    if (sh[tid] > 0 && (tid == 0 || sh[tid - 1] == 0))
        *cdf_min = sh[tid];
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

    kernel_fix_pixels<<<blocks, threads, 0, stream>>>(d_pixels, image_size);
    CUDA_CHECK(cudaGetLastError());

    kernel_histogram<<<blocks_hist, threads, 0, stream>>>(d_pixels, image_size, d_hist);
    CUDA_CHECK(cudaGetLastError());

    kernel_scan_hist<<<1, 256, 0, stream>>>(d_hist, d_cdf_min);
    CUDA_CHECK(cudaGetLastError());

    kernel_equalize<<<blocks, threads, 0, stream>>>(d_pixels, image_size, d_hist, d_cdf_min);
    CUDA_CHECK(cudaGetLastError());
}
