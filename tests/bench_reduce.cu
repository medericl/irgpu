#include "cuda_error_checking.cuh"
#include "reduce.cuh"

#include <algorithm>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

__global__ void reduce_v1_atomic(const int* pixels, int n, unsigned long long* total)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n)
        atomicAdd(total, static_cast<unsigned long long>(pixels[gid]));
}

__global__ void reduce_v2_shared(const int* pixels, int n, unsigned long long* total)
{
    __shared__ int sh[256];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    sh[tid] = gid < n ? pixels[gid] : 0;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2)
    {
        if (tid < offset)
            sh[tid] += sh[tid + offset];
        __syncthreads();
    }
    if (tid == 0)
        atomicAdd(total, static_cast<unsigned long long>(sh[0]));
}

__global__ void reduce_v3_local_sum(const int* pixels, int n, unsigned long long* total)
{
    __shared__ int sh[256];
    const int tid = threadIdx.x;
    int sum = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x)
        sum += pixels[i];
    sh[tid] = sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2)
    {
        if (tid < offset)
            sh[tid] += sh[tid + offset];
        __syncthreads();
    }
    if (tid == 0)
        atomicAdd(total, static_cast<unsigned long long>(sh[0]));
}

__device__ int shuffle_reduce(int val)
{
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(~0, val, offset);
    return val;
}

__global__ void reduce_v4_shuffle(const int* pixels, int n, unsigned long long* total)
{
    __shared__ int sh[8];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    int sum = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        sum += pixels[i];
    sum = shuffle_reduce(sum);
    if (lane == 0)
        sh[warp] = sum;
    __syncthreads();
    if (warp == 0)
    {
        sum = shuffle_reduce(lane < 8 ? sh[lane] : 0);
        if (lane == 0)
            atomicAdd(total, static_cast<unsigned long long>(sum));
    }
}

int main()
{
    const int n = 2560 * 1286;
    std::vector<int> data(n);
    for (int i = 0; i < n; ++i)
        data[i] = (i * 37LL) % 256;
    const unsigned long long expected = std::reduce(data.begin(), data.end(), 0ULL);

    int* d_pixels;
    unsigned long long* d_total;
    CUDA_CHECK(cudaMalloc(&d_pixels, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_total, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpy(d_pixels, data.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int blocks = (n + 255) / 256;
    const std::vector<std::pair<std::string, std::function<void()>>> versions = {
        {"v1 atomic par pixel        ", [&] { reduce_v1_atomic<<<blocks, 256>>>(d_pixels, n, d_total); }},
        {"v2 shared memory           ", [&] { reduce_v2_shared<<<blocks, 256>>>(d_pixels, n, d_total); }},
        {"v3 + somme locale          ", [&] { reduce_v3_local_sum<<<256, 256>>>(d_pixels, n, d_total); }},
        {"v4 + warp shuffle          ", [&] { reduce_v4_shuffle<<<256, 256>>>(d_pixels, n, d_total); }},
        {"v5 + int4, sans shared mem ", [&] { reduce_gpu(d_pixels, n, d_total, 0); }},
    };

    const int warmup = 20;
    const int runs = 101;
    std::vector<std::vector<float>> times(versions.size());
    std::vector<bool> ok(versions.size(), true);
    for (int r = 0; r < warmup + runs; ++r)
    {
        for (size_t v = 0; v < versions.size(); ++v)
        {
            float ms = 0;
            unsigned long long total = 0;
            CUDA_CHECK(cudaMemset(d_total, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaEventRecord(start));
            versions[v].second();
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            CUDA_CHECK(cudaMemcpy(&total, d_total, sizeof(total), cudaMemcpyDeviceToHost));
            ok[v] = ok[v] && total == expected;
            if (r >= warmup)
                times[v].push_back(ms);
        }
    }

    bool all_ok = true;
    for (size_t v = 0; v < versions.size(); ++v)
    {
        std::sort(times[v].begin(), times[v].end());
        std::cout << (ok[v] ? "[OK]   " : "[FAIL] ") << versions[v].first << times[v][runs / 2]
                  << " ms (mediane)" << std::endl;
        all_ok = all_ok && ok[v];
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_pixels));
    CUDA_CHECK(cudaFree(d_total));
    return all_ok ? 0 : 1;
}
