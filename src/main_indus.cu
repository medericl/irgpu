#include "cuda_error_checking.cuh"
#include "run_pipeline.hh"

#include <cub/device/device_histogram.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>

#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>

#include <climits>

#include <nvtx3/nvtx3.hpp>

struct IsNotGarbage
{
    __host__ __device__ bool operator()(int pixel) const { return pixel != -27; }
};

struct FixPixel
{
    __host__ __device__ int operator()(int pixel, int i) const
    {
        switch (i % 4)
        {
        case 0: return pixel + 1;
        case 1: return pixel - 5;
        case 2: return pixel + 3;
        default: return pixel - 8;
        }
    }
};

struct ZeroToMax
{
    __host__ __device__ int operator()(int v) const { return v == 0 ? INT_MAX : v; }
};

struct Equalize
{
    const int* cdf;
    const int* cdf_min;
    int image_size;

    __device__ int operator()(int pixel) const
    {
        const int denom = image_size - *cdf_min;
        if (denom <= 0)
            return pixel;
        return static_cast<int>(roundf(((cdf[pixel] - *cdf_min) / static_cast<float>(denom)) * 255.0f));
    }
};

struct Worker
{
    cudaStream_t stream;
    int* d_in;
    int* d_out;
    int* d_hist;
    int* d_cdf_min;
    int* d_nb_selected;
    unsigned long long* d_total;
    unsigned long long* h_total;
    void* d_temp;
    std::size_t temp_size = 1 << 20;

    void create(int max_size)
    {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(&d_in, max_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_out, max_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hist, 256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cdf_min, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_nb_selected, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_total, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMallocHost(&h_total, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_temp, temp_size));
    }

    void destroy()
    {
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_hist));
        CUDA_CHECK(cudaFree(d_cdf_min));
        CUDA_CHECK(cudaFree(d_nb_selected));
        CUDA_CHECK(cudaFree(d_total));
        CUDA_CHECK(cudaFreeHost(h_total));
        CUDA_CHECK(cudaFree(d_temp));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    template <typename CubCall>
    void run_cub(CubCall call)
    {
        std::size_t needed = 0;
        CUDA_CHECK(call(nullptr, needed));
        if (needed > temp_size)
        {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(d_temp));
            CUDA_CHECK(cudaMalloc(&d_temp, needed));
            temp_size = needed;
        }
        CUDA_CHECK(call(d_temp, needed));
    }

    void fix_image(Image& image)
    {
        nvtx3::scoped_range range{"fix_image_indus"};
        const int size = image.size();
        const int image_size = image.width * image.height;
        const auto policy = thrust::cuda::par_nosync.on(stream);

        CUDA_CHECK(cudaMemcpyAsync(d_in, image.buffer, size * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));

        run_cub([&](void* temp, std::size_t& bytes) {
            return cub::DeviceSelect::If(temp, bytes, d_in, d_out, d_nb_selected, size,
                                         IsNotGarbage{}, stream);
        });

        thrust::transform(policy, d_out, d_out + image_size, thrust::counting_iterator<int>(0),
                          d_out, FixPixel{});

        run_cub([&](void* temp, std::size_t& bytes) {
            return cub::DeviceHistogram::HistogramEven(temp, bytes, d_out, d_hist, 257, 0, 256,
                                                       image_size, stream);
        });

        run_cub([&](void* temp, std::size_t& bytes) {
            return cub::DeviceScan::InclusiveSum(temp, bytes, d_hist, d_hist, 256, stream);
        });

        const auto cdf_non_zero = thrust::make_transform_iterator(d_hist, ZeroToMax{});
        run_cub([&](void* temp, std::size_t& bytes) {
            return cub::DeviceReduce::Min(temp, bytes, cdf_non_zero, d_cdf_min, 256, stream);
        });

        thrust::transform(policy, d_out, d_out + image_size, d_out,
                          Equalize{d_hist, d_cdf_min, image_size});

        run_cub([&](void* temp, std::size_t& bytes) {
            return cub::DeviceReduce::Sum(temp, bytes, d_out, d_total, image_size, stream);
        });

        CUDA_CHECK(cudaMemcpyAsync(image.buffer, d_out, image_size * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_total, d_total, sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        image.to_sort.total = *h_total;
    }
};

int main(int argc, char* argv[])
{
    return run_pipeline<Worker>(argc, argv);
}
