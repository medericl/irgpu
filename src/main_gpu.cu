#include "cuda_error_checking.cuh"
#include "equalize.cuh"
#include "reduce.cuh"
#include "run_pipeline.hh"

#include <nvtx3/nvtx3.hpp>

void compact_gpu(int* in, int* out, int n, cudaStream_t stream);

struct Worker
{
    cudaStream_t stream;
    int* d_in;
    int* d_out;
    int* d_hist;
    int* d_cdf_min;
    unsigned long long* d_total;
    unsigned long long* h_total;

    void create(int max_size)
    {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(&d_in, max_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_out, max_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hist, 256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cdf_min, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_total, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMallocHost(&h_total, sizeof(unsigned long long)));
    }

    void destroy()
    {
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_hist));
        CUDA_CHECK(cudaFree(d_cdf_min));
        CUDA_CHECK(cudaFree(d_total));
        CUDA_CHECK(cudaFreeHost(h_total));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    void fix_image(Image& image)
    {
        nvtx3::scoped_range range{"fix_image_gpu"};
        const int image_size = image.width * image.height;

        CUDA_CHECK(cudaMemcpyAsync(d_in, image.buffer, image.size() * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));

        compact_gpu(d_in, d_out, image.size(), stream);
        equalize_gpu(d_out, image_size, d_hist, d_cdf_min, stream);
        reduce_gpu(d_out, image_size, d_total, stream);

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
