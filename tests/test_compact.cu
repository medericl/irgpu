// Test compaction et scan -> compaction GPU == compaction CPU ?

#include "cuda_error_checking.cuh"
#include "image.hh"

#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <vector>

void compact_gpu(const int* in, int* out, int n, cudaStream_t stream);

std::vector<int> compact_cpu(std::vector<int> data)
{
    std::vector<int> predicate(data.size(), 0);
    for (size_t i = 0; i < data.size(); ++i)
        if (data[i] != -27)
            predicate[i] = 1;
    std::exclusive_scan(predicate.begin(), predicate.end(), predicate.begin(), 0);
    for (size_t i = 0; i < data.size(); ++i)
        if (data[i] != -27)
            data[predicate[i]] = data[i];
    return data;
}

std::vector<int> compact_gpu_host(const std::vector<int>& data)
{
    const int n = data.size();
    int *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, data.data(), n * sizeof(int), cudaMemcpyHostToDevice));

    compact_gpu(d_in, d_out, n, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> result(n);
    CUDA_CHECK(cudaMemcpy(result.data(), d_out, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return result;
}

int main()
{
    for (const auto& entry : std::filesystem::directory_iterator("../images"))
    {
        Image img(entry.path());
        std::vector<int> data(img.buffer, img.buffer + img.size());
        const int image_size = img.width * img.height;

        std::vector<int> cpu = compact_cpu(data);
        std::vector<int> gpu = compact_gpu_host(data);

        bool same = std::equal(cpu.begin(), cpu.begin() + image_size, gpu.begin());
        if (same)
            std::cout << "[OK] " << entry.path().filename() << std::endl;
        else
            std::cout << "[FAIL] " << entry.path().filename() << std::endl;
    }
}
