// Test compaction et scan -> compaction GPU == compaction CPU ?

#include "cuda_error_checking.cuh"
#include "image.hh"

#include <chrono>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <vector>

void compact_gpu(int* in, int* out, int n, cudaStream_t stream);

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

// gpu_ms : temps de compact_gpu seul (sans les copies CPU <-> GPU)
std::vector<int> compact_gpu_host(const std::vector<int>& data, float& gpu_ms)
{
    const int n = data.size();
    int *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, data.data(), n * sizeof(int), cudaMemcpyHostToDevice));

    // Échauffement : le 1er appel paie l'initialisation de l'allocateur
    compact_gpu(d_in, d_out, n, 0);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    compact_gpu(d_in, d_out, n, 0);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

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
        img.free_buffer();

        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> cpu = compact_cpu(data);
        auto t1 = std::chrono::steady_clock::now();
        float cpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

        float gpu_ms = 0;
        std::vector<int> gpu = compact_gpu_host(data, gpu_ms);

        bool same = std::equal(cpu.begin(), cpu.begin() + image_size, gpu.begin());
        std::cout << (same ? "[OK]   " : "[FAIL] ") << entry.path().filename()
                  << "  CPU : " << cpu_ms << " ms  |  GPU : " << gpu_ms << " ms"
                  << "  (x" << cpu_ms / gpu_ms << ")" << std::endl;
    }
}
