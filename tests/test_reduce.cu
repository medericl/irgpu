#include "cuda_error_checking.cuh"
#include "image.hh"
#include "reduce.cuh"

#include <chrono>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

unsigned long long reduce_gpu_host(const std::vector<int>& data, float& gpu_ms)
{
    const int n = data.size();
    int* d_pixels = nullptr;
    unsigned long long* d_total;
    CUDA_CHECK(cudaMalloc(&d_total, sizeof(unsigned long long)));
    if (n > 0)
    {
        CUDA_CHECK(cudaMalloc(&d_pixels, n * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_pixels, data.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    }

    reduce_gpu(d_pixels, n, d_total, 0);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    reduce_gpu(d_pixels, n, d_total, 0);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    unsigned long long total;
    CUDA_CHECK(cudaMemcpy(&total, d_total, sizeof(total), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_pixels));
    CUDA_CHECK(cudaFree(d_total));
    return total;
}

bool check_case(const std::string& label, const std::vector<int>& data)
{
    auto t0 = std::chrono::steady_clock::now();
    const unsigned long long cpu = std::reduce(data.begin(), data.end(), 0ULL);
    auto t1 = std::chrono::steady_clock::now();
    const float cpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    float gpu_ms = 0;
    const unsigned long long gpu = reduce_gpu_host(data, gpu_ms);

    const bool same = cpu == gpu;
    std::cout << (same ? "[OK]   " : "[FAIL] ") << label
              << "  total CPU : " << cpu << "  GPU : " << gpu
              << "  |  CPU : " << cpu_ms << " ms  GPU : " << gpu_ms << " ms" << std::endl;
    return same;
}

int main(int argc, char** argv)
{
    bool all_ok = true;

    for (int n : {0, 1, 31, 32, 33, 255, 256, 257, 65535, 65536, 65537, 1000003})
    {
        std::vector<int> data(n);
        for (int i = 0; i < n; ++i)
            data[i] = (i * 37LL) % 256;
        all_ok &= check_case("n=" + std::to_string(n), data);
    }

    all_ok &= check_case("total > 2^32", std::vector<int>(20000000, 255));

    const std::filesystem::path img_dir = argc > 1 ? argv[1] : "../images";
    if (std::filesystem::is_directory(img_dir))
    {
        for (const auto& entry : std::filesystem::directory_iterator(img_dir))
        {
            Image img(entry.path());
            std::vector<int> data;
            data.reserve(img.size());
            for (int i = 0; i < img.size(); ++i)
                if (img.buffer[i] != -27)
                    data.push_back(img.buffer[i]);
            img.free_buffer();
            all_ok &= check_case(entry.path().filename().string(), data);
        }
    }
    else
        std::cout << "Pas d'images dans " << img_dir << ", tests synthetiques seulement" << std::endl;

    return all_ok ? 0 : 1;
}
