// Test egalisation : map + histogramme + scan + egalisation -> GPU == CPU ?

#include "cuda_error_checking.cuh"
#include "equalize.cuh"
#include "image.hh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <vector>

void equalize_cpu(std::vector<int>& buf)
{
    const int image_size = static_cast<int>(buf.size());

    for (int i = 0; i < image_size; ++i)
    {
        if (i % 4 == 0)
            buf[i] += 1;
        else if (i % 4 == 1)
            buf[i] -= 5;
        else if (i % 4 == 2)
            buf[i] += 3;
        else if (i % 4 == 3)
            buf[i] -= 8;
    }

    std::array<int, 256> histo;
    histo.fill(0);
    for (int i = 0; i < image_size; ++i)
        ++histo[buf[i]];

    std::inclusive_scan(histo.begin(), histo.end(), histo.begin());

    auto first_non_zero = std::find_if(histo.begin(), histo.end(), [](auto v) { return v != 0; });
    const int cdf_min = *first_non_zero;

    std::transform(buf.begin(), buf.end(), buf.begin(),
        [image_size, cdf_min, &histo](int pixel)
        {
            return static_cast<int>(std::roundf(((histo[pixel] - cdf_min) / static_cast<float>(image_size - cdf_min)) * 255.0f));
        });
}

std::vector<int> equalize_gpu_host(const std::vector<int>& input, float& gpu_ms)
{
    const int n = static_cast<int>(input.size());
    int *d_pixels, *d_hist, *d_cdf_min;
    CUDA_CHECK(cudaMalloc(&d_pixels, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_hist, 256 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cdf_min, sizeof(int)));

    // Échauffement
    CUDA_CHECK(cudaMemcpy(d_pixels, input.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    equalize_gpu(d_pixels, n, d_hist, d_cdf_min, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(d_pixels, input.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    equalize_gpu(d_pixels, n, d_hist, d_cdf_min, 0);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::vector<int> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), d_pixels, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_pixels));
    CUDA_CHECK(cudaFree(d_hist));
    CUDA_CHECK(cudaFree(d_cdf_min));
    return out;
}

bool check_case(const std::string& label, const std::vector<int>& input)
{
    std::vector<int> cpu = input;
    auto t0 = std::chrono::steady_clock::now();
    equalize_cpu(cpu);
    auto t1 = std::chrono::steady_clock::now();
    float cpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    float gpu_ms = 0.0f;
    std::vector<int> gpu = equalize_gpu_host(input, gpu_ms);

    bool same = (cpu == gpu);
    if (!same)
    {
        for (size_t i = 0; i < cpu.size(); ++i)
        {
            if (cpu[i] != gpu[i])
            {
                std::cerr << "  Mismatch at " << i << ": CPU=" << cpu[i] << " GPU=" << gpu[i] << std::endl;
                break;
            }
        }
    }
    std::cout << (same ? "[OK]   " : "[FAIL] ") << label
              << "  CPU : " << cpu_ms << " ms  |  GPU : " << gpu_ms << " ms"
              << "  (x" << cpu_ms / gpu_ms << ")" << std::endl;
    return same;
}

int main(int argc, char** argv)
{
    bool all_ok = true;

    for (int n : {17, 256, 1024, 1 << 20})
    {
        std::vector<int> synth(n);
        for (int i = 0; i < n; ++i)
            synth[i] = 10 + ((i * 37) % 230);
        all_ok &= check_case("synthetic_n=" + std::to_string(n), synth);
    }

    std::filesystem::path img_dir = (argc > 1) ? argv[1] : "../images";
    if (std::filesystem::exists(img_dir) && std::filesystem::is_directory(img_dir))
    {
        for (const auto& entry : std::filesystem::directory_iterator(img_dir))
        {
            if (!entry.is_regular_file())
                continue;
            Image img(entry.path());
            const int image_size = img.width * img.height;
            std::vector<int> compacted;
            compacted.reserve(image_size);
            for (int i = 0; i < img.size(); ++i)
                if (img.buffer[i] != -27)
                    compacted.push_back(img.buffer[i]);
            img.free_buffer();
            all_ok &= check_case(entry.path().filename().string(), compacted);
        }
    }

    return all_ok ? 0 : 1;
}
