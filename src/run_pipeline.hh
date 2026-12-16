#pragma once

#include "fix_cpu.cuh"
#include "image.hh"
#include "pipeline.hh"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <omp.h>

inline void fix_image_reference(Image& image)
{
    fix_image_cpu(image);
    const int image_size = image.width * image.height;
    image.to_sort.total = std::reduce(image.buffer, image.buffer + image_size, 0ULL);
}

inline Image deep_copy(const Image& image)
{
    Image copy = image;
    copy.buffer = static_cast<int*>(malloc(image.size() * sizeof(int)));
    std::memcpy(copy.buffer, image.buffer, image.size() * sizeof(int));
    return copy;
}

inline bool same_result(const Image& cpu, const Image& gpu)
{
    const int image_size = cpu.width * cpu.height;
    for (int i = 0; i < image_size; ++i)
    {
        if (cpu.buffer[i] != gpu.buffer[i])
        {
            std::cerr << "[FAIL] Image #" << cpu.to_sort.id << " pixel " << i
                      << " : CPU=" << cpu.buffer[i] << " GPU=" << gpu.buffer[i] << std::endl;
            return false;
        }
    }
    if (cpu.to_sort.total != gpu.to_sort.total)
    {
        std::cerr << "[FAIL] Image #" << cpu.to_sort.id << " total : CPU="
                  << cpu.to_sort.total << " GPU=" << gpu.to_sort.total << std::endl;
        return false;
    }
    return true;
}

inline float elapsed_ms(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
}

template <typename Worker>
int run_pipeline(int argc, char* argv[])
{
    const std::string images_dir = argc > 1 ? argv[1] : "../images";
    if (!std::filesystem::is_directory(images_dir))
    {
        std::cerr << "Dossier introuvable : " << images_dir << std::endl;
        return 1;
    }

    std::cout << "File loading..." << std::endl;
    std::vector<std::string> filepaths;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(images_dir))
        if (entry.is_regular_file())
            filepaths.emplace_back(entry.path());

    if (filepaths.empty())
    {
        std::cerr << "Aucune image dans " << images_dir << std::endl;
        return 1;
    }

    Pipeline pipeline(filepaths);
    const int nb_images = pipeline.images.size();

    int max_size = 0;
    std::vector<Image> references(nb_images);
    for (int i = 0; i < nb_images; ++i)
    {
        references[i] = deep_copy(pipeline.images[i]);
        max_size = std::max(max_size, pipeline.images[i].size());
    }

    const int nb_workers = std::min(nb_images, omp_get_max_threads());
    std::vector<Worker> workers(nb_workers);
    for (auto& worker : workers)
        worker.create(max_size);

    std::cout << "Done, starting compute" << std::endl;
    std::vector<Image> images(nb_images);

    auto start = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic) num_threads(nb_workers)
    for (int i = 0; i < nb_images; ++i)
    {
        images[i] = pipeline.get_image(i);
        workers[omp_get_thread_num()].fix_image(images[i]);
    }
    const float gpu_ms = elapsed_ms(start);

    for (auto& worker : workers)
        worker.destroy();

    start = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < nb_images; ++i)
        fix_image_reference(references[i]);
    const float cpu_ms = elapsed_ms(start);

    int nb_ok = 0;
    for (int i = 0; i < nb_images; ++i)
        nb_ok += same_result(references[i], images[i]);

    std::vector<int> order(nb_images);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&images](int a, int b) {
        return images[a].to_sort.total < images[b].to_sort.total;
    });

    for (int i : order)
    {
        const int id = images[i].to_sort.id;
        std::cout << "Image #" << id << " total : " << images[i].to_sort.total << std::endl;
        images[i].write("Image#" + std::to_string(id) + ".pgm");
    }

    std::cout << "GPU == CPU : " << nb_ok << "/" << nb_images << " images" << std::endl;
    std::cout << "CPU : " << cpu_ms << " ms  |  GPU (avec copies) : " << gpu_ms << " ms" << std::endl;

    for (int i = 0; i < nb_images; ++i)
    {
        images[i].free_buffer();
        free(references[i].buffer);
    }

    return nb_ok == nb_images ? 0 : 1;
}
