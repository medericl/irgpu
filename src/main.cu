#include "image.hh"
#include "pipeline.hh"
#include "fix_cpu.cuh"

#include <vector>
#include <iostream>
#include <algorithm>
#include <string>
#include <filesystem>
#include <numeric>

#include <nvtx3/nvtx3.hpp>

int main(int argc, char* argv[])
{
    // -- Pipeline initialization

    std::cout << "File loading..." << std::endl;

    // - Get file paths

    using recursive_directory_iterator = std::filesystem::recursive_directory_iterator;
    std::vector<std::string> filepaths;
    const std::string images_dir = argc > 1 ? argv[1] : "../images";
    for (const auto& dir_entry : recursive_directory_iterator(images_dir))
        if (dir_entry.is_regular_file())
            filepaths.emplace_back(dir_entry.path());

    // - Init pipeline object

    Pipeline pipeline(filepaths);

    // -- Main loop containing image retring from pipeline and fixing

    const int nb_images = pipeline.images.size();
    std::vector<Image> images(nb_images);

    // - One CPU thread is launched for each image

    std::cout << "Done, starting compute" << std::endl;

    #pragma omp parallel for
    for (int i = 0; i < nb_images; ++i)
    {
        // DONE : make it GPU compatible (aka faster)
        // You will need to copy images one by one on the GPU
        // You can store the images the way you want on the GPU
        // But you should treat the pipeline as a pipeline :
        // You *must not* copy all the images and only then do the computations
        // You must get the image from the pipeline as they arrive and launch computations right away
        // There are still ways to speeds this process of course
        images[i] = pipeline.get_image(i);
        fix_image_cpu(images[i]);
    }

    std::cout << "Done with compute, starting stats" << std::endl;

    // -- All images are now fixed : compute stats (total then sort)

    // - First compute the total of each image

    // DONE : make it GPU compatible (aka faster)
    // You can use multiple CPU threads for your GPU version using openmp or not
    // Up to you :)
    #pragma omp parallel for
    for (int i = 0; i < nb_images; ++i)
    {
        auto& image = images[i];
        const int image_size = image.width * image.height;
        image.to_sort.total = std::reduce(image.buffer, image.buffer + image_size, 0ULL);
    }

    // - All totals are known, sort images accordingly (OPTIONAL)
    // Moving the actual images is too expensive, sort image indices instead
    // Copying to an id array and sort it instead

    // DONE OPTIONAL : for you GPU version you can store it the way you want
    // But just like the CPU version, moving the actual images while sorting will be too slow
    std::vector<int> order(nb_images);
    std::iota(order.begin(), order.end(), 0);

    // TODO OPTIONAL : make it GPU compatible (aka faster)
    std::sort(order.begin(), order.end(), [&images](int a, int b) {
        return images[a].to_sort.total < images[b].to_sort.total;
    });

    // DONE : Test here that you have the same results
    // You can compare visually and should compare image vectors values and "total" values
    // If you did the sorting, check that the ids are in the same order
    for (int i : order)
    {
        const int id = images[i].to_sort.id;
        std::cout << "Image #" << id << " total : " << images[i].to_sort.total << std::endl;
        images[i].write("Image#" + std::to_string(id) + ".pgm");
    }

    std::cout << "Done, the internet is safe now :)" << std::endl;

    // Cleaning
    // DONE : Don't forget to update this if you change allocation style
    for (int i = 0; i < nb_images; ++i)
        images[i].free_buffer();

    return 0;
}
