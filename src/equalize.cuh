#pragma once

#include <cuda_runtime.h>

// Applique la map (+1, -5, +3, -8), calcule l'histogramme (256 bins),
// fait le scan inclusif + cdf_min, puis egalise d_pixels en place.
// d_hist : buffer GPU de 256 ints ; d_cdf_min : buffer GPU de 1 int.
void equalize_gpu(int* d_pixels, int image_size, int* d_hist, int* d_cdf_min, cudaStream_t stream = 0);
