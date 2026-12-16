#pragma once

#include <cuda_runtime.h>

void reduce_gpu(const int* d_pixels, int n, unsigned long long* d_total, cudaStream_t stream = 0);
