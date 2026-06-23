#include "ConvolutionFilter.cuh"
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <cmath>

// 3x3 filter matrix stored in constant memory.
// Constant memory is cached and broadcast to all threads efficiently -
// ideal here because every thread reads the same 9 weights.
__constant__ float d_kernel[9];

// ---------------------------------------------------------------------------
// Convolution kernel - one thread per output pixel.
// Each thread loops over the 3x3 neighbourhood and accumulates
// weight * pixel for all 9 neighbours.
// Border pixels are set to 0 because their neighbourhood goes out of bounds.
// ---------------------------------------------------------------------------
__global__ void convolutionKernel(const unsigned char *inImg,
                                        unsigned char *outImg,
                                        unsigned int   w,
                                        unsigned int   h)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    // border pixels: no valid 3x3 neighbourhood -> black
    if (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
        outImg[x + y * w] = 0;
        return;
    }

    // convolution loop: 3x3 neighbourhood
    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            float pixel  = (float)inImg[(x + kx) + (y + ky) * w];
            float weight = d_kernel[(ky + 1) * 3 + (kx + 1)];
            sum += weight * pixel;
        }
    }

    // clamp to [0, 255]
    outImg[x + y * w] = (unsigned char)(fminf(fmaxf(sum, 0.0f), 255.0f));
}

// ---------------------------------------------------------------------------
// Host launcher: uploads the kernel matrix to constant memory, then
// launches convolutionKernel with 16x16 thread blocks.
// ---------------------------------------------------------------------------
void launchConvolution(const unsigned char *d_in,
                             unsigned char *d_out,
                             unsigned int   w,
                             unsigned int   h,
                       const float          kernel[9])
{
    // copy filter weights to GPU constant memory (same 9 values for all threads)
    cudaMemcpyToSymbol(d_kernel, kernel, 9 * sizeof(float));

    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    convolutionKernel<<<grid, block>>>(d_in, d_out, w, h);
    cudaDeviceSynchronize();
}

// ---------------------------------------------------------------------------
// Reads 9 floats from a text file into kernel[9].
// Format: 9 floats separated by whitespace (spaces or newlines), 3 per row.
// ---------------------------------------------------------------------------
bool loadFilterFromFile(const char *filename, float kernel[9])
{
    std::ifstream f(filename);
    if (!f.is_open()) {
        std::cerr << "Could not open filter file: " << filename << std::endl;
        return false;
    }
    for (int i = 0; i < 9; i++) {
        if (!(f >> kernel[i])) {
            std::cerr << "Filter file too short, expected 9 values: "
                      << filename << std::endl;
            return false;
        }
    }
    std::cout << "Loaded filter from " << filename << ":\n";
    for (int i = 0; i < 9; i++) {
        std::cout << kernel[i] << "\t";
        if (i % 3 == 2) std::cout << "\n";
    }
    return true;
}
