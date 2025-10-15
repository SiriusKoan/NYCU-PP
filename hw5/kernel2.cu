#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void mandelKernel(float lowerX,
                            float lowerY,
                            float stepX,
                            float stepY,
                            int* img,
                            int resX,
                            int maxIterations,
                            size_t pitch) {
    // To avoid error caused by the floating number, use the following pseudo code
    //
    // float x = lowerX + thisX * stepX;
    // float y = lowerY + thisY * stepY;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    float x = lowerX + i * stepX;
    float y = lowerY + j * stepY;

    float z_re = x;
    float z_im = y;

    int iteration = 0;
    float new_re, new_im;
    while (z_re * z_re + z_im * z_im <= 4 && iteration < maxIterations) {
        new_re = z_re * z_re - z_im * z_im;
        new_im = 2 * z_re * z_im;
        z_re = x + new_re;
        z_im = y + new_im;
        iteration++;
    }

    int* row = (int*)((char*)img + j * pitch);
    row[i] = iteration;
}

// Host front-end function that allocates the memory and launches the GPU kernel
void hostFE (float upperX, float upperY, float lowerX, float lowerY, int* img, int resX, int resY, int maxIterations)
{
    // Use cudaHostAlloc to allocate the host memory, and use cudaMallocPitch to allocate GPU memory
    float stepX = (upperX - lowerX) / resX;
    float stepY = (upperY - lowerY) / resY;

    int* img_dev;
    int* img_host;
    size_t pitch;

    cudaHostAlloc((void**)&img_host, resX * resY * sizeof(int), cudaHostAllocDefault);
    cudaMallocPitch((void**)&img_dev, &pitch, resX * sizeof(int), resY);

    dim3 dimBlock(16, 16);
    dim3 dimGrid(resX / dimBlock.x, resY / dimBlock.y);
    mandelKernel<<<dimGrid, dimBlock>>>(lowerX, lowerY, stepX, stepY, img_dev, resX, maxIterations, pitch);

    cudaMemcpy2D(img_host, resX * sizeof(int), img_dev, pitch, resX * sizeof(int), resY, cudaMemcpyDeviceToHost);
    memcpy(img, img_host, resX * resY * sizeof(int));

    cudaFreeHost(img_host);
    cudaFree(img_dev);
}
