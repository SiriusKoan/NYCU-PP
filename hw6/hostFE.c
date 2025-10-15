#include <stdio.h>
#include <stdlib.h>
#include "hostFE.h"
#include "helper.h"

void hostFE(int filterWidth, float *filter, int imageHeight, int imageWidth,
            float *inputImage, float *outputImage, cl_device_id *device,
            cl_context *context, cl_program *program)
{
    cl_int status;
    int filterSize = filterWidth * filterWidth;
    int imageSize = imageHeight * imageWidth;
    cl_command_queue commandQueue = clCreateCommandQueue(*context, *device, 0, &status);

    // Create buffers
    cl_mem filterBuffer = clCreateBuffer(*context, CL_MEM_READ_ONLY,
                                         filterSize * sizeof(float), NULL, &status);
    cl_mem inputImageBuffer = clCreateBuffer(*context, CL_MEM_READ_ONLY,
                                             imageSize * sizeof(float), NULL, &status);
    cl_mem outputImageBuffer = clCreateBuffer(*context, CL_MEM_WRITE_ONLY,
                                              imageSize * sizeof(float), NULL, &status);

    // Write data to buffers
    status = clEnqueueWriteBuffer(commandQueue, filterBuffer, CL_TRUE, 0,
                                  filterSize * sizeof(float), filter, 0, NULL, NULL);
    status = clEnqueueWriteBuffer(commandQueue, inputImageBuffer, CL_TRUE, 0,
                                  imageSize * sizeof(float), inputImage, 0, NULL, NULL);

    // Set kernel arguments
    cl_kernel kernel = clCreateKernel(*program, "convolution", &status);
    status = clSetKernelArg(kernel, 0, sizeof(cl_mem), &filterBuffer);
    status = clSetKernelArg(kernel, 1, sizeof(cl_int), &filterWidth);
    status = clSetKernelArg(kernel, 2, sizeof(cl_mem), &inputImageBuffer);
    status = clSetKernelArg(kernel, 3, sizeof(cl_int), &imageHeight);
    status = clSetKernelArg(kernel, 4, sizeof(cl_int), &imageWidth);
    status = clSetKernelArg(kernel, 5, sizeof(cl_mem), &outputImageBuffer);

    // Execute the kernel
    // size_t globalWorkSize[2] = {imageHeight, imageWidth};
    // size_t localWorkSize[2] = {8, 8};
    // status = clEnqueueNDRangeKernel(commandQueue, kernel, 2, NULL,
    //                                 globalWorkSize, localWorkSize, 0, NULL, NULL);
    size_t global_size = imageSize;
    size_t local_size = 64;
    status = clEnqueueNDRangeKernel(commandQueue, kernel, 1, NULL,
                                    &global_size, &local_size, 0, NULL, NULL);

    // Read the output back to host memory
    status = clEnqueueReadBuffer(commandQueue, outputImageBuffer, CL_TRUE, 0,
                                 imageSize * sizeof(float), outputImage, 0, NULL, NULL);

    // Free OpenCL resources
    status = clReleaseKernel(kernel);
    status = clReleaseCommandQueue(commandQueue);
    status = clReleaseMemObject(filterBuffer);
    status = clReleaseMemObject(inputImageBuffer);
    status = clReleaseMemObject(outputImageBuffer);
}