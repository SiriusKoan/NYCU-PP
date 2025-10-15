__kernel void convolution(
    __global float *filter,
    int filterWidth,
    __global float *inputImage,
    int imageHeight,
    int imageWidth,
    __global float *outputImage
    ) 
{
    int index = get_global_id(0);
    int x = index % imageWidth;
    int y = index / imageWidth;
    int halffilterSize = filterWidth / 2;
    float sum = 0.0f;
    for (int i = -halffilterSize; i <= halffilterSize; i++) {
        for (int j = -halffilterSize; j <= halffilterSize; j++) {
            if (x + i >= 0 && x + i < imageWidth &&
                y + j >= 0 && y + j < imageHeight) {
                float a = inputImage[(y + j) * imageWidth + (x + i)];
                float b = filter[(j + halffilterSize) * filterWidth + (i + halffilterSize)];
                if (a == 0 || b == 0) {
                    continue;
                }
                sum += a * b;
            }
        }
    }
    outputImage[x + y * imageWidth] = sum;
}
