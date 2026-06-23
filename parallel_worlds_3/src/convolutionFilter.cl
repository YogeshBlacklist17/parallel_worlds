__kernel void convolve(
    __global unsigned char *inImg,
    __global unsigned char *outImg,
    __constant float *filterMatrix,
    unsigned int w,
    unsigned int h)
{
    int x = get_global_id(0);
    int y = get_global_id(1);

    if (x < 1 || y < 1 || x >= w-1 || y >= h-1) {
        if (x < w && y < h)
            outImg[x + y*w] = 0;
        return;
    }

    float sum = 0.0f;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            float pixel = (float) inImg[(x+dx) + (y+dy)*w];
            float weight = filterMatrix[(dy+1)*3 + (dx+1)];
            sum += pixel * weight;
        }
    }

    // clamp to valid byte range and write output
    sum = fabs(sum);
    if (sum > 255.0f) sum = 255.0f;
    outImg[x + y*w] = (unsigned char) sum;
}