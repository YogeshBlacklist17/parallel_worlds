#ifndef FILTERS_H
#define FILTERS_H

float FILTER_SOBEL[9] = {
    -1, 0, 1,
    -2, 0, 2,
    -1, 0, 1
};

float FILTER_GAUSSIAN[9] = {
    0.0625f, 0.125f, 0.0625f,
    0.125f,  0.25f,  0.125f,
    0.0625f, 0.125f, 0.0625f
};

float FILTER_SHARPEN[9] = {
     0, -1,  0,
    -1,  5, -1,
     0, -1,  0
};

float FILTER_EMBOSS[9] = {
    -2, -1, 0,
    -1,  1, 1,
     0,  1, 2
};

#endif