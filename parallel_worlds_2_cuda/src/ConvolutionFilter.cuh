#pragma once

// Reads 9 floats from a text file (3 per row) into kernel[9].
// Prints the loaded matrix to stdout.
// Returns true on success, false if file missing or malformed.
bool loadFilterFromFile(const char *filename, float kernel[9]);

// Uploads kernel[9] to GPU constant memory, then runs the
// 3x3 convolution on a greyscale image (1 byte per pixel).
// d_in / d_out are device pointers, w/h are image dimensions.
void launchConvolution(const unsigned char *d_in,
                             unsigned char *d_out,
                             unsigned int   w,
                             unsigned int   h,
                       const float          kernel[9]);
