#ifndef CONVOLUTIONFILTER_HPP_
#define CONVOLUTIONFILTER_HPP_

#include "ImageFilter.hpp"

class ConvolutionFilter : public ImageFilter {
private:
    cl::Buffer filterBuffer; // holds the 9 matrix values on the GPU

public:
    ConvolutionFilter(const DeviceInterface& dev,
                      std::string programText,
                      std::string kernelName,
                      unsigned int dIn,
                      unsigned int dOut,
                      bool buildKernelFromFile = true)
        : ImageFilter(dev, programText, kernelName, dIn, dOut, buildKernelFromFile)
    {
        // allocate constant buffer for 9 floats once at startup
        filterBuffer = cl::Buffer(
            deviceInterface.getContext(),
            CL_MEM_READ_ONLY,
            9 * sizeof(float),
            NULL,
            &errorCode
        );
        CHECK_ERROR(errorCode);
    }

    // call this to upload a new matrix to the GPU before running
    void setFilter(float* matrix) {
        SAFE_CALL(deviceInterface.getQueue().enqueueWriteBuffer(
            filterBuffer, CL_TRUE, 0, 9 * sizeof(float), matrix
        ));
    }

    void operator()(unsigned char* input, unsigned char* output,
                    unsigned int currWidth, unsigned int currHeight)
    {
        unsigned int bytesIn  = currWidth * currHeight * depthIn;
        unsigned int bytesOut = currWidth * currHeight * depthOut;
        resizeBuffers(currWidth, currHeight);

        setArg(0, inputBuffer);
        setArg(1, outputBuffer);
        setArg(2, filterBuffer);   // the matrix
        setArg(3, currWidth);
        setArg(4, currHeight);

        SAFE_CALL(deviceInterface.getQueue().enqueueWriteBuffer(
            inputBuffer, CL_TRUE, 0, bytesIn, input));

        SAFE_CALL(deviceInterface.getQueue().enqueueNDRangeKernel(
            kernel,
            cl::NullRange,
            cl::NDRange(currWidth, currHeight),
            cl::NullRange));

        SAFE_CALL(deviceInterface.getQueue().finish());

        SAFE_CALL(deviceInterface.getQueue().enqueueReadBuffer(
            outputBuffer, CL_TRUE, 0, bytesOut, output));
    }
};

#endif