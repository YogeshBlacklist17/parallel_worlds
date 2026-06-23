#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <algorithm>

#include "CUDAInterface.hpp"
#include "GreyFilter.hpp"
#include "SobelFilter.hpp"
#include "ConvolutionFilter.cuh"

GreyFilter greyFilter(3,1);
SobelFilter sobelFilter(1, 1);


__host__ int main(int argc, const char** argv) {
	cv::VideoCapture capture(0); //0=default, -1=any camera, 1..99=your camera
	cv::Mat frame;

	bool cameraOn = capture.isOpened() && false;
	if (cameraOn) {
		if (!capture.read(frame))
			exit(3);
	} else {
		std::cerr << "No camera detected" << std::endl;
		frame = cv::imread("preview.png");
		if(frame.data == NULL)
			exit(3);
	}

	const unsigned int w = frame.cols;
	const unsigned int h = frame.rows;

	// load convolution filter from text file at startup
	float kernelMatrix[9];
	if (!loadFilterFromFile("filters/blur.txt", kernelMatrix)) {
		// fallback: identity filter - passes the image through unchanged
		float identity[9] = {0,0,0, 0,1,0, 0,0,0};
		std::copy(identity, identity + 9, kernelMatrix);
	}

	// resulting image after conversion is greyscale
	cv::Mat convertedFrame(h, w, CV_8UC1);

	// resulting image after sobelColor is color
	cv::Mat edgeFrame(h, w, CV_8UC1);

	// output image for convolution result (greyscale, same size as input)
	cv::Mat convFrame(h, w, CV_8UC1);

	// GPU buffers for convolution (allocated once, reused every frame)
	unsigned char *d_greyIn  = nullptr;
	unsigned char *d_convOut = nullptr;
	cudaMalloc(&d_greyIn,  w * h);
	cudaMalloc(&d_convOut, w * h);

	cv::namedWindow("preview", 0);
	cv::namedWindow("converted", 0);
	cv::namedWindow("convolution", 0);

	while (((char)cv::waitKey(10)) <= -1) {
		if (cameraOn && !capture.read(frame))
			exit(3);

		greyFilter(frame.data, convertedFrame.data, w, h);
		sobelFilter(convertedFrame.data, convertedFrame.data, w, h,.5f);

		// upload greyscale frame to GPU, run convolution, download result
		cudaMemcpy(d_greyIn, convertedFrame.data, w * h, cudaMemcpyHostToDevice);
		launchConvolution(d_greyIn, d_convOut, w, h, kernelMatrix);
		cudaMemcpy(convFrame.data, d_convOut, w * h, cudaMemcpyDeviceToHost);

		// show the result
		cv::imshow("preview", frame);
		cv::imshow("converted", convertedFrame);
		cv::imshow("convolution", convFrame);
	}

	cv::destroyWindow("preview");
	cv::destroyWindow("converted");
	cv::destroyWindow("convolution");

	cudaFree(d_greyIn);
	cudaFree(d_convOut);

	return 0;
}
