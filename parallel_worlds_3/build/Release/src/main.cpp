#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <iostream>

#include "OpenCLInterface.hpp"
#include "EffectFilter.hpp"
#include "ConvolutionFilter.hpp"   // NEW
#include "filters.h"               // NEW

DeviceInterface defaultDevice(CL_DEVICE_TYPE_GPU);
ImageFilter greyFilter(defaultDevice, "src/greyImageFilters.cl", "grey", 3, 1, true);
ConvolutionFilter convFilter(defaultDevice, "src/convolutionFilter.cl", "convolve", 1, 1, true); // NEW — replaces sobelFilter
EffectFilter effectFilter(defaultDevice, "src/effectFilter.cl", "effectFilter", 3, 1, 3, true);

int main(int argc, const char** argv) {
    cv::VideoCapture capture(0);
    cv::Mat frame;

    bool cameraOn = capture.isOpened();
    if (cameraOn) {
        if (!capture.read(frame)) exit(3);
    } else {
        std::cerr << "No camera detected" << std::endl;
        frame = cv::imread("preview.png");
        if (frame.data == NULL) exit(3);
    }

    const unsigned int w = frame.cols;
    const unsigned int h = frame.rows;

    cv::Mat convertedFrame(h, w, CV_8UC1);
    cv::Mat edgeFrame(h, w, CV_8UC1);
    cv::Mat effectFrame(h, w, CV_8UC3);

    cv::namedWindow("preview", 0);
    cv::namedWindow("converted", 0);
    cv::namedWindow("edge", 0);
    cv::namedWindow("effect", 0);

    // load Sobel as the default filter at startup
    convFilter.setFilter(FILTER_SOBEL);
    std::cout << "Active filter: Sobel (press S/G/P/E to switch)" << std::endl;

    char key;
    while ((key = (char)cv::waitKey(10)) <= -1 ||
           key == 's' || key == 'g' || key == 'p' || key == 'e') {

        // handle key switches
        if (key == 's') {
            convFilter.setFilter(FILTER_SOBEL);
            std::cout << "Switched to: Sobel" << std::endl;
        } else if (key == 'g') {
            convFilter.setFilter(FILTER_GAUSSIAN);
            std::cout << "Switched to: Gaussian blur" << std::endl;
        } else if (key == 'p') {
            convFilter.setFilter(FILTER_SHARPEN);
            std::cout << "Switched to: Sharpen" << std::endl;
        } else if (key == 'e') {
            convFilter.setFilter(FILTER_EMBOSS);
            std::cout << "Switched to: Emboss" << std::endl;
        }

        if (cameraOn && !capture.read(frame)) exit(3);

        greyFilter(frame.data, convertedFrame.data, w, h);
        convFilter(convertedFrame.data, edgeFrame.data, w, h);  // NEW
        effectFilter(frame.data, edgeFrame.data, effectFrame.data, w, h, 90);

        cv::imshow("preview", frame);
        cv::imshow("converted", convertedFrame);
        cv::imshow("edge", edgeFrame);
        cv::imshow("effect", effectFrame);
    }

    cv::destroyAllWindows();
    return 0;
}