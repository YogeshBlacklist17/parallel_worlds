#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <iostream>

#include "OpenCLInterface.hpp"
#include "EffectFilter.hpp"
#include "ConvolutionFilter.hpp"
#include "filters.h"

DeviceInterface defaultDevice(CL_DEVICE_TYPE_GPU);
ImageFilter greyFilter(defaultDevice, "src/greyImageFilters.cl", "grey", 3, 1, true);
ConvolutionFilter convFilter(defaultDevice, "src/convolutionFilter.cl", "convolve", 1, 1, true);
EffectFilter effectFilter(defaultDevice, "src/effectFilter.cl", "effectFilter", 3, 1, 3, true);

int main(int argc, const char** argv) {

    cv::VideoCapture capture(0);
    cv::Mat frame;

    bool cameraOn = capture.isOpened();
    if (cameraOn) {
        if (!capture.read(frame))
            exit(3);
    } else {
        std::cerr << "No camera detected" << std::endl;
        frame = cv::imread("preview.png");
        if (frame.data == NULL)
            exit(3);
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
    std::cout << "------------------------------" << std::endl;
    std::cout << "GPU Convolution Engine running" << std::endl;
    std::cout << "  S = Sobel edge detection"     << std::endl;
    std::cout << "  G = Gaussian blur"            << std::endl;
    std::cout << "  P = Sharpen"                  << std::endl;
    std::cout << "  E = Emboss"                   << std::endl;
    std::cout << "  Q or ESC = Quit"              << std::endl;
    std::cout << "------------------------------" << std::endl;
    std::cout << "Active: Sobel" << std::endl;

    while (true) {

        // wait 10ms for a keypress — returns -1 if none
        int keycode = cv::waitKey(10);
        char key = (char)keycode;

        // quit on Escape or Q
        if (key == 27 || key == 'q' || key == 'Q')
            break;

        // switch filter on keypress
        if (key == 's' || key == 'S') {
            convFilter.setFilter(FILTER_SOBEL);
            std::cout << "Active: Sobel edge detection" << std::endl;
        }
        else if (key == 'g' || key == 'G') {
            convFilter.setFilter(FILTER_GAUSSIAN);
            std::cout << "Active: Gaussian blur" << std::endl;
        }
        else if (key == 'p' || key == 'P') {
            convFilter.setFilter(FILTER_SHARPEN);
            std::cout << "Active: Sharpen" << std::endl;
        }
        else if (key == 'e' || key == 'E') {
            convFilter.setFilter(FILTER_EMBOSS);
            std::cout << "Active: Emboss" << std::endl;
        }

        // read next camera frame
        if (cameraOn && !capture.read(frame))
            exit(3);

        // run the three GPU kernels
        greyFilter(frame.data, convertedFrame.data, w, h);
        convFilter(convertedFrame.data, edgeFrame.data, w, h);
        effectFilter(frame.data, edgeFrame.data, effectFrame.data, w, h, 90);

        // display all four windows
        cv::imshow("preview", frame);
        cv::imshow("converted", convertedFrame);
        cv::imshow("edge", edgeFrame);
        cv::imshow("effect", effectFrame);
    }

    cv::destroyAllWindows();
    return 0;
}