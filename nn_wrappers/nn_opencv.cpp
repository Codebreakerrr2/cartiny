//
// Created by USMAN AMINI on 05.11.25.
//

#include "nn_opencv.h"
int NNOpenCV::loadModel(const std::string& path) {
    try {
        net = cv::dnn::readNetFromONNX(path);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error loading ONNX model: " << e.what() << std::endl;
        return -1;
    }
}

int NNOpenCV::run(float* outputBuffer, cv::Mat image) {
    if (net.empty()) return -1;
    cv::Mat blob;
    cv::dnn::blobFromImage(image, blob, 1/255.0, inputSize, cv::Scalar(), true, false);
    net.setInput(blob);
    cv::Mat output = net.forward();
    std::memcpy(outputBuffer, output.ptr<float>(), output.total() * sizeof(float));
    return 0;
}

cv::Size NNOpenCV::getInputSize() {
    return inputSize;
}
