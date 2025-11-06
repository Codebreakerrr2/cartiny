//
// Created by USMAN AMINI on 05.11.25.
//
#pragma once
#include "nn_runtime.hpp"
#include <opencv2/dnn.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <cstring>

class NNOpenCV : public NNRuntime {
private:
    cv::dnn::Net net;
    cv::Size inputSize = cv::Size(640, 640);

public:
    int loadModel(const std::string& path) override;
    int run(float* outputBuffer, cv::Mat image) override;
    cv::Size getInputSize() override;
};
