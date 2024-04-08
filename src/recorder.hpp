#pragma once

#include <string>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <opencv2/core.hpp>

class Recorder {
private:
    bool isRecording;
    cv::VideoWriter videoWriter;
    std::ofstream csvFile;
    cv::Mat lastFrame;
    int videoCounter;
    int imageCounter;
    int frameCounter;

public:
    Recorder() : isRecording(false), videoCounter(0), imageCounter(0) {}

    void startRecord(double fps) {
        isRecording = true;
        std::stringstream ss;
        ss << "recording_" << std::setw(5) << std::setfill('0') << videoCounter++;
        std::string mp4_filename = ss.str() + ".mp4";
        videoWriter.open(mp4_filename, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, cv::Size(lastFrame.cols, lastFrame.rows));
        std::string csv_filename = ss.str() + ".csv";
        csvFile.open(csv_filename);
        csvFile << "frame,steering,forward,reverse\n";
        frameCounter = 0;
    }

    void stopRecord() {
        isRecording = false;
        videoWriter.release();
        csvFile.close();
    }

    void takeImage() {
        std::stringstream ss;
        ss << "image_" << std::setw(4) << std::setfill('0') << imageCounter++ << ".png";
        std::string filename = ss.str();
        cv::imwrite(filename, lastFrame);
    }

    void provideFrame(const cv::Mat& frame, float steering_angle, float forward, float reverse) {
        lastFrame = frame.clone();
        if (isRecording) {
            videoWriter.write(frame);
            csvFile << std::fixed << std::setprecision(3) << frameCounter << "," << steering_angle << "," << forward << "," << reverse << "\n";
            frameCounter++;
        }
    }

    void provideFrame(const cv::Mat& frame) {
        provideFrame(frame, 0, 0,0);
    }

    bool isRecordingVideo() {
        return isRecording;
    }
};


