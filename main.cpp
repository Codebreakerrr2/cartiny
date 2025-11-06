#include <iostream>
#include <cstdlib>
#include <memory>
#include <algorithm>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "helpers.hpp"
#include "nv.hpp" // also includes imgui

#include "logger.hpp"
#include "recorder.hpp"

#include "provider.hpp"
#include "backends/provider/file_image_provider.hpp"
#include "backends/provider/file_video_provider.hpp"
#include "backends/provider/tinycar_provider.hpp"

#include "nn_runtime.hpp"
#include "backends/nn/nn_coreml.hpp"
#include "nn_wrappers/nn_opencv.h"

#include "viewcontroller/tinycar_viewcontroller.hpp"

bool getEnv(const std::string& key) {
    const char* value = std::getenv(key.c_str());
    return value != nullptr && std::string(value) == "1";
}

enum class ProviderType {
    IMAGE,
    VIDEO,
    TINYCAR
};
ProviderType providerType;

cv::Scalar channel_color_lookup[] = {
    cv::Scalar(0x01, 0x01, 0xFF),  // outer
    cv::Scalar(0x01, 0x9F, 0xFF),  // middle
    cv::Scalar(0x01, 0x5F, 0x33),  // guide
    cv::Scalar(0x01, 0xEB, 0xFF),  // solid
    cv::Scalar(0xFF, 0x24, 0x01),  // hold
    cv::Scalar(0xFF, 0xAC, 0x66),  // zebra
    cv::Scalar(0x01, 0x01, 0x01)   // last color
};

typedef struct {
    cv::Size inputSize;
    float* nnOutputRawBuffer; // pointer to a possibly used buffer
    std::vector<cv::Mat> outputMats; // vector for output images
    uint8_t nOutputMats; // number of elements in outputMats array
} nn_config_t;

///////// PROPERTIES
// --- YOLO ---
std::shared_ptr<NNRuntime> yoloRuntime;
std::shared_ptr<nn_config_t> yoloConfig;

struct BoundingBox {
    int x, y, width, height;
    std::string label;
    float confidence;
};

std::shared_ptr<Provider> imageProvider;
std::shared_ptr<NNRuntime> nnRuntime;
std::shared_ptr<nn_config_t> nnConfig;
std::shared_ptr<Recorder> recorder;
std::shared_ptr<Tinycar> tinycar;

// view controller
std::unique_ptr<TinycarViewController> tinycarViewController;
//yolo Parser
#include <vector>
#include <string>
#include <opencv2/core.hpp>
#include <algorithm>
#include <iostream>



/**
 * Parser für YOLO-Ausgaben, der direkt mit Klassennamen arbeitet.
 * @param output Zeiger auf den YOLO-Ausgabe-Array
 * @param numBoxes Anzahl der Bounding-Box-Vorschläge
 * @param numClasses Anzahl der Klassen
 * @param frameSize Größe des Originalframes (zur Skalierung der Boxen)
 * @param confThreshold Mindest-Schwelle für Score
 * @param classNames Liste der Klassennamen, die berücksichtigt werden sollen
 * @return Vektor von BoundingBox-Objekten
 */
std::vector<BoundingBox> parseYoloOutputWithNames(
    float* output, int numBoxes, int numClasses, cv::Size frameSize,
    float confThreshold,
    const std::vector<std::string>& classNames
) {
    std::vector<BoundingBox> boxes;

    for (int i = 0; i < numBoxes; i++) {
        float* boxData = output + i * (5 + numClasses); // x, y, w, h, conf, class scores
        float conf = boxData[4];
        if (conf < confThreshold) continue;

        // Finde die Klasse mit höchster Wahrscheinlichkeit
        int classId = 0;
        float maxClassProb = 0;
        for (int c = 0; c < numClasses; c++) {
            if (boxData[5 + c] > maxClassProb) {
                maxClassProb = boxData[5 + c];
                classId = c;
            }
        }

        float score = conf * maxClassProb;
        if (score < confThreshold) continue;

        // Bounding Box: von center zu top-left
        int x = static_cast<int>(boxData[0] - boxData[2] / 2);
        int y = static_cast<int>(boxData[1] - boxData[3] / 2);
        int w = static_cast<int>(boxData[2]);
        int h = static_cast<int>(boxData[3]);

        // Auf Frame-Größe clippen
        x = std::max(0, std::min(x, frameSize.width - 1));
        y = std::max(0, std::min(y, frameSize.height - 1));
        w = std::min(w, frameSize.width - x);
        h = std::min(h, frameSize.height - y);

        // Wenn die Klasse in classNames enthalten ist, speichern
        if (classId < classNames.size()) {
            boxes.push_back({x, y, w, h, classNames[classId], score});
        }
    }

    return boxes;
}



char* getCmdOption(char ** begin, char ** end, const std::string& option) {
    char** itr = std::find(begin, end, option);
    if (itr != end && ++itr != end) {
        return *itr;
    }
    return 0;
}

bool cmdOptionExists(char** begin, char** end, const std::string& option) {
    return std::find(begin, end, option) != end;
}

int prepareNNRuntime(std::shared_ptr<nn_config_t> config) {
    cv::Size inputSize = nnRuntime->getInputSize();
    if (inputSize.width <= 0 || inputSize.height <= 0) {
        Logger::error("Invalid input size width: " + std::to_string(inputSize.width) + " height: " + std::to_string(inputSize.height));
        return EXIT_FAILURE;
    }
    Logger::info("Input size: " + std::to_string(inputSize.width) + "x" + std::to_string(inputSize.height));
    config->inputSize = inputSize;
    config->nOutputMats = 7;

    // allocate output buffer
    config->nnOutputRawBuffer = new float[config->nOutputMats * inputSize.width * inputSize.height];
    config->outputMats = std::vector<cv::Mat>(config->nOutputMats);
    for (int i = 0; i < 7; i++) {
        config->outputMats[i] = cv::Mat(inputSize, CV_8UC1);
    }
    return 0;
}

int parseProcessArguments(int argc, char** argv) {
    // print help
    if (cmdOptionExists(argv, argv + argc, "-h") || cmdOptionExists(argv, argv + argc, "--help")) {
        std::cout << "Usage: " << argv[0] << "-t <hostname/ip> -m <model> -f <file>" << std::endl;
        std::cout << "Options:" << std::endl;
        std::cout << "  -f <file>           Path to image or video file (offline testing)" << std::endl;
        std::cout << "  -m <model>          Path to model file" << std::endl;
        std::cout << "  -t <hostname/ip>    Hostname of tinycar" << std::endl;
        std::cout << "  -h                  Show this help" << std::endl;
        std::cout << "  -yolo <model>       Path to Model file yolo, must be .onnx, otherwise change the Wrapper ""nn_opencv""!!" << std::endl;
        return EXIT_FAILURE;
    }
    // YOLO-Modell laden
    char* yolo_model_path = getCmdOption(argv, argv + argc, "-yolo");
    if (yolo_model_path) {
        std::string model_file = yolo_model_path;
        std::string ext = model_file.substr(model_file.find_last_of(".") + 1);
        if (ext == "mlmodel" || ext == "mlpackage" || ext == "onnx") {
            Logger::info("Using YOLO model");

            if (ext == "onnx") {
                // OpenCV DNN backend verwenden
                yoloRuntime = std::make_shared<NNOpenCV>();
            } else {
                // CoreML Backend verwenden
                yoloRuntime = std::make_shared<NNCoreML>();
            }

            if (yoloRuntime->loadModel(model_file) < 0) {
                Logger::error("Could not load YOLO model");
                return EXIT_FAILURE;
            }

            yoloConfig = std::make_shared<nn_config_t>();
            yoloConfig->inputSize = yoloRuntime->getInputSize();
        } else {
            Logger::error("YOLO model file extension not supported");
            return EXIT_FAILURE;
        }

    }


    ///// set provider
    // parse image or video file (offline testing)
    char* file_path = getCmdOption(argv, argv + argc, "-f");
    if (file_path) {
        std::string file_path_str = std::string(file_path);
        std::string extension = file_path_str.substr(file_path_str.find_last_of(".") + 1);
        if (extension == "mp4") {
            Logger::info("Using Video as provider backend");
            imageProvider = std::make_shared<FileVideoProvider>(file_path_str);
            providerType = ProviderType::VIDEO;
        } else {
            Logger::info("Using Image as provider backend");
            imageProvider = std::make_shared<FileImageProvider>(file_path_str);
            providerType = ProviderType::IMAGE;
        }
    } else {
        // set tinycar provider if no file is provided
        Logger::info("Using Tinycar as provider backend");
        char* host = getCmdOption(argv, argv + argc, "-t");
        if (host) {
            tinycar = std::make_shared<Tinycar>(std::string(host));
            imageProvider = std::make_shared<TinycarProvider>(tinycar);
            providerType = ProviderType::TINYCAR;
        } else {
            tinycar = std::make_shared<Tinycar>("localhost");
            imageProvider = std::make_shared<TinycarProvider>(tinycar);
            providerType = ProviderType::TINYCAR;
        }
    }

    // parse model file
    char* model_path = getCmdOption(argv, argv + argc, "-m");
    if (model_path) {
        std::string model_file = std::string(model_path);
        std::string model_file_extension = model_file.substr(model_file.find_last_of(".") + 1);
        if (model_file_extension == "mlmodel" || model_file_extension == "mlpackage") {
            Logger::info("Using CoreML as NN backend");
            nnRuntime = std::make_shared<NNCoreML>();
        } else {
            Logger::error("Model file extension not supported: " + model_file_extension);
            return EXIT_FAILURE;
        }
        // if nnRuntime is set, load model_file
        if (nnRuntime != nullptr) {
            if (nnRuntime->loadModel(model_file) < 0) {
                Logger::error("Could not load model: " + std::string(model_file));
                return EXIT_FAILURE;
            }
            if (prepareNNRuntime(nnConfig) != 0) {
                return EXIT_FAILURE;
            }
        }
    }

    return 0;
}

int main(int argc, char** argv) {

    // create window
    auto window = initGui("tinycar_esp_runtime");
    nv::DrawList::getInstance().loadState();

    recorder = std::make_shared<Recorder>();
    nnConfig = std::make_shared<nn_config_t>();

    if (parseProcessArguments(argc, argv) != 0) {
        return EXIT_FAILURE;
    }

    if (providerType == ProviderType::TINYCAR) {
        tinycarViewController = std::make_unique<TinycarViewController>(tinycar);
    }
    // only used for video provider
    int currentPlaybackSliderPosition = 0;

    // welche Klasse yolo boundboxen soll
    std::vector<std::string> allowedClasses = {
        "person", "bicycle", "car", "motorbike", "aeroplane",
        "bus", "train", "truck", "boat", "traffic light"
    };




// main loop
// Loop sections: Tinycar Control, Video Playback Control, NN Execution + YOLO Fusion
while (!glfwWindowShouldClose(window)) {
    frameStart();

    cv::Mat image;
    if (imageProvider->getImage(image)) {
        currentPlaybackSliderPosition++;
        if (tinycarViewController != nullptr) {
            recorder->provideFrame(image, tinycarViewController->getSteering(),
                                   tinycarViewController->getForward(), tinycarViewController->getReverse());
        } else {
            recorder->provideFrame(image);
        }

        nv::imshow("tinycar_image:input", image);

        cv::Mat displayImage = image.clone();

        // ---------------------------
        // YOLO INFERENCE
        // ---------------------------


       if (yoloRuntime) {
    cv::Mat yoloInput;
    cv::resize(image, yoloInput, yoloConfig->inputSize);

    // Forward Pass
    std::vector<float> outputBuffer(84 * 8400);  // YOLOv8 typical output shape
;
    if (yoloRuntime->run(outputBuffer.data(), yoloInput) >= 0) {

        // In Matrix konvertieren
        cv::Mat output(1, static_cast<int>(outputBuffer.size()), CV_32F, outputBuffer.data());

        // YOLOv8 Output: [1, 84, 8400]
        int dims = 3;
        int sizes[] = {1, 84, 8400};
        output = output.reshape(1, 84);
        cv::Mat transposed;
        cv::transpose(output, transposed); // [8400, 84]

        std::vector<cv::Rect> boxes;
        std::vector<float> confidences;
        std::vector<int> classIds;

        for (int i = 0; i < transposed.rows; i++) {
            float* data = transposed.ptr<float>(i);
            float x = data[0];
            float y = data[1];
            float w = data[2];
            float h = data[3];

            cv::Mat scores = transposed.row(i).colRange(4, 84);
            cv::Point classIdPoint;
            double confidence;
            minMaxLoc(scores, 0, &confidence, 0, &classIdPoint);

            if (confidence > 0.3) {
                int left = int((x - 0.5 * w) * image.cols / 640);
                int top = int((y - 0.5 * h) * image.rows / 640);
                int width = int(w * image.cols / 640);
                int height = int(h * image.rows / 640);

                boxes.push_back(cv::Rect(left, top, width, height));
                confidences.push_back((float)confidence);
                classIds.push_back(classIdPoint.x);
            }
        }

        // NMS
        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, confidences, 0.5, 0.4, indices);

        for (int idx : indices) {
            cv::Rect box = boxes[idx];
            std::string label = allowedClasses[std::min(classIds[idx], (int)allowedClasses.size() - 1)];
            float confidence = confidences[idx];

            cv::rectangle(displayImage, box, cv::Scalar(0, 255, 0), 2);
            cv::putText(displayImage,
                        label + " " + cv::format("%.2f", confidence),
                        cv::Point(box.x, box.y - 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(0, 255, 0), 1);
        }

    }
}


        // ---------------------------
        // SEGMENTATION NN INFERENCE
        // ---------------------------
        if (nnRuntime != nullptr) {
            cv::Mat input;
            {
                PROFILE_SCOPE("nn_preprocessing");
                cv::resize(image, input, nnConfig->inputSize);

                nv::imshow("nn:preprocessed", input);
            }

            {
                PROFILE_SCOPE("nn_inference");
                if (nnRuntime->run(nnConfig->nnOutputRawBuffer, input) < 0) {
                    Logger::error("Could not run segmentation model");
                    return EXIT_FAILURE;
                }
            }

            {
                PROFILE_SCOPE("nn_output_merge");
                cv::Mat combined(nnConfig->inputSize, CV_8UC3, cv::Scalar(0, 0, 0));
                for (int c = 0; c < 7; c++) {
                    int y = 0;
                    for (int i = c; i < 7 * nnConfig->inputSize.width * nnConfig->inputSize.height; i += 7) {
                        nnConfig->outputMats[c].data[y] = nnConfig->nnOutputRawBuffer[i] * 255;
                        y++;
                    }
                    cv::Mat mask;
                    cv::threshold(nnConfig->outputMats[c], mask, 150, 255, cv::THRESH_BINARY);
                    combined.setTo(channel_color_lookup[c], mask);
                }

                cv::resize(combined, combined, image.size());
                cv::addWeighted(displayImage, 0.7, combined, 0.3, 0, displayImage);
            }
        }

        // ---------------------------
        // SHOW RESULT
        // ---------------------------
        nv::imshow("Fusion Output (YOLO + NN)", displayImage);
    }

    bool reset = false;

    // ---------------------------
    // CONFIG PANEL (same as before)
    // ---------------------------
    ImGui::Begin("Config");
    ImGui::SeparatorText("Recorder");
    if (recorder->isRecordingVideo()) {
        ImGui::Text("Recording...");
        if (ImGui::Button("Stop Recording")) recorder->stopRecord();
    } else {
        ImGui::Text("Not Recording");
        if (ImGui::Button("Start Recording")) recorder->startRecord(imageProvider->getFPS());
    }
    ImGui::SameLine();
    if (ImGui::Button("Save Image")) recorder->takeImage();

    // Video control
    if (providerType == ProviderType::VIDEO) {
        ImGui::SeparatorText("Video Playback Control");
        auto videoProvider = std::static_pointer_cast<FileVideoProvider>(imageProvider);
        int frameCount = videoProvider->getVideoLength();
        if (ImGui::Button("Play")) videoProvider->resume();
        ImGui::SameLine();
        if (ImGui::Button("Pause")) videoProvider->stop();
        if (ImGui::SliderInt("Timeline", &currentPlaybackSliderPosition, 0, frameCount))
            videoProvider->gotoFrame(currentPlaybackSliderPosition);
    }

    // Tinycar control
    if (providerType == ProviderType::TINYCAR) {
        tinycarViewController->readGamepadInput();
        tinycarViewController->sendControlMessage();
        tinycarViewController->show();
    }

    ImGui::SeparatorText("Image Viewer");
    if (ImGui::Button("reset zoom")) reset = true;
    ImGui::End();

    nv::showProfiler();
    ImVec2 contentPos;
    if (nv::renderImageviewers(contentPos, reset)) {
        std::cout << "click on: (" << contentPos.x << ", " << contentPos.y << ")" << std::endl;
    }

    frameEnd(window);
}

// save debug annotation states
nv::DrawList::getInstance().saveState();
ImGui_ImplOpenGL3_Shutdown();
ImGui_ImplGlfw_Shutdown();
ImGui::DestroyContext();

glfwDestroyWindow(window);
glfwTerminate();
return 0;
}