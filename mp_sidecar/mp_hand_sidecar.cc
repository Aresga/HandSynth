// mp_hand_sidecar.cc
// Bazel-built MediaPipe hand-tracking sidecar.
// Reads webcam frames, runs MediaPipe HandLandmarker, emits one NDJSON line
// per frame to stdout. cv_synth reads this via popen().
//
// Build (from ~/mediapipe root after `cp -r mp_sidecar ~/mediapipe/`):
//   bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 //mp_sidecar:mp_hand_sidecar
//
// Usage:
//   ./bazel-bin/mp_sidecar/mp_hand_sidecar <model.task> [camera_idx] [num_hands]
//
// Env:
//   GLOG_logtostderr=1   redirect MediaPipe/glog output to stderr

// ---- MediaPipe Tasks API ----
// Bazel sets -iquote . (workspace root), so paths are relative to ~/mediapipe/
// DO NOT prefix with "mediapipe/" — that is not in any include search path.
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/cc/vision/core/running_mode.h"
#include "mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker.h"
#include "mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker_result.h"
#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"

// ---- OpenCV (provided by //third_party:opencv via linux_opencv external) ----
#include <opencv2/opencv.hpp>

#include <cstring>
#include <iostream>
#include <string>

using ::mediapipe::tasks::core::BaseOptions;
using ::mediapipe::tasks::vision::core::RunningMode;
using ::mediapipe::tasks::vision::hand_landmarker::HandLandmarker;
using ::mediapipe::tasks::vision::hand_landmarker::HandLandmarkerOptions;

static std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '"')  out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else           out += c;
    }
    return out;
}

int main(int argc, char** argv) {
    const std::string modelPath = (argc > 1) ? argv[1] : "models/hand_landmarker.task";
    const int cameraIdx  = (argc > 2) ? std::stoi(argv[2]) : 0;
    const int numHands   = (argc > 3) ? std::stoi(argv[3]) : 2;
    const int capWidth   = 640;
    const int capHeight  = 480;

    std::cerr << "[sidecar] model=" << modelPath
              << " camera=" << cameraIdx
              << " num_hands=" << numHands << "\n";

    // ---- Build HandLandmarker ----
    HandLandmarkerOptions opts;
    opts.base_options.model_asset_path = modelPath;
    opts.running_mode = RunningMode::IMAGE;
    opts.num_hands    = numHands;

    auto landmarkerOr = HandLandmarker::CreateFromOptions(opts);
    if (!landmarkerOr.ok()) {
        std::cerr << "[sidecar] Failed to create HandLandmarker: "
                  << landmarkerOr.status().message() << "\n";
        return 1;
    }
    auto landmarker = std::move(landmarkerOr.value());
    std::cerr << "[sidecar] HandLandmarker ready\n";

    // ---- Open camera ----
    cv::VideoCapture cap(cameraIdx, cv::CAP_V4L2);
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH,  capWidth);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, capHeight);
    cap.set(cv::CAP_PROP_FPS, 30);

    if (!cap.isOpened()) {
        std::cerr << "[sidecar] Cannot open camera " << cameraIdx << "\n";
        return 1;
    }
    std::cerr << "[sidecar] Camera open at " << capWidth << "x" << capHeight << "\n";

    // Line-buffered stdout so cv_synth reads frames immediately via popen.
    std::cout.setf(std::ios::unitbuf);

    cv::Mat frame, rgb;
    long long frameId = 0;

    while (true) {
        cap >> frame;
        if (frame.empty()) continue;

        cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);

        auto imageFrame = std::make_shared<mediapipe::ImageFrame>(
            mediapipe::ImageFormat::SRGB,
            rgb.cols, rgb.rows,
            mediapipe::ImageFrame::kDefaultAlignmentBoundary
        );
        std::memcpy(imageFrame->MutablePixelData(), rgb.data,
                    rgb.total() * rgb.elemSize());
        mediapipe::Image mpImage(imageFrame);

        auto resultOr = landmarker->Detect(mpImage);
        if (!resultOr.ok()) {
            std::cout << "{\"frame_id\":" << frameId++
                      << ",\"hands\":[]}\n";
            continue;
        }

        const auto& result = resultOr.value();

        std::cout << "{\"frame_id\":" << frameId++
                  << ",\"hands\":[";

        const size_t nd = result.hand_landmarks.size();
        for (size_t h = 0; h < nd; ++h) {
            const auto& lms = result.hand_landmarks[h];

            std::string label = "Unknown";
            float score = 0.f;
            if (h < result.handedness.size() &&
                !result.handedness[h].empty()) {
                label = result.handedness[h][0].category_name();
                score = result.handedness[h][0].score();
            }

            if (h > 0) std::cout << ",";
            std::cout << "{\"label\":\"" << jsonEscape(label) << "\""
                      << ",\"score\":"  << score
                      << ",\"landmarks\":[";

            for (size_t i = 0; i < lms.size(); ++i) {
                if (i > 0) std::cout << ",";
                std::cout << "{\"x\":" << lms[i].x()
                          << ",\"y\":" << lms[i].y()
                          << ",\"z\":" << lms[i].z() << "}";
            }
            std::cout << "]}";
        }
        std::cout << "]}\n";
    }

    return 0;
}
