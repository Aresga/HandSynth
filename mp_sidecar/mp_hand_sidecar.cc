// mp_hand_sidecar.cc
// Bazel-built MediaPipe hand-tracking sidecar.
// Reads webcam frames, runs MediaPipe HandLandmarker, emits one NDJSON line
// per frame to stdout. cv_synth reads this via popen().
//
// Build (from ~/mediapipe repo root):
//   bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 //mp_sidecar:mp_hand_sidecar
//
// Run:
//   GLOG_logtostderr=1 ./bazel-bin/mp_sidecar/mp_hand_sidecar
//   GLOG_logtostderr=1 ./bazel-bin/mp_sidecar/mp_hand_sidecar --model=/path/to/hand_landmarker.task

#include <mediapipe/tasks/cc/core/base_options.h>
#include <mediapipe/tasks/cc/vision/core/running_mode.h>
#include <mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker.h>
#include <mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker_result.h>
#include <mediapipe/framework/formats/image.h>
#include <mediapipe/framework/formats/image_frame.h>
#include <mediapipe/framework/formats/image_frame_opencv.h>

#include <absl/flags/flag.h>
#include <absl/flags/parse.h>

#include <opencv2/opencv.hpp>

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

ABSL_FLAG(std::string, model, "models/hand_landmarker.task",
          "Path to hand_landmarker.task model file");
ABSL_FLAG(int, camera, 0, "Camera device index (default 0)");
ABSL_FLAG(int, width, 640, "Capture width");
ABSL_FLAG(int, height, 480, "Capture height");
ABSL_FLAG(int, num_hands, 2, "Maximum number of hands to track");

using ::mediapipe::tasks::core::BaseOptions;
using ::mediapipe::tasks::vision::core::RunningMode;
using ::mediapipe::tasks::vision::hand_landmarker::HandLandmarker;
using ::mediapipe::tasks::vision::hand_landmarker::HandLandmarkerOptions;

static std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else out += c;
    }
    return out;
}

int main(int argc, char** argv) {
    absl::ParseCommandLine(argc, argv);

    const std::string modelPath = absl::GetFlag(FLAGS_model);
    const int cameraIdx        = absl::GetFlag(FLAGS_camera);
    const int capWidth         = absl::GetFlag(FLAGS_width);
    const int capHeight        = absl::GetFlag(FLAGS_height);
    const int numHands         = absl::GetFlag(FLAGS_num_hands);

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
    std::cerr << "[sidecar] HandLandmarker ready: " << modelPath << "\n";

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

    // Disable stdout buffering so cv_synth reads lines immediately.
    std::cout.setf(std::ios::unitbuf);

    cv::Mat frame, rgb;
    long long frameId = 0;

    while (true) {
        cap >> frame;
        if (frame.empty()) continue;

        cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);

        // Wrap in mediapipe::Image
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
            // Emit empty frame so consumer stays in sync.
            std::cout << "{\"frame_id\":" << frameId++
                      << ",\"hands\":[]}\n";
            continue;
        }

        const auto& result = resultOr.value();

        // ---- Emit NDJSON ----
        std::cout << "{\"frame_id\":" << frameId++
                  << ",\"hands\":[";

        const size_t numDetected = result.hand_landmarks.size();
        for (size_t h = 0; h < numDetected; ++h) {
            const auto& lms = result.hand_landmarks[h];

            std::string label = "Unknown";
            if (h < result.handedness.size() &&
                !result.handedness[h].empty()) {
                label = result.handedness[h][0].category_name();
            }
            float score = 0.0f;
            if (h < result.handedness.size() &&
                !result.handedness[h].empty()) {
                score = result.handedness[h][0].score();
            }

            if (h > 0) std::cout << ",";
            std::cout << "{\"label\":\"" << jsonEscape(label) << "\""
                      << ",\"score\":" << score
                      << ",\"landmarks\":[";

            for (size_t i = 0; i < lms.size(); ++i) {
                if (i > 0) std::cout << ",";
                std::cout << "{\"x\":" << lms[i].x()
                          << ",\"y\":" << lms[i].y()
                          << ",\"z\":" << lms[i].z()
                          << "}";
            }
            std::cout << "]}";
        }

        std::cout << "]}\n";
    }

    return 0;
}
