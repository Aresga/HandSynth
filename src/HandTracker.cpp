#include "HandTracker.hpp"

#include <mediapipe/tasks/cc/core/base_options.h>
#include <mediapipe/tasks/cc/vision/core/running_mode.h>
#include <mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker.h>
#include <mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker_result.h>
#include <mediapipe/framework/formats/image.h>
#include <mediapipe/framework/formats/image_frame.h>

#include <absl/status/statusor.h>

#include <iostream>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

float HandTracker::clamp(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

float HandTracker::angleDegrees(const cv::Point3f& a, const cv::Point3f& b, const cv::Point3f& c) {
    const cv::Point3f ba = a - b;
    const cv::Point3f bc = c - b;
    const float mag = std::max(1e-6f, cv::norm(ba) * cv::norm(bc));
    const float cosTheta = clamp((ba.dot(bc)) / mag, -1.0f, 1.0f);
    return std::acos(cosTheta) * 180.0f / static_cast<float>(CV_PI);
}

HandTracker::HandTracker(const std::string& modelPath, int numHands)
    : maxHands(numHands) {
    using ::mediapipe::tasks::core::BaseOptions;
    using ::mediapipe::tasks::vision::core::RunningMode;
    using ::mediapipe::tasks::vision::hand_landmarker::HandLandmarker;
    using ::mediapipe::tasks::vision::hand_landmarker::HandLandmarkerOptions;

    HandLandmarkerOptions options;
    options.base_options = BaseOptions();
    options.base_options.model_asset_path = modelPath;
    options.running_mode = RunningMode::IMAGE;
    options.num_hands = maxHands;

    auto landmarkerOr = HandLandmarker::CreateFromOptions(options);
    if (!landmarkerOr.ok()) {
        throw std::runtime_error(
            "Failed to create MediaPipe HandLandmarker: " +
            std::string(landmarkerOr.status().message())
        );
    }

    landmarker = std::move(landmarkerOr.value());
    std::cout << "MediaPipe HandLandmarker loaded: " << modelPath << std::endl;
}

HandData HandTracker::detect(const cv::Mat& frame) {
    HandData data;
    if (frame.empty()) return data;

    cv::Mat rgb;
    cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);

    auto imageFrame = std::make_shared<mediapipe::ImageFrame>(
        mediapipe::ImageFormat::SRGB,
        rgb.cols,
        rgb.rows,
        mediapipe::ImageFrame::kDefaultAlignmentBoundary
    );
    std::memcpy(imageFrame->MutablePixelData(), rgb.data, rgb.total() * rgb.elemSize());

    mediapipe::Image mpImage(imageFrame);
    auto resultOr = landmarker->Detect(mpImage);
    if (!resultOr.ok()) return data;

    const auto& result = resultOr.value();
    if (result.hand_landmarks.empty()) return data;

    const auto& hand = result.hand_landmarks.front();
    if (hand.size() < 21) return data;

    data.visible = true;
    data.landmarks.reserve(hand.size());

    float sx = 0.0f;
    float sy = 0.0f;
    for (const auto& lm : hand) {
        const float x = clamp(lm.x());
        const float y = clamp(lm.y());
        data.landmarks.emplace_back(x, y);
        sx += x;
        sy += y;
    }

    data.wrist = data.landmarks[0];
    data.center = cv::Point2f(sx / hand.size(), sy / hand.size());

    static const int tips[5] = {4, 8, 12, 16, 20};
    static const int pips[5] = {2, 6, 10, 14, 18};
    static const int mcps[5] = {1, 5, 9, 13, 17};

    data.fingers.reserve(5);
    for (int i = 0; i < 5; ++i) {
        const auto& mcpLm = hand[mcps[i]];
        const auto& pipLm = hand[pips[i]];
        const auto& tipLm = hand[tips[i]];

        const cv::Point3f mcp(mcpLm.x(), mcpLm.y(), mcpLm.z());
        const cv::Point3f pip(pipLm.x(), pipLm.y(), pipLm.z());
        const cv::Point3f tip(tipLm.x(), tipLm.y(), tipLm.z());
        const float deg = angleDegrees(mcp, pip, tip);
        const float openRatio = clamp((deg - 80.0f) / 100.0f);

        FingerData finger;
        finger.tip = cv::Point2f(clamp(tipLm.x()), clamp(tipLm.y()));
        finger.pip = cv::Point2f(clamp(pipLm.x()), clamp(pipLm.y()));
        finger.curl = 1.0f - openRatio;
        finger.extended = openRatio > 0.55f;
        data.fingers.push_back(finger);
    }

    return data;
}

void HandTracker::drawKeypoints(cv::Mat& frame, const HandData& data) {
    if (!data.visible) return;

    for (const auto& lm : data.landmarks) {
        cv::Point p(static_cast<int>(lm.x * frame.cols), static_cast<int>(lm.y * frame.rows));
        cv::circle(frame, p, 3, cv::Scalar(0, 255, 0), -1);
    }

    static const std::vector<std::pair<int, int>> kConnections = {
        {0,1},{1,2},{2,3},{3,4},
        {0,5},{5,6},{6,7},{7,8},
        {0,9},{9,10},{10,11},{11,12},
        {0,13},{13,14},{14,15},{15,16},
        {0,17},{17,18},{18,19},{19,20}
    };

    for (const auto& edge : kConnections) {
        const auto& a = data.landmarks[edge.first];
        const auto& b = data.landmarks[edge.second];
        cv::line(
            frame,
            cv::Point(static_cast<int>(a.x * frame.cols), static_cast<int>(a.y * frame.rows)),
            cv::Point(static_cast<int>(b.x * frame.cols), static_cast<int>(b.y * frame.rows)),
            cv::Scalar(255, 128, 0),
            2
        );
    }

    cv::putText(
        frame,
        "MediaPipe hand landmarks",
        cv::Point(20, 30),
        cv::FONT_HERSHEY_SIMPLEX,
        0.7,
        cv::Scalar(0, 255, 0),
        2
    );
}

float HandData::averageCurl() const {
    if (fingers.empty()) return 0.0f;
    float total = 0.0f;
    for (const auto& finger : fingers) total += finger.curl;
    return total / static_cast<float>(fingers.size());
}

float HandData::pinchDistance() const {
    if (landmarks.size() < 9) return 1.0f;
    const cv::Point2f& thumbTip = landmarks[4];
    const cv::Point2f& indexTip = landmarks[8];
    return cv::norm(thumbTip - indexTip);
}