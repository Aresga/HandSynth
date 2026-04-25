#include "HandTracker.hpp"
#include <cmath>
#include <iostream>

// ---- Static helpers ----

float HandTracker::clamp(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

float HandTracker::angleDegrees(const cv::Point3f& a,
                                const cv::Point3f& b,
                                const cv::Point3f& c) {
    const cv::Point3f ba = a - b;
    const cv::Point3f bc = c - b;
    const float mag = std::max(1e-6f, cv::norm(ba) * cv::norm(bc));
    return std::acos(clamp(ba.dot(bc) / mag, -1.f, 1.f)) * 180.f / static_cast<float>(CV_PI);
}

// ---- Convert hs::Hand -> HandData ----

HandData HandTracker::convertHand(const hs::Hand& h) {
    HandData data;
    if (!h.valid()) return data;
    data.visible = true;

    data.landmarks.reserve(h.landmarks.size());
    float sx = 0.f, sy = 0.f;
    for (const auto& lm : h.landmarks) {
        data.landmarks.emplace_back(clamp(lm.x), clamp(lm.y));
        sx += lm.x;
        sy += lm.y;
    }
    data.wrist  = data.landmarks[0];
    data.center = cv::Point2f(sx / 21.f, sy / 21.f);

    static const int tips[5] = {4,  8, 12, 16, 20};
    static const int pips[5] = {2,  6, 10, 14, 18};
    static const int mcps[5] = {1,  5,  9, 13, 17};

    data.fingers.reserve(5);
    for (int i = 0; i < 5; ++i) {
        const auto& mcpLm = h.landmarks[mcps[i]];
        const auto& pipLm = h.landmarks[pips[i]];
        const auto& tipLm = h.landmarks[tips[i]];

        const cv::Point3f mcp(mcpLm.x, mcpLm.y, mcpLm.z);
        const cv::Point3f pip(pipLm.x, pipLm.y, pipLm.z);
        const cv::Point3f tip(tipLm.x, tipLm.y, tipLm.z);

        const float deg       = angleDegrees(mcp, pip, tip);
        const float openRatio = clamp((deg - 80.f) / 100.f);

        FingerData fd;
        fd.tip      = cv::Point2f(clamp(tipLm.x), clamp(tipLm.y));
        fd.pip      = cv::Point2f(clamp(pipLm.x), clamp(pipLm.y));
        fd.curl     = 1.f - openRatio;
        fd.extended = openRatio > 0.55f;
        data.fingers.push_back(fd);
    }
    return data;
}

// ---- HandTracker ----

HandTracker::HandTracker(const std::string& sidecarPath,
                         const std::string& modelPath,
                         int numHands) {
    client_ = std::make_unique<hs::LandmarkClient>(sidecarPath, modelPath,
                                                   /*cameraIdx=*/0, numHands);
}

HandData HandTracker::detect(const cv::Mat& /*frame*/) {
    const hs::Frame f = client_->latest();
    if (!f.valid() || f.hands.empty() || f.frame_id == lastFrameId_)
        return HandData{};

    lastFrameId_ = f.frame_id;
    return convertHand(f.hands.front());
}

void HandTracker::drawKeypoints(cv::Mat& frame, const HandData& data) {
    if (!data.visible) return;

    for (const auto& lm : data.landmarks) {
        cv::Point p(static_cast<int>(lm.x * frame.cols),
                    static_cast<int>(lm.y * frame.rows));
        cv::circle(frame, p, 3, cv::Scalar(0, 255, 0), -1);
    }

    static const std::vector<std::pair<int,int>> kConn = {
        {0,1},{1,2},{2,3},{3,4},
        {0,5},{5,6},{6,7},{7,8},
        {0,9},{9,10},{10,11},{11,12},
        {0,13},{13,14},{14,15},{15,16},
        {0,17},{17,18},{18,19},{19,20}
    };
    for (const auto& e : kConn) {
        const auto& a = data.landmarks[e.first];
        const auto& b = data.landmarks[e.second];
        cv::line(frame,
            cv::Point(static_cast<int>(a.x * frame.cols),
                      static_cast<int>(a.y * frame.rows)),
            cv::Point(static_cast<int>(b.x * frame.cols),
                      static_cast<int>(b.y * frame.rows)),
            cv::Scalar(255, 128, 0), 2);
    }
    cv::putText(frame, "MediaPipe (sidecar)",
                cv::Point(20, 30), cv::FONT_HERSHEY_SIMPLEX,
                0.7, cv::Scalar(0, 255, 0), 2);
}

float HandData::averageCurl() const {
    if (fingers.empty()) return 0.f;
    float t = 0.f;
    for (const auto& f : fingers) t += f.curl;
    return t / static_cast<float>(fingers.size());
}

float HandData::pinchDistance() const {
    if (landmarks.size() < 9) return 1.f;
    return cv::norm(landmarks[4] - landmarks[8]);
}
