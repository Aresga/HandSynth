#include "HandTracker.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

float HandTracker::clamp(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

float HandTracker::angleDegrees(const cv::Point3f& a,
                                 const cv::Point3f& b,
                                 const cv::Point3f& c) {
    const cv::Point3f ba = a - b;
    const cv::Point3f bc = c - b;
    const float mag = std::max(1e-6f, cv::norm(ba) * cv::norm(bc));
    const float cosTheta = clamp((ba.dot(bc)) / mag, -1.0f, 1.0f);
    return std::acos(cosTheta) * 180.0f / static_cast<float>(CV_PI);
}

// ---------------------------------------------------------------------------
// Build HandData from 21 raw {x,y,z} landmarks (normalized 0..1)
// Uses the same MediaPipe 21-point hand topology:
//   0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=pinky
// YOLO-pose trained on this dataset preserves the same keypoint order.
// ---------------------------------------------------------------------------
HandData HandTracker::buildHandData(
    const std::vector<std::array<float,3>>& raw) {

    HandData data;
    if (raw.size() < 21) return data;

    data.visible = true;
    data.landmarks.reserve(raw.size());

    float sx = 0.f, sy = 0.f;
    for (const auto& lm : raw) {
        float x = clamp(lm[0]);
        float y = clamp(lm[1]);
        data.landmarks.emplace_back(x, y);
        sx += x; sy += y;
    }

    data.wrist  = data.landmarks[0];
    data.center = cv::Point2f(sx / raw.size(), sy / raw.size());

    // Finger topology (MCP / PIP / TIP indices per finger)
    static const int mcps[5] = {1,  5,  9, 13, 17};
    static const int pips[5] = {2,  6, 10, 14, 18};
    static const int tips[5] = {4,  8, 12, 16, 20};

    data.fingers.reserve(5);
    for (int i = 0; i < 5; ++i) {
        const auto& mcpLm = raw[mcps[i]];
        const auto& pipLm = raw[pips[i]];
        const auto& tipLm = raw[tips[i]];

        const cv::Point3f mcp(mcpLm[0], mcpLm[1], mcpLm[2]);
        const cv::Point3f pip(pipLm[0], pipLm[1], pipLm[2]);
        const cv::Point3f tip(tipLm[0], tipLm[1], tipLm[2]);

        const float deg      = angleDegrees(mcp, pip, tip);
        const float openRatio = clamp((deg - 80.f) / 100.f);

        FingerData finger;
        finger.tip      = cv::Point2f(clamp(tipLm[0]), clamp(tipLm[1]));
        finger.pip      = cv::Point2f(clamp(pipLm[0]), clamp(pipLm[1]));
        finger.curl     = 1.f - openRatio;
        finger.extended = openRatio > 0.55f;
        data.fingers.push_back(finger);
    }

    return data;
}

// ---------------------------------------------------------------------------
// Tiny NDJSON parser — no external deps.
// Parses exactly the shape emitted by yolo_hand_sidecar.py.
// ---------------------------------------------------------------------------

static float nextFloat(const std::string& s, size_t& p) {
    while (p < s.size() && s[p] != '-' && (s[p] < '0' || s[p] > '9')) ++p;
    if (p >= s.size()) return 0.f;
    size_t e = p;
    while (e < s.size() && (s[e]=='-'||s[e]=='.'||
           (s[e]>='0'&&s[e]<='9')||s[e]=='e'||s[e]=='E')) ++e;
    float v = std::stof(s.substr(p, e - p));
    p = e;
    return v;
}

static HandData parseLine(const std::string& line) {
    // Fast-path: empty frame
    if (line.find("\"hands\":[]") != std::string::npos) return {};

    // Collect all landmark arrays
    std::vector<std::array<float,3>> raw;
    size_t p = 0;

    while (true) {
        // Find next {"x": marker
        size_t xpos = line.find("\"x\":", p);
        if (xpos == std::string::npos) break;

        // Ensure we're inside a landmark object (not inside "label" or "frame_id")
        // by checking that a '{' appears shortly before
        size_t brace = line.rfind('{', xpos);
        if (brace == std::string::npos || xpos - brace > 20) { p = xpos+1; continue; }

        size_t px = xpos + 4;
        float x = nextFloat(line, px);

        size_t ypos = line.find("\"y\":", px);
        if (ypos == std::string::npos || ypos - px > 30) { p = px; continue; }
        size_t py = ypos + 4;
        float y = nextFloat(line, py);

        size_t zpos = line.find("\"z\":", py);
        float z = 0.f;
        if (zpos != std::string::npos && zpos - py < 30) {
            size_t pz = zpos + 4;
            z = nextFloat(line, pz);
            p = pz;
        } else {
            p = py;
        }

        raw.push_back({x, y, z});
    }

    return HandTracker::buildHandData(raw);
}

// ---------------------------------------------------------------------------
// HandTracker
// ---------------------------------------------------------------------------

HandTracker::HandTracker(const std::string& sidecarScript,
                         const std::string& modelPath,
                         int numHands) {
    std::ostringstream cmd;
    cmd << "python3 " << sidecarScript
        << " " << modelPath
        << " 0"          // camera index
        << " " << numHands;

    pipe_ = popen(cmd.str().c_str(), "r");
    if (!pipe_)
        throw std::runtime_error(
            "HandTracker: popen failed for: " + sidecarScript +
            "  errno=" + std::to_string(errno));

    running_.store(true);
    reader_ = std::thread(&HandTracker::readerLoop, this);
    std::cerr << "[HandTracker] spawned: " << cmd.str() << "\n";
}

HandTracker::~HandTracker() {
    running_.store(false);
    if (pipe_) { pclose(pipe_); pipe_ = nullptr; }
    if (reader_.joinable()) reader_.join();
}

void HandTracker::readerLoop() {
    char buf[8192];
    while (running_.load() && pipe_ && !feof(pipe_)) {
        if (!fgets(buf, sizeof(buf), pipe_)) break;
        std::string line(buf);
        if (!line.empty() && line.back() == '\n') line.pop_back();
        if (line.empty()) continue;

        HandData hd = parseLine(line);
        if (!hd.visible) continue;

        std::lock_guard<std::mutex> lk(mutex_);
        latest_ = std::move(hd);
    }
    running_.store(false);
    std::cerr << "[HandTracker] sidecar pipe closed\n";
}

HandData HandTracker::detect(const cv::Mat& /*frame*/) {
    std::lock_guard<std::mutex> lk(mutex_);
    return latest_;
}

void HandTracker::drawKeypoints(cv::Mat& frame, const HandData& data) {
    if (!data.visible) return;

    for (const auto& lm : data.landmarks) {
        cv::Point p(static_cast<int>(lm.x * frame.cols),
                    static_cast<int>(lm.y * frame.rows));
        cv::circle(frame, p, 4, cv::Scalar(0, 255, 0), -1);
    }

    static const std::vector<std::pair<int,int>> kEdges = {
        {0,1},{1,2},{2,3},{3,4},
        {0,5},{5,6},{6,7},{7,8},
        {0,9},{9,10},{10,11},{11,12},
        {0,13},{13,14},{14,15},{15,16},
        {0,17},{17,18},{18,19},{19,20}
    };
    for (const auto& e : kEdges) {
        if ((size_t)e.second >= data.landmarks.size()) continue;
        const auto& a = data.landmarks[e.first];
        const auto& b = data.landmarks[e.second];
        cv::line(frame,
            cv::Point(static_cast<int>(a.x * frame.cols),
                      static_cast<int>(a.y * frame.rows)),
            cv::Point(static_cast<int>(b.x * frame.cols),
                      static_cast<int>(b.y * frame.rows)),
            cv::Scalar(255, 128, 0), 2);
    }

    cv::putText(frame, "YOLO hand landmarks",
        cv::Point(20, 30), cv::FONT_HERSHEY_SIMPLEX,
        0.7, cv::Scalar(0, 255, 0), 2);
}

// ---- HandData helpers ----

float HandData::averageCurl() const {
    if (fingers.empty()) return 0.f;
    float t = 0.f;
    for (const auto& f : fingers) t += f.curl;
    return t / (float)fingers.size();
}

float HandData::pinchDistance() const {
    if (landmarks.size() < 9) return 1.f;
    return cv::norm(landmarks[4] - landmarks[8]);
}
