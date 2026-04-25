#pragma once
// HandTracker — YOLO-pose backend.
// Spawns py/yolo_hand_sidecar.py via popen(), reads NDJSON landmarks.
// No MediaPipe, no Bazel, no absl. Just OpenCV + Python + ultralytics.

#include <opencv2/opencv.hpp>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// ---- Data structs (same public API as the original MediaPipe version) ----

struct FingerData {
    cv::Point2f tip {0.0f, 0.0f};  // normalized 0..1
    cv::Point2f pip {0.0f, 0.0f};  // normalized 0..1
    float curl     = 0.0f;         // 0=open, 1=closed
    bool  extended = false;
};

struct HandData {
    bool visible = false;
    cv::Point2f wrist  {0.0f, 0.0f};
    cv::Point2f center {0.0f, 0.0f};
    std::vector<cv::Point2f> landmarks;  // up to 21 normalized points
    std::vector<FingerData>  fingers;    // thumb -> pinky (5 entries)

    float averageCurl()    const;
    float pinchDistance()  const;  // thumb tip to index tip
};

// ---- HandTracker ----

class HandTracker {
public:
    // sidecarScript : path to yolo_hand_sidecar.py
    // modelPath     : YOLO .pt file passed to the sidecar
    // numHands      : max hands to track
    explicit HandTracker(const std::string& sidecarScript,
                         const std::string& modelPath = "models/yolo11n-pose.pt",
                         int numHands = 1);
    ~HandTracker();

    // Non-copyable
    HandTracker(const HandTracker&)            = delete;
    HandTracker& operator=(const HandTracker&) = delete;

    // detect() is non-blocking: always returns the latest frame from the
    // background reader thread. The cv::Mat frame is used only for
    // drawKeypoints(); inference happens in the sidecar process.
    HandData detect(const cv::Mat& frame);
    void     drawKeypoints(cv::Mat& frame, const HandData& data);

private:
    // ---- sidecar process ----
    FILE*        pipe_    = nullptr;
    std::thread  reader_;
    std::atomic<bool> running_{false};

    // ---- latest parsed frame (guarded by mutex_) ----
    mutable std::mutex mutex_;
    HandData           latest_;

    void readerLoop();

    // ---- geometry helpers ----
    static float clamp(float v, float lo = 0.0f, float hi = 1.0f);
    static float angleDegrees(const cv::Point3f& a,
                               const cv::Point3f& b,
                               const cv::Point3f& c);
    static HandData buildHandData(
        const std::vector<std::array<float,3>>& raw);
};
