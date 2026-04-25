#pragma once
// HandTracker — sidecar edition.
// Wraps LandmarkClient to provide the same HandData interface as before,
// but reads from the mp_hand_sidecar process instead of linking MediaPipe.

#include "LandmarkClient.hpp"
#include "LandmarkTypes.hpp"

#include <opencv2/opencv.hpp>
#include <memory>
#include <string>
#include <vector>

struct FingerData {
    cv::Point2f tip  {0.f, 0.f};  // normalized 0..1
    cv::Point2f pip  {0.f, 0.f};  // normalized 0..1
    float curl     = 0.f;         // 0 = open, 1 = closed
    bool  extended = false;
};

struct HandData {
    bool visible = false;
    cv::Point2f wrist  {0.f, 0.f};     // landmark 0
    cv::Point2f center {0.f, 0.f};     // centroid
    std::vector<cv::Point2f> landmarks; // 21 normalized points
    std::vector<FingerData>  fingers;   // thumb -> pinky

    float averageCurl()    const;
    float pinchDistance()  const;  // thumb tip #4 to index tip #8
};

class HandTracker {
public:
    // sidecarPath: path to the compiled mp_hand_sidecar binary
    // modelPath:   path to hand_landmarker.task (forwarded to sidecar)
    explicit HandTracker(const std::string& sidecarPath,
                         const std::string& modelPath = "models/hand_landmarker.task",
                         int numHands = 1);
    ~HandTracker() = default;

    // Pull latest frame from sidecar and convert to HandData.
    // frame is used only for drawKeypoints; pass it here so detect() is
    // a single-call interface (same as original API).
    HandData detect(const cv::Mat& frame);

    void drawKeypoints(cv::Mat& frame, const HandData& data);

private:
    std::unique_ptr<hs::LandmarkClient> client_;
    long long lastFrameId_{-1};

    static float clamp(float v, float lo = 0.f, float hi = 1.f);
    static float angleDegrees(const cv::Point3f& a,
                              const cv::Point3f& b,
                              const cv::Point3f& c);
    static HandData convertHand(const hs::Hand& h);
};
