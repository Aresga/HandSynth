#pragma once
#include <opencv2/opencv.hpp>
#include <memory>
#include <vector>
#include <string>

namespace mediapipe {
class Image;
namespace tasks::vision::hand_landmarker {
class HandLandmarker;
}
}

struct FingerData {
    cv::Point2f tip {0.0f, 0.0f};   // normalized 0..1
    cv::Point2f pip {0.0f, 0.0f};   // normalized 0..1
    float curl = 0.0f;              // 0=open, 1=closed
    bool extended = false;
};

struct HandData {
    bool visible = false;
    cv::Point2f wrist {0.0f, 0.0f};       // normalized 0..1
    cv::Point2f center {0.0f, 0.0f};      // normalized 0..1
    std::vector<cv::Point2f> landmarks;   // 21 normalized landmarks
    std::vector<FingerData> fingers;      // thumb -> pinky

    float averageCurl() const;
    float pinchDistance() const;  // thumb tip to index tip
};

class HandTracker {
public:
    explicit HandTracker(const std::string& modelPath, int numHands = 1);
    HandData detect(const cv::Mat& frame);
    void drawKeypoints(cv::Mat& frame, const HandData& data);

private:
    std::unique_ptr<mediapipe::tasks::vision::hand_landmarker::HandLandmarker> landmarker;
    int maxHands = 1;

    static float clamp(float v, float lo = 0.0f, float hi = 1.0f);
    static float angleDegrees(const cv::Point3f& a, const cv::Point3f& b, const cv::Point3f& c);
};