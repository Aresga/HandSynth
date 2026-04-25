#pragma once
// HandTracker — pure C++ ONNX Runtime inference.
// Camera, preprocessing, inference, postprocessing: all in-process.
// No Python, no sidecar, no Bazel, no MediaPipe.

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <array>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Data structs  (same public API as original MediaPipe version)
// ---------------------------------------------------------------------------

struct FingerData {
    cv::Point2f tip {0.f, 0.f};   // normalized 0..1
    cv::Point2f pip {0.f, 0.f};   // normalized 0..1
    float curl     = 0.f;          // 0=open, 1=closed
    bool  extended = false;
};

struct HandData {
    bool visible = false;
    cv::Point2f wrist  {0.f, 0.f};
    cv::Point2f center {0.f, 0.f};
    std::vector<cv::Point2f> landmarks;  // 21 normalized points
    std::vector<FingerData>  fingers;    // thumb -> pinky

    float averageCurl()   const;
    float pinchDistance() const;
};

// ---------------------------------------------------------------------------
// HandTracker
// ---------------------------------------------------------------------------

class HandTracker {
public:
    // modelPath : path to hand-keypoints ONNX model
    // inputSize : model's expected square input (640 for YOLOv8/v11 pose)
    // confThreshold : minimum detection confidence
    explicit HandTracker(const std::string& modelPath,
                         int   inputSize     = 640,
                         float confThreshold = 0.25f);

    // Run inference on a BGR frame. Returns HandData with 21 landmarks.
    HandData detect(const cv::Mat& frame);

    // Draw skeleton overlay on frame in-place.
    void drawKeypoints(cv::Mat& frame, const HandData& data);

private:
    // ONNX Runtime
    Ort::Env            env_;
    Ort::SessionOptions sessionOpts_;
    Ort::Session        session_;
    Ort::AllocatorWithDefaultOptions allocator_;

    int   inputSize_;
    float confThreshold_;

    // Cached input/output names (owned strings)
    std::vector<std::string>       inputNames_;
    std::vector<std::string>       outputNames_;
    std::vector<const char*>       inputNamesCStr_;
    std::vector<const char*>       outputNamesCStr_;

    // Pre/postprocessing
    cv::Mat preprocess(const cv::Mat& frame, float& scaleX, float& scaleY) const;
    HandData postprocess(const Ort::Value& output,
                         float scaleX, float scaleY,
                         int origW, int origH) const;

    // Geometry
    static float clamp(float v, float lo = 0.f, float hi = 1.f);
    static float angleDegrees(const cv::Point3f& a,
                               const cv::Point3f& b,
                               const cv::Point3f& c);
};
