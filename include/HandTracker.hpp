#pragma once
// HandTracker — pure C++ ONNX Runtime inference.
// Backend: CPU (default) or CUDA, toggled at runtime via CV_SYNTH_USE_CUDA=1
// No Python, no sidecar, no Bazel, no MediaPipe.

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <array>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Runtime CUDA toggle
// Set CV_SYNTH_USE_CUDA=1 in the environment to use the GPU.
// Set CV_SYNTH_USE_CUDA=0 (or unset) to use CPU.
// The flag is read once at program start; no recompile needed.
// ---------------------------------------------------------------------------
extern bool g_useCuda;

// ---------------------------------------------------------------------------
// Data structs  (same public API as original MediaPipe version)
// ---------------------------------------------------------------------------

struct FingerData {
    cv::Point2f tip {0.f, 0.f};   // normalized 0..1
    cv::Point2f pip {0.f, 0.f};   // normalized 0..1
    float curl     = 0.f;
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
    explicit HandTracker(const std::string& modelPath,
                         int   inputSize     = 640,
                         float confThreshold = 0.25f);

    HandData detect(const cv::Mat& frame);
    void     drawKeypoints(cv::Mat& frame, const HandData& data);

private:
    Ort::Env            env_;
    Ort::SessionOptions sessionOpts_;
    Ort::Session        session_;
    Ort::AllocatorWithDefaultOptions allocator_;

    int   inputSize_;
    float confThreshold_;

    std::vector<std::string>  inputNames_;
    std::vector<std::string>  outputNames_;
    std::vector<const char*>  inputNamesCStr_;
    std::vector<const char*>  outputNamesCStr_;

    cv::Mat  preprocess(const cv::Mat& frame, float& scaleX, float& scaleY) const;
    HandData postprocess(const Ort::Value& output,
                         float scaleX, float scaleY,
                         int origW, int origH) const;

    static float clamp(float v, float lo = 0.f, float hi = 1.f);
    static float angleDegrees(const cv::Point3f& a,
                               const cv::Point3f& b,
                               const cv::Point3f& c);

    // Called from constructor to configure sessionOpts_ before session_ init
    void configureSession(const std::string& modelPath);
};
