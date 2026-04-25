#include "HandTracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Global CUDA toggle — read from env var once at startup.
// CV_SYNTH_USE_CUDA=1  -> GPU inference
// CV_SYNTH_USE_CUDA=0  -> CPU inference  (default)
// ---------------------------------------------------------------------------
bool g_useCuda = [] {
    const char* v = std::getenv("CV_SYNTH_USE_CUDA");
    return v && std::string(v) == "1";
}();

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

float HandTracker::clamp(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

float HandTracker::angleDegrees(const cv::Point3f& a,
                                 const cv::Point3f& b,
                                 const cv::Point3f& c) {
    cv::Point3f ba = a - b, bc = c - b;
    float mag = std::max(1e-6f, (float)(cv::norm(ba) * cv::norm(bc)));
    return std::acos(clamp(ba.dot(bc) / mag, -1.f, 1.f))
           * 180.f / static_cast<float>(CV_PI);
}

// ---------------------------------------------------------------------------
// configureSession — called before session_ is constructed.
//
// IMPORTANT: sessionOpts_ MUST be fully configured before Ort::Session is
// created. The member-initializer order in HandTracker is:
//   env_ -> sessionOpts_ -> session_
// so configureSession() is called inside the ctor body via a delegating
// helper BEFORE session_ gets built in the initializer list.
// We achieve this with a two-phase init: sessionOpts_ defaults are fine
// at construction, then configureSession() mutates them, then we build
// the session manually via reassignment.
// ---------------------------------------------------------------------------

void HandTracker::configureSession(const std::string& modelPath) {
    // ---- Threading ----
    sessionOpts_.SetIntraOpNumThreads(1);
    sessionOpts_.SetInterOpNumThreads(1);
    sessionOpts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // Disable thread spin-wait: reduces idle CPU from ~90% to a few %.
    // Documented ORT session config keys.
    sessionOpts_.AddConfigEntry("session.intra_op.allow_spinning", "0");
    sessionOpts_.AddConfigEntry("session.inter_op.allow_spinning", "0");

    // ---- CUDA Execution Provider ----
    if (g_useCuda) {
        std::cout << "[HandTracker] Trying CUDA Execution Provider...\n";
        try {
            const OrtApi& api = Ort::GetApi();

            OrtCUDAProviderOptionsV2* cudaOpts = nullptr;
            Ort::ThrowOnError(api.CreateCUDAProviderOptions(&cudaOpts));

            // Options: device 0, let cuDNN use max workspace, TF32 on
            const char* keys[]   = { "device_id", "cudnn_conv_use_max_workspace",
                                     "do_copy_in_default_stream", "use_tf32" };
            const char* values[] = { "0",          "1",
                                     "1",           "1" };
            Ort::ThrowOnError(api.UpdateCUDAProviderOptions(
                cudaOpts, keys, values, 4));

            Ort::ThrowOnError(api.SessionOptionsAppendExecutionProvider_CUDA_V2(
                sessionOpts_, cudaOpts));

            api.ReleaseCUDAProviderOptions(cudaOpts);
            std::cout << "[HandTracker] CUDA EP registered (device 0)\n";
        } catch (const Ort::Exception& e) {
            std::cerr << "[HandTracker] CUDA EP failed: " << e.what()
                      << "\n[HandTracker] Falling back to CPU.\n";
            // g_useCuda stays true so callers know we tried, but ORT will
            // silently fall back to CPU for any op the CUDA EP can't handle.
        }
    } else {
        std::cout << "[HandTracker] Backend: CPU  "
                  << "(set CV_SYNTH_USE_CUDA=1 to use GPU)\n";
    }

    // ---- Build session now that opts are fully configured ----
    // Reassign session_ in-place using placement-new style move.
    session_ = Ort::Session(env_, modelPath.c_str(), sessionOpts_);
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

HandTracker::HandTracker(const std::string& modelPath,
                         int   inputSize,
                         float confThreshold)
    : env_(ORT_LOGGING_LEVEL_WARNING, "HandTracker")
    , session_(nullptr)          // placeholder; real session built in configureSession()
    , inputSize_(inputSize)
    , confThreshold_(confThreshold)
{
    configureSession(modelPath);

    // Cache I/O names
    for (size_t i = 0; i < session_.GetInputCount(); ++i) {
        inputNames_.emplace_back(
            session_.GetInputNameAllocated(i, allocator_).get());
    }
    for (size_t i = 0; i < session_.GetOutputCount(); ++i) {
        outputNames_.emplace_back(
            session_.GetOutputNameAllocated(i, allocator_).get());
    }
    for (auto& n : inputNames_)  inputNamesCStr_.push_back(n.c_str());
    for (auto& n : outputNames_) outputNamesCStr_.push_back(n.c_str());

    std::cout << "[HandTracker] model loaded: " << modelPath
              << "  in=" << session_.GetInputCount()
              << "  out=" << session_.GetOutputCount() << "\n";
}

// ---------------------------------------------------------------------------
// Preprocess: letterbox -> CHW float32 [0,1]
// ---------------------------------------------------------------------------

cv::Mat HandTracker::preprocess(const cv::Mat& frame,
                                 float& scaleX, float& scaleY) const {
    int iw = inputSize_, ih = inputSize_;
    float scale = std::min((float)iw / frame.cols, (float)ih / frame.rows);
    int newW = (int)(frame.cols * scale);
    int newH = (int)(frame.rows * scale);

    scaleX = (float)frame.cols / newW;
    scaleY = (float)frame.rows / newH;

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(newW, newH));

    cv::Mat padded(ih, iw, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(0, 0, newW, newH)));

    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.f / 255.f);

    std::vector<cv::Mat> chans(3);
    cv::split(rgb, chans);
    cv::Mat chw;
    cv::vconcat(std::vector<cv::Mat>{
        chans[0].reshape(1,1),
        chans[1].reshape(1,1),
        chans[2].reshape(1,1)}, chw);
    return chw.reshape(1, {1, 3, ih, iw});
}

// ---------------------------------------------------------------------------
// Postprocess — decode YOLO pose tensor, auto-detect layout
// ---------------------------------------------------------------------------

HandData HandTracker::postprocess(const Ort::Value& output,
                                   float scaleX, float scaleY,
                                   int origW, int origH) const {
    HandData data;
    auto shape = output.GetTensorTypeAndShapeInfo().GetShape();
    const float* raw = output.GetTensorData<float>();

    int64_t dim1 = shape[1], dim2 = shape[2];
    bool transposed = dim1 < dim2;  // ultralytics default: [1, stride, num_dets]
    int numDets = transposed ? (int)dim2 : (int)dim1;
    int stride  = transposed ? (int)dim1 : (int)dim2;
    int nKpts   = (stride - 5) / 3;

    auto val = [&](int det, int col) -> float {
        return transposed ? raw[col * numDets + det]
                          : raw[det * stride + col];
    };

    // Pick highest-confidence detection
    float bestConf = -1.f;
    int   bestIdx  = -1;
    for (int d = 0; d < numDets; ++d) {
        float c = val(d, 4);
        if (c > bestConf) { bestConf = c; bestIdx = d; }
    }
    if (bestIdx < 0 || bestConf < confThreshold_) return data;

    data.visible = true;
    data.landmarks.reserve(nKpts);

    float sx = 0.f, sy = 0.f;
    for (int k = 0; k < nKpts; ++k) {
        float kx = clamp(val(bestIdx, 5 + k*3)     * scaleX / origW);
        float ky = clamp(val(bestIdx, 5 + k*3 + 1) * scaleY / origH);
        data.landmarks.emplace_back(kx, ky);
        sx += kx; sy += ky;
    }

    data.wrist  = data.landmarks[0];
    data.center = {sx / nKpts, sy / nKpts};

    if (nKpts >= 21) {
        static const int mcps[5] = { 1,  5,  9, 13, 17};
        static const int pips[5] = { 2,  6, 10, 14, 18};
        static const int tips[5] = { 4,  8, 12, 16, 20};

        data.fingers.reserve(5);
        for (int i = 0; i < 5; ++i) {
            cv::Point3f mcp(data.landmarks[mcps[i]].x, data.landmarks[mcps[i]].y, 0.f);
            cv::Point3f pip(data.landmarks[pips[i]].x, data.landmarks[pips[i]].y, 0.f);
            cv::Point3f tip(data.landmarks[tips[i]].x, data.landmarks[tips[i]].y, 0.f);

            float openRatio = clamp((angleDegrees(mcp, pip, tip) - 80.f) / 100.f);
            FingerData f;
            f.tip      = data.landmarks[tips[i]];
            f.pip      = data.landmarks[pips[i]];
            f.curl     = 1.f - openRatio;
            f.extended = openRatio > 0.55f;
            data.fingers.push_back(f);
        }
    }
    return data;
}

// ---------------------------------------------------------------------------
// detect()
// ---------------------------------------------------------------------------

HandData HandTracker::detect(const cv::Mat& frame) {
    if (frame.empty()) return {};

    float scaleX, scaleY;
    cv::Mat blob = preprocess(frame, scaleX, scaleY);

    std::array<int64_t,4> shape = {1, 3, (int64_t)inputSize_, (int64_t)inputSize_};
    auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo, (float*)blob.data, blob.total(),
        shape.data(), shape.size());

    auto outputs = session_.Run(
        Ort::RunOptions{nullptr},
        inputNamesCStr_.data(), &inputTensor, 1,
        outputNamesCStr_.data(), outputNamesCStr_.size());

    return postprocess(outputs[0], scaleX, scaleY, frame.cols, frame.rows);
}

// ---------------------------------------------------------------------------
// drawKeypoints
// ---------------------------------------------------------------------------

void HandTracker::drawKeypoints(cv::Mat& frame, const HandData& data) {
    if (!data.visible) return;

    for (const auto& lm : data.landmarks)
        cv::circle(frame,
            {(int)(lm.x * frame.cols), (int)(lm.y * frame.rows)},
            4, {0, 255, 0}, -1);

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
            {(int)(a.x*frame.cols), (int)(a.y*frame.rows)},
            {(int)(b.x*frame.cols), (int)(b.y*frame.rows)},
            {255,128,0}, 2);
    }

    std::string label = g_useCuda ? "YOLO-ONNX [CUDA]" : "YOLO-ONNX [CPU]";
    cv::putText(frame, label, {20,30}, cv::FONT_HERSHEY_SIMPLEX,
        0.7, {0,255,0}, 2);
}

// ---------------------------------------------------------------------------
// HandData helpers
// ---------------------------------------------------------------------------

float HandData::averageCurl() const {
    if (fingers.empty()) return 0.f;
    float t = 0.f;
    for (const auto& f : fingers) t += f.curl;
    return t / (float)fingers.size();
}
float HandData::pinchDistance() const {
    if (landmarks.size() < 9) return 1.f;
    return (float)cv::norm(landmarks[4] - landmarks[8]);
}
