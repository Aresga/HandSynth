#include "HandTracker.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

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
// Constructor — load ONNX model
// ---------------------------------------------------------------------------

HandTracker::HandTracker(const std::string& modelPath,
                         int   inputSize,
                         float confThreshold)
    : env_(ORT_LOGGING_LEVEL_WARNING, "HandTracker")
    , session_(env_, modelPath.c_str(), sessionOpts_)
    , inputSize_(inputSize)
    , confThreshold_(confThreshold)
{
    sessionOpts_.SetIntraOpNumThreads(1);
    sessionOpts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // Cache input names
    size_t numInputs = session_.GetInputCount();
    for (size_t i = 0; i < numInputs; ++i) {
        auto name = session_.GetInputNameAllocated(i, allocator_);
        inputNames_.emplace_back(name.get());
    }
    // Cache output names
    size_t numOutputs = session_.GetOutputCount();
    for (size_t i = 0; i < numOutputs; ++i) {
        auto name = session_.GetOutputNameAllocated(i, allocator_);
        outputNames_.emplace_back(name.get());
    }
    for (auto& n : inputNames_)  inputNamesCStr_.push_back(n.c_str());
    for (auto& n : outputNames_) outputNamesCStr_.push_back(n.c_str());

    std::cout << "[HandTracker] ONNX model loaded: " << modelPath
              << "  inputs=" << numInputs
              << "  outputs=" << numOutputs << "\n";
}

// ---------------------------------------------------------------------------
// Preprocess: letterbox resize to inputSize x inputSize, CHW float32 [0,1]
// Returns the frame-to-model scale factors so we can unproject later.
// ---------------------------------------------------------------------------

cv::Mat HandTracker::preprocess(const cv::Mat& frame,
                                 float& scaleX, float& scaleY) const {
    int iw = inputSize_, ih = inputSize_;
    float sx = (float)iw / frame.cols;
    float sy = (float)ih / frame.rows;
    float scale = std::min(sx, sy);         // letterbox: keep aspect ratio
    int newW = (int)(frame.cols * scale);
    int newH = (int)(frame.rows * scale);

    scaleX = (float)frame.cols / newW;      // to map back to original
    scaleY = (float)frame.rows / newH;

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(newW, newH));

    // Pad to inputSize x inputSize (gray border)
    cv::Mat padded(ih, iw, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(0, 0, newW, newH)));

    // BGR -> RGB, uint8 -> float32, HWC -> CHW, normalize to [0,1]
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.f / 255.f);

    // HWC -> CHW
    std::vector<cv::Mat> chans(3);
    cv::split(rgb, chans);
    cv::Mat chw;
    cv::vconcat(std::vector<cv::Mat>{chans[0].reshape(1,1),
                                     chans[1].reshape(1,1),
                                     chans[2].reshape(1,1)}, chw);
    return chw.reshape(1, {1, 3, ih, iw});  // 1xCxHxW
}

// ---------------------------------------------------------------------------
// Postprocess — decode YOLO pose output tensor.
//
// YOLO pose export shape: [1, num_detections, 5 + num_kpts*3]
//   cols: cx, cy, w, h, conf, kp0_x, kp0_y, kp0_v, kp1_x, ...
//
// For a 21-keypoint hand model: 5 + 21*3 = 68 values per detection.
// For the 17-keypoint body model (fallback): 5 + 17*3 = 56 values.
// We auto-detect from tensor shape.
// ---------------------------------------------------------------------------

HandData HandTracker::postprocess(const Ort::Value& output,
                                   float scaleX, float scaleY,
                                   int origW, int origH) const {
    HandData data;

    auto shape = output.GetTensorTypeAndShapeInfo().GetShape();
    // shape: [1, num_dets, stride]  OR  [1, stride, num_dets] (transposed export)
    // Ultralytics default export is [1, stride, num_dets] — we handle both.

    const float* raw = output.GetTensorData<float>();

    int64_t dim1 = shape[1];
    int64_t dim2 = shape[2];

    // Determine layout
    bool transposed = false;   // [1, stride, num_dets]
    int numDets, stride;
    if (dim1 < dim2) {
        // [1, stride, num_dets]  — ultralytics default
        stride  = (int)dim1;
        numDets = (int)dim2;
        transposed = true;
    } else {
        // [1, num_dets, stride]
        numDets = (int)dim1;
        stride  = (int)dim2;
    }

    // Determine keypoint count from stride: stride = 5 + nkpts*3
    int nKpts = (stride - 5) / 3;

    float bestConf = -1.f;
    int   bestIdx  = -1;

    auto val = [&](int det, int col) -> float {
        return transposed ? raw[col * numDets + det]
                          : raw[det * stride + col];
    };

    for (int d = 0; d < numDets; ++d) {
        float conf = val(d, 4);
        if (conf > bestConf) { bestConf = conf; bestIdx = d; }
    }

    if (bestIdx < 0 || bestConf < confThreshold_) return data;

    data.visible = true;
    data.landmarks.reserve(nKpts);

    float sx = 0.f, sy = 0.f;
    for (int k = 0; k < nKpts; ++k) {
        // kpt columns: 5 + k*3 = kx, 5+k*3+1 = ky, 5+k*3+2 = kv
        float kx = val(bestIdx, 5 + k*3)     * scaleX / origW;
        float ky = val(bestIdx, 5 + k*3 + 1) * scaleY / origH;
        kx = clamp(kx); ky = clamp(ky);
        data.landmarks.emplace_back(kx, ky);
        sx += kx; sy += ky;
    }

    data.wrist  = data.landmarks[0];
    data.center = cv::Point2f(sx / nKpts, sy / nKpts);

    // Build finger data — only meaningful for 21-kpt hand models.
    // For 17-kpt body models this will be skipped (nKpts < 21).
    if (nKpts >= 21) {
        static const int mcps[5] = { 1,  5,  9, 13, 17};
        static const int pips[5] = { 2,  6, 10, 14, 18};
        static const int tips[5] = { 4,  8, 12, 16, 20};

        data.fingers.reserve(5);
        for (int i = 0; i < 5; ++i) {
            const cv::Point2f& mcpP = data.landmarks[mcps[i]];
            const cv::Point2f& pipP = data.landmarks[pips[i]];
            const cv::Point2f& tipP = data.landmarks[tips[i]];

            cv::Point3f mcp(mcpP.x, mcpP.y, 0.f);
            cv::Point3f pip(pipP.x, pipP.y, 0.f);
            cv::Point3f tip(tipP.x, tipP.y, 0.f);

            float deg       = angleDegrees(mcp, pip, tip);
            float openRatio = clamp((deg - 80.f) / 100.f);

            FingerData finger;
            finger.tip      = tipP;
            finger.pip      = pipP;
            finger.curl     = 1.f - openRatio;
            finger.extended = openRatio > 0.55f;
            data.fingers.push_back(finger);
        }
    }

    return data;
}

// ---------------------------------------------------------------------------
// detect() — preprocess -> inference -> postprocess
// ---------------------------------------------------------------------------

HandData HandTracker::detect(const cv::Mat& frame) {
    if (frame.empty()) return {};

    float scaleX, scaleY;
    cv::Mat blob = preprocess(frame, scaleX, scaleY);

    // Build input tensor
    std::array<int64_t,4> inputShape = {1, 3, (int64_t)inputSize_, (int64_t)inputSize_};
    auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo,
        (float*)blob.data,
        blob.total(),
        inputShape.data(), inputShape.size()
    );

    // Run
    auto outputs = session_.Run(
        Ort::RunOptions{nullptr},
        inputNamesCStr_.data(), &inputTensor, 1,
        outputNamesCStr_.data(), outputNamesCStr_.size()
    );

    return postprocess(outputs[0], scaleX, scaleY, frame.cols, frame.rows);
}

// ---------------------------------------------------------------------------
// drawKeypoints
// ---------------------------------------------------------------------------

void HandTracker::drawKeypoints(cv::Mat& frame, const HandData& data) {
    if (!data.visible) return;

    for (const auto& lm : data.landmarks) {
        cv::circle(frame,
            cv::Point(static_cast<int>(lm.x * frame.cols),
                      static_cast<int>(lm.y * frame.rows)),
            4, cv::Scalar(0, 255, 0), -1);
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

    cv::putText(frame, "YOLO-ONNX hand landmarks",
        cv::Point(20, 30), cv::FONT_HERSHEY_SIMPLEX,
        0.7, cv::Scalar(0, 255, 0), 2);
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
