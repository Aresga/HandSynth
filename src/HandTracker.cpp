#include "HandTracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

// ---------------------------------------------------------------------------
// Global CUDA toggle — read from env var once at startup.
// CV_SYNTH_USE_CUDA=1  -> GPU inference
// CV_SYNTH_USE_CUDA=0  -> CPU inference  (default)
// ---------------------------------------------------------------------------
bool g_useCuda = [] {
    const char* v = std::getenv("CV_SYNTH_USE_CUDA");
    return v && std::string(v) == "1";
}();

namespace {
struct LetterboxInfo {
    float scale = 1.f;
    int padX = 0;
    int padY = 0;
    int newW = 0;
    int newH = 0;
};
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

float HandTracker::clamp(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

float HandTracker::angleDegrees(const cv::Point3f& a,
                                const cv::Point3f& b,
                                const cv::Point3f& c) {
    cv::Point3f ba = a - b;
    cv::Point3f bc = c - b;
    float mag = std::max(1e-6f, static_cast<float>(cv::norm(ba) * cv::norm(bc)));
    return std::acos(clamp(ba.dot(bc) / mag, -1.f, 1.f))
           * 180.f / static_cast<float>(CV_PI);
}

// ---------------------------------------------------------------------------
// configureSession
// ---------------------------------------------------------------------------

void HandTracker::configureSession(const std::string& modelPath) {
    sessionOpts_.SetIntraOpNumThreads(1);
    sessionOpts_.SetInterOpNumThreads(1);
    sessionOpts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    sessionOpts_.AddConfigEntry("session.intra_op.allow_spinning", "0");
    sessionOpts_.AddConfigEntry("session.inter_op.allow_spinning", "0");

    if (g_useCuda) {
        std::cout << "[HandTracker] Trying CUDA Execution Provider...\n";
        try {
            const OrtApi& api = Ort::GetApi();

            OrtCUDAProviderOptionsV2* cudaOpts = nullptr;
            Ort::ThrowOnError(api.CreateCUDAProviderOptions(&cudaOpts));

            const char* keys[] = {
                "device_id",
                "cudnn_conv_use_max_workspace",
                "do_copy_in_default_stream",
                "use_tf32"
            };
            const char* values[] = {
                "0",
                "1",
                "1",
                "1"
            };

            Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cudaOpts, keys, values, 4));
            Ort::ThrowOnError(
                api.SessionOptionsAppendExecutionProvider_CUDA_V2(sessionOpts_, cudaOpts)
            );

            api.ReleaseCUDAProviderOptions(cudaOpts);
            std::cout << "[HandTracker] CUDA EP registered (device 0)\n";
        } catch (const Ort::Exception& e) {
            std::cerr << "[HandTracker] CUDA EP failed: " << e.what()
                      << "\n[HandTracker] Falling back to CPU.\n";
        }
    } else {
        std::cout << "[HandTracker] Backend: CPU  "
                  << "(set CV_SYNTH_USE_CUDA=1 to use GPU)\n";
    }

    session_ = Ort::Session(env_, modelPath.c_str(), sessionOpts_);
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

HandTracker::HandTracker(const std::string& modelPath,
                         int inputSize,
                         float confThreshold)
    : env_(ORT_LOGGING_LEVEL_WARNING, "HandTracker")
    , session_(nullptr)
    , inputSize_(inputSize)
    , confThreshold_(confThreshold) {
    configureSession(modelPath);

    for (size_t i = 0; i < session_.GetInputCount(); ++i) {
        inputNames_.emplace_back(session_.GetInputNameAllocated(i, allocator_).get());
    }
    for (size_t i = 0; i < session_.GetOutputCount(); ++i) {
        outputNames_.emplace_back(session_.GetOutputNameAllocated(i, allocator_).get());
    }

    for (auto& n : inputNames_) inputNamesCStr_.push_back(n.c_str());
    for (auto& n : outputNames_) outputNamesCStr_.push_back(n.c_str());

    for (size_t i = 0; i < session_.GetInputCount(); ++i) {
        auto name = session_.GetInputNameAllocated(i, allocator_);
        auto shp = session_.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        std::cout << "[HandTracker] input " << i << " name=" << name.get() << " shape=[";
        for (size_t j = 0; j < shp.size(); ++j) {
            std::cout << shp[j];
            if (j + 1 < shp.size()) std::cout << ", ";
        }
        std::cout << "]\n";
    }

    for (size_t i = 0; i < session_.GetOutputCount(); ++i) {
        auto name = session_.GetOutputNameAllocated(i, allocator_);
        auto shp = session_.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        std::cout << "[HandTracker] output " << i << " name=" << name.get() << " shape=[";
        for (size_t j = 0; j < shp.size(); ++j) {
            std::cout << shp[j];
            if (j + 1 < shp.size()) std::cout << ", ";
        }
        std::cout << "]\n";
    }

    std::cout << "[HandTracker] model loaded: " << modelPath
              << "  in=" << session_.GetInputCount()
              << "  out=" << session_.GetOutputCount() << "\n";
}

// ---------------------------------------------------------------------------
// Preprocess: centered letterbox -> CHW float32 [0,1]
// ---------------------------------------------------------------------------

cv::Mat HandTracker::preprocess(const cv::Mat& frame,
                                float& padXOut,
                                float& padYOut) const {
    int iw = inputSize_;
    int ih = inputSize_;

    LetterboxInfo lb;
    lb.scale = std::min(static_cast<float>(iw) / frame.cols,
                        static_cast<float>(ih) / frame.rows);

    lb.newW = static_cast<int>(std::round(frame.cols * lb.scale));
    lb.newH = static_cast<int>(std::round(frame.rows * lb.scale));
    lb.padX = (iw - lb.newW) / 2;
    lb.padY = (ih - lb.newH) / 2;

    padXOut = static_cast<float>(lb.padX);
    padYOut = static_cast<float>(lb.padY);

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(lb.newW, lb.newH));

    cv::Mat padded(ih, iw, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(lb.padX, lb.padY, lb.newW, lb.newH)));

    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.f / 255.f);

    std::vector<cv::Mat> chans(3);
    cv::split(rgb, chans);

    cv::Mat chw;
    cv::vconcat(std::vector<cv::Mat>{
        chans[0].reshape(1, 1),
        chans[1].reshape(1, 1),
        chans[2].reshape(1, 1)
    }, chw);

    return chw.reshape(1, {1, 3, ih, iw});
}

// ---------------------------------------------------------------------------
// Postprocess
// ---------------------------------------------------------------------------

HandData HandTracker::postprocess(const Ort::Value& output,
                                  float padX,
                                  float padY,
                                  int origW,
                                  int origH) const {
    HandData data;

    auto shape = output.GetTensorTypeAndShapeInfo().GetShape();
    const float* raw = output.GetTensorData<float>();

    static bool printedDebug = false;
    if (!printedDebug) {
        printedDebug = true;

        std::cout << "\n[HandTracker] ===== ONNX OUTPUT DEBUG =====\n";
        std::cout << "[HandTracker] shape rank: " << shape.size() << "\n";
        std::cout << "[HandTracker] shape: [";
        for (size_t i = 0; i < shape.size(); ++i) {
            std::cout << shape[i];
            if (i + 1 < shape.size()) std::cout << ", ";
        }
        std::cout << "]\n";

        auto info = output.GetTensorTypeAndShapeInfo();
        size_t total = info.GetElementCount();
        std::cout << "[HandTracker] total elements: " << total << "\n";

        size_t dumpCount = std::min<size_t>(40, total);
        std::cout << "[HandTracker] first " << dumpCount << " raw values:\n";
        for (size_t i = 0; i < dumpCount; ++i) {
            std::cout << raw[i] << ((i + 1) % 8 == 0 ? "\n" : " ");
        }
        std::cout << "\n";

        if (shape.size() == 3) {
            int64_t a = shape[0], b = shape[1], c = shape[2];
            std::cout << "[HandTracker] possible interpretations:\n";
            std::cout << "  batch=" << a << ", channels=" << b << ", dets=" << c << "\n";
            std::cout << "  batch=" << a << ", dets=" << b << ", channels=" << c << "\n";
        }

        std::cout << "[HandTracker] =============================\n\n";
    }

    if (shape.size() != 3) return data;

    int64_t dim1 = shape[1];
    int64_t dim2 = shape[2];

    // For stock Ultralytics pose often [1, 56/68, N]
    // For your custom hand model we observed [1, 300, 69]
    bool transposed = dim1 < dim2;

    int numDets = transposed ? static_cast<int>(dim2) : static_cast<int>(dim1);
    int stride  = transposed ? static_cast<int>(dim1) : static_cast<int>(dim2);

    if (numDets <= 0 || stride <= 0) return data;

    auto val = [&](int det, int col) -> float {
        return transposed ? raw[col * numDets + det]
                          : raw[det * stride + col];
    };

    int confCol = 4;
    int kptStart = 5;

    // Custom hand model exported as [1,300,69]:
    // 4 bbox + 1 conf + 1 class + 21*3 keypoints = 69
    if (stride == 69) {
        kptStart = 6;
    }

    if (stride <= kptStart) return data;

    int nKpts = (stride - kptStart) / 3;
    if (nKpts <= 0) return data;

    float bestConf = -1.f;
    int bestIdx = -1;

    for (int d = 0; d < numDets; ++d) {
        float c = val(d, confCol);
        if (c > bestConf) {
            bestConf = c;
            bestIdx = d;
        }
    }

    if (bestIdx < 0 || bestConf < confThreshold_) return data;

    static bool dumped = false;
    if (!dumped) {
        dumped = true;
        std::cout << "bestConf=" << bestConf << "\n";
        std::cout << "numDets=" << numDets
                  << " stride=" << stride
                  << " transposed=" << transposed
                  << " kptStart=" << kptStart
                  << " nKpts=" << nKpts << "\n";

        for (int k = 0; k < std::min(nKpts, 5); ++k) {
            float kx = val(bestIdx, kptStart + k * 3 + 0);
            float ky = val(bestIdx, kptStart + k * 3 + 1);
            float kc = val(bestIdx, kptStart + k * 3 + 2);
            std::cout << "kpt[" << k << "] raw: x=" << kx
                      << " y=" << ky
                      << " c=" << kc << "\n";
        }
    }

    const float scale = std::min(static_cast<float>(inputSize_) / origW,
                                 static_cast<float>(inputSize_) / origH);

    data.visible = true;
    data.landmarks.reserve(nKpts);

    float sx = 0.f;
    float sy = 0.f;

    for (int k = 0; k < nKpts; ++k) {
        float x = val(bestIdx, kptStart + k * 3 + 0);
        float y = val(bestIdx, kptStart + k * 3 + 1);
        float kpConf = val(bestIdx, kptStart + k * 3 + 2);

        // Ignore very weak keypoints if needed
        (void)kpConf;

        x = (x - padX) / scale;
        y = (y - padY) / scale;

        x = clamp(x, 0.f, static_cast<float>(origW - 1));
        y = clamp(y, 0.f, static_cast<float>(origH - 1));

        float nx = x / static_cast<float>(origW);
        float ny = y / static_cast<float>(origH);

        nx = clamp(nx, 0.f, 1.f);
        ny = clamp(ny, 0.f, 1.f);

        data.landmarks.emplace_back(nx, ny);
        sx += nx;
        sy += ny;
    }

    if (!data.landmarks.empty()) {
        data.wrist = data.landmarks[0];
        data.center = {sx / nKpts, sy / nKpts};
    }

    if (nKpts >= 21) {
        static const int mcps[5] = {1, 5, 9, 13, 17};
        static const int pips[5] = {2, 6, 10, 14, 18};
        static const int tips[5] = {4, 8, 12, 16, 20};

        data.fingers.reserve(5);

        for (int i = 0; i < 5; ++i) {
            cv::Point3f mcp(data.landmarks[mcps[i]].x, data.landmarks[mcps[i]].y, 0.f);
            cv::Point3f pip(data.landmarks[pips[i]].x, data.landmarks[pips[i]].y, 0.f);
            cv::Point3f tip(data.landmarks[tips[i]].x, data.landmarks[tips[i]].y, 0.f);

            float openRatio = clamp((angleDegrees(mcp, pip, tip) - 80.f) / 100.f, 0.f, 1.f);

            FingerData f;
            f.tip = data.landmarks[tips[i]];
            f.pip = data.landmarks[pips[i]];
            f.curl = 1.f - openRatio;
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

    float padX = 0.f;
    float padY = 0.f;
    cv::Mat blob = preprocess(frame, padX, padY);

    std::array<int64_t, 4> shape = {
        1, 3, static_cast<int64_t>(inputSize_), static_cast<int64_t>(inputSize_)
    };

    auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo,
        reinterpret_cast<float*>(blob.data),
        blob.total(),
        shape.data(),
        shape.size()
    );

    auto outputs = session_.Run(
        Ort::RunOptions{nullptr},
        inputNamesCStr_.data(), &inputTensor, 1,
        outputNamesCStr_.data(), outputNamesCStr_.size()
    );

    return postprocess(outputs[0], padX, padY, frame.cols, frame.rows);
}

// ---------------------------------------------------------------------------
// drawKeypoints
// ---------------------------------------------------------------------------

void HandTracker::drawKeypoints(cv::Mat& frame, const HandData& data) {
    if (!data.visible) return;

    for (const auto& lm : data.landmarks) {
        int x = static_cast<int>(lm.x * frame.cols);
        int y = static_cast<int>(lm.y * frame.rows);

        x = std::max(0, std::min(frame.cols - 1, x));
        y = std::max(0, std::min(frame.rows - 1, y));

        cv::circle(frame, {x, y}, 4, {0, 255, 0}, -1);
    }

    static const std::vector<std::pair<int, int>> kEdges = {
        {0,1},{1,2},{2,3},{3,4},
        {0,5},{5,6},{6,7},{7,8},
        {0,9},{9,10},{10,11},{11,12},
        {0,13},{13,14},{14,15},{15,16},
        {0,17},{17,18},{18,19},{19,20}
    };

    for (const auto& e : kEdges) {
        if (static_cast<size_t>(e.first) >= data.landmarks.size()) continue;
        if (static_cast<size_t>(e.second) >= data.landmarks.size()) continue;

        const auto& a = data.landmarks[e.first];
        const auto& b = data.landmarks[e.second];

        int ax = static_cast<int>(a.x * frame.cols);
        int ay = static_cast<int>(a.y * frame.rows);
        int bx = static_cast<int>(b.x * frame.cols);
        int by = static_cast<int>(b.y * frame.rows);

        ax = std::max(0, std::min(frame.cols - 1, ax));
        ay = std::max(0, std::min(frame.rows - 1, ay));
        bx = std::max(0, std::min(frame.cols - 1, bx));
        by = std::max(0, std::min(frame.rows - 1, by));

        cv::line(frame, {ax, ay}, {bx, by}, {255, 128, 0}, 2);
    }

    std::string label = g_useCuda ? "YOLO-ONNX [CUDA]" : "YOLO-ONNX [CPU]";
    cv::putText(frame, label, {20, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 255, 0}, 2);
}

// ---------------------------------------------------------------------------
// HandData helpers
// ---------------------------------------------------------------------------

float HandData::averageCurl() const {
    if (fingers.empty()) return 0.f;
    float t = 0.f;
    for (const auto& f : fingers) t += f.curl;
    return t / static_cast<float>(fingers.size());
}

float HandData::pinchDistance() const {
    if (landmarks.size() < 9) return 1.f;
    return static_cast<float>(cv::norm(landmarks[4] - landmarks[8]));
}