#pragma once
// GestureMapper — converts HandData landmarks into SynthParams for MIDI control.
// Uses exponential moving average smoothing to reduce jitter.
//
// Gesture -> CC mapping:
//   pinch distance (thumb#4 <-> index#8)     -> cutoff  (CC74)
//   hand openness  (avg tip distance/wrist)  -> lfo_rate (CC76)
//   finger count   (extended fingers 0-5)    -> resonance (CC71)
//   wrist Y        (vertical hand position)  -> reverb  (CC91)
//   hand tilt      (wrist->midMCP angle)     -> attack   (CC73)

#include "HandTracker.hpp"
#include "MidiSender.hpp"
#include <array>
#include <cmath>

// ---------------------------------------------------------------------------
// Smoothed value — exponential moving average to reduce landmark jitter
// ---------------------------------------------------------------------------
struct Smoother {
    float value = 0.f;
    float alpha = 0.15f;  // 0.05 = very smooth (more lag), 0.3 = responsive (more noise)

    float update(float newVal) {
        value = alpha * newVal + (1.f - alpha) * value;
        return value;
    }

    void reset(float v = 0.f) { value = v; }
};

// ---------------------------------------------------------------------------
// GestureMapper
// ---------------------------------------------------------------------------
class GestureMapper {
public:
    explicit GestureMapper(float smoothing = 0.15f) {
        for (auto& s : smoothers_) s.alpha = smoothing;
    }

    // Call once per frame. Returns SynthParams in [0..1] range.
    SynthParams map(const HandData& hand) {
        if (!hand.visible || hand.landmarks.size() < 21)
            return lastParams_;

        const cv::Point2f& wrist    = hand.landmarks[0];
        const cv::Point2f& thumbTip = hand.landmarks[4];
        const cv::Point2f& indexTip = hand.landmarks[8];
        const cv::Point2f& midMCP   = hand.landmarks[9];

        // 1. Pinch distance: thumb tip <-> index tip
        //    Typical range: 0.02 (touching) .. 0.25 (fully apart)
        float pinch = dist(thumbTip, indexTip);
        float cutoff = smoothers_[0].update(remap(pinch, 0.02f, 0.25f));

        // 2. Hand openness: average distance of all 5 fingertips from wrist
        //    Typical range: 0.05 (fist) .. 0.35 (fully open)
        static const int kTips[5] = {4, 8, 12, 16, 20};
        float tipSum = 0.f;
        for (int id : kTips) tipSum += dist(hand.landmarks[id], wrist);
        float openness = smoothers_[1].update(remap(tipSum / 5.f, 0.05f, 0.35f));

        // 3. Finger count: number of extended fingers (0-5), discrete steps
        int extCount = 0;
        for (const auto& f : hand.fingers) extCount += f.extended ? 1 : 0;
        float resonance = smoothers_[2].update(static_cast<float>(extCount) / 5.f);

        // 4. Wrist Y: vertical hand position (inverted — hand high = more reverb)
        float reverb = smoothers_[3].update(1.f - wrist.y);

        // 5. Hand tilt: angle of wrist->midMCP from vertical (-90..+90 -> 0..1)
        float dx    = midMCP.x - wrist.x;
        float dy    = midMCP.y - wrist.y;
        float tiltDeg = std::atan2(dx, -dy) * 180.f / static_cast<float>(CV_PI);
        float attack = smoothers_[4].update(remap(tiltDeg, -60.f, 60.f));

        SynthParams p;
        p.cutoff    = cutoff;
        p.lfo_rate  = openness;
        p.resonance = resonance;
        p.reverb    = reverb;
        p.attack    = attack;
        p.release   = 0.f;   // unused — reserved for future gesture

        lastParams_ = p;
        return p;
    }

    // Draw minimal HUD: pinch line + CC values on frame
    static void drawHUD(cv::Mat& frame, const SynthParams& p, const HandData& hand) {
        if (!hand.visible || hand.landmarks.size() < 9) return;

        auto toCC = [](float v) { return static_cast<int>(v * 127.f); };

        // Pinch line between thumb tip and index tip
        cv::Point2i thumbPx = toPixel(hand.landmarks[4], frame);
        cv::Point2i indexPx = toPixel(hand.landmarks[8], frame);
        cv::circle(frame, thumbPx, 7, {0, 255, 255}, -1);
        cv::circle(frame, indexPx, 7, {0, 255, 255}, -1);
        cv::line(frame, thumbPx, indexPx, {0, 200, 255}, 2);

        // CC readout
        char buf[180];
        snprintf(buf, sizeof(buf),
            "Pinch(cutoff)=%d | Open(lfo)=%d | Fingers(res)=%d | Y(rev)=%d | Tilt(atk)=%d",
            toCC(p.cutoff), toCC(p.lfo_rate), toCC(p.resonance),
            toCC(p.reverb), toCC(p.attack));
        cv::putText(frame, buf, {10, 30},
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 255, 0}, 1);
    }

private:
    std::array<Smoother, 5> smoothers_{};
    SynthParams lastParams_{};

    static float dist(const cv::Point2f& a, const cv::Point2f& b) {
        float dx = a.x - b.x, dy = a.y - b.y;
        return std::sqrt(dx * dx + dy * dy);
    }

    // Clamp-remap v from [inLo..inHi] -> [0..1]
    static float remap(float v, float inLo, float inHi) {
        float r = (v - inLo) / (inHi - inLo);
        return r < 0.f ? 0.f : (r > 1.f ? 1.f : r);
    }

    static cv::Point2i toPixel(const cv::Point2f& p, const cv::Mat& frame) {
        return {
            static_cast<int>(p.x * frame.cols),
            static_cast<int>(p.y * frame.rows)
        };
    }
};
