#pragma once

// GestureMapper converts HandData landmarks into SynthParams for MIDI control.
//
// Keypoint order (this model has been confirmed to match MediaPipe's standard hand landmark order)
//   0=wrist | 1-4=thumb (tip=4) | 5-8=index (tip=8) | 9-12=middle (tip=12) | 13-16=ring (tip=16) | 17-20=pinky (tip=20)
//
// Gesture -> CC mapping:
//   pinch distance (thumb#20 <-> index#4)    -> cutoff   (CC74)
//   hand openness  (avg tip dist from wrist) -> lfo_rate (CC76)
//   finger count   (extended fingers 0-5)    -> resonance (CC71)
//   wrist Y        (vertical hand position)  -> reverb   (CC91)
//   hand tilt      (wrist->midMCP angle)     -> attack   (CC73)
//   hand envelope   (ring#12 <-> middle#8)    -> alienT   (CC64)


#include "HandTracker.hpp"
#include "MidiSender.hpp"
#include <array>
#include <cmath>

// Simple exponential smoother for continuous parameters
struct Smoother {
    float value = 0.f;
    float alpha = 0.15f;

    float update(float newVal) {
        value = alpha * newVal + (1.f - alpha) * value;
        return value;
    }
    void reset(float v = 0.f) { value = v; }
};

class GestureMapper {
public:
    explicit GestureMapper(float smoothing = 0.15f) {
        for (auto& s : smoothers_) s.alpha = smoothing;
    }

    SynthParams map(const HandData& hand) {
        if (!hand.visible || hand.landmarks.size() < 21)
            return lastParams_;

        const cv::Point2f& wrist    = hand.landmarks[0];
        const cv::Point2f& thumbTip = hand.landmarks[4];
        const cv::Point2f& indexTip = hand.landmarks[8];
        const cv::Point2f& midMCP   = hand.landmarks[9]; 
        const cv::Point2f& midTip   = hand.landmarks[12];
        const cv::Point2f& ringTip  = hand.landmarks[16];

        float alienT = dist(ringTip, midTip); 
        float envelope = smoothers_[0].update(remap(alienT, 0.02f, 0.25f));

        // Pinch: thumb tip(4) <-> index tip(8)
        float pinch  = dist(thumbTip, indexTip);
        float cutoff = smoothers_[0].update(remap(pinch, 0.02f, 0.25f));

        // Hand openness: avg of all 5 fingertips from wrist
        //    tips: thumb=4, index=8, middle=12, ring=16, pinky=20
        static const int kTips[5] = {4, 8, 12, 16, 20};
        float tipSum = 0.f;
        for (int id : kTips) tipSum += dist(hand.landmarks[id], wrist);
        float openness = smoothers_[1].update(remap(tipSum / 5.f, 0.05f, 0.35f));

        // Finger count — debounced (no EMA on discrete values)
        int extCount = 0;
        for (const auto& f : hand.fingers) extCount += f.extended ? 1 : 0;
        if (extCount == pendingCount_) {
            if (++fingerVotes_ >= kDebounceFrames)
                stableCount_ = extCount;
        } else {
            pendingCount_ = extCount;
            fingerVotes_  = 1;
        }
        float resonance = static_cast<float>(stableCount_) / 5.f;

        // Wrist Y (inverted: hand high = more reverb)
        float reverb = smoothers_[3].update(1.f - wrist.y);

        // Hand tilt: wrist -> middle MCP angle from vertical
        float dx      = midMCP.x - wrist.x;
        float dy      = midMCP.y - wrist.y;
        float tiltDeg = std::atan2(dx, -dy) * 180.f / static_cast<float>(CV_PI);
        float attack  = smoothers_[4].update(remap(tiltDeg, -60.f, 60.f));

        SynthParams p;
        p.cutoff    = cutoff;
        p.lfo_rate  = openness;
        p.resonance = resonance;
        p.reverb    = reverb;
        p.attack    = attack;
        p.alienT    = envelope;
        p.release   = 0.f;

        lastParams_ = p;
        return p;
    }

    // Draw parameter values and pinch line on the frame 
    static void drawHUD(cv::Mat& frame, const SynthParams& p, const HandData& hand) {
        if (!hand.visible || hand.landmarks.size() < 21) return;

        auto toCC = [](float v) { return static_cast<int>(v * 127.f); };

        // Pinch line: thumb tip(4) <-> index tip(8)
        cv::Point2i thumbPx = toPixel(hand.landmarks[4], frame);
        cv::Point2i indexPx = toPixel(hand.landmarks[8],  frame);
        cv::circle(frame, thumbPx, 7, {0, 255, 255}, -1);
        cv::circle(frame, indexPx, 7, {0, 255, 255}, -1);
        cv::line(frame, thumbPx, indexPx, {0, 200, 255}, 2);
        
        // Middle and ring fingertips line
        cv::Point2i midPx   = toPixel(hand.landmarks[12],  frame);
        cv::Point2i ringPx  = toPixel(hand.landmarks[16],  frame);
        cv::circle(frame, midPx, 7, {255, 0, 255}, -1);
        cv::circle(frame, ringPx, 7, {255, 0, 255}, -1);
        cv::line(frame, midPx, ringPx, {255, 0, 200}, 2);

        char buf[200];
        snprintf(buf, sizeof(buf),
            "Pinch(cutoff)=%d | Open(lfo)=%d | Fingers(res)=%d | Y(rev)=%d | Tilt(atk)=%d | Env(alienT)=%d",
            toCC(p.cutoff), toCC(p.lfo_rate), toCC(p.resonance),
            toCC(p.reverb), toCC(p.attack), toCC(p.alienT));
        
            cv::putText(frame, buf, {20, 30},
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, {255, 0, 0}, 1);
    }

private:
    std::array<Smoother, 5> smoothers_{};
    SynthParams lastParams_{};

    // Debounce state for finger count
    int stableCount_  = 0;
    int pendingCount_ = 0;
    int fingerVotes_  = 0;
    static constexpr int kDebounceFrames = 4;

    static float dist(const cv::Point2f& a, const cv::Point2f& b) {
        float dx = a.x - b.x, dy = a.y - b.y;
        return std::sqrt(dx * dx + dy * dy);
    }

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