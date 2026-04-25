#pragma once
// Shared data model for landmark data passed from mp_hand_sidecar via NDJSON.
// No MediaPipe headers here — this is pure CMake-land.

#include <string>
#include <vector>
#include <cmath>

namespace hs {

struct Landmark {
    float x{0.f};
    float y{0.f};
    float z{0.f};
};

struct Hand {
    std::string label;        // "Left" or "Right"
    float       score{0.f};   // handedness confidence
    std::vector<Landmark> landmarks; // 21 points

    // Convenience: landmark by well-known index.
    const Landmark& lm(int idx) const { return landmarks[static_cast<size_t>(idx)]; }
    bool valid() const { return landmarks.size() == 21; }

    // Pinch distance (thumb tip #4 to index tip #8), normalized 0..~0.3
    float pinchDist() const {
        if (!valid()) return 1.f;
        const float dx = lm(4).x - lm(8).x;
        const float dy = lm(4).y - lm(8).y;
        return std::sqrt(dx * dx + dy * dy);
    }

    // Average of wrist (0), middle MCP (9), middle tip (12) y — crude hand height.
    float centerY() const {
        if (!valid()) return 0.5f;
        return (lm(0).y + lm(9).y + lm(12).y) / 3.f;
    }

    float centerX() const {
        if (!valid()) return 0.5f;
        return (lm(0).x + lm(9).x + lm(12).x) / 3.f;
    }
};

struct Frame {
    long long frame_id{-1};
    std::vector<Hand> hands;
    bool valid() const { return frame_id >= 0; }
};

} // namespace hs
