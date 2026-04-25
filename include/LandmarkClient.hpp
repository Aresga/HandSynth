#pragma once
// LandmarkClient: spawns mp_hand_sidecar and reads NDJSON landmark frames
// from its stdout. No MediaPipe dependency here.

#include "LandmarkTypes.hpp"

#include <atomic>
#include <mutex>
#include <string>
#include <thread>

namespace hs {

class LandmarkClient {
public:
    explicit LandmarkClient(const std::string& sidecarPath,
                            const std::string& modelPath  = "models/hand_landmarker.task",
                            int                cameraIdx  = 0,
                            int                numHands   = 2);
    ~LandmarkClient();

    // Non-copyable.
    LandmarkClient(const LandmarkClient&)            = delete;
    LandmarkClient& operator=(const LandmarkClient&) = delete;

    // Returns the latest complete Frame. Thread-safe.
    Frame latest() const;

    bool running() const { return running_.load(); }

private:
    void readerLoop();
    static Frame parseLine(const std::string& line);

    FILE*             pipe_{nullptr};
    mutable std::mutex mutex_;
    Frame             latest_;
    std::thread       reader_;
    std::atomic<bool> running_{false};
};

} // namespace hs
