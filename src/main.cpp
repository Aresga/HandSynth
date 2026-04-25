#include "HandTracker.hpp"
#include "MidiSender.hpp"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <cstdlib>

int main(int argc, char* argv[]) {
    // Allow overriding sidecar path at runtime:
    //   ./cv_synth /path/to/mp_hand_sidecar /path/to/hand_landmarker.task
    const std::string sidecarPath = (argc > 1)
        ? argv[1]
        : "../mediapipe/bazel-bin/mp_sidecar/mp_hand_sidecar";
    const std::string modelPath = (argc > 2)
        ? argv[2]
        : "models/hand_landmarker.task";

    std::cout << "[cv_synth] Spawning sidecar: " << sidecarPath << "\n";
    std::cout << "[cv_synth] Model: " << modelPath << "\n";

    HandTracker tracker(sidecarPath, modelPath, /*numHands=*/1);

    MidiSender midi;
    if (!midi.openVirtualPort("cv-synth-mediapipe")) {
        std::cerr << "[cv_synth] Could not open virtual MIDI output\n";
        return -1;
    }
    std::cout << "[cv_synth] MIDI map: finger curl->CC20..24, X->CC74, Y->CC71, openness->CC1\n";

    // Open a display window to show a simple status/feedback view.
    // We no longer capture from the camera here — the sidecar owns the camera.
    cv::Mat canvas(480, 640, CV_8UC3, cv::Scalar(20, 20, 20));

    while (true) {
        // Pull latest hand data from sidecar.
        HandData hand = tracker.detect(canvas);

        // Clear canvas.
        canvas.setTo(cv::Scalar(20, 20, 20));
        tracker.drawKeypoints(canvas, hand);

        if (hand.visible && hand.fingers.size() == 5) {
            static const int kFingerCC[5] = {20, 21, 22, 23, 24};
            for (int i = 0; i < 5; ++i)
                midi.sendCC(kFingerCC[i], hand.fingers[i].curl);

            midi.sendCC(CC::CUTOFF,    hand.center.x);
            midi.sendCC(CC::RESONANCE, 1.f - hand.center.y);
            midi.sendCC(CC::LFO_RATE,  1.f - hand.averageCurl());

            cv::putText(canvas,
                "CC20-24 curl | CC74 X | CC71 Y | CC1 openness",
                cv::Point(20, 60), cv::FONT_HERSHEY_SIMPLEX,
                0.55, cv::Scalar(255, 255, 0), 1);
        } else {
            cv::putText(canvas, "Waiting for hand...",
                cv::Point(20, 60), cv::FONT_HERSHEY_SIMPLEX,
                0.7, cv::Scalar(180, 180, 180), 2);
        }

        cv::imshow("cv-synth", canvas);
        int key = cv::waitKey(16); // ~60 fps display
        if (key == 'q' || key == 27) break;
    }

    cv::destroyAllWindows();
    return 0;
}
