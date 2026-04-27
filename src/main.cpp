#include "HandTracker.hpp"
#include "GestureMapper.hpp"
#include "MidiSender.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>

int main(int argc, char** argv) {
    const std::string modelPath =
        (argc > 1) ? argv[1] : "models/hand_keypoints.onnx";

    std::cout << "[cv_synth] model: " << modelPath << "\n";
    std::cout << "Opening camera...\n";

    cv::VideoCapture cap(0, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        std::cerr << "Camera error\n";
        return -1;
    }

    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    std::cout << "Requested camera size: 1280 x 720\n";
    std::cout << "Actual camera size: "
              << cap.get(cv::CAP_PROP_FRAME_WIDTH) << " x "
              << cap.get(cv::CAP_PROP_FRAME_HEIGHT) << "\n";

    std::cout << "Loading ONNX model...\n";
    HandTracker tracker(modelPath);
    std::cout << "Model loaded OK\n";

    GestureMapper mapper(0.12f);  // smoothing factor: lower = smoother

    MidiSender midi;
    if (!midi.openVirtualPort("cv-synth-yolo")) {
        std::cerr << "Could not open virtual MIDI port\n";
        return -1;
    }

    std::cout << "Gesture map:\n"
              << "  thumb<->index pinch   -> CC" << CC::CUTOFF    << " cutoff\n"
              << "  hand openness         -> CC" << CC::LFO_RATE  << " lfo_rate\n"
              << "  finger count (0-5)    -> CC" << CC::RESONANCE << " resonance\n"
              << "  wrist Y position      -> CC" << CC::REVERB    << " reverb\n"
              << "  hand tilt             -> CC" << CC::ATTACK    << " attack\n"
              << "  hand envelope         -> CC" << CC::ALIEN_T   << " alienT\n"
              << "[q] quit  [m] mirror  [d] toggle debug skeleton\n";

    cv::Mat frame;
    bool mirrorPreview = true;
    bool debugSkeleton = false;
    bool printedFrameInfo = false;

    while (true) {
        cap >> frame;
        if (frame.empty()) {
            std::cerr << "Empty frame\n";
            break;
        }

        if (!printedFrameInfo) {
            std::cout << "First frame size: "
                      << frame.cols << " x " << frame.rows << "\n";
            printedFrameInfo = true;
        }

        if (mirrorPreview)
            cv::flip(frame, frame, 1);

        // Catch the new list of hands
        std::vector<HandData> hands = tracker.detect(frame);

        // Sort hands left-to-right on the screen
        if (hands.size() > 1) {
            std::sort(hands.begin(), hands.end(), [](const HandData& a, const HandData& b) {
                return a.center.x < b.center.x;
            });
        }

        // Draw all skeletons if debug is on
        if (debugSkeleton) {
            for (const auto& h : hands) {
                tracker.drawKeypoints(frame, h);
            }
        }

        if (hands.empty()) {
            cv::putText(frame, "no hand detected",
                        {20, 30}, cv::FONT_HERSHEY_SIMPLEX,
                        0.6, {0, 100, 255}, 2);
        } else {
            // Process up to 2 hands safely
            for (size_t i = 0; i < hands.size(); ++i) {
                if (i > 1) break; // Security: Prevent processing 3+ hands and flooding the MIDI buffer

                if (hands[i].visible && hands[i].fingers.size() == 5) {
                    
                    if (i == 0) {
                        // LEFTMOST HAND
                        // Keep your original mapping for the first hand
                        SynthParams params = mapper.map(hands[i]);
                        midi.sendParams(params);
                        GestureMapper::drawHUD(frame, params, hands[i]);
                        cv::putText(frame, "LEFT", {10, 60}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 255, 0}, 2);
                    } 
                    else if (i == 1) {
                        // RIGHTMOST HAND
                        // Security Warning: Do not call midi.sendParams(params) here yet!
                        // If both hands send data to the same CCs, the MIDI buffer will crash.
                        // You will need a second GestureMapper or different CC targets for this hand.
                        cv::putText(frame, "RIGHT", {10, 90}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {255, 0, 0}, 2);
                    }
                }
            }
        }

        cv::imshow("Handsynth", frame);

        int key = cv::waitKey(1) & 0xFF;
        if (key == 'q') break;
        if (key == 'm') mirrorPreview = !mirrorPreview;
        if (key == 'd') {
            debugSkeleton = !debugSkeleton;
            std::cout << "debug skeleton: " << (debugSkeleton ? "ON" : "OFF") << "\n";
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
