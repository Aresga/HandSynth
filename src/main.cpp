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
    bool mirrorPreview = false;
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

        HandData hand = tracker.detect(frame);

        if (debugSkeleton)
            tracker.drawKeypoints(frame, hand);

        if (hand.visible && hand.fingers.size() == 5) {
            SynthParams params = mapper.map(hand);
            midi.sendParams(params);
            GestureMapper::drawHUD(frame, params, hand);
        } else {
            cv::putText(frame, "no hand detected",
                        {20, 30}, cv::FONT_HERSHEY_SIMPLEX,
                        0.6, {0, 100, 255}, 2);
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
