#include "HandTracker.hpp"
#include "MidiSender.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>

int main(int argc, char** argv) {
    // argv[1] = path to ONNX model  (default: models/hand_keypoints.onnx)
    const std::string modelPath = (argc > 1) ? argv[1] : "models/hand_keypoints.onnx";
    std::cout << "[cv_synth] model: " << modelPath << "\n";

    std::cout << "Opening camera...\n";
    cv::VideoCapture cap(0, cv::CAP_V4L2);
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH,  1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    if (!cap.isOpened()) {
        std::cerr << "Camera error\n";
        return -1;
    }

    std::cout << "Loading ONNX model...\n";
    HandTracker tracker(modelPath);
    std::cout << "Model loaded OK\n";

    MidiSender midi;
    if (!midi.openVirtualPort("cv-synth-yolo")) {
        std::cerr << "Could not open virtual MIDI port\n";
        return -1;
    }

    std::cout << "MIDI map: finger curl -> CC20..24 | X->CC74 | Y->CC71 | openness->CC1\n";

    cv::Mat frame;
    while (true) {
        cap >> frame;
        if (frame.empty()) { std::cerr << "Empty frame\n"; break; }

        HandData hand = tracker.detect(frame);
        tracker.drawKeypoints(frame, hand);

        if (hand.visible && hand.fingers.size() == 5) {
            static const int kFingerCC[5] = {20, 21, 22, 23, 24};
            for (int i = 0; i < 5; ++i)
                midi.sendCC(kFingerCC[i], hand.fingers[i].curl);

            midi.sendCC(CC::CUTOFF,    hand.center.x);
            midi.sendCC(CC::RESONANCE, 1.f - hand.center.y);
            midi.sendCC(CC::LFO_RATE,  1.f - hand.averageCurl());

            cv::putText(frame,
                "CC20-24 curl | CC74 X | CC71 Y | CC1 openness",
                cv::Point(20, 60), cv::FONT_HERSHEY_SIMPLEX,
                0.6, cv::Scalar(255, 255, 0), 2);
        }

        cv::imshow("cv-synth", frame);
        if ((cv::waitKey(1) & 0xFF) == 'q') break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
