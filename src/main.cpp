#include "HandTracker.hpp"
#include "MidiSender.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>

int main() {
    std::cout << "Opening camera..." << std::endl;

    cv::VideoCapture cap(0, cv::CAP_V4L2);
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    if (!cap.isOpened()) {
        std::cerr << "Camera error" << std::endl;
        return -1;
    }

    std::cout << "Loading MediaPipe hand model..." << std::endl;
    HandTracker tracker("../models/hand_landmarker.task", 1);
    std::cout << "Model loaded OK" << std::endl;

    MidiSender midi;
    if (!midi.openVirtualPort("cv-synth-mediapipe")) {
        std::cerr << "Could not open virtual MIDI output" << std::endl;
        return -1;
    }

    std::cout << "MIDI map: finger curl -> CC20..24, X->CC74, Y->CC71, openness->CC1" << std::endl;

    cv::Mat frame;
    while (true) {
        cap >> frame;
        if (frame.empty()) {
            std::cerr << "Empty frame" << std::endl;
            break;
        }
        // std::cout << "Loop running" << std::endl;

        HandData hand = tracker.detect(frame);
        tracker.drawKeypoints(frame, hand);

        if (hand.visible && hand.fingers.size() == 5) {
            static const int kFingerCC[5] = {20, 21, 22, 23, 24};  // thumb -> pinky
            for (int i = 0; i < 5; ++i) {
                midi.sendCC(kFingerCC[i], hand.fingers[i].curl);
            }

            // Position-based synth controls.
            midi.sendCC(CC::CUTOFF, hand.center.x);
            midi.sendCC(CC::RESONANCE, 1.0f - hand.center.y);
            midi.sendCC(CC::LFO_RATE, 1.0f - hand.averageCurl());

            cv::putText(
                frame,
                "CC20-24 curl | CC74 X | CC71 Y | CC76 openness",
                cv::Point(20, 60),
                cv::FONT_HERSHEY_SIMPLEX,
                0.6,
                cv::Scalar(255, 255, 0),
                2
            );
        }

        cv::imshow("cv-synth", frame);

        int key = cv::waitKey(1);
        if (key == 'q' || key == 27) break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}