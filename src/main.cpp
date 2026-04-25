#include "HandTracker.hpp"
#include "MidiSender.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>

int main(int argc, char** argv) {
    // Optional args:
    //   argv[1] = path to yolo_hand_sidecar.py  (default: py/yolo_hand_sidecar.py)
    //   argv[2] = path to YOLO model .pt        (default: models/yolo11n-pose.pt)
    const std::string sidecar = (argc > 1) ? argv[1] : "py/yolo_hand_sidecar.py";
    const std::string model   = (argc > 2) ? argv[2] : "models/yolo11n-pose.pt";

    std::cout << "[cv_synth] sidecar: " << sidecar << "\n";
    std::cout << "[cv_synth] model:   " << model   << "\n";

    std::cout << "Opening camera...\n";
    cv::VideoCapture cap(0, cv::CAP_V4L2);
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH,  1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    if (!cap.isOpened()) {
        std::cerr << "Camera error\n";
        return -1;
    }

    std::cout << "Loading YOLO hand tracker...\n";
    HandTracker tracker(sidecar, model, /*numHands=*/1);
    std::cout << "Tracker ready\n";

    MidiSender midi;
    if (!midi.openVirtualPort("cv-synth-yolo")) {
        std::cerr << "Could not open virtual MIDI output\n";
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
            midi.sendCC(CC::RESONANCE, 1.0f - hand.center.y);
            midi.sendCC(CC::LFO_RATE,  1.0f - hand.averageCurl());

            cv::putText(frame,
                "CC20-24 curl | CC74 X | CC71 Y | CC76 openness",
                cv::Point(20, 60), cv::FONT_HERSHEY_SIMPLEX,
                0.6, cv::Scalar(255, 255, 0), 2);
        }

        cv::imshow("cv-synth", frame);
        int key = cv::waitKey(1);
        if (key == 'q' || key == 27) break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
