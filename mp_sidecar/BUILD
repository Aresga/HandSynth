# Bazel BUILD for the MediaPipe hand-tracking sidecar.
# Build from ~/mediapipe repo root:
#   cp -r <HandSynth>/mp_sidecar ~/mediapipe/mp_sidecar
#   cd ~/mediapipe
#   bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 //mp_sidecar:mp_hand_sidecar

cc_binary(
    name = "mp_hand_sidecar",
    srcs = ["mp_hand_sidecar.cc"],
    deps = [
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:classification_cc_proto",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:image_frame_opencv",
        "//mediapipe/tasks/cc/core:base_options",
        "//mediapipe/tasks/cc/vision/core:running_mode",
        "//mediapipe/tasks/cc/vision/hand_landmarker",
        "//mediapipe/tasks/cc/vision/hand_landmarker:hand_landmarker_result",
        "@com_google_absl//absl/status:statusor",
        "@opencv//:opencv",
    ],
)
