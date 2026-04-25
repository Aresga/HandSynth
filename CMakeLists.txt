cmake_minimum_required(VERSION 3.16)
project(cv_synth)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Dependencies: OpenCV + RtMidi only. MediaPipe is handled by the Bazel
# sidecar (mp_sidecar/) and is NOT linked here.
# ---------------------------------------------------------------------------

find_package(OpenCV REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(RTMIDI REQUIRED rtmidi)

# ---------------------------------------------------------------------------
# cv_synth target
# ---------------------------------------------------------------------------

add_executable(cv_synth
    src/main.cpp
    src/HandTracker.cpp
    src/LandmarkClient.cpp
    src/MidiSender.cpp
    src/GestureMapper.cpp
)

target_include_directories(cv_synth PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${RTMIDI_INCLUDE_DIRS}
    include
)

target_link_libraries(cv_synth PRIVATE
    ${OpenCV_LIBS}
    ${RTMIDI_LIBRARIES}
    pthread
)

target_compile_options(cv_synth PRIVATE -Wall -Wextra -O2)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

message(STATUS "OpenCV version : ${OpenCV_VERSION}")
message(STATUS "RtMidi CFLAGS : ${RTMIDI_CFLAGS_OTHER}")
message(STATUS "")
message(STATUS "=== HandSynth build info ===")
message(STATUS " cv_synth links: OpenCV + RtMidi + pthread ONLY")
message(STATUS " MediaPipe runs as a sidecar (Bazel). See mp_sidecar/")
message(STATUS "")
message(STATUS " Quick start:")
message(STATUS "   1. Copy mp_sidecar/ into ~/mediapipe/")
message(STATUS "   2. cd ~/mediapipe && bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 //mp_sidecar:mp_hand_sidecar")
message(STATUS "   3. cmake -B build . && cmake --build build")
message(STATUS "   4. ./build/cv_synth ~/mediapipe/bazel-bin/mp_sidecar/mp_hand_sidecar models/hand_landmarker.task")
