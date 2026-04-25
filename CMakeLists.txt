cmake_minimum_required(VERSION 3.16)
project(cv_synth)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(RTMIDI REQUIRED rtmidi)

# MediaPipe Tasks C++ root (set with: -DMEDIAPIPE_TASKS_ROOT=/path/to/mediapipe)
set(MEDIAPIPE_TASKS_ROOT "/opt/mediapipe" CACHE PATH "MediaPipe Tasks C++ SDK root")

find_path(MEDIAPIPE_INCLUDE_DIR
    NAMES mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker.h
    PATHS
        ${MEDIAPIPE_TASKS_ROOT}/include
        /usr/local/include
        /usr/include
)

find_library(MEDIAPIPE_VISION_LIB
    NAMES mediapipe_tasks_vision
    PATHS
        ${MEDIAPIPE_TASKS_ROOT}/lib
        /usr/local/lib
        /usr/lib
)

find_library(MEDIAPIPE_FRAMEWORK_LIB
    NAMES mediapipe_framework
    PATHS
        ${MEDIAPIPE_TASKS_ROOT}/lib
        /usr/local/lib
        /usr/lib
)

if (NOT MEDIAPIPE_INCLUDE_DIR OR NOT MEDIAPIPE_VISION_LIB OR NOT MEDIAPIPE_FRAMEWORK_LIB)
    message(FATAL_ERROR
        "MediaPipe C++ dependency not found.\n"
        "Install MediaPipe Tasks C++ and set -DMEDIAPIPE_TASKS_ROOT=<sdk_root>.\n"
        "Expected headers: <sdk_root>/include/mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker.h\n"
        "Expected libs: <sdk_root>/lib/libmediapipe_tasks_vision.so and libmediapipe_framework.so"
    )
endif()

include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${MEDIAPIPE_INCLUDE_DIR}
    ${RTMIDI_INCLUDE_DIRS}
    include/
)

file(GLOB SOURCES "src/*.cpp")

add_executable(cv_synth ${SOURCES})

target_link_libraries(cv_synth
    ${OpenCV_LIBS}
    ${RTMIDI_LIBRARIES}
    ${MEDIAPIPE_VISION_LIB}
    ${MEDIAPIPE_FRAMEWORK_LIB}
)