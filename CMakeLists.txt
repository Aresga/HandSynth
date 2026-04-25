cmake_minimum_required(VERSION 3.16)
project(cv_synth)

set(CMAKE_CXX_STANDARD 17)

# ---- Dependencies ----
find_package(OpenCV REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(RTMIDI REQUIRED rtmidi)

# ---- Includes ----
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${RTMIDI_INCLUDE_DIRS}
    include/
)

# ---- Sources (exclude sidecar files if any crept in) ----
file(GLOB SOURCES "src/*.cpp")

add_executable(cv_synth ${SOURCES})

target_link_libraries(cv_synth
    ${OpenCV_LIBS}
    ${RTMIDI_LIBRARIES}
    pthread
)
