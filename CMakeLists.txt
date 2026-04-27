cmake_minimum_required(VERSION 3.16)
project(HandSynthcontrol)

set(CMAKE_CXX_STANDARD 17)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(OpenCV REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(RTMIDI REQUIRED rtmidi)

# ONNX Runtime
# Download the Linux x64 tarball from:
#   https://github.com/microsoft/onnxruntime/releases
#
# CPU-only (default):
#   ORT_VER=1.20.1
#   wget https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz
#   sudo tar -xzf onnxruntime-linux-x64-${ORT_VER}.tgz -C /opt
#   sudo ln -s /opt/onnxruntime-linux-x64-${ORT_VER} /opt/onnxruntime
#   cmake -B build -DORT_ROOT=/opt/onnxruntime .
#
# GPU (CUDA) build:
#   wget https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-gpu-${ORT_VER}.tgz
#   sudo tar -xzf onnxruntime-linux-x64-gpu-${ORT_VER}.tgz -C /opt
#   sudo ln -s /opt/onnxruntime-linux-x64-gpu-${ORT_VER} /opt/onnxruntime-gpu
#   cmake -B build -DORT_ROOT=/opt/onnxruntime-gpu -DWITH_CUDA=ON .
#   CV_SYNTH_USE_CUDA=1 ./build/cv_synth models/hand_keypoints.onnx
set(ORT_ROOT "/opt/onnxruntime" CACHE PATH
    "ONNX Runtime root directory (must contain include/ and lib/)")

option(WITH_CUDA "Link CUDA execution provider libs from ORT_ROOT" OFF)

find_path(ORT_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATHS ${ORT_ROOT}/include
    REQUIRED
)
find_library(ORT_LIB
    NAMES onnxruntime
    PATHS ${ORT_ROOT}/lib
    REQUIRED
)

message(STATUS "ORT include : ${ORT_INCLUDE_DIR}")
message(STATUS "ORT lib     : ${ORT_LIB}")
message(STATUS "WITH_CUDA   : ${WITH_CUDA}")

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${RTMIDI_INCLUDE_DIRS}
    ${ORT_INCLUDE_DIR}
    include/
)

file(GLOB SOURCES "src/*.cpp")
add_executable(cv_synth ${SOURCES})

# Base libs
target_link_libraries(cv_synth
    ${OpenCV_LIBS}
    ${RTMIDI_LIBRARIES}
    ${ORT_LIB}
    pthread
)

# CUDA EP provider libs (only needed when WITH_CUDA=ON)
if(WITH_CUDA)
    find_library(ORT_CUDA_LIB
        NAMES onnxruntime_providers_cuda
        PATHS ${ORT_ROOT}/lib
        REQUIRED
    )
    find_library(ORT_SHARED_LIB
        NAMES onnxruntime_providers_shared
        PATHS ${ORT_ROOT}/lib
        REQUIRED
    )
    target_link_libraries(cv_synth ${ORT_CUDA_LIB} ${ORT_SHARED_LIB})
    message(STATUS "CUDA EP libs linked")
endif()

# RPATH: binary finds libonnxruntime*.so at runtime without LD_LIBRARY_PATH
set_target_properties(cv_synth PROPERTIES
    BUILD_RPATH   "${ORT_ROOT}/lib"
    INSTALL_RPATH "${ORT_ROOT}/lib"
)
