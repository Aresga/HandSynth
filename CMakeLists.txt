cmake_minimum_required(VERSION 3.16)
project(cv_synth)

set(CMAKE_CXX_STANDARD 17)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(OpenCV REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(RTMIDI REQUIRED rtmidi)

# ONNX Runtime
# Install: https://github.com/microsoft/onnxruntime/releases
# Ubuntu quick-install:
#   ORT_VER=1.20.1
#   wget https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz
#   tar -xzf onnxruntime-linux-x64-${ORT_VER}.tgz -C /opt
#   cmake -B build -DORT_ROOT=/opt/onnxruntime-linux-x64-${ORT_VER} .
set(ORT_ROOT "/opt/onnxruntime" CACHE PATH "ONNX Runtime root (contains include/ and lib/)")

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

message(STATUS "ONNX Runtime include: ${ORT_INCLUDE_DIR}")
message(STATUS "ONNX Runtime lib:     ${ORT_LIB}")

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

target_link_libraries(cv_synth
    ${OpenCV_LIBS}
    ${RTMIDI_LIBRARIES}
    ${ORT_LIB}
    pthread
)

# RPATH so the binary finds libonnxruntime.so at runtime without LD_LIBRARY_PATH
set_target_properties(cv_synth PROPERTIES
    BUILD_RPATH   "${ORT_ROOT}/lib"
    INSTALL_RPATH "${ORT_ROOT}/lib"
)
