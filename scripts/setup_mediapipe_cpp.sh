#!/usr/bin/env bash
set -euo pipefail

# Builds and installs MediaPipe C++ artifacts needed by this project.
#
# Output layout (matches CMakeLists.txt expectations):
#   <sdk_root>/include/mediapipe/...
#   <sdk_root>/lib/libmediapipe_tasks_vision.so
FORCE_REBUILD=0
#
# Usage:
#   ./scripts/setup_mediapipe_cpp.sh
#   ./scripts/setup_mediapipe_cpp.sh --sdk-root "$HOME/.local/opt/mediapipe"
#   ./scripts/setup_mediapipe_cpp.sh --sdk-root /opt/mediapipe --install-deps

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SDK_ROOT="${HOME}/.local/opt/mediapipe"
INSTALL_DEPS=0
DOWNLOAD_MODEL=1
MEDIAPIPE_TAG="v0.10.14"
MEDIAPIPE_SRC_DIR="${PROJECT_ROOT}/third_party/mediapipe"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

print_help() {
  cat <<'EOF'
setup_mediapipe_cpp.sh

Options:
  --sdk-root <path>     Install headers/libs to this directory (default: ~/.local/opt/mediapipe)
  --install-deps        Install Ubuntu build dependencies with apt
  --skip-model          Skip downloading models/hand_landmarker.task
  --force               Rebuild/reinstall even if SDK files already exist
  --mediapipe-tag <tag> Git tag/branch to checkout (default: v0.10.14)
  -h, --help            Show this help

Notes:
  - This script uses Bazel to build MediaPipe C++.
  - You need sudo for --install-deps and for writing to privileged --sdk-root paths.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sdk-root)
      SDK_ROOT="${2:-}"
      shift 2
      ;;
    --install-deps)
      INSTALL_DEPS=1
      shift
      ;;
    --skip-model)
      DOWNLOAD_MODEL=0
      shift
      ;;
    --force)
      FORCE_REBUILD=1
      shift
      ;;
    --mediapipe-tag)
      MEDIAPIPE_TAG="${2:-}"
      shift 2
      ;;
    -h|--help)
      print_help
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      print_help
      exit 1
      ;;
  esac
done

if [[ -z "${SDK_ROOT}" ]]; then
  echo "SDK root cannot be empty." >&2
  exit 1
fi

if [[ "${FORCE_REBUILD}" -eq 0 ]] && \
   [[ -f "${SDK_ROOT}/include/mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker.h" ]] && \
   [[ -f "${SDK_ROOT}/include/mediapipe/tasks/cc/core/proto/base_options.pb.h" ]] && \
   [[ -f "${SDK_ROOT}/include/mediapipe/tasks/metadata/metadata_schema_generated.h" ]] && \
   [[ -f "${SDK_ROOT}/include/google/protobuf/generated_message_table_driven.h" ]] && \
   [[ -f "${SDK_ROOT}/include/flatbuffers/flatbuffers.h" ]] && \
   [[ -f "${SDK_ROOT}/include/tensorflow/lite/kernels/register.h" ]] && \
   [[ -f "${SDK_ROOT}/lib/libmediapipe_tasks_vision.so" ]]; then
  echo "MediaPipe SDK already present at ${SDK_ROOT}."
  echo "Skipping build. Use --force to rebuild."
  exit 0
fi

if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
  echo "Installing build dependencies..."
  sudo apt-get update
  sudo apt-get install -y \
    git curl unzip zip pkg-config \
    build-essential cmake python3 python3-pip \
    libopencv-dev \
    libabsl-dev \
    libflatbuffers-dev \
    libgoogle-glog-dev \
    openjdk-17-jdk
fi

if ! command -v bazel >/dev/null 2>&1; then
  echo "Bazel not found. Install Bazelisk (recommended) and expose it as 'bazel':" >&2
  echo "  sudo npm i -g @bazel/bazelisk && sudo ln -sf \$(command -v bazelisk) /usr/local/bin/bazel" >&2
  exit 1
fi

run_bazel() {
  (cd "${MEDIAPIPE_SRC_DIR}" && bazel "$@")
}

mkdir -p "$(dirname "${MEDIAPIPE_SRC_DIR}")"
if [[ ! -d "${MEDIAPIPE_SRC_DIR}/.git" ]]; then
  echo "Cloning MediaPipe source..."
  git clone https://github.com/google-ai-edge/mediapipe.git "${MEDIAPIPE_SRC_DIR}"
fi

echo "Checking out ${MEDIAPIPE_TAG}..."
git -C "${MEDIAPIPE_SRC_DIR}" fetch --tags
git -C "${MEDIAPIPE_SRC_DIR}" checkout "${MEDIAPIPE_TAG}"

echo "Building MediaPipe Tasks vision hand landmarker library..."
run_bazel build -c opt \
  --copt=-I/usr/include/opencv4 \
  --host_copt=-I/usr/include/opencv4 \
  //mediapipe/tasks/cc/vision/hand_landmarker:hand_landmarker

echo "Resolving Bazel output paths..."
EXEC_ROOT="$(run_bazel info execution_root)"

HANDLANDMARKER_REL="$(
  run_bazel cquery -c opt --output=files //mediapipe/tasks/cc/vision/hand_landmarker:hand_landmarker \
    | sed -n '/libhand_landmarker\.so$/p' \
    | head -n 1
)"

if [[ -z "${HANDLANDMARKER_REL}" ]]; then
  HANDLANDMARKER_REL="$(
    run_bazel cquery -c opt --output=files //mediapipe/tasks/cc/vision/hand_landmarker:hand_landmarker \
      | sed -n '/libmediapipe_tasks_vision\.so$/p' \
      | head -n 1
  )"
fi

if [[ -z "${HANDLANDMARKER_REL}" ]]; then
  echo "Could not locate built hand landmarker shared library in Bazel outputs." >&2
  echo "cquery output was:" >&2
  run_bazel cquery -c opt --output=files //mediapipe/tasks/cc/vision/hand_landmarker:hand_landmarker >&2 || true
  exit 1
fi

HANDLANDMARKER_ABS="${EXEC_ROOT}/${HANDLANDMARKER_REL}"
TFLITE_HEADER_DIR="${EXEC_ROOT}/external/org_tensorflow/tensorflow"
PROTOBUF_HEADER_DIR="${EXEC_ROOT}/external/com_google_protobuf/src/google"
ABSL_HEADER_DIR="${EXEC_ROOT}/external/com_google_absl/absl"
FLATBUFFERS_HEADER_DIR="${EXEC_ROOT}/external/flatbuffers/include/flatbuffers"
BAZEL_BIN_REL="${HANDLANDMARKER_REL%%/mediapipe/*}"
GENERATED_MEDIAPIPE_DIR="${EXEC_ROOT}/${BAZEL_BIN_REL}/mediapipe"
GENERATED_SO_DIR="${GENERATED_MEDIAPIPE_DIR}"

if [[ ! -d "${TFLITE_HEADER_DIR}" ]]; then
  echo "Could not locate TensorFlow Lite headers at: ${TFLITE_HEADER_DIR}" >&2
  exit 1
fi

if [[ ! -d "${PROTOBUF_HEADER_DIR}" ]]; then
  echo "Could not locate Protobuf headers at: ${PROTOBUF_HEADER_DIR}" >&2
  exit 1
fi

if [[ ! -d "${ABSL_HEADER_DIR}" ]]; then
  echo "Could not locate Abseil headers at: ${ABSL_HEADER_DIR}" >&2
  exit 1
fi

if [[ ! -d "${FLATBUFFERS_HEADER_DIR}" ]]; then
  echo "Could not locate FlatBuffers headers at: ${FLATBUFFERS_HEADER_DIR}" >&2
  exit 1
fi

if [[ ! -d "${GENERATED_MEDIAPIPE_DIR}" ]]; then
  echo "Could not locate generated MediaPipe headers at: ${GENERATED_MEDIAPIPE_DIR}" >&2
  exit 1
fi

if [[ ! -d "${GENERATED_SO_DIR}" ]]; then
  echo "Could not locate generated MediaPipe libraries at: ${GENERATED_SO_DIR}" >&2
  exit 1
fi

echo "Installing SDK layout to ${SDK_ROOT}..."
SUDO=""
# Use sudo only for system install roots. For user-local paths (default),
# install without sudo to avoid password prompts in non-interactive terminals.
if [[ "${SDK_ROOT}" == /opt/* || "${SDK_ROOT}" == /usr/* ]]; then
  SUDO="sudo"
fi

${SUDO} mkdir -p "${SDK_ROOT}/include" "${SDK_ROOT}/lib"
${SUDO} rsync -a --delete "${MEDIAPIPE_SRC_DIR}/mediapipe/" "${SDK_ROOT}/include/mediapipe/"
# Install generated headers (protobuf + flatbuffer generated headers, etc.)
# required by public MediaPipe Tasks APIs.
${SUDO} bash -c "shopt -s globstar nullglob; for f in \"${GENERATED_MEDIAPIPE_DIR}\"/**/*.h; do d=\"${SDK_ROOT}/include/mediapipe/\${f#${GENERATED_MEDIAPIPE_DIR}/}\"; mkdir -p \"\$(dirname \"\$d\")\"; cp -f \"\$f\" \"\$d\"; done"
${SUDO} rsync -a --delete "${TFLITE_HEADER_DIR}/" "${SDK_ROOT}/include/tensorflow/"
${SUDO} rsync -a --delete "${PROTOBUF_HEADER_DIR}/" "${SDK_ROOT}/include/google/"
${SUDO} rsync -a --delete "${ABSL_HEADER_DIR}/" "${SDK_ROOT}/include/absl/"
${SUDO} rsync -a --delete "${FLATBUFFERS_HEADER_DIR}/" "${SDK_ROOT}/include/flatbuffers/"
${SUDO} bash -c "shopt -s globstar nullglob; for f in \"${GENERATED_SO_DIR}\"/**/*.so; do cp -f \"\$f\" \"${SDK_ROOT}/lib/\$(basename \"\$f\")\"; done"
${SUDO} rm -f "${SDK_ROOT}/lib/libmediapipe_tasks_vision.so"
${SUDO} cp -L "${HANDLANDMARKER_ABS}" "${SDK_ROOT}/lib/libmediapipe_tasks_vision.so"
${SUDO} chmod 755 "${SDK_ROOT}/lib/libmediapipe_tasks_vision.so"

if [[ "${DOWNLOAD_MODEL}" -eq 1 ]]; then
  mkdir -p "${PROJECT_ROOT}/models"
  echo "Downloading hand_landmarker.task model..."
  curl -fL "${MODEL_URL}" -o "${PROJECT_ROOT}/models/hand_landmarker.task"
fi

echo
echo "Done."
echo "Now configure/build cv-synth:"
echo "  cmake -S . -B build -DMEDIAPIPE_TASKS_ROOT=${SDK_ROOT}"
echo "  cmake --build build -j"
