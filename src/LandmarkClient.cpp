#include "LandmarkClient.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace hs {

// ---- tiny hand-rolled JSON parser for our fixed NDJSON shape ----
// We don't pull in a JSON lib to keep the CMake dep surface minimal.

static float parseFloatAfter(const std::string& s, size_t& pos, char key) {
    // Finds the next occurrence of key inside '"' context and reads the float.
    // e.g. key='x' scans for "x": then reads the float.
    (void)key;
    // Skip to next digit or '-'
    while (pos < s.size() && s[pos] != '-' && (s[pos] < '0' || s[pos] > '9'))
        ++pos;
    if (pos >= s.size()) return 0.f;
    size_t end = pos;
    while (end < s.size() && (s[end] == '-' || s[end] == '.' ||
           (s[end] >= '0' && s[end] <= '9') || s[end] == 'e' || s[end] == 'E'))
        ++end;
    float val = std::stof(s.substr(pos, end - pos));
    pos = end;
    return val;
}

static std::string parseStringValue(const std::string& s, size_t& pos) {
    // Advance past next '"'
    while (pos < s.size() && s[pos] != '"') ++pos;
    ++pos; // skip opening quote
    std::string out;
    while (pos < s.size() && s[pos] != '"') out += s[pos++];
    ++pos; // skip closing quote
    return out;
}

Frame LandmarkClient::parseLine(const std::string& line) {
    Frame f;
    if (line.empty() || line[0] != '{') return f;

    // Find frame_id
    size_t fidPos = line.find("\"frame_id\":");
    if (fidPos == std::string::npos) return f;
    fidPos += 11;
    f.frame_id = std::stoll(line.substr(fidPos));

    // Find hands array
    size_t handsPos = line.find("\"hands\":");
    if (handsPos == std::string::npos) return f;
    size_t arrayStart = line.find('[', handsPos);
    if (arrayStart == std::string::npos) return f;

    size_t pos = arrayStart + 1;

    while (pos < line.size() && line[pos] != ']') {
        // Find next hand object '{'
        while (pos < line.size() && line[pos] != '{' && line[pos] != ']') ++pos;
        if (pos >= line.size() || line[pos] == ']') break;
        ++pos; // skip '{'

        Hand h;

        // label
        size_t labelPos = line.find("\"label\":", pos);
        if (labelPos != std::string::npos && labelPos < pos + 200) {
            size_t lp = labelPos + 8;
            h.label = parseStringValue(line, lp);
            pos = lp;
        }

        // score
        size_t scorePos = line.find("\"score\":", pos);
        if (scorePos != std::string::npos && scorePos < pos + 200) {
            size_t sp = scorePos + 8;
            h.score = parseFloatAfter(line, sp, 's');
            pos = sp;
        }

        // landmarks array
        size_t lmPos = line.find("\"landmarks\":", pos);
        if (lmPos == std::string::npos) { pos++; continue; }
        size_t lmArr = line.find('[', lmPos);
        if (lmArr == std::string::npos) { pos++; continue; }
        pos = lmArr + 1;

        while (pos < line.size() && line[pos] != ']') {
            while (pos < line.size() && line[pos] != '{' && line[pos] != ']') ++pos;
            if (pos >= line.size() || line[pos] == ']') break;
            ++pos;

            Landmark lm;
            // "x": float
            size_t xp = line.find("\"x\":", pos);
            if (xp != std::string::npos && xp < pos + 30) {
                size_t p2 = xp + 4;
                lm.x = parseFloatAfter(line, p2, 'x');
            }
            size_t yp = line.find("\"y\":", pos);
            if (yp != std::string::npos && yp < pos + 50) {
                size_t p2 = yp + 4;
                lm.y = parseFloatAfter(line, p2, 'y');
            }
            size_t zp = line.find("\"z\":", pos);
            if (zp != std::string::npos && zp < pos + 80) {
                size_t p2 = zp + 4;
                lm.z = parseFloatAfter(line, p2, 'z');
            }
            h.landmarks.push_back(lm);

            // advance past '}'
            while (pos < line.size() && line[pos] != '}' && line[pos] != ']') ++pos;
            if (pos < line.size() && line[pos] == '}') ++pos;
        }
        if (pos < line.size() && line[pos] == ']') ++pos;

        f.hands.push_back(std::move(h));

        // advance past hand '}'
        while (pos < line.size() && line[pos] != '}' && line[pos] != ']') ++pos;
        if (pos < line.size() && line[pos] == '}') ++pos;
    }

    return f;
}

// ---- LandmarkClient impl ----

LandmarkClient::LandmarkClient(const std::string& sidecarPath,
                               const std::string& modelPath,
                               int cameraIdx,
                               int numHands) {
    std::ostringstream cmd;
    cmd << "GLOG_logtostderr=1 "
        << sidecarPath
        << " --model=" << modelPath
        << " --camera=" << cameraIdx
        << " --num_hands=" << numHands
        << " 2>/dev/null";

    pipe_ = popen(cmd.str().c_str(), "r");
    if (!pipe_) {
        throw std::runtime_error(
            std::string("LandmarkClient: popen failed for: ") + sidecarPath +
            " errno=" + std::to_string(errno));
    }

    running_.store(true);
    reader_ = std::thread(&LandmarkClient::readerLoop, this);
    std::cerr << "[LandmarkClient] sidecar spawned: " << cmd.str() << "\n";
}

LandmarkClient::~LandmarkClient() {
    running_.store(false);
    if (pipe_) {
        pclose(pipe_);
        pipe_ = nullptr;
    }
    if (reader_.joinable()) reader_.join();
}

void LandmarkClient::readerLoop() {
    char buf[4096];
    while (running_.load() && pipe_ && !feof(pipe_)) {
        if (!fgets(buf, sizeof(buf), pipe_)) break;
        std::string line(buf);
        if (!line.empty() && line.back() == '\n') line.pop_back();

        Frame f = parseLine(line);
        if (!f.valid()) continue;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            latest_ = std::move(f);
        }
    }
    running_.store(false);
    std::cerr << "[LandmarkClient] sidecar pipe closed\n";
}

Frame LandmarkClient::latest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
}

} // namespace hs
