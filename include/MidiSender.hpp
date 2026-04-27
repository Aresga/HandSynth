#pragma once

#include <string>
#include <RtMidi.h>
#include <map>

struct SynthParams {
    float lfo_rate;
    float cutoff;
    float resonance;
    float attack;
    float release;
    float reverb;
    float alienT;

};

// midi Cc number, standard general MIDI mapping

namespace CC {
    constexpr int LFO_RATE  = 76;
    constexpr int CUTOFF    = 74;
    constexpr int RESONANCE = 71;
    constexpr int ATTACK    = 73;
    constexpr int RELEASE   = 72;
    constexpr int REVERB    = 91;
    constexpr int ALIEN_T   = 64;
}

class MidiSender {
    public: 
        MidiSender();
        ~MidiSender();

        bool openVirtualPort(const std::string& portName = "cv-synth");
        void sendParams(const SynthParams& params);
        void sendCC(int cc, float value);
        void listPorts();

    private: 
        RtMidiOut midiOut;
        int channel = 0;

};
