#include "MidiSender.hpp"
#include <iostream>
#include <vector>
#include <cmath>

MidiSender::MidiSender() {}

MidiSender::~MidiSender() {
    if (midiOut.isPortOpen())
        midiOut.closePort();
}

bool MidiSender::openVirtualPort(const std::string& portName) {
    try {
        midiOut.openVirtualPort(portName);
        std::cout << "MIDI virtual port opened: " << portName << std::endl;
        return true;
    } catch (RtMidiError& e) {
        std::cerr << "MIDI error: " << e.getMessage() << std::endl;
        return false;
    }
}

void MidiSender::sendCC(int cc, float value) {
    // clamp to 0.0-1.0 then map to 0-127
    value = std::max(0.0f, std::min(1.0f, value));
    int midiValue = static_cast<int>(value * 127.0f);

    std::vector<unsigned char> message = {
        static_cast<unsigned char>(0xB0 | channel),  // 0xB0 = CC message, | channel
        static_cast<unsigned char>(cc),
        static_cast<unsigned char>(midiValue)
    };
    midiOut.sendMessage(&message);
}

void MidiSender::sendParams(const SynthParams& params) {
    sendCC(CC::LFO_RATE,  params.lfo_rate);
    sendCC(CC::CUTOFF,    params.cutoff);
    sendCC(CC::RESONANCE, params.resonance);
    sendCC(CC::ATTACK,    params.attack);
    sendCC(CC::RELEASE,   params.release);
    sendCC(CC::REVERB,    params.reverb);
    sendCC(CC::ALIEN_T,   params.alienT);
}

void MidiSender::listPorts() {
    int count = midiOut.getPortCount();
    std::cout << "Available MIDI output ports (" << count << "):\n";
    for (int i = 0; i < count; i++)
        std::cout << "  [" << i << "] " << midiOut.getPortName(i) << "\n";
}