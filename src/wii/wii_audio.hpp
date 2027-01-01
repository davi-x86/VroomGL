#pragma once

#include "audio/synth_audio.hpp"

#include <aesndlib.h>
#include <gccore.h>

#include <array>
#include <cstdint>

namespace rl::wii {

class WiiAudio {
public:
    static constexpr int kChunkFrames = 512; // ~11.6 ms @ 44.1 kHz, 2048 bytes stereo s16 (32B aligned)

    bool Initialize(float master_volume = 0.78f) noexcept;
    void Shutdown() noexcept;

    SynthAudio& Synth() noexcept { return synth_; }

private:
    static void VoiceCallback(AESNDPB* pb, u32 state, void* arg) noexcept;
    void FillBuffer(int idx) noexcept;

    SynthAudio synth_{};
    AESNDPB* voice_ = nullptr;
    alignas(32) std::array<float, kChunkFrames * 2> mix_buf_{};
    alignas(32) std::array<std::array<int16_t, kChunkFrames * 2>, 2> pcm_buf_{};
    int cur_buf_ = 0;
    bool initialized_ = false;
};

} // namespace rl::wii
