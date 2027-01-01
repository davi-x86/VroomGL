#pragma once

#include "audio/synth_audio.hpp"

#include <aesndlib.h>
#include <gccore.h>
#include <ogc/lwp.h>

#include <atomic>
#include <cstdint>

namespace rl::wii {

class WiiAudio {
public:
    static constexpr int kChunkFrames = 512;  // ~23.2 ms @ 22.05 kHz (2x lighter CPU on Wii)
    static constexpr u32 kNumBuffers = 3;     // Triple-buffered DMA ring
    static constexpr u32 kChunkBytes = static_cast<u32>(kChunkFrames * 2 * sizeof(int16_t));
    static constexpr u32 kThreadStackSize = 32u * 1024u;

    bool Initialize(float master_volume = 0.78f) noexcept;
    void Shutdown() noexcept;

    SynthAudio& Synth() noexcept { return synth_; }

private:
    static void VoiceCallback(AESNDPB* pb, u32 state, void* arg) noexcept;
    static void* AudioThreadEntry(void* arg) noexcept;
    void FillBuffer(u32 slot) noexcept;

    SynthAudio synth_{};
    AESNDPB* voice_ = nullptr;
    float* mix_buf_ = nullptr;
    int16_t* pcm_buf_[kNumBuffers] = {nullptr, nullptr, nullptr};
    void* thread_stack_ = nullptr;

    lwp_t audio_thread_ = LWP_THREAD_NULL;
    lwpq_t audio_queue_ = LWP_TQUEUE_NULL;

    std::atomic<bool> running_{false};
    std::atomic<u32> cons_seq_{0};
    u32 prod_seq_ = 0;
    bool initialized_ = false;
};

} // namespace rl::wii
