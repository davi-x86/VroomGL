#include "wii/wii_audio.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <malloc.h>

namespace rl::wii {

bool WiiAudio::Initialize(float master_volume) noexcept {
    if (initialized_) {
        return true;
    }

    synth_.Initialize(master_volume);

    mix_buf_ = static_cast<float*>(memalign(32, static_cast<size_t>(kChunkFrames * 2) * sizeof(float)));
    thread_stack_ = memalign(32, kThreadStackSize);
    if (!mix_buf_ || !thread_stack_) {
        Shutdown();
        return false;
    }
    for (u32 i = 0; i < kNumBuffers; ++i) {
        pcm_buf_[i] = static_cast<int16_t*>(memalign(32, kChunkBytes));
        if (!pcm_buf_[i]) {
            Shutdown();
            return false;
        }
        std::memset(pcm_buf_[i], 0, kChunkBytes);
        DCFlushRange(pcm_buf_[i], kChunkBytes);
    }

    // Pre-fill all buffers safely on the normal CPU thread (FPU enabled!)
    for (u32 i = 0; i < kNumBuffers; ++i) {
        FillBuffer(i);
    }
    prod_seq_ = kNumBuffers;
    cons_seq_.store(1u, std::memory_order_relaxed); // slot 0 handed to AESND_PlayVoice first
    running_.store(true, std::memory_order_release);

    LWP_InitQueue(&audio_queue_);
    if (LWP_CreateThread(&audio_thread_, &WiiAudio::AudioThreadEntry, this,
                         thread_stack_, kThreadStackSize, 48) != 0) {
        Shutdown();
        return false;
    }

    AESND_Init();
    AESND_Pause(false);

    voice_ = AESND_AllocateVoiceWithArg(&WiiAudio::VoiceCallback, this);
    if (!voice_) {
        Shutdown();
        return false;
    }

    AESND_SetVoiceFormat(voice_, VOICE_STEREO16);
    AESND_SetVoiceFrequency(voice_, static_cast<f32>(SynthAudio::SAMPLE_RATE));
    AESND_SetVoiceVolume(voice_, 255, 255);
    AESND_SetVoiceStream(voice_, true);
    AESND_PlayVoice(voice_,
                    VOICE_STEREO16,
                    pcm_buf_[0],
                    kChunkBytes,
                    static_cast<f32>(SynthAudio::SAMPLE_RATE),
                    0,
                    true);

    initialized_ = true;
    return true;
}

void WiiAudio::Shutdown() noexcept {
    running_.store(false, std::memory_order_release);

    if (voice_) {
        AESND_SetVoiceStop(voice_, true);
        AESND_FreeVoice(voice_);
        voice_ = nullptr;
    }
    if (initialized_) {
        AESND_Pause(true);
    }

    if (audio_queue_ != LWP_TQUEUE_NULL) {
        LWP_ThreadSignal(audio_queue_);
    }
    if (audio_thread_ != LWP_THREAD_NULL) {
        LWP_JoinThread(audio_thread_, nullptr);
        audio_thread_ = LWP_THREAD_NULL;
    }
    if (audio_queue_ != LWP_TQUEUE_NULL) {
        LWP_CloseQueue(audio_queue_);
        audio_queue_ = LWP_TQUEUE_NULL;
    }

    synth_.Shutdown();

    for (u32 i = 0; i < kNumBuffers; ++i) {
        if (pcm_buf_[i]) {
            std::free(pcm_buf_[i]);
            pcm_buf_[i] = nullptr;
        }
    }
    if (mix_buf_) {
        std::free(mix_buf_);
        mix_buf_ = nullptr;
    }
    if (thread_stack_) {
        std::free(thread_stack_);
        thread_stack_ = nullptr;
    }
    initialized_ = false;
}

void WiiAudio::FillBuffer(u32 slot) noexcept {
    synth_.RenderSamples(mix_buf_, kChunkFrames);
    int16_t* dst = pcm_buf_[slot % kNumBuffers];
    for (int i = 0; i < kChunkFrames * 2; ++i) {
        const float s = std::clamp(mix_buf_[i], -1.0f, 1.0f);
        dst[i] = static_cast<int16_t>(s * 32767.0f);
    }
    DCFlushRange(dst, kChunkBytes);
}

void* WiiAudio::AudioThreadEntry(void* arg) noexcept {
    auto* self = static_cast<WiiAudio*>(arg);
    if (!self) {
        return nullptr;
    }
    while (self->running_.load(std::memory_order_acquire)) {
        const u32 cons = self->cons_seq_.load(std::memory_order_relaxed);
        // Catch up if the DSP raced ahead
        if (static_cast<int32_t>(self->prod_seq_ - cons) < 0) {
            self->prod_seq_ = cons;
        }
        while ((self->prod_seq_ - self->cons_seq_.load(std::memory_order_relaxed)) < (kNumBuffers - 1u)) {
            if (!self->running_.load(std::memory_order_acquire)) {
                break;
            }
            self->FillBuffer(self->prod_seq_ % kNumBuffers);
            ++self->prod_seq_;
        }
        if (self->running_.load(std::memory_order_acquire)) {
            LWP_ThreadSleep(self->audio_queue_);
        }
    }
    return nullptr;
}

// Runs in hardware IRQ context (__audio_dma_callback): strictly integer-only, ZERO floating point!
void WiiAudio::VoiceCallback(AESNDPB* pb, u32 state, void* arg) noexcept {
    if (state != VOICE_STATE_STREAM || !arg) {
        return;
    }
    auto* self = static_cast<WiiAudio*>(arg);
    const u32 seq = self->cons_seq_.fetch_add(1u, std::memory_order_relaxed);
    AESND_SetVoiceBuffer(pb, self->pcm_buf_[seq % kNumBuffers], kChunkBytes);
    LWP_ThreadSignal(self->audio_queue_);
}

} // namespace rl::wii
