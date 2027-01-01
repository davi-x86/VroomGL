#include "wii/wii_audio.hpp"

#include <algorithm>
#include <cstring>

namespace rl::wii {

bool WiiAudio::Initialize(float master_volume) noexcept {
    if (initialized_) {
        return true;
    }

    synth_.Initialize(master_volume);

    AESND_Init();
    AESND_Pause(false);

    voice_ = AESND_AllocateVoiceWithArg(&WiiAudio::VoiceCallback, this);
    if (!voice_) {
        return false;
    }

    cur_buf_ = 0;
    FillBuffer(0);
    FillBuffer(1);

    AESND_SetVoiceFormat(voice_, VOICE_STEREO16);
    AESND_SetVoiceFrequency(voice_, static_cast<f32>(SynthAudio::SAMPLE_RATE));
    AESND_SetVoiceVolume(voice_, 255, 255);
    AESND_SetVoiceStream(voice_, true);
    AESND_PlayVoice(voice_,
                    VOICE_STEREO16,
                    pcm_buf_[0].data(),
                    static_cast<u32>(pcm_buf_[0].size() * sizeof(int16_t)),
                    static_cast<f32>(SynthAudio::SAMPLE_RATE),
                    0,
                    true);

    initialized_ = true;
    return true;
}

void WiiAudio::Shutdown() noexcept {
    if (!initialized_) {
        return;
    }
    if (voice_) {
        AESND_SetVoiceStop(voice_, true);
        AESND_FreeVoice(voice_);
        voice_ = nullptr;
    }
    AESND_Pause(true);
    synth_.Shutdown();
    initialized_ = false;
}

void WiiAudio::FillBuffer(int idx) noexcept {
    synth_.RenderSamples(mix_buf_.data(), kChunkFrames);
    auto& dst = pcm_buf_[static_cast<size_t>(idx & 1)];
    for (int i = 0; i < kChunkFrames * 2; ++i) {
        const float s = std::clamp(mix_buf_[static_cast<size_t>(i)], -1.0f, 1.0f);
        dst[static_cast<size_t>(i)] = static_cast<int16_t>(s * 32767.0f);
    }
    DCFlushRange(dst.data(), static_cast<u32>(dst.size() * sizeof(int16_t)));
}

void WiiAudio::VoiceCallback(AESNDPB* pb, u32 state, void* arg) noexcept {
    if (state != VOICE_STATE_STREAM || !arg) {
        return;
    }
    auto* self = static_cast<WiiAudio*>(arg);
    self->cur_buf_ ^= 1;
    self->FillBuffer(self->cur_buf_);
    const auto& buf = self->pcm_buf_[static_cast<size_t>(self->cur_buf_)];
    AESND_SetVoiceBuffer(pb, buf.data(), static_cast<u32>(buf.size() * sizeof(int16_t)));
}

} // namespace rl::wii
