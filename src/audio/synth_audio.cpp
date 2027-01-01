#include "audio/synth_audio.hpp"
#include "core/constants.hpp"
#include "core/game_events.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace rl {

namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kInvSr = 1.0f / static_cast<float>(SynthAudio::SAMPLE_RATE);

constexpr std::array<const char*, SynthAudio::NUM_SFX> kSfxFilenames = {{
    "ball_hit_soft.wav",
    "ball_hit_hard.wav",
    "jump.wav",
    "flip.wav",
    "supersonic.wav",
    "demo.wav",
    "goal.wav",
    "countdown_tick.wav",
    "countdown_go.wav",
    "boost_pad_small.wav",
    "boost_pad_large.wav",
    "boost_ignite.wav",
    "ui_hover.wav",
    "ui_toggle.wav",
    "ui_select.wav",
    "ui_back.wav",
    "ui_equip.wav",
}};

inline void AdvancePhase(float& phase, float freq) noexcept {
    phase += freq * kInvSr;
    if (phase >= 1.0f) {
        phase -= std::floor(phase);
    }
}

#if !defined(GEKKO)
bool LoadSingleWavToStereoFloat(const std::string& path, std::vector<float>& out_stereo) noexcept {
    SDL_AudioSpec spec{};
    Uint8* raw_buf = nullptr;
    Uint32 raw_len = 0;
    if (SDL_LoadWAV(path.c_str(), &spec, &raw_buf, &raw_len) == nullptr) {
        return false;
    }

    SDL_AudioCVT cvt{};
    const int cvt_status = SDL_BuildAudioCVT(
        &cvt,
        spec.format, spec.channels, spec.freq,
        AUDIO_F32SYS, SynthAudio::CHANNELS, SynthAudio::SAMPLE_RATE);

    if (cvt_status < 0) {
        SDL_FreeWAV(raw_buf);
        return false;
    }

    try {
        if (cvt_status == 0) {
            // Already 44.1 kHz stereo float32
            const size_t num_floats = raw_len / sizeof(float);
            out_stereo.resize(num_floats);
            if (num_floats > 0) {
                std::memcpy(out_stereo.data(), raw_buf, num_floats * sizeof(float));
            }
        } else {
            cvt.len = static_cast<int>(raw_len);
            const size_t alloc_bytes = static_cast<size_t>(cvt.len) * static_cast<size_t>(std::max(1, cvt.len_mult));
            std::vector<Uint8> tmp(alloc_bytes);
            std::memcpy(tmp.data(), raw_buf, raw_len);
            cvt.buf = tmp.data();
            if (SDL_ConvertAudio(&cvt) != 0) {
                SDL_FreeWAV(raw_buf);
                return false;
            }
            const size_t num_floats = static_cast<size_t>(cvt.len_cvt) / sizeof(float);
            out_stereo.resize(num_floats);
            if (num_floats > 0) {
                std::memcpy(out_stereo.data(), cvt.buf, num_floats * sizeof(float));
            }
        }
    } catch (...) {
        out_stereo.clear();
        SDL_FreeWAV(raw_buf);
        return false;
    }

    SDL_FreeWAV(raw_buf);
    return out_stereo.size() >= 2;
}
#endif
} // namespace

SynthAudio::~SynthAudio() {
    Shutdown();
}

int SynthAudio::LoadSoundBank(const std::string& dir) noexcept {
#if defined(GEKKO)
    (void)dir;
    loaded_samples_ = 0;
    return 0;
#else
    // Only call while audio device is closed/paused so there is no concurrent access to samples_.
    loaded_samples_ = 0;
    for (size_t i = 0; i < NUM_SFX; ++i) {
        samples_[i].clear();
        const std::string primary = dir + "/" + kSfxFilenames[i];
        const std::string fallback = "../" + dir + "/" + kSfxFilenames[i];
        if (LoadSingleWavToStereoFloat(primary, samples_[i]) ||
            LoadSingleWavToStereoFloat(fallback, samples_[i])) {
            ++loaded_samples_;
        }
    }
    return loaded_samples_;
#endif
}

bool SynthAudio::Initialize(float master_volume) noexcept {
    Shutdown();
    SetMasterVolume(master_volume);
    // Live game runtime runs 100% procedurally in C++ with zero dependency on WAV playback.
    procedural_only_ = true;
#if defined(GEKKO)
    device_id_ = 1;
    return true;
#else
    std::fprintf(stdout, "[Audio] Initialized 100%% procedural C++ audio engine\n");

    if ((SDL_WasInit(SDL_INIT_AUDIO) & SDL_INIT_AUDIO) == 0) {
        if (SDL_InitSubSystem(SDL_INIT_AUDIO) != 0) {
            return false;
        }
    }

    SDL_AudioSpec desired{};
    desired.freq = SAMPLE_RATE;
    desired.format = AUDIO_F32SYS;
    desired.channels = CHANNELS;
    desired.samples = 512;
    desired.callback = &SynthAudio::AudioCallback;
    desired.userdata = this;

    SDL_AudioSpec obtained{};
    device_id_ = SDL_OpenAudioDevice(nullptr, 0, &desired, &obtained, 0);
    if (device_id_ == 0) {
        return false;
    }

    SDL_PauseAudioDevice(device_id_, 0);
    return true;
#endif
}

void SynthAudio::Shutdown() noexcept {
#if !defined(GEKKO)
    if (device_id_ != 0) {
        SDL_CloseAudioDevice(device_id_);
        device_id_ = 0;
    }
#else
    device_id_ = 0;
#endif
}

void SynthAudio::SetMasterVolume(float volume) noexcept {
    const float safe = std::isfinite(volume) ? volume : 0.0f;
    master_volume_.store(std::clamp(safe, 0.0f, 1.0f), std::memory_order_relaxed);
}

void SynthAudio::SetListener(const Vec3& pos, const Vec3& forward, const Vec3& up) noexcept {
    const auto isVecFinite = [](const Vec3& v) noexcept {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    if (!isVecFinite(pos) || !isVecFinite(forward) || !isVecFinite(up)) {
        return;
    }
    Vec3 fwd = forward.Normalized();
    if (fwd.LengthSq() < 1e-6f) {
        fwd = {0.0f, 1.0f, 0.0f};
    }
    Vec3 right = fwd.Cross(up).Normalized();
    if (right.LengthSq() < 1e-6f) {
        right = {1.0f, 0.0f, 0.0f};
    }
    listener_pos_ = pos;
    listener_fwd_ = fwd;
    listener_right_ = right;
    has_listener_ = true;
}

std::pair<float, float> SynthAudio::ComputeSpatialPanAndGain(
    const Vec3& source_pos, float max_dist, float min_gain) const noexcept {
    const bool src_finite = std::isfinite(source_pos.x) && std::isfinite(source_pos.y) &&
                            std::isfinite(source_pos.z);
    if (!has_listener_ || !src_finite || max_dist <= 1.0f) {
        return {0.0f, 1.0f};
    }
    const Vec3 delta = source_pos - listener_pos_;
    const float dist = delta.Length();
    if (dist < 1e-3f) {
        return {0.0f, 1.0f};
    }
    const Vec3 dir = delta / dist;
    const float pan = std::clamp(dir.Dot(listener_right_), -1.0f, 1.0f);
    const float norm_d = std::clamp(dist / max_dist, 0.0f, 1.0f);
    const float atten = (1.0f - norm_d) * (1.0f - norm_d);
    const float gain = min_gain + (1.0f - min_gain) * atten;
    return {pan, std::clamp(gain, min_gain, 1.0f)};
}

void SynthAudio::SetEngineParams(bool active, float speed_norm, float throttle, bool boosting) noexcept {
    const float safe_speed = std::isfinite(speed_norm) ? speed_norm : 0.0f;
    const float safe_throt = std::isfinite(throttle) ? throttle : 0.0f;
    engine_active_.store(active, std::memory_order_relaxed);
    engine_speed_norm_.store(std::clamp(safe_speed, 0.0f, 1.5f), std::memory_order_relaxed);
    engine_throttle_.store(std::clamp(std::fabs(safe_throt), 0.0f, 1.0f), std::memory_order_relaxed);
    boost_active_.store(boosting ? 1.0f : 0.0f, std::memory_order_relaxed);
}

void SynthAudio::SetNearbyCarAudio(bool active, float speed_norm, bool boosting, float pan, float gain) noexcept {
    nearby_active_.store(active, std::memory_order_relaxed);
    nearby_speed_.store(std::clamp(std::isfinite(speed_norm) ? speed_norm : 0.0f, 0.0f, 1.5f),
                        std::memory_order_relaxed);
    nearby_boost_.store(boosting ? 1.0f : 0.0f, std::memory_order_relaxed);
    nearby_pan_.store(std::clamp(std::isfinite(pan) ? pan : 0.0f, -1.0f, 1.0f),
                      std::memory_order_relaxed);
    nearby_gain_.store(std::clamp(std::isfinite(gain) ? gain : 0.0f, 0.0f, 1.0f),
                       std::memory_order_relaxed);
}

void SynthAudio::SetDriftIntensity(float intensity_01) noexcept {
    const float safe = std::isfinite(intensity_01) ? intensity_01 : 0.0f;
    drift_intensity_.store(std::clamp(safe, 0.0f, 1.0f), std::memory_order_relaxed);
}

float SynthAudio::NextPitchJitter(float min_pitch, float max_pitch) noexcept {
    trigger_rng_ ^= trigger_rng_ << 13;
    trigger_rng_ ^= trigger_rng_ >> 17;
    trigger_rng_ ^= trigger_rng_ << 5;
    const float u = static_cast<float>(trigger_rng_ & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    return min_pitch + (max_pitch - min_pitch) * u;
}

void SynthAudio::PushCmd(SfxId id, float gain, float pitch, InternalSfx internal, float pan) noexcept {
    const uint32_t w = cmd_write_.load(std::memory_order_relaxed);
    const uint32_t r = cmd_read_.load(std::memory_order_acquire);
    if (w - r >= CMD_QUEUE_CAP) {
        return; // Queue full, drop gracefully without blocking
    }
    cmd_queue_[w & CMD_QUEUE_MASK] = PlayCmd{id, internal, gain, pitch, std::clamp(pan, -1.0f, 1.0f)};
    cmd_write_.store(w + 1, std::memory_order_release);
}

void SynthAudio::TriggerImpact(float strength_01, float pan) noexcept {
    const float s = std::clamp(std::isfinite(strength_01) ? strength_01 : 0.3f, 0.08f, 1.0f);
    const float jitter = NextPitchJitter(0.92f, 1.08f);
    if (s < 0.42f) {
        const float gain = 0.42f + 0.48f * (s / 0.42f);
        PushCmd(SfxId::BallHitSoft, gain, jitter, InternalSfx::FromSfxId, pan);
    } else {
        const float gain = 0.72f + 0.48f * s;
        PushCmd(SfxId::BallHitHard, gain, jitter, InternalSfx::FromSfxId, pan);
    }
}

void SynthAudio::TriggerWallImpact(float strength_01, bool is_car_car, float pan) noexcept {
    const float s = std::clamp(std::isfinite(strength_01) ? strength_01 : 0.25f, 0.08f, 1.0f);
    const float gain = 0.30f + 0.70f * s;
    const float pitch = NextPitchJitter(0.92f, 1.08f);
    PushCmd(SfxId::BallHitSoft, gain, pitch,
            is_car_car ? InternalSfx::CarImpact : InternalSfx::WallImpact, pan);
}

void SynthAudio::TriggerJump(bool is_flip) noexcept {
    const float pitch = NextPitchJitter(0.92f, 1.08f);
    PushCmd(is_flip ? SfxId::Flip : SfxId::Jump, 0.88f, pitch);
}

void SynthAudio::TriggerGoal(float pan) noexcept {
    PushCmd(SfxId::Goal, 0.96f, 1.0f, InternalSfx::FromSfxId, pan);
}

void SynthAudio::TriggerCountdownBeep(bool is_go) noexcept {
    PushCmd(is_go ? SfxId::CountdownGo : SfxId::CountdownTick, 0.85f, 1.0f);
}

void SynthAudio::TriggerBoostPickup(bool is_large) noexcept {
    const float pitch = NextPitchJitter(0.92f, 1.08f);
    PushCmd(is_large ? SfxId::BoostPadLarge : SfxId::BoostPadSmall, 0.84f, pitch);
}

void SynthAudio::TriggerDemo(float pan, float gain) noexcept {
    const float pitch = NextPitchJitter(0.92f, 1.08f);
    const float safe_gain = std::clamp(std::isfinite(gain) ? gain : 1.0f, 0.15f, 1.0f);
    PushCmd(SfxId::Demo, 0.95f * safe_gain, pitch, InternalSfx::FromSfxId, pan);
}

void SynthAudio::TriggerLast10Tick(int8_t seconds_left) noexcept {
    const float urgency = (seconds_left <= 3) ? 1.25f : 1.0f;
    const float gain = (seconds_left <= 3) ? 0.85f : 0.65f;
    PushCmd(SfxId::CountdownTick, gain, urgency, InternalSfx::Last10Tick, 0.0f);
}

void SynthAudio::TriggerMatchEndBuzzer() noexcept {
    PushCmd(SfxId::CountdownGo, 0.95f, 1.0f, InternalSfx::MatchEndBuzzer, 0.0f);
}

void SynthAudio::TriggerRumbleItem(RumbleItem item, float pan, float gain) noexcept {
    if (item == RumbleItem::None) {
        return;
    }
    const float safe_gain = std::clamp(std::isfinite(gain) ? gain : 1.0f, 0.18f, 1.0f);
    const float pitch = static_cast<float>(static_cast<uint8_t>(item));
    PushCmd(SfxId::BallHitSoft, safe_gain, pitch, InternalSfx::RumbleFx, pan);
}

void SynthAudio::TriggerHeavyLanding(float strength_01, float pan) noexcept {
    const float s = std::clamp(std::isfinite(strength_01) ? strength_01 : 0.5f, 0.15f, 1.0f);
    const float pitch = NextPitchJitter(0.90f, 1.10f);
    PushCmd(SfxId::BallHitSoft, 0.45f + 0.50f * s, pitch, InternalSfx::HeavyLanding, pan);
}

void SynthAudio::UpdateRumbleAndLandingAudio(const PhysicsSnapshot& snap,
                                             const MatchState& match,
                                             uint8_t human_car_id) noexcept {
    // 1. Rumble item activation FX (spatialized across all cars)
    for (uint8_t c = 0; c < snap.num_cars && c < cfg::MAX_CARS; ++c) {
        const RumbleItem curr_fx =
            (match.rumble.slots[c].fx_timer > 0.0f) ? match.rumble.slots[c].fx_item : RumbleItem::None;
        if (curr_fx != RumbleItem::None && curr_fx != prev_rumble_fx_[c]) {
            const auto [r_pan, r_gain] = ComputeSpatialPanAndGain(snap.cars[c].pos, 7200.0f, 0.25f);
            TriggerRumbleItem(curr_fx, r_pan, r_gain);
        }
        prev_rumble_fx_[c] = curr_fx;
    }

    // 2. Heavy suspension landing on ground for the human/focused car
    if (human_car_id < snap.num_cars) {
        const CarState& hc = snap.cars[human_car_id];
        const bool on_gnd = hc.on_ground && !hc.is_demolished;
        if (on_gnd && !prev_human_on_ground_ && prev_human_vel_z_ < -420.0f) {
            const float str = std::clamp((-prev_human_vel_z_ - 420.0f) / 900.0f, 0.20f, 1.0f);
            TriggerHeavyLanding(str, 0.0f);
        }
        prev_human_on_ground_ = on_gnd;
        prev_human_vel_z_ = hc.vel.z;
    }
}

void SynthAudio::TriggerSupersonic() noexcept {
    const float pitch = NextPitchJitter(0.92f, 1.08f);
    PushCmd(SfxId::Supersonic, 1.04f, pitch);
}

void SynthAudio::TriggerUi(UiSound sound) noexcept {
    const float pitch = NextPitchJitter(0.92f, 1.08f);
    switch (sound) {
    case UiSound::Hover:  PushCmd(SfxId::UiHover,  0.58f, pitch); break;
    case UiSound::Toggle: PushCmd(SfxId::UiToggle, 0.74f, pitch); break;
    case UiSound::Select: PushCmd(SfxId::UiSelect, 0.82f, pitch); break;
    case UiSound::Back:   PushCmd(SfxId::UiBack,   0.74f, pitch); break;
    case UiSound::Equip:  PushCmd(SfxId::UiEquip,  0.86f, pitch); break;
    case UiSound::None:   break;
    }
}

void SynthAudio::UpdateFromFrame(const PhysicsSnapshot& snap,
                                 const MatchState& match,
                                 const StepEvents& events,
                                 const CarInput& human_input,
                                 uint8_t human_car_id) noexcept {
    const bool playing = (match.phase == MatchPhase::ActivePlay ||
                          match.phase == MatchPhase::KickoffCountdown ||
                          match.phase == MatchPhase::OvertimeCountdown ||
                          match.phase == MatchPhase::GoalScored ||
                          match.phase == MatchPhase::ReplayPlayback);

    if (playing && human_car_id < snap.num_cars) {
        const CarState& car = snap.cars[human_car_id];
        const float speed = car.vel.Length();
        const float speed_norm = speed / cfg::CAR_MAX_SPEED;
        const bool is_replay = (match.phase == MatchPhase::ReplayPlayback);
        const bool boosting = !car.is_demolished && car.boost > 0.2f &&
                              (human_input.boost || car.is_boosting || car.disruptor_active) &&
                              (match.phase == MatchPhase::ActivePlay ||
                               match.phase == MatchPhase::GoalScored ||
                               is_replay);
        const float eff_throttle = is_replay ? std::clamp(speed_norm, 0.0f, 1.0f) : human_input.throttle;
        SetEngineParams(!car.is_demolished, speed_norm, eff_throttle, boosting);

        const Mat3 basis = car.orient.ToMat3();
        const float lateral_speed = std::fabs(car.vel.Dot(basis.Left()));
        const bool drifting = !car.is_demolished && car.on_ground &&
                              (car.handbrake_val > 0.15f) && (lateral_speed > 180.0f);
        const float drift_01 = drifting
                                   ? std::clamp((lateral_speed - 180.0f) / 720.0f, 0.0f, 1.0f)
                                   : 0.0f;
        SetDriftIntensity(drift_01);

        if (car.has_double_jumped && !prev_has_double_jumped_) {
            TriggerJump(true);
        } else if (car.has_jumped && !prev_has_jumped_) {
            TriggerJump(false);
        }

        const bool is_super = !car.is_demolished && (speed >= cfg::CAR_SUPERSONIC_ENTER);
        if (is_super && !prev_supersonic_ && (match.phase == MatchPhase::ActivePlay || is_replay)) {
            TriggerSupersonic();
        }
        prev_has_jumped_ = car.has_jumped;
        prev_has_double_jumped_ = car.has_double_jumped;
        prev_supersonic_ = is_super && (speed >= cfg::CAR_SUPERSONIC_EXIT);
    } else {
        SetEngineParams(false, 0.0f, 0.0f, false);
        SetDriftIntensity(0.0f);
        prev_has_jumped_ = false;
        prev_has_double_jumped_ = false;
        prev_supersonic_ = false;
    }

    // Countdown beeps
    if (match.phase == MatchPhase::KickoffCountdown || match.phase == MatchPhase::OvertimeCountdown) {
        const int sec = static_cast<int>(std::ceil(std::max(0.0f, match.phase_timer)));
        if (sec != prev_countdown_sec_ && sec >= 1 && sec <= 3) {
            TriggerCountdownBeep(false);
        }
        prev_countdown_sec_ = sec;
    } else {
        if ((prev_phase_ == MatchPhase::KickoffCountdown || prev_phase_ == MatchPhase::OvertimeCountdown) &&
            match.phase == MatchPhase::ActivePlay) {
            TriggerCountdownBeep(true);
        }
        prev_countdown_sec_ = -1;
    }
    prev_phase_ = match.phase;

    // Nearby spatialized car engine & boost (closest non-human car)
    if (playing && has_listener_) {
        float best_dist_sq = 4500.0f * 4500.0f;
        const CarState* nearest = nullptr;
        for (uint8_t c = 0; c < snap.num_cars && c < cfg::MAX_CARS; ++c) {
            if (c == human_car_id || snap.cars[c].is_demolished) {
                continue;
            }
            const float d2 = (snap.cars[c].pos - listener_pos_).LengthSq();
            if (d2 < best_dist_sq) {
                best_dist_sq = d2;
                nearest = &snap.cars[c];
            }
        }
        if (nearest) {
            const auto [n_pan, n_gain] = ComputeSpatialPanAndGain(nearest->pos, 4500.0f, 0.0f);
            SetNearbyCarAudio(true, nearest->vel.Length() / cfg::CAR_MAX_SPEED,
                              nearest->is_boosting || nearest->disruptor_active, n_pan, n_gain * 0.55f);
        } else {
            SetNearbyCarAudio(false, 0.0f, false, 0.0f, 0.0f);
        }
    } else {
        SetNearbyCarAudio(false, 0.0f, false, 0.0f, 0.0f);
    }

    // Ball touches
    if (events.num_ball_touches > 0) {
        float max_imp = 0.0f;
        for (uint8_t i = 0; i < events.num_ball_touches; ++i) {
            max_imp = std::max(max_imp, events.ball_touches[i].impulse_mag);
        }
        const float strength = std::clamp(max_imp / 9500.0f, 0.22f, 1.0f);
        const auto [b_pan, b_gain] = ComputeSpatialPanAndGain(snap.ball.pos, 7500.0f, 0.24f);
        TriggerImpact(std::clamp(strength * b_gain, 0.12f, 1.0f), b_pan);
    }

    if (events.ball_hit_backboard) {
        const float wall_str = std::clamp(events.backboard_hit_speed / 2200.0f, 0.18f, 0.90f);
        const auto [w_pan, w_gain] = ComputeSpatialPanAndGain(snap.ball.pos, 7500.0f, 0.22f);
        TriggerWallImpact(std::clamp(wall_str * w_gain, 0.10f, 1.0f), false, w_pan);
    }

    // Boost pickups (small 12% vs large 100%)
    for (uint8_t i = 0; i < events.num_boost_pickups; ++i) {
        if (events.boost_pickups[i].car_id == human_car_id) {
            TriggerBoostPickup(events.boost_pickups[i].is_large);
            break;
        }
    }

    const bool goal_edge = events.goal_scored && !prev_goal_scored_;
    if (goal_edge) {
        const auto [g_pan, _] = ComputeSpatialPanAndGain(snap.ball.pos, 9000.0f, 0.45f);
        TriggerGoal(g_pan);
    }
    prev_goal_scored_ = events.goal_scored || (match.phase == MatchPhase::GoalScored);
    if (events.num_demos > 0) {
        float d_pan = 0.0f;
        float d_gain = 1.0f;
        const uint8_t victim = events.demos[0].victim_id;
        if (victim < snap.num_cars) {
            std::tie(d_pan, d_gain) = ComputeSpatialPanAndGain(snap.cars[victim].pos, 8000.0f, 0.30f);
        }
        TriggerDemo(d_pan, d_gain);
    }
}

void SynthAudio::UpdateFromGameEvents(const GameEvents& events, uint8_t human_car_id) noexcept {
    const MatchPhase phase = events.match.phase;
    const bool playing = (phase == MatchPhase::ActivePlay ||
                          phase == MatchPhase::KickoffCountdown ||
                          phase == MatchPhase::OvertimeCountdown ||
                          phase == MatchPhase::GoalScored ||
                          phase == MatchPhase::ReplayPlayback);

    const CarEventFrame* human_car = nullptr;
    const uint8_t count = std::min<uint8_t>(events.num_cars, static_cast<uint8_t>(events.cars.size()));
    for (uint8_t i = 0; i < count; ++i) {
        if (events.cars[i].car_id == human_car_id) {
            human_car = &events.cars[i];
            break;
        }
    }
    if (!human_car && human_car_id < count) {
        human_car = &events.cars[human_car_id];
    }

    if (playing && human_car != nullptr) {
        const float speed_norm = human_car->speed_uu / cfg::CAR_MAX_SPEED;
        const float eff_throttle = std::clamp(
            speed_norm * 0.85f + (human_car->is_boosting ? 0.45f : 0.0f), 0.0f, 1.0f);
        SetEngineParams(true, speed_norm, eff_throttle, human_car->is_boosting);
        SetDriftIntensity(human_car->is_drifting ? human_car->drift_intensity : 0.0f);

        if (human_car->flip_started || human_car->double_jump_started) {
            TriggerJump(true);
        } else if (human_car->jump_started) {
            TriggerJump(false);
        }

        if (human_car->supersonic_entered &&
            (phase == MatchPhase::ActivePlay || phase == MatchPhase::ReplayPlayback)) {
            TriggerSupersonic();
        }

        if (human_car->boost_picked_up) {
            TriggerBoostPickup(human_car->picked_up_large_pad);
        }
    } else {
        SetEngineParams(false, 0.0f, 0.0f, false);
        SetDriftIntensity(0.0f);
    }

    // Countdown ticks (3, 2, 1, GO!), Last 10 seconds, Match End Buzzer
    if (events.match.countdown_tick_fired) {
        TriggerCountdownBeep(events.match.countdown_tick == 0);
    }
    if (events.match.last_10_seconds_tick >= 1 && events.match.last_10_seconds_tick <= 10) {
        TriggerLast10Tick(events.match.last_10_seconds_tick);
    }
    if (events.match.match_ended) {
        TriggerMatchEndBuzzer();
    }

    // Ball impacts (volume scaled by impact_force + spatial rolloff, pitch jitter 0.92-1.08)
    const uint8_t num_ball = std::min<uint8_t>(
        events.num_ball_impacts, static_cast<uint8_t>(events.ball_impacts.size()));
    if (num_ball > 0) {
        float max_imp = 0.0f;
        Vec3 best_pos{};
        for (uint8_t i = 0; i < num_ball; ++i) {
            const auto& bi = events.ball_impacts[i];
            const float weight = (bi.car_id == human_car_id) ? 1.0f : 0.72f;
            const float weighted = bi.impact_force * weight;
            if (weighted >= max_imp) {
                max_imp = weighted;
                best_pos = bi.world_pos;
            }
        }
        const float strength = std::clamp(max_imp / 9500.0f, 0.16f, 1.0f);
        const auto [b_pan, b_gain] = ComputeSpatialPanAndGain(best_pos, 7500.0f, 0.25f);
        TriggerImpact(std::clamp(strength * b_gain, 0.10f, 1.0f), b_pan);
    }

    // World / Arena Wall / Floor / Car-Car impacts & Demos
    const uint8_t num_world = std::min<uint8_t>(
        events.num_world_impacts, static_cast<uint8_t>(events.world_impacts.size()));
    if (num_world > 0) {
        bool any_demo = false;
        Vec3 demo_pos{};
        float best_wall_str = 0.0f;
        bool best_is_car_car = false;
        Vec3 best_wall_pos{};
        for (uint8_t i = 0; i < num_world; ++i) {
            const auto& wi = events.world_impacts[i];
            if (wi.is_demo) {
                any_demo = true;
                demo_pos = wi.world_pos;
                continue;
            }
            const bool involves_human =
                (wi.car_id == human_car_id) ||
                (wi.other_car_id == static_cast<int8_t>(human_car_id));
            const bool is_ball_wall = (wi.car_id == 0xFFu);
            float norm_str = 0.0f;
            if (involves_human) {
                norm_str = std::clamp(wi.impact_force / 1350.0f, 0.15f, 1.0f);
            } else if (is_ball_wall) {
                norm_str = std::clamp(wi.impact_force / 2200.0f, 0.14f, 0.82f);
            } else {
                norm_str = std::clamp(wi.impact_force / 1600.0f, 0.0f, 0.45f);
            }
            if (norm_str > best_wall_str) {
                best_wall_str = norm_str;
                best_is_car_car = wi.is_car_car;
                best_wall_pos = wi.world_pos;
            }
        }
        if (any_demo) {
            const auto [d_pan, d_gain] = ComputeSpatialPanAndGain(demo_pos, 8000.0f, 0.30f);
            TriggerDemo(d_pan, d_gain);
        }
        if (best_wall_str > 0.10f) {
            const auto [w_pan, w_gain] = ComputeSpatialPanAndGain(best_wall_pos, 6500.0f, 0.18f);
            TriggerWallImpact(std::clamp(best_wall_str * w_gain, 0.10f, 1.0f), best_is_car_car, w_pan);
        }
    }

    // Goal explosion (edge-gated for replay_goal_fx_fired which latches true across replay)
    const bool replay_goal_edge =
        events.match.replay_goal_fx_fired && !prev_goal_scored_;
    if (events.goal.scored || replay_goal_edge) {
        float g_pan = 0.0f;
        if (events.goal.goal_pos.LengthSq() > 1.0f) {
            g_pan = ComputeSpatialPanAndGain(events.goal.goal_pos, 9000.0f, 0.45f).first;
        }
        TriggerGoal(g_pan);
    }
    prev_goal_scored_ = events.match.replay_goal_fx_fired;

    // UI Events
    const uint8_t num_ui = std::min<uint8_t>(
        events.num_ui_events, static_cast<uint8_t>(events.ui_events.size()));
    for (uint8_t i = 0; i < num_ui; ++i) {
        switch (events.ui_events[i].kind) {
        case UiEventKind::Hover:
        case UiEventKind::Navigate: TriggerUi(UiSound::Hover);  break;
        case UiEventKind::Toggle:   TriggerUi(UiSound::Toggle); break;
        case UiEventKind::Confirm:  TriggerUi(UiSound::Select); break;
        case UiEventKind::Back:     TriggerUi(UiSound::Back);   break;
        case UiEventKind::Equip:    TriggerUi(UiSound::Equip);  break;
        case UiEventKind::None:     break;
        }
    }
}

void SynthAudio::StartVoiceOrFallback(const PlayCmd& cmd) noexcept {
    const float safe_gain = std::clamp(std::isfinite(cmd.gain) ? cmd.gain : 0.8f, 0.05f, 1.5f);
    const float safe_pitch = std::clamp(std::isfinite(cmd.pitch) ? cmd.pitch : 1.0f, 0.5f, 2.0f);

    if (cmd.internal == InternalSfx::Last10Tick) {
        beep_env_ = safe_gain;
        beep_is_go_ = (safe_pitch > 1.15f);
        beep_phase_a_ = 0.0f;
        beep_phase_b_ = 0.0f;
        beep_phase_c_ = 0.0f;
        return;
    }
    if (cmd.internal == InternalSfx::MatchEndBuzzer) {
        buzzer_env_ = 1.0f;
        buzzer_t_ = 0.0f;
        buzzer_phase_a_ = 0.0f;
        buzzer_phase_b_ = 0.0f;
        return;
    }
    if (cmd.internal == InternalSfx::RumbleFx) {
        const uint8_t raw_item = static_cast<uint8_t>(std::lround(cmd.pitch));
        rumble_fx_kind_ = (raw_item > 0 && raw_item <= static_cast<uint8_t>(RumbleItem::PowerHitter))
                              ? static_cast<RumbleItem>(raw_item)
                              : RumbleItem::Haymaker;
        rumble_env_ = 1.0f;
        rumble_t_ = 0.0f;
        rumble_gain_ = safe_gain;
        rumble_pan_ = std::clamp(std::isfinite(cmd.pan) ? cmd.pan : 0.0f, -1.0f, 1.0f);
        rumble_phase_a_ = 0.0f;
        rumble_phase_b_ = 0.0f;
        return;
    }
    if (cmd.internal == InternalSfx::HeavyLanding) {
        land_env_ = 1.0f;
        land_phase_ = 0.0f;
        land_gain_ = safe_gain;
        land_pan_ = std::clamp(std::isfinite(cmd.pan) ? cmd.pan : 0.0f, -1.0f, 1.0f);
        return;
    }

    if (cmd.internal == InternalSfx::WallImpact || cmd.internal == InternalSfx::CarImpact) {
        wall_is_car_ = (cmd.internal == InternalSfx::CarImpact);
        wall_gain_ = safe_gain;
        wall_pitch_ = safe_pitch;
        wall_pan_ = std::clamp(std::isfinite(cmd.pan) ? cmd.pan : 0.0f, -1.0f, 1.0f);
        wall_env_ = std::max(wall_env_, 0.35f + 0.65f * std::min(1.0f, safe_gain));
        wall_clank_env_ = std::max(wall_clank_env_, 0.40f + 0.60f * std::min(1.0f, safe_gain));
        wall_phase_a_ = 0.0f;
        wall_phase_b_ = 0.0f;
        wall_phase_c_ = 0.0f;
        return;
    }

    const size_t idx = static_cast<size_t>(cmd.id);
    if (!procedural_only_ && idx < NUM_SFX && samples_[idx].size() >= 4) {
        // Pre-rendered WAV playback (used by LoadSoundBank unit tests when procedural_only_ == false)
        SampleVoice* slot = nullptr;
        if (cmd.id == SfxId::UiHover) {
            for (auto& v : voices_) {
                if (v.active && v.id == SfxId::UiHover) {
                    slot = &v;
                    break;
                }
            }
        }
        if (!slot) {
            for (auto& v : voices_) {
                if (!v.active) {
                    slot = &v;
                    break;
                }
            }
        }
        if (!slot) {
            slot = &voices_[next_steal_slot_ % MAX_VOICES];
            ++next_steal_slot_;
        }
        slot->id = cmd.id;
        slot->frame_pos = 0.0;
        slot->gain = safe_gain;
        slot->pitch = safe_pitch;
        slot->active = true;
        return;
    }

    // 100% Procedural C++ SFX Synthesis
    switch (cmd.id) {
    case SfxId::BallHitSoft:
    case SfxId::BallHitHard:
        impact_str_ = (cmd.id == SfxId::BallHitHard)
                          ? std::clamp(safe_gain * 0.85f, 0.45f, 1.0f)
                          : std::clamp(safe_gain * 0.50f, 0.12f, 0.52f);
        impact_gain_ = safe_gain;
        impact_pitch_ = safe_pitch;
        impact_pan_ = std::clamp(std::isfinite(cmd.pan) ? cmd.pan : 0.0f, -1.0f, 1.0f);
        impact_env_ = std::max(impact_env_, 0.35f + 0.65f * impact_str_);
        impact_shell_env_ = std::max(impact_shell_env_, 0.30f + 0.70f * impact_str_);
        impact_phase_ = 0.0f;
        impact_shell_a_ = 0.0f;
        impact_shell_b_ = 0.0f;
        break;
    case SfxId::Jump:
    case SfxId::Flip:
        jump_env_ = 1.0f;
        jump_flip_mode_ = (cmd.id == SfxId::Flip);
        jump_pitch_ = safe_pitch;
        jump_gain_ = safe_gain;
        jump_phase_ = 0.0f;
        break;
    case SfxId::Supersonic:
        super_env_ = 1.0f;
        super_pitch_ = safe_pitch;
        super_phase_ = 0.0f;
        break;
    case SfxId::Demo:
        demo_env_ = 1.0f;
        demo_pitch_ = safe_pitch;
        demo_gain_ = safe_gain;
        demo_pan_ = std::clamp(std::isfinite(cmd.pan) ? cmd.pan : 0.0f, -1.0f, 1.0f);
        demo_phase_ = 0.0f;
        break;
    case SfxId::Goal:
        goal_env_ = 1.0f;
        goal_t_ = 0.0f;
        goal_pan_ = std::clamp(std::isfinite(cmd.pan) ? cmd.pan : 0.0f, -1.0f, 1.0f);
        goal_sub_phase_ = 0.0f;
        goal_phase_a_ = 0.0f;
        goal_phase_b_ = 0.0f;
        goal_phase_c_ = 0.0f;
        goal_phase_d_ = 0.0f;
        break;
    case SfxId::CountdownTick:
    case SfxId::CountdownGo:
        beep_env_ = 1.0f;
        beep_is_go_ = (cmd.id == SfxId::CountdownGo);
        beep_phase_a_ = 0.0f;
        beep_phase_b_ = 0.0f;
        beep_phase_c_ = 0.0f;
        break;
    case SfxId::BoostPadSmall:
    case SfxId::BoostPadLarge:
        pickup_env_ = 1.0f;
        pickup_t_ = 0.0f;
        pickup_is_large_ = (cmd.id == SfxId::BoostPadLarge);
        pickup_pitch_ = safe_pitch;
        pickup_gain_ = safe_gain;
        pickup_phase_a_ = 0.0f;
        pickup_phase_b_ = 0.0f;
        break;
    case SfxId::BoostIgnite:
        boost_ignite_env_ = 1.0f;
        boost_ignite_pitch_ = safe_pitch;
        boost_ignite_phase_ = 0.0f;
        break;
    case SfxId::UiHover:
        ui_active_ = UiSound::Hover;
        ui_t_ = 0.0f;
        ui_dur_ = 0.036f;
        ui_phase_a_ = 0.0f;
        ui_phase_b_ = 0.0f;
        ui_pitch_ = safe_pitch;
        ui_gain_ = safe_gain;
        break;
    case SfxId::UiToggle:
        ui_active_ = UiSound::Toggle;
        ui_t_ = 0.0f;
        ui_dur_ = 0.072f;
        ui_phase_a_ = 0.0f;
        ui_phase_b_ = 0.0f;
        ui_pitch_ = safe_pitch;
        ui_gain_ = safe_gain;
        break;
    case SfxId::UiSelect:
        ui_active_ = UiSound::Select;
        ui_t_ = 0.0f;
        ui_dur_ = 0.120f;
        ui_phase_a_ = 0.0f;
        ui_phase_b_ = 0.0f;
        ui_pitch_ = safe_pitch;
        ui_gain_ = safe_gain;
        break;
    case SfxId::UiBack:
        ui_active_ = UiSound::Back;
        ui_t_ = 0.0f;
        ui_dur_ = 0.105f;
        ui_phase_a_ = 0.0f;
        ui_phase_b_ = 0.0f;
        ui_pitch_ = safe_pitch;
        ui_gain_ = safe_gain;
        break;
    case SfxId::UiEquip:
        ui_active_ = UiSound::Equip;
        ui_t_ = 0.0f;
        ui_dur_ = 0.170f;
        ui_phase_a_ = 0.0f;
        ui_phase_b_ = 0.0f;
        ui_pitch_ = safe_pitch;
        ui_gain_ = safe_gain;
        break;
    case SfxId::Count:
        break;
    }
}

float SynthAudio::NextNoise() noexcept {
    noise_rng_ ^= noise_rng_ << 13;
    noise_rng_ ^= noise_rng_ >> 17;
    noise_rng_ ^= noise_rng_ << 5;
    return static_cast<float>(static_cast<int32_t>(noise_rng_ & 0x00FFFFFFu) - 0x00800000) /
           static_cast<float>(0x00800000);
}

void SynthAudio::RenderSamples(float* out_stereo, int num_frames) noexcept {
    if (!out_stereo || num_frames <= 0) {
        return;
    }

    // Drain lock-free SPSC queue into voices (procedural or loaded WAV bank)
    uint32_t r = cmd_read_.load(std::memory_order_relaxed);
    const uint32_t w = cmd_write_.load(std::memory_order_acquire);
    while (r != w) {
        const PlayCmd cmd = cmd_queue_[r & CMD_QUEUE_MASK];
        ++r;
        StartVoiceOrFallback(cmd);
    }
    cmd_read_.store(r, std::memory_order_release);

    const float vol = master_volume_.load(std::memory_order_relaxed);
    const bool eng_on = engine_active_.load(std::memory_order_relaxed);
    const float target_speed = eng_on ? engine_speed_norm_.load(std::memory_order_relaxed) : 0.0f;
    const float target_throt = eng_on ? engine_throttle_.load(std::memory_order_relaxed) : 0.0f;
    const float target_boost = eng_on ? boost_active_.load(std::memory_order_relaxed) : 0.0f;
    const float target_drift = eng_on ? drift_intensity_.load(std::memory_order_relaxed) : 0.0f;
    const float target_eng_gain = eng_on ? 1.0f : 0.0f;

    const bool nb_on = nearby_active_.load(std::memory_order_relaxed);
    const float nb_speed = nb_on ? nearby_speed_.load(std::memory_order_relaxed) : 0.0f;
    const float nb_boost = nb_on ? nearby_boost_.load(std::memory_order_relaxed) : 0.0f;
    const float nb_pan = nb_on ? nearby_pan_.load(std::memory_order_relaxed) : 0.0f;
    const float nb_target_gain = nb_on ? nearby_gain_.load(std::memory_order_relaxed) : 0.0f;

    auto equalPowerPan = [](float pan, float& out_l, float& out_r) noexcept {
        constexpr float kHalfPi = 1.57079632679f;
        constexpr float kSqrt2 = 1.41421356237f;
        const float angle = (std::clamp(pan, -1.0f, 1.0f) * 0.5f + 0.5f) * kHalfPi;
        out_l = std::cos(angle) * kSqrt2;
        out_r = std::sin(angle) * kSqrt2;
    };

    // Trigger punchy boost ignition sound on rising edge
    const bool boost_now = (target_boost > 0.5f);
    if (boost_now && !prev_boost_audio_on_) {
        StartVoiceOrFallback(PlayCmd{SfxId::BoostIgnite, InternalSfx::FromSfxId, 0.78f, 1.0f});
    }
    prev_boost_audio_on_ = boost_now;

    for (int i = 0; i < num_frames; ++i) {
        smooth_speed_ += (target_speed - smooth_speed_) * 0.0018f;
        smooth_throt_ += (target_throt - smooth_throt_) * 0.0028f;
        smooth_boost_ += (target_boost - smooth_boost_) * 0.0045f;
        smooth_drift_ += (target_drift - smooth_drift_) * 0.0055f;
        smooth_eng_gain_ += (target_eng_gain - smooth_eng_gain_) * (eng_on ? 0.0080f : 0.0025f);
        smooth_nearby_gain_ += (nb_target_gain - smooth_nearby_gain_) * 0.0045f;
        if (!nb_on && smooth_nearby_gain_ < 1e-5f) {
            smooth_nearby_gain_ = 0.0f;
        }

        if (!eng_on) {
            if (smooth_eng_gain_ < 1e-5f) smooth_eng_gain_ = 0.0f;
            if (smooth_speed_ < 1e-5f) smooth_speed_ = 0.0f;
            if (smooth_throt_ < 1e-5f) smooth_throt_ = 0.0f;
        }
        if (target_boost <= 0.0f && smooth_boost_ < 1e-5f) {
            smooth_boost_ = 0.0f;
        }
        if (target_drift <= 0.0f && smooth_drift_ < 1e-5f) {
            smooth_drift_ = 0.0f;
        }

        const float noise_l = NextNoise();
        const float noise_r = NextNoise();
        float left = 0.0f;
        float right = 0.0f;

        // ---------------------------------------------------------------------
        // A. Polyphonic 16-Voice WAV Sample Mixer (only when LoadSoundBank active & !procedural_only_)
        // ---------------------------------------------------------------------
        if (!procedural_only_) {
            for (auto& v : voices_) {
                if (!v.active) {
                    continue;
                }
                const auto& buf = samples_[static_cast<size_t>(v.id)];
                const size_t total_frames = buf.size() / 2;
                const size_t f0 = static_cast<size_t>(v.frame_pos);
                if (f0 + 1 >= total_frames) {
                    v.active = false;
                    continue;
                }
                const float frac = static_cast<float>(v.frame_pos - static_cast<double>(f0));
                const size_t idx0 = f0 * 2;
                const size_t idx1 = idx0 + 2;
                const float sl = buf[idx0 + 0] + (buf[idx1 + 0] - buf[idx0 + 0]) * frac;
                const float sr = buf[idx0 + 1] + (buf[idx1 + 1] - buf[idx0 + 1]) * frac;
                left += sl * v.gain;
                right += sr * v.gain;
                v.frame_pos += static_cast<double>(v.pitch);
            }
        }

        // ---------------------------------------------------------------------
        // B. Continuous Multi-Harmonic Sport Engine (RPM, intake rasp & turbo spool)
        // ---------------------------------------------------------------------
        if (smooth_eng_gain_ > 0.0f) {
            const float sp = std::clamp(smooth_speed_, 0.0f, 1.25f);
            float gear_rpm = 0.0f;
            if (sp < 0.26f)      gear_rpm = sp / 0.26f;
            else if (sp < 0.52f) gear_rpm = 0.34f + ((sp - 0.26f) / 0.26f) * 0.66f;
            else if (sp < 0.80f) gear_rpm = 0.42f + ((sp - 0.52f) / 0.28f) * 0.58f;
            else                 gear_rpm = 0.52f + std::min((sp - 0.80f) / 0.40f, 1.0f) * 0.48f;

            const float base_hz = 44.0f + gear_rpm * 116.0f + smooth_throt_ * 24.0f + smooth_boost_ * 28.0f;
            AdvancePhase(engine_phase_, base_hz);
            AdvancePhase(engine_phase2_, base_hz * 1.503f);
            AdvancePhase(engine_sub_phase_, base_hz * 0.5f);
            AdvancePhase(turbo_phase_, 620.0f + gear_rpm * 1180.0f + smooth_boost_ * 520.0f);

            const float saw1 = 2.0f * engine_phase_ - 1.0f;
            const float saw2 = 2.0f * engine_phase2_ - 1.0f;
            const float harm3 = std::sin(engine_phase_ * 3.0f * kTwoPi);
            const float sub = std::sin(engine_sub_phase_ * kTwoPi);

            // Intake rasp: bandpass noise driven by throttle & mid/high RPM
            engine_rasp_hp_ += 0.12f * (noise_l - engine_rasp_hp_);
            engine_rasp_lp_ += 0.34f * ((noise_l - engine_rasp_hp_) - engine_rasp_lp_);
            const float rasp = engine_rasp_lp_ * (0.08f + 0.18f * smooth_throt_ * (0.3f + 0.7f * gear_rpm));

            const float drive = 1.25f + smooth_throt_ * 0.90f + 0.25f * smooth_boost_;
            const float raw_eng = std::tanh(
                (saw1 * 0.48f + saw2 * 0.24f + harm3 * 0.16f + sub * 0.44f + rasp) * drive);
            const float cutoff = 0.055f + 0.095f * smooth_throt_ + 0.060f * gear_rpm;
            engine_lp_l_ += cutoff * (raw_eng - engine_lp_l_);
            engine_lp_r_ += (cutoff * 0.92f) * (raw_eng * 0.96f + sub * 0.08f - engine_lp_r_);

            const float turbo = std::sin(turbo_phase_ * kTwoPi) *
                                std::max(0.0f, gear_rpm - 0.42f) * (0.032f + 0.018f * smooth_boost_);
            const float eng_gain = smooth_eng_gain_ *
                                   (0.074f + 0.064f * std::min(sp, 1.0f) + 0.044f * smooth_throt_);
            left += (engine_lp_l_ + turbo) * eng_gain;
            right += (engine_lp_r_ - turbo * 0.7f) * eng_gain;
        }

        // ---------------------------------------------------------------------
        // C. Continuous Stereo Jet Afterburner Boost
        // ---------------------------------------------------------------------
        if (smooth_boost_ > 0.0f) {
            boost_hp_l_ += 0.045f * (noise_l - boost_hp_l_);
            boost_lp_l_ += 0.26f * ((noise_l - boost_hp_l_) - boost_lp_l_);
            boost_hp_r_ += 0.052f * (noise_r - boost_hp_r_);
            boost_lp_r_ += 0.23f * ((noise_r - boost_hp_r_) - boost_lp_r_);

            AdvancePhase(boost_sub_phase_, 68.0f + smooth_speed_ * 26.0f);
            AdvancePhase(boost_jet_phase_, 260.0f + smooth_speed_ * 220.0f);
            const float sub = std::sin(boost_sub_phase_ * kTwoPi) * 0.36f;
            const float jet = std::sin(boost_jet_phase_ * kTwoPi) * 0.11f;
            const float g = smooth_boost_ * 0.35f;
            left += (boost_lp_l_ * 0.92f + sub + jet) * g;
            right += (boost_lp_r_ * 0.92f + sub - jet * 0.8f) * g;
        }

        // ---------------------------------------------------------------------
        // C2. Nearby Spatialized Opponent / Teammate Engine & Boost
        // ---------------------------------------------------------------------
        if (smooth_nearby_gain_ > 0.001f) {
            const float nsp = std::clamp(nb_speed, 0.0f, 1.25f);
            const float nhz = 52.0f + nsp * 112.0f + nb_boost * 24.0f;
            AdvancePhase(nearby_eng_phase_, nhz);
            const float saw = 2.0f * nearby_eng_phase_ - 1.0f;
            const float sub = std::sin(nearby_eng_phase_ * kTwoPi) * 0.45f;
            nearby_boost_hp_ += 0.055f * (noise_r - nearby_boost_hp_);
            nearby_boost_lp_ += 0.24f * ((noise_r - nearby_boost_hp_) - nearby_boost_lp_);
            const float mono = std::tanh((saw * 0.55f + sub) * 1.2f) * (0.065f + 0.055f * nsp) +
                               nearby_boost_lp_ * nb_boost * 0.26f;
            float n_l = 1.0f, n_r = 1.0f;
            equalPowerPan(nb_pan, n_l, n_r);
            left += mono * smooth_nearby_gain_ * n_l;
            right += mono * smooth_nearby_gain_ * n_r;
        }

        // ---------------------------------------------------------------------
        // D. Continuous Procedural Drift / Powerslide (tire scrub + squeal)
        // ---------------------------------------------------------------------
        if (smooth_drift_ > 0.0f) {
            const float d = std::clamp(smooth_drift_, 0.0f, 1.0f);
            drift_hp_l_ += 0.095f * (noise_l - drift_hp_l_);
            drift_lp_l_ += (0.28f + 0.18f * d) * ((noise_l - drift_hp_l_) - drift_lp_l_);
            drift_hp_r_ += 0.105f * (noise_r - drift_hp_r_);
            drift_lp_r_ += (0.26f + 0.18f * d) * ((noise_r - drift_hp_r_) - drift_lp_r_);

            const float squeal_hz = 740.0f + d * 360.0f + smooth_speed_ * 140.0f;
            AdvancePhase(drift_squeal_a_, squeal_hz);
            AdvancePhase(drift_squeal_b_, squeal_hz * 1.245f);
            const float squeal = std::tanh(
                (std::sin(drift_squeal_a_ * kTwoPi) * 0.65f +
                 std::sin(drift_squeal_b_ * kTwoPi) * 0.35f) * (1.2f + 0.8f * d));
            const float drift_gain = d * (0.14f + 0.18f * d);
            left += (drift_lp_l_ * 0.82f + squeal * 0.24f) * drift_gain;
            right += (drift_lp_r_ * 0.82f - squeal * 0.22f) * drift_gain;
        }

        // ---------------------------------------------------------------------
        // E. Procedural One-Shot SFX Voices
        // ---------------------------------------------------------------------
        if (boost_ignite_env_ > 0.002f) {
            AdvancePhase(boost_ignite_phase_, (52.0f + 135.0f * boost_ignite_env_) * boost_ignite_pitch_);
            const float ign = (std::sin(boost_ignite_phase_ * kTwoPi) * 0.78f + noise_l * 0.22f) *
                              boost_ignite_env_ * 0.34f;
            left += ign;
            right += ign;
            boost_ignite_env_ *= 0.9985f;
        } else {
            boost_ignite_env_ = 0.0f;
        }

        if (impact_env_ > 0.001f || impact_shell_env_ > 0.001f) {
            const float kick_hz = (46.0f + (125.0f + 72.0f * impact_str_) * impact_env_ * impact_env_) *
                                  impact_pitch_;
            AdvancePhase(impact_phase_, kick_hz);
            AdvancePhase(impact_shell_a_, (288.0f + 40.0f * impact_str_) * impact_pitch_);
            AdvancePhase(impact_shell_b_, (442.0f + 56.0f * impact_str_) * impact_pitch_);

            const float sub_kick = std::sin(impact_phase_ * kTwoPi) * impact_env_ * 0.62f;
            const float shell = (std::sin(impact_shell_a_ * kTwoPi) * 0.65f +
                                 std::sin(impact_shell_b_ * kTwoPi) * 0.35f) *
                                impact_shell_env_ * 0.24f;
            impact_lp_ += 0.32f * (noise_l - impact_lp_);
            const float crack = impact_lp_ * impact_env_ * impact_env_ * impact_env_ * 0.40f;
            const float g = 0.85f * impact_gain_;
            float p_l = 1.0f, p_r = 1.0f;
            equalPowerPan(impact_pan_, p_l, p_r);
            left += (sub_kick + shell + crack) * g * p_l;
            right += (sub_kick + shell * 0.92f + crack * 0.95f) * g * p_r;
            impact_env_ *= 0.99920f;
            impact_shell_env_ *= 0.99865f;
        } else {
            impact_env_ = 0.0f;
            impact_shell_env_ = 0.0f;
        }

        if (wall_env_ > 0.001f || wall_clank_env_ > 0.001f) {
            const float base_w = wall_is_car_ ? 68.0f : 54.0f;
            const float sweep_w = wall_is_car_ ? 128.0f : 92.0f;
            AdvancePhase(wall_phase_a_, (base_w + sweep_w * wall_env_ * wall_env_) * wall_pitch_);
            AdvancePhase(wall_phase_b_, (wall_is_car_ ? 242.0f : 188.0f) * wall_pitch_);
            AdvancePhase(wall_phase_c_, (wall_is_car_ ? 408.0f : 312.0f) * wall_pitch_);

            const float thud = std::sin(wall_phase_a_ * kTwoPi) * wall_env_ * 0.60f;
            const float metallic = (std::sin(wall_phase_b_ * kTwoPi) * 0.62f +
                                    std::sin(wall_phase_c_ * kTwoPi) * 0.38f) *
                                   wall_clank_env_ * (wall_is_car_ ? 0.32f : 0.22f);
            wall_hp_ += 0.04f * (noise_r - wall_hp_);
            wall_lp_ += (wall_is_car_ ? 0.38f : 0.24f) * ((noise_r - wall_hp_) - wall_lp_);
            const float crunch = wall_lp_ * wall_clank_env_ * wall_clank_env_ * 0.42f;
            const float wg = 0.78f * wall_gain_;
            float w_l = 1.0f, w_r = 1.0f;
            equalPowerPan(wall_pan_, w_l, w_r);
            left += std::tanh((thud + metallic + crunch) * 1.15f) * wg * w_l;
            right += std::tanh((thud + metallic * 0.90f - crunch * 0.85f) * 1.15f) * wg * w_r;
            wall_env_ *= 0.99895f;
            wall_clank_env_ *= 0.99835f;
        } else {
            wall_env_ = 0.0f;
            wall_clank_env_ = 0.0f;
        }

        if (jump_env_ > 0.001f) {
            if (jump_flip_mode_) {
                AdvancePhase(jump_phase_, (115.0f + 290.0f * jump_env_) * jump_pitch_);
                jump_lp_l_ += 0.20f * (noise_l - jump_lp_l_);
                jump_lp_r_ += 0.14f * (noise_r - jump_lp_r_);
                const float pan_l = 0.55f + 0.45f * jump_env_;
                const float pan_r = 1.0f - 0.45f * jump_env_;
                const float body = std::sin(jump_phase_ * kTwoPi) * 0.36f;
                left += (body + jump_lp_l_ * 0.95f) * jump_env_ * 0.40f * jump_gain_ * pan_l;
                right += (body + jump_lp_r_ * 0.95f) * jump_env_ * 0.40f * jump_gain_ * pan_r;
                jump_env_ *= 0.99925f;
            } else {
                AdvancePhase(jump_phase_, (145.0f + 240.0f * (1.0f - jump_env_)) * jump_pitch_);
                jump_lp_l_ += 0.18f * (noise_l - jump_lp_l_);
                const float sig = (std::sin(jump_phase_ * kTwoPi) * 0.48f + jump_lp_l_ * 0.62f) *
                                  jump_env_ * 0.34f * jump_gain_;
                left += sig;
                right += sig;
                jump_env_ *= 0.99895f;
            }
        } else {
            jump_env_ = 0.0f;
        }

        if (super_env_ > 0.001f) {
            AdvancePhase(super_phase_, (54.0f + 220.0f * super_env_ * super_env_) * super_pitch_);
            super_lp_ += 0.12f * (noise_l - super_lp_);
            const float sig = (std::sin(super_phase_ * kTwoPi) * 0.62f + super_lp_ * 0.55f) *
                              super_env_ * 0.42f;
            left += sig;
            right += sig * 0.96f;
            super_env_ *= 0.99945f;
        } else {
            super_env_ = 0.0f;
        }

        if (demo_env_ > 0.001f) {
            AdvancePhase(demo_phase_, (32.0f + 98.0f * demo_env_ * demo_env_) * demo_pitch_);
            demo_lp_l_ += 0.085f * (noise_l - demo_lp_l_);
            demo_lp_r_ += 0.095f * (noise_r - demo_lp_r_);
            const float boom = std::sin(demo_phase_ * kTwoPi) * 0.65f;
            float d_l = 1.0f, d_r = 1.0f;
            equalPowerPan(demo_pan_, d_l, d_r);
            left += std::tanh((boom + demo_lp_l_ * 1.45f) * 1.4f) * demo_env_ * 0.54f * demo_gain_ * d_l;
            right += std::tanh((boom + demo_lp_r_ * 1.45f) * 1.4f) * demo_env_ * 0.54f * demo_gain_ * d_r;
            demo_env_ *= 0.99968f;
        } else {
            demo_env_ = 0.0f;
        }

        if (goal_env_ > 0.001f) {
            goal_t_ += kInvSr;
            const float sub_env = std::exp(-goal_t_ * 4.2f);
            AdvancePhase(goal_sub_phase_, 34.0f + 80.0f * sub_env);
            const float sub_drop = std::sin(goal_sub_phase_ * kTwoPi) * sub_env * 0.56f;

            AdvancePhase(goal_phase_a_, 110.0f);
            AdvancePhase(goal_phase_b_, 164.81f);
            AdvancePhase(goal_phase_c_, 220.0f);
            AdvancePhase(goal_phase_d_, 277.18f);
            const float horn_env = std::min(1.0f, goal_t_ * 18.0f) * std::exp(-goal_t_ * 1.35f);
            const float horn_raw = (2.0f * goal_phase_a_ - 1.0f) * 0.30f +
                                   std::sin(goal_phase_b_ * kTwoPi) * 0.32f +
                                   std::sin(goal_phase_c_ * kTwoPi) * 0.26f +
                                   std::sin(goal_phase_d_ * kTwoPi) * 0.16f;
            const float horn = std::tanh(horn_raw * 1.55f) * horn_env * 0.34f;

            // Debris crackle + wide arena crowd roar
            goal_crowd_hp_l_ += 0.03f * (noise_l - goal_crowd_hp_l_);
            goal_crowd_lp_l_ += 0.16f * ((noise_l - goal_crowd_hp_l_) - goal_crowd_lp_l_);
            goal_crowd_hp_r_ += 0.035f * (noise_r - goal_crowd_hp_r_);
            goal_crowd_lp_r_ += 0.15f * ((noise_r - goal_crowd_hp_r_) - goal_crowd_lp_r_);
            const float crowd_env = std::min(1.0f, goal_t_ * 2.8f) * goal_env_;
            const float crackle_env = std::exp(-goal_t_ * 3.0f) *
                                      (0.5f + 0.5f * std::sin(goal_t_ * 42.0f));
            const float crackle_l = (noise_l - goal_crowd_hp_l_) * crackle_env * 0.18f;
            const float crackle_r = (noise_r - goal_crowd_hp_r_) * crackle_env * 0.18f;

            float g_l = 1.0f, g_r = 1.0f;
            equalPowerPan(goal_pan_ * 0.75f, g_l, g_r);
            left += (sub_drop + horn) * g_l + goal_crowd_lp_l_ * crowd_env * 0.42f + crackle_l;
            right += (sub_drop + horn * 0.96f) * g_r + goal_crowd_lp_r_ * crowd_env * 0.42f + crackle_r;
            goal_env_ *= 0.999935f;
        } else {
            goal_env_ = 0.0f;
        }

        if (beep_env_ > 0.001f) {
            if (beep_is_go_) {
                AdvancePhase(beep_phase_a_, 783.99f);
                AdvancePhase(beep_phase_b_, 1046.50f);
                AdvancePhase(beep_phase_c_, 1567.98f);
                const float sig = (std::sin(beep_phase_a_ * kTwoPi) * 0.48f +
                                   std::sin(beep_phase_b_ * kTwoPi) * 0.36f +
                                   std::sin(beep_phase_c_ * kTwoPi) * 0.16f * beep_env_) *
                                  beep_env_ * 0.34f;
                left += sig;
                right += sig;
                beep_env_ *= 0.99962f;
            } else {
                AdvancePhase(beep_phase_a_, 523.25f);
                AdvancePhase(beep_phase_b_, 1046.50f);
                const float sig = (std::sin(beep_phase_a_ * kTwoPi) * 0.78f +
                                   std::sin(beep_phase_b_ * kTwoPi) * 0.22f * beep_env_) *
                                  beep_env_ * 0.30f;
                left += sig;
                right += sig;
                beep_env_ *= 0.99935f;
            }
        } else {
            beep_env_ = 0.0f;
        }

        if (pickup_env_ > 0.001f) {
            pickup_t_ += kInvSr;
            if (pickup_is_large_) {
                const float note_hz = ((pickup_t_ < 0.055f) ? 523.25f
                                     : (pickup_t_ < 0.110f) ? 659.25f
                                                            : 1046.50f) * pickup_pitch_;
                AdvancePhase(pickup_phase_a_, note_hz);
                AdvancePhase(pickup_phase_b_, note_hz * 1.5f);
                const float env = std::exp(-pickup_t_ * 9.0f) * pickup_gain_;
                left += (std::sin(pickup_phase_a_ * kTwoPi) * 0.72f +
                         std::sin(pickup_phase_b_ * kTwoPi) * 0.28f) * env * 0.28f;
                right += (std::sin(pickup_phase_a_ * kTwoPi) * 0.66f +
                          std::sin(pickup_phase_b_ * kTwoPi) * 0.34f) * env * 0.28f;
                if (pickup_t_ > 0.36f) pickup_env_ = 0.0f;
            } else {
                const float note_hz = ((pickup_t_ < 0.045f) ? 587.33f : 880.0f) * pickup_pitch_;
                AdvancePhase(pickup_phase_a_, note_hz);
                AdvancePhase(pickup_phase_b_, note_hz * 1.5f);
                const float env = std::exp(-pickup_t_ * 14.0f) * pickup_gain_;
                const float s = (std::sin(pickup_phase_a_ * kTwoPi) * 0.80f +
                                 std::sin(pickup_phase_b_ * kTwoPi) * 0.20f) * env * 0.22f;
                left += s;
                right += s;
                if (pickup_t_ > 0.22f) pickup_env_ = 0.0f;
            }
        } else {
            pickup_env_ = 0.0f;
        }

        if (ui_active_ != UiSound::None) {
            ui_t_ += kInvSr;
            if (ui_t_ >= ui_dur_) {
                ui_active_ = UiSound::None;
            } else {
                const float p = ui_t_ / std::max(ui_dur_, 1e-4f);
                float u_l = 0.0f;
                float u_r = 0.0f;
                switch (ui_active_) {
                case UiSound::Hover: {
                    const float env = std::sin(p * kPi) * (1.0f - p) * ui_gain_;
                    AdvancePhase(ui_phase_a_, (980.0f + 220.0f * (1.0f - p)) * ui_pitch_);
                    ui_lp_ += 0.25f * (noise_l - ui_lp_);
                    const float s = (std::sin(ui_phase_a_ * kTwoPi) * 0.72f + ui_lp_ * 0.28f) * env * 0.16f;
                    u_l = s;
                    u_r = s;
                    break;
                }
                case UiSound::Toggle: {
                    const float f = ((p < 0.45f) ? 660.0f : 940.0f) * ui_pitch_;
                    const float env = std::exp(-p * 4.5f) * std::min(1.0f, p * 25.0f) * ui_gain_;
                    AdvancePhase(ui_phase_a_, f);
                    AdvancePhase(ui_phase_b_, f * 2.0f);
                    const float s = (std::sin(ui_phase_a_ * kTwoPi) * 0.80f +
                                     std::sin(ui_phase_b_ * kTwoPi) * 0.20f) * env * 0.20f;
                    u_l = s;
                    u_r = s;
                    break;
                }
                case UiSound::Select: {
                    const float f = ((p < 0.35f) ? 587.33f : 880.00f) * ui_pitch_;
                    const float env = std::exp(-p * 3.8f) * std::min(1.0f, p * 28.0f) * ui_gain_;
                    AdvancePhase(ui_phase_a_, f);
                    AdvancePhase(ui_phase_b_, f * 1.5f);
                    u_l = (std::sin(ui_phase_a_ * kTwoPi) * 0.74f +
                           std::sin(ui_phase_b_ * kTwoPi) * 0.26f) * env * 0.25f;
                    u_r = (std::sin(ui_phase_a_ * kTwoPi) * 0.68f +
                           std::sin(ui_phase_b_ * kTwoPi) * 0.32f) * env * 0.25f;
                    break;
                }
                case UiSound::Back: {
                    const float f = (540.0f - 240.0f * p) * ui_pitch_;
                    const float env = std::exp(-p * 4.2f) * std::min(1.0f, p * 24.0f) * ui_gain_;
                    AdvancePhase(ui_phase_a_, f);
                    const float s = std::sin(ui_phase_a_ * kTwoPi) * env * 0.22f;
                    u_l = s;
                    u_r = s;
                    break;
                }
                case UiSound::Equip: {
                    const float f = ((p < 0.30f) ? 523.25f : ((p < 0.62f) ? 783.99f : 1046.50f)) * ui_pitch_;
                    const float env = std::exp(-p * 3.2f) * std::min(1.0f, p * 26.0f) * ui_gain_;
                    AdvancePhase(ui_phase_a_, f);
                    AdvancePhase(ui_phase_b_, f * 2.0f);
                    u_l = (std::sin(ui_phase_a_ * kTwoPi) * 0.76f +
                           std::sin(ui_phase_b_ * kTwoPi) * 0.24f) * env * 0.23f;
                    u_r = (std::sin(ui_phase_a_ * kTwoPi) * 0.70f +
                           std::sin(ui_phase_b_ * kTwoPi) * 0.30f) * env * 0.23f;
                    break;
                }
                case UiSound::None:
                    break;
                }
                left += u_l;
                right += u_r;
            }
        }

        if (rumble_env_ > 0.001f) {
            rumble_t_ += kInvSr;
            float r_sig = 0.0f;
            switch (rumble_fx_kind_) {
            case RumbleItem::Haymaker:
            case RumbleItem::Boot: {
                const float f = 92.0f + 220.0f * std::exp(-rumble_t_ * 14.0f);
                AdvancePhase(rumble_phase_a_, f);
                AdvancePhase(rumble_phase_b_, f * 2.15f);
                rumble_lp_ += 0.22f * (noise_l - rumble_lp_);
                r_sig = (std::sin(rumble_phase_a_ * kTwoPi) * 0.65f +
                         std::sin(rumble_phase_b_ * kTwoPi) * 0.25f + rumble_lp_ * 0.45f) *
                        rumble_env_ * 0.52f;
                rumble_env_ *= 0.9992f;
                break;
            }
            case RumbleItem::Freeze: {
                AdvancePhase(rumble_phase_a_, 1480.0f + 420.0f * rumble_env_);
                AdvancePhase(rumble_phase_b_, 2220.0f);
                rumble_lp_ += 0.45f * (noise_r - rumble_lp_);
                r_sig = (std::sin(rumble_phase_a_ * kTwoPi) * 0.45f +
                         std::sin(rumble_phase_b_ * kTwoPi) * 0.35f + (noise_r - rumble_lp_) * 0.45f) *
                        rumble_env_ * 0.36f;
                rumble_env_ *= 0.99935f;
                break;
            }
            case RumbleItem::Plunger:
            case RumbleItem::GrapplingHook: {
                const float f = 320.0f + 580.0f * std::exp(-rumble_t_ * 9.0f);
                AdvancePhase(rumble_phase_a_, f);
                r_sig = std::sin(rumble_phase_a_ * kTwoPi) * rumble_env_ * 0.40f;
                rumble_env_ *= 0.9993f;
                break;
            }
            case RumbleItem::Magnetizer:
            case RumbleItem::Disruptor: {
                AdvancePhase(rumble_phase_a_, 140.0f + 60.0f * std::sin(rumble_t_ * 18.0f));
                AdvancePhase(rumble_phase_b_, 420.0f + 120.0f * rumble_env_);
                rumble_lp_ += 0.14f * (noise_l - rumble_lp_);
                r_sig = (std::sin(rumble_phase_a_ * kTwoPi) * 0.35f +
                         std::sin(rumble_phase_b_ * kTwoPi) * 0.25f + rumble_lp_ * 0.65f) *
                        rumble_env_ * 0.42f;
                rumble_env_ *= 0.99955f;
                break;
            }
            default: { // Spikes, PowerHitter, Swapper
                const float f = (rumble_fx_kind_ == RumbleItem::Swapper)
                                    ? (440.0f + 520.0f * (1.0f - rumble_env_))
                                    : (260.0f + 220.0f * rumble_env_);
                AdvancePhase(rumble_phase_a_, f);
                AdvancePhase(rumble_phase_b_, f * 1.5f);
                r_sig = (std::sin(rumble_phase_a_ * kTwoPi) * 0.62f +
                         std::sin(rumble_phase_b_ * kTwoPi) * 0.38f) * rumble_env_ * 0.40f;
                rumble_env_ *= 0.99925f;
                break;
            }
            }
            float r_l = 1.0f, r_r = 1.0f;
            equalPowerPan(rumble_pan_, r_l, r_r);
            left += r_sig * rumble_gain_ * r_l;
            right += r_sig * rumble_gain_ * r_r;
        } else {
            rumble_env_ = 0.0f;
        }

        if (buzzer_env_ > 0.001f) {
            buzzer_t_ += kInvSr;
            AdvancePhase(buzzer_phase_a_, 146.83f);
            AdvancePhase(buzzer_phase_b_, 185.00f);
            const float saw_a = 2.0f * buzzer_phase_a_ - 1.0f;
            const float saw_b = 2.0f * buzzer_phase_b_ - 1.0f;
            const float env = std::min(1.0f, buzzer_t_ * 24.0f) * buzzer_env_;
            const float horn = std::tanh((saw_a * 0.55f + saw_b * 0.45f) * 1.4f) * env * 0.34f;
            left += horn;
            right += horn;
            buzzer_env_ *= 0.99982f;
        } else {
            buzzer_env_ = 0.0f;
        }

        if (land_env_ > 0.001f) {
            AdvancePhase(land_phase_, 42.0f + 78.0f * land_env_ * land_env_);
            land_lp_ += 0.18f * (noise_l - land_lp_);
            const float sig = (std::sin(land_phase_ * kTwoPi) * 0.70f + land_lp_ * 0.45f) *
                              land_env_ * 0.42f * land_gain_;
            float l_l = 1.0f, l_r = 1.0f;
            equalPowerPan(land_pan_, l_l, l_r);
            left += sig * l_l;
            right += sig * l_r;
            land_env_ *= 0.99875f;
        } else {
            land_env_ = 0.0f;
        }

        // Master warm soft-limiter
        left = std::tanh(left * vol * 1.12f);
        right = std::tanh(right * vol * 1.12f);
        if (!std::isfinite(left)) left = 0.0f;
        if (!std::isfinite(right)) right = 0.0f;

        out_stereo[i * 2 + 0] = std::clamp(left, -1.0f, 1.0f);
        out_stereo[i * 2 + 1] = std::clamp(right, -1.0f, 1.0f);
    }
}

#if !defined(GEKKO)
void SDLCALL SynthAudio::AudioCallback(void* userdata, Uint8* stream, int len) noexcept {
    auto* self = static_cast<SynthAudio*>(userdata);
    auto* out = reinterpret_cast<float*>(stream);
    const int num_frames = len / static_cast<int>(sizeof(float) * CHANNELS);
    if (self && out && num_frames > 0) {
        self->RenderSamples(out, num_frames);
    }
}
#endif

} // namespace rl
