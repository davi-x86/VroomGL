#pragma once

#include "core/types.hpp"

#if !defined(GEKKO)
#include <SDL2/SDL.h>
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace rl {

struct GameEvents;

enum class UiSound : uint8_t {
    None = 0,
    Hover = 1,
    Select = 2,
    Toggle = 3,
    Back = 4,
    Equip = 5
};

enum class SfxId : uint8_t {
    BallHitSoft = 0,
    BallHitHard,
    Jump,
    Flip,
    Supersonic,
    Demo,
    Goal,
    CountdownTick,
    CountdownGo,
    BoostPadSmall,
    BoostPadLarge,
    BoostIgnite,
    UiHover,
    UiToggle,
    UiSelect,
    UiBack,
    UiEquip,
    Count
};

class SynthAudio {
public:
#if defined(GEKKO)
    static constexpr int SAMPLE_RATE = 22050;
#else
    static constexpr int SAMPLE_RATE = 44100;
#endif
    static constexpr int CHANNELS = 2;
    static constexpr size_t NUM_SFX = static_cast<size_t>(SfxId::Count);
    static constexpr size_t MAX_VOICES = 16;

    SynthAudio() noexcept = default;
    ~SynthAudio();

    SynthAudio(const SynthAudio&) = delete;
    SynthAudio& operator=(const SynthAudio&) = delete;

    // Loads pre-rendered stereo WAV SFX bank from disk into RAM (converted to 44.1 kHz stereo float32).
    // Safe to call before Initialize() or standalone in tests. Falls back to procedural synth for any missing file.
    int LoadSoundBank(const std::string& dir = "assets/audio") noexcept;
    [[nodiscard]] int LoadedSampleCount() const noexcept { return loaded_samples_; }

    // Initializes 100% procedural C++ audio engine and opens SDL2 stereo AUDIO_F32SYS device.
    // Returns false gracefully if no audio hardware is available.
    bool Initialize(float master_volume = 0.75f) noexcept;
    void Shutdown() noexcept;

    void SetMasterVolume(float volume) noexcept;
    [[nodiscard]] float MasterVolume() const noexcept {
        return master_volume_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool IsDeviceOpen() const noexcept { return device_id_ != 0; }
    [[nodiscard]] bool IsProceduralOnly() const noexcept { return procedural_only_; }

    // Updates continuous engine/boost state and fires one-shot event triggers from simulation state.
    void UpdateFromFrame(const PhysicsSnapshot& snap,
                         const MatchState& match,
                         const StepEvents& events,
                         const CarInput& human_input,
                         uint8_t human_car_id = 0) noexcept;

    // Consumes rich GameEvents (ball/wall/car impacts, drift, jump/flip, boost, goal, countdown, UI).
    void UpdateFromGameEvents(const GameEvents& events, uint8_t human_car_id = 0) noexcept;
    void UpdateRumbleAndLandingAudio(const PhysicsSnapshot& snap,
                                     const MatchState& match,
                                     uint8_t human_car_id = 0) noexcept;

    // Sets the 3D audio listener pose (typically active camera position & orientation).
    void SetListener(const Vec3& pos, const Vec3& forward, const Vec3& up = {0.0f, 0.0f, 1.0f}) noexcept;
    [[nodiscard]] std::pair<float, float> ComputeSpatialPanAndGain(
        const Vec3& source_pos, float max_dist = 7200.0f, float min_gain = 0.16f) const noexcept;

    // Direct lock-free gameplay triggers (also usable by deterministic tests without audio hardware).
    void SetEngineParams(bool active, float speed_norm, float throttle, bool boosting) noexcept;
    void SetNearbyCarAudio(bool active, float speed_norm, bool boosting, float pan, float gain) noexcept;
    void SetDriftIntensity(float intensity_01) noexcept;
    void TriggerImpact(float strength_01, float pan = 0.0f) noexcept;
    void TriggerWallImpact(float strength_01, bool is_car_car = false, float pan = 0.0f) noexcept;
    void TriggerJump(bool is_flip = false) noexcept;
    void TriggerGoal(float pan = 0.0f) noexcept;
    void TriggerCountdownBeep(bool is_go) noexcept;
    void TriggerBoostPickup(bool is_large = false) noexcept;
    void TriggerDemo(float pan = 0.0f, float gain = 1.0f) noexcept;
    void TriggerSupersonic() noexcept;
    void TriggerLast10Tick(int8_t seconds_left) noexcept;
    void TriggerMatchEndBuzzer() noexcept;
    void TriggerRumbleItem(RumbleItem item, float pan = 0.0f, float gain = 1.0f) noexcept;
    void TriggerHeavyLanding(float strength_01, float pan = 0.0f) noexcept;

    // Lock-free UI sound effects (hover, select, option toggle, back, garage equip)
    void TriggerUi(UiSound sound) noexcept;
    void TriggerUiHover() noexcept { TriggerUi(UiSound::Hover); }
    void TriggerUiSelect() noexcept { TriggerUi(UiSound::Select); }
    void TriggerUiToggle() noexcept { TriggerUi(UiSound::Toggle); }
    void TriggerUiBack() noexcept { TriggerUi(UiSound::Back); }
    void TriggerUiEquip() noexcept { TriggerUi(UiSound::Equip); }

    // Pure CPU stereo float32 mixer + real-time procedural synth (bounded [-1, 1], non-NaN, zero heap allocs).
    void RenderSamples(float* out_stereo, int num_frames) noexcept;

private:
    enum class InternalSfx : uint8_t {
        FromSfxId = 0,
        WallImpact,
        CarImpact,
        Last10Tick,
        MatchEndBuzzer,
        RumbleFx,
        HeavyLanding
    };

    struct PlayCmd {
        SfxId id = SfxId::BallHitSoft;
        InternalSfx internal = InternalSfx::FromSfxId;
        float gain = 1.0f;
        float pitch = 1.0f;
        float pan = 0.0f;
    };

    struct SampleVoice {
        SfxId id = SfxId::BallHitSoft;
        double frame_pos = 0.0;
        float gain = 1.0f;
        float pitch = 1.0f;
        bool active = false;
    };

    static constexpr uint32_t CMD_QUEUE_CAP = 32; // Must be power of 2
    static constexpr uint32_t CMD_QUEUE_MASK = CMD_QUEUE_CAP - 1;

#if !defined(GEKKO)
    static void SDLCALL AudioCallback(void* userdata, Uint8* stream, int len) noexcept;
#endif
    void PushCmd(SfxId id, float gain = 1.0f, float pitch = 1.0f,
                 InternalSfx internal = InternalSfx::FromSfxId, float pan = 0.0f) noexcept;
    void StartVoiceOrFallback(const PlayCmd& cmd) noexcept;
    float NextNoise() noexcept;
    float NextPitchJitter(float min_pitch = 0.92f, float max_pitch = 1.08f) noexcept;

#if !defined(GEKKO)
    SDL_AudioDeviceID device_id_ = 0;
#else
    uint32_t device_id_ = 0;
#endif
    bool procedural_only_ = false;

    // Pre-loaded stereo float32 WAV buffers (populated only when LoadSoundBank is explicitly called)
    std::array<std::vector<float>, NUM_SFX> samples_{};
    int loaded_samples_ = 0;

    // Lock-free SPSC command ring buffer (main thread -> audio thread)
    std::array<PlayCmd, CMD_QUEUE_CAP> cmd_queue_{};
    std::atomic<uint32_t> cmd_write_{0};
    std::atomic<uint32_t> cmd_read_{0};

    // Lock-free continuous engine/boost/drift parameters
    std::atomic<float> master_volume_{0.75f};
    std::atomic<bool> engine_active_{false};
    std::atomic<float> engine_speed_norm_{0.0f};
    std::atomic<float> engine_throttle_{0.0f};
    std::atomic<float> boost_active_{0.0f};
    std::atomic<float> drift_intensity_{0.0f};
    std::atomic<bool> nearby_active_{false};
    std::atomic<float> nearby_speed_{0.0f};
    std::atomic<float> nearby_boost_{0.0f};
    std::atomic<float> nearby_pan_{0.0f};
    std::atomic<float> nearby_gain_{0.0f};

    // Main-thread 3D listener pose for spatial panning & distance rolloff
    Vec3 listener_pos_{0.0f, -1500.0f, 400.0f};
    Vec3 listener_fwd_{0.0f, 1.0f, 0.0f};
    Vec3 listener_right_{1.0f, 0.0f, 0.0f};
    bool has_listener_ = false;

    // Audio-thread-only polyphonic WAV playback pool (no locks, zero allocations)
    std::array<SampleVoice, MAX_VOICES> voices_{};
    uint32_t next_steal_slot_ = 0;

    // Separate PRNGs per thread for lock-free operation without data races
    uint32_t noise_rng_ = 0x12345678u;   // Audio thread only
    uint32_t trigger_rng_ = 0x9E3779B9u; // Main thread only

    // Continuous real-time Sport Multi-Gear Engine
    float engine_phase_ = 0.0f;
    float engine_phase2_ = 0.0f;
    float engine_sub_phase_ = 0.0f;
    float turbo_phase_ = 0.0f;
    float engine_lp_l_ = 0.0f;
    float engine_lp_r_ = 0.0f;
    float engine_rasp_hp_ = 0.0f;
    float engine_rasp_lp_ = 0.0f;
    float smooth_speed_ = 0.0f;
    float smooth_throt_ = 0.0f;
    float smooth_eng_gain_ = 0.0f;

    // Continuous real-time Stereo Afterburner Boost
    float smooth_boost_ = 0.0f;
    float boost_ignite_env_ = 0.0f;
    float boost_ignite_phase_ = 0.0f;
    float boost_ignite_pitch_ = 1.0f;
    float boost_hp_l_ = 0.0f;
    float boost_lp_l_ = 0.0f;
    float boost_hp_r_ = 0.0f;
    float boost_lp_r_ = 0.0f;
    float boost_sub_phase_ = 0.0f;
    float boost_jet_phase_ = 0.0f;
    bool prev_boost_audio_on_ = false;

    // Continuous real-time Drift / Powerslide tire-scrub & squeal
    float smooth_drift_ = 0.0f;
    float drift_hp_l_ = 0.0f;
    float drift_lp_l_ = 0.0f;
    float drift_hp_r_ = 0.0f;
    float drift_lp_r_ = 0.0f;
    float drift_squeal_a_ = 0.0f;
    float drift_squeal_b_ = 0.0f;

    // Procedural SFX voices (ball impact, wall/car impact, jump/flip, supersonic, demo, goal, countdown, pickup, UI)
    float impact_env_ = 0.0f;
    float impact_shell_env_ = 0.0f;
    float impact_phase_ = 0.0f;
    float impact_shell_a_ = 0.0f;
    float impact_shell_b_ = 0.0f;
    float impact_str_ = 0.5f;
    float impact_gain_ = 1.0f;
    float impact_pitch_ = 1.0f;
    float impact_pan_ = 0.0f;
    float impact_lp_ = 0.0f;

    float wall_env_ = 0.0f;
    float wall_clank_env_ = 0.0f;
    float wall_phase_a_ = 0.0f;
    float wall_phase_b_ = 0.0f;
    float wall_phase_c_ = 0.0f;
    float wall_gain_ = 0.8f;
    float wall_pitch_ = 1.0f;
    float wall_pan_ = 0.0f;
    float wall_lp_ = 0.0f;
    float wall_hp_ = 0.0f;
    bool wall_is_car_ = false;

    float jump_env_ = 0.0f;
    bool jump_flip_mode_ = false;
    float jump_phase_ = 0.0f;
    float jump_pitch_ = 1.0f;
    float jump_gain_ = 0.88f;
    float jump_lp_l_ = 0.0f;
    float jump_lp_r_ = 0.0f;

    float goal_env_ = 0.0f;
    float goal_t_ = 0.0f;
    float goal_pan_ = 0.0f;
    float goal_sub_phase_ = 0.0f;
    float goal_phase_a_ = 0.0f;
    float goal_phase_b_ = 0.0f;
    float goal_phase_c_ = 0.0f;
    float goal_phase_d_ = 0.0f;
    float goal_crowd_lp_l_ = 0.0f;
    float goal_crowd_hp_l_ = 0.0f;
    float goal_crowd_lp_r_ = 0.0f;
    float goal_crowd_hp_r_ = 0.0f;

    float demo_env_ = 0.0f;
    float demo_phase_ = 0.0f;
    float demo_pitch_ = 1.0f;
    float demo_gain_ = 1.0f;
    float demo_pan_ = 0.0f;
    float demo_lp_l_ = 0.0f;
    float demo_lp_r_ = 0.0f;

    // Spatialized nearby opponent/teammate engine & boost
    float nearby_eng_phase_ = 0.0f;
    float nearby_boost_lp_ = 0.0f;
    float nearby_boost_hp_ = 0.0f;
    float smooth_nearby_gain_ = 0.0f;

    float super_env_ = 0.0f;
    float super_phase_ = 0.0f;
    float super_pitch_ = 1.0f;
    float super_lp_ = 0.0f;

    float beep_env_ = 0.0f;
    bool beep_is_go_ = false;
    float beep_phase_a_ = 0.0f;
    float beep_phase_b_ = 0.0f;
    float beep_phase_c_ = 0.0f;

    float pickup_env_ = 0.0f;
    float pickup_t_ = 0.0f;
    bool pickup_is_large_ = false;
    float pickup_pitch_ = 1.0f;
    float pickup_gain_ = 0.82f;
    float pickup_phase_a_ = 0.0f;
    float pickup_phase_b_ = 0.0f;

    UiSound ui_active_ = UiSound::None;
    float ui_t_ = 0.0f;
    float ui_dur_ = 0.0f;
    float ui_phase_a_ = 0.0f;
    float ui_phase_b_ = 0.0f;
    float ui_pitch_ = 1.0f;
    float ui_gain_ = 0.8f;
    float ui_lp_ = 0.0f;

    // Edge-tracking inside UpdateFromFrame (main thread only)
    bool prev_has_jumped_ = false;
    bool prev_has_double_jumped_ = false;
    bool prev_supersonic_ = false;
    bool prev_goal_scored_ = false;
    int prev_countdown_sec_ = -1;
    MatchPhase prev_phase_ = MatchPhase::MainMenu;
    std::array<RumbleItem, cfg::MAX_CARS> prev_rumble_fx_{};
    bool prev_human_on_ground_ = true;
    float prev_human_vel_z_ = 0.0f;

    // Additional procedural voices: Last 10s, Match End Buzzer, Rumble FX, Heavy Landing
    float rumble_env_ = 0.0f;
    float rumble_t_ = 0.0f;
    float rumble_pan_ = 0.0f;
    float rumble_gain_ = 1.0f;
    float rumble_phase_a_ = 0.0f;
    float rumble_phase_b_ = 0.0f;
    float rumble_lp_ = 0.0f;
    RumbleItem rumble_fx_kind_ = RumbleItem::None;

    float buzzer_env_ = 0.0f;
    float buzzer_t_ = 0.0f;
    float buzzer_phase_a_ = 0.0f;
    float buzzer_phase_b_ = 0.0f;

    float land_env_ = 0.0f;
    float land_phase_ = 0.0f;
    float land_pan_ = 0.0f;
    float land_gain_ = 1.0f;
    float land_lp_ = 0.0f;
};

} // namespace rl
