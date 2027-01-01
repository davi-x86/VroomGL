#pragma once

#include "core/types.hpp"

#if defined(GEKKO) || defined(VROOM_NO_TELEMETRY)

#include <array>
#include <cstddef>
#include <cstdint>

namespace rl {

class PhysicsWorld;

// Console/no-telemetry stub: zero memory overhead, zero disk I/O.
class PlayerDataRecorder {
public:
    PlayerDataRecorder() noexcept = default;
    void BeginSession(GameMode, uint8_t) noexcept {}
    void RecordMatchTick(const PhysicsWorld&, const MatchState&,
                         const std::array<CarInput, cfg::MAX_CARS>&,
                         const std::array<BotDifficulty, cfg::MAX_CARS>&,
                         uint8_t, bool, uint32_t) noexcept {}
    void OnPostStepEvents(const StepEvents&, const MatchState&) noexcept {}
    void FlushToDisk() noexcept {}
    [[nodiscard]] size_t SampleCount() const noexcept { return 0; }
    [[nodiscard]] bool IsActive() const noexcept { return false; }
};

} // namespace rl

#else

#include "bridge/rl_obs_builder.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace rl {

class PhysicsWorld;

// 320-byte fixed record (RLPD v3) capturing human & bot cars, full match context,
// all 34 boost pads, ball spin, play callouts, demos, backboard hits, and retroactive goal info.
// Prefix [0..255] keeps obs[52], act[8], match_tick, segment_id, car_id, flags, difficulty,
// segment_outcome, and touch_impulse at the exact same offsets as RLPD v2.
struct PlayerDataSample {
    std::array<float, nn::kCanonicalObsDim> obs{}; // [0..207]   208 B
    std::array<float, 8> act{};                    // [208..239]  32 B: throttle,steer,pitch,yaw,roll,jump,boost,hb
    uint32_t match_tick = 0u;                      // [240..243]   4 B
    uint16_t segment_id = 0u;                      // [244..245]   2 B (kickoff-to-goal segment)
    uint8_t car_id = 0u;                           // [246]        1 B
    uint8_t flags = 0u;                            // [247]        1 B: b0=human,b1=orange,b2=touch,b3=boost_any,b4=boost_large,b5=goal_tick,b6=overtime,b7=jumping
    uint8_t difficulty = 255u;                     // [248]        1 B: 0..8 bot diff, 255=human
    int8_t segment_outcome = 0;                    // [249]        1 B: +1 team scored, -1 team conceded, 0 neutral
    uint16_t flags2 = 0u;                          // [250..251]   2 B: b0=flipped,b1=dbl_jmp,b2=supersonic,b3=on_ground,b4=has_flip,b5=demo_victim,b6=demo_attacker,b7=own_goal,b8=kickoff_win,b9=backboard_hit,b10=neural_active
    float touch_impulse = 0.0f;                    // [252..255]   4 B

    // --- RLPD v3 rich telemetry tail (64 B) ---
    uint64_t boost_pads_mask = 0ull;               // [256..263]   8 B: all 34 boost pads active bitmask
    float time_remaining = 0.0f;                   // [264..267]   4 B: match clock (seconds)
    uint32_t callout_mask = 0u;                    // [268..271]   4 B: bitmask (1 << PlayCalloutType) since last sample
    std::array<float, 3> ball_ang_vel{};           // [272..283]  12 B: ball spin (rad/s)
    float last_goal_speed_kmh = 0.0f;              // [284..287]   4 B: back-filled on goal for segment
    float car_speed_kmh = 0.0f;                    // [288..291]   4 B: current car speed (km/h)
    float air_time = 0.0f;                         // [292..295]   4 B: air_time_since_jump (s)
    float backboard_hit_speed = 0.0f;              // [296..299]   4 B: max backboard bounce speed since last sample
    float handbrake_val = 0.0f;                    // [300..303]   4 B: analog powerslide [0, 1]
    int16_t blue_score = 0;                        // [304..305]   2 B
    int16_t orange_score = 0;                      // [306..307]   2 B
    uint8_t demo_count = 0u;                       // [308]        1 B: cumulative car.demos
    uint8_t shots_count = 0u;                      // [309]        1 B: cumulative car.shots
    uint8_t saves_count = 0u;                      // [310]        1 B: cumulative car.saves
    uint8_t goals_count = 0u;                      // [311]        1 B: cumulative car.goals
    int8_t last_touch_car_id = -1;                 // [312]        1 B: ball last touch car id (-1 if none)
    uint8_t match_phase = 0u;                      // [313]        1 B: MatchPhase
    uint8_t touch_count_window = 0u;               // [314]        1 B: touches accumulated since last sample
    uint8_t boost_amount_gained = 0u;              // [315]        1 B: boost gained from pads since last sample (capped 255)
    uint8_t car_team_size = 1u;                    // [316]        1 B: 1, 2, or 3
    uint8_t game_mode = 0u;                        // [317]        1 B: GameMode
    int8_t scorer_car_id = -1;                     // [318]        1 B: back-filled on goal for segment
    uint8_t reserved_u8 = 0u;                      // [319]        1 B
};
static_assert(sizeof(PlayerDataSample) == 320u, "PlayerDataSample (RLPD v3) must be 320 bytes");

// Lightweight zero-alloc-in-hot-loop full-match recorder (human + all bots + rich telemetry).
// Saves binary RLPD v3 files under replays/player_data/ when a session ends.
class PlayerDataRecorder {
public:
    static constexpr uint32_t kMagic = 0x44504C52u; // "RLPD" little-endian
    static constexpr uint32_t kVersion = 3u;
    static constexpr uint32_t kDefaultTickStride = 4u; // 30 Hz + instant jump/touch/demo/callout/big-pad edges
    static constexpr size_t kMaxSessionSamples = 65536u; // ~20 MB (full 5-min 3v3 match, zero hot-loop allocs)

    PlayerDataRecorder() = default;

    void BeginSession(GameMode mode, uint8_t team_size) noexcept;

    // Call right BEFORE world_.Step() during ActivePlay to capture all cars' obs + inputs + context.
    void RecordMatchTick(
        const PhysicsWorld& world,
        const MatchState& state,
        const std::array<CarInput, cfg::MAX_CARS>& inputs,
        const std::array<BotDifficulty, cfg::MAX_CARS>& difficulties,
        uint8_t human_car_id,
        bool human_controlled,
        uint32_t tick_count) noexcept;

    // Call right AFTER world_.Step() and stats_tracker_.PostStep() to attach touches, boost pickups,
    // callouts, demos, backboard hits, and retroactive goal outcomes/speeds.
    void OnPostStepEvents(const StepEvents& events, const MatchState& state) noexcept;

    void FlushToDisk() noexcept;

    [[nodiscard]] size_t SampleCount() const noexcept { return samples_.size(); }
    [[nodiscard]] bool IsActive() const noexcept { return active_; }

private:
    std::vector<PlayerDataSample> samples_{};
    std::array<bool, cfg::MAX_CARS> prev_jump_{};
    std::array<bool, cfg::MAX_CARS> pending_touch_{};
    std::array<uint8_t, cfg::MAX_CARS> pending_touch_count_{};
    std::array<bool, cfg::MAX_CARS> pending_boost_{};
    std::array<bool, cfg::MAX_CARS> pending_large_boost_{};
    std::array<uint8_t, cfg::MAX_CARS> pending_boost_amount_{};
    std::array<float, cfg::MAX_CARS> pending_impulse_{};
    std::array<uint32_t, cfg::MAX_CARS> pending_callout_mask_{};
    std::array<bool, cfg::MAX_CARS> pending_demo_victim_{};
    std::array<bool, cfg::MAX_CARS> pending_demo_attacker_{};
    bool pending_backboard_hit_ = false;
    float pending_backboard_speed_ = 0.0f;
    GameMode mode_ = GameMode::Soccar;
    uint8_t team_size_ = 1u;
    uint16_t segment_id_ = 0u;
    uint32_t segment_start_tick_ = 0u;
    size_t segment_start_idx_ = 0u;
    bool segment_tick_initialized_ = false;
    bool active_ = false;
    bool has_user_input_ = false;
};

} // namespace rl

#endif // defined(GEKKO) || defined(VROOM_NO_TELEMETRY)
