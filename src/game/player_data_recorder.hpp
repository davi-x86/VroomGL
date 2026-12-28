#pragma once

#include "bridge/rl_obs_builder.hpp"
#include "core/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace rl {

class PhysicsWorld;

// 256-byte fixed record capturing BOTH human and bot cars + events + retroactive goal outcome.
struct PlayerDataSample {
    std::array<float, nn::kCanonicalObsDim> obs{}; // 208 B
    std::array<float, 8> act{};                    // 32 B: throttle,steer,pitch,yaw,roll,jump,boost,hb
    uint32_t match_tick = 0u;                      // 4 B
    uint16_t segment_id = 0u;                      // 2 B (kickoff-to-goal segment)
    uint8_t car_id = 0u;                           // 1 B
    uint8_t flags = 0u;                            // 1 B: bit0=human, bit1=orange, bit2=touch, bit3=boost
    uint8_t difficulty = 255u;                     // 1 B: 0..8 bot diff, 255=human
    int8_t segment_outcome = 0;                    // 1 B: +1 team scored, -1 team conceded, 0 neutral
    int16_t reserved = 0;                          // 2 B
    float touch_impulse = 0.0f;                    // 4 B
};
static_assert(sizeof(PlayerDataSample) == 256u, "PlayerDataSample must be 256 bytes");

// Lightweight zero-alloc-in-hot-loop full-match recorder (human + all bots + goal outcomes).
// Saves binary RLPD v2 files under replays/player_data/ when a session ends.
class PlayerDataRecorder {
public:
    static constexpr uint32_t kMagic = 0x44504C52u; // "RLPD" little-endian
    static constexpr uint32_t kVersion = 2u;
    static constexpr uint32_t kDefaultTickStride = 4u; // 30 Hz + instant jump edges
    static constexpr size_t kMaxSessionSamples = 65536u; // ~16 MB (full 5-min 3v3 match, zero hot-loop allocs)

    PlayerDataRecorder() = default;

    void BeginSession(GameMode mode, uint8_t team_size) noexcept;

    // Call right BEFORE world_.Step() during ActivePlay to capture all cars' obs + inputs.
    void RecordMatchTick(
        const PhysicsWorld& world,
        const std::array<CarInput, cfg::MAX_CARS>& inputs,
        const std::array<BotDifficulty, cfg::MAX_CARS>& difficulties,
        uint8_t human_car_id,
        bool human_controlled,
        uint32_t tick_count) noexcept;

    // Call right AFTER world_.Step() to attach touches, boost pickups, and retroactive goal outcomes.
    void OnPostStepEvents(const StepEvents& events) noexcept;

    void FlushToDisk() noexcept;

    [[nodiscard]] size_t SampleCount() const noexcept { return samples_.size(); }
    [[nodiscard]] bool IsActive() const noexcept { return active_; }

private:
    std::vector<PlayerDataSample> samples_{};
    std::array<bool, cfg::MAX_CARS> prev_jump_{};
    std::array<bool, cfg::MAX_CARS> pending_touch_{};
    std::array<bool, cfg::MAX_CARS> pending_boost_{};
    std::array<float, cfg::MAX_CARS> pending_impulse_{};
    GameMode mode_ = GameMode::Soccar;
    uint8_t team_size_ = 1u;
    uint16_t segment_id_ = 0u;
    size_t segment_start_idx_ = 0u;
    bool active_ = false;
    bool has_user_input_ = false;
};

} // namespace rl
