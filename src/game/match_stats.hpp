#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"

#include <array>
#include <cstdint>

namespace rl {

class PhysicsWorld;

class MatchStatsTracker {
public:
    void Reset() noexcept;
    void OnKickoffReset() noexcept;

    void PreStep(const PhysicsWorld& world) noexcept;

    void PostStep(
        const MatchConfig& cfg,
        MatchState& state,
        PhysicsWorld& world,
        StepEvents& ev,
        float dt) noexcept;

    void TickCallouts(MatchState& state, float dt) noexcept;

private:
    static void PushCallout(
        MatchState& state,
        StepEvents& ev,
        PlayCalloutType type,
        uint8_t car_id,
        Team team,
        float ttl_sec,
        uint32_t tick) noexcept;

    std::array<float, cfg::MAX_CARS> shot_cd_{};
    std::array<float, cfg::MAX_CARS> save_cd_{};
    std::array<float, cfg::MAX_CARS> aerial_cd_{};

    Vec3 pre_step_ball_pos_{};
    Vec3 pre_step_ball_vel_{};
    bool pre_step_has_touch_ = false;
    Team pre_step_touch_team_ = Team::Blue;

    Vec3 prev_post_ball_pos_{};
    Vec3 prev_post_ball_vel_{};
    bool has_prev_post_ = false;

    bool has_prev_touch_ = false;
    Team prev_touch_team_ = Team::Blue;
    float time_since_touch_ = 999.0f;
};

} // namespace rl
