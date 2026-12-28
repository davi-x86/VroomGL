#pragma once

#include "ai/difficulty_profile.hpp"
#include "ai/mechanics.hpp"
#include "core/types.hpp"

#include <cstdint>

namespace rl {

class PhysicsWorld;

enum class TacticalRole : uint8_t {
    OnBallAttacker = 0,
    SecondManSupport,
    BackpostDefender,
    ShadowDefender,
    HeatseekerSave,
    HeatseekerRedirect,
    SpikesCarrier
};

struct TacticalDecision {
    TacticalRole role = TacticalRole::OnBallAttacker;
    Vec3 target_pos{};
    float target_speed = cfg::CAR_MAX_SPEED;
    bool allow_boost = true;
    bool is_aerial = false;
    bool is_kickoff = false;
    bool want_speedflip = false;
    bool want_fast_aerial = false;
    bool want_halfflip = false;
    bool want_wavedash = false;
    bool want_dribble = false;
    bool want_flick = false;
    bool want_frontflip = false;
    bool want_low_hop_shot = false;
    bool want_flip_reset = false;
    bool use_rumble_item = false;
    float intercept_time = 0.5f;
};

[[nodiscard]] Vec3 GetGoalPos(Team team) noexcept;

[[nodiscard]] TacticalRole AssignTeamRole(
    uint8_t car_index,
    const PhysicsWorld& world,
    const MatchState& match,
    const BallPrediction& prediction) noexcept;

// Finds a boost pad along/near the current route, preferring small 12% pads on
// rotation lanes and large 100% pads only when safe or low-boost.
[[nodiscard]] bool SelectBoostPadAlongRoute(
    const CarState& car,
    const Vec3& route_target,
    TacticalRole role,
    const PhysicsWorld& world,
    const DifficultyProfile& profile,
    Vec3& out_pad_pos) noexcept;

// Decides whether to activate the held Rumble item right now.
[[nodiscard]] bool ShouldActivateRumbleItem(
    uint8_t car_index,
    const CarState& car,
    const BallState& ball,
    const PhysicsWorld& world,
    const MatchState& match,
    const DifficultyProfile* profile = nullptr,
    const BallPrediction* prediction = nullptr) noexcept;

// Main tactical planner producing a target pose/speed & mechanic triggers.
[[nodiscard]] TacticalDecision PlanTactics(
    uint8_t car_index,
    const CarState& car,
    const BallState& delayed_ball,
    const PhysicsWorld& world,
    const MatchState& match,
    const BallPrediction& prediction,
    const DifficultyProfile& profile) noexcept;

} // namespace rl
