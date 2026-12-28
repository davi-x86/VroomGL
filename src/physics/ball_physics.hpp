#pragma once

#include "core/interfaces.hpp"
#include "core/types.hpp"
#include "physics/arena.hpp"

namespace rl {

inline constexpr float kBeachBallRadiusScale = 1.35f;
inline constexpr float kBeachBallGravityScale = 0.72f; // -468 uu/s^2 (always > max lift)
inline constexpr float kBeachBallAirDrag = 0.10f;      // Light & snappy flight speed (doesn't stall out)
inline constexpr float kBeachBallMaxSpeed = 4800.0f;
inline constexpr float kBeachBallMaxAngSpeed = 7.2f;
inline constexpr float kBeachBallMagnusXY = 0.095f;
inline constexpr float kBeachBallMagnusZ = 0.014f;
inline constexpr float kBeachBallMaxMagnusXY = 1050.0f;
inline constexpr float kBeachBallMaxLiftZ = 210.0f;    // Backspin floats gently, NEVER overpowers gravity
inline constexpr float kBeachBallMaxDropZ = 240.0f;    // Topspin dips cleanly downward
inline constexpr float kBeachBallSpinDrag = 0.28f;     // Spin decays organically in air
inline constexpr float kBeachBallRestitution = 0.84f;

[[nodiscard]] constexpr float EffectiveBallRadius(const BallState& ball) noexcept {
    return ball.is_beach_ball ? (cfg::BALL_RADIUS * kBeachBallRadiusScale) : cfg::BALL_RADIUS;
}

[[nodiscard]] constexpr float EffectiveBallRadius(bool is_beach_ball) noexcept {
    return is_beach_ball ? (cfg::BALL_RADIUS * kBeachBallRadiusScale) : cfg::BALL_RADIUS;
}

// Declared in core/interfaces.hpp:
// [[nodiscard]] Vec3 ComputeHeatseekerAccel(const BallState& ball, const HeatseekerState& hs);

bool ResolveBallArenaCollision(
    BallState& ball,
    const Arena& arena,
    StepEvents* events = nullptr) noexcept;

void StepBall(
    BallState& ball,
    const Arena& arena,
    float dt,
    StepEvents* events = nullptr) noexcept;

} // namespace rl
