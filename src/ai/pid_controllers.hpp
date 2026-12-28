#pragma once

#include "ai/difficulty_profile.hpp"
#include "core/types.hpp"

namespace rl {

class PhysicsWorld;

// Computes ground driving inputs (throttle, steer, handbrake, boost) to arrive
// at `target_pos` with desired speed, respecting curvature & powerslide turn rules.
void ComputeGroundDriveInput(const CarState& car,
                             const Vec3& target_pos,
                             float target_speed,
                             bool allow_boost,
                             const DifficultyProfile& profile,
                             CarInput& out) noexcept;

// Computes PD aerial attitude control (pitch, yaw, roll) to align the car's
// forward vector with `desired_forward` and roof up vector with `desired_up`.
void ComputeAerialAttitudeInput(const CarState& car,
                                const Vec3& desired_forward,
                                const Vec3& desired_up,
                                CarInput& out) noexcept;

// Computes full aerial flight input (pitch, yaw, roll, boost duty-cycle) to
// intercept a moving target point at `time_remaining` seconds.
void ComputeAerialBoostFlightInput(const CarState& car,
                                  const Vec3& intercept_pos,
                                  float time_remaining,
                                  const Vec3& desired_up,
                                  const DifficultyProfile& profile,
                                  CarInput& out) noexcept;

// Computes angle error (radians) between car forward and horizontal target direction.
[[nodiscard]] float ComputeSignedSteerAngle(const CarState& car, const Vec3& target_pos) noexcept;

// Returns the nearest arena wall/floor inward surface normal for clean landing alignment.
[[nodiscard]] Vec3 ComputeNearestSurfaceNormal(const CarState& car, const PhysicsWorld& world) noexcept;

} // namespace rl
