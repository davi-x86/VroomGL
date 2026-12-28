#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"
#include "physics/arena.hpp"

#include <array>
#include <cstdint>

namespace rl {

bool ResolveCarArenaCollision(CarState& car, const Arena& arena) noexcept;

bool ResolveCarBallCollision(
    CarState& car,
    BallState& ball,
    StepEvents* events,
    bool record_event,
    Vec3* out_extra_ball_impulse = nullptr) noexcept;

bool ResolveCarCarCollision(
    CarState& a,
    CarState& b,
    BallState& ball,
    StepEvents* events) noexcept;

void ResolveWorldCollisions(
    std::array<CarState, cfg::MAX_CARS>& cars,
    uint8_t num_cars,
    BallState& ball,
    const Arena& arena,
    StepEvents& events) noexcept;

} // namespace rl
