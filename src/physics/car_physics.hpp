#pragma once

#include "core/types.hpp"
#include "physics/arena.hpp"

namespace rl {

void StepCar(
    CarState& car,
    const CarInput& input,
    bool prev_jump,
    const Arena& arena,
    const BallState& ball,
    float dt) noexcept;

} // namespace rl
