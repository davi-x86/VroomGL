#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"

#include <array>
#include <cstdint>

namespace rl {

void InitDefaultBoostPads(std::array<BoostPadState, cfg::NUM_BOOST_PADS>& pads) noexcept;

void StepBoostPads(
    std::array<BoostPadState, cfg::NUM_BOOST_PADS>& pads,
    std::array<CarState, cfg::MAX_CARS>& cars,
    uint8_t num_cars,
    float dt,
    StepEvents& events) noexcept;

} // namespace rl
