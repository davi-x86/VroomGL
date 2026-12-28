#include "physics/boost_pads.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

void InitDefaultBoostPads(std::array<BoostPadState, cfg::NUM_BOOST_PADS>& pads) noexcept {
    constexpr std::array<Vec3, 6> kLargeCoords = {{
        {-3072.0f, -4096.0f, 73.0f},
        { 3072.0f, -4096.0f, 73.0f},
        {-3584.0f,     0.0f, 73.0f},
        { 3584.0f,     0.0f, 73.0f},
        {-3072.0f,  4096.0f, 73.0f},
        { 3072.0f,  4096.0f, 73.0f}
    }};

    constexpr std::array<Vec3, 28> kSmallCoords = {{
        {    0.0f, -4240.0f, 70.0f},
        {-1792.0f, -4184.0f, 70.0f},
        { 1792.0f, -4184.0f, 70.0f},
        { -940.0f, -3308.0f, 70.0f},
        {  940.0f, -3308.0f, 70.0f},
        {    0.0f, -2816.0f, 70.0f},
        {-3584.0f, -2484.0f, 70.0f},
        { 3584.0f, -2484.0f, 70.0f},
        {-1788.0f, -2300.0f, 70.0f},
        { 1788.0f, -2300.0f, 70.0f},
        {-2048.0f, -1036.0f, 70.0f},
        { 2048.0f, -1036.0f, 70.0f},
        {-1024.0f,     0.0f, 70.0f},
        { 1024.0f,     0.0f, 70.0f},
        {    0.0f, -1024.0f, 70.0f},
        {    0.0f,  1024.0f, 70.0f},
        {-2048.0f,  1036.0f, 70.0f},
        { 2048.0f,  1036.0f, 70.0f},
        {-1788.0f,  2300.0f, 70.0f},
        { 1788.0f,  2300.0f, 70.0f},
        {-3584.0f,  2484.0f, 70.0f},
        { 3584.0f,  2484.0f, 70.0f},
        {    0.0f,  2816.0f, 70.0f},
        { -940.0f,  3308.0f, 70.0f},
        {  940.0f,  3308.0f, 70.0f},
        {-1792.0f,  4184.0f, 70.0f},
        { 1792.0f,  4184.0f, 70.0f},
        {    0.0f,  4240.0f, 70.0f}
    }};

    int idx = 0;
    for (const Vec3& p : kLargeCoords) {
        pads[idx++] = BoostPadState{p, true, true, 0.0f};
    }
    for (const Vec3& p : kSmallCoords) {
        pads[idx++] = BoostPadState{p, false, true, 0.0f};
    }
}

void StepBoostPads(
    std::array<BoostPadState, cfg::NUM_BOOST_PADS>& pads,
    std::array<CarState, cfg::MAX_CARS>& cars,
    uint8_t num_cars,
    float dt,
    StepEvents& events) noexcept {
    const uint8_t count = std::min<uint8_t>(num_cars, cfg::MAX_CARS);

    for (size_t pi = 0; pi < pads.size(); ++pi) {
        BoostPadState& pad = pads[pi];
        if (!pad.is_active) {
            pad.cooldown_timer -= dt;
            if (pad.cooldown_timer <= 0.0f) {
                pad.is_active = true;
                pad.cooldown_timer = 0.0f;
            }
            continue;
        }

        const float radius = pad.is_large ? cfg::BOOST_PAD_LARGE_RADIUS : cfg::BOOST_PAD_SMALL_RADIUS;
        const float radius_sq = radius * radius;

        for (uint8_t ci = 0; ci < count; ++ci) {
            CarState& car = cars[ci];
            if (car.is_demolished || car.boost >= cfg::CAR_BOOST_MAX - 1e-4f) {
                continue;
            }
            if (car.pos.z < 0.0f || car.pos.z > cfg::BOOST_PAD_PICKUP_HEIGHT) {
                continue;
            }
            const float dx = car.pos.x - pad.pos.x;
            const float dy = car.pos.y - pad.pos.y;
            if ((dx * dx + dy * dy) <= radius_sq) {
                const float gain = pad.is_large ? cfg::BOOST_PAD_LARGE_AMOUNT : cfg::BOOST_PAD_SMALL_AMOUNT;
                car.boost = std::min(cfg::CAR_BOOST_MAX, car.boost + gain);
                pad.is_active = false;
                pad.cooldown_timer = pad.is_large
                    ? cfg::BOOST_PAD_LARGE_COOLDOWN
                    : cfg::BOOST_PAD_SMALL_COOLDOWN;

                if (events.num_boost_pickups < events.boost_pickups.size()) {
                    events.boost_pickups[events.num_boost_pickups++] = StepEvents::BoostPickupEvent{
                        car.id,
                        static_cast<uint8_t>(pi),
                        pad.is_large
                    };
                }
                break;
            }
        }
    }
}

} // namespace rl
