#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"

#include <array>
#include <cstdint>

namespace rl {

class PhysicsWorld;

class RumbleMode {
public:
    static constexpr float kPlungerDuration = 1.5f;
    static constexpr float kPlungerRange = 2500.0f;
    static constexpr float kGrappleDuration = 1.5f;
    static constexpr float kGrappleRange = 3500.0f;
    static constexpr float kHaymakerRange = 1200.0f;
    static constexpr float kHaymakerImpulse = 2150.0f;
    static constexpr float kSpikesDuration = 5.0f;
    static constexpr float kMagnetizerDuration = 6.0f;
    static constexpr float kMagnetizerRange = 1350.0f;
    static constexpr float kFreezeDuration = 3.0f;
    static constexpr float kTargetCarRange = 3500.0f;
    static constexpr float kDisruptorDuration = 5.0f;
    static constexpr float kBootImpulse = 2000.0f;
    static constexpr float kPowerHitterDuration = 10.0f;

    void Reset(const MatchConfig& cfg, MatchState& state) noexcept;
    void OnGoalReset(MatchState& state, PhysicsWorld& world) noexcept;

    // Runs recharge timers, processes use_item activations, and applies active
    // Rumble forces/effects before PhysicsWorld::Step.
    void PreStep(
        MatchState& state,
        PhysicsWorld& world,
        const std::array<CarInput, cfg::MAX_CARS>& inputs,
        float dt = cfg::DT) noexcept;

    // Checks post-step events (ball touch during Spikes or GrapplingHook early finish).
    void PostStep(MatchState& state, PhysicsWorld& world) noexcept;

    [[nodiscard]] RumbleItem ActiveItemForCar(uint8_t car_idx) const noexcept {
        return (car_idx < cfg::MAX_CARS) ? active_items_[car_idx] : RumbleItem::None;
    }

private:
    [[nodiscard]] RumbleItem NextRandomItem() noexcept;
    [[nodiscard]] int8_t FindTargetOpponent(uint8_t car_idx, const PhysicsWorld& world) const noexcept;
    bool TryActivateItem(
        uint8_t car_idx,
        RumbleCarSlot& slot,
        PhysicsWorld& world) noexcept;
    void UpdateActiveItem(
        uint8_t car_idx,
        RumbleCarSlot& slot,
        PhysicsWorld& world,
        float dt) noexcept;
    void RefreshDisruptorFlags(const MatchState& state, PhysicsWorld& world) const noexcept;

    uint32_t rng_state_ = 1337u;
    std::array<RumbleItem, cfg::MAX_CARS> active_items_{};
    std::array<bool, cfg::MAX_CARS> prev_use_item_{};
};

} // namespace rl
