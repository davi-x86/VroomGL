#pragma once

#include "ai/difficulty_profile.hpp"
#include "ai/mechanics.hpp"
#include "ai/tactics.hpp"
#include "core/interfaces.hpp"
#include "core/types.hpp"

#include <array>
#include <cstdint>

namespace rl {

class BotController final : public IAIController {
public:
    BotController() = default;

    void Reset() override;

    CarInput ComputeInput(
        uint8_t car_index,
        const PhysicsWorld& world,
        const MatchState& match,
        const BallPrediction& prediction,
        BotDifficulty difficulty) override;

    // Loads the shared zero-alloc neural policy weights from `path` (or default
    // "artifacts/rl_policy.bin" / "../artifacts/rl_policy.bin" when path == nullptr).
    // Call outside the 120 Hz hot loop (e.g., MatchManager::StartMatch).
    static bool LoadNeuralPolicy(const char* path = nullptr) noexcept;
    static bool LoadNeuralProPolicy(const char* path = nullptr) noexcept;

    // Ensures default neural policy loading has been attempted once.
    static bool EnsureNeuralPolicyLoaded() noexcept;
    static bool EnsureNeuralProPolicyLoaded() noexcept;

    static void ClearNeuralPolicy() noexcept;
    [[nodiscard]] static bool IsNeuralPolicyLoaded() noexcept;
    [[nodiscard]] static bool IsNeuralProPolicyLoaded() noexcept;

    // Exact 52-float canonical symmetric observation builder matching src/bridge/rl_physics_c.cpp.
    static void BuildNeuralObservation(
        uint8_t car_index,
        const PhysicsWorld& world,
        float* out_obs_52) noexcept;

private:
    void ResetNnForesightState() noexcept;

    std::array<BallState, MAX_REACTION_DELAY_TICKS> delay_ring_{};
    int32_t delay_write_ = 0;
    int32_t delay_count_ = 0;
    MechanicState mechanic_{};
    TacticalDecision cached_decision_{};
    uint16_t decision_age_ticks_ = 0;
    bool has_cached_decision_ = false;
    MatchPhase last_phase_ = MatchPhase::MainMenu;
    uint32_t last_tick_seen_ = 0;
    bool has_seen_tick_ = false;
    uint16_t low_speed_ticks_ = 0;
    uint16_t unstick_ticks_ = 0;
    uint16_t unstick_cooldown_ = 0;
    float unstick_throttle_ = -1.0f;
    float unstick_steer_ = 1.0f;
    uint16_t nn_air_jump_hold_ticks_ = 0;
    bool nn_prev_jump_ = false;
    uint8_t nn_skip_counter_ = 0;
    std::array<float, 8> nn_prev_act_8_{};
    CarInput nn_cached_input_{};
    uint32_t nn_rng_state_ = 0xA341316Cu;
    rl::Vec3 nn_opp_prev_vel_{};
    bool nn_has_opp_prev_vel_ = false;
    int8_t nn_prev_opp_id_ = -1;
    bool nn_prev_opp_demolished_ = false;
};

} // namespace rl
