#pragma once

#include "ai/difficulty_profile.hpp"
#include "core/types.hpp"

namespace rl {

class PhysicsWorld;

enum class MechanicType : uint8_t {
    None = 0,
    Speedflip,
    FastAerial,
    HalfFlip,
    WaveDash,
    Dribble,
    Flick,
    FrontFlipDrive,
    LowHopShot,
    FlipReset
};

struct MechanicState {
    MechanicType active = MechanicType::None;
    float elapsed = 0.0f;
    float duration = 0.0f;
    float side = 1.0f; // +1 right, -1 left
    Vec3 target_pos{};
    float target_time = 0.0f;
    bool sub_stage_done = false;

    void Reset() noexcept {
        active = MechanicType::None;
        elapsed = 0.0f;
        duration = 0.0f;
        side = 1.0f;
        target_pos = Vec3::Zero();
        target_time = 0.0f;
        sub_stage_done = false;
    }
};

struct InterceptCandidate {
    bool valid = false;
    bool is_aerial = false;
    bool is_redirect = false;
    Vec3 ball_pos{};
    Vec3 intercept_pos{};
    Vec3 hit_dir{};
    float time_offset = 0.0f;
    float score = -1e9f;
};

// Evaluates candidate timestamps in `prediction` (zero allocations) to find the
// best ground/aerial/redirect intercept for `car` attacking `target_goal_pos`.
[[nodiscard]] InterceptCandidate FindBestIntercept(
    const CarState& car,
    const BallPrediction& prediction,
    const Vec3& target_goal_pos,
    const Vec3& own_goal_pos,
    const DifficultyProfile& profile,
    const PhysicsWorld* world = nullptr) noexcept;

// Checks if the car currently has a dribble opportunity (ball resting on/near roof).
[[nodiscard]] bool CanDribbleBall(const CarState& car, const BallState& ball) noexcept;

// Starts a mechanic if preconditions are satisfied; returns true if started.
bool TryStartSpeedflip(MechanicState& state, const CarState& car, const Vec3& target_pos) noexcept;
bool TryStartFastAerial(MechanicState& state, const CarState& car, const Vec3& intercept_pos, float time_offset) noexcept;
bool TryStartHalfFlip(MechanicState& state, const CarState& car, const Vec3& target_pos) noexcept;
bool TryStartWaveDash(MechanicState& state, const CarState& car, const Vec3& target_pos) noexcept;
bool TryStartFlick(MechanicState& state, const CarState& car, float side) noexcept;
bool TryStartFrontFlip(MechanicState& state, const CarState& car, float side = 0.0f) noexcept;
bool TryStartLowHopShot(MechanicState& state,
                        const CarState& car,
                        const Vec3& target_pos,
                        float time_offset) noexcept;
bool TryStartFlipReset(MechanicState& state,
                       const CarState& car,
                       const Vec3& ball_pos,
                       const Vec3& opp_goal_pos,
                       bool is_beach_ball = false) noexcept;

// Steps the active mechanic; returns true while mechanic controls `out`.
bool StepActiveMechanic(MechanicState& state,
                        const CarState& car,
                        const BallState& ball,
                        const Vec3& opp_goal_pos,
                        const DifficultyProfile& profile,
                        float dt,
                        CarInput& out) noexcept;

// Computes roof-carry dribble input when in dribble possession.
void ComputeDribbleInput(const CarState& car,
                         const BallState& ball,
                         const Vec3& opp_goal_pos,
                         const DifficultyProfile& profile,
                         CarInput& out) noexcept;

} // namespace rl
