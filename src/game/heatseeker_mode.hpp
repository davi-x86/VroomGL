#pragma once

#include "core/types.hpp"

namespace rl {

class PhysicsWorld;

class HeatseekerMode {
public:
    // Exact RocketSim (MIT) RLConst::Heatseeker constants
    static constexpr float kBaseTargetSpeed = 2900.0f;      // INITIAL_TARGET_SPEED
    static constexpr float kSpeedPerTouch = 85.0f;          // TARGET_SPEED_INCREMENT
    static constexpr float kSpeedPerSave = 85.0f;           // TARGET_SPEED_INCREMENT (backboard bounce)
    static constexpr float kMaxSeekSpeed = 4600.0f;         // MAX_SPEED
    static constexpr float kMinSpeedupInterval = 1.0f;      // MIN_SPEEDUP_INTERVAL
    static constexpr float kTargetY = 5120.0f;              // TARGET_Y
    static constexpr float kTargetZ = 320.0f;               // TARGET_Z
    static constexpr float kHorizontalBlend = 1.45f;        // HORIZONTAL_BLEND
    static constexpr float kVerticalBlend = 0.78f;          // VERTICAL_BLEND
    static constexpr float kSpeedBlend = 0.30f;             // SPEED_BLEND
    static constexpr float kMaxTurnPitch = 7000.0f * 3.14159265358979323846f / 32768.0f;

    void Reset(MatchState& state) noexcept;
    void OnGoalReset(MatchState& state, PhysicsWorld& world) noexcept;

    void PreStep(MatchState& state, PhysicsWorld& world) noexcept;
    void PostStep(MatchState& state, PhysicsWorld& world) noexcept;

    // Exact RocketSim Heatseeker spawn (flipped for Orange team):
    //   BALL_START_POS = (-1000, -2220, 92.75)
    //   BALL_START_VEL = (0, -65, 650)
    void SetupSpawn(PhysicsWorld& world, Team conceding_team) noexcept;

private:
    static void UpdateEscalation(HeatseekerState& hs) noexcept;
    void ApplyRocketSimHomingStep(const HeatseekerState& hs, PhysicsWorld& world) noexcept;

    float time_since_hit_ = 10.0f;
    float y_target_dir_ = 0.0f; // 0 = inactive until first touch, +1 = Orange goal, -1 = Blue goal
};

} // namespace rl
