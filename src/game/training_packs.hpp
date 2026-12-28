#pragma once

#include "core/types.hpp"

#include <cstdint>

namespace rl {

class PhysicsWorld;

struct TrainingShotSpec {
    const char* name = "";
    Vec3 car_pos{};
    float car_yaw = 0.0f;
    Vec3 car_vel{};
    Vec3 ball_pos{};
    Vec3 ball_vel{};
    Vec3 ball_ang_vel{};
    float time_limit_sec = 10.0f;
};

[[nodiscard]] const char* TrainingCategoryName(TrainingPackCategory cat) noexcept;
[[nodiscard]] uint8_t GetTrainingShotCount(TrainingPackCategory cat) noexcept;
[[nodiscard]] const TrainingShotSpec& GetTrainingShot(TrainingPackCategory cat, uint8_t index) noexcept;

class TrainingPackRunner {
public:
    void StartPack(TrainingPackCategory cat, MatchState& state, PhysicsWorld& world) noexcept;
    void ResetPack(MatchState& state, PhysicsWorld& world) noexcept;
    void LoadShot(uint8_t index, MatchState& state, PhysicsWorld& world) noexcept;

    void Update(
        MatchState& state,
        PhysicsWorld& world,
        const StepEvents& ev,
        float dt) noexcept;

    void NextShot(MatchState& state, PhysicsWorld& world) noexcept;
    void PrevShot(MatchState& state, PhysicsWorld& world) noexcept;
    void ResetCurrentShot(MatchState& state, PhysicsWorld& world) noexcept;
};

} // namespace rl
