#pragma once

#include "core/types.hpp"

namespace rl {

class Arena;
class ReplayRingBuffer;
class PhysicsWorld;

class IAIController {
public:
    virtual ~IAIController() = default;
    virtual void Reset() = 0;
    virtual CarInput ComputeInput(
        uint8_t car_index,
        const PhysicsWorld& world,
        const MatchState& match,
        const BallPrediction& prediction,
        BotDifficulty difficulty) = 0;
};

// Pure stateless Heatseeker homing acceleration shared by BallPhysics,
// BallPredictor (M2), and HeatseekerMode (M3). Defined in ball_physics.cpp.
[[nodiscard]] Vec3 ComputeHeatseekerAccel(const BallState& ball, const HeatseekerState& hs);

} // namespace rl
