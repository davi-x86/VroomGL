#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"

#include <cstdint>

namespace rl {

class PhysicsWorld;

class BallPredictor {
public:
    void Invalidate() noexcept;

    void Update(const PhysicsWorld& world,
                const HeatseekerState& hs,
                int32_t num_steps = cfg::BALL_PREDICTION_STEPS) noexcept;

    [[nodiscard]] const BallPrediction& GetPrediction() const noexcept {
        return prediction_;
    }

private:
    BallPrediction prediction_{};
    bool valid_ = false;
    uint32_t last_tick_ = 0;
    int32_t last_steps_ = 0;
    Vec3 last_ball_pos_{};
    Vec3 last_ball_vel_{};
    Vec3 last_ball_ang_vel_{};
    Vec3 last_carrier_vel_{};
    bool last_ball_touched_ = false;
    bool last_ball_frozen_ = false;
    int8_t last_spiked_by_car_id_ = -1;
    bool last_ball_beach_ = false;
    bool last_hs_active_ = false;
    Team last_hs_target_ = Team::Orange;
    float last_hs_speed_ = 0.0f;
    int32_t last_hs_touch_count_ = 0;
    int32_t last_hs_backboard_saves_ = 0;
};

} // namespace rl
