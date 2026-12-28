#include "ai/ball_predictor.hpp"

#include "core/interfaces.hpp"
#include "physics/ball_physics.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

void BallPredictor::Invalidate() noexcept {
    valid_ = false;
    prediction_.valid_tick = 0;
    prediction_.count = 0;
    prediction_.is_beach_ball = false;
    prediction_.is_heatseeker = false;
    prediction_.first_bounce_idx = -1;
    prediction_.backboard_bounce_idx = -1;
    prediction_.goal_crossing_idx = -1;
    prediction_.goal_crossing_team = 0;
}

void BallPredictor::Update(const PhysicsWorld& world,
                           const HeatseekerState& hs,
                           int32_t num_steps) noexcept {
    const int32_t steps = std::clamp(num_steps, 1, cfg::BALL_PREDICTION_STEPS);
    const uint32_t tick = world.TickCount();
    const BallState& src_ball = world.GetBall();
    const bool has_spiked_carrier =
        (src_ball.spiked_by_car_id >= 0) &&
        (static_cast<uint8_t>(src_ball.spiked_by_car_id) < world.NumCars());
    const Vec3 carrier_vel = has_spiked_carrier
        ? world.GetCar(static_cast<uint8_t>(src_ball.spiked_by_car_id)).vel
        : Vec3::Zero();

    if (valid_ &&
        last_tick_ == tick &&
        last_steps_ == steps &&
        last_ball_pos_ == src_ball.pos &&
        last_ball_vel_ == src_ball.vel &&
        last_ball_ang_vel_ == src_ball.ang_vel &&
        last_ball_touched_ == src_ball.has_been_touched &&
        last_ball_frozen_ == src_ball.is_frozen &&
        last_spiked_by_car_id_ == src_ball.spiked_by_car_id &&
        (!has_spiked_carrier || last_carrier_vel_ == carrier_vel) &&
        last_ball_beach_ == src_ball.is_beach_ball &&
        last_hs_active_ == hs.active &&
        last_hs_target_ == hs.target_team &&
        last_hs_speed_ == hs.current_target_speed &&
        last_hs_touch_count_ == hs.touch_count &&
        last_hs_backboard_saves_ == hs.backboard_saves) {
        return;
    }

    BallState sim_ball = src_ball;
    if (has_spiked_carrier) {
        // Approximate future free-ball trajectory starting from carrier's velocity
        sim_ball.vel = carrier_vel;
        sim_ball.spiked_by_car_id = -1;
    }

    HeatseekerState sim_hs = hs;
    const bool hs_homing = sim_hs.active &&
                           (sim_ball.has_been_touched ||
                            sim_hs.touch_count > 0 ||
                            sim_hs.current_target_speed > 0.0f);

    const Arena& arena = world.GetArena();
    const float eff_radius = EffectiveBallRadius(sim_ball);
    StepEvents step_ev{};

    int16_t first_bounce_idx = -1;
    int16_t backboard_bounce_idx = -1;
    int16_t goal_crossing_idx = -1;
    uint8_t goal_crossing_team = 0;

    for (int32_t i = 0; i < steps; ++i) {
        if (hs_homing && !sim_ball.is_frozen) {
            sim_ball.external_accel = ComputeHeatseekerAccel(sim_ball, sim_hs);
        } else {
            sim_ball.external_accel = Vec3::Zero();
        }

        if (hs_homing) {
            step_ev.ball_hit_backboard = false;
        }

        const Vec3 prev_vel = sim_ball.vel;
        StepBall(sim_ball, arena, cfg::DT, hs_homing ? &step_ev : nullptr);

        prediction_.points[static_cast<size_t>(i)] = BallPredictionPoint{
            sim_ball.pos,
            sim_ball.vel,
            static_cast<float>(i + 1) * cfg::DT
        };

        const Vec3 dv = sim_ball.vel - prev_vel;
        const bool bounced = (dv.LengthSq() > 1e4f) ||
                             (hs_homing && step_ev.ball_hit_backboard);

        if (first_bounce_idx < 0 && bounced) {
            first_bounce_idx = static_cast<int16_t>(i);
        }

        const bool hit_backboard = hs_homing
            ? step_ev.ball_hit_backboard
            : (bounced &&
               std::fabs(sim_ball.pos.y) > 4850.0f &&
               std::fabs(sim_ball.pos.x) < 1800.0f &&
               sim_ball.pos.z < 1400.0f &&
               std::fabs(dv.y) > 120.0f);

        if (backboard_bounce_idx < 0 && hit_backboard) {
            backboard_bounce_idx = static_cast<int16_t>(i);
        }

        if (hs_homing &&
            step_ev.ball_hit_backboard &&
            step_ev.backboard_side == sim_hs.target_team &&
            (sim_ball.has_been_touched || sim_hs.touch_count > 0)) {
            sim_hs.target_team = (sim_hs.target_team == Team::Blue) ? Team::Orange : Team::Blue;
            ++sim_hs.backboard_saves;
            const float base_spd = (sim_hs.current_target_speed > 100.0f)
                ? sim_hs.current_target_speed
                : 2200.0f;
            sim_hs.current_target_speed = std::min(cfg::BALL_MAX_SPEED, base_spd + 120.0f);
        }

        if (goal_crossing_idx < 0) {
            Team scorer = Team::Blue;
            if (arena.IsInsideGoal(sim_ball.pos, eff_radius, scorer)) {
                goal_crossing_idx = static_cast<int16_t>(i);
                goal_crossing_team = static_cast<uint8_t>(scorer);
            } else if (std::fabs(sim_ball.pos.y) > cfg::ARENA_EXTENT_Y - 40.0f &&
                       std::fabs(sim_ball.pos.x) < cfg::GOAL_HALF_WIDTH &&
                       sim_ball.pos.z < cfg::GOAL_HEIGHT &&
                       sim_ball.vel.y * (sim_ball.pos.y >= 0.0f ? 1.0f : -1.0f) > 50.0f) {
                goal_crossing_idx = static_cast<int16_t>(i);
                goal_crossing_team = static_cast<uint8_t>(
                    (sim_ball.pos.y >= 0.0f) ? Team::Blue : Team::Orange);
            }
        }
    }

    prediction_.valid_tick = tick;
    prediction_.count = steps;
    prediction_.is_beach_ball = src_ball.is_beach_ball;
    prediction_.is_heatseeker = hs.active;
    prediction_.first_bounce_idx = first_bounce_idx;
    prediction_.backboard_bounce_idx = backboard_bounce_idx;
    prediction_.goal_crossing_idx = goal_crossing_idx;
    prediction_.goal_crossing_team = goal_crossing_team;

    valid_ = true;
    last_tick_ = tick;
    last_steps_ = steps;
    last_ball_pos_ = src_ball.pos;
    last_ball_vel_ = src_ball.vel;
    last_ball_ang_vel_ = src_ball.ang_vel;
    last_carrier_vel_ = carrier_vel;
    last_ball_touched_ = src_ball.has_been_touched;
    last_ball_frozen_ = src_ball.is_frozen;
    last_spiked_by_car_id_ = src_ball.spiked_by_car_id;
    last_ball_beach_ = src_ball.is_beach_ball;
    last_hs_active_ = hs.active;
    last_hs_target_ = hs.target_team;
    last_hs_speed_ = hs.current_target_speed;
    last_hs_touch_count_ = hs.touch_count;
    last_hs_backboard_saves_ = hs.backboard_saves;
}

} // namespace rl
