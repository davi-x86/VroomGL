#include "game/match_stats.hpp"

#include "physics/physics_world.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

void MatchStatsTracker::Reset() noexcept {
    shot_cd_.fill(0.0f);
    save_cd_.fill(0.0f);
    aerial_cd_.fill(0.0f);

    pre_step_ball_pos_ = Vec3{};
    pre_step_ball_vel_ = Vec3{};
    pre_step_has_touch_ = false;
    pre_step_touch_team_ = Team::Blue;

    prev_post_ball_pos_ = Vec3{};
    prev_post_ball_vel_ = Vec3{};
    has_prev_post_ = false;

    has_prev_touch_ = false;
    prev_touch_team_ = Team::Blue;
    time_since_touch_ = 999.0f;
}

void MatchStatsTracker::OnKickoffReset() noexcept {
    shot_cd_.fill(0.0f);
    save_cd_.fill(0.0f);
    aerial_cd_.fill(0.0f);

    pre_step_has_touch_ = false;
    has_prev_post_ = false;
    has_prev_touch_ = false;
    time_since_touch_ = 999.0f;
}

void MatchStatsTracker::PreStep(const PhysicsWorld& world) noexcept {
    const BallState& ball = world.GetBall();
    if (!has_prev_post_ ||
        Vec3::Distance(ball.pos, prev_post_ball_pos_) > 15.0f ||
        Vec3::Distance(ball.vel, prev_post_ball_vel_) > 120.0f) {
        has_prev_touch_ = false;
        time_since_touch_ = 999.0f;
    }

    pre_step_ball_pos_ = ball.pos;
    pre_step_ball_vel_ = ball.vel;
    pre_step_has_touch_ = has_prev_touch_;
    pre_step_touch_team_ = prev_touch_team_;
}

void MatchStatsTracker::TickCallouts(MatchState& state, float dt) noexcept {
    uint8_t write_idx = 0;
    const uint8_t count = std::min<uint8_t>(
        state.num_active_callouts,
        static_cast<uint8_t>(state.active_callouts.size()));

    for (uint8_t i = 0; i < count; ++i) {
        PlayCalloutEvent item = state.active_callouts[i];
        item.ttl_sec -= dt;
        if (item.ttl_sec > 0.0f) {
            state.active_callouts[write_idx++] = item;
        }
    }
    for (uint8_t i = write_idx; i < state.active_callouts.size(); ++i) {
        state.active_callouts[i] = PlayCalloutEvent{};
    }
    state.num_active_callouts = write_idx;
}

void MatchStatsTracker::PushCallout(
    MatchState& state,
    StepEvents& ev,
    PlayCalloutType type,
    uint8_t car_id,
    Team team,
    float ttl_sec,
    uint32_t tick) noexcept {
    const PlayCalloutEvent callout{type, car_id, team, ttl_sec, tick};

    if (ev.num_callouts < ev.callouts.size()) {
        ev.callouts[ev.num_callouts++] = callout;
    }

    const uint8_t prev_count = std::min<uint8_t>(
        state.num_active_callouts,
        static_cast<uint8_t>(state.active_callouts.size()));
    const uint8_t shift_end = std::min<uint8_t>(
        prev_count,
        static_cast<uint8_t>(state.active_callouts.size() - 1));
    for (uint8_t i = shift_end; i > 0; --i) {
        state.active_callouts[i] = state.active_callouts[i - 1];
    }
    state.active_callouts[0] = callout;
    state.num_active_callouts = std::min<uint8_t>(
        static_cast<uint8_t>(state.active_callouts.size()),
        static_cast<uint8_t>(prev_count + 1));
}

void MatchStatsTracker::PostStep(
    const MatchConfig& cfg,
    MatchState& state,
    PhysicsWorld& world,
    StepEvents& ev,
    float dt) noexcept {
    // 1. Decrement active callouts, per-car cooldowns, and advance touch timer
    TickCallouts(state, dt);

    for (size_t i = 0; i < cfg::MAX_CARS; ++i) {
        shot_cd_[i] = std::max(0.0f, shot_cd_[i] - dt);
        save_cd_[i] = std::max(0.0f, save_cd_[i] - dt);
        aerial_cd_[i] = std::max(0.0f, aerial_cd_[i] - dt);
    }
    time_since_touch_ += dt;

    const uint8_t num_cars = world.NumCars();
    const BallState& ball = world.GetBall();

    // 2. FIRST TOUCH! (match modes only, once per kickoff)
    const bool is_match_mode =
        (cfg.mode != GameMode::FreePlay && cfg.mode != GameMode::TrainingPack);
    if (is_match_mode && !state.first_touch_awarded && ev.num_ball_touches > 0) {
        const StepEvents::BallTouchEvent& first_touch = ev.ball_touches[0];
        state.first_touch_awarded = true;
        PushCallout(
            state,
            ev,
            PlayCalloutType::FirstTouch,
            first_touch.car_id,
            first_touch.team,
            2.6f,
            state.tick_count);
    }

    // 3-5. Evaluate ball touch objectives (Chutes, Defesas / EPIC SAVE!, AERIAL HIT!)
    for (uint8_t t = 0; t < ev.num_ball_touches; ++t) {
        const StepEvents::BallTouchEvent& touch = ev.ball_touches[t];
        if (touch.car_id >= num_cars) {
            continue;
        }
        CarState& car = world.MutableCar(touch.car_id);

        // 3. Chutes (shots)
        if (shot_cd_[touch.car_id] <= 0.0f) {
            const float target_y =
                (car.team == Team::Blue) ? cfg::ARENA_EXTENT_Y : -cfg::ARENA_EXTENT_Y;
            const float dir_y = (car.team == Team::Blue) ? 1.0f : -1.0f;
            if (ball.vel.y * dir_y > 350.0f) {
                const float t_hit = (target_y - ball.pos.y) / ball.vel.y;
                if (t_hit > 0.0f && t_hit <= 3.0f) {
                    const float x_hit = ball.pos.x + ball.vel.x * t_hit;
                    const float z_hit = std::max(
                        cfg::BALL_RADIUS,
                        ball.pos.z + ball.vel.z * t_hit + 0.5f * cfg::GRAVITY_Z * t_hit * t_hit);
                    if (std::fabs(x_hit) <= cfg::GOAL_HALF_WIDTH + 180.0f &&
                        z_hit <= cfg::GOAL_HEIGHT + 160.0f) {
                        ++car.shots;
                        shot_cd_[touch.car_id] = 1.5f;
                    }
                }
            }
        }

        // 4. Defesas (saves) & EPIC SAVE!
        const bool opponent_scored_this_step =
            (ev.goal_scored && ev.scoring_team != car.team);
        if (save_cd_[touch.car_id] <= 0.0f && !opponent_scored_this_step) {
            const float own_y =
                (car.team == Team::Blue) ? -cfg::ARENA_EXTENT_Y : cfg::ARENA_EXTENT_Y;
            const float defend_dir_y = (car.team == Team::Blue) ? -1.0f : 1.0f;

            const bool self_save =
                pre_step_has_touch_ &&
                (pre_step_touch_team_ == car.team) &&
                (time_since_touch_ < 0.35f);

            if (!self_save && pre_step_ball_vel_.y * defend_dir_y > 250.0f) {
                const float t_in = (own_y - pre_step_ball_pos_.y) / pre_step_ball_vel_.y;
                if (t_in > 0.0f && t_in <= 2.2f) {
                    const float x_in = pre_step_ball_pos_.x + pre_step_ball_vel_.x * t_in;
                    const float z_in = std::max(
                        cfg::BALL_RADIUS,
                        pre_step_ball_pos_.z + pre_step_ball_vel_.z * t_in +
                            0.5f * cfg::GRAVITY_Z * t_in * t_in);

                    if (std::fabs(x_in) <= cfg::GOAL_HALF_WIDTH + 140.0f &&
                        z_in <= cfg::GOAL_HEIGHT + 140.0f) {
                        bool deflected =
                            (ball.vel.y * defend_dir_y <
                             pre_step_ball_vel_.y * defend_dir_y - 200.0f) ||
                            (ball.vel.y * (-defend_dir_y) > 0.0f);

                        if (!deflected && ball.vel.y * defend_dir_y > 1e-3f) {
                            const float t_post = (own_y - ball.pos.y) / ball.vel.y;
                            if (t_post > 0.0f) {
                                const float x_post = ball.pos.x + ball.vel.x * t_post;
                                if (std::fabs(x_post) > cfg::GOAL_HALF_WIDTH + 160.0f) {
                                    deflected = true;
                                }
                            }
                        }

                        if (deflected) {
                            ++car.saves;
                            save_cd_[touch.car_id] = 2.0f;

                            if (std::fabs(pre_step_ball_pos_.y - own_y) <= 1350.0f ||
                                t_in <= 0.65f) {
                                PushCallout(
                                    state,
                                    ev,
                                    PlayCalloutType::EpicSave,
                                    touch.car_id,
                                    car.team,
                                    2.8f,
                                    state.tick_count);
                            }
                        }
                    }
                }
            }
        }

        // 5. AERIAL HIT!
        if (aerial_cd_[touch.car_id] <= 0.0f) {
            if (!car.on_ground &&
                car.wheels_on_ground == 0 &&
                car.pos.z >= 320.0f &&
                ball.pos.z >= 300.0f) {
                PushCallout(
                    state,
                    ev,
                    PlayCalloutType::AerialHit,
                    touch.car_id,
                    car.team,
                    2.6f,
                    state.tick_count);
                aerial_cd_[touch.car_id] = 2.0f;
            }
        }
    }

    // 6. DEMOLITION!
    for (uint8_t d = 0; d < ev.num_demos; ++d) {
        const StepEvents::DemoEvent& demo = ev.demos[d];
        const Team attacker_team =
            (demo.attacker_id < num_cars) ? world.GetCar(demo.attacker_id).team : Team::Blue;
        PushCallout(
            state,
            ev,
            PlayCalloutType::Demolition,
            demo.attacker_id,
            attacker_team,
            2.8f,
            state.tick_count);
    }

    // 7. Update post-step snapshots
    prev_post_ball_pos_ = ball.pos;
    prev_post_ball_vel_ = ball.vel;
    has_prev_post_ = true;
    if (ev.num_ball_touches > 0) {
        has_prev_touch_ = true;
        prev_touch_team_ = ev.ball_touches[ev.num_ball_touches - 1].team;
        time_since_touch_ = 0.0f;
    }
}

} // namespace rl
