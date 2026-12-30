#include "game/match_stats.hpp"

#include "physics/physics_world.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

void MatchStatsTracker::Reset() noexcept {
    shot_cd_.fill(0.0f);
    save_cd_.fill(0.0f);
    aerial_cd_.fill(0.0f);
    clear_cd_.fill(0.0f);
    center_cd_.fill(0.0f);
    team_shot_cd_.fill(0.0f);
    team_save_cd_.fill(0.0f);

    last_team_touch_car_ = {-1, -1};
    last_team_touch_age_ = {999.0f, 999.0f};
    prev_team_touch_car_ = {-1, -1};
    prev_team_touch_age_ = {999.0f, 999.0f};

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
    clear_cd_.fill(0.0f);
    center_cd_.fill(0.0f);
    team_shot_cd_.fill(0.0f);
    team_save_cd_.fill(0.0f);

    last_team_touch_car_ = {-1, -1};
    last_team_touch_age_ = {999.0f, 999.0f};
    prev_team_touch_car_ = {-1, -1};
    prev_team_touch_age_ = {999.0f, 999.0f};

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
        clear_cd_[i] = std::max(0.0f, clear_cd_[i] - dt);
        center_cd_[i] = std::max(0.0f, center_cd_[i] - dt);
    }
    for (size_t tm = 0; tm < 2; ++tm) {
        last_team_touch_age_[tm] = std::min(999.0f, last_team_touch_age_[tm] + dt);
        prev_team_touch_age_[tm] = std::min(999.0f, prev_team_touch_age_[tm] + dt);
        team_shot_cd_[tm] = std::max(0.0f, team_shot_cd_[tm] - dt);
        team_save_cd_[tm] = std::max(0.0f, team_save_cd_[tm] - dt);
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

        // Track per-team recent distinct touchers for Assist credit
        {
            const size_t tm_idx = static_cast<size_t>(car.team);
            const int8_t cid = static_cast<int8_t>(touch.car_id);
            if (last_team_touch_car_[tm_idx] == cid) {
                last_team_touch_age_[tm_idx] = 0.0f;
            } else {
                prev_team_touch_car_[tm_idx] = last_team_touch_car_[tm_idx];
                prev_team_touch_age_[tm_idx] = last_team_touch_age_[tm_idx];
                last_team_touch_car_[tm_idx] = cid;
                last_team_touch_age_[tm_idx] = 0.0f;
            }
        }

        // 3. Chutes (shots) & SHOT ON GOAL!
        //    Authentic RL-style gating: fast on-target strike, not slow roof-dribble taps
        bool scored_shot_this_touch = false;
        const size_t team_idx = static_cast<size_t>(car.team);
        const float target_y =
            (car.team == Team::Blue) ? cfg::ARENA_EXTENT_Y : -cfg::ARENA_EXTENT_Y;
        const float dir_y = (car.team == Team::Blue) ? 1.0f : -1.0f;
        if (shot_cd_[touch.car_id] <= 0.0f && team_shot_cd_[team_idx] <= 0.0f) {
            const float post_vy_toward = ball.vel.y * dir_y;
            const float pre_vy_toward = pre_step_ball_vel_.y * dir_y;
            // Require meaningful pace toward goal + actual strike/redirection (prevents dribble spam)
            const bool was_already_on_target = [&]() noexcept {
                if (pre_vy_toward <= 750.0f) return false;
                const float pt = (target_y - pre_step_ball_pos_.y) / pre_step_ball_vel_.y;
                if (pt <= 0.0f || pt > 2.6f) return false;
                const float px = pre_step_ball_pos_.x + pre_step_ball_vel_.x * pt;
                const float pz = std::max(
                    cfg::BALL_RADIUS,
                    pre_step_ball_pos_.z + pre_step_ball_vel_.z * pt + 0.5f * cfg::GRAVITY_Z * pt * pt);
                return (std::fabs(px) <= cfg::GOAL_HALF_WIDTH + 90.0f &&
                        pz <= cfg::GOAL_HEIGHT + 70.0f);
            }();
            const bool meaningful_strike =
                !was_already_on_target ||
                (post_vy_toward - pre_vy_toward >= 320.0f) ||
                (pre_step_has_touch_ && pre_step_touch_team_ != car.team);

            if (post_vy_toward >= 850.0f && meaningful_strike) {
                const float t_hit = (target_y - ball.pos.y) / ball.vel.y;
                if (t_hit > 0.0f && t_hit <= 2.6f) {
                    const float x_hit = ball.pos.x + ball.vel.x * t_hit;
                    const float z_hit = std::max(
                        cfg::BALL_RADIUS,
                        ball.pos.z + ball.vel.z * t_hit + 0.5f * cfg::GRAVITY_Z * t_hit * t_hit);
                    if (std::fabs(x_hit) <= cfg::GOAL_HALF_WIDTH + 60.0f &&
                        z_hit <= cfg::GOAL_HEIGHT + 45.0f) {
                        ++car.shots;
                        shot_cd_[touch.car_id] = 4.0f;
                        team_shot_cd_[team_idx] = 3.0f;
                        scored_shot_this_touch = true;
                        if (is_match_mode && !ev.goal_scored) {
                            PushCallout(
                                state,
                                ev,
                                PlayCalloutType::ShotOnGoal,
                                touch.car_id,
                                car.team,
                                2.2f,
                                state.tick_count);
                        }
                    }
                }
            }
        }

        // 4. Defesas (SAVE! & EPIC SAVE!)
        bool saved_this_touch = false;
        const float own_y =
            (car.team == Team::Blue) ? -cfg::ARENA_EXTENT_Y : cfg::ARENA_EXTENT_Y;
        const float defend_dir_y = (car.team == Team::Blue) ? -1.0f : 1.0f;
        const bool opponent_scored_this_step =
            (ev.goal_scored && ev.scoring_team != car.team);
        if (save_cd_[touch.car_id] <= 0.0f && team_save_cd_[team_idx] <= 0.0f &&
            !opponent_scored_this_step) {
            const bool self_save =
                pre_step_has_touch_ &&
                (pre_step_touch_team_ == car.team) &&
                (time_since_touch_ < 2.5f);

            if (!self_save && pre_step_ball_vel_.y * defend_dir_y >= 600.0f) {
                const float t_in = (own_y - pre_step_ball_pos_.y) / pre_step_ball_vel_.y;
                if (t_in > 0.0f && t_in <= 1.85f) {
                    const float x_in = pre_step_ball_pos_.x + pre_step_ball_vel_.x * t_in;
                    const float z_in = std::max(
                        cfg::BALL_RADIUS,
                        pre_step_ball_pos_.z + pre_step_ball_vel_.z * t_in +
                            0.5f * cfg::GRAVITY_Z * t_in * t_in);

                    if (std::fabs(x_in) <= cfg::GOAL_HALF_WIDTH + 70.0f &&
                        z_in <= cfg::GOAL_HEIGHT + 60.0f) {
                        bool deflected =
                            (ball.vel.y * defend_dir_y <
                             pre_step_ball_vel_.y * defend_dir_y - 300.0f) ||
                            (ball.vel.y * (-defend_dir_y) > 0.0f);

                        if (!deflected && ball.vel.y * defend_dir_y > 1e-3f) {
                            const float t_post = (own_y - ball.pos.y) / ball.vel.y;
                            if (t_post > 0.0f) {
                                const float x_post = ball.pos.x + ball.vel.x * t_post;
                                if (std::fabs(x_post) > cfg::GOAL_HALF_WIDTH + 120.0f) {
                                    deflected = true;
                                }
                            }
                        }

                        if (deflected) {
                            ++car.saves;
                            save_cd_[touch.car_id] = 3.5f;
                            team_save_cd_[team_idx] = 2.5f;
                            saved_this_touch = true;

                            const bool is_epic =
                                (std::fabs(pre_step_ball_pos_.y - own_y) <= 950.0f ||
                                 t_in <= 0.55f);
                            PushCallout(
                                state,
                                ev,
                                is_epic ? PlayCalloutType::EpicSave : PlayCalloutType::Save,
                                touch.car_id,
                                car.team,
                                is_epic ? 2.6f : 2.3f,
                                state.tick_count);
                        }
                    }
                }
            }
        }

        // 4b. CLEAR BALL! (forceful clear from deep defensive box, 8s cooldown)
        if (is_match_mode && !saved_this_touch && clear_cd_[touch.car_id] <= 0.0f &&
            !opponent_scored_this_step) {
            if (std::fabs(pre_step_ball_pos_.y - own_y) <= 1650.0f &&
                ball.vel.y * (-defend_dir_y) >= 1350.0f &&
                pre_step_ball_vel_.y * (-defend_dir_y) < 350.0f) {
                PushCallout(
                    state,
                    ev,
                    PlayCalloutType::ClearBall,
                    touch.car_id,
                    car.team,
                    2.1f,
                    state.tick_count);
                clear_cd_[touch.car_id] = 8.0f;
            }
        }

        // 4c. CENTER BALL! (team modes 2v2/3v3 only: true cross from corner/wing into goal box, 8s cooldown)
        if (is_match_mode && cfg.team_size >= 2u && !scored_shot_this_touch &&
            center_cd_[touch.car_id] <= 0.0f && !ev.goal_scored) {
            if (std::fabs(pre_step_ball_pos_.x) >= 1900.0f &&
                pre_step_ball_pos_.y * dir_y >= 3100.0f &&
                ball.vel.x * (-pre_step_ball_pos_.x) > 450.0f &&
                ball.vel.Length() >= 750.0f) {
                const float x_proj = ball.pos.x + ball.vel.x * 0.75f;
                const float y_proj = ball.pos.y + ball.vel.y * 0.75f;
                if (std::fabs(x_proj) <= 1050.0f && y_proj * dir_y >= 3500.0f) {
                    PushCallout(
                        state,
                        ev,
                        PlayCalloutType::CenterBall,
                        touch.car_id,
                        car.team,
                        2.1f,
                        state.tick_count);
                    center_cd_[touch.car_id] = 8.0f;
                }
            }
        }

        // 5. AERIAL HIT!
        if (aerial_cd_[touch.car_id] <= 0.0f) {
            if (!car.on_ground &&
                car.wheels_on_ground == 0 &&
                car.pos.z >= 360.0f &&
                ball.pos.z >= 340.0f) {
                PushCallout(
                    state,
                    ev,
                    PlayCalloutType::AerialHit,
                    touch.car_id,
                    car.team,
                    2.4f,
                    state.tick_count);
                aerial_cd_[touch.car_id] = 3.5f;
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

    // 6b. GOAL! & ASSIST! (in match modes when a goal is scored cleanly by the scoring team)
    if (is_match_mode && ev.goal_scored && !state.last_goal_was_own_goal &&
        state.last_scorer_car_id >= 0 && state.last_scorer_car_id < static_cast<int8_t>(num_cars)) {
        const size_t tm_idx = static_cast<size_t>(ev.scoring_team);
        const int8_t scorer_id = state.last_scorer_car_id;
        int8_t assister_id = -1;
        if (last_team_touch_car_[tm_idx] == scorer_id &&
            prev_team_touch_car_[tm_idx] >= 0 &&
            prev_team_touch_car_[tm_idx] != scorer_id &&
            prev_team_touch_age_[tm_idx] <= 6.0f) {
            assister_id = prev_team_touch_car_[tm_idx];
        } else if (last_team_touch_car_[tm_idx] >= 0 &&
                   last_team_touch_car_[tm_idx] != scorer_id &&
                   last_team_touch_age_[tm_idx] <= 6.0f) {
            assister_id = last_team_touch_car_[tm_idx];
        }
        if (assister_id >= 0 && assister_id < static_cast<int8_t>(num_cars)) {
            PushCallout(
                state,
                ev,
                PlayCalloutType::Assist,
                static_cast<uint8_t>(assister_id),
                ev.scoring_team,
                3.2f,
                state.tick_count);
        }
        PushCallout(
            state,
            ev,
            PlayCalloutType::Goal,
            static_cast<uint8_t>(scorer_id),
            ev.scoring_team,
            3.2f,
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
