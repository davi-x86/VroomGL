#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"
#include "math/mat3.hpp"
#include "math/vec3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace rl {

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    constexpr bool operator==(const Vec2&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<Vec2>, "Vec2 must be trivially copyable");

enum class UiEventKind : uint8_t {
    None = 0,
    Hover = 1,
    Navigate = 2,
    Confirm = 3,
    Back = 4,
    Toggle = 5,
    Equip = 6
};

struct BallImpactEvent {
    uint8_t car_id = 0;
    Team team = Team::Blue;
    Vec3 world_pos{};
    Vec3 normal{};
    float impact_force = 0.0f; // Impulse/delta-v magnitude (uu/s * mass scale)
    float ball_speed = 0.0f;
};

struct WorldImpactEvent {
    uint8_t car_id = 0;
    int8_t other_car_id = -1;  // >= 0 for car-car collision, -1 for arena wall/floor
    Vec3 world_pos{};
    Vec3 normal{};
    float impact_force = 0.0f; // Speed delta across step (uu/s)
    bool is_wall = false;
    bool is_floor = false;
    bool is_car_car = false;
    bool is_demo = false;
};

struct GoalEvent {
    bool scored = false;
    Team scoring_team = Team::Blue;
    int8_t scorer_car_id = -1;
    bool own_goal = false;
    Vec3 goal_pos{};
    float goal_speed_uu = 0.0f;
    float goal_speed_kmh = 0.0f;
};

struct CarEventFrame {
    uint8_t car_id = 0;
    float boost_amount = 0.0f;
    float boost_delta = 0.0f;
    float speed_uu = 0.0f;
    bool is_boosting = false;
    bool boost_started = false;
    bool boost_picked_up = false;
    bool picked_up_large_pad = false;
    bool jump_started = false;
    bool double_jump_started = false;
    bool flip_started = false;
    bool is_drifting = false;     // on_ground && handbrake_val > 0.15f && lateral speed > 180
    bool drift_started = false;
    float drift_intensity = 0.0f; // [0, 1]
    bool is_supersonic = false;
    bool supersonic_entered = false;
};

struct MatchEventFrame {
    MatchPhase phase = MatchPhase::MainMenu;
    MatchPhase prev_phase = MatchPhase::MainMenu;
    int8_t countdown_tick = -1; // 3, 2, 1, or 0 for "GO!"
    bool countdown_tick_fired = false;
    bool last_10_seconds_active = false;
    int8_t last_10_seconds_tick = -1; // 10..1 when second edge fires
    bool match_ended = false;
    bool replay_active = false;
    bool replay_goal_fx_fired = false;
};

struct UiEvent {
    UiEventKind kind = UiEventKind::None;
    uint8_t player_idx = 0;
};

struct GameEvents {
    uint32_t tick = 0;
    float dt = cfg::DT;

    uint8_t num_ball_impacts = 0;
    std::array<BallImpactEvent, 16> ball_impacts{};

    uint8_t num_world_impacts = 0;
    std::array<WorldImpactEvent, 16> world_impacts{};

    GoalEvent goal{};

    uint8_t num_cars = 0;
    std::array<CarEventFrame, cfg::MAX_CARS> cars{};

    MatchEventFrame match{};

    uint8_t num_ui_events = 0;
    std::array<UiEvent, 8> ui_events{};

    void ClearFrameEvents() noexcept {
        num_ball_impacts = 0;
        num_world_impacts = 0;
        goal = GoalEvent{};
        num_ui_events = 0;
        match.countdown_tick_fired = false;
        match.last_10_seconds_tick = -1;
        match.match_ended = false;
        match.replay_goal_fx_fired = false;
        for (auto& car : cars) {
            car.boost_delta = 0.0f;
            car.boost_started = false;
            car.boost_picked_up = false;
            car.picked_up_large_pad = false;
            car.jump_started = false;
            car.double_jump_started = false;
            car.flip_started = false;
            car.drift_started = false;
            car.supersonic_entered = false;
        }
    }
};

static_assert(std::is_trivially_copyable_v<GameEvents>, "GameEvents must be trivially copyable");

// Pure read-only state-diff tracker (zero allocations, lives outside src/physics/*)
class GameEventsTracker {
public:
    inline void Reset() noexcept {
        prev_boosting_.fill(false);
        prev_drifting_.fill(false);
        prev_countdown_sec_ = -1;
        prev_last10_sec_ = -1;
        prev_phase_ = MatchPhase::MainMenu;
        replay_goal_fx_fired_ = false;
    }

    // Call out_events.ClearFrameEvents() ONCE per render frame BEFORE the 0..8 fixed-step loop,
    // then invoke UpdateFromSimStep inside each 120 Hz step to accumulate/latch events across
    // multi-step frames (capping ball_impacts/world_impacts at 16, latching goal_scored/
    // countdown_tick_fired/match_ended, and refreshing latest cars/match state).
    inline void UpdateFromSimStep(const PhysicsSnapshot& prev_snap,
                                  const PhysicsSnapshot& curr_snap,
                                  const MatchPhase phase_before_step,
                                  const MatchState& curr_match,
                                  const StepEvents& step_events,
                                  const std::array<CarInput, cfg::MAX_LOCAL_PLAYERS>& human_inputs,
                                  uint8_t num_local_players,
                                  const std::array<uint8_t, cfg::MAX_LOCAL_PLAYERS>& human_car_ids,
                                  bool suppress_goal_fx,
                                  GameEvents& out_events) noexcept {
        out_events.tick = curr_snap.tick;
        out_events.dt = cfg::DT;

        const uint8_t curr_num_cars = std::min<uint8_t>(
            curr_snap.num_cars, static_cast<uint8_t>(cfg::MAX_CARS));
        const uint8_t diff_num_cars = std::min<uint8_t>(
            prev_snap.num_cars, curr_num_cars);
        out_events.num_cars = curr_num_cars;

        auto push_world_impact = [&](const WorldImpactEvent& ev) noexcept {
            if (out_events.num_world_impacts < out_events.world_impacts.size()) {
                out_events.world_impacts[out_events.num_world_impacts++] = ev;
            }
        };

        // 1. Car-Ball Collisions
        const float ball_speed = curr_snap.ball.vel.Length();
        const size_t num_touches = std::min<size_t>(
            step_events.num_ball_touches, step_events.ball_touches.size());
        for (size_t t = 0; t < num_touches; ++t) {
            if (out_events.num_ball_impacts >= out_events.ball_impacts.size()) {
                break;
            }
            const auto& touch = step_events.ball_touches[t];
            BallImpactEvent ev{};
            ev.car_id = touch.car_id;
            ev.team = touch.team;
            ev.world_pos = touch.contact_point;
            ev.normal = touch.normal;
            ev.impact_force = touch.impulse_mag;
            ev.ball_speed = ball_speed;
            out_events.ball_impacts[out_events.num_ball_impacts++] = ev;
        }

        // 2. Ball-Wall / Backboard Collisions
        if (step_events.ball_hit_backboard) {
            WorldImpactEvent w{};
            w.car_id = 0xFFu;
            w.other_car_id = -1;
            w.world_pos = step_events.backboard_hit_pos;
            w.normal = (step_events.backboard_side == Team::Blue)
                           ? Vec3{0.0f, 1.0f, 0.0f}
                           : Vec3{0.0f, -1.0f, 0.0f};
            w.impact_force = step_events.backboard_hit_speed;
            w.is_wall = true;
            push_world_impact(w);
        } else if (step_events.num_ball_touches == 0 &&
                   curr_match.phase != MatchPhase::ReplayPlayback &&
                   !curr_snap.ball.is_frozen &&
                   curr_snap.ball.spiked_by_car_id < 0) {
            const Vec3 ball_dv_vec = curr_snap.ball.vel - prev_snap.ball.vel;
            const float ball_dv = ball_dv_vec.Length();
            const bool continuous_pos =
                (curr_snap.ball.pos - prev_snap.ball.pos).LengthSq() < (400.0f * 400.0f);
            if (continuous_pos && ball_dv > 260.0f) {
                WorldImpactEvent w{};
                w.car_id = 0xFFu;
                w.other_car_id = -1;
                w.world_pos = curr_snap.ball.pos;
                w.normal = ball_dv_vec.NormalizedSafe(Vec3::UnitZ());
                w.impact_force = ball_dv;
                w.is_wall = true;
                push_world_impact(w);
            }
        }

        // 3. Car-World & Car-Car Collisions (Demos + Bumps + Arena Wall/Floor)
        const size_t num_demos = std::min<size_t>(
            step_events.num_demos, step_events.demos.size());
        for (size_t d = 0; d < num_demos; ++d) {
            const auto& demo = step_events.demos[d];
            WorldImpactEvent w{};
            w.car_id = demo.victim_id;
            w.other_car_id = static_cast<int8_t>(demo.attacker_id);
            w.world_pos = demo.pos;
            w.normal = Vec3::UnitZ();
            w.impact_force = cfg::CAR_MAX_SPEED;
            w.is_car_car = true;
            w.is_demo = true;
            push_world_impact(w);
        }

        for (uint8_t i = 0; i < diff_num_cars; ++i) {
            const CarState& prev = prev_snap.cars[i];
            const CarState& curr = curr_snap.cars[i];
            if (curr.is_demolished || prev.is_demolished) {
                continue;
            }
            const Vec3 dv_vec = curr.vel - prev.vel;
            const float dv = dv_vec.Length();

            const bool wall_contact_edge =
                curr.has_world_contact && !prev.has_world_contact && (dv > 140.0f);
            const bool hard_landing =
                curr.on_ground && !prev.on_ground && (prev.vel.z < -220.0f);
            if (wall_contact_edge || hard_landing) {
                const Vec3 n = wall_contact_edge
                                   ? curr.world_contact_normal.NormalizedSafe(Vec3::UnitZ())
                                   : Vec3::UnitZ();
                WorldImpactEvent w{};
                w.car_id = curr.id;
                w.other_car_id = -1;
                w.world_pos = curr.pos;
                w.normal = n;
                w.impact_force = wall_contact_edge ? dv : std::max(dv, std::fabs(prev.vel.z));
                w.is_wall = (std::fabs(n.z) < 0.65f);
                w.is_floor = (std::fabs(n.z) >= 0.65f);
                push_world_impact(w);
            }

            if (curr.last_bumped_car_id >= 0 &&
                curr.bump_cooldown_timer > prev.bump_cooldown_timer) {
                WorldImpactEvent w{};
                w.car_id = curr.id;
                w.other_car_id = curr.last_bumped_car_id;
                w.world_pos = curr.pos;
                w.normal = dv_vec.NormalizedSafe(Vec3::UnitX());
                w.impact_force = dv;
                w.is_car_car = true;
                w.is_demo = false;
                push_world_impact(w);
            }
        }

        // 4. Goals
        if (step_events.goal_scored &&
            phase_before_step == MatchPhase::ActivePlay &&
            !suppress_goal_fx) {
            out_events.goal.scored = true;
            out_events.goal.scoring_team = step_events.scoring_team;
            out_events.goal.scorer_car_id = curr_match.last_scorer_car_id;
            out_events.goal.own_goal = curr_match.last_goal_was_own_goal;
            out_events.goal.goal_pos = curr_snap.ball.pos;
            out_events.goal.goal_speed_uu = ball_speed;
            out_events.goal.goal_speed_kmh = curr_match.last_goal_speed_kmh;
        }

        // 5. Boost / Jump / Flip / Drift / Supersonic per car
        std::array<int8_t, cfg::MAX_CARS> car_to_player{};
        car_to_player.fill(-1);
        const uint8_t clamped_local = std::min<uint8_t>(
            num_local_players, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
        for (uint8_t p = 0; p < clamped_local; ++p) {
            const uint8_t cid = human_car_ids[p];
            if (cid < cfg::MAX_CARS) {
                car_to_player[cid] = static_cast<int8_t>(p);
            }
        }

        std::array<bool, cfg::MAX_CARS> pickup_any{};
        std::array<bool, cfg::MAX_CARS> pickup_large{};
        const size_t num_pickups = std::min<size_t>(
            step_events.num_boost_pickups, step_events.boost_pickups.size());
        for (size_t b = 0; b < num_pickups; ++b) {
            const auto& bp = step_events.boost_pickups[b];
            for (uint8_t i = 0; i < curr_num_cars; ++i) {
                if (curr_snap.cars[i].id == bp.car_id) {
                    pickup_any[i] = true;
                    pickup_large[i] = pickup_large[i] || bp.is_large;
                    break;
                }
            }
        }

        const bool in_countdown =
            (curr_match.phase == MatchPhase::KickoffCountdown ||
             curr_match.phase == MatchPhase::OvertimeCountdown);

        for (uint8_t i = 0; i < curr_num_cars; ++i) {
            const CarState& curr = curr_snap.cars[i];
            const CarState& prev = (i < prev_snap.num_cars) ? prev_snap.cars[i] : curr;
            CarEventFrame& cf = out_events.cars[i];

            cf.car_id = curr.id;
            cf.boost_amount = curr.boost;
            cf.boost_delta += (curr.boost - prev.boost);
            cf.speed_uu = curr.vel.Length();

            const int8_t pslot = (curr.id < cfg::MAX_CARS) ? car_to_player[curr.id] : -1;
            const bool human_boost_held =
                (pslot >= 0 && pslot < static_cast<int8_t>(clamped_local)) &&
                human_inputs[static_cast<size_t>(pslot)].boost;

            const bool is_boosting =
                !in_countdown &&
                !curr.is_demolished &&
                (curr.boost > 0.2f) &&
                ((prev.boost > curr.boost + 0.01f) ||
                 curr.is_boosting ||
                 curr.disruptor_active ||
                 human_boost_held);
            const bool boost_started = is_boosting && !prev_boosting_[i];
            prev_boosting_[i] = is_boosting;

            cf.is_boosting = is_boosting;
            cf.boost_started = cf.boost_started || boost_started;
            cf.boost_picked_up = cf.boost_picked_up || pickup_any[i];
            cf.picked_up_large_pad = cf.picked_up_large_pad || pickup_large[i];

            const bool jump_started = curr.has_jumped && !prev.has_jumped;
            const bool double_jump_started =
                curr.has_double_jumped && !prev.has_double_jumped;
            const bool flip_started = curr.has_flipped && !prev.has_flipped;
            cf.jump_started = cf.jump_started || jump_started;
            cf.double_jump_started = cf.double_jump_started || double_jump_started;
            cf.flip_started = cf.flip_started || flip_started;

            const Mat3 basis = curr.orient.ToMat3();
            const float lateral_speed = std::fabs(curr.vel.Dot(basis.Left()));
            const bool is_drifting =
                !curr.is_demolished &&
                curr.on_ground &&
                (curr.handbrake_val > 0.15f) &&
                (lateral_speed > 180.0f);
            const bool drift_started = is_drifting && !prev_drifting_[i];
            prev_drifting_[i] = is_drifting;

            cf.is_drifting = is_drifting;
            cf.drift_started = cf.drift_started || drift_started;
            cf.drift_intensity = is_drifting
                                     ? std::clamp((lateral_speed - 180.0f) / 720.0f, 0.0f, 1.0f)
                                     : 0.0f;

            const bool supersonic_entered = curr.is_supersonic && !prev.is_supersonic;
            cf.is_supersonic = curr.is_supersonic;
            cf.supersonic_entered = cf.supersonic_entered || supersonic_entered;
        }

        // 6. Countdown / Last-10s / Match End / Replay
        out_events.match.phase = curr_match.phase;
        out_events.match.prev_phase = prev_phase_;

        if (curr_match.phase == MatchPhase::KickoffCountdown ||
            curr_match.phase == MatchPhase::OvertimeCountdown) {
            const int8_t sec = static_cast<int8_t>(std::clamp(
                static_cast<int>(std::ceil(std::max(0.0f, curr_match.phase_timer))), 0, 3));
            if (sec >= 1 && sec <= 3 && sec != prev_countdown_sec_) {
                out_events.match.countdown_tick = sec;
                out_events.match.countdown_tick_fired = true;
                prev_countdown_sec_ = sec;
            }
        } else if ((prev_phase_ == MatchPhase::KickoffCountdown ||
                    prev_phase_ == MatchPhase::OvertimeCountdown) &&
                   curr_match.phase == MatchPhase::ActivePlay) {
            out_events.match.countdown_tick = 0;
            out_events.match.countdown_tick_fired = true;
            prev_countdown_sec_ = 0;
        } else if (curr_match.phase != MatchPhase::ActivePlay) {
            prev_countdown_sec_ = -1;
        }

        const bool timed_mode =
            (curr_match.mode != GameMode::FreePlay &&
             curr_match.mode != GameMode::TrainingPack);
        if (curr_match.phase == MatchPhase::ActivePlay &&
            !curr_match.is_overtime &&
            timed_mode &&
            curr_match.time_remaining <= 10.0f &&
            curr_match.time_remaining > 0.0f) {
            out_events.match.last_10_seconds_active = true;
            const int8_t sec10 = static_cast<int8_t>(std::clamp(
                static_cast<int>(std::ceil(curr_match.time_remaining)), 1, 10));
            if (sec10 != prev_last10_sec_) {
                out_events.match.last_10_seconds_tick = sec10;
                prev_last10_sec_ = sec10;
            }
        } else {
            out_events.match.last_10_seconds_active = false;
            if (curr_match.phase != MatchPhase::ActivePlay ||
                curr_match.time_remaining > 10.0f) {
                prev_last10_sec_ = -1;
            }
        }

        if (curr_match.phase == MatchPhase::MatchOver &&
            prev_phase_ != MatchPhase::MatchOver) {
            out_events.match.match_ended = true;
        }

        const bool replay_active = (curr_match.phase == MatchPhase::ReplayPlayback);
        out_events.match.replay_active = replay_active;
        if (replay_active) {
            if (prev_phase_ != MatchPhase::ReplayPlayback) {
                replay_goal_fx_fired_ = false;
            }
            if (!replay_goal_fx_fired_ &&
                std::fabs(curr_snap.ball.pos.y) > (cfg::ARENA_EXTENT_Y + cfg::BALL_RADIUS * 0.25f)) {
                replay_goal_fx_fired_ = true;
                out_events.match.replay_goal_fx_fired = true;
            } else {
                out_events.match.replay_goal_fx_fired =
                    out_events.match.replay_goal_fx_fired || replay_goal_fx_fired_;
            }
        } else {
            replay_goal_fx_fired_ = false;
        }

        prev_phase_ = curr_match.phase;
    }

    inline void PushUiEvent(GameEvents& events,
                            UiEventKind kind,
                            uint8_t player_idx = 0) noexcept {
        if (kind == UiEventKind::None) {
            return;
        }
        if (events.num_ui_events < events.ui_events.size()) {
            events.ui_events[events.num_ui_events++] = UiEvent{kind, player_idx};
        }
    }

private:
    std::array<bool, cfg::MAX_CARS> prev_boosting_{};
    std::array<bool, cfg::MAX_CARS> prev_drifting_{};
    int8_t prev_countdown_sec_ = -1;
    int8_t prev_last10_sec_ = -1;
    MatchPhase prev_phase_ = MatchPhase::MainMenu;
    bool replay_goal_fx_fired_ = false;
};

} // namespace rl
