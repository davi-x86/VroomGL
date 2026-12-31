#include "game/training_packs.hpp"

#include "core/constants.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

namespace rl {

namespace {

constexpr float kHalfPi = 1.5707963267948966f;

constexpr std::array<TrainingShotSpec, 4> kStrikerShots = {{
    {
        "CENTER ROLL",
        Vec3{0.0f, -700.0f, cfg::CAR_RESTING_Z},
        kHalfPi,
        Vec3{},
        Vec3{-350.0f, 700.0f, cfg::BALL_RADIUS},
        Vec3{220.0f, 160.0f, 0.0f},
        Vec3{},
        10.0f
    },
    {
        "ANGLED BREAKAWAY",
        Vec3{-1300.0f, -400.0f, cfg::CAR_RESTING_Z},
        1.22f,
        Vec3{},
        Vec3{-550.0f, 1100.0f, cfg::BALL_RADIUS},
        Vec3{180.0f, 380.0f, 0.0f},
        Vec3{},
        10.0f
    },
    {
        "CROSS-FIELD PASS",
        Vec3{1200.0f, 350.0f, cfg::CAR_RESTING_Z},
        2.15f,
        Vec3{},
        Vec3{-1100.0f, 2200.0f, 220.0f},
        Vec3{660.0f, 240.0f, 320.0f},
        Vec3{},
        10.0f
    },
    {
        "BACKBOARD REBOUND",
        Vec3{0.0f, 900.0f, cfg::CAR_RESTING_Z},
        kHalfPi,
        Vec3{},
        Vec3{280.0f, 3600.0f, 620.0f},
        Vec3{-110.0f, 140.0f, -160.0f},
        Vec3{},
        10.0f
    }
}};

constexpr std::array<TrainingShotSpec, 4> kGoalieShots = {{
    {
        "LOW CENTER SAVE",
        Vec3{-240.0f, -4950.0f, cfg::CAR_RESTING_Z},
        0.85f,
        Vec3{},
        Vec3{180.0f, -1900.0f, 120.0f},
        Vec3{-120.0f, -1750.0f, 240.0f},
        Vec3{},
        8.0f
    },
    {
        "TOP CORNER CURLER",
        Vec3{0.0f, -5040.0f, cfg::CAR_RESTING_Z},
        kHalfPi,
        Vec3{},
        Vec3{-1150.0f, -2000.0f, 300.0f},
        Vec3{580.0f, -1600.0f, 410.0f},
        Vec3{},
        8.0f
    },
    {
        "BACKPOST LOB",
        Vec3{-680.0f, -4960.0f, cfg::CAR_RESTING_Z},
        0.25f,
        Vec3{},
        Vec3{1200.0f, -1950.0f, 260.0f},
        Vec3{-740.0f, -1350.0f, 540.0f},
        Vec3{},
        9.0f
    },
    {
        "FAST BREAK COUNTER",
        Vec3{-360.0f, -3400.0f, cfg::CAR_RESTING_Z},
        -1.35f,
        Vec3{},
        Vec3{320.0f, -1300.0f, 180.0f},
        Vec3{-200.0f, -1850.0f, 300.0f},
        Vec3{},
        8.0f
    }
}};

constexpr std::array<TrainingShotSpec, 4> kAerialShots = {{
    {
        "CENTER POP-UP",
        Vec3{0.0f, -250.0f, cfg::CAR_RESTING_Z},
        kHalfPi,
        Vec3{},
        Vec3{0.0f, 1750.0f, 260.0f},
        Vec3{0.0f, 140.0f, 960.0f},
        Vec3{},
        10.0f
    },
    {
        "WING AERIAL PASS",
        Vec3{-850.0f, 550.0f, cfg::CAR_RESTING_Z},
        1.05f,
        Vec3{},
        Vec3{1150.0f, 2200.0f, 320.0f},
        Vec3{-500.0f, 250.0f, 820.0f},
        Vec3{},
        10.0f
    },
    {
        "HIGH REDIRECT",
        Vec3{450.0f, 950.0f, cfg::CAR_RESTING_Z},
        1.80f,
        Vec3{},
        Vec3{-260.0f, 2400.0f, 540.0f},
        Vec3{200.0f, 420.0f, 680.0f},
        Vec3{},
        10.0f
    },
    {
        "DOUBLE TOUCH LOFT",
        Vec3{0.0f, 1300.0f, cfg::CAR_RESTING_Z},
        kHalfPi,
        Vec3{},
        Vec3{0.0f, 3250.0f, 500.0f},
        Vec3{0.0f, 900.0f, 620.0f},
        Vec3{},
        11.0f
    }
}};

constexpr std::array<TrainingShotSpec, 4> kAirDribbleShots = {{
    {
        "WALL TO AIR DRIBBLE",
        Vec3{2300.0f, 600.0f, cfg::CAR_RESTING_Z},
        0.22f,
        Vec3{620.0f, 180.0f, 0.0f},
        Vec3{3250.0f, 880.0f, cfg::BALL_RADIUS},
        Vec3{950.0f, 240.0f, 0.0f},
        Vec3{},
        12.0f
    },
    {
        "CEILING DROP SETUP",
        Vec3{-1400.0f, 900.0f, cfg::CAR_RESTING_Z},
        2.35f,
        Vec3{-450.0f, 380.0f, 0.0f},
        Vec3{-2800.0f, 1500.0f, cfg::BALL_RADIUS},
        Vec3{-880.0f, 320.0f, 0.0f},
        Vec3{},
        12.0f
    },
    {
        "INFIELD REDIRECT",
        Vec3{-600.0f, 2200.0f, cfg::CAR_RESTING_Z},
        0.85f,
        Vec3{260.0f, 450.0f, 0.0f},
        Vec3{-1800.0f, 200.0f, 260.0f},
        Vec3{720.0f, 1450.0f, 460.0f},
        Vec3{},
        10.0f
    },
    {
        "CORNER POP AIR",
        Vec3{1900.0f, 2600.0f, cfg::CAR_RESTING_Z},
        1.15f,
        Vec3{120.0f, 300.0f, 0.0f},
        Vec3{2600.0f, 3600.0f, 220.0f},
        Vec3{-540.0f, -120.0f, 820.0f},
        Vec3{},
        11.0f
    }
}};

inline void MarkShotCompleted(TrainingPackState& ts) noexcept {
    if (ts.shot_index < 32u) {
        ts.completed_mask |= (uint32_t{1} << ts.shot_index);
    }
    const uint8_t count = static_cast<uint8_t>(std::popcount(ts.completed_mask));
    ts.shots_completed = std::min(count, ts.shot_count);
}

} // namespace

const char* TrainingCategoryName(TrainingPackCategory cat) noexcept {
    switch (cat) {
    case TrainingPackCategory::Striker:    return "STRIKER";
    case TrainingPackCategory::Goalie:     return "GOALIE";
    case TrainingPackCategory::Aerial:     return "AERIAL";
    case TrainingPackCategory::AirDribble: return "AIR DRIBBLE";
    }
    return "STRIKER";
}

uint8_t GetTrainingShotCount(TrainingPackCategory cat) noexcept {
    switch (cat) {
    case TrainingPackCategory::Striker:    return static_cast<uint8_t>(kStrikerShots.size());
    case TrainingPackCategory::Goalie:     return static_cast<uint8_t>(kGoalieShots.size());
    case TrainingPackCategory::Aerial:     return static_cast<uint8_t>(kAerialShots.size());
    case TrainingPackCategory::AirDribble: return static_cast<uint8_t>(kAirDribbleShots.size());
    }
    return static_cast<uint8_t>(kStrikerShots.size());
}

const TrainingShotSpec& GetTrainingShot(TrainingPackCategory cat, uint8_t index) noexcept {
    switch (cat) {
    case TrainingPackCategory::Striker:
        return kStrikerShots[static_cast<size_t>(index) % kStrikerShots.size()];
    case TrainingPackCategory::Goalie:
        return kGoalieShots[static_cast<size_t>(index) % kGoalieShots.size()];
    case TrainingPackCategory::Aerial:
        return kAerialShots[static_cast<size_t>(index) % kAerialShots.size()];
    case TrainingPackCategory::AirDribble:
        return kAirDribbleShots[static_cast<size_t>(index) % kAirDribbleShots.size()];
    }
    return kStrikerShots[0];
}

void TrainingPackRunner::StartPack(
    TrainingPackCategory cat,
    MatchState& state,
    PhysicsWorld& world) noexcept {
    state.training = TrainingPackState{};
    state.training.active = true;
    state.training.category = cat;
    state.training.shot_count = GetTrainingShotCount(cat);
    LoadShot(0, state, world);
}

void TrainingPackRunner::ResetPack(MatchState& state, PhysicsWorld& world) noexcept {
    StartPack(state.training.category, state, world);
}

void TrainingPackRunner::LoadShot(
    uint8_t index,
    MatchState& state,
    PhysicsWorld& world) noexcept {
    const uint8_t count = GetTrainingShotCount(state.training.category);
    if (count == 0) {
        return;
    }

    const uint8_t clamped = static_cast<uint8_t>(index % count);
    const TrainingShotSpec& spec = GetTrainingShot(state.training.category, clamped);

    state.training.active = true;
    state.training.shot_index = clamped;
    state.training.shot_count = count;
    state.training.shot_timer = spec.time_limit_sec;
    state.training.shot_time_limit = spec.time_limit_sec;
    state.training.banner_timer = 0.0f;
    state.training.shot_succeeded = false;
    state.training.shot_failed = false;
    state.training.pack_finished = false;
    state.training.goalie_saved = false;
    state.training.goalie_hold_timer = 0.0f;

    state.phase = MatchPhase::ActivePlay;
    state.phase_timer = 0.0f;

    BallState& ball = world.MutableBall();
    ball = BallState{};
    Vec3 ball_pos = spec.ball_pos;
    Vec3 ball_vel = spec.ball_vel;
    if (state.training.variance_enabled) {
        auto next_u = [&]() noexcept {
            uint32_t x = (state.training.variance_seed != 0u) ? state.training.variance_seed : 1337u;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            state.training.variance_seed = x;
            return (static_cast<float>(x & 0xFFFFu) / 32767.5f) - 1.0f;
        };
        ball_pos.x += next_u() * 48.0f;
        ball_pos.y += next_u() * 48.0f;
        ball_vel.x *= 1.0f + next_u() * 0.05f;
        ball_vel.y *= 1.0f + next_u() * 0.05f;
        ball_vel.z *= 1.0f + next_u() * 0.04f;
    }
    world.PlaceBall(ball_pos, ball_vel, spec.ball_ang_vel);

    if (world.NumCars() > 0) {
        world.PlaceCar(
            0,
            spec.car_pos,
            Quat::FromEuler(0.0f, spec.car_yaw, 0.0f),
            spec.car_vel,
            Vec3::Zero());
        world.MutableCar(0).boost = cfg::CAR_BOOST_MAX;
    }

    for (auto& pad : world.MutableBoostPads()) {
        pad.is_active = true;
        pad.cooldown_timer = 0.0f;
    }

    world.SyncSnapshots();
}

void TrainingPackRunner::Update(
    MatchState& state,
    PhysicsWorld& world,
    const StepEvents& ev,
    float dt) noexcept {
    TrainingPackState& ts = state.training;
    if (!ts.active || ts.pack_finished) {
        return;
    }

    // Banner display state: suspend objective and timer fail checks
    if (ts.banner_timer > 0.0f) {
        ts.banner_timer -= dt;
        if (ts.banner_timer <= 0.0f) {
            ts.banner_timer = 0.0f;
            if (ts.shot_succeeded) {
                if (ts.shot_index + 1 < ts.shot_count) {
                    LoadShot(static_cast<uint8_t>(ts.shot_index + 1), state, world);
                } else {
                    ts.pack_finished = true;
                }
            } else {
                LoadShot(ts.shot_index, state, world);
            }
        }
        return;
    }

    // Active shot evaluation
    ts.shot_timer = std::max(0.0f, ts.shot_timer - dt);

    if (ts.category == TrainingPackCategory::Goalie) {
        // Evaluate FAIL FIRST before goalie_hold_timer completion
        if (ev.goal_scored && ev.scoring_team == Team::Orange) {
            ts.shot_failed = true;
            ts.banner_timer = 1.2f;
            return;
        }

        if (ev.num_ball_touches > 0) {
            const BallState& ball = world.GetBall();
            if (ball.vel.y > 150.0f ||
                (std::fabs(ball.pos.x) > cfg::GOAL_HALF_WIDTH + 200.0f && ball.vel.y > -200.0f)) {
                ts.goalie_saved = true;
            }
        }

        if (ts.goalie_saved) {
            ts.goalie_hold_timer += dt;
        }

        if ((ts.goalie_saved && ts.goalie_hold_timer >= 1.0f) || ts.shot_timer <= 0.0f) {
            ts.shot_succeeded = true;
            ts.banner_timer = 1.4f;
            MarkShotCompleted(ts);
        }
        return;
    }

    // Striker / Aerial
    if (ev.goal_scored && ev.scoring_team == Team::Blue) {
        if (world.NumCars() > 0) {
            ++world.MutableCar(0).goals;
        }
        ++state.blue_score;
        state.last_goal_speed_kmh = world.GetBall().vel.Length() * 0.036f;
        state.last_scoring_team = static_cast<uint8_t>(Team::Blue);
        state.last_scorer_car_id = 0;
        state.last_goal_was_own_goal = false;

        ts.shot_succeeded = true;
        ts.banner_timer = 1.4f;
        MarkShotCompleted(ts);
        return;
    }

    if (ts.shot_timer <= 0.0f || (ev.goal_scored && ev.scoring_team == Team::Orange)) {
        ts.shot_failed = true;
        ts.banner_timer = 1.2f;
    }
}

void TrainingPackRunner::NextShot(MatchState& state, PhysicsWorld& world) noexcept {
    const uint8_t count = state.training.shot_count > 0
                              ? state.training.shot_count
                              : GetTrainingShotCount(state.training.category);
    if (count == 0) {
        return;
    }
    const uint8_t next = static_cast<uint8_t>((state.training.shot_index + 1) % count);
    LoadShot(next, state, world);
}

void TrainingPackRunner::PrevShot(MatchState& state, PhysicsWorld& world) noexcept {
    const uint8_t count = state.training.shot_count > 0
                              ? state.training.shot_count
                              : GetTrainingShotCount(state.training.category);
    if (count == 0) {
        return;
    }
    const uint8_t prev = (state.training.shot_index > 0)
                             ? static_cast<uint8_t>(state.training.shot_index - 1)
                             : static_cast<uint8_t>(count - 1);
    LoadShot(prev, state, world);
}

void TrainingPackRunner::ResetCurrentShot(MatchState& state, PhysicsWorld& world) noexcept {
    LoadShot(state.training.shot_index, state, world);
}

} // namespace rl
