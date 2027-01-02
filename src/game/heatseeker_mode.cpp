#include "game/heatseeker_mode.hpp"

#include "core/constants.hpp"
#include "core/interfaces.hpp"
#include "physics/ball_physics.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace rl {

namespace {
constexpr float kPiHS = 3.14159265358979323846f;
constexpr float kUE3RotScale = 32768.0f / kPiHS;
constexpr float kUE3InvRotScale = kPiHS / 32768.0f;

[[nodiscard]] inline float WrapPiHS(float a) noexcept {
    while (a > kPiHS) a -= 2.0f * kPiHS;
    while (a < -kPiHS) a += 2.0f * kPiHS;
    return a;
}

[[nodiscard]] inline float RoundAngleUE3(float a) noexcept {
    return std::round(a * kUE3RotScale) * kUE3InvRotScale;
}
} // namespace

uint32_t HeatseekerMode::NextRng() noexcept {
    if (spawn_rng_ == 0u) {
        spawn_rng_ = 0x9E3779B9u;
    }
    spawn_rng_ ^= spawn_rng_ << 13;
    spawn_rng_ ^= spawn_rng_ >> 17;
    spawn_rng_ ^= spawn_rng_ << 5;
    return spawn_rng_;
}

void HeatseekerMode::SetupSpawn(PhysicsWorld& world, Team serving_team) noexcept {
    // Pick a random player on the serving team and place the ball straight ahead of them!
    std::array<uint8_t, cfg::MAX_CARS> team_cars{};
    uint8_t team_count = 0;
    for (uint8_t i = 0; i < world.NumCars(); ++i) {
        if (world.GetCar(i).team == serving_team && team_count < cfg::MAX_CARS) {
            team_cars[team_count++] = i;
        }
    }

    const float s = (serving_team == Team::Blue) ? 1.0f : -1.0f;
    float ball_x = 0.0f;
    if (team_count > 0) {
        const uint8_t chosen = team_cars[NextRng() % team_count];
        ball_x = world.GetCar(chosen).pos.x;
    }
    const Vec3 ball_pos{ball_x, -2220.0f * s, cfg::BALL_RADIUS};
    // Sit calmly at the serve spot during 3..2..1 countdown; pop up on GO!
    world.PlaceBall(ball_pos, Vec3::Zero(), Vec3::Zero());
    serve_team_ = serving_team;
    serve_pending_ = true;
}

void HeatseekerMode::ApplyRocketSimHomingStep(const HeatseekerState& hs, PhysicsWorld& world) noexcept {
    if (!hs.active || y_target_dir_ == 0.0f) {
        return;
    }
    BallState& ball = world.MutableBall();
    if (ball.is_frozen || ball.spiked_by_car_id >= 0) {
        return;
    }

    const float cur_speed = ball.vel.Length();
    if (cur_speed < 1e-3f) {
        return;
    }

    // Current velocity direction as (yaw, pitch)
    const float vel_yaw = std::atan2(ball.vel.y, ball.vel.x);
    const float vel_horiz = std::sqrt(ball.vel.x * ball.vel.x + ball.vel.y * ball.vel.y);
    const float vel_pitch = std::atan2(ball.vel.z, vel_horiz);

    // Direction to exact target goal point (0, TARGET_Y * yTargetDir, TARGET_Z)
    const Vec3 to_goal{0.0f - ball.pos.x, kTargetY * y_target_dir_ - ball.pos.y, kTargetZ - ball.pos.z};
    const float goal_yaw = std::atan2(to_goal.y, to_goal.x);
    const float goal_horiz = std::sqrt(to_goal.x * to_goal.x + to_goal.y * to_goal.y);
    const float goal_pitch = std::atan2(to_goal.z, goal_horiz);

    const float delta_yaw = WrapPiHS(goal_yaw - vel_yaw);
    const float delta_pitch = WrapPiHS(goal_pitch - vel_pitch);

    const float speed_ratio = cur_speed / kMaxSeekSpeed;
    const float base_interp = speed_ratio * cfg::DT;

    float new_yaw = WrapPiHS(vel_yaw + delta_yaw * base_interp * kHorizontalBlend);
    float new_pitch = WrapPiHS(vel_pitch + delta_pitch * base_interp * kVerticalBlend);
    new_pitch = std::clamp(new_pitch, -kMaxTurnPitch, kMaxTurnPitch);

    // RocketSim: UE3 rotator rounding is critical for authentic Heatseeker arc feel!
    new_yaw = RoundAngleUE3(new_yaw);
    new_pitch = RoundAngleUE3(new_pitch);

    const float target_spd = std::clamp(hs.current_target_speed, kBaseTargetSpeed, kMaxSeekSpeed);
    const float new_speed = cur_speed + ((target_spd - cur_speed) * kSpeedBlend);

    const float cp = std::cos(new_pitch);
    const Vec3 new_dir{std::cos(new_yaw) * cp, std::sin(new_yaw) * cp, std::sin(new_pitch)};
    ball.vel = new_dir * new_speed;
    time_since_hit_ += cfg::DT;
}

void HeatseekerMode::Reset(MatchState& state, uint32_t seed) noexcept {
    if (seed != 0u) {
        spawn_rng_ = seed ^ 0x6C8E9CF5u;
    }
    HeatseekerState& hs = state.heatseeker;
    hs.active = true;
    hs.is_seeking = false;
    hs.target_team = Team::Orange;
    hs.touch_count = 0;
    hs.backboard_saves = 0;
    hs.current_target_speed = kBaseTargetSpeed;
    hs.intensity = 0.0f;
    time_since_hit_ = 10.0f;
    y_target_dir_ = 0.0f;
    serve_pending_ = false;
}

void HeatseekerMode::OnGoalReset(MatchState& state, PhysicsWorld& world) noexcept {
    Reset(state, 0u);
    world.SetBallExternalAccel(Vec3::Zero());
}

void HeatseekerMode::UpdateEscalation(HeatseekerState& hs) noexcept {
    const float raw_speed =
        kBaseTargetSpeed +
        kSpeedPerTouch * static_cast<float>(hs.touch_count) +
        kSpeedPerSave * static_cast<float>(hs.backboard_saves);
    hs.current_target_speed = std::min(kMaxSeekSpeed, raw_speed);

    const float denom = std::max(1.0f, kMaxSeekSpeed - kBaseTargetSpeed);
    hs.intensity = std::clamp((hs.current_target_speed - kBaseTargetSpeed) / denom, 0.0f, 1.0f);
}

void HeatseekerMode::PreStep(MatchState& state, PhysicsWorld& world) noexcept {
    // RocketSim applies Heatseeker velocity blending directly in PostStep (no external linear accel).
    world.SetBallExternalAccel(Vec3::Zero());

    // Launch the authentic upward Heatseeker serve pop right when countdown ends (GO!)
    if (serve_pending_ && state.phase == MatchPhase::ActivePlay) {
        serve_pending_ = false;
        BallState& ball = world.MutableBall();
        if (!ball.has_been_touched && ball.vel.LengthSq() < 100.0f) {
            const float s = (serve_team_ == Team::Blue) ? 1.0f : -1.0f;
            ball.vel = Vec3{0.0f, -65.0f * s, 650.0f};
        }
    }
}

void HeatseekerMode::PostStep(MatchState& state, PhysicsWorld& world) noexcept {
    HeatseekerState& hs = state.heatseeker;
    if (!hs.active || state.phase != MatchPhase::ActivePlay) {
        return;
    }

    const StepEvents& ev = world.LastStepEvents();

    if (ev.num_ball_touches > 0) {
        const auto& touch = ev.ball_touches[ev.num_ball_touches - 1];
        const float new_dir = (touch.team == Team::Blue) ? 1.0f : -1.0f;
        const bool can_increase = (time_since_hit_ > kMinSpeedupInterval) || (y_target_dir_ == 0.0f);
        if (can_increase && (new_dir != y_target_dir_)) {
            time_since_hit_ = 0.0f;
            ++hs.touch_count;
            UpdateEscalation(hs);
        }
        y_target_dir_ = new_dir;
        hs.is_seeking = true;
        hs.target_team = (new_dir > 0.0f) ? Team::Orange : Team::Blue;
    }

    if (ev.ball_hit_backboard &&
        y_target_dir_ != 0.0f &&
        ev.backboard_side == hs.target_team &&
        (world.GetBall().has_been_touched || hs.touch_count > 0)) {
        const bool can_increase = (time_since_hit_ > kMinSpeedupInterval);
        if (can_increase) {
            time_since_hit_ = 0.0f;
            ++hs.backboard_saves;
            UpdateEscalation(hs);
        }
        y_target_dir_ = -y_target_dir_;
        hs.is_seeking = true;
        hs.target_team = (y_target_dir_ > 0.0f) ? Team::Orange : Team::Blue;
    }

    ApplyRocketSimHomingStep(hs, world);
}

} // namespace rl
