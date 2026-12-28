#include "physics/ball_physics.hpp"

#include "core/constants.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

namespace {

constexpr float kBallInertiaFactor = 0.4f; // I = 0.4 * M * R^2 (solid sphere)
constexpr float kMicroBounceVelThreshold = 8.0f;

} // namespace

Vec3 ComputeHeatseekerAccel(const BallState& ball, const HeatseekerState& hs) {
    if (!hs.active || ball.is_frozen || ball.spiked_by_car_id >= 0) {
        return Vec3::Zero();
    }

    const float target_y = (hs.target_team == Team::Orange)
        ? cfg::ARENA_EXTENT_Y
        : -cfg::ARENA_EXTENT_Y;
    const Vec3 target_pos{0.0f, target_y, 320.0f};

    const Vec3 to_target = target_pos - ball.pos;
    const Vec3 fallback_dir{0.0f, (hs.target_team == Team::Orange) ? 1.0f : -1.0f, 0.0f};
    const Vec3 desired_dir = to_target.NormalizedSafe(fallback_dir);

    const float target_speed = std::clamp(
        hs.current_target_speed > 100.0f ? hs.current_target_speed : 2000.0f,
        1200.0f,
        cfg::BALL_MAX_SPEED);
    const Vec3 desired_vel = desired_dir * target_speed;

    // Strong proportional velocity steering + partial gravity compensation so the
    // ball arcs cleanly into the opponent goal mouth without skimming the floor.
    const Vec3 steer_accel = (desired_vel - ball.vel) * 2.8f;
    const Vec3 gravity_comp{0.0f, 0.0f, -cfg::GRAVITY_Z * 0.72f};
    return (steer_accel + gravity_comp).ClampLength(4800.0f);
}

bool ResolveBallArenaCollision(
    BallState& ball,
    const Arena& arena,
    StepEvents* events) noexcept {
    const float radius = EffectiveBallRadius(ball);
    Vec3 normal{};
    float pen = 0.0f;
    if (!arena.ClosestSurfacePoint(ball.pos, radius, normal, pen)) {
        return false;
    }

    ball.pos += normal * pen;

    const float vn = ball.vel.Dot(normal);
    if (vn < 0.0f) {
        // Backboard hit detection (before reflecting velocity)
        if (events != nullptr &&
            std::fabs(normal.y) > 0.5f &&
            std::fabs(ball.pos.y) > 4950.0f &&
            std::fabs(ball.pos.y) <= cfg::ARENA_EXTENT_Y + radius &&
            std::fabs(ball.pos.x) < 1800.0f &&
            ball.pos.z < 1300.0f &&
            -vn > 120.0f) {
            events->ball_hit_backboard = true;
            events->backboard_side = (ball.pos.y > 0.0f) ? Team::Orange : Team::Blue;
            events->backboard_hit_pos = ball.pos - normal * radius;
            events->backboard_hit_speed = ball.vel.Length();
        }

        const float rest = ball.is_beach_ball ? kBeachBallRestitution : cfg::BALL_RESTITUTION;
        const float e = (-vn > kMicroBounceVelThreshold) ? rest : 0.0f;
        const Vec3 v_n = normal * vn;
        const Vec3 v_t = ball.vel - v_n;

        // Tangential friction and linear <-> angular spin transfer
        const Vec3 r = -normal * radius;
        const Vec3 v_contact = v_t + ball.ang_vel.Cross(r);
        const float v_contact_len = v_contact.Length();
        if (v_contact_len > 1e-4f) {
            const float m = ball.is_beach_ball ? (cfg::BALL_MASS * 0.42f) : cfg::BALL_MASS;
            const float r_sq = radius * radius;
            const float inertia = kBallInertiaFactor * m * r_sq;
            const float eff_mass = 1.0f / (1.0f / m + r_sq / inertia);
            const float j_stop = eff_mass * v_contact_len;
            const float normal_impulse = m * (1.0f + e) * (-vn);
            // Include gravity normal support impulse when rolling along floor/ramps
            const float grav_support = m * std::fabs(cfg::GRAVITY_Z) * cfg::DT * std::max(0.0f, normal.z);
            const float j_max = cfg::BALL_FRICTION * std::max(normal_impulse, grav_support);
            const float j_mag = std::min(j_stop, j_max);

            const Vec3 j_t = (-v_contact / v_contact_len) * j_mag;
            ball.vel += j_t / m;
            ball.ang_vel += r.Cross(j_t) / inertia;
        }

        const float max_spd = ball.is_beach_ball ? kBeachBallMaxSpeed : cfg::BALL_MAX_SPEED;
        const float max_ang = ball.is_beach_ball ? kBeachBallMaxAngSpeed : cfg::BALL_MAX_ANG_SPEED;
        ball.vel -= normal * ((1.0f + e) * vn);
        ball.vel = ball.vel.ClampLength(max_spd);
        ball.ang_vel = ball.ang_vel.ClampLength(max_ang);
    }
    return true;
}

void StepBall(
    BallState& ball,
    const Arena& arena,
    float dt,
    StepEvents* events) noexcept {
    if (dt <= 0.0f) {
        return;
    }

    if (ball.is_frozen) {
        ball.vel = Vec3::Zero();
        ball.ang_vel = Vec3::Zero();
        ball.frozen_timer -= dt;
        if (ball.frozen_timer <= 0.0f) {
            ball.is_frozen = false;
            ball.frozen_timer = 0.0f;
        }
        return;
    }

    if (ball.spiked_by_car_id >= 0) {
        ball.pos += ball.vel * dt;
        ResolveBallArenaCollision(ball, arena, events);
        return;
    }

    const float max_spd = ball.is_beach_ball ? kBeachBallMaxSpeed : cfg::BALL_MAX_SPEED;
    const float max_ang = ball.is_beach_ball ? kBeachBallMaxAngSpeed : cfg::BALL_MAX_ANG_SPEED;
    const float grav_z = ball.is_beach_ball ? (cfg::GRAVITY_Z * kBeachBallGravityScale) : cfg::GRAVITY_Z;
    const float air_drag = ball.is_beach_ball ? kBeachBallAirDrag : cfg::BALL_AIR_DRAG;

    // Clamp initial angular velocity
    ball.ang_vel = ball.ang_vel.ClampLength(max_ang);

    // Authentic Rocket League air physics:
    //   - Standard modes (Soccar/Heatseeker/Rumble/FreePlay): NO Magnus curve in mid-air (spin only affects bounces/dribbles)
    //   - Beach Ball mode: horizontal sidespin curves strongly, while vertical backspin only adds gentle float
    //     (capped strictly below gravity so the ball never rockets upward into the ceiling).
    Vec3 magnus_accel = Vec3::Zero();
    if (ball.is_beach_ball) {
        const Vec3 raw_m = ball.ang_vel.Cross(ball.vel);
        Vec3 horiz{raw_m.x * kBeachBallMagnusXY, raw_m.y * kBeachBallMagnusXY, 0.0f};
        horiz = horiz.ClampLength(kBeachBallMaxMagnusXY);
        const float lift_z = std::clamp(raw_m.z * kBeachBallMagnusZ, -kBeachBallMaxDropZ, kBeachBallMaxLiftZ);
        magnus_accel = Vec3{horiz.x, horiz.y, lift_z};
    }
    const Vec3 total_accel{
        ball.external_accel.x + magnus_accel.x,
        ball.external_accel.y + magnus_accel.y,
        grav_z + ball.external_accel.z + magnus_accel.z
    };

    ball.vel += total_accel * dt;

    // Aerodynamic drag (+ gentle spin decay on light Beach Ball)
    const float drag_factor = std::max(0.0f, 1.0f - air_drag * dt);
    ball.vel *= drag_factor;
    ball.vel = ball.vel.ClampLength(max_spd);
    if (ball.is_beach_ball) {
        ball.ang_vel *= std::max(0.0f, 1.0f - kBeachBallSpinDrag * dt);
    }

    // Integrate position
    ball.pos += ball.vel * dt;

    // Integrate orientation from angular velocity
    const float ang_speed = ball.ang_vel.Length();
    if (ang_speed > 1e-6f) {
        const Quat dq = Quat::FromAxisAngle(ball.ang_vel / ang_speed, ang_speed * dt);
        ball.orient = (dq * ball.orient).Normalized();
    }

    // Arena collision & spin transfer
    ResolveBallArenaCollision(ball, arena, events);
}

} // namespace rl
