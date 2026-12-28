#include "physics/car_physics.hpp"

#include "core/constants.hpp"
#include "math/geometry.hpp"
#include "physics/ball_physics.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

namespace {

constexpr float kWheelOffsetX = 38.0f;
constexpr float kWheelOffsetY = 29.0f;
constexpr float kWheelRayStartZ = 4.0f;
constexpr float kWheelRayLength = 32.0f;      // 28 uu below car.pos
constexpr float kBallWheelRayLength = 36.0f;  // 32 uu below car.pos (>= 24 uu for R=92.75 ball)
constexpr float kWheelRestLength = 28.0f;     // Equilibrium hit_dist=21.01 at Z=17.01 -> comp=6.99

constexpr float kStickyAccel = 325.0f; // Exact RL base sticky force (0.5 * |GRAVITY_Z|)
constexpr float kSpringAccelPerUU = (650.0f + kStickyAccel) / (4.0f * 6.99f); // Exact equilibrium at Z=17.01
constexpr float kSuspensionDamp = 24.0f;

constexpr float kBrakeAccel = 3500.0f;
constexpr float kCoastDragAccel = 525.0f;
constexpr float kOverMaxRollingDrag = 45.0f;
constexpr float kCarMaxAngSpeed = 5.5f;

// Exact RocketSim (RLConst.h) flip, air-control & auto-roll constants
constexpr float kAirBoostAccel = 3175.0f / 3.0f;       // 1058.333 uu/s^2 in air
constexpr float kAirThrottleAccel = 200.0f / 3.0f;     // 66.667 uu/s^2 in air
constexpr float kFlipTorqueX = 260.0f;                 // Roll torque (rad/s^2)
constexpr float kFlipTorqueY = 224.0f;                 // Pitch torque (rad/s^2)
constexpr float kFlipPitchlockExtraTime = 0.30f;
constexpr float kJumpMinTime = 0.025f;                 // 3 ticks @ 120 Hz
constexpr float kJumpResetTimePad = 0.025f;
constexpr float kFlipForwardMaxSpeedScale = 1.0f;
constexpr float kFlipSideMaxSpeedScale = 1.9f;
constexpr float kFlipBackwardMaxSpeedScale = 2.5f;
constexpr float kFlipBackwardScaleX = 16.0f / 15.0f;
constexpr float kPowerslideRiseRate = 5.0f;
constexpr float kPowerslideFallRate = 2.0f;
constexpr float kAutoFlipAngSpeed = 9.8f;
constexpr float kFlipZDampStart = 0.15f;
constexpr float kFlipZDampEnd = 0.21f;
constexpr float kFlipZDamp120 = 0.35f;
constexpr float kAutoRollForce = 100.0f;               // Downward (no bounce)
constexpr float kAutoRollTorque = 80.0f;
constexpr float kCarTorqueScale = (2.0f * 3.14159265f / 65536.0f) * 1000.0f;
constexpr float kRollTorque = 400.0f * kCarTorqueScale;
constexpr float kPitchTorque = 130.0f * kCarTorqueScale;
constexpr float kYawTorque = 95.0f * kCarTorqueScale;
constexpr float kRollDamp = 50.0f * kCarTorqueScale;
constexpr float kPitchDamp = 30.0f * kCarTorqueScale;
constexpr float kYawDamp = 20.0f * kCarTorqueScale;

constexpr std::array<Vec3, 4> kWheelLocalOrigins = {{
    { kWheelOffsetX,  kWheelOffsetY, kWheelRayStartZ}, // Front-Left
    { kWheelOffsetX, -kWheelOffsetY, kWheelRayStartZ}, // Front-Right
    {-kWheelOffsetX,  kWheelOffsetY, kWheelRayStartZ}, // Rear-Left
    {-kWheelOffsetX, -kWheelOffsetY, kWheelRayStartZ}  // Rear-Right
}};

// RocketSim throttle acceleration curve (uu/s^2) for forward speed |vf|
inline float EvalThrottleAccel(float abs_vf) noexcept {
    if (abs_vf >= cfg::CAR_MAX_GROUND_SPEED) {
        return 0.0f;
    }
    if (abs_vf < 1400.0f) {
        // Linear from 1600 at 0 uu/s to 160 at 1400 uu/s
        return 1600.0f - (1440.0f / 1400.0f) * abs_vf;
    }
    // Linear from 160 at 1400 uu/s to 0 at 1410 uu/s
    const float t = (abs_vf - 1400.0f) / 10.0f;
    return 160.0f * std::max(0.0f, 1.0f - t);
}

// RocketSim steering curvature (1 / uu) vs |vf|
inline float EvalSteerCurvature(float abs_vf) noexcept {
    struct Key {
        float speed;
        float curv;
    };
    constexpr std::array<Key, 6> kCurve = {{
        {   0.0f, 0.00690f},
        { 500.0f, 0.00398f},
        {1000.0f, 0.00235f},
        {1500.0f, 0.001375f},
        {1750.0f, 0.00110f},
        {2300.0f, 0.00088f}
    }};

    if (abs_vf <= kCurve.front().speed) {
        return kCurve.front().curv;
    }
    for (size_t i = 1; i < kCurve.size(); ++i) {
        if (abs_vf <= kCurve[i].speed) {
            const float t = (abs_vf - kCurve[i - 1].speed) /
                            (kCurve[i].speed - kCurve[i - 1].speed);
            return kCurve[i - 1].curv + (kCurve[i].curv - kCurve[i - 1].curv) * t;
        }
    }
    return kCurve.back().curv;
}

// RocketSim POWERSLIDE_STEER_ANGLE_FROM_SPEED_CURVE ({0 -> 0.39235, 2500 -> 0.12610})
// mapped via effective wheelbase (77.33 uu) into steering curvature (1 / uu).
inline float EvalPowerslideSteerCurvature(float abs_vf) noexcept {
    constexpr float kCurv0 = 0.39235f / 77.33f;    // 0.005074
    constexpr float kCurv2500 = 0.12610f / 77.33f; // 0.001631
    const float t = std::clamp(abs_vf / 2500.0f, 0.0f, 1.0f);
    return kCurv0 + (kCurv2500 - kCurv0) * t;
}

inline float ClampUnit(float v) noexcept {
    return std::clamp(v, -1.0f, 1.0f);
}

} // namespace

void StepCar(
    CarState& car,
    const CarInput& input,
    bool prev_jump,
    const Arena& arena,
    const BallState& ball,
    float dt) noexcept {
    if (car.is_demolished || dt <= 0.0f) {
        return;
    }

    if (car.bump_cooldown_timer > 0.0f) {
        car.bump_cooldown_timer = std::max(0.0f, car.bump_cooldown_timer - dt);
        if (car.bump_cooldown_timer <= 0.0f) {
            car.last_bumped_car_id = -1;
        }
    }
    if (car.bump_air_timer > 0.0f) {
        car.bump_air_timer = std::max(0.0f, car.bump_air_timer - dt);
    }
    if (car.ball_hit_extra_cooldown > 0.0f) {
        car.ball_hit_extra_cooldown = std::max(0.0f, car.ball_hit_extra_cooldown - dt);
    }

    // Clamp control inputs to [-1, 1]
    float eff_throttle = ClampUnit(input.throttle);
    const float eff_steer = ClampUnit(input.steer);
    const float eff_pitch = ClampUnit(input.pitch);
    float eff_yaw = ClampUnit(input.yaw);
    float eff_roll = ClampUnit(input.roll);
    bool eff_boost = input.boost;
    const bool eff_handbrake = input.handbrake;

    // Rumble Disruptor overrides throttle & boost
    if (car.disruptor_active) {
        eff_throttle = 1.0f;
        eff_boost = true;
    }

    // Exact RocketSim Car::_UpdateBoost minimum 0.10s boost activation latch
    if (car.boost > 0.0f) {
        if (car.is_boosting) {
            car.is_boosting = (eff_boost || car.boosting_timer < cfg::CAR_BOOST_MIN_TIME);
        } else {
            car.is_boosting = eff_boost;
        }
    } else {
        car.is_boosting = false;
    }
    if (car.is_boosting) {
        car.boosting_timer += dt;
    } else {
        car.boosting_timer = 0.0f;
    }

    const bool boost_active = car.is_boosting;
    if (boost_active) {
        // Holding boost implies forward throttle on ground if not braking
        if (eff_throttle >= 0.0f) {
            eff_throttle = 1.0f;
        }
    }

    const Mat3 basis = car.orient.ToMat3();
    const Vec3 forward = basis.Forward();
    const Vec3 right = basis.Right();
    const Vec3 up = basis.Up();

    const bool jump_pressed = input.jump && !prev_jump;

    // 1. Wheel raycasts against Arena and Ball
    const bool suppress_ground_snap =
        (car.bump_air_timer > 0.0f) ||
        (car.is_jumping && car.jump_timer < 0.08f) ||
        (car.has_jumped && !car.is_jumping && !car.has_flipped &&
         (car.jump_timer + car.air_time_since_jump) < (kJumpMinTime + kJumpResetTimePad));
    uint8_t arena_wheels = 0;
    uint8_t ball_wheels = 0;
    Vec3 avg_normal = Vec3::Zero();
    float total_compression = 0.0f;

    const Vec3 ray_dir = -up;
    for (size_t i = 0; i < 4; ++i) {
        WheelState& ws = car.wheels[i];
        ws = WheelState{};

        const Vec3 origin = car.pos + basis.Multiply(kWheelLocalOrigins[i]);

        Vec3 hit_pt{};
        Vec3 hit_norm{};
        float hit_dist = 0.0f;
        if (!suppress_ground_snap &&
            arena.Raycast(origin, ray_dir, kWheelRayLength, hit_pt, hit_norm, hit_dist)) {
            ws.in_contact = true;
            ws.contact_point = hit_pt;
            ws.contact_normal = hit_norm;
            ws.suspension_compression = std::max(0.0f, kWheelRestLength - hit_dist);
            ++arena_wheels;
            avg_normal += hit_norm;
            total_compression += ws.suspension_compression;
        }

        // Check wheel contact against the ball for infinite flip reset
        if (ball.spiked_by_car_id != static_cast<int8_t>(car.id)) {
            float b_dist = 0.0f;
            Vec3 b_norm{};
            if (RaycastSphere(origin, ray_dir, kBallWheelRayLength, ball.pos,
                              EffectiveBallRadius(ball), b_dist, b_norm)) {
                ++ball_wheels;
                if (!ws.in_contact) {
                    ws.in_contact = true;
                    ws.contact_point = origin + ray_dir * b_dist;
                    ws.contact_normal = b_norm;
                    ws.suspension_compression = std::max(0.0f, kWheelRestLength - b_dist);
                }
            }
        }
    }

    car.wheels_on_ground = arena_wheels;
    car.wheels_on_ball = (ball_wheels == 4);

    if (arena_wheels > 0) {
        avg_normal = avg_normal.NormalizedSafe(up);
    } else {
        avg_normal = up;
    }

    if (!suppress_ground_snap && arena_wheels >= 3) {
        car.on_ground = true;
        car.has_jumped = false;
        car.has_double_jumped = false;
        car.has_flipped = false;
        car.air_time_since_jump = 0.0f;
        car.flip_timer = 0.0f;
        car.is_jumping = false;
        car.jump_timer = 0.0f;
        car.is_auto_flipping = false;
        car.auto_flip_timer = 0.0f;
    } else if (arena_wheels == 0) {
        car.on_ground = false;
    }

    // Infinite flip reset when all 4 wheels touch the ball while airborne
    if (!car.on_ground && !suppress_ground_snap && car.wheels_on_ball) {
        car.has_jumped = false;
        car.has_double_jumped = false;
        car.has_flipped = false;
        car.air_time_since_jump = 0.0f;
        car.flip_timer = 0.0f;
    }

    // Detect upside-down / side resting contact on floor or ramp for Auto-Flip & Auto-Roll
    const Vec3 contact_n = car.has_world_contact ? car.world_contact_normal : Vec3::UnitZ();
    const bool touching_floor_chassis =
        !car.on_ground && car.has_world_contact && (contact_n.z > cfg::CAR_AUTOFLIP_NORMZ_THRESH);
    const float up_dot_ground = up.Dot(contact_n);
    const bool flipped_on_ground = touching_floor_chassis && (up_dot_ground < 0.45f);

    // 2. Auto-Flip (when upside-down / on side on ground and pressing Jump, or steer/roll while flat on roof)
    const bool in_active_flip = car.has_flipped && (car.flip_timer < cfg::FLIP_TORQUE_TIME);
    const bool roof_steer_recover =
        !in_active_flip && touching_floor_chassis && (up_dot_ground <= -0.78f) &&
        (std::fabs(eff_steer) > 0.15f || std::fabs(eff_roll) > 0.15f);
    bool auto_flip_triggered = false;
    if (((flipped_on_ground && jump_pressed) || roof_steer_recover) && !car.is_auto_flipping) {
        auto_flip_triggered = (flipped_on_ground && jump_pressed);
        const float roll_align = forward.Dot(up.Cross(contact_n));
        float sign = 1.0f;
        if (std::fabs(eff_roll) > 0.15f) {
            sign = (eff_roll > 0.0f) ? 1.0f : -1.0f;
        } else if (std::fabs(eff_steer) > 0.15f) {
            sign = (eff_steer > 0.0f) ? 1.0f : -1.0f;
        } else if (std::fabs(roll_align) > 0.05f) {
            sign = (roll_align > 0.0f) ? 1.0f : -1.0f;
        }

        const float roll_angle = std::acos(std::clamp(up_dot_ground, -1.0f, 1.0f));
        car.is_auto_flipping = true;
        car.auto_flip_timer = std::max(0.24f, cfg::CAR_AUTOFLIP_TIME * (roll_angle / 3.14159265f));
        car.auto_flip_torque_scale = sign;

        const float pop_impulse = auto_flip_triggered ? cfg::CAR_AUTOFLIP_IMPULSE : 175.0f;
        const float cur_vn = car.vel.Dot(contact_n);
        if (cur_vn < pop_impulse) {
            car.vel += contact_n * (pop_impulse - std::min(cur_vn, 0.0f));
        } else {
            car.vel += contact_n * (pop_impulse * 0.5f);
        }
        car.is_jumping = false;
        car.has_flipped = false;
        car.flip_timer = 0.0f;
    }

    // 2b. Jump, Jump-Hold, Double Jump, and Directional Flip
    if (!auto_flip_triggered && car.on_ground && jump_pressed && !car.has_jumped) {
        car.on_ground = false;
        car.has_jumped = true;
        car.is_jumping = true;
        car.jump_timer = 0.0f;
        car.air_time_since_jump = 0.0f;
        car.vel += up * cfg::JUMP_IMPULSE;
    } else if (!auto_flip_triggered && !car.on_ground && !car.is_auto_flipping &&
               jump_pressed && !car.has_double_jumped && !car.has_flipped) {
        const bool within_flip_window =
            (!car.has_jumped) || (car.air_time_since_jump <= cfg::FLIP_WINDOW_SECONDS);
        if (within_flip_window) {
            const float dodge_fwd = -eff_pitch;
            const float steer_or_roll =
                eff_handbrake ? eff_steer
                              : (std::fabs(eff_yaw) >= std::fabs(eff_roll) ? eff_yaw : eff_roll);
            const float dodge_left = -steer_or_roll;
            const float dodge_mag = std::hypot(dodge_fwd, dodge_left);

            if (dodge_mag >= 0.5f) {
                const float df = dodge_fwd / dodge_mag;
                const float dl = dodge_left / dodge_mag;
                car.has_flipped = true;
                car.has_double_jumped = true;
                car.is_jumping = false;
                car.flip_timer = 0.0f;
                car.flip_dir = Vec3{df, dl, 0.0f};

                // Horizontal world basis aligned with car nose
                const Vec3 horiz_fwd = Vec3{forward.x, forward.y, 0.0f}.NormalizedSafe(
                    Vec3{1.0f, 0.0f, 0.0f});
                const Vec3 horiz_left{-horiz_fwd.y, horiz_fwd.x, 0.0f};

                // Exact RocketSim speed-scaled flip impulse (side up to 1.9x, backward up to 2.5x * 16/15)
                const float forward_speed = car.vel.Dot(horiz_fwd);
                const float fwd_speed_ratio = std::min(1.0f, std::fabs(forward_speed) / cfg::CAR_MAX_SPEED);
                const bool dodge_backwards =
                    (std::fabs(forward_speed) < 100.0f)
                        ? (df < 0.0f)
                        : ((df >= 0.0f) != (forward_speed >= 0.0f));
                const float max_scale_x =
                    dodge_backwards ? kFlipBackwardMaxSpeedScale : kFlipForwardMaxSpeedScale;
                float impulse_x = df * cfg::FLIP_IMPULSE * (((max_scale_x - 1.0f) * fwd_speed_ratio) + 1.0f);
                if (dodge_backwards) {
                    impulse_x *= kFlipBackwardScaleX;
                }
                const float impulse_y =
                    dl * cfg::FLIP_IMPULSE * (((kFlipSideMaxSpeedScale - 1.0f) * fwd_speed_ratio) + 1.0f);

                car.vel += horiz_fwd * impulse_x + horiz_left * impulse_y;
            } else {
                car.has_double_jumped = true;
                car.is_jumping = false;
                car.vel += up * cfg::DOUBLE_JUMP_IMPULSE;
            }
        }
    }

    if (car.is_jumping) {
        if ((car.jump_timer < kJumpMinTime || input.jump) && car.jump_timer < cfg::JUMP_MAX_TIME) {
            const float hold_dt = std::min(dt, cfg::JUMP_MAX_TIME - car.jump_timer);
            car.vel += up * (cfg::JUMP_HOLD_ACCEL * hold_dt);
            car.jump_timer += dt;
        } else {
            car.is_jumping = false;
        }
    }

    if (!car.on_ground && car.has_jumped && !car.is_jumping) {
        car.air_time_since_jump += dt;
    }

    if (car.has_flipped) {
        car.flip_timer += dt;
    }

    // 3. Linear forces: Gravity, Suspension, Sticky Downforce, Throttle, Boost, Grip
    const float pre_grav_vn = car.on_ground ? car.vel.Dot(avg_normal) : 0.0f;
    car.vel.z += cfg::GRAVITY_Z * dt;

    // RocketSim vertical Z-damping during dodge flip:
    // After 0.15s, damp downward velocity for the ENTIRE remaining flip (not just 0.15..0.21s),
    // and damp upward velocity only inside 0.15..0.21s.
    if (!car.on_ground && car.has_flipped &&
        car.flip_timer >= kFlipZDampStart &&
        car.flip_timer < cfg::FLIP_TORQUE_TIME &&
        (car.vel.z < 0.0f || car.flip_timer < kFlipZDampEnd)) {
        const float damp = std::pow(1.0f - kFlipZDamp120, dt * 120.0f);
        car.vel.z *= damp;
    }

    if (car.external_force.LengthSq() > 0.0f) {
        car.vel += (car.external_force / cfg::CAR_MASS) * dt;
    }

    if (boost_active) {
        car.boost = std::max(0.0f, car.boost - cfg::CAR_BOOST_DRAIN_PER_SEC * dt);
        const float boost_accel = car.on_ground ? cfg::CAR_BOOST_ACCEL : kAirBoostAccel;
        car.vel += forward * (boost_accel * dt);
    }

    if (!car.on_ground && std::fabs(eff_throttle) > 0.01f) {
        car.vel += forward * (eff_throttle * kAirThrottleAccel * dt);
    }

    // Analog powerslide value (exact RocketSim rise 5/s, fall 2/s)
    if (eff_handbrake) {
        car.handbrake_val = std::min(1.0f, car.handbrake_val + kPowerslideRiseRate * dt);
    } else {
        car.handbrake_val = std::max(0.0f, car.handbrake_val - kPowerslideFallRate * dt);
    }

    if (car.on_ground) {
        // Project drive forces onto surface tangent plane
        Vec3 drive_fwd = forward - avg_normal * forward.Dot(avg_normal);
        drive_fwd = drive_fwd.NormalizedSafe(forward);
        Vec3 drive_right = right - avg_normal * right.Dot(avg_normal);
        drive_right = drive_right.NormalizedSafe(right);

        const float vf = car.vel.Dot(drive_fwd);
        const float vr = car.vel.Dot(drive_right);
        const float abs_vf = std::fabs(vf);

        // Exact RocketSim Car::_UpdateWheels sticky force:
        //   stickyForceScale = 0.5 + (fullStick ? (1 - |upwardsDir.z|) : 0)
        // Gives 0.5g (325) on floor/ceiling and 1.5g (975) on vertical walls while driving!
        const bool full_stick =
            (std::fabs(eff_throttle) >= 0.01f) || boost_active || (abs_vf > cfg::CAR_STOPPING_FORWARD_VEL);
        float sticky_scale = 0.5f;
        if (full_stick) {
            sticky_scale += 1.0f - std::clamp(std::fabs(avg_normal.z), 0.0f, 1.0f);
        }
        const float sticky_eff = sticky_scale * std::fabs(cfg::GRAVITY_Z);

        // Suspension spring + sticky downforce + normal damping (using pre-gravity vn)
        const float spring_acc =
            kSpringAccelPerUU * total_compression - sticky_eff - kSuspensionDamp * pre_grav_vn;
        car.vel += avg_normal * (spring_acc * dt);

        // Throttle / Brake / Coast (RocketSim STOPPING_FORWARD_VEL = 25 & no coast brake during handbrake)
        if (std::fabs(eff_throttle) > 0.01f) {
            if (!eff_handbrake && abs_vf > cfg::CAR_STOPPING_FORWARD_VEL && (eff_throttle * vf < 0.0f)) {
                // Full brake against current velocity
                const float dv = kBrakeAccel * eff_throttle * dt;
                if (std::fabs(dv) > abs_vf) {
                    car.vel -= drive_fwd * vf;
                } else {
                    car.vel += drive_fwd * dv;
                }
            } else {
                const float accel = EvalThrottleAccel(abs_vf);
                if (accel > 0.0f) {
                    const float new_vf = vf + accel * eff_throttle * dt;
                    // Clamp throttle-only acceleration to CAR_MAX_GROUND_SPEED
                    if (!boost_active && std::fabs(new_vf) > cfg::CAR_MAX_GROUND_SPEED) {
                        const float capped = std::copysign(cfg::CAR_MAX_GROUND_SPEED, new_vf);
                        car.vel += drive_fwd * (capped - vf);
                    } else {
                        car.vel += drive_fwd * (accel * eff_throttle * dt);
                    }
                } else if (!boost_active && abs_vf > cfg::CAR_MAX_GROUND_SPEED) {
                    const float drag = std::min(abs_vf - cfg::CAR_MAX_GROUND_SPEED,
                                                kOverMaxRollingDrag * dt);
                    car.vel -= drive_fwd * std::copysign(drag, vf);
                }
            }
        } else if (!eff_handbrake && abs_vf > 1e-4f) {
            // RocketSim full-stops below STOPPING_FORWARD_VEL (25 uu/s), coasts at 0.15*brake above
            const float brake_rate = (abs_vf < cfg::CAR_STOPPING_FORWARD_VEL) ? kBrakeAccel : kCoastDragAccel;
            const float decel = std::min(abs_vf, brake_rate * dt);
            car.vel -= drive_fwd * std::copysign(decel, vf);
        }

        // RocketSim slip-aware lateral tire friction + analog powerslide
        const float abs_vr = std::fabs(vr);
        const float slip_input = (abs_vr > 5.0f) ? (abs_vr / (abs_vf + abs_vr)) : 0.0f;
        // RocketSim LAT_FRICTION_CURVE: 1.0 at slip=0 down to 0.2 at slip=1 (kept snappy for recovery)
        const float lat_curve = 1.0f - 0.55f * slip_input;
        const float normal_grip = 20.0f * lat_curve;
        const float drift_grip = 1.85f * lat_curve;
        const float lat_grip = normal_grip + (drift_grip - normal_grip) * car.handbrake_val;
        const float lat_factor = std::min(1.0f, lat_grip * dt);
        car.vel -= drive_right * (vr * lat_factor);

        // Exact RocketSim ground steering + POWERSLIDE_STEER_ANGLE_FROM_SPEED_CURVE interpolation
        const float normal_curv = EvalSteerCurvature(abs_vf);
        const float slide_curv = EvalPowerslideSteerCurvature(abs_vf);
        const float curv = normal_curv + (slide_curv - normal_curv) * car.handbrake_val;
        float steer_v = vf;
        if (car.handbrake_val > 0.25f && abs_vf < 400.0f) {
            const float planar = std::hypot(vf, vr);
            const float sign = (abs_vf > 25.0f)
                                   ? (vf >= 0.0f ? 1.0f : -1.0f)
                                   : (eff_throttle < -0.1f ? -1.0f : 1.0f);
            steer_v = sign * std::max(abs_vf, planar * 0.78f);
        }
        const float target_yaw_rate = -eff_steer * steer_v * curv;

        // Align car Up smoothly to surface normal
        const Vec3 align_axis = up.Cross(avg_normal);
        const Vec3 local_align = basis.TransposeMultiply(align_axis);
        Vec3 local_omega = basis.TransposeMultiply(car.ang_vel);
        local_omega.x = local_align.x * 18.0f - local_omega.x * 0.3f;
        local_omega.y = local_align.y * 18.0f - local_omega.y * 0.3f;
        local_omega.z = target_yaw_rate;
        car.ang_vel = basis.Multiply(local_omega);
    } else {
        // Airborne partial wheel suspension (if 1-2 wheels touch) + per-wheel restoring torque
        Vec3 wheel_torque_local = Vec3::Zero();
        if (!suppress_ground_snap && arena_wheels > 0) {
            const float vn = car.vel.Dot(avg_normal);
            if (vn < 0.0f) {
                const float frac = static_cast<float>(arena_wheels) * 0.25f;
                const float spring_acc =
                    kSpringAccelPerUU * total_compression - kSuspensionDamp * vn * frac;
                car.vel += avg_normal * (std::max(0.0f, spring_acc) * dt);
            }
            // Per-wheel compression differential generates natural righting torque (r x F)
            const float front_c = car.wheels[0].suspension_compression + car.wheels[1].suspension_compression;
            const float rear_c = car.wheels[2].suspension_compression + car.wheels[3].suspension_compression;
            const float left_c = car.wheels[0].suspension_compression + car.wheels[2].suspension_compression;
            const float right_c = car.wheels[1].suspension_compression + car.wheels[3].suspension_compression;
            // Left compressed -> pushes left up -> +roll (+local_omega.x); Front compressed -> lifts nose -> -local_omega.y
            wheel_torque_local.x = (left_c - right_c) * 1.15f;
            wheel_torque_local.y = -(front_c - rear_c) * 1.15f;
        }

        // Airborne angular control
        if (eff_handbrake) {
            eff_roll = ClampUnit(eff_roll + eff_steer);
            eff_yaw = 0.0f;
        }

        Vec3 local_omega = basis.TransposeMultiply(car.ang_vel);

        if (car.is_auto_flipping) {
            car.auto_flip_timer -= dt;
            if (car.auto_flip_timer <= 0.0f || up_dot_ground > 0.92f) {
                car.is_auto_flipping = false;
                car.auto_flip_timer = 0.0f;
                local_omega.x *= 0.25f;
            } else {
                const float target_roll = car.auto_flip_torque_scale * kAutoFlipAngSpeed;
                const float blend = std::min(1.0f, 24.0f * dt);
                local_omega.x += (target_roll - local_omega.x) * blend;
                local_omega.y *= std::max(0.0f, 1.0f - 10.0f * dt);
                local_omega.z *= std::max(0.0f, 1.0f - 10.0f * dt);
            }
        } else {
            // Exact RocketSim Car::_UpdateAirTorque:
            // Flip applies raw dodgeTorque (260 roll / 224 pitch rad/s^2); orientation integrates
            // with that post-torque angular velocity (~7.37/7.67 rad/s) and then PostTick clamps
            // ang_vel back to 5.5 rad/s — matching real Rocket League's Bullet physics quirk!
            bool do_air_control = false;
            if (in_active_flip) {
                const float df = car.flip_dir.x;
                const float dl = car.flip_dir.y;

                float pitch_scale = 1.0f;
                if (std::fabs(df) > 1e-3f && eff_pitch * df > 0.0f) {
                    pitch_scale = 1.0f - std::min(std::fabs(eff_pitch), 1.0f);
                    do_air_control = true;
                }

                // RocketSim scales flipRelTorque inversely with tickTimeScale so torque-per-step
                // stays consistent with Bullet's 120 Hz impulse-like step above the 5.5 cap.
                const float tick_scale = std::max(0.25f, dt * 120.0f);
                local_omega.x += ((-dl) * kFlipTorqueX / tick_scale) * dt;
                local_omega.y += ((df * pitch_scale) * kFlipTorqueY / tick_scale) * dt;
            } else {
                do_air_control = true;
            }

            if (do_air_control && arena_wheels == 0) {
                float pitch_torque_scale = 1.0f;
                if (in_active_flip) {
                    pitch_torque_scale = 0.0f;
                } else if (car.has_flipped &&
                           car.flip_timer < cfg::FLIP_TORQUE_TIME + kFlipPitchlockExtraTime) {
                    pitch_torque_scale = 0.0f;
                } else if (touching_floor_chassis && up_dot_ground > -0.78f && up_dot_ground < 0.70f) {
                    pitch_torque_scale = 0.0f;
                }

                const float eff_p = eff_pitch * pitch_torque_scale;
                const float damp_pitch = kPitchDamp * (1.0f - std::fabs(eff_p));
                const float damp_yaw = kYawDamp * (1.0f - std::fabs(eff_yaw));

                local_omega.x += (eff_roll * kRollTorque - local_omega.x * kRollDamp) * dt;
                local_omega.y += (-eff_p * kPitchTorque - local_omega.y * damp_pitch) * dt;
                local_omega.z += (-eff_yaw * kYawTorque - local_omega.z * damp_yaw) * dt;
            }

            // Exact RocketSim-style Auto-Roll (downward pull, ZERO upward bounce!)
            if (!suppress_ground_snap && !car.is_jumping && !in_active_flip) {
                const bool partial_wheels =
                    (arena_wheels > 0 && arena_wheels < 4 && car.vel.Dot(avg_normal) <= 120.0f);
                const bool tilted_chassis =
                    (touching_floor_chassis && up_dot_ground > -0.78f && up_dot_ground < 0.98f &&
                     car.vel.Dot(contact_n) <= 100.0f);
                if (partial_wheels || tilted_chassis) {
                    const Vec3 ground_up = partial_wheels ? avg_normal : contact_n;
                    const Vec3 align_axis = up.Cross(ground_up);
                    const Vec3 local_align = basis.TransposeMultiply(align_axis);
                    const float tilt = std::acos(std::clamp(up.Dot(ground_up), -1.0f, 1.0f));
                    const float norm_gain =
                        (tilt > 1e-4f) ? std::min(3.0f, tilt / std::max(0.05f, std::sin(tilt))) : 1.0f;

                    // Downward auto-roll force pulls wheels gently onto the floor instead of bouncing
                    if (car.vel.Dot(ground_up) <= 40.0f) {
                        car.vel -= ground_up * (kAutoRollForce * dt);
                    }

                    const float target_ox = std::clamp(local_align.x * norm_gain * 18.0f, -kCarMaxAngSpeed, kCarMaxAngSpeed);
                    const float target_oy = std::clamp(local_align.y * norm_gain * 18.0f, -kCarMaxAngSpeed, kCarMaxAngSpeed);
                    const float blend = std::min(1.0f, kAutoRollTorque * 0.25f * dt);
                    local_omega.x += (target_ox - local_omega.x) * blend;
                    local_omega.y += (target_oy - local_omega.y) * blend;
                }
            }
            local_omega += wheel_torque_local * dt;
        }

        car.ang_vel = basis.Multiply(local_omega);
    }

    // 4. Speed cap & supersonic hysteresis (RocketSim: enter >= 2200, maintain >= 2100 for up to 1.0s)
    car.vel = car.vel.ClampLength(cfg::CAR_MAX_SPEED);
    const float speed = car.vel.Length();
    if (speed >= cfg::CAR_SUPERSONIC_ENTER) {
        car.is_supersonic = true;
        car.supersonic_timer = 0.0f;
    } else if (car.is_supersonic) {
        if (speed < cfg::CAR_SUPERSONIC_EXIT) {
            car.is_supersonic = false;
            car.supersonic_timer = 0.0f;
        } else {
            car.supersonic_timer += dt;
            if (car.supersonic_timer >= 1.0f) {
                car.is_supersonic = false;
                car.supersonic_timer = 0.0f;
            }
        }
    } else {
        car.supersonic_timer = 0.0f;
    }

    // 5. Integrate position and orientation (Bullet integrates BEFORE PostTick ang_vel clamp!)
    car.pos += car.vel * dt;

    const float ang_speed = car.ang_vel.Length();
    if (ang_speed > 1e-6f) {
        const Quat dq = Quat::FromAxisAngle(car.ang_vel / ang_speed, ang_speed * dt);
        car.orient = (dq * car.orient).Normalized();
    }

    // Post-tick angular velocity clamp (exact RocketSim Car::_PostTickUpdate)
    if (!car.is_auto_flipping) {
        car.ang_vel = car.ang_vel.ClampLength(kCarMaxAngSpeed);
    }
}

} // namespace rl
