#include "ai/pid_controllers.hpp"

#include "core/constants.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

namespace {

constexpr float kPi = 3.14159265358979323846f;

[[nodiscard]] inline float ClampUnit(float v) noexcept {
    return std::clamp(v, -1.0f, 1.0f);
}

[[nodiscard]] inline float WrapAngle(float a) noexcept {
    while (a > kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

} // namespace

float ComputeSignedSteerAngle(const CarState& car, const Vec3& target_pos) noexcept {
    const Vec3 local = car.orient.UnrotateVec(target_pos - car.pos);
    // +steer turns RIGHT (-Y in car local frame), -steer turns LEFT (+Y).
    return std::atan2(-local.y, local.x);
}

Vec3 ComputeNearestSurfaceNormal(const CarState& car, const PhysicsWorld& world) noexcept {
    if (car.pos.z > 160.0f) {
        Vec3 n{};
        const float sd = world.GetArena().SignedDistance(car.pos, n);
        if (sd < 280.0f && (n.z >= -0.25f || sd < 90.0f)) {
            return n;
        }
    }
    return Vec3::UnitZ();
}

void ComputeGroundDriveInput(const CarState& car,
                             const Vec3& target_pos,
                             float target_speed,
                             bool allow_boost,
                             const DifficultyProfile& profile,
                             CarInput& out) noexcept {
    const Vec3 to_target = target_pos - car.pos;
    const Vec3 local = car.orient.UnrotateVec(to_target);
    const float dist = std::hypot(local.x, local.y);

    const Mat3 basis = car.orient.ToMat3();
    const float forward_speed = car.vel.Dot(basis.Forward());
    const float total_speed = car.vel.Length();
    const Vec3 local_ang_vel = car.orient.UnrotateVec(car.ang_vel);

    // +steer turns RIGHT (-Y local), -steer turns LEFT (+Y local)
    const float angle_err = std::atan2(-local.y, local.x);
    const float abs_angle = std::fabs(angle_err);

    // Reverse for short distances directly behind the car when nearly stationary,
    // or when trapped facing into the back of a goal pocket.
    const bool in_goal_pocket = std::fabs(car.pos.y) > cfg::ARENA_EXTENT_Y + 5.0f;
    const bool should_reverse = in_goal_pocket
        ? ((local.x < -15.0f) && (dist < 1500.0f) && (abs_angle > 1.80f) && (forward_speed < 600.0f))
        : ((local.x < -20.0f) && (dist < 220.0f) && (forward_speed < 250.0f) && (abs_angle > 2.35f));

    if (should_reverse) {
        const float rev_angle = std::atan2(-local.y, -local.x);
        out.throttle = -1.0f;
        out.steer = ClampUnit(rev_angle * 2.8f);
        out.handbrake = false;
        out.boost = false;
        return;
    }

    // Aggressive powerslide pivot for Gold+ (tighter threshold at Champion+):
    // engage on sharp turns (> 1.00 rad at any speed > 380, including full 180s),
    // or medium pivots (> 0.48/0.55 rad) at moderate ground speeds (< 1050 uu/s)
    // where drift doesn't cause high-speed sideways skidding past the ball/net.
    const float pivot_thresh = (profile.tier >= BotDifficulty::Champion) ? 0.48f : 0.55f;
    const bool skip_tiny_adjust = (dist < 140.0f && abs_angle < 0.85f);
    const bool speed_safe_for_pivot = (forward_speed < 1050.0f) || (abs_angle > 1.00f);
    if (profile.allow_powerslide && !skip_tiny_adjust && speed_safe_for_pivot &&
        abs_angle > pivot_thresh && forward_speed > 380.0f) {
        out.handbrake = true;
    } else {
        out.handbrake = false;
    }

    // Speed-sensitive steering PD (damps yaw rate to prevent high-speed wobble)
    const float speed_factor = std::clamp(total_speed / 1400.0f, 0.25f, 1.0f);
    const float kp_steer = 3.4f / (0.62f + 0.55f * speed_factor);
    const float kd_steer = 0.22f;
    // Note: positive local_ang_vel.z is LEFT (-steer), negative is RIGHT (+steer)
    const float steer_cmd = kp_steer * angle_err + kd_steer * local_ang_vel.z;
    out.steer = ClampUnit(steer_cmd);

    // Desired speed capped by difficulty max_speed_fraction; avoid sluggish speed caps
    // on straight or shallow turns.
    const float capped_target_speed = std::min(
        target_speed,
        cfg::CAR_MAX_SPEED * profile.max_speed_fraction);

    float desired_speed = capped_target_speed;
    if (out.handbrake) {
        if (abs_angle > 1.85f) {
            // Brake-drift only when carrying high speed; preserve momentum when slow
            out.throttle = (forward_speed > 950.0f) ? -0.25f : 0.75f;
            if (abs_angle > 2.8f) {
                const float commit_sign = (std::fabs(local_ang_vel.z) > 0.35f)
                    ? ((local_ang_vel.z < 0.0f) ? 1.0f : -1.0f)
                    : ((angle_err >= 0.0f) ? 1.0f : -1.0f);
                out.steer = commit_sign;
            } else {
                out.steer = ClampUnit(angle_err * 3.0f);
            }
        } else if (abs_angle >= 0.85f) {
            out.throttle = 0.80f;
        } else {
            out.throttle = 1.0f;
        }
        out.boost = false;
        if (!car.on_ground) {
            ComputeAerialAttitudeInput(car, basis.Forward(), Vec3::UnitZ(), out);
        }
        return;
    } else if (abs_angle > 1.65f) {
        desired_speed = std::min(desired_speed, 900.0f);
    } else if (abs_angle > 1.25f) {
        desired_speed = std::min(desired_speed, 1250.0f);
    }

    const float speed_err = desired_speed - forward_speed;
    if (abs_angle > 1.85f) {
        out.throttle = 0.55f;
    } else if (abs_angle > 1.25f) {
        out.throttle = 0.78f;
    } else if (speed_err > 35.0f) {
        out.throttle = 1.0f;
    } else if (speed_err < -40.0f) {
        out.throttle = ClampUnit(speed_err / 450.0f);
    } else {
        out.throttle = ClampUnit(0.55f + speed_err / 120.0f);
    }

    // Boost conservation: cut boost once supersonic & fast for high-conservation tiers,
    // and reserve a small aerial/save buffer (< 18 boost) at cruise speed when far from target.
    const bool supersonic_conserve =
        (profile.boost_conservation >= 0.7f) &&
        car.is_supersonic &&
        (forward_speed > 2240.0f);
    const bool reserve_buffer =
        (profile.boost_conservation >= 0.95f) &&
        (car.boost < 18.0f) &&
        (forward_speed > 1320.0f) &&
        (dist > 650.0f) &&
        (std::fabs(car.pos.y) < cfg::ARENA_EXTENT_Y - 1200.0f) &&
        (!car.is_supersonic);

    out.boost = allow_boost &&
                !supersonic_conserve &&
                !reserve_buffer &&
                (car.boost > 1.0f) &&
                (abs_angle < 0.38f) &&
                (forward_speed < desired_speed - 35.0f) &&
                (desired_speed > cfg::CAR_MAX_GROUND_SPEED * 0.96f);

    // Gentle pitch/roll stabilization if slightly bumped off flat ground
    if (!car.on_ground) {
        ComputeAerialAttitudeInput(car, basis.Forward(), Vec3::UnitZ(), out);
    }
}

void ComputeAerialAttitudeInput(const CarState& car,
                                const Vec3& desired_forward,
                                const Vec3& desired_up,
                                CarInput& out) noexcept {
    const Vec3 fwd = desired_forward.NormalizedSafe(car.orient.ToMat3().Forward());

    // Orthonormalize desired_up against fwd
    Vec3 up_proj = desired_up - fwd * fwd.Dot(desired_up);
    if (up_proj.LengthSq() < 1e-6f) {
        // Fallback perpendicular up
        const Vec3 ref = (std::fabs(fwd.z) < 0.9f) ? Vec3::UnitZ() : Vec3::UnitX();
        up_proj = ref - fwd * fwd.Dot(ref);
    }
    const Vec3 up = up_proj.NormalizedSafe(Vec3::UnitZ());
    const Vec3 left = up.Cross(fwd).NormalizedSafe(Vec3::UnitY());

    // Build target rotation matrix -> quaternion via shortest-arc local error
    const Mat3 target_m = Mat3::FromAxes(fwd, left, up);
    const Mat3 cur_m = car.orient.ToMat3();
    const Mat3 err_m = cur_m.Transpose() * target_m;

    // Extract axis-angle rotation vector from err_m in car local space
    const float trace = err_m.cols[0].x + err_m.cols[1].y + err_m.cols[2].z;
    const float cos_theta = std::clamp(0.5f * (trace - 1.0f), -1.0f, 1.0f);
    const float theta = std::acos(cos_theta);

    Vec3 rot_vec{};
    if (theta > 1e-4f) {
        Vec3 axis{
            err_m.cols[1].z - err_m.cols[2].y,
            err_m.cols[2].x - err_m.cols[0].z,
            err_m.cols[0].y - err_m.cols[1].x
        };
        const float axis_len = axis.Length();
        if (axis_len > 1e-5f) {
            rot_vec = axis * (theta / axis_len);
        } else {
            // 180-degree singularity: extract unit rotation axis from largest diagonal
            // entry of symmetric R = 2*u*u^T - I.
            const float d0 = err_m.cols[0].x;
            const float d1 = err_m.cols[1].y;
            const float d2 = err_m.cols[2].z;
            Vec3 u{1.0f, 0.0f, 0.0f};
            if (d0 >= d1 && d0 >= d2) {
                const float ux = std::sqrt(std::max(0.0f, 0.5f * (d0 + 1.0f)));
                const float uy = (ux > 1e-4f) ? ((err_m.cols[0].y + err_m.cols[1].x) * 0.25f / ux) : 0.0f;
                const float uz = (ux > 1e-4f) ? ((err_m.cols[0].z + err_m.cols[2].x) * 0.25f / ux) : 0.0f;
                u = Vec3{ux, uy, uz};
            } else if (d1 >= d2) {
                const float uy = std::sqrt(std::max(0.0f, 0.5f * (d1 + 1.0f)));
                const float ux = (uy > 1e-4f) ? ((err_m.cols[0].y + err_m.cols[1].x) * 0.25f / uy) : 0.0f;
                const float uz = (uy > 1e-4f) ? ((err_m.cols[1].z + err_m.cols[2].y) * 0.25f / uy) : 0.0f;
                u = Vec3{ux, uy, uz};
            } else {
                const float uz = std::sqrt(std::max(0.0f, 0.5f * (d2 + 1.0f)));
                const float ux = (uz > 1e-4f) ? ((err_m.cols[0].z + err_m.cols[2].x) * 0.25f / uz) : 0.0f;
                const float uy = (uz > 1e-4f) ? ((err_m.cols[1].z + err_m.cols[2].y) * 0.25f / uz) : 0.0f;
                u = Vec3{ux, uy, uz};
            }
            rot_vec = u.NormalizedSafe(Vec3::UnitX()) * kPi;
        }
    }

    // Local angular velocities matching SPEC.md sign conventions:
    // +roll around +X (lw.x), +pitch around -Y (-lw.y), +yaw around -Z (-lw.z)
    const Vec3 lw = cur_m.TransposeMultiply(car.ang_vel);

    const float roll_err = WrapAngle(rot_vec.x);
    const float pitch_err = WrapAngle(-rot_vec.y);
    const float yaw_err = WrapAngle(-rot_vec.z);

    // Prioritize aiming the nose (pitch/yaw) before rolling if nose error is large
    const float nose_align = std::clamp(cur_m.Forward().Dot(fwd), 0.0f, 1.0f);
    const float roll_weight = 0.25f + 0.75f * nose_align;

    constexpr float kp_pitch = 4.6f;
    constexpr float kd_pitch = 0.95f;
    constexpr float kp_yaw = 4.4f;
    constexpr float kd_yaw = 0.95f;
    constexpr float kp_roll = 3.6f;
    constexpr float kd_roll = 0.72f;

    out.pitch = ClampUnit(kp_pitch * pitch_err - kd_pitch * (-lw.y));
    out.yaw = ClampUnit(kp_yaw * yaw_err - kd_yaw * (-lw.z));
    out.roll = ClampUnit(roll_weight * (kp_roll * roll_err - kd_roll * lw.x));
}

void ComputeAerialBoostFlightInput(const CarState& car,
                                  const Vec3& intercept_pos,
                                  float time_remaining,
                                  const Vec3& desired_up,
                                  const DifficultyProfile& profile,
                                  CarInput& out) noexcept {
    const float dt_rem = std::max(time_remaining, 0.05f);
    const Vec3 gravity_comp{0.0f, 0.0f, 0.5f * cfg::GRAVITY_Z * dt_rem * dt_rem};
    const Vec3 req_disp = intercept_pos - car.pos - car.vel * dt_rem - gravity_comp;
    const Vec3 req_accel = req_disp * (2.0f / (dt_rem * dt_rem));

    const float accel_mag = req_accel.Length();
    const Vec3 to_target = (intercept_pos - car.pos).NormalizedSafe(Vec3::UnitX());

    Vec3 aim_dir = to_target;
    if (accel_mag > 60.0f) {
        aim_dir = req_accel / accel_mag;
    }

    // Blend slightly toward direct line-of-sight when very close to impact
    if (dt_rem < 0.16f) {
        aim_dir = Vec3::Lerp(aim_dir, to_target, 0.65f).NormalizedSafe(to_target);
    }

    ComputeAerialAttitudeInput(car, aim_dir, desired_up, out);
    out.throttle = 1.0f; // slight air forward bias

    const Vec3 car_fwd = car.orient.ToMat3().Forward();
    const float align = car_fwd.Dot(aim_dir);

    // Boost duty-cycle: boost strongly when aligned and needing acceleration
    const float needed_boost_frac = std::clamp(accel_mag / cfg::CAR_BOOST_ACCEL, 0.0f, 1.5f);
    const float align_thresh = (profile.tier >= BotDifficulty::Champion) ? 0.72f : 0.80f;

    out.boost = (car.boost > 0.5f) &&
                (align > align_thresh) &&
                (needed_boost_frac > 0.18f || dt_rem < 0.25f);
}

} // namespace rl
