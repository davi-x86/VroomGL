#include "render/camera.hpp"
#include "core/constants.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

namespace {

inline void StepDampedSpringFloat(float& value,
                                  float& velocity,
                                  float target,
                                  float omega,
                                  float zeta,
                                  float dt) noexcept {
    if (omega <= 1e-4f || dt <= 0.0f) {
        value = target;
        velocity = 0.0f;
        return;
    }
    const float z = std::clamp(zeta, 0.25f, 0.995f);
    const float omega_d = omega * std::sqrt(1.0f - z * z);
    const float err = value - target;
    const float decay = std::exp(-z * omega * dt);
    const float cos_d = std::cos(omega_d * dt);
    const float sin_d = std::sin(omega_d * dt);
    const float b = (velocity + z * omega * err) / omega_d;
    const float next_err = decay * (err * cos_d + b * sin_d);
    const float next_vel = decay * ((b * omega_d - err * z * omega) * cos_d -
                                    (err * omega_d + b * z * omega) * sin_d);
    value = target + next_err;
    velocity = next_vel;
}

inline void StepDampedSpringVec3(Vec3& value,
                                 Vec3& velocity,
                                 const Vec3& target,
                                 float omega,
                                 float zeta,
                                 float dt) noexcept {
    StepDampedSpringFloat(value.x, velocity.x, target.x, omega, zeta, dt);
    StepDampedSpringFloat(value.y, velocity.y, target.y, omega, zeta, dt);
    StepDampedSpringFloat(value.z, velocity.z, target.z, omega, zeta, dt);
}

} // namespace

Mat4 Mat4::Identity() noexcept {
    return Mat4{};
}

Mat4 Mat4::Perspective(float fov_y_rad, float aspect, float near_z, float far_z) noexcept {
    const float safe_aspect = std::max(aspect, 0.05f);
    const float tan_half = std::tan(fov_y_rad * 0.5f);
    const float f = (tan_half > 1e-6f) ? (1.0f / tan_half) : 1.0f;

    Mat4 out;
    out.m.fill(0.0f);
    out.m[0] = f / safe_aspect;
    out.m[5] = f;
    out.m[10] = (far_z + near_z) / (near_z - far_z);
    out.m[11] = -1.0f;
    out.m[14] = (2.0f * far_z * near_z) / (near_z - far_z);
    return out;
}

Mat4 Mat4::Ortho(float left, float right, float bottom, float top, float near_z, float far_z) noexcept {
    Mat4 out;
    out.m.fill(0.0f);
    const float rl_diff = (right - left);
    const float tb_diff = (top - bottom);
    const float fn_diff = (far_z - near_z);

    out.m[0] = 2.0f / rl_diff;
    out.m[5] = 2.0f / tb_diff;
    out.m[10] = -2.0f / fn_diff;
    out.m[12] = -(right + left) / rl_diff;
    out.m[13] = -(top + bottom) / tb_diff;
    out.m[14] = -(far_z + near_z) / fn_diff;
    out.m[15] = 1.0f;
    return out;
}

Mat4 Mat4::LookAt(const Vec3& eye, const Vec3& target, const Vec3& up) noexcept {
    Vec3 f = (target - eye).NormalizedSafe(Vec3{0.0f, 1.0f, 0.0f});
    Vec3 safe_up = up.NormalizedSafe(Vec3::UnitZ());
    if (std::fabs(f.Dot(safe_up)) > 0.999f) {
        safe_up = std::fabs(f.z) > 0.9f ? Vec3::UnitY() : Vec3::UnitZ();
    }
    Vec3 s = f.Cross(safe_up).NormalizedSafe(Vec3::UnitX());
    Vec3 u = s.Cross(f);

    Mat4 out = Mat4::Identity();
    out.m[0] = s.x;
    out.m[4] = s.y;
    out.m[8] = s.z;

    out.m[1] = u.x;
    out.m[5] = u.y;
    out.m[9] = u.z;

    out.m[2] = -f.x;
    out.m[6] = -f.y;
    out.m[10] = -f.z;

    out.m[12] = -s.Dot(eye);
    out.m[13] = -u.Dot(eye);
    out.m[14] = f.Dot(eye);
    out.m[15] = 1.0f;
    return out;
}

Mat4 Mat4::FromTransform(const Vec3& pos, const Quat& orient, const Vec3& scale) noexcept {
    const Mat3 r = orient.ToMat3();
    Mat4 out;
    out.m[0] = r.cols[0].x * scale.x;
    out.m[1] = r.cols[0].y * scale.x;
    out.m[2] = r.cols[0].z * scale.x;
    out.m[3] = 0.0f;

    out.m[4] = r.cols[1].x * scale.y;
    out.m[5] = r.cols[1].y * scale.y;
    out.m[6] = r.cols[1].z * scale.y;
    out.m[7] = 0.0f;

    out.m[8] = r.cols[2].x * scale.z;
    out.m[9] = r.cols[2].y * scale.z;
    out.m[10] = r.cols[2].z * scale.z;
    out.m[11] = 0.0f;

    out.m[12] = pos.x;
    out.m[13] = pos.y;
    out.m[14] = pos.z;
    out.m[15] = 1.0f;
    return out;
}

Mat4 Mat4::FromTranslationScale(const Vec3& pos, const Vec3& scale) noexcept {
    Mat4 out = Mat4::Identity();
    out.m[0] = scale.x;
    out.m[5] = scale.y;
    out.m[10] = scale.z;
    out.m[12] = pos.x;
    out.m[13] = pos.y;
    out.m[14] = pos.z;
    return out;
}

Mat4 Mat4::operator*(const Mat4& rhs) const noexcept {
    Mat4 out;
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            out.m[col * 4 + row] =
                m[0 * 4 + row] * rhs.m[col * 4 + 0] +
                m[1 * 4 + row] * rhs.m[col * 4 + 1] +
                m[2 * 4 + row] * rhs.m[col * 4 + 2] +
                m[3 * 4 + row] * rhs.m[col * 4 + 3];
        }
    }
    return out;
}

void Camera::SetSettings(const CameraSettings& s) noexcept {
    const CameraSettings defaults{};
    settings_.fov_deg = std::clamp(std::isfinite(s.fov_deg) ? s.fov_deg : defaults.fov_deg, 60.0f, 120.0f);
    settings_.distance = std::clamp(std::isfinite(s.distance) ? s.distance : defaults.distance, 100.0f, 400.0f);
    settings_.height = std::clamp(std::isfinite(s.height) ? s.height : defaults.height, 40.0f, 200.0f);
    settings_.angle_deg = std::clamp(std::isfinite(s.angle_deg) ? s.angle_deg : defaults.angle_deg, -15.0f, 0.0f);
    settings_.stiffness = std::clamp(std::isfinite(s.stiffness) ? s.stiffness : defaults.stiffness, 0.0f, 1.0f);
}

void Camera::SetFovDegrees(float fov_deg) noexcept {
    const CameraSettings defaults{};
    settings_.fov_deg = std::clamp(std::isfinite(fov_deg) ? fov_deg : defaults.fov_deg, 60.0f, 120.0f);
}

void Camera::AddShake(float amount) noexcept {
    if (!std::isfinite(amount) || amount <= 0.0f) {
        return;
    }
    trauma_ = std::clamp(trauma_ + amount, 0.0f, 1.0f);
}

void Camera::ResetShake() noexcept {
    trauma_ = 0.0f;
    shake_time_ = 0.0f;
}

void Camera::ApplyGameEvents(const GameEvents& events,
                             uint8_t target_car_id,
                             bool allow_goal_shake) noexcept {
    const uint8_t num_cars = std::min<uint8_t>(
        events.num_cars, static_cast<uint8_t>(events.cars.size()));
    for (uint8_t i = 0; i < num_cars; ++i) {
        if (events.cars[i].car_id == target_car_id) {
            boost_active_ = events.cars[i].is_boosting;
            break;
        }
    }

    const uint8_t num_ball = std::min<uint8_t>(
        events.num_ball_impacts, static_cast<uint8_t>(events.ball_impacts.size()));
    for (uint8_t i = 0; i < num_ball; ++i) {
        const BallImpactEvent& bi = events.ball_impacts[i];
        if (bi.car_id == target_car_id) {
            if (bi.impact_force > 900.0f) {
                const float shake = std::clamp((bi.impact_force - 900.0f) / 6200.0f, 0.10f, 0.48f);
                AddShake(shake);
            }
        } else if (bi.impact_force > 2400.0f) {
            const float shake = std::clamp((bi.impact_force - 2400.0f) / 7200.0f, 0.08f, 0.28f);
            AddShake(shake);
        }
    }

    const uint8_t num_world = std::min<uint8_t>(
        events.num_world_impacts, static_cast<uint8_t>(events.world_impacts.size()));
    for (uint8_t i = 0; i < num_world; ++i) {
        const WorldImpactEvent& wi = events.world_impacts[i];
        const bool involves_car =
            (wi.car_id == target_car_id) ||
            (wi.other_car_id == static_cast<int8_t>(target_car_id));
        if (!involves_car) {
            continue;
        }
        if (wi.is_demo) {
            AddShake(wi.car_id == target_car_id ? 0.75f : 0.65f);
        } else if (wi.impact_force > 320.0f) {
            const float shake = std::clamp((wi.impact_force - 320.0f) / 2200.0f, 0.10f, 0.42f);
            AddShake(shake);
        }
    }

    if ((allow_goal_shake && events.goal.scored) || events.match.replay_goal_fx_fired) {
        AddShake(0.90f);
    }
}

void Camera::ApplyShake(float dt, const Vec3& car_pos) noexcept {
    if (trauma_ <= 1e-4f) {
        trauma_ = 0.0f;
        up_ = Vec3::UnitZ();
        return;
    }
    shake_time_ += dt;
    const float shake = trauma_ * trauma_;
    constexpr float kMaxOffset = 24.0f;
    const float amp = shake * kMaxOffset;
    const float ox = (std::sin(shake_time_ * 73.1f) * 0.65f + std::sin(shake_time_ * 131.7f) * 0.35f) * amp;
    const float oy = (std::sin(shake_time_ * 89.3f + 1.3f) * 0.65f + std::sin(shake_time_ * 149.9f + 2.1f) * 0.35f) * amp;
    const float oz = (std::sin(shake_time_ * 67.7f + 2.7f) * 0.65f + std::sin(shake_time_ * 117.3f + 0.8f) * 0.35f) * amp;
    const Vec3 offset{ox, oy, oz};
    eye_ = ClampCameraPosition(eye_ + offset, car_pos);
    target_ += offset * 0.45f;

    // Subtle rotational micro-roll during heavy impacts/goals
    const Vec3 view_fwd = (target_ - eye_).NormalizedSafe(Vec3::UnitY());
    const float roll_rad = (std::sin(shake_time_ * 97.4f + 0.6f) * 0.7f +
                            std::sin(shake_time_ * 163.2f) * 0.3f) *
                           (0.018f * shake);
    const Vec3 right = view_fwd.Cross(Vec3::UnitZ()).NormalizedSafe(Vec3::UnitX());
    up_ = (Vec3::UnitZ() * std::cos(roll_rad) + right * std::sin(roll_rad))
              .NormalizedSafe(Vec3::UnitZ());

    // Short 100-200ms trauma decay window (1.0 decays in ~192ms, 0.52 in 100ms; 0.0f by 30 frames)
    trauma_ = std::max(0.0f, trauma_ - 5.2f * dt);
}

Vec3 Camera::ClampCameraPosition(const Vec3& p, const Vec3& car_pos) const noexcept {
    // Authentic Rocket League camera bounds:
    // - Never clip below the arena/goal floor (Z >= 28 uu).
    // - Smoothly enter both goal boxes (|Y| up to ARENA_EXTENT_Y + GOAL_DEPTH) and allow
    //   a modest back-culled margin behind arena/goal walls so driving inside the net or on
    //   walls/corners never pinches the camera in front of the car.
    const bool in_or_near_goal =
        (std::fabs(p.x) < cfg::GOAL_HALF_WIDTH + 320.0f) ||
        (std::fabs(car_pos.x) < cfg::GOAL_HALF_WIDTH + 350.0f &&
         std::fabs(car_pos.y) > cfg::ARENA_EXTENT_Y - 500.0f);

    const float max_x = cfg::ARENA_EXTENT_X + 260.0f;
    const float max_y = in_or_near_goal
                            ? (cfg::ARENA_EXTENT_Y + cfg::GOAL_DEPTH + 260.0f)
                            : (cfg::ARENA_EXTENT_Y + 260.0f);
    const float max_z = (std::fabs(p.y) > cfg::ARENA_EXTENT_Y + 40.0f)
                            ? (cfg::GOAL_HEIGHT + 180.0f)
                            : (cfg::ARENA_HEIGHT_Z + 180.0f);

    return Vec3{
        std::clamp(p.x, -max_x, max_x),
        std::clamp(p.y, -max_y, max_y),
        std::clamp(p.z, 28.0f, max_z)
    };
}

void Camera::Reset(const Vec3& car_pos, const Quat& car_orient, const Vec3& ball_pos) noexcept {
    constexpr float kPi = 3.1415926535f;
    const float base_dist = settings_.distance;
    const float base_height = settings_.height;
    const float base_angle_rad = settings_.angle_deg * (kPi / 180.0f);

    Vec3 fwd = car_orient.ToMat3().Forward();
    Vec3 fwd_xy{fwd.x, fwd.y, 0.0f};
    smoothed_forward_ = fwd_xy.NormalizedSafe(Vec3::UnitY());
    smoothed_pivot_ = car_pos + Vec3{0.0f, 0.0f, 52.0f};
    smoothed_dist_ = base_dist;
    smoothed_height_ = base_height;

    if (ball_cam_) {
        Vec3 to_ball = ball_pos - smoothed_pivot_;
        float horiz_dist = std::hypot(to_ball.x, to_ball.y);
        Vec3 dir_xy = (horiz_dist > 10.0f)
                          ? Vec3{to_ball.x / horiz_dist, to_ball.y / horiz_dist, 0.0f}
                          : smoothed_forward_;
        float raw_elev = std::atan2(to_ball.z, std::max(horiz_dist, 140.0f));
        float angle_bias = base_angle_rad * std::clamp(1.0f - raw_elev / 0.35f, 0.0f, 1.0f);
        float pitch = std::clamp(raw_elev + angle_bias, -0.38f, 1.05f);
        smoothed_look_dir_ = (dir_xy * std::cos(pitch) + Vec3{0.0f, 0.0f, std::sin(pitch)})
                                 .NormalizedSafe(smoothed_forward_);
        float elev_t = std::clamp(pitch / 1.05f, 0.0f, 1.0f);
        smoothed_height_ = base_height * (1.0f - 0.65f * elev_t);
    } else {
        smoothed_look_dir_ = (smoothed_forward_ * std::cos(base_angle_rad) +
                              Vec3{0.0f, 0.0f, std::sin(base_angle_rad)})
                                 .NormalizedSafe(smoothed_forward_);
    }

    Vec3 eye_raw = smoothed_pivot_ - smoothed_look_dir_ * smoothed_dist_ +
                   Vec3{0.0f, 0.0f, smoothed_height_ - 52.0f};
    eye_ = ClampCameraPosition(eye_raw, car_pos);
    target_ = smoothed_pivot_ + smoothed_look_dir_ * 600.0f;
    up_ = Vec3::UnitZ();
    fwd_vel_ = {};
    look_vel_ = {};
    pivot_vel_ = {};
    height_vel_ = 0.0f;
    dist_vel_ = 0.0f;
    dynamic_fov_boost_ = 0.0f;
    boost_active_ = false;
    trauma_ = 0.0f;
    initialized_ = true;
}

void Camera::Update(float dt, const CarState& car, const Vec3& ball_pos) noexcept {
    if (!initialized_) {
        Reset(car.pos, car.orient, ball_pos);
        return;
    }

    constexpr float kPi = 3.1415926535f;
    constexpr float kPivotOffsetZ = 52.0f;
    const float base_dist = settings_.distance;
    const float base_height = settings_.height;
    const float base_angle_rad = settings_.angle_deg * (kPi / 180.0f);

    const float clamped_dt = std::isfinite(dt) ? std::clamp(dt, 0.0001f, 0.1f) : 0.0001f;
    // Spring-damped camera inertia scaled by settings_.stiffness
    const float stiff_scale = 0.55f + 0.90f * settings_.stiffness;
    const float omega_pivot = 22.0f * stiff_scale;
    const float omega_fwd = 12.0f * stiff_scale;
    const float omega_look = 14.5f * stiff_scale;
    const float omega_scalar = 11.5f * stiff_scale;

    // Track car reference forward without flipping 180 deg when reversing or mid-flip
    const Vec3 car_fwd = car.orient.ToMat3().Forward();
    const Vec3 fwd_xy_raw{car_fwd.x, car_fwd.y, 0.0f};
    const float fwd_xy_len = fwd_xy_raw.Length();
    const Vec3 fwd_xy = (fwd_xy_len > 0.25f) ? (fwd_xy_raw / fwd_xy_len) : smoothed_forward_;

    const Vec3 vel_xy{car.vel.x, car.vel.y, 0.0f};
    const float vel_xy_len = vel_xy.Length();

    Vec3 ref_dir = smoothed_forward_;
    if (car.on_ground) {
        // On ground: follow velocity when driving forward; stay behind nose when reversing or slow
        if (vel_xy_len > 150.0f && vel_xy.Dot(fwd_xy) > 60.0f) {
            ref_dir = vel_xy / vel_xy_len;
        } else {
            ref_dir = fwd_xy;
        }
    } else {
        // Airborne: keep horizon steady along flight direction during flips; blend gently to nose when slow
        if (vel_xy_len > 240.0f && vel_xy.Dot(smoothed_forward_) > -0.2f * vel_xy_len) {
            ref_dir = vel_xy / vel_xy_len;
        } else if (fwd_xy_len > 0.35f) {
            ref_dir = fwd_xy;
        }
    }
    StepDampedSpringVec3(smoothed_forward_, fwd_vel_, ref_dir, omega_fwd, 0.92f, clamped_dt);
    smoothed_forward_ = smoothed_forward_.NormalizedSafe(Vec3::UnitY());

    // Dynamic stiffness pullback at high speed (0.0 = loose 64 uu pullback, 0.50 = 32 uu, 1.0 = rigid 0 uu)
    const float speed = car.vel.Length();
    const float speed_frac = std::clamp(speed / cfg::CAR_MAX_SPEED, 0.0f, 1.0f);
    const float max_pullback = (1.0f - settings_.stiffness) * 64.0f;
    const float desired_dist = base_dist + max_pullback * speed_frac * speed_frac;
    StepDampedSpringFloat(smoothed_dist_, dist_vel_, desired_dist, omega_scalar, 0.92f, clamped_dt);

    // Smoothed dynamic FOV driven by car speed, boost usage, and supersonic punch
    const float speed_fov_t = std::clamp((speed - 250.0f) / (cfg::CAR_MAX_SPEED - 250.0f), 0.0f, 1.0f);
    const float speed_fov = 3.5f * speed_fov_t * speed_fov_t;
    const bool boosting = boost_active_ || car.is_boosting;
    const float boost_fov = boosting ? 2.5f : 0.0f;
    const float supersonic_fov = car.is_supersonic ? 4.5f : 0.0f;
    const float target_fov_boost = speed_fov + boost_fov + supersonic_fov;
    const float fov_rate = (target_fov_boost > dynamic_fov_boost_) ? 16.0f : 6.0f;
    const float alpha_fov = 1.0f - std::exp(-fov_rate * clamped_dt);
    dynamic_fov_boost_ += (target_fov_boost - dynamic_fov_boost_) * alpha_fov;

    // Spring-damped focal pivot anchored to car
    const Vec3 desired_pivot = car.pos + Vec3{0.0f, 0.0f, kPivotOffsetZ};
    StepDampedSpringVec3(smoothed_pivot_, pivot_vel_, desired_pivot, omega_pivot, 0.92f, clamped_dt);

    Vec3 desired_look{};
    float desired_height = base_height;
    float focus_dist = 600.0f;

    if (ball_cam_) {
        const Vec3 to_ball = ball_pos - smoothed_pivot_;
        const float horiz_dist = std::hypot(to_ball.x, to_ball.y);
        const float dist3d = to_ball.Length();
        focus_dist = std::max(dist3d, 260.0f);

        // Smoothly damp horizontal yaw when ball is nearly overhead (dribble / pop stability)
        Vec3 cur_horiz = Vec3{smoothed_look_dir_.x, smoothed_look_dir_.y, 0.0f}
                             .NormalizedSafe(smoothed_forward_);
        Vec3 ball_horiz = (horiz_dist > 15.0f)
                              ? Vec3{to_ball.x / horiz_dist, to_ball.y / horiz_dist, 0.0f}
                              : cur_horiz;
        const float overhead_trust = std::clamp((horiz_dist - 35.0f) / 145.0f, 0.0f, 1.0f);
        Vec3 dir_xy = Vec3::Lerp(cur_horiz, ball_horiz, overhead_trust).NormalizedSafe(cur_horiz);

        // Compute elevation toward ball with configured ground camera tilt
        const float raw_elev = std::atan2(to_ball.z, std::max(horiz_dist, 130.0f));
        const float ground_bias = base_angle_rad * std::clamp(1.0f - std::max(raw_elev, 0.0f) / 0.35f, 0.0f, 1.0f);
        const float pitch = std::clamp(raw_elev + ground_bias, -0.38f, 1.05f);

        desired_look = (dir_xy * std::cos(pitch) + Vec3{0.0f, 0.0f, std::sin(pitch)})
                           .NormalizedSafe(cur_horiz);

        // Drop camera height smoothly when looking up at high aerials so car stays framed below ball
        const float high_t = std::clamp(pitch / 1.05f, 0.0f, 1.0f);
        desired_height = base_height * (1.0f - 0.65f * high_t);
    } else {
        // Car Cam: steady behind car/velocity with configured downward look angle
        desired_look = (smoothed_forward_ * std::cos(base_angle_rad) +
                        Vec3{0.0f, 0.0f, std::sin(base_angle_rad)})
                           .NormalizedSafe(smoothed_forward_);
        desired_height = base_height;
        focus_dist = 600.0f;
    }

    // Spring-damped look rotation around the car (never cutting through the car on toggle)
    StepDampedSpringVec3(smoothed_look_dir_, look_vel_, desired_look, omega_look, 0.90f, clamped_dt);
    smoothed_look_dir_ = smoothed_look_dir_.NormalizedSafe(desired_look);
    StepDampedSpringFloat(smoothed_height_, height_vel_, desired_height, omega_scalar, 0.92f, clamped_dt);

    Vec3 desired_eye = smoothed_pivot_ - smoothed_look_dir_ * smoothed_dist_ +
                       Vec3{0.0f, 0.0f, smoothed_height_ - kPivotOffsetZ};
    if (desired_eye.z < 28.0f) {
        // Slide smoothly backward along the floor instead of squishing underneath the car
        Vec3 back_xy{-smoothed_look_dir_.x, -smoothed_look_dir_.y, 0.0f};
        Vec3 back_dir = back_xy.NormalizedSafe(-smoothed_forward_);
        float cur_horiz = std::hypot(desired_eye.x - smoothed_pivot_.x,
                                     desired_eye.y - smoothed_pivot_.y);
        float min_horiz = smoothed_dist_ * 0.80f;
        if (cur_horiz < min_horiz) {
            desired_eye.x = smoothed_pivot_.x + back_dir.x * min_horiz;
            desired_eye.y = smoothed_pivot_.y + back_dir.y * min_horiz;
        }
        desired_eye.z = 28.0f;
    }
    eye_ = ClampCameraPosition(desired_eye, car.pos);
    target_ = smoothed_pivot_ + smoothed_look_dir_ * focus_dist;
    up_ = Vec3::UnitZ();
    ApplyShake(clamped_dt, car.pos);
}

void Camera::ResetReplay(const PhysicsSnapshot& snap, int8_t scorer_car_id, Team scoring_team) noexcept {
    const Vec3 ball_pos = snap.ball.pos;
    if (scorer_car_id >= 0 && scorer_car_id < static_cast<int8_t>(snap.num_cars) &&
        !snap.cars[static_cast<size_t>(scorer_car_id)].is_demolished) {
        const CarState& scorer = snap.cars[static_cast<size_t>(scorer_car_id)];
        const bool saved_ball_cam = ball_cam_;
        ball_cam_ = true;
        Reset(scorer.pos, scorer.orient, ball_pos);
        ball_cam_ = saved_ball_cam;
    } else {
        const float goal_sign = (scoring_team == Team::Blue) ? 1.0f : -1.0f;
        Vec3 offset{-650.0f, -goal_sign * 780.0f, 340.0f};
        eye_ = ClampCameraPosition(ball_pos + offset, ball_pos);
        target_ = ball_pos;
        smoothed_pivot_ = ball_pos;
        smoothed_look_dir_ = (target_ - eye_).NormalizedSafe(Vec3::UnitY());
        up_ = Vec3::UnitZ();
        fwd_vel_ = {};
        look_vel_ = {};
        pivot_vel_ = {};
        height_vel_ = 0.0f;
        dist_vel_ = 0.0f;
        dynamic_fov_boost_ = 0.0f;
        boost_active_ = false;
        initialized_ = true;
    }
}

void Camera::UpdateReplay(float dt, const PhysicsSnapshot& snap, int8_t scorer_car_id,
                          Team scoring_team, float replay_progress) noexcept {
    const float clamped_dt = std::isfinite(dt) ? std::clamp(dt, 0.0001f, 0.1f) : 0.0001f;
    const Vec3 ball_pos = snap.ball.pos;
    const bool has_scorer = (scorer_car_id >= 0 &&
                             scorer_car_id < static_cast<int8_t>(snap.num_cars) &&
                             !snap.cars[static_cast<size_t>(scorer_car_id)].is_demolished);

    // First 76% of replay: follow the scorer in crisp Ball Cam highlight view
    if (has_scorer && replay_progress < 0.76f) {
        const bool saved_ball_cam = ball_cam_;
        ball_cam_ = true;
        Update(clamped_dt, snap.cars[static_cast<size_t>(scorer_car_id)], ball_pos);
        ball_cam_ = saved_ball_cam;
        return;
    }

    // Final stretch (ball crossing goal line) or fallback: dramatic broadcast goal-angle sweep
    const float target_goal_y = (scoring_team == Team::Blue) ? cfg::ARENA_EXTENT_Y : -cfg::ARENA_EXTENT_Y;
    const float approach_sign = (scoring_team == Team::Blue) ? -1.0f : 1.0f;
    const float side_sign = (ball_pos.x >= 0.0f) ? -1.0f : 1.0f;
    const float sweep_t = std::clamp((replay_progress - 0.76f) / 0.24f, 0.0f, 1.0f);

    const Vec3 desired_eye_raw{
        std::clamp(ball_pos.x * 0.45f + side_sign * (900.0f - 240.0f * sweep_t), -3200.0f, 3200.0f),
        target_goal_y + approach_sign * (1150.0f - 320.0f * sweep_t),
        std::clamp(ball_pos.z + 240.0f, 180.0f, 920.0f)
    };
    const Vec3 desired_eye = ClampCameraPosition(desired_eye_raw, ball_pos);
    const float alpha_pos = 1.0f - std::exp(-5.5f * clamped_dt);
    const float alpha_tgt = 1.0f - std::exp(-12.0f * clamped_dt);
    eye_ = Vec3::Lerp(eye_, desired_eye, alpha_pos);
    target_ = Vec3::Lerp(target_, ball_pos, alpha_tgt);
    up_ = Vec3::UnitZ();
    ApplyShake(clamped_dt, ball_pos);
}

void Camera::ResetDirector(const PhysicsSnapshot& snap) noexcept {
    const Vec3 ball_pos = snap.ball.pos;
    const float side_sign = (ball_pos.x >= 0.0f) ? -1.0f : 1.0f;
    const Vec3 raw_eye{
        std::clamp(ball_pos.x + side_sign * 2100.0f, -3450.0f, 3450.0f),
        std::clamp(ball_pos.y * 0.65f, -3800.0f, 3800.0f),
        std::clamp(ball_pos.z + 640.0f, 480.0f, 1250.0f)
    };
    eye_ = ClampCameraPosition(raw_eye, ball_pos);
    target_ = ball_pos + Vec3{0.0f, 0.0f, 40.0f};
    smoothed_pivot_ = target_;
    smoothed_look_dir_ = (target_ - eye_).NormalizedSafe(Vec3::UnitY());
    up_ = Vec3::UnitZ();
    fwd_vel_ = {};
    look_vel_ = {};
    pivot_vel_ = {};
    height_vel_ = 0.0f;
    dist_vel_ = 0.0f;
    dynamic_fov_boost_ = 0.0f;
    boost_active_ = false;
    initialized_ = true;
}

void Camera::UpdateDirector(float dt, const PhysicsSnapshot& snap) noexcept {
    const float clamped_dt = std::isfinite(dt) ? std::clamp(dt, 0.0001f, 0.1f) : 0.0001f;
    if (!initialized_) {
        ResetDirector(snap);
    }

    const Vec3 ball_pos = snap.ball.pos;
    // Find closest active car to the ball to anchor broadcast framing
    int closest_idx = -1;
    float best_d2 = 1e30f;
    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        if (snap.cars[i].is_demolished) {
            continue;
        }
        const float d2 = Vec3::DistanceSq(snap.cars[i].pos, ball_pos);
        if (d2 < best_d2) {
            best_d2 = d2;
            closest_idx = static_cast<int>(i);
        }
    }

    Vec3 focus = ball_pos;
    if (closest_idx >= 0 && best_d2 < 2400.0f * 2400.0f) {
        focus = Vec3::Lerp(ball_pos, snap.cars[static_cast<size_t>(closest_idx)].pos, 0.25f);
    }

    // Elevated broadcast camera on the far side of the ball's X so both goals and midfield stay clear
    const float side_sign = (ball_pos.x >= 0.0f) ? -1.0f : 1.0f;
    const float goal_prox = std::clamp((std::fabs(ball_pos.y) - 2600.0f) / 2200.0f, 0.0f, 1.0f);
    const float lat_dist = 2350.0f - 550.0f * goal_prox;
    const float y_pull = std::clamp(focus.y * (0.68f - 0.16f * goal_prox), -3750.0f, 3750.0f);
    const Vec3 desired_eye_raw{
        std::clamp(focus.x * 0.35f + side_sign * lat_dist, -3450.0f, 3450.0f),
        y_pull,
        std::clamp(focus.z * 0.55f + 560.0f + 160.0f * (1.0f - goal_prox), 460.0f, 1320.0f)
    };
    const Vec3 desired_eye = ClampCameraPosition(desired_eye_raw, focus);
    const Vec3 desired_target = focus + Vec3{0.0f, 0.0f, 36.0f};

    const float alpha_pos = 1.0f - std::exp(-3.4f * clamped_dt);
    const float alpha_tgt = 1.0f - std::exp(-8.5f * clamped_dt);
    eye_ = Vec3::Lerp(eye_, desired_eye, alpha_pos);
    target_ = Vec3::Lerp(target_, desired_target, alpha_tgt);
    up_ = Vec3::UnitZ();
    dynamic_fov_boost_ *= std::exp(-4.0f * clamped_dt);
    ApplyShake(clamped_dt, focus);
}

void Camera::SetMenuOrbit(float time_sec) noexcept {
    const float angle = time_sec * 0.16f;
    eye_ = Vec3{std::cos(angle) * 2900.0f, std::sin(angle) * 3400.0f, 1100.0f + 180.0f * std::sin(time_sec * 0.3f)};
    target_ = Vec3{0.0f, 0.0f, 180.0f};
    up_ = Vec3::UnitZ();
    dynamic_fov_boost_ = 0.0f;
    boost_active_ = false;
    trauma_ = 0.0f;
    initialized_ = false;
}

void Camera::SetMainMenuHero(float time_sec, const Vec3& car_pos) noexcept {
    // Rocket League-style heroic front-3/4 low showcase framing the player's car in the right ~64% of screen
    // while keeping the sunlit stadium arches & ball visible in the background.
    const float base_angle = -0.78f + 0.16f * std::sin(time_sec * 0.22f);
    const float radius = 258.0f + 12.0f * std::sin(time_sec * 0.35f);
    const Vec3 radial{std::cos(base_angle), std::sin(base_angle), 0.0f};
    const Vec3 cam_right{-radial.y, radial.x, 0.0f};
    eye_ = car_pos + radial * radius + Vec3{0.0f, 0.0f, 74.0f + 7.0f * std::sin(time_sec * 0.45f)};
    // Offset target slightly left so the car rests cleanly beside the left-side main menu column
    target_ = car_pos + Vec3{0.0f, 0.0f, 28.0f} - cam_right * 68.0f;
    up_ = Vec3::UnitZ();
    dynamic_fov_boost_ = 0.0f;
    boost_active_ = false;
    trauma_ = 0.0f;
    initialized_ = false;
}

void Camera::SetPodiumOrbit(float time_sec, const Vec3& center_pos) noexcept {
    // Low heroic broadcast sweep facing the winning squad on the center field podium
    const float angle = 1.5707963f + 0.36f * std::sin(time_sec * 0.42f);
    const float radius = 520.0f + 24.0f * std::sin(time_sec * 0.65f);
    const Vec3 radial{std::cos(angle), std::sin(angle), 0.0f};
    eye_ = center_pos + radial * radius + Vec3{0.0f, 0.0f, 118.0f + 10.0f * std::sin(time_sec * 0.55f)};
    target_ = center_pos + Vec3{0.0f, 0.0f, 38.0f};
    up_ = Vec3::UnitZ();
    dynamic_fov_boost_ = 0.0f;
    boost_active_ = false;
    trauma_ = 0.0f;
    initialized_ = false;
}

void Camera::SetGarageTurntable(float time_sec, const Vec3& car_pos) noexcept {
    // Showcase turntable camera: car framed cleanly in right ~60% of viewport next to left Garage panel
    const float angle = time_sec * 0.42f + 0.55f;
    const float radius = 215.0f;
    const Vec3 radial{std::cos(angle), std::sin(angle), 0.0f};
    const Vec3 cam_right{-radial.y, radial.x, 0.0f}; // Vector pointing right on screen
    eye_ = car_pos + radial * radius + Vec3{0.0f, 0.0f, 76.0f + 14.0f * std::sin(time_sec * 0.7f)};
    // Shift look target slightly left so the car appears centered in the right open half of the screen
    target_ = car_pos + Vec3{0.0f, 0.0f, 24.0f} - cam_right * 56.0f;
    up_ = Vec3::UnitZ();
    dynamic_fov_boost_ = 0.0f;
    boost_active_ = false;
    trauma_ = 0.0f;
    initialized_ = false;
}

Mat4 Camera::ViewMatrix() const noexcept {
    return Mat4::LookAt(eye_, target_, up_);
}

Mat4 Camera::ProjectionMatrix(float aspect) const noexcept {
    // True horizontal-to-vertical FOV conversion matching Rocket League's FOV setting (default 110 deg)
    const float safe_aspect = std::max(aspect, 0.25f);
    const float fov_x_rad = EffectiveFovDegrees() * (3.1415926535f / 180.0f);
    const float fov_y_rad = 2.0f * std::atan(std::tan(fov_x_rad * 0.5f) / safe_aspect);
    return Mat4::Perspective(fov_y_rad, safe_aspect, 15.0f, 25000.0f);
}

} // namespace rl
