#pragma once

#include "core/game_events.hpp"
#include "core/types.hpp"
#include "math/mat3.hpp"
#include "math/quat.hpp"
#include "math/vec3.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace rl {

struct Mat4 {
    // Column-major 4x4 matrix (OpenGL native layout): m[col * 4 + row]
    std::array<float, 16> m{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };

    [[nodiscard]] const float* Data() const noexcept { return m.data(); }

    [[nodiscard]] static Mat4 Identity() noexcept;
    [[nodiscard]] static Mat4 Perspective(float fov_y_rad, float aspect, float near_z, float far_z) noexcept;
    [[nodiscard]] static Mat4 Ortho(float left, float right, float bottom, float top, float near_z, float far_z) noexcept;
    [[nodiscard]] static Mat4 LookAt(const Vec3& eye, const Vec3& target, const Vec3& up) noexcept;
    [[nodiscard]] static Mat4 FromTransform(const Vec3& pos, const Quat& orient, const Vec3& scale = {1.0f, 1.0f, 1.0f}) noexcept;
    [[nodiscard]] static Mat4 FromTranslationScale(const Vec3& pos, const Vec3& scale) noexcept;

    [[nodiscard]] Mat4 operator*(const Mat4& rhs) const noexcept;
};

class Camera {
public:
    Camera() noexcept = default;

    void SetBallCam(bool enabled) noexcept { ball_cam_ = enabled; }
    void ToggleBallCam() noexcept { ball_cam_ = !ball_cam_; }
    [[nodiscard]] bool IsBallCam() const noexcept { return ball_cam_; }

    void Reset(const Vec3& car_pos, const Quat& car_orient, const Vec3& ball_pos) noexcept;
    void Update(float dt, const CarState& car, const Vec3& ball_pos) noexcept;
    void ResetReplay(const PhysicsSnapshot& snap, int8_t scorer_car_id, Team scoring_team) noexcept;
    void UpdateReplay(float dt, const PhysicsSnapshot& snap, int8_t scorer_car_id,
                      Team scoring_team, float replay_progress) noexcept;
    void ResetDirector(const PhysicsSnapshot& snap) noexcept;
    void UpdateDirector(float dt, const PhysicsSnapshot& snap) noexcept;
    void SetMenuOrbit(float time_sec) noexcept;
    void SetMainMenuHero(float time_sec, const Vec3& car_pos) noexcept;
    void SetGarageTurntable(float time_sec, const Vec3& car_pos) noexcept;
    void SetPodiumOrbit(float time_sec, const Vec3& center_pos) noexcept;

    [[nodiscard]] Mat4 ViewMatrix() const noexcept;
    [[nodiscard]] Mat4 ProjectionMatrix(float aspect) const noexcept;

    [[nodiscard]] const Vec3& Position() const noexcept { return eye_; }
    [[nodiscard]] const Vec3& Target() const noexcept { return target_; }
    [[nodiscard]] const Vec3& Up() const noexcept { return up_; }

    void SetSettings(const CameraSettings& s) noexcept;
    [[nodiscard]] const CameraSettings& Settings() const noexcept { return settings_; }

    void SetFovDegrees(float fov_deg) noexcept;
    [[nodiscard]] float FovDegrees() const noexcept { return settings_.fov_deg; }
    [[nodiscard]] float EffectiveFovDegrees() const noexcept {
        return std::clamp(settings_.fov_deg + dynamic_fov_boost_, 60.0f, 132.0f);
    }

    // Dynamic FOV boost hint & event-driven camera shake (read-only GameEvents)
    void SetBoostActive(bool active) noexcept { boost_active_ = active; }
    void ApplyGameEvents(const GameEvents& events,
                         uint8_t target_car_id,
                         bool allow_goal_shake = true) noexcept;

    // Procedural camera shake (trauma in [0, 1], zero cost when idle)
    void AddShake(float amount) noexcept;
    void ResetShake() noexcept;
    [[nodiscard]] float Trauma() const noexcept { return trauma_; }

private:
    Vec3 ClampCameraPosition(const Vec3& p, const Vec3& car_pos) const noexcept;
    void ApplyShake(float dt, const Vec3& car_pos) noexcept;

    bool ball_cam_ = true;
    bool initialized_ = false;
    bool boost_active_ = false;
    CameraSettings settings_{}; // Authentic competitive Rocket League defaults (FOV 110, dist 270, height 100, angle -4, stiffness 0.50)
    Vec3 eye_{0.0f, -1500.0f, 400.0f};
    Vec3 target_{0.0f, 0.0f, 100.0f};
    Vec3 up_{0.0f, 0.0f, 1.0f};
    Vec3 smoothed_forward_{0.0f, 1.0f, 0.0f};
    Vec3 fwd_vel_{0.0f, 0.0f, 0.0f};
    Vec3 smoothed_look_dir_{0.0f, 1.0f, 0.0f};
    Vec3 look_vel_{0.0f, 0.0f, 0.0f};
    Vec3 smoothed_pivot_{0.0f, -1500.0f, 60.0f};
    Vec3 pivot_vel_{0.0f, 0.0f, 0.0f};
    float smoothed_height_ = 100.0f;
    float height_vel_ = 0.0f;
    float smoothed_dist_ = 270.0f;
    float dist_vel_ = 0.0f;
    float dynamic_fov_boost_ = 0.0f;
    float trauma_ = 0.0f;
    float shake_time_ = 0.0f;
};

} // namespace rl
