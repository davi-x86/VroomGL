#pragma once

#include "math/mat3.hpp"
#include "math/vec3.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace rl {

struct Quat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;

    constexpr Quat() noexcept = default;
    constexpr Quat(float x_, float y_, float z_, float w_) noexcept
        : x(x_), y(y_), z(z_), w(w_) {}

    [[nodiscard]] static constexpr Quat Identity() noexcept {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }

    [[nodiscard]] static inline Quat FromAxisAngle(const Vec3& axis, float angle_rad) noexcept {
        const Vec3 n = axis.NormalizedSafe(Vec3::UnitZ());
        const float half = 0.5f * angle_rad;
        const float s = std::sin(half);
        const float c = std::cos(half);
        return {n.x * s, n.y * s, n.z * s, c};
    }

    // Intrinsic Z-Y'-X'' Euler angles (radians) in right-handed Unreal Units:
    //   +yaw around +Z (CCW in XY, 0 faces +X, +pi/2 faces +Y)
    //   +pitch around Car Right (-Y, positive pitch noses up toward +Z)
    //   +roll around Car Forward (+X, positive roll tilts right wing down)
    [[nodiscard]] static inline Quat FromEuler(float pitch, float yaw, float roll) noexcept {
        return FromAxisAngle(Vec3{0.0f, 0.0f, 1.0f}, yaw) *
               FromAxisAngle(Vec3{0.0f, -1.0f, 0.0f}, pitch) *
               FromAxisAngle(Vec3{1.0f, 0.0f, 0.0f}, roll);
    }

    [[nodiscard]] constexpr float Dot(const Quat& rhs) const noexcept {
        return x * rhs.x + y * rhs.y + z * rhs.z + w * rhs.w;
    }

    [[nodiscard]] constexpr float LengthSq() const noexcept {
        return x * x + y * y + z * z + w * w;
    }

    [[nodiscard]] inline float Length() const noexcept {
        return std::sqrt(LengthSq());
    }

    [[nodiscard]] inline Quat Normalized() const noexcept {
        const float len_sq = LengthSq();
        if (len_sq > 1e-12f) {
            const float inv = 1.0f / std::sqrt(len_sq);
            return {x * inv, y * inv, z * inv, w * inv};
        }
        return Identity();
    }

    [[nodiscard]] constexpr Quat Conjugate() const noexcept {
        return {-x, -y, -z, w};
    }

    [[nodiscard]] constexpr Quat operator-() const noexcept {
        return {-x, -y, -z, -w};
    }

    [[nodiscard]] constexpr Quat operator*(const Quat& rhs) const noexcept {
        return {
            w * rhs.x + x * rhs.w + y * rhs.z - z * rhs.y,
            w * rhs.y - x * rhs.z + y * rhs.w + z * rhs.x,
            w * rhs.z + x * rhs.y - y * rhs.x + z * rhs.w,
            w * rhs.w - x * rhs.x - y * rhs.y - z * rhs.z
        };
    }

    [[nodiscard]] constexpr bool operator==(const Quat& rhs) const noexcept = default;

    [[nodiscard]] constexpr Vec3 RotateVec(const Vec3& v) const noexcept {
        const Vec3 qv{x, y, z};
        const Vec3 t = 2.0f * qv.Cross(v);
        return v + w * t + qv.Cross(t);
    }

    [[nodiscard]] constexpr Vec3 UnrotateVec(const Vec3& v) const noexcept {
        return Conjugate().RotateVec(v);
    }

    [[nodiscard]] inline Mat3 ToMat3() const noexcept {
        return Mat3::FromQuat(*this);
    }

    // Returns Vec3{pitch, yaw, roll} in radians matching FromEuler(pitch, yaw, roll).
    [[nodiscard]] inline Vec3 ToEuler() const noexcept {
        const Mat3 m = ToMat3();
        const Vec3& f = m.Forward();
        const Vec3& l = m.Left();
        const Vec3& u = m.Up();

        const float sin_pitch = std::clamp(f.z, -1.0f, 1.0f);
        const float pitch = std::asin(sin_pitch);

        float yaw = 0.0f;
        float roll = 0.0f;
        if (std::fabs(sin_pitch) < 0.99999f) {
            yaw = std::atan2(f.y, f.x);
            roll = std::atan2(l.z, u.z);
        } else {
            yaw = std::atan2(-l.x, l.y);
            roll = 0.0f;
        }
        return {pitch, yaw, roll};
    }

    [[nodiscard]] static inline Quat Slerp(const Quat& a, const Quat& b, float t) noexcept {
        Quat qa = a.Normalized();
        Quat qb = b.Normalized();
        float dot = qa.Dot(qb);
        if (dot < 0.0f) {
            qb = -qb;
            dot = -dot;
        }
        dot = std::clamp(dot, -1.0f, 1.0f);
        if (dot > 0.9995f) {
            return Quat{
                qa.x + (qb.x - qa.x) * t,
                qa.y + (qb.y - qa.y) * t,
                qa.z + (qb.z - qa.z) * t,
                qa.w + (qb.w - qa.w) * t
            }.Normalized();
        }
        const float theta_0 = std::acos(dot);
        const float theta = theta_0 * t;
        const float sin_theta = std::sin(theta);
        const float sin_theta_0 = std::sin(theta_0);
        const float s0 = std::cos(theta) - dot * (sin_theta / sin_theta_0);
        const float s1 = sin_theta / sin_theta_0;
        return Quat{
            qa.x * s0 + qb.x * s1,
            qa.y * s0 + qb.y * s1,
            qa.z * s0 + qb.z * s1,
            qa.w * s0 + qb.w * s1
        }.Normalized();
    }
};

inline Mat3 Mat3::FromQuat(const Quat& q) noexcept {
    const Quat n = q.Normalized();
    const float xx = n.x * n.x;
    const float yy = n.y * n.y;
    const float zz = n.z * n.z;
    const float xy = n.x * n.y;
    const float xz = n.x * n.z;
    const float yz = n.y * n.z;
    const float wx = n.w * n.x;
    const float wy = n.w * n.y;
    const float wz = n.w * n.z;

    return Mat3{
        Vec3{1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz), 2.0f * (xz - wy)},
        Vec3{2.0f * (xy - wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx)},
        Vec3{2.0f * (xz + wy), 2.0f * (yz - wx), 1.0f - 2.0f * (xx + yy)}
    };
}

inline Mat3 Mat3::FromEuler(float pitch, float yaw, float roll) noexcept {
    return Quat::FromEuler(pitch, yaw, roll).ToMat3();
}

static_assert(std::is_trivially_copyable_v<Quat>, "Quat must be trivially copyable");

} // namespace rl
