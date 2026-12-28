#pragma once

#include "math/vec3.hpp"

#include <type_traits>

namespace rl {

struct Quat;

struct Mat3 {
    // Column-major basis:
    // cols[0] = Forward (+X), cols[1] = Left (+Y), cols[2] = Up (+Z)
    Vec3 cols[3] = {
        Vec3{1.0f, 0.0f, 0.0f},
        Vec3{0.0f, 1.0f, 0.0f},
        Vec3{0.0f, 0.0f, 1.0f}
    };

    constexpr Mat3() noexcept = default;
    constexpr Mat3(const Vec3& forward, const Vec3& left, const Vec3& up) noexcept
        : cols{forward, left, up} {}

    [[nodiscard]] static constexpr Mat3 Identity() noexcept { return {}; }

    [[nodiscard]] static constexpr Mat3 FromAxes(
        const Vec3& forward, const Vec3& left, const Vec3& up) noexcept {
        return Mat3{forward, left, up};
    }

    [[nodiscard]] constexpr const Vec3& Forward() const noexcept { return cols[0]; }
    [[nodiscard]] constexpr const Vec3& Left() const noexcept { return cols[1]; }
    [[nodiscard]] constexpr const Vec3& Up() const noexcept { return cols[2]; }
    [[nodiscard]] constexpr Vec3 Right() const noexcept { return -cols[1]; }

    [[nodiscard]] constexpr Vec3 Multiply(const Vec3& v) const noexcept {
        return cols[0] * v.x + cols[1] * v.y + cols[2] * v.z;
    }

    [[nodiscard]] constexpr Vec3 operator*(const Vec3& v) const noexcept {
        return Multiply(v);
    }

    [[nodiscard]] constexpr Mat3 operator*(const Mat3& rhs) const noexcept {
        return Mat3{
            Multiply(rhs.cols[0]),
            Multiply(rhs.cols[1]),
            Multiply(rhs.cols[2])
        };
    }

    [[nodiscard]] constexpr Mat3 Transpose() const noexcept {
        return Mat3{
            Vec3{cols[0].x, cols[1].x, cols[2].x},
            Vec3{cols[0].y, cols[1].y, cols[2].y},
            Vec3{cols[0].z, cols[1].z, cols[2].z}
        };
    }

    [[nodiscard]] constexpr Vec3 TransposeMultiply(const Vec3& v) const noexcept {
        return Vec3{cols[0].Dot(v), cols[1].Dot(v), cols[2].Dot(v)};
    }

    [[nodiscard]] constexpr bool operator==(const Mat3& rhs) const noexcept = default;

    [[nodiscard]] static inline Mat3 FromQuat(const Quat& q) noexcept;
    [[nodiscard]] static inline Mat3 FromEuler(float pitch, float yaw, float roll) noexcept;
};

static_assert(std::is_trivially_copyable_v<Mat3>, "Mat3 must be trivially copyable");

} // namespace rl

#include "math/quat.hpp"
