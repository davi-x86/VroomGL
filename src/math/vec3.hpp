#pragma once

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace rl {

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(float x_, float y_, float z_) noexcept : x(x_), y(y_), z(z_) {}

    [[nodiscard]] static constexpr Vec3 Zero() noexcept { return {0.0f, 0.0f, 0.0f}; }
    [[nodiscard]] static constexpr Vec3 UnitX() noexcept { return {1.0f, 0.0f, 0.0f}; }
    [[nodiscard]] static constexpr Vec3 UnitY() noexcept { return {0.0f, 1.0f, 0.0f}; }
    [[nodiscard]] static constexpr Vec3 UnitZ() noexcept { return {0.0f, 0.0f, 1.0f}; }

    [[nodiscard]] constexpr float operator[](int idx) const noexcept {
        return idx == 0 ? x : (idx == 1 ? y : z);
    }

    constexpr float& operator[](int idx) noexcept {
        return idx == 0 ? x : (idx == 1 ? y : z);
    }

    [[nodiscard]] constexpr Vec3 operator+() const noexcept { return *this; }
    [[nodiscard]] constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }

    [[nodiscard]] constexpr Vec3 operator+(const Vec3& rhs) const noexcept {
        return {x + rhs.x, y + rhs.y, z + rhs.z};
    }

    [[nodiscard]] constexpr Vec3 operator-(const Vec3& rhs) const noexcept {
        return {x - rhs.x, y - rhs.y, z - rhs.z};
    }

    [[nodiscard]] constexpr Vec3 operator*(float s) const noexcept {
        return {x * s, y * s, z * s};
    }

    [[nodiscard]] constexpr Vec3 operator/(float s) const noexcept {
        const float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv};
    }

    constexpr Vec3& operator+=(const Vec3& rhs) noexcept {
        x += rhs.x;
        y += rhs.y;
        z += rhs.z;
        return *this;
    }

    constexpr Vec3& operator-=(const Vec3& rhs) noexcept {
        x -= rhs.x;
        y -= rhs.y;
        z -= rhs.z;
        return *this;
    }

    constexpr Vec3& operator*=(float s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }

    constexpr Vec3& operator/=(float s) noexcept {
        const float inv = 1.0f / s;
        x *= inv;
        y *= inv;
        z *= inv;
        return *this;
    }

    [[nodiscard]] constexpr bool operator==(const Vec3& rhs) const noexcept = default;

    [[nodiscard]] constexpr float Dot(const Vec3& rhs) const noexcept {
        return x * rhs.x + y * rhs.y + z * rhs.z;
    }

    [[nodiscard]] constexpr Vec3 Cross(const Vec3& rhs) const noexcept {
        return {
            y * rhs.z - z * rhs.y,
            z * rhs.x - x * rhs.z,
            x * rhs.y - y * rhs.x
        };
    }

    [[nodiscard]] constexpr float LengthSq() const noexcept {
        return x * x + y * y + z * z;
    }

    [[nodiscard]] inline float Length() const noexcept {
        return std::sqrt(LengthSq());
    }

    [[nodiscard]] inline Vec3 Normalized() const noexcept {
        const float len = Length();
        if (len > 1e-8f) {
            const float inv = 1.0f / len;
            return {x * inv, y * inv, z * inv};
        }
        return Zero();
    }

    [[nodiscard]] inline Vec3 NormalizedSafe(const Vec3& fallback = UnitX()) const noexcept {
        const float len_sq = LengthSq();
        if (len_sq > 1e-12f) {
            const float inv = 1.0f / std::sqrt(len_sq);
            return {x * inv, y * inv, z * inv};
        }
        return fallback;
    }

    [[nodiscard]] inline Vec3 ClampLength(float max_len) const noexcept {
        const float len_sq = LengthSq();
        if (len_sq > max_len * max_len && len_sq > 1e-12f) {
            const float scale = max_len / std::sqrt(len_sq);
            return {x * scale, y * scale, z * scale};
        }
        return *this;
    }

    [[nodiscard]] static constexpr Vec3 Lerp(const Vec3& a, const Vec3& b, float t) noexcept {
        return {
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t
        };
    }

    [[nodiscard]] static constexpr float DistanceSq(const Vec3& a, const Vec3& b) noexcept {
        return (a - b).LengthSq();
    }

    [[nodiscard]] static inline float Distance(const Vec3& a, const Vec3& b) noexcept {
        return (a - b).Length();
    }

    [[nodiscard]] static constexpr Vec3 Min(const Vec3& a, const Vec3& b) noexcept {
        return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
    }

    [[nodiscard]] static constexpr Vec3 Max(const Vec3& a, const Vec3& b) noexcept {
        return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
    }

    [[nodiscard]] static inline Vec3 Abs(const Vec3& v) noexcept {
        return {std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)};
    }

    [[nodiscard]] constexpr Vec3 ComponentMul(const Vec3& rhs) const noexcept {
        return {x * rhs.x, y * rhs.y, z * rhs.z};
    }
};

[[nodiscard]] constexpr Vec3 operator*(float s, const Vec3& v) noexcept {
    return {v.x * s, v.y * s, v.z * s};
}

static_assert(std::is_trivially_copyable_v<Vec3>, "Vec3 must be trivially copyable");

} // namespace rl
