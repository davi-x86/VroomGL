#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"
#include "math/mat3.hpp"
#include "math/quat.hpp"
#include "math/vec3.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

struct OBB {
    Vec3 center{};
    Mat3 orient = Mat3::Identity();
    Vec3 half_extents{};
};

struct ContactInfo {
    bool hit = false;
    Vec3 point{};
    Vec3 normal{};      // Unit vector pointing from body B toward body A (or separation dir)
    float penetration = 0.0f;
};

[[nodiscard]] inline OBB MakeCarOBB(const CarState& car) noexcept {
    const Mat3 m = car.orient.ToMat3();
    const CarHitboxSpec hb = GetCarHitbox(car.body);
    return OBB{
        car.pos + m.Multiply(hb.offset),
        m,
        hb.size * 0.5f
    };
}

[[nodiscard]] inline Vec3 ClosestPointOnOBB(const Vec3& p, const OBB& obb) noexcept {
    const Vec3 d = p - obb.center;
    const Vec3 local = obb.orient.TransposeMultiply(d);
    const Vec3 clamped{
        std::clamp(local.x, -obb.half_extents.x, obb.half_extents.x),
        std::clamp(local.y, -obb.half_extents.y, obb.half_extents.y),
        std::clamp(local.z, -obb.half_extents.z, obb.half_extents.z)
    };
    return obb.center + obb.orient.Multiply(clamped);
}

// Tests an OBB against a sphere. If intersecting, returns ContactInfo with:
// - normal: unit vector pointing from OBB toward sphere center
// - point: closest point on OBB to sphere center
// - penetration: positive overlap depth
[[nodiscard]] inline ContactInfo IntersectOBBSphere(
    const OBB& obb, const Vec3& sphere_center, float sphere_radius) noexcept {
    ContactInfo out{};
    const Vec3 d = sphere_center - obb.center;
    const Vec3 local = obb.orient.TransposeMultiply(d);

    const Vec3 clamped{
        std::clamp(local.x, -obb.half_extents.x, obb.half_extents.x),
        std::clamp(local.y, -obb.half_extents.y, obb.half_extents.y),
        std::clamp(local.z, -obb.half_extents.z, obb.half_extents.z)
    };

    const Vec3 closest_world = obb.center + obb.orient.Multiply(clamped);
    const Vec3 diff = sphere_center - closest_world;
    const float dist_sq = diff.LengthSq();

    if (dist_sq > sphere_radius * sphere_radius) {
        return out;
    }

    out.hit = true;
    out.point = closest_world;

    if (dist_sq > 1e-10f) {
        const float dist = std::sqrt(dist_sq);
        out.normal = diff / dist;
        out.penetration = sphere_radius - dist;
    } else {
        // Sphere center lies inside the OBB: push out along nearest face
        const float dx = obb.half_extents.x - std::fabs(local.x);
        const float dy = obb.half_extents.y - std::fabs(local.y);
        const float dz = obb.half_extents.z - std::fabs(local.z);
        if (dx <= dy && dx <= dz) {
            const float s = (local.x >= 0.0f) ? 1.0f : -1.0f;
            out.normal = obb.orient.cols[0] * s;
            out.penetration = sphere_radius + dx;
        } else if (dy <= dz) {
            const float s = (local.y >= 0.0f) ? 1.0f : -1.0f;
            out.normal = obb.orient.cols[1] * s;
            out.penetration = sphere_radius + dy;
        } else {
            const float s = (local.z >= 0.0f) ? 1.0f : -1.0f;
            out.normal = obb.orient.cols[2] * s;
            out.penetration = sphere_radius + dz;
        }
    }
    return out;
}

// Ray-sphere intersection against sphere (center, radius).
// Returns true if hit in [0, max_dist], writing hit distance and outward normal.
[[nodiscard]] inline bool RaycastSphere(
    const Vec3& origin, const Vec3& dir_unit, float max_dist,
    const Vec3& center, float radius,
    float& out_dist, Vec3& out_normal) noexcept {
    const Vec3 oc = origin - center;
    const float b = oc.Dot(dir_unit);
    const float c = oc.Dot(oc) - radius * radius;
    if (c <= 0.0f) {
        out_dist = 0.0f;
        out_normal = oc.NormalizedSafe(Vec3::UnitZ());
        return true;
    }
    if (b > 0.0f) {
        return false;
    }
    const float disc = b * b - c;
    if (disc < 0.0f) {
        return false;
    }
    const float t = -b - std::sqrt(disc);
    if (t < 0.0f || t > max_dist) {
        return false;
    }
    out_dist = t;
    const Vec3 hit_p = origin + dir_unit * t;
    out_normal = (hit_p - center).NormalizedSafe(Vec3::UnitZ());
    return true;
}

// 15-axis Separating Axis Theorem test between OBB a and OBB b.
// If intersecting, returns ContactInfo with:
// - normal: unit vector pointing from a toward b (push b along +normal, a along -normal)
// - penetration: positive overlap depth
// - point: approximate contact point between the two OBBs
[[nodiscard]] inline ContactInfo IntersectOBBOBB(const OBB& a, const OBB& b) noexcept {
    ContactInfo out{};
    const Vec3 t = b.center - a.center;

    float R[3][3]{};
    float AbsR[3][3]{};
    constexpr float kEps = 1e-5f;

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            R[i][j] = a.orient.cols[i].Dot(b.orient.cols[j]);
            AbsR[i][j] = std::fabs(R[i][j]) + kEps;
        }
    }

    const float t_a[3] = {
        t.Dot(a.orient.cols[0]),
        t.Dot(a.orient.cols[1]),
        t.Dot(a.orient.cols[2])
    };

    float min_overlap = 1e30f;
    Vec3 best_axis = Vec3::UnitX();

    auto test_axis = [&](const Vec3& axis, float proj_t, float ra, float rb) noexcept -> bool {
        const float dist = std::fabs(proj_t);
        const float overlap = (ra + rb) - dist;
        if (overlap < 0.0f) {
            return false;
        }
        const float len_sq = axis.LengthSq();
        if (len_sq < 1e-8f) {
            return true;
        }
        const float inv_len = 1.0f / std::sqrt(len_sq);
        const float norm_overlap = overlap * inv_len;
        if (norm_overlap < min_overlap) {
            min_overlap = norm_overlap;
            Vec3 unit_axis = axis * inv_len;
            if (t.Dot(unit_axis) < 0.0f) {
                unit_axis = -unit_axis;
            }
            best_axis = unit_axis;
        }
        return true;
    };

    // 3 axes of A
    for (int i = 0; i < 3; ++i) {
        const float ra = a.half_extents[i];
        const float rb = b.half_extents[0] * AbsR[i][0] +
                         b.half_extents[1] * AbsR[i][1] +
                         b.half_extents[2] * AbsR[i][2];
        if (!test_axis(a.orient.cols[i], t_a[i], ra, rb)) {
            return out;
        }
    }

    // 3 axes of B
    for (int j = 0; j < 3; ++j) {
        const float ra = a.half_extents[0] * AbsR[0][j] +
                         a.half_extents[1] * AbsR[1][j] +
                         a.half_extents[2] * AbsR[2][j];
        const float rb = b.half_extents[j];
        const float proj = t.Dot(b.orient.cols[j]);
        if (!test_axis(b.orient.cols[j], proj, ra, rb)) {
            return out;
        }
    }

    // 9 cross-product axes A_i x B_j (skip nearly parallel axes)
    for (int i = 0; i < 3; ++i) {
        const int i1 = (i + 1) % 3;
        const int i2 = (i + 2) % 3;
        for (int j = 0; j < 3; ++j) {
            const int j1 = (j + 1) % 3;
            const int j2 = (j + 2) % 3;
            const Vec3 axis = a.orient.cols[i].Cross(b.orient.cols[j]);
            if (axis.LengthSq() < 1e-4f) {
                continue;
            }
            const float ra = a.half_extents[i1] * AbsR[i2][j] + a.half_extents[i2] * AbsR[i1][j];
            const float rb = b.half_extents[j1] * AbsR[i][j2] + b.half_extents[j2] * AbsR[i][j1];
            const float proj = t_a[i2] * R[i1][j] - t_a[i1] * R[i2][j];
            if (!test_axis(axis, proj, ra, rb)) {
                return out;
            }
        }
    }

    out.hit = true;
    out.normal = best_axis;
    out.penetration = min_overlap;
    const Vec3 pa = ClosestPointOnOBB(b.center, a);
    const Vec3 pb = ClosestPointOnOBB(a.center, b);
    out.point = 0.5f * (pa + pb);
    return out;
}

} // namespace rl
