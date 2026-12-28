#include "physics/arena.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

namespace {

constexpr float kSqrt2 = 1.4142135623730950488f;
constexpr float kInvSqrt2 = 0.7071067811865475244f;

// Computes 2D horizontal SDF in the positive quadrant (ax >= 0, ay >= 0) for the
// rounded-corner octagonal Soccar bowl. Returns signed distance inward from the
// wall (positive inside, negative outside) and inward 2D normal (nx, ny).
inline float BowlHorizontalSDF(
    float ax, float ay, const ArenaConfig& cfg, float& out_nx, float& out_ny) noexcept {
    const float rc = cfg.corner_wall_radius;
    const float ox = cfg.extent_x - rc;
    const float oy = cfg.extent_y - rc;
    const float oc = cfg.corner_bevel_sum - rc * kSqrt2;

    const float v1x = ox;
    const float v1y = oc - ox;
    const float v2x = oc - oy;
    const float v2y = oy;

    if (ax <= ox && ay <= oy && (ax + ay) <= oc) {
        const float dx = ox - ax;
        const float dy = oy - ay;
        const float dc = (oc - ax - ay) * kInvSqrt2;
        if (dx <= dy && dx <= dc) {
            out_nx = -1.0f;
            out_ny = 0.0f;
            return rc + dx;
        }
        if (dy <= dc) {
            out_nx = 0.0f;
            out_ny = -1.0f;
            return rc + dy;
        }
        out_nx = -kInvSqrt2;
        out_ny = -kInvSqrt2;
        return rc + dc;
    }

    float cx = 0.0f;
    float cy = 0.0f;
    if (ay <= v1y && ax >= ox) {
        cx = ox;
        cy = ay;
    } else if (ax <= v2x && ay >= oy) {
        cx = ax;
        cy = oy;
    } else if ((ay - ax) < (v1y - v1x)) {
        cx = v1x;
        cy = v1y;
    } else if ((ax - ay) < (v2x - v2y)) {
        cx = v2x;
        cy = v2y;
    } else {
        const float dc = (ax + ay - oc) * kInvSqrt2;
        cx = ax - dc * kInvSqrt2;
        cy = ay - dc * kInvSqrt2;
    }

    const float vx = ax - cx;
    const float vy = ay - cy;
    const float dist = std::hypot(vx, vy);
    if (dist > 1e-6f) {
        const float inv = 1.0f / dist;
        out_nx = -vx * inv;
        out_ny = -vy * inv;
    } else {
        out_nx = -kInvSqrt2;
        out_ny = -kInvSqrt2;
    }
    return rc - dist;
}

// Evaluates rounded fillet between wall (d_wall, inward normal n_wall) and
// floor/ceiling (d_z, inward normal nz_sign).
inline float FilletBox2D(
    float d_wall, float nx, float ny,
    float d_z, float nz_sign, float radius,
    Vec3& out_normal) noexcept {
    if (radius > 1e-4f && d_wall < radius && d_z < radius) {
        const float ux = radius - d_wall;
        const float uz = radius - d_z;
        const float dist = std::hypot(ux, uz);
        if (dist > 1e-6f) {
            const float inv = 1.0f / dist;
            out_normal = Vec3{nx * (ux * inv), ny * (ux * inv), nz_sign * (uz * inv)};
            return radius - dist;
        }
        out_normal = Vec3{nx * kInvSqrt2, ny * kInvSqrt2, nz_sign * kInvSqrt2};
        return radius;
    }
    if (d_wall <= d_z) {
        out_normal = Vec3{nx, ny, 0.0f};
        return d_wall;
    }
    out_normal = Vec3{0.0f, 0.0f, nz_sign};
    return d_z;
}

} // namespace

Arena::Arena(const ArenaConfig& cfg) : cfg_(cfg) {}

float Arena::SignedDistance(const Vec3& p, Vec3& out_normal) const noexcept {
    const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;
    const float sy = (p.y >= 0.0f) ? 1.0f : -1.0f;
    const float ax = std::fabs(p.x);
    const float ay = std::fabs(p.y);
    const float z = p.z;

    const float gx = cfg_.goal_half_width;
    const float gz = cfg_.goal_height;
    const float rp = cfg_.goal_post_radius;
    const float gy = cfg_.extent_y;
    const float gy_back = gy + cfg_.goal_depth;

    // Smoothly disable floor-to-wall fillet across the goal mouth so rolling
    // floor shots enter cleanly without upward deflection.
    float r_bot = cfg_.floor_wall_radius;
    if (ay > gy - cfg_.floor_wall_radius * 2.0f && ax < gx + cfg_.floor_wall_radius) {
        if (ax <= gx) {
            r_bot = 0.0f;
        } else {
            const float t = (ax - gx) / std::max(cfg_.floor_wall_radius, 1.0f);
            r_bot = cfg_.floor_wall_radius * t;
        }
    }

    // Goal zone: either inside the goal depth (ay > gy) or near the goal mouth opening.
    const bool in_goal_depth = (ay > gy);
    const bool near_goal_mouth =
        (ay > gy - 512.0f) &&
        (ax < gx + cfg_.floor_wall_radius + rp) &&
        (z < gz + cfg_.floor_wall_radius + rp);

    if (in_goal_depth || near_goal_mouth) {
        // Compute signed distance u to the goal opening rectangle {ax < gx && z < gz}:
        // u < 0 inside the opening, u >= 0 outside the opening.
        float u = 0.0f;
        float du_dax = 0.0f;
        float du_dz = 0.0f;
        if (ax < gx && z < gz) {
            const float dx = gx - ax;
            const float dz = gz - z;
            if (dx <= dz) {
                u = -dx;
                du_dax = 1.0f;
                du_dz = 0.0f;
            } else {
                u = -dz;
                du_dax = 0.0f;
                du_dz = 1.0f;
            }
        } else {
            const float ex = std::max(0.0f, ax - gx);
            const float ez = std::max(0.0f, z - gz);
            const float len = std::hypot(ex, ez);
            u = len;
            if (len > 1e-6f) {
                du_dax = ex / len;
                du_dz = ez / len;
            } else {
                du_dax = 1.0f;
                du_dz = 0.0f;
            }
        }

        const float v = ay - gy;
        float d_post_wall = 0.0f;
        Vec3 n_post_wall{};

        if (u >= rp && v >= rp) {
            // Deep inside solid end-wall / goal-frame region
            const float du = u - rp;
            const float dv = v - rp;
            if (du <= dv) {
                d_post_wall = -(du + rp);
                n_post_wall = Vec3{-du_dax, 0.0f, -du_dz};
            } else {
                d_post_wall = -(dv + rp);
                n_post_wall = Vec3{0.0f, -1.0f, 0.0f};
            }
        } else {
            const float du = std::max(0.0f, rp - u);
            const float dv = std::max(0.0f, rp - v);
            const float dist = std::hypot(du, dv);
            d_post_wall = dist - rp;
            if (dist > 1e-6f) {
                const float inv = 1.0f / dist;
                n_post_wall = Vec3{-du * du_dax * inv, -dv * inv, -du * du_dz * inv};
            } else {
                n_post_wall = Vec3{-du_dax * kInvSqrt2, -kInvSqrt2, -du_dz * kInvSqrt2};
            }
        }

        // Combine with floor (with optional r_bot outside goal mouth) and goal back wall.
        Vec3 n_local = n_post_wall;
        float d_best = d_post_wall;

        // Floor contact (apply r_bot fillet only in front of end wall outside goal width)
        if (!in_goal_depth && r_bot > 1e-4f && d_post_wall < r_bot && z < r_bot) {
            const float ux = r_bot - d_post_wall;
            const float uz = r_bot - z;
            const float dist = std::hypot(ux, uz);
            if (dist > 1e-6f) {
                const float inv = 1.0f / dist;
                d_best = r_bot - dist;
                n_local = Vec3{
                    n_post_wall.x * (ux * inv),
                    n_post_wall.y * (ux * inv),
                    uz * inv
                };
            }
        } else if (z < d_best) {
            d_best = z;
            n_local = Vec3{0.0f, 0.0f, 1.0f};
        }

        if (in_goal_depth) {
            const float d_back = gy_back - ay;
            if (d_back < d_best) {
                d_best = d_back;
                n_local = Vec3{0.0f, -1.0f, 0.0f};
            }
        } else {
            // Also check ceiling in case goal_height + margin overlaps
            const float d_ceil = cfg_.height_z - z;
            if (d_ceil < d_best) {
                d_best = d_ceil;
                n_local = Vec3{0.0f, 0.0f, -1.0f};
            }
        }

        out_normal = Vec3{sx * n_local.x, sy * n_local.y, n_local.z}.NormalizedSafe(Vec3::UnitZ());
        return d_best;
    }

    // Standard Main Bowl SDF
    float nx = 0.0f;
    float ny = 0.0f;
    const float d_horiz = BowlHorizontalSDF(ax, ay, cfg_, nx, ny);

    const float d_floor = z;
    const float d_ceil = cfg_.height_z - z;

    Vec3 n_local{};
    float d_best = 0.0f;
    if (d_ceil <= d_floor) {
        d_best = FilletBox2D(d_horiz, nx, ny, d_ceil, -1.0f, cfg_.wall_ceiling_radius, n_local);
    } else {
        d_best = FilletBox2D(d_horiz, nx, ny, d_floor, +1.0f, r_bot, n_local);
    }

    out_normal = Vec3{sx * n_local.x, sy * n_local.y, n_local.z}.NormalizedSafe(Vec3::UnitZ());
    return d_best;
}

bool Arena::ClosestSurfacePoint(
    const Vec3& p, float radius,
    Vec3& out_normal, float& out_penetration) const noexcept {
    const float sd = SignedDistance(p, out_normal);
    out_penetration = radius - sd;
    return out_penetration > 0.0f;
}

bool Arena::Raycast(
    const Vec3& origin, const Vec3& dir, float max_dist,
    Vec3& out_point, Vec3& out_normal, float& out_dist) const noexcept {
    if (max_dist <= 0.0f) {
        return false;
    }
    const float dir_len_sq = dir.LengthSq();
    if (dir_len_sq < 1e-12f) {
        return false;
    }
    const Vec3 d = dir / std::sqrt(dir_len_sq);

    Vec3 n{};
    float sd0 = SignedDistance(origin, n);
    if (sd0 <= 0.0f) {
        out_point = origin;
        out_normal = n;
        out_dist = 0.0f;
        return true;
    }

    float t = 0.0f;
    constexpr int kMaxSteps = 64;
    for (int i = 0; i < kMaxSteps; ++i) {
        const Vec3 p = origin + d * t;
        const float sd = SignedDistance(p, n);
        if (sd <= 0.05f) {
            // Refine hit point with a few bisection steps if we overshot slightly
            if (sd < -0.05f && i > 0) {
                float lo = std::max(0.0f, t - std::max(0.5f, -sd * 1.5f));
                float hi = t;
                for (int b = 0; b < 5; ++b) {
                    const float mid = 0.5f * (lo + hi);
                    Vec3 mn{};
                    if (SignedDistance(origin + d * mid, mn) > 0.0f) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                t = 0.5f * (lo + hi);
            }
            out_dist = std::min(t, max_dist);
            out_point = origin + d * out_dist;
            (void)SignedDistance(out_point, out_normal);
            return true;
        }
        const float step = std::max(sd * 0.95f, 0.25f);
        t += step;
        if (t > max_dist) {
            return false;
        }
    }

    // Final check at max_dist if nearly touching
    const Vec3 p_end = origin + d * max_dist;
    if (SignedDistance(p_end, n) <= 0.05f) {
        out_dist = max_dist;
        out_point = p_end;
        out_normal = n;
        return true;
    }
    return false;
}

bool Arena::IsInsideGoal(
    const Vec3& ball_pos, float ball_radius,
    Team& out_scoring_team) const noexcept {
    if (std::fabs(ball_pos.x) > cfg_.goal_half_width || ball_pos.z > cfg_.goal_height) {
        return false;
    }
    if (ball_pos.y > cfg_.extent_y + ball_radius) {
        out_scoring_team = Team::Blue;
        return true;
    }
    if (ball_pos.y < -(cfg_.extent_y + ball_radius)) {
        out_scoring_team = Team::Orange;
        return true;
    }
    return false;
}

} // namespace rl
