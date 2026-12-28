#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"
#include "math/vec3.hpp"

namespace rl {

class Arena {
public:
    explicit Arena(const ArenaConfig& cfg = {});

    [[nodiscard]] const ArenaConfig& Config() const noexcept { return cfg_; }

    // Exact O(1) analytical SDF/closest-surface query for a sphere of radius `radius`
    // centered at `p`. Always populates `out_normal` (inward into playable arena)
    // and `out_penetration` (`radius - signed_distance`).
    // Returns true iff `out_penetration > 0.0f`.
    bool ClosestSurfacePoint(
        const Vec3& p, float radius,
        Vec3& out_normal, float& out_penetration) const noexcept;

    // Analytical SDF signed distance (> 0 inside playable arena, < 0 inside solid walls).
    [[nodiscard]] float SignedDistance(const Vec3& p, Vec3& out_normal) const noexcept;

    // Raycast against the analytical arena SDF.
    bool Raycast(
        const Vec3& origin, const Vec3& dir, float max_dist,
        Vec3& out_point, Vec3& out_normal, float& out_dist) const noexcept;

    // Blue scores at Y > +5120 + BALL_RADIUS; Orange scores at Y < -5120 - BALL_RADIUS.
    bool IsInsideGoal(
        const Vec3& ball_pos, float ball_radius,
        Team& out_scoring_team) const noexcept;

private:
    ArenaConfig cfg_{};
};

} // namespace rl
