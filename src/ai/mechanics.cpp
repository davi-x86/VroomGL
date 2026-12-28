#include "ai/mechanics.hpp"

#include "ai/pid_controllers.hpp"
#include "core/constants.hpp"
#include "physics/ball_physics.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace rl {

namespace {

[[nodiscard]] inline float ClampUnit(float v) noexcept {
    return std::clamp(v, -1.0f, 1.0f);
}

[[nodiscard]] inline float EstimateGroundTime(const CarState& car,
                                              const Vec3& target_pos,
                                              const DifficultyProfile& profile) noexcept {
    const Vec3 delta = target_pos - car.pos;
    const float horiz_dist = std::hypot(delta.x, delta.y);
    const float climb_dist = std::max(0.0f, target_pos.z - car.pos.z) * 0.65f;
    const float total_dist = horiz_dist + climb_dist;
    if (total_dist < 1.0f) return 0.0f;

    const Vec3 dir = (horiz_dist > 1e-3f)
        ? Vec3{delta.x / horiz_dist, delta.y / horiz_dist, 0.0f}
        : Vec3::UnitX();
    const float v_proj = std::max(0.0f, car.vel.x * dir.x + car.vel.y * dir.y);
    const float tier_max = cfg::CAR_MAX_SPEED * profile.max_speed_fraction;
    const float max_v = std::min(tier_max, (car.boost > 20.0f) ? 2150.0f : cfg::CAR_MAX_GROUND_SPEED);
    const float avg_v = std::clamp(0.5f * (v_proj + max_v), 450.0f, std::max(450.0f, max_v));

    const float turn_angle = std::fabs(ComputeSignedSteerAngle(car, target_pos));
    const float turn_penalty = turn_angle * (profile.allow_powerslide ? 0.14f : 0.28f);
    const float air_land_penalty = (!car.on_ground && car.pos.z > 80.0f) ? 0.22f : 0.0f;
    return total_dist / avg_v + turn_penalty + air_land_penalty;
}

[[nodiscard]] inline float EstimateAerialTime(const CarState& car, const Vec3& target_pos) noexcept {
    const Vec3 delta = target_pos - car.pos;
    const float dist = delta.Length();
    if (dist < 1.0f) return 0.0f;

    const Vec3 dir = delta / dist;
    const float v_proj = std::max(0.0f, car.vel.Dot(dir));
    // Account for boost acceleration + initial jump impulse
    const float accel = (car.boost > 15.0f) ? (cfg::CAR_BOOST_ACCEL * 0.72f) : 120.0f;
    // Solve d = v0*t + 0.5*a*t^2
    const float disc = v_proj * v_proj + 2.0f * accel * dist;
    const float t_flight = (-v_proj + std::sqrt(std::max(0.0f, disc))) / std::max(accel, 1.0f);
    const Vec3 fwd = car.orient.ToMat3().Forward();
    const float angle_to_aim = std::acos(std::clamp(fwd.Dot(dir), -1.0f, 1.0f));
    const float align_penalty = 0.18f + angle_to_aim * 0.16f;
    return t_flight + align_penalty;
}

[[nodiscard]] inline float ApproxWallSurface(const Vec3& p, Vec3& out_n) noexcept {
    const float ax = std::fabs(p.x);
    const float ay = std::fabs(p.y);
    const float sx = (p.x >= 0.0f) ? -1.0f : 1.0f;
    const float sy = (p.y >= 0.0f) ? -1.0f : 1.0f;
    const float dx = cfg::ARENA_EXTENT_X - ax;
    const float dy = cfg::ARENA_EXTENT_Y - ay;
    const float dc = (cfg::CORNER_BEVEL_SUM - ax - ay) * 0.70710678f;
    if (dx <= dy && dx <= dc) {
        out_n = Vec3{sx, 0.0f, 0.0f};
        return dx;
    }
    if (dy <= dc) {
        out_n = Vec3{0.0f, sy, 0.0f};
        return dy;
    }
    out_n = Vec3{sx * 0.70710678f, sy * 0.70710678f, 0.0f};
    return dc;
}

} // namespace

InterceptCandidate FindBestIntercept(
    const CarState& car,
    const BallPrediction& prediction,
    const Vec3& target_goal_pos,
    const Vec3& own_goal_pos,
    const DifficultyProfile& profile,
    const PhysicsWorld* world) noexcept {
    InterceptCandidate best{};
    if (prediction.count <= 0) {
        return best;
    }

    const float R_eff = EffectiveBallRadius(prediction.is_beach_ball);
    const int32_t horizon = std::clamp(profile.prediction_horizon_steps, 1, prediction.count);
    const float cur_ball_dist = Vec3::Distance(car.pos, prediction.points[0].pos);
    const Vec3 to_cur_ball = (prediction.points[0].pos - car.pos).NormalizedSafe(car.orient.ToMat3().Forward());
    const bool facing_close_ball = (cur_ball_dist < 340.0f) &&
                                   (car.orient.ToMat3().Forward().Dot(to_cur_ball) > 0.25f);
    const int32_t max_idx = facing_close_ball ? std::min(horizon, 36) : horizon;
    const int32_t near_stride =
        (profile.rollout_candidates >= 48) ? 2 :
        ((profile.rollout_candidates >= 24) ? 3 :
        ((profile.rollout_candidates >= 10) ? 5 : 8));
    const int32_t far_stride = std::max(
        5, (horizon - 120) / std::max(1, profile.rollout_candidates / 2));

    const float opp_goal_sign = (target_goal_pos.y >= 0.0f) ? 1.0f : -1.0f;
    const bool has_opp_backboard =
        (prediction.backboard_bounce_idx > 0) &&
        (prediction.backboard_bounce_idx < horizon) &&
        (prediction.points[static_cast<size_t>(prediction.backboard_bounce_idx)].pos.y * opp_goal_sign > 3600.0f) &&
        (prediction.points[static_cast<size_t>(prediction.backboard_bounce_idx)].pos.z > 650.0f);

    // Pre-collect opponent defender positions once (zero allocations)
    std::array<Vec3, cfg::MAX_CARS> opp_positions{};
    uint8_t opp_count = 0;
    bool has_goal_defender = false;
    Vec3 goal_defender_pos{};
    float best_goal_def_dist = 2600.0f;
    if (world != nullptr) {
        const uint8_t n = world->NumCars();
        for (uint8_t c = 0; c < n; ++c) {
            const CarState& other = world->GetCar(c);
            if (other.team != car.team && !other.is_demolished) {
                opp_positions[opp_count++] = other.pos;
                const float dg = Vec3::Distance(other.pos, target_goal_pos);
                if (dg < best_goal_def_dist) {
                    best_goal_def_dist = dg;
                    goal_defender_pos = other.pos;
                    has_goal_defender = true;
                }
            }
        }
    }

    bool saw_backboard_bounce = false;
    int32_t bounce_count = 0;
    int32_t prev_checked_idx = 0;
    float prev_vy = prediction.points[0].vel.y;
    const float ground_height_thresh = (profile.allow_flip && profile.allow_aerial)
        ? (R_eff + 175.0f)
        : (R_eff + 145.0f);

    for (int32_t i = 0; i < max_idx;) {
        // Track exact bounce count across [prev_checked_idx + 1 .. i]
        if (i > 0) {
            for (int32_t k = prev_checked_idx + 1; k <= i; ++k) {
                const Vec3 dv = prediction.points[static_cast<size_t>(k)].vel -
                                prediction.points[static_cast<size_t>(k - 1)].vel;
                if (dv.LengthSq() > 1e4f) {
                    ++bounce_count;
                }
            }
            prev_checked_idx = i;
        }
        if (bounce_count > profile.max_bounce_reads) {
            break;
        }

        const auto& pt = prediction.points[static_cast<size_t>(i)];

        // Detect backboard bounce near opponent goal for redirect / double-tap reads
        if (i > 0) {
            const bool near_opp_backboard =
                (pt.pos.y * opp_goal_sign > cfg::ARENA_EXTENT_Y - 520.0f) &&
                (pt.pos.z > cfg::GOAL_HEIGHT * 0.85f);
            if (near_opp_backboard && (pt.vel.y * prev_vy < 0.0f)) {
                saw_backboard_bounce = true;
            }
            prev_vy = pt.vel.y;
        }

        // Beach Ball curve read: lower ranks blend toward naive linear extrapolation
        Vec3 eval_pos = pt.pos;
        if (prediction.is_beach_ball && profile.beach_spin_read < 0.99f) {
            Vec3 naive_pos = prediction.points[0].pos + prediction.points[0].vel * pt.time_offset;
            naive_pos.x = std::clamp(naive_pos.x, -cfg::ARENA_EXTENT_X + R_eff, cfg::ARENA_EXTENT_X - R_eff);
            naive_pos.y = std::clamp(naive_pos.y, -cfg::ARENA_EXTENT_Y + R_eff, cfg::ARENA_EXTENT_Y - R_eff);
            naive_pos.z = std::clamp(naive_pos.z, R_eff, cfg::ARENA_HEIGHT_Z - R_eff);
            eval_pos = Vec3::Lerp(naive_pos, pt.pos, profile.beach_spin_read);
        }

        // Skip balls above difficulty's aerial height limit
        if (eval_pos.z > profile.max_aerial_height + R_eff) {
            i += (i < 120) ? near_stride : far_stride;
            continue;
        }

        // Wall play check: only climb walls when the ball is genuinely rolling along a flat
        // side wall (not falling fast, not bouncing off wall, and not in corner/endline bevel),
        // or on the end wall when the car is already on the wall.
        bool is_wall_play = false;
        Vec3 wall_n = Vec3::UnitZ();
        float wall_sd = 1e9f;
        const bool on_side_wall = (std::fabs(eval_pos.x) > 3750.0f) &&
                                  (std::fabs(eval_pos.y) < 3800.0f);
        const bool on_end_wall = (car.pos.z > 140.0f) &&
                                 (std::fabs(eval_pos.y) > 4650.0f) &&
                                 (std::fabs(eval_pos.x) > 1350.0f || eval_pos.z > 850.0f);
        if (profile.allow_wall_play && (on_side_wall || on_end_wall) &&
            eval_pos.z >= 250.0f && eval_pos.z <= 850.0f &&
            pt.vel.z > -180.0f) {
            wall_sd = (world != nullptr)
                ? world->GetArena().SignedDistance(eval_pos, wall_n)
                : ApproxWallSurface(eval_pos, wall_n);
            if (wall_sd < R_eff + 24.0f && wall_n.z > -0.15f &&
                std::fabs(pt.vel.Dot(wall_n)) < 260.0f) {
                is_wall_play = true;
            }
        }

        const bool high_ball = !is_wall_play && (eval_pos.z > ground_height_thresh);
        if (high_ball && !profile.allow_aerial) {
            i += (i < 120) ? near_stride : far_stride;
            continue;
        }

        const bool urgent_save = (Vec3::Distance(eval_pos, own_goal_pos) < 2200.0f);
        const float req_aerial_boost = urgent_save
            ? ((eval_pos.z > 420.0f) ? profile.min_boost_for_aerial : 0.0f)
            : ((eval_pos.z > 420.0f) ? std::max(profile.min_boost_for_aerial, 28.0f) : profile.min_boost_for_aerial);
        if (high_ball && car.boost < req_aerial_boost &&
            (car.on_ground || car.pos.z < 180.0f || Vec3::Distance(car.pos, eval_pos) > 380.0f)) {
            i += (i < 120) ? near_stride : far_stride;
            continue;
        }

        const float req_t = high_ball
            ? EstimateAerialTime(car, eval_pos)
            : EstimateGroundTime(car, eval_pos, profile);

        const bool close_override = (!high_ball && cur_ball_dist < 340.0f && i >= 6 && i <= 24);
        if (close_override || req_t <= pt.time_offset + 0.06f) {
            // Compute offensive/defensive shot vector toward open goal corner (or slot if deep in corner).
            Vec3 effective_goal = target_goal_pos;
            const bool acute_endline =
                (eval_pos.y * opp_goal_sign > 3850.0f) &&
                (std::fabs(eval_pos.x) > cfg::GOAL_HALF_WIDTH + 200.0f);
            if (acute_endline && std::fabs(eval_pos.x) > 1650.0f) {
                effective_goal.y = target_goal_pos.y - opp_goal_sign * 480.0f;
            } else if (acute_endline) {
                effective_goal.y = target_goal_pos.y - opp_goal_sign * 260.0f;
            } else if (profile.allow_powershot) {
                const float corner_scale = 1.0f - std::min(1.0f, profile.aim_noise_rad * 4.0f);
                if (has_goal_defender) {
                    const float open_x = (goal_defender_pos.x >= 0.0f) ? -540.0f : 540.0f;
                    effective_goal.x = open_x * corner_scale;
                    effective_goal.z = 240.0f + 140.0f * corner_scale;
                } else {
                    effective_goal.z = 240.0f + 100.0f * corner_scale;
                }
            }
            Vec3 shot_dir = (effective_goal - eval_pos).NormalizedSafe(Vec3{0.0f, opp_goal_sign, 0.0f});

            // If ball is in our defensive third / near own goal, force an upfield clear
            // away from the goal mouth (never sideways across or into own goal).
            const float dist_own_goal = Vec3::Distance(eval_pos, own_goal_pos);
            if (dist_own_goal < 2400.0f || (eval_pos.y * opp_goal_sign < -1800.0f)) {
                const float side_x = (std::fabs(eval_pos.x) > 200.0f)
                    ? std::copysign(2800.0f, eval_pos.x)
                    : ((car.pos.x >= 0.0f) ? -2400.0f : 2400.0f);
                const Vec3 clear_target{side_x, -own_goal_pos.y * 0.2f, 0.0f};
                Vec3 clear_dir = (clear_target - eval_pos).NormalizedSafe(Vec3{0.0f, opp_goal_sign, 0.0f});
                if (clear_dir.y * opp_goal_sign < 0.55f) {
                    clear_dir.y = opp_goal_sign * 0.65f;
                    clear_dir = clear_dir.NormalizedSafe(Vec3{0.0f, opp_goal_sign, 0.0f});
                }
                const float blend = (dist_own_goal < 1800.0f) ? 0.85f : 0.60f;
                shot_dir = Vec3::Lerp(shot_dir, clear_dir, blend).NormalizedSafe(clear_dir);
                if (shot_dir.y * opp_goal_sign < 0.45f) {
                    shot_dir.y = opp_goal_sign * 0.55f;
                    shot_dir = shot_dir.NormalizedSafe(Vec3{0.0f, opp_goal_sign, 0.0f});
                }
            }

            // Offset intercept point behind ball along shot_dir.
            const Vec3 car_to_ball = eval_pos - car.pos;
            const Vec3 approach_dir = car_to_ball.NormalizedSafe(shot_dir);
            const float shot_alignment = approach_dir.Dot(shot_dir);

            const Vec3 car_to_ball_xy{car_to_ball.x, car_to_ball.y, 0.0f};
            const Vec3 shot_xy = Vec3{shot_dir.x, shot_dir.y, 0.0f}.NormalizedSafe(Vec3::UnitY());
            const float along_xy = car_to_ball_xy.Dot(shot_xy);
            const float perp_dist = (car_to_ball_xy - shot_xy * along_xy).Length();
            const float dist_horiz = car_to_ball_xy.Length();

            float offset_dist = high_ball ? (R_eff * 0.72f) : (R_eff * 0.68f);
            if (!high_ball && !is_wall_play && profile.tier >= BotDifficulty::Champion &&
                cur_ball_dist < 420.0f && dist_own_goal > 2400.0f && shot_alignment < 0.72f) {
                offset_dist = R_eff * 0.95f;
            } else if (!high_ball && !is_wall_play && profile.tier >= BotDifficulty::Platinum &&
                       dist_own_goal > 2400.0f && (eval_pos.y * opp_goal_sign > -400.0f) &&
                       along_xy > 15.0f) {
                if (dist_horiz > 550.0f && along_xy > 80.0f) {
                    const float max_carrot = std::min(200.0f, std::max(0.0f, (dist_horiz - 550.0f) * 0.28f));
                    offset_dist += std::min(max_carrot, perp_dist * 0.40f);
                } else if (shot_alignment < 0.96f && (eval_pos.y * opp_goal_sign > 0.0f)) {
                    offset_dist += std::min(35.0f, perp_dist * 0.25f);
                }
            }
            const bool near_wall_or_corner =
                (std::fabs(eval_pos.x) > 3350.0f) ||
                (std::fabs(eval_pos.y) > 4450.0f) ||
                (std::fabs(eval_pos.x) + std::fabs(eval_pos.y) > 7350.0f);
            if (!high_ball && !is_wall_play && near_wall_or_corner) {
                offset_dist = std::min(offset_dist, R_eff * 0.45f);
            }

            // Beach Ball spin-transfer curve strike around defender in attacking half
            Vec3 curve_lat_offset{};
            if (!is_wall_play && prediction.is_beach_ball && profile.allow_curve_strike &&
                world != nullptr && eval_pos.y * opp_goal_sign > -400.0f) {
                const Vec3 seg = effective_goal - eval_pos;
                const float seg_len_sq = seg.x * seg.x + seg.y * seg.y;
                if (seg_len_sq > 1e4f) {
                    const Vec3 right_perp{shot_xy.y, -shot_xy.x, 0.0f};
                    for (uint8_t oi = 0; oi < opp_count; ++oi) {
                        const Vec3 to_opp = opp_positions[oi] - eval_pos;
                        const float along = to_opp.x * shot_xy.x + to_opp.y * shot_xy.y;
                        if (along > 120.0f && along * along < seg_len_sq) {
                            const float lat = to_opp.x * right_perp.x + to_opp.y * right_perp.y;
                            if (std::fabs(lat) < 650.0f) {
                                const float strike_sign = (std::fabs(lat) > 40.0f)
                                    ? ((lat >= 0.0f) ? 1.0f : -1.0f)
                                    : ((effective_goal.x >= 0.0f) ? -1.0f : 1.0f);
                                curve_lat_offset = right_perp * (strike_sign * 0.36f * R_eff);
                                break;
                            }
                        }
                    }
                }
            }

            Vec3 aim_pt{};
            if (is_wall_play) {
                const Vec3 wall_pt = eval_pos - wall_n * (wall_sd - cfg::CAR_RESTING_Z);
                Vec3 wall_shot = shot_dir - wall_n * shot_dir.Dot(wall_n);
                wall_shot = wall_shot.NormalizedSafe(Vec3{0.0f, opp_goal_sign, 0.0f});
                aim_pt = wall_pt - wall_shot * (R_eff * 0.70f);
            } else {
                aim_pt = eval_pos - shot_dir * offset_dist + curve_lat_offset;
                aim_pt.z = std::max(aim_pt.z, cfg::CAR_RESTING_Z);
            }

            // Own-goal safety guard & clean committed turn-around without circling
            const Vec3 cur_ball_pos = prediction.points[0].pos;
            const float dist_car_own = std::hypot(car.pos.x - own_goal_pos.x, car.pos.y - own_goal_pos.y);
            const float dist_cur_ball_own_2d = std::hypot(cur_ball_pos.x - own_goal_pos.x, cur_ball_pos.y - own_goal_pos.y);
            const bool car_is_goalside = (dist_car_own <= dist_cur_ball_own_2d + 50.0f) &&
                                         ((car.pos.y - cur_ball_pos.y) * opp_goal_sign < 15.0f);

            const Vec3 ball_to_own = (own_goal_pos - eval_pos).NormalizedSafe(Vec3{0.0f, -opp_goal_sign, 0.0f});
            const bool ahead_of_cur_ball = (car.pos.y * opp_goal_sign > cur_ball_pos.y * opp_goal_sign + 40.0f);
            const bool pushing_toward_own_mouth =
                !car_is_goalside &&
                (std::fabs(eval_pos.x) < 1350.0f) &&
                (approach_dir.Dot(ball_to_own) > 0.20f) &&
                (car.vel.Dot(ball_to_own) > 250.0f);

            if (!high_ball && !is_wall_play && !car_is_goalside &&
                (ahead_of_cur_ball || pushing_toward_own_mouth || along_xy < -45.0f)) {
                if (dist_own_goal < 1400.0f && std::fabs(eval_pos.x) < 1100.0f && pushing_toward_own_mouth) {
                    // Ball is threatening own goal mouth while car is ahead of it:
                    // step inside the goal line without rear-ending the ball into own net.
                    const float bypass_side = (car.pos.x >= cur_ball_pos.x) ? 1.0f : -1.0f;
                    const float safe_x = std::clamp(
                        cur_ball_pos.x + bypass_side * (R_eff + 200.0f),
                        -620.0f, 620.0f);
                    aim_pt = Vec3{
                        safe_x,
                        own_goal_pos.y + opp_goal_sign * 240.0f,
                        cfg::CAR_RESTING_Z
                    };
                } else if (ahead_of_cur_ball || along_xy < -45.0f) {
                    // Pick a single committed turn-around point on own-goal side of ball
                    // (no oscillating dist-scaled wrap carrot that causes endless orbiting).
                    const Vec3 side_perp{-shot_xy.y, shot_xy.x, 0.0f};
                    const float side_sign = ((car.pos - eval_pos).Dot(side_perp) >= 0.0f) ? 1.0f : -1.0f;
                    if (dist_horiz <= 700.0f) {
                        const float lat_nudge = pushing_toward_own_mouth ? (side_sign * 220.0f) : 0.0f;
                        aim_pt = eval_pos - shot_xy * (R_eff + 165.0f) + side_perp * lat_nudge;
                    } else {
                        aim_pt = eval_pos - shot_xy * 260.0f + side_perp * (side_sign * 220.0f);
                    }
                    aim_pt.z = cfg::CAR_RESTING_Z;
                }
            }

            if (!high_ball && !is_wall_play) {
                aim_pt.x = std::clamp(aim_pt.x, -cfg::ARENA_EXTENT_X + 220.0f, cfg::ARENA_EXTENT_X - 220.0f);
                const float y_margin = (std::fabs(aim_pt.x) < cfg::GOAL_HALF_WIDTH + 220.0f) ? 60.0f : 220.0f;
                aim_pt.y = std::clamp(aim_pt.y, -cfg::ARENA_EXTENT_Y + y_margin, cfg::ARENA_EXTENT_Y - y_margin);
                const float bevel_sum = std::fabs(aim_pt.x) + std::fabs(aim_pt.y);
                constexpr float kMaxBevel = cfg::CORNER_BEVEL_SUM - 420.0f; // stay off R=512 corner wall
                if (bevel_sum > kMaxBevel && bevel_sum > 1e-3f) {
                    const float excess = 0.5f * (bevel_sum - kMaxBevel);
                    aim_pt.x -= std::copysign(excess, aim_pt.x);
                    aim_pt.y -= std::copysign(excess, aim_pt.y);
                }
            }

            // Score favors earlier intercept, good shot angle, and backboard double-tap opportunities
            const Vec3 aim_dir = (aim_pt - car.pos).NormalizedSafe(shot_dir);
            const float aim_align = aim_dir.Dot(shot_dir);
            float score = 20.0f - pt.time_offset * 4.5f + shot_alignment * 2.2f + aim_align * 0.8f;

            if (high_ball) {
                score -= (eval_pos.z < 360.0f) ? 2.1f : 0.45f; // prefer ground shots over low/mid aerials
            }
            const bool post_backboard_window =
                has_opp_backboard && (i >= prediction.backboard_bounce_idx);
            const bool double_tap_hit =
                high_ball &&
                ((profile.allow_double_tap && post_backboard_window) ||
                 (profile.allow_redirects && saw_backboard_bounce));
            if (double_tap_hit) {
                score += post_backboard_window ? 2.6f : 1.6f;
            }

            if (score > best.score) {
                best.valid = true;
                best.is_aerial = high_ball;
                best.is_redirect = double_tap_hit;
                best.ball_pos = eval_pos;
                best.intercept_pos = aim_pt;
                best.hit_dir = shot_dir;
                best.time_offset = pt.time_offset;
                best.score = score;
            }

            // Early exit once we find a crisp, well-aligned immediate hit
            if (pt.time_offset < 0.55f && shot_alignment > 0.78f && !post_backboard_window) {
                break;
            }
        }

        i += (i < 120) ? near_stride : far_stride;
    }

    // Fallback: drive toward earliest reachable prediction point near ground
    if (!best.valid) {
        const int32_t fallback_idx = std::min(prediction.count - 1, 30);
        const auto& pt = prediction.points[static_cast<size_t>(fallback_idx)];
        Vec3 shot_dir = (target_goal_pos - pt.pos).NormalizedSafe(Vec3{0.0f, opp_goal_sign, 0.0f});
        best.valid = true;
        best.is_aerial = false;
        best.is_redirect = false;
        best.ball_pos = pt.pos;
        best.intercept_pos = pt.pos - shot_dir * (R_eff * 0.8f);
        best.intercept_pos.z = cfg::CAR_RESTING_Z;
        best.hit_dir = shot_dir;
        best.time_offset = pt.time_offset;
        best.score = 0.0f;
    }

    return best;
}

bool CanDribbleBall(const CarState& car, const BallState& ball) noexcept {
    if (!car.on_ground || car.is_demolished || ball.spiked_by_car_id >= 0) {
        return false;
    }
    const float R_eff = EffectiveBallRadius(ball);
    const float dx = ball.pos.x - car.pos.x;
    const float dy = ball.pos.y - car.pos.y;
    const float horiz_dist = std::hypot(dx, dy);
    const float dz = ball.pos.z - car.pos.z;
    const float rel_speed = (ball.vel - car.vel).Length();
    return (horiz_dist < R_eff * 0.90f) &&
           (dz > R_eff + 18.0f && dz < R_eff + 80.0f) &&
           (rel_speed < 280.0f);
}

bool TryStartSpeedflip(MechanicState& state, const CarState& car, const Vec3& target_pos) noexcept {
    if (state.active != MechanicType::None || !car.on_ground || car.has_flipped ||
        car.boost < 12.0f || car.vel.Length() < 620.0f) {
        return false;
    }
    const Vec3 local = car.orient.UnrotateVec(target_pos - car.pos);
    state.active = MechanicType::Speedflip;
    state.elapsed = 0.0f;
    state.duration = 0.56f;
    state.side = (local.y <= 0.0f) ? 1.0f : -1.0f;
    state.target_pos = target_pos;
    state.sub_stage_done = false;
    return true;
}

bool TryStartFastAerial(MechanicState& state,
                        const CarState& car,
                        const Vec3& intercept_pos,
                        float time_offset) noexcept {
    if (state.active != MechanicType::None || !car.on_ground || car.boost < 32.0f) {
        return false;
    }
    state.active = MechanicType::FastAerial;
    state.elapsed = 0.0f;
    state.duration = std::clamp(time_offset, 0.35f, 2.2f);
    state.target_pos = intercept_pos;
    state.target_time = time_offset;
    state.sub_stage_done = false;
    return true;
}

bool TryStartHalfFlip(MechanicState& state, const CarState& car, const Vec3& target_pos) noexcept {
    if (state.active != MechanicType::None || !car.on_ground || car.has_flipped) {
        return false;
    }
    const float fwd_vel = car.vel.Dot(car.orient.ToMat3().Forward());
    if (fwd_vel >= 750.0f) {
        return false;
    }
    const float angle = ComputeSignedSteerAngle(car, target_pos);
    if (std::fabs(angle) < 2.40f) {
        return false;
    }
    state.active = MechanicType::HalfFlip;
    state.elapsed = 0.0f;
    state.duration = 0.85f;
    state.side = (angle >= 0.0f) ? 1.0f : -1.0f;
    state.target_pos = target_pos;
    state.sub_stage_done = false;
    return true;
}

bool TryStartWaveDash(MechanicState& state, const CarState& car, const Vec3& target_pos) noexcept {
    if (state.active != MechanicType::None || car.on_ground || car.has_flipped) {
        return false;
    }
    if (car.pos.z > 72.0f || car.pos.z < 20.0f || car.vel.z >= -40.0f) {
        return false;
    }
    const float horiz_speed = std::hypot(car.vel.x, car.vel.y);
    if (horiz_speed < 450.0f) {
        return false;
    }
    state.active = MechanicType::WaveDash;
    state.elapsed = 0.0f;
    state.duration = 0.45f;
    state.target_pos = target_pos;
    state.sub_stage_done = false;
    return true;
}

bool TryStartFlick(MechanicState& state, const CarState& car, float side) noexcept {
    if (state.active != MechanicType::None || !car.on_ground || car.has_flipped) {
        return false;
    }
    state.active = MechanicType::Flick;
    state.elapsed = 0.0f;
    state.duration = 0.55f;
    state.side = (side >= 0.0f) ? 1.0f : -1.0f;
    state.sub_stage_done = false;
    return true;
}

bool TryStartFrontFlip(MechanicState& state, const CarState& car, float side) noexcept {
    if (state.active != MechanicType::None || !car.on_ground || car.has_flipped) {
        return false;
    }
    state.active = MechanicType::FrontFlipDrive;
    state.elapsed = 0.0f;
    state.duration = 0.85f;
    state.side = side;
    state.sub_stage_done = false;
    return true;
}

bool TryStartLowHopShot(MechanicState& state,
                        const CarState& car,
                        const Vec3& target_pos,
                        float time_offset) noexcept {
    if (state.active != MechanicType::None || !car.on_ground || car.has_flipped) {
        return false;
    }
    state.active = MechanicType::LowHopShot;
    state.elapsed = 0.0f;
    state.duration = 0.55f;
    state.target_pos = target_pos;
    state.target_time = std::clamp(time_offset, 0.10f, 0.35f);
    state.sub_stage_done = false;
    return true;
}

bool TryStartFlipReset(MechanicState& state,
                       const CarState& car,
                       const Vec3& ball_pos,
                       const Vec3& opp_goal_pos,
                       bool is_beach_ball) noexcept {
    if (state.active != MechanicType::None || car.on_ground || !car.has_flipped ||
        car.boost < 22.0f || ball_pos.z <= 550.0f) {
        return false;
    }
    const float opp_sign = (opp_goal_pos.y >= 0.0f) ? 1.0f : -1.0f;
    if (ball_pos.y * opp_sign <= 0.0f) {
        return false;
    }
    const float R_eff = EffectiveBallRadius(is_beach_ball);
    if (Vec3::Distance(car.pos, ball_pos) > 650.0f + (R_eff - cfg::BALL_RADIUS)) {
        return false;
    }
    const Vec3 to_goal = (opp_goal_pos - car.pos).NormalizedSafe(Vec3{0.0f, opp_sign, 0.0f});
    if ((ball_pos - car.pos).Dot(to_goal) < -80.0f) {
        return false;
    }
    state.active = MechanicType::FlipReset;
    state.elapsed = 0.0f;
    state.duration = 1.65f;
    state.side = 1.0f;
    state.target_pos = ball_pos;
    state.target_time = 0.0f;
    state.sub_stage_done = false;
    return true;
}

bool StepActiveMechanic(MechanicState& state,
                        const CarState& car,
                        const BallState& ball,
                        const Vec3& opp_goal_pos,
                        const DifficultyProfile& profile,
                        float dt,
                        CarInput& out) noexcept {
    if (state.active == MechanicType::None) {
        return false;
    }

    state.elapsed += dt;
    out = CarInput{};
    const float R_eff = EffectiveBallRadius(ball);

    switch (state.active) {
    case MechanicType::Speedflip: {
        // Immediate ball-contact abort so direct 50/50 drive/flip executes cleanly
        if (Vec3::Distance(car.pos, ball.pos) < R_eff + 135.0f) {
            state.Reset();
            return false;
        }

        out.throttle = 1.0f;
        out.boost = (car.boost > 0.5f);

        const Vec3 fwd_xy = Vec3{
            state.target_pos.x - car.pos.x,
            state.target_pos.y - car.pos.y,
            0.0f
        }.NormalizedSafe(Vec3{
            car.orient.ToMat3().Forward().x,
            car.orient.ToMat3().Forward().y,
            0.0f
        }.NormalizedSafe(Vec3::UnitX()));

        if (state.elapsed < 0.03f) {
            // Brief pre-steer before pure front-flip cancel
            out.steer = -state.side * 0.25f;
        } else if (state.elapsed < 0.09f) {
            // 0.06s first jump
            out.jump = true;
            out.pitch = 0.0f;
        } else if (state.elapsed < 0.11f) {
            // 0.02s release jump before flip trigger
            out.jump = false;
        } else if (state.elapsed < 0.15f) {
            // 0.04s pure front flip trigger (|dl| == 0.0f avoids StepCar roll-runaway)
            out.jump = true;
            out.pitch = -1.0f;
            out.yaw = 0.0f;
            out.roll = 0.0f;
        } else if (state.elapsed < 0.41f) {
            // 0.26s pitch-up cancel + PD roll/yaw stabilization to UnitZ()
            ComputeAerialAttitudeInput(car, fwd_xy, Vec3::UnitZ(), out);
            out.jump = false;
            out.pitch = 1.0f;
        } else {
            // Align wheels cleanly onto floor toward target_pos
            ComputeAerialAttitudeInput(car, fwd_xy, Vec3::UnitZ(), out);
            out.handbrake = true;
        }

        if (state.elapsed >= state.duration || (state.elapsed > 0.35f && car.on_ground)) {
            state.Reset();
            return false;
        }
        return true;
    }

    case MechanicType::FastAerial: {
        const float rem = std::max(0.05f, state.target_time - state.elapsed);
        const Vec3 delta = state.target_pos - car.pos;
        const Vec3 dir = delta.NormalizedSafe(Vec3::UnitX());
        out.throttle = 1.0f;
        out.boost = (car.boost > 0.5f);

        if (state.elapsed < 0.14f) {
            // Hold first jump while tilting nose dynamically by target elevation angle
            const float dxy = std::hypot(delta.x, delta.y);
            const float elev = std::atan2(std::max(0.0f, delta.z), std::max(1.0f, dxy));
            const float min_pitch = std::clamp(0.18f + elev * 0.55f, 0.20f, 0.72f);
            out.jump = true;
            ComputeAerialAttitudeInput(car, dir, Vec3::UnitZ(), out);
            out.pitch = std::max(out.pitch, min_pitch);
        } else if (state.elapsed < 0.165f) {
            // Neutral release before double jump
            out.jump = false;
            out.pitch = 0.0f;
            out.yaw = 0.0f;
            out.roll = 0.0f;
        } else if (state.elapsed < 0.21f && !car.has_double_jumped) {
            // Neutral second jump while continuing to boost
            out.jump = true;
            out.pitch = 0.0f;
            out.yaw = 0.0f;
            out.roll = 0.0f;
        } else {
            // Full PD aerial flight toward predicted intercept
            out.jump = false;
            ComputeAerialBoostFlightInput(car, state.target_pos, rem, Vec3::UnitZ(), profile, out);
        }

        if (state.elapsed >= state.duration || (state.elapsed > 0.30f && car.on_ground)) {
            state.Reset();
            return false;
        }
        return true;
    }

    case MechanicType::HalfFlip: {
        out.throttle = -1.0f;

        if (state.elapsed < 0.04f) {
            // Initial jump
            out.jump = true;
            out.pitch = 0.4f;
        } else if (state.elapsed < 0.065f) {
            out.jump = false;
        } else if (state.elapsed < 0.105f) {
            // Backflip (pitch = +1.0 = nose up/back)
            out.jump = true;
            out.pitch = 1.0f;
        } else if (state.elapsed < 0.34f) {
            // Let backflip rotate car backward (~140-170 deg) before canceling
            out.jump = false;
            out.pitch = 0.0f;
        } else if (state.elapsed < 0.76f) {
            // Pitch-forward cancel + 180 deg air roll
            out.jump = false;
            out.pitch = -1.0f;
            out.roll = state.side;
            out.throttle = 1.0f;
            out.boost = (state.elapsed > 0.52f && car.boost > 5.0f);
        } else {
            const Vec3 fwd = (state.target_pos - car.pos).NormalizedSafe(opp_goal_pos - car.pos);
            ComputeAerialAttitudeInput(car, Vec3{fwd.x, fwd.y, 0.0f}.NormalizedSafe(fwd), Vec3::UnitZ(), out);
            out.throttle = 1.0f;
            out.boost = (car.boost > 5.0f);
        }

        const Vec3 to_tgt_xy = Vec3{
            state.target_pos.x - car.pos.x,
            state.target_pos.y - car.pos.y,
            0.0f
        }.NormalizedSafe(Vec3{
            opp_goal_pos.x - car.pos.x,
            opp_goal_pos.y - car.pos.y,
            0.0f
        }.NormalizedSafe(Vec3::UnitY()));
        const Vec3 fwd_xy = Vec3{
            car.orient.ToMat3().Forward().x,
            car.orient.ToMat3().Forward().y,
            0.0f
        }.NormalizedSafe(Vec3::UnitX());
        // Exit early once grounded and nose is within 0.55 rad of target (cos(0.55) ~= 0.8525)
        const bool aligned_exit = (car.on_ground && state.elapsed > 0.35f &&
                                   fwd_xy.Dot(to_tgt_xy) > 0.8525f);
        if (state.elapsed >= state.duration || aligned_exit ||
            (state.elapsed > 0.55f && car.on_ground)) {
            state.Reset();
            return false;
        }
        return true;
    }

    case MechanicType::WaveDash: {
        out.throttle = 1.0f;
        const Vec3 flat_fwd = Vec3{car.vel.x, car.vel.y, 0.0f}.NormalizedSafe(car.orient.ToMat3().Forward());
        if (!state.sub_stage_done) {
            // Level pitch slightly (+0.10) until wheels approach floor
            ComputeAerialAttitudeInput(car, (flat_fwd + Vec3{0.0f, 0.0f, 0.10f}).NormalizedSafe(), Vec3::UnitZ(), out);
            if (car.pos.z <= 34.0f && !car.has_flipped) {
                // Trigger forward flip into floor
                out.jump = true;
                out.pitch = -1.0f;
                out.yaw = 0.0f;
                out.roll = 0.0f;
                state.sub_stage_done = true;
            }
        }

        if (car.on_ground || state.elapsed >= state.duration) {
            state.Reset();
            return false;
        }
        return true;
    }

    case MechanicType::Flick: {
        out.throttle = 1.0f;
        out.boost = (car.boost > 5.0f);
        if (state.elapsed < 0.06f) {
            out.jump = true;
            out.pitch = -0.25f;
        } else if (state.elapsed < 0.09f) {
            out.jump = false;
        } else if (state.elapsed < 0.14f) {
            // 45-degree diagonal flick
            out.jump = true;
            out.pitch = -1.0f;
            out.yaw = state.side * 0.65f;
        } else {
            out.jump = false;
            const Vec3 flat_fwd = Vec3{car.vel.x, car.vel.y, 0.0f}.NormalizedSafe(car.orient.ToMat3().Forward());
            ComputeAerialAttitudeInput(car, flat_fwd, Vec3::UnitZ(), out);
        }

        if (state.elapsed >= state.duration || (state.elapsed > 0.25f && car.on_ground)) {
            state.Reset();
            return false;
        }
        return true;
    }

    case MechanicType::FrontFlipDrive: {
        const Vec3 flat_fwd = Vec3{car.vel.x, car.vel.y, 0.0f}.NormalizedSafe(car.orient.ToMat3().Forward());
        out.throttle = 1.0f;
        out.boost = (profile.max_speed_fraction >= 0.70f) &&
                    (car.boost > 2.0f) &&
                    (car.orient.ToMat3().Forward().Dot(flat_fwd) > 0.55f);
        if (state.elapsed < 0.09f) {
            out.jump = true;
            out.pitch = 0.0f;
        } else if (state.elapsed < 0.115f) {
            out.jump = false;
        } else if (state.elapsed < 0.165f) {
            out.jump = true;
            out.pitch = -1.0f;
            out.yaw = state.side * 0.25f;
        } else if (car.has_flipped && car.flip_timer < cfg::FLIP_TORQUE_TIME) {
            // Allow the 360-degree front flip to complete cleanly without self-canceling pitch
            out.jump = false;
            out.pitch = 0.0f;
            out.yaw = 0.0f;
            out.roll = 0.0f;
        } else {
            out.jump = false;
            ComputeAerialAttitudeInput(car, flat_fwd, Vec3::UnitZ(), out);
        }

        if (state.elapsed >= state.duration || (state.elapsed > 0.35f && car.on_ground)) {
            state.Reset();
            return false;
        }
        return true;
    }

    case MechanicType::LowHopShot: {
        out.throttle = 1.0f;
        const Vec3 to_tgt = (state.target_pos - car.pos).NormalizedSafe(car.orient.ToMat3().Forward());
        out.boost = (car.boost > 2.0f) && (car.orient.ToMat3().Forward().Dot(to_tgt) > 0.7f);

        if (state.elapsed < 0.13f) {
            out.jump = true;
            out.pitch = 0.18f;
        } else if (state.elapsed < 0.16f) {
            out.jump = false;
        } else if (!state.sub_stage_done && !car.has_flipped &&
                   (Vec3::Distance(car.pos, ball.pos) < R_eff + 185.0f ||
                    state.elapsed >= std::max(0.18f, state.target_time - 0.04f))) {
            out.jump = true;
            out.pitch = -1.0f;
            out.yaw = ClampUnit(ComputeSignedSteerAngle(car, state.target_pos) * 0.5f);
            out.roll = 0.0f;
            state.sub_stage_done = true;
        } else if (car.has_flipped && car.flip_timer < cfg::FLIP_TORQUE_TIME) {
            out.jump = false;
            out.pitch = 0.0f;
            out.yaw = 0.0f;
            out.roll = 0.0f;
        } else {
            out.jump = false;
            const Vec3 flat_tgt = Vec3{to_tgt.x, to_tgt.y, 0.0f}.NormalizedSafe(car.orient.ToMat3().Forward());
            ComputeAerialAttitudeInput(car, flat_tgt, Vec3::UnitZ(), out);
        }

        if ((state.elapsed > 0.30f && car.on_ground) || state.elapsed >= state.duration) {
            state.Reset();
            return false;
        }
        return true;
    }

    case MechanicType::FlipReset: {
        if (!state.sub_stage_done && (car.wheels_on_ball || !car.has_flipped)) {
            state.sub_stage_done = true;
            state.target_time = state.elapsed;
        }

        if (!state.sub_stage_done) {
            const Vec3 under_ball = ball.pos - Vec3{0.0f, 0.0f, R_eff + 16.0f};
            const Vec3 to_ball = (ball.pos - car.pos).NormalizedSafe(Vec3::UnitZ());
            // Wheel rays in StepCar cast along -up, so desired_up = -to_ball aims
            // all 4 wheels directly onto the ball; orthogonalize forward against to_ball.
            const Vec3 goal_dir = (opp_goal_pos - car.pos).NormalizedSafe(car.orient.ToMat3().Forward());
            Vec3 desired_forward = goal_dir - to_ball * goal_dir.Dot(to_ball);
            if (desired_forward.LengthSq() < 1e-4f) {
                desired_forward = Vec3{opp_goal_pos.x - car.pos.x, opp_goal_pos.y - car.pos.y, 0.0f};
            }
            desired_forward = desired_forward.NormalizedSafe(car.orient.ToMat3().Forward());

            const float dist_under = Vec3::Distance(car.pos, under_ball);
            if (dist_under > 150.0f) {
                // Fly toward under_ball while rolling belly-up (-UnitZ fallback avoids
                // up_proj flipping back to +UnitZ when aim_dir aligns with to_ball).
                Vec3 flight_up = (-to_ball - desired_forward * 0.25f).NormalizedSafe(-Vec3::UnitZ());
                ComputeAerialBoostFlightInput(car, under_ball, 0.45f, flight_up, profile, out);
                // Roll briskly to belly-up so all 4 wheels face the ball before contact
                if (car.orient.ToMat3().Up().z > -0.70f) {
                    out.roll = (out.roll >= 0.0f) ? 1.0f : -1.0f;
                }
            } else {
                ComputeAerialAttitudeInput(car, desired_forward, -to_ball, out);
                if (car.orient.ToMat3().Up().z > -0.70f) {
                    out.roll = (out.roll >= 0.0f) ? 1.0f : -1.0f;
                }
                out.throttle = 1.0f;
                const Vec3 to_under = (under_ball - car.pos).NormalizedSafe(desired_forward);
                const float fwd_align = car.orient.ToMat3().Forward().Dot(to_under);
                out.boost = (car.boost > 2.0f) && (fwd_align > 0.25f) && (dist_under > 25.0f);
            }
        } else {
            // Phase 2: immediately flip into the ball toward opp_goal_pos
            const float p2 = state.elapsed - state.target_time;
            out.throttle = 1.0f;
            out.boost = (car.boost > 2.0f);
            if (p2 < 0.045f) {
                const float steer_ang = ComputeSignedSteerAngle(car, opp_goal_pos);
                out.jump = true;
                out.pitch = -1.0f;
                out.yaw = ClampUnit(steer_ang * 0.65f);
                out.roll = 0.0f;
            } else if (car.has_flipped && car.flip_timer < cfg::FLIP_TORQUE_TIME) {
                out.jump = false;
                out.pitch = 0.0f;
                out.yaw = 0.0f;
                out.roll = 0.0f;
            } else {
                const Vec3 flat_goal = Vec3{
                    opp_goal_pos.x - car.pos.x,
                    opp_goal_pos.y - car.pos.y,
                    0.0f
                }.NormalizedSafe(car.orient.ToMat3().Forward());
                ComputeAerialAttitudeInput(car, flat_goal, Vec3::UnitZ(), out);
            }
            if (p2 > 0.70f) {
                state.Reset();
                return false;
            }
        }

        if (car.on_ground || state.elapsed >= state.duration) {
            state.Reset();
            return false;
        }
        return true;
    }

    case MechanicType::Dribble:
    case MechanicType::None:
    default:
        state.Reset();
        return false;
    }
}

void ComputeDribbleInput(const CarState& car,
                         const BallState& ball,
                         const Vec3& opp_goal_pos,
                         const DifficultyProfile& profile,
                         CarInput& out) noexcept {
    // Predict ball slightly ahead and position car slightly opposite goal_dir to push toward goal
    const Vec3 goal_dir = (opp_goal_pos - ball.pos).NormalizedSafe(Vec3::UnitY());
    const Vec3 lead_ball = ball.pos + ball.vel * 0.055f;
    const Vec3 target_pos = lead_ball - goal_dir * 26.0f;

    const float ball_horiz_speed = std::hypot(ball.vel.x, ball.vel.y);
    const float desired_speed = std::clamp(ball_horiz_speed + 85.0f, 550.0f, 1550.0f);

    ComputeGroundDriveInput(car, target_pos, desired_speed, false, profile, out);
    // Avoid jerky powerslides while balancing ball on roof
    out.handbrake = false;
    // Match forward velocity gently without outrunning the ball
    const float car_speed = std::hypot(car.vel.x, car.vel.y);
    if (car_speed > ball_horiz_speed + 120.0f) {
        out.throttle = ClampUnit((ball_horiz_speed - car_speed) / 400.0f);
    }
}

} // namespace rl
