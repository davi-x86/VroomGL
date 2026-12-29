#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace rl::nn {

inline constexpr uint32_t kCanonicalObsDim = 52u;
inline constexpr uint32_t kCanonicalObsDimV2 = 64u;
inline constexpr uint32_t kCanonicalObsDimV3 = 88u;
inline constexpr uint32_t kCanonicalObsDimV4 = 104u;

[[nodiscard]] inline float SanitizeObsValue(float v) noexcept {
    return std::isfinite(v) ? v : 0.0f;
}

[[nodiscard]] inline const CarState* FindClosestOpponent(
    const PhysicsWorld& world,
    const CarState& self) noexcept {
    const CarState* best_active_opp = nullptr;
    float best_active_dist_sq = std::numeric_limits<float>::infinity();
    const CarState* best_demo_opp = nullptr;
    float best_demo_dist_sq = std::numeric_limits<float>::infinity();

    const uint8_t num_cars = world.NumCars();
    for (uint8_t j = 0; j < num_cars; ++j) {
        const CarState& opp = world.GetCar(j);
        if (opp.team == self.team) {
            continue;
        }
        const float d2 = Vec3::DistanceSq(self.pos, opp.pos);
        if (!opp.is_demolished) {
            if (best_active_opp == nullptr || d2 < best_active_dist_sq ||
                (d2 == best_active_dist_sq && opp.id < best_active_opp->id)) {
                best_active_opp = &opp;
                best_active_dist_sq = d2;
            }
        } else {
            if (best_demo_opp == nullptr || d2 < best_demo_dist_sq ||
                (d2 == best_demo_dist_sq && opp.id < best_demo_opp->id)) {
                best_demo_opp = &opp;
                best_demo_dist_sq = d2;
            }
        }
    }

    return (best_active_opp != nullptr) ? best_active_opp : best_demo_opp;
}

// Single source of truth for the 52-float canonical symmetric observation used by
// BOTH live game (BotController / PlayerDataRecorder) and headless training (rl_physics_c).
// Car-local ball & goal vectors are strictly invariant under global R_z(pi) Blue<->Orange mirroring.
inline void BuildCanonicalObs52(
    const PhysicsWorld& world,
    uint8_t car_index,
    float* out_obs_52) noexcept {
    if (out_obs_52 == nullptr || car_index >= world.NumCars()) {
        return;
    }

    const CarState& c = world.GetCar(car_index);
    const BallState& ball = world.GetBall();
    const bool is_orange = (c.team == Team::Orange);

    auto canon_vec = [is_orange](const Vec3& v) noexcept -> Vec3 {
        return is_orange ? Vec3{-v.x, -v.y, v.z} : v;
    };
    auto canon_quat = [is_orange](const Quat& q) noexcept -> Quat {
        return is_orange ? (Quat{0.0f, 0.0f, 1.0f, 0.0f} * q) : q;
    };

    const Vec3 ball_pos_c = canon_vec(ball.pos);
    const Vec3 ball_vel_c = canon_vec(ball.vel);

    const Vec3 car_pos_c = canon_vec(c.pos);
    const Vec3 car_vel_c = canon_vec(c.vel);
    const Quat car_q_c = canon_quat(c.orient);
    const Vec3 car_fwd_c = car_q_c.RotateVec(Vec3::UnitX());
    const Vec3 car_up_c = car_q_c.RotateVec(Vec3::UnitZ());
    const Vec3 local_ang_vel = c.orient.UnrotateVec(c.ang_vel);

    // Car-local vectors (naturally invariant under Blue<->Orange R_z(pi)!)
    const Vec3 opp_goal_world{
        0.0f,
        is_orange ? -cfg::ARENA_EXTENT_Y : cfg::ARENA_EXTENT_Y,
        0.0f
    };
    const Vec3 local_ball = c.orient.UnrotateVec(ball.pos - c.pos);
    const Vec3 local_opp_goal = c.orient.UnrotateVec(opp_goal_world - c.pos);

    constexpr float kInvPi = 1.0f / 3.14159265358979323846f;
    const float ball_yaw = std::atan2(local_ball.y, local_ball.x) * kInvPi;
    const float ball_dist = std::clamp(local_ball.Length() / 6000.0f, 0.0f, 2.0f);
    const float opp_goal_yaw = std::atan2(local_opp_goal.y, local_opp_goal.x) * kInvPi;

    const bool has_flip =
        c.on_ground ||
        (!c.has_double_jumped && !c.has_flipped &&
         (!c.has_jumped || c.air_time_since_jump <= cfg::FLIP_WINDOW_SECONDS));

    constexpr float kObsHeightNorm = 2044.0f; // Locked to preserve bit-exact compatibility with recorded .rldata

    // 1. Ball global + direct car-local aiming scalars (9)
    out_obs_52[0] = ball_pos_c.x / cfg::ARENA_EXTENT_X;
    out_obs_52[1] = ball_pos_c.y / cfg::ARENA_EXTENT_Y;
    out_obs_52[2] = ball_pos_c.z / kObsHeightNorm;
    out_obs_52[3] = ball_vel_c.x / cfg::BALL_MAX_SPEED;
    out_obs_52[4] = ball_vel_c.y / cfg::BALL_MAX_SPEED;
    out_obs_52[5] = ball_vel_c.z / cfg::BALL_MAX_SPEED;
    out_obs_52[6] = ball_yaw;      // [-1, +1]: 0 = dead ahead, + = right, - = left
    out_obs_52[7] = ball_dist;     // scalar distance / 6000
    out_obs_52[8] = opp_goal_yaw;  // [-1, +1]: yaw to opponent goal

    // 2. Self (19)
    out_obs_52[9] = car_pos_c.x / cfg::ARENA_EXTENT_X;
    out_obs_52[10] = car_pos_c.y / cfg::ARENA_EXTENT_Y;
    out_obs_52[11] = car_pos_c.z / kObsHeightNorm;
    out_obs_52[12] = car_vel_c.x / cfg::CAR_MAX_SPEED;
    out_obs_52[13] = car_vel_c.y / cfg::CAR_MAX_SPEED;
    out_obs_52[14] = car_vel_c.z / cfg::CAR_MAX_SPEED;
    out_obs_52[15] = car_fwd_c.x;
    out_obs_52[16] = car_fwd_c.y;
    out_obs_52[17] = car_fwd_c.z;
    out_obs_52[18] = car_up_c.x;
    out_obs_52[19] = car_up_c.y;
    out_obs_52[20] = car_up_c.z;
    out_obs_52[21] = local_ang_vel.x / 5.5f;
    out_obs_52[22] = local_ang_vel.y / 5.5f;
    out_obs_52[23] = local_ang_vel.z / 5.5f;
    out_obs_52[24] = c.boost / cfg::CAR_BOOST_MAX;
    out_obs_52[25] = c.on_ground ? 1.0f : 0.0f;
    out_obs_52[26] = has_flip ? 1.0f : 0.0f;
    out_obs_52[27] = c.is_supersonic ? 1.0f : 0.0f;

    // 3. Car-Local Relative Ball & Opponent Goal (6)
    out_obs_52[28] = local_ball.x / cfg::ARENA_EXTENT_X;
    out_obs_52[29] = local_ball.y / cfg::ARENA_EXTENT_X;
    out_obs_52[30] = local_ball.z / kObsHeightNorm;
    out_obs_52[31] = local_opp_goal.x / cfg::ARENA_EXTENT_Y;
    out_obs_52[32] = local_opp_goal.y / cfg::ARENA_EXTENT_Y;
    out_obs_52[33] = local_opp_goal.z / kObsHeightNorm;

    // 4. Closest Opponent (12)
    const CarState* chosen_opp = FindClosestOpponent(world, c);
    if (chosen_opp != nullptr) {
        const Vec3 opp_pos_c = canon_vec(chosen_opp->pos);
        const Vec3 opp_vel_c = canon_vec(chosen_opp->vel);
        const Vec3 opp_fwd_c = canon_quat(chosen_opp->orient).RotateVec(Vec3::UnitX());
        out_obs_52[34] = opp_pos_c.x / cfg::ARENA_EXTENT_X;
        out_obs_52[35] = opp_pos_c.y / cfg::ARENA_EXTENT_Y;
        out_obs_52[36] = opp_pos_c.z / kObsHeightNorm;
        out_obs_52[37] = opp_vel_c.x / cfg::CAR_MAX_SPEED;
        out_obs_52[38] = opp_vel_c.y / cfg::CAR_MAX_SPEED;
        out_obs_52[39] = opp_vel_c.z / cfg::CAR_MAX_SPEED;
        out_obs_52[40] = opp_fwd_c.x;
        out_obs_52[41] = opp_fwd_c.y;
        out_obs_52[42] = opp_fwd_c.z;
        out_obs_52[43] = chosen_opp->boost / cfg::CAR_BOOST_MAX;
        out_obs_52[44] = chosen_opp->on_ground ? 1.0f : 0.0f;
        out_obs_52[45] = chosen_opp->is_demolished ? 1.0f : 0.0f;
    } else {
        for (int i = 34; i < 46; ++i) {
            out_obs_52[i] = 0.0f;
        }
    }

    // 5. Large Boost Pads (6)
    const auto& pads = world.GetBoostPads();
    static constexpr std::array<uint8_t, 6> kBluePadOrder = {0, 1, 2, 3, 4, 5};
    static constexpr std::array<uint8_t, 6> kOrangePadOrder = {5, 4, 3, 2, 1, 0};
    const auto& pad_order = is_orange ? kOrangePadOrder : kBluePadOrder;
    for (int i = 0; i < 6; ++i) {
        out_obs_52[46 + i] = pads[pad_order[static_cast<size_t>(i)]].is_active ? 1.0f : 0.0f;
    }

    for (uint32_t i = 0; i < kCanonicalObsDim; ++i) {
        out_obs_52[i] = SanitizeObsValue(out_obs_52[i]);
    }
}

// V4 64-float canonical symmetric observation (strictly backwards-compatible with recorded obs_52!):
//   [0..51]  exact BuildCanonicalObs52
//   [52..59] prev_act_8 (throttle, steer, pitch, yaw, roll, jump, boost, handbrake)
//   [60]     is_jumping (0/1)
//   [61]     flip_time_rem (1.0 on ground, remaining fraction in air with flip, else 0.0)
//   [62]     nearest_active_large_pad_yaw ([-1, +1] car-local, invariant under R_z(pi))
//   [63]     nearest_active_large_pad_dist (clamp(dist/6000, 0, 2))
inline void BuildCanonicalObs64(
    const PhysicsWorld& world,
    uint8_t car_index,
    const float* prev_act_8,
    float* out_obs_64) noexcept {
    if (out_obs_64 == nullptr || car_index >= world.NumCars()) {
        return;
    }

    BuildCanonicalObs52(world, car_index, out_obs_64);

    if (prev_act_8 != nullptr) {
        for (int i = 0; i < 8; ++i) {
            out_obs_64[52 + i] = SanitizeObsValue(prev_act_8[i]);
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            out_obs_64[52 + i] = 0.0f;
        }
    }

    const CarState& c = world.GetCar(car_index);
    const bool has_flip =
        c.on_ground ||
        (!c.has_double_jumped && !c.has_flipped &&
         (!c.has_jumped || c.air_time_since_jump <= cfg::FLIP_WINDOW_SECONDS));

    out_obs_64[60] = c.is_jumping ? 1.0f : 0.0f;
    out_obs_64[61] = c.on_ground
        ? 1.0f
        : (has_flip ? std::clamp(1.0f - c.air_time_since_jump / cfg::FLIP_WINDOW_SECONDS, 0.0f, 1.0f) : 0.0f);

    // Nearest active large boost pad in car-local coordinates (100% bit-exact with Python .rldata reconstruction)
    const auto& pads = world.GetBoostPads();
    float best_d2 = std::numeric_limits<float>::infinity();
    Vec3 best_pad_pos = Vec3::Zero();
    bool found_pad = false;
    for (int i = 0; i < 6; ++i) {
        if (!pads[static_cast<size_t>(i)].is_active) {
            continue;
        }
        const float d2 = Vec3::DistanceSq(c.pos, pads[static_cast<size_t>(i)].pos);
        if (d2 < best_d2) {
            best_d2 = d2;
            best_pad_pos = pads[static_cast<size_t>(i)].pos;
            found_pad = true;
        }
    }

    constexpr float kInvPi = 1.0f / 3.14159265358979323846f;
    if (found_pad) {
        const Vec3 local_pad = c.orient.UnrotateVec(best_pad_pos - c.pos);
        out_obs_64[62] = SanitizeObsValue(std::atan2(local_pad.y, local_pad.x) * kInvPi);
        out_obs_64[63] = SanitizeObsValue(std::clamp(local_pad.Length() / 6000.0f, 0.0f, 2.0f));
    } else {
        out_obs_64[62] = 0.0f;
        out_obs_64[63] = 2.0f;
    }
}

// V5 88-float canonical symmetric observation:
//   [0..63]  exact BuildCanonicalObs64
//   [64..81] 3 predicted ball states at +0.5s, +1.0s, +1.5s (steps 59, 119, 179)
//   [82]     first_bounce time / 3.0s clamped [0, 1] (1.0 if none)
//   [83]     goal_crossing_signed (+1 self scores, -1 opp scores, 0 none)
//   [84..86] canonical opp_dv / 600 clamped [-2, 2]
//   [87]     clamp((dist_opp_ball - dist_self_ball) / 4000, -2, 2)
inline void BuildCanonicalObs88(
    const PhysicsWorld& world,
    uint8_t car_index,
    const float* prev_act_8,
    const BallPrediction& prediction,
    const Vec3* opp_prev_vel,
    float* out_obs_88) noexcept {
    if (out_obs_88 == nullptr || car_index >= world.NumCars()) {
        return;
    }

    BuildCanonicalObs64(world, car_index, prev_act_8, out_obs_88);

    const CarState& c = world.GetCar(car_index);
    const bool is_orange = (c.team == Team::Orange);
    auto canon_vec = [is_orange](const Vec3& v) noexcept -> Vec3 {
        return is_orange ? Vec3{-v.x, -v.y, v.z} : v;
    };
    constexpr float kObsHeightNorm = 2044.0f;

    // [64..81] 3 future BallPrediction states (+0.5s, +1.0s, +1.5s)
    static constexpr std::array<int32_t, 3> kPredIndices = {{59, 119, 179}};
    const int32_t valid_count = std::min<int32_t>(prediction.count, cfg::BALL_PREDICTION_STEPS);
    if (valid_count <= 0) {
        const BallState& ball = world.GetBall();
        const Vec3 p_c = canon_vec(ball.pos);
        const Vec3 v_c = canon_vec(ball.vel);
        for (int k = 0; k < 3; ++k) {
            const int base = 64 + k * 6;
            out_obs_88[base + 0] = p_c.x / cfg::ARENA_EXTENT_X;
            out_obs_88[base + 1] = p_c.y / cfg::ARENA_EXTENT_Y;
            out_obs_88[base + 2] = p_c.z / kObsHeightNorm;
            out_obs_88[base + 3] = v_c.x / cfg::BALL_MAX_SPEED;
            out_obs_88[base + 4] = v_c.y / cfg::BALL_MAX_SPEED;
            out_obs_88[base + 5] = v_c.z / cfg::BALL_MAX_SPEED;
        }
    } else {
        for (int k = 0; k < 3; ++k) {
            const int32_t idx = std::min<int32_t>(kPredIndices[static_cast<size_t>(k)], valid_count - 1);
            const BallPredictionPoint& pt = prediction.points[static_cast<size_t>(idx)];
            const Vec3 p_c = canon_vec(pt.pos);
            const Vec3 v_c = canon_vec(pt.vel);
            const int base = 64 + k * 6;
            out_obs_88[base + 0] = p_c.x / cfg::ARENA_EXTENT_X;
            out_obs_88[base + 1] = p_c.y / cfg::ARENA_EXTENT_Y;
            out_obs_88[base + 2] = p_c.z / kObsHeightNorm;
            out_obs_88[base + 3] = v_c.x / cfg::BALL_MAX_SPEED;
            out_obs_88[base + 4] = v_c.y / cfg::BALL_MAX_SPEED;
            out_obs_88[base + 5] = v_c.z / cfg::BALL_MAX_SPEED;
        }
    }

    // [82] first_bounce
    if (valid_count > 0 && prediction.first_bounce_idx >= 0 && prediction.first_bounce_idx < valid_count) {
        const float t_bounce = static_cast<float>(prediction.first_bounce_idx + 1) * cfg::DT;
        out_obs_88[82] = std::clamp(t_bounce / 3.0f, 0.0f, 1.0f);
    } else {
        out_obs_88[82] = 1.0f;
    }

    // [83] goal_crossing_signed
    if (valid_count > 0 && prediction.goal_crossing_idx >= 0 && prediction.goal_crossing_idx < valid_count) {
        out_obs_88[83] = (prediction.goal_crossing_team == static_cast<uint8_t>(c.team)) ? 1.0f : -1.0f;
    } else {
        out_obs_88[83] = 0.0f;
    }

    // [84..86] opp_dv canonical & [87] opp_time_to_ball_diff
    const CarState* chosen_opp = FindClosestOpponent(world, c);
    const bool valid_prev_vel =
        (opp_prev_vel != nullptr) &&
        std::isfinite(opp_prev_vel->x) &&
        std::isfinite(opp_prev_vel->y) &&
        std::isfinite(opp_prev_vel->z);
    if (chosen_opp != nullptr && !chosen_opp->is_demolished && valid_prev_vel) {
        const Vec3 opp_dv_c = canon_vec(chosen_opp->vel - *opp_prev_vel);
        out_obs_88[84] = std::clamp(opp_dv_c.x / 600.0f, -2.0f, 2.0f);
        out_obs_88[85] = std::clamp(opp_dv_c.y / 600.0f, -2.0f, 2.0f);
        out_obs_88[86] = std::clamp(opp_dv_c.z / 600.0f, -2.0f, 2.0f);
    } else {
        out_obs_88[84] = 0.0f;
        out_obs_88[85] = 0.0f;
        out_obs_88[86] = 0.0f;
    }

    if (chosen_opp != nullptr && !chosen_opp->is_demolished) {
        const Vec3& ball_pos = world.GetBall().pos;
        const float dist_self = Vec3::Distance(c.pos, ball_pos);
        const float dist_opp = Vec3::Distance(chosen_opp->pos, ball_pos);
        out_obs_88[87] = std::clamp((dist_opp - dist_self) / 4000.0f, -2.0f, 2.0f);
    } else {
        out_obs_88[87] = 0.0f;
    }

    for (uint32_t i = 64u; i < kCanonicalObsDimV3; ++i) {
        out_obs_88[i] = SanitizeObsValue(out_obs_88[i]);
    }
}

// V6 104-float canonical symmetric observation:
//   [0..87]   exact BuildCanonicalObs88
//   [88..89]  nearest active small boost pad (car-local yaw/pi, clamp(dist/6000, 0, 2))
//   [90..95]  6 large boost pad cooldown timers / 10.0s in canonical team order (0 when active)
//   [96..98]  car-local ball velocity / BALL_MAX_SPEED (clamped [-2, 2])
//   [99]      is_kickoff (1.0 when ball untouched at center with |vel| < 5, else 0.0)
//   [100]     handbrake_val [0, 1]
//   [101]     car_speed_norm (|car.vel| / CAR_MAX_SPEED)
//   [102]     ball_to_own_goal_dist_norm (dist(ball, own_goal) / (2 * ARENA_EXTENT_Y))
//   [103]     opp_has_flip (1.0 if closest active opponent has flip, else 0.0)
inline void BuildCanonicalObs104(
    const PhysicsWorld& world,
    uint8_t car_index,
    const float* prev_act_8,
    const BallPrediction& prediction,
    const Vec3* opp_prev_vel,
    float* out_obs_104) noexcept {
    if (out_obs_104 == nullptr || car_index >= world.NumCars()) {
        return;
    }

    BuildCanonicalObs88(world, car_index, prev_act_8, prediction, opp_prev_vel, out_obs_104);

    const CarState& c = world.GetCar(car_index);
    const BallState& ball = world.GetBall();
    const bool is_orange = (c.team == Team::Orange);
    const auto& pads = world.GetBoostPads();

    // [88..89] Nearest active SMALL boost pad in car-local coords
    float best_sm_d2 = std::numeric_limits<float>::infinity();
    Vec3 best_sm_pos = Vec3::Zero();
    bool found_sm = false;
    for (size_t i = 0; i < pads.size(); ++i) {
        if (pads[i].is_large || !pads[i].is_active) {
            continue;
        }
        const float d2 = Vec3::DistanceSq(c.pos, pads[i].pos);
        if (d2 < best_sm_d2) {
            best_sm_d2 = d2;
            best_sm_pos = pads[i].pos;
            found_sm = true;
        }
    }
    constexpr float kInvPi = 1.0f / 3.14159265358979323846f;
    if (found_sm) {
        const Vec3 local_sm = c.orient.UnrotateVec(best_sm_pos - c.pos);
        out_obs_104[88] = std::atan2(local_sm.y, local_sm.x) * kInvPi;
        out_obs_104[89] = std::clamp(local_sm.Length() / 6000.0f, 0.0f, 2.0f);
    } else {
        out_obs_104[88] = 0.0f;
        out_obs_104[89] = 2.0f;
    }

    // [90..95] 6 large boost pad cooldown timers in canonical team order
    static constexpr std::array<uint8_t, 6> kBluePadOrder = {0, 1, 2, 3, 4, 5};
    static constexpr std::array<uint8_t, 6> kOrangePadOrder = {5, 4, 3, 2, 1, 0};
    const auto& pad_order = is_orange ? kOrangePadOrder : kBluePadOrder;
    for (int i = 0; i < 6; ++i) {
        const auto& pad = pads[pad_order[static_cast<size_t>(i)]];
        out_obs_104[90 + i] = pad.is_active ? 0.0f : std::clamp(pad.cooldown_timer / 10.0f, 0.0f, 1.0f);
    }

    // [96..98] Car-local ball velocity
    const Vec3 local_ball_vel = c.orient.UnrotateVec(ball.vel);
    out_obs_104[96] = std::clamp(local_ball_vel.x / cfg::BALL_MAX_SPEED, -2.0f, 2.0f);
    out_obs_104[97] = std::clamp(local_ball_vel.y / cfg::BALL_MAX_SPEED, -2.0f, 2.0f);
    out_obs_104[98] = std::clamp(local_ball_vel.z / cfg::BALL_MAX_SPEED, -2.0f, 2.0f);

    // [99] is_kickoff
    const bool is_ko = !ball.has_been_touched &&
                       (ball.pos.x * ball.pos.x + ball.pos.y * ball.pos.y < 2500.0f) &&
                       (ball.vel.LengthSq() < 25.0f);
    out_obs_104[99] = is_ko ? 1.0f : 0.0f;

    // [100] handbrake_val
    out_obs_104[100] = std::clamp(c.handbrake_val, 0.0f, 1.0f);

    // [101] car_speed_norm
    out_obs_104[101] = std::clamp(c.vel.Length() / cfg::CAR_MAX_SPEED, 0.0f, 1.5f);

    // [102] ball_to_own_goal_dist_norm
    const Vec3 own_goal_world{
        0.0f,
        is_orange ? cfg::ARENA_EXTENT_Y : -cfg::ARENA_EXTENT_Y,
        0.0f
    };
    out_obs_104[102] = std::clamp(
        Vec3::Distance(ball.pos, own_goal_world) / (2.0f * cfg::ARENA_EXTENT_Y), 0.0f, 1.5f);

    // [103] opp_has_flip
    const CarState* chosen_opp = FindClosestOpponent(world, c);
    if (chosen_opp != nullptr && !chosen_opp->is_demolished) {
        const bool opp_flip =
            chosen_opp->on_ground ||
            (!chosen_opp->has_double_jumped && !chosen_opp->has_flipped &&
             (!chosen_opp->has_jumped || chosen_opp->air_time_since_jump <= cfg::FLIP_WINDOW_SECONDS));
        out_obs_104[103] = opp_flip ? 1.0f : 0.0f;
    } else {
        out_obs_104[103] = 0.0f;
    }

    for (uint32_t i = 88u; i < kCanonicalObsDimV4; ++i) {
        out_obs_104[i] = SanitizeObsValue(out_obs_104[i]);
    }
}

} // namespace rl::nn
