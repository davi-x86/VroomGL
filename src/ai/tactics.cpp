#include "ai/tactics.hpp"

#include "ai/pid_controllers.hpp"
#include "core/constants.hpp"
#include "physics/ball_physics.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace rl {

namespace {

[[nodiscard]] inline Team OppositeTeam(Team t) noexcept {
    return (t == Team::Blue) ? Team::Orange : Team::Blue;
}

[[nodiscard]] inline float ComputeCommitCost(const CarState& car,
                                             const Vec3& ball_pos,
                                             const Vec3& own_goal,
                                             bool is_kickoff = false,
                                             uint8_t car_index = 0) noexcept {
    if (is_kickoff) {
        // Stable kickoff distance + slight angle tie-breaker (immune to jump/boost jitter)
        const float dist = Vec3::Distance(car.pos, ball_pos);
        const Vec3 to_ball = (ball_pos - car.pos).NormalizedSafe(Vec3::UnitX());
        const float align_dot = car.orient.ToMat3().Forward().Dot(to_ball);
        return dist + (1.0f - align_dot) * 180.0f + static_cast<float>(car_index) * 0.5f;
    }
    const float dist = Vec3::Distance(car.pos, ball_pos);
    const Vec3 to_ball = (ball_pos - car.pos).NormalizedSafe(Vec3::UnitX());
    const Vec3 car_fwd = car.orient.ToMat3().Forward();
    const float align_dot = car_fwd.Dot(to_ball);
    const float align_penalty = (1.0f - align_dot) * 480.0f;

    // Strongly penalize cars on the wrong side of the ball (ahead of ball toward opponent net),
    // trapped facing away in opponent's back corner, or stuck inside own goal box behind the posts.
    const float own_to_ball_y = ball_pos.y - own_goal.y;
    const float own_to_car_y = car.pos.y - own_goal.y;
    const bool wrong_side = std::fabs(own_to_car_y) > std::fabs(own_to_ball_y) + 250.0f;
    const bool trapped_corner = (std::fabs(own_to_car_y) > 9500.0f) && (align_dot < 0.20f);
    const bool inside_own_net = (std::fabs(car.pos.y) > cfg::ARENA_EXTENT_Y + 15.0f) &&
                                (car.pos.y * own_goal.y > 0.0f) && (dist > 450.0f);
    const bool stalled_no_boost = (car.boost < 5.0f) && (align_dot < 0.35f) && (car.vel.Length() < 900.0f);
    const float wrong_side_penalty = (wrong_side || trapped_corner)
        ? 2400.0f
        : ((inside_own_net ? 1600.0f : 0.0f) + (stalled_no_boost ? 1100.0f : 0.0f));

    return dist + align_penalty + wrong_side_penalty - car.boost * 2.5f;
}

[[nodiscard]] inline bool IsKickoffBall(const BallState& ball) noexcept {
    return !ball.has_been_touched &&
           (ball.pos.x * ball.pos.x + ball.pos.y * ball.pos.y < 2500.0f) &&
           (ball.vel.LengthSq() < 25.0f);
}

[[nodiscard]] inline Vec3 ClampToArenaInterior(const Vec3& p, float margin = 220.0f) noexcept {
    return Vec3{
        std::clamp(p.x, -cfg::ARENA_EXTENT_X + margin, cfg::ARENA_EXTENT_X - margin),
        std::clamp(p.y, -cfg::ARENA_EXTENT_Y + margin, cfg::ARENA_EXTENT_Y - margin),
        std::clamp(p.z, cfg::CAR_RESTING_Z, cfg::ARENA_HEIGHT_Z - 120.0f)
    };
}

[[nodiscard]] inline bool IsGoalSide(const CarState& c,
                                     const Vec3& ball_pos,
                                     const Vec3& own_goal,
                                     float own_sign) noexcept {
    const bool y_ok = ((c.pos.y - ball_pos.y) * own_sign >= -80.0f);
    const bool d_ok = Vec3::Distance(c.pos, own_goal) <= Vec3::Distance(ball_pos, own_goal) + 80.0f;
    return y_ok || d_ok;
}

[[nodiscard]] bool IsClosestGoalSideTeammate(uint8_t car_index,
                                             const PhysicsWorld& world,
                                             const Vec3& ball_pos,
                                             const Vec3& own_goal) noexcept {
    const CarState& self = world.GetCar(car_index);
    const float own_sign = (own_goal.y < 0.0f) ? -1.0f : 1.0f;

    uint8_t best_goalside_idx = car_index;
    float best_goalside_score = 1e9f;
    bool any_goalside = false;

    uint8_t best_any_idx = car_index;
    float best_any_score = 1e9f;

    const uint8_t n = world.NumCars();
    for (uint8_t i = 0; i < n; ++i) {
        const CarState& c = world.GetCar(i);
        if (c.team != self.team || c.is_demolished) {
            continue;
        }
        const float d = Vec3::Distance(c.pos, ball_pos);
        const Vec3 to_ball = (ball_pos - c.pos).NormalizedSafe(Vec3::UnitX());
        const float align = c.orient.ToMat3().Forward().Dot(to_ball);
        const float score = d + (1.0f - align) * 260.0f;
        if (score < best_any_score) {
            best_any_score = score;
            best_any_idx = i;
        }
        if (IsGoalSide(c, ball_pos, own_goal, own_sign)) {
            any_goalside = true;
            if (score < best_goalside_score) {
                best_goalside_score = score;
                best_goalside_idx = i;
            }
        }
    }

    return any_goalside ? (best_goalside_idx == car_index) : (best_any_idx == car_index);
}

[[nodiscard]] bool TryFindKeeperDemoTarget(const CarState& car,
                                           const PhysicsWorld& world,
                                           const Vec3& opp_goal,
                                           Vec3& out_demo_pos) noexcept {
    if (car.boost < 15.0f && !car.is_supersonic) {
        return false;
    }
    const Vec3 car_fwd = car.orient.ToMat3().Forward();
    float best_dist = 1400.0f;
    bool found = false;

    const uint8_t n = world.NumCars();
    for (uint8_t i = 0; i < n; ++i) {
        const CarState& opp = world.GetCar(i);
        if (opp.team == car.team || opp.is_demolished) {
            continue;
        }
        if (Vec3::Distance(opp.pos, opp_goal) > 2200.0f ||
            std::fabs(opp.pos.y) > cfg::ARENA_EXTENT_Y - 120.0f ||
            opp.pos.z > 220.0f) {
            continue;
        }
        const Vec3 to_opp = opp.pos - car.pos;
        const float d = to_opp.Length();
        if (d < 80.0f || d >= best_dist) {
            continue;
        }
        const float align = car_fwd.Dot(to_opp / d);
        if (align > 0.65f) {
            best_dist = d;
            out_demo_pos = ClampToArenaInterior(opp.pos + opp.vel * 0.10f, 180.0f);
            out_demo_pos.z = cfg::CAR_RESTING_Z;
            found = true;
        }
    }
    return found;
}

} // namespace

Vec3 GetGoalPos(Team team) noexcept {
    return (team == Team::Blue)
        ? Vec3{0.0f, -cfg::ARENA_EXTENT_Y, 220.0f}
        : Vec3{0.0f, cfg::ARENA_EXTENT_Y, 220.0f};
}

TacticalRole AssignTeamRole(
    uint8_t car_index,
    const PhysicsWorld& world,
    const MatchState& match,
    const BallPrediction& prediction) noexcept {
    const uint8_t n = world.NumCars();
    if (car_index >= n) {
        return TacticalRole::BackpostDefender;
    }

    const CarState& self = world.GetCar(car_index);
    if (self.has_spikes) {
        return TacticalRole::SpikesCarrier;
    }

    const BallState& ball = world.GetBall();
    const Vec3 own_goal = GetGoalPos(self.team);
    const Vec3 opp_goal = GetGoalPos(OppositeTeam(self.team));
    const Vec3 eval_ball = (prediction.count > 12) ? prediction.points[12].pos : ball.pos;

    // Collect teammates sorted by commit cost (fixed stack arrays, zero allocations)
    struct Candidate {
        uint8_t idx = 0;
        float cost = 1e9f;
    };
    std::array<Candidate, cfg::MAX_CARS> mates{};
    uint8_t mate_count = 0;

    const bool is_kickoff = IsKickoffBall(ball);
    for (uint8_t i = 0; i < n; ++i) {
        const CarState& c = world.GetCar(i);
        if (c.team == self.team && !c.is_demolished) {
            mates[mate_count++] = Candidate{
                i, ComputeCommitCost(c, is_kickoff ? ball.pos : eval_ball, own_goal, is_kickoff, i)};
        }
    }

    if (mate_count == 0) {
        return TacticalRole::BackpostDefender;
    }

    // Insertion sort (<= 3 elements)
    for (uint8_t i = 1; i < mate_count; ++i) {
        const Candidate key = mates[i];
        int j = static_cast<int>(i) - 1;
        while (j >= 0 && mates[static_cast<size_t>(j)].cost > key.cost) {
            mates[static_cast<size_t>(j + 1)] = mates[static_cast<size_t>(j)];
            --j;
        }
        mates[static_cast<size_t>(j + 1)] = key;
    }

    uint8_t rank = 0;
    for (uint8_t i = 0; i < mate_count; ++i) {
        if (mates[i].idx == car_index) {
            rank = i;
            break;
        }
    }

    // Heatseeker mode specialization (once ball is active / homing)
    if (match.heatseeker.active &&
        (ball.has_been_touched || match.heatseeker.touch_count > 0 ||
         match.heatseeker.current_target_speed > 0.0f)) {
        if (match.heatseeker.target_team == self.team) {
            // Incoming curving shot toward OUR net
            return (rank == 0) ? TacticalRole::HeatseekerSave : TacticalRole::BackpostDefender;
        }
        // Ball curving toward opponent net
        if (mate_count == 1) {
            if (match.heatseeker.current_target_speed < 2700.0f &&
                Vec3::Distance(self.pos, ball.pos) < 1400.0f) {
                return TacticalRole::HeatseekerRedirect;
            }
            return TacticalRole::HeatseekerSave;
        }
        return (rank == 0) ? TacticalRole::HeatseekerRedirect : TacticalRole::HeatseekerSave;
    }

    // 1v1 Shadow Defense vs Attack
    if (mate_count == 1) {
        if (IsKickoffBall(ball)) {
            return TacticalRole::OnBallAttacker;
        }
        // Find closest opponent to ball & how close they are to possessing it
        float best_opp_cost = 1e9f;
        float closest_opp_ball_dist = 1e9f;
        for (uint8_t i = 0; i < n; ++i) {
            const CarState& c = world.GetCar(i);
            if (c.team != self.team && !c.is_demolished) {
                const float oc = ComputeCommitCost(c, eval_ball, opp_goal);
                if (oc < best_opp_cost) best_opp_cost = oc;
                const float d_ob = Vec3::Distance(c.pos, ball.pos);
                if (d_ob < closest_opp_ball_dist) closest_opp_ball_dist = d_ob;
            }
        }
        const float self_cost = mates[0].cost;
        const float dist_ball_own = Vec3::Distance(ball.pos, own_goal);
        const float dist_self_own = Vec3::Distance(self.pos, own_goal);

        // Shadow only on tight central opponent possession outside our goal box
        if (closest_opp_ball_dist < 220.0f &&
            std::fabs(ball.pos.x) < 1600.0f &&
            best_opp_cost + 650.0f < self_cost &&
            dist_ball_own > 2000.0f &&
            dist_self_own > 900.0f) {
            return TacticalRole::ShadowDefender;
        }
        return TacticalRole::OnBallAttacker;
    }

    // 2v2 and 3v3 rotation
    if (rank == 0) {
        return TacticalRole::OnBallAttacker;
    }
    if (mate_count == 2) {
        // In 2v2, 2nd man shadows/supports unless ball is deep in our half
        const float own_sign = (own_goal.y < 0.0f) ? -1.0f : 1.0f;
        const bool urgent_defense = (ball.pos.y * own_sign > 1800.0f);
        return urgent_defense ? TacticalRole::BackpostDefender : TacticalRole::SecondManSupport;
    }
    // 3v3
    if (rank == 1) {
        return TacticalRole::SecondManSupport;
    }
    return TacticalRole::BackpostDefender;
}

bool SelectBoostPadAlongRoute(
    const CarState& car,
    const Vec3& route_target,
    TacticalRole role,
    const PhysicsWorld& world,
    const DifficultyProfile& profile,
    Vec3& out_pad_pos) noexcept {
    if (car.boost >= 65.0f) {
        return false;
    }

    const Vec3 route_vec = route_target - car.pos;
    const float route_len = std::hypot(route_vec.x, route_vec.y);
    if (route_len < 380.0f) {
        return false;
    }
    const Vec3 route_dir{route_vec.x / route_len, route_vec.y / route_len, 0.0f};

    const auto& pads = world.GetBoostPads();
    float best_score = 1e9f;
    bool found = false;

    const bool urgent_role = (role == TacticalRole::OnBallAttacker ||
                              role == TacticalRole::HeatseekerSave);

    for (size_t i = 0; i < pads.size(); ++i) {
        const BoostPadState& pad = pads[i];
        if (!pad.is_active) {
            continue;
        }
        const Vec3 to_pad = pad.pos - car.pos;
        const float dist_to_pad = std::hypot(to_pad.x, to_pad.y);
        if (dist_to_pad > route_len + 700.0f || dist_to_pad < 80.0f) {
            continue;
        }

        const float proj = to_pad.x * route_dir.x + to_pad.y * route_dir.y;
        if (proj < 0.0f) {
            continue; // behind us relative to destination
        }

        const float perp = std::fabs(to_pad.x * (-route_dir.y) + to_pad.y * route_dir.x);
        const float effective_greed = (car.boost < 32.0f)
            ? std::max(profile.boost_greed, 0.72f)
            : ((car.boost < 55.0f) ? std::max(profile.boost_greed, 0.48f) : profile.boost_greed);
        const float max_perp = pad.is_large
            ? ((car.boost < 22.0f)
                ? 920.0f
                : ((role == TacticalRole::SecondManSupport && car.boost < 40.0f)
                    ? 620.0f
                    : (260.0f + 700.0f * effective_greed)))
            : 380.0f;
        if (perp > max_perp) {
            continue;
        }

        if (pad.is_large) {
            const bool on_route_large =
                (perp < ((profile.boost_conservation >= 0.70f) ? 460.0f : 340.0f) && car.boost < 72.0f);
            const bool starving = (car.boost < 28.0f);
            if (!on_route_large && !starving) {
                if (urgent_role && profile.boost_greed < 0.5f && car.boost > 28.0f) {
                    continue;
                }
                if (role == TacticalRole::BackpostDefender && car.boost > 35.0f && profile.boost_greed < 0.4f) {
                    continue;
                }
            }
        }

        float score = perp * 2.0f + dist_to_pad * 0.35f;
        if (pad.is_large) {
            const float large_bonus = (car.boost < 24.0f)
                ? 480.0f
                : ((perp < 220.0f && car.boost < 55.0f) ? 240.0f : 80.0f);
            score -= large_bonus + 240.0f * profile.boost_greed;
        } else {
            score -= (car.boost < 45.0f) ? 185.0f : 120.0f;
        }

        if (score < best_score) {
            best_score = score;
            out_pad_pos = pad.pos;
            found = true;
        }
    }

    return found;
}

bool ShouldActivateRumbleItem(
    uint8_t car_index,
    const CarState& car,
    const BallState& ball,
    const PhysicsWorld& world,
    const MatchState& match,
    const DifficultyProfile* profile,
    const BallPrediction* prediction) noexcept {
    if (car_index >= cfg::MAX_CARS || car.is_demolished) {
        return false;
    }
    const RumbleCarSlot& slot = match.rumble.slots[car_index];
    if (slot.held_item == RumbleItem::None || slot.item_active) {
        return false;
    }

    const DifficultyProfile& prof = (profile != nullptr)
        ? *profile
        : GetDifficultyProfile(BotDifficulty::SSL);
    const float iq = prof.rumble_item_iq;

    const Vec3 own_goal = GetGoalPos(car.team);
    const Vec3 opp_goal = GetGoalPos(OppositeTeam(car.team));
    const Vec3 car_fwd = car.orient.ToMat3().Forward();
    const Vec3 car_to_ball = ball.pos - car.pos;
    const float dist_ball = car_to_ball.Length();
    const Vec3 dir_car_ball = car_to_ball.NormalizedSafe(car_fwd);
    const Vec3 dir_ball_opp = (opp_goal - ball.pos).NormalizedSafe(Vec3::UnitY());
    const float own_sign = (own_goal.y < 0.0f) ? -1.0f : 1.0f;
    const float dist_own = Vec3::Distance(ball.pos, own_goal);
    const float dist_opp = Vec3::Distance(ball.pos, opp_goal);

    // Inspect opponents (closest to car & closest to opponent goal as goalie)
    float closest_opp_dist = 1e9f;
    float closest_opp_to_ball = 1e9f;
    float closest_opp_to_own_goal = 1e9f;
    float opp_goalie_dist = 1e9f;
    Vec3 opp_goalie_pos{};
    for (uint8_t i = 0; i < world.NumCars(); ++i) {
        const CarState& other = world.GetCar(i);
        if (other.team != car.team && !other.is_demolished) {
            const float d = Vec3::Distance(car.pos, other.pos);
            if (d < closest_opp_dist) {
                closest_opp_dist = d;
                closest_opp_to_ball = Vec3::Distance(other.pos, ball.pos);
                closest_opp_to_own_goal = Vec3::Distance(other.pos, own_goal);
            }
            const float d_goal = Vec3::Distance(other.pos, opp_goal);
            if (d_goal < opp_goalie_dist) {
                opp_goalie_dist = d_goal;
                opp_goalie_pos = other.pos;
            }
        }
    }

    const bool opp_has_spikes =
        (ball.spiked_by_car_id >= 0) &&
        (static_cast<uint8_t>(ball.spiked_by_car_id) < world.NumCars()) &&
        (world.GetCar(static_cast<uint8_t>(ball.spiked_by_car_id)).team != car.team);
    const bool opp_spikes_near_own = opp_has_spikes && (dist_own < 2600.0f);

    const bool moving_toward_own = (ball.vel.y * own_sign) > 180.0f;
    const bool on_target_x =
        std::fabs(ball.pos.x + ball.vel.x * 0.4f) < cfg::GOAL_HALF_WIDTH * 1.45f;
    const bool pred_own_threat =
        (prediction != nullptr) &&
        (prediction->goal_crossing_idx >= 0) &&
        (prediction->goal_crossing_idx < std::min<int32_t>(prof.prediction_horizon_steps, 240)) &&
        (prediction->goal_crossing_team != static_cast<uint8_t>(car.team));
    const bool own_goal_threat =
        pred_own_threat || (dist_own < 1850.0f && moving_toward_own && on_target_x);

    const bool pred_own_scoring =
        (prediction != nullptr) &&
        (prediction->goal_crossing_idx >= 0) &&
        (prediction->goal_crossing_idx < 192) &&
        (prediction->goal_crossing_team == static_cast<uint8_t>(car.team));
    const bool own_team_shooting_in =
        pred_own_scoring ||
        (dist_opp < 1900.0f && (ball.vel.Dot(dir_ball_opp) > 450.0f) &&
         std::fabs(ball.pos.x + ball.vel.x * 0.35f) < cfg::GOAL_HALF_WIDTH * 1.35f);

    switch (slot.held_item) {
    case RumbleItem::Freeze: {
        if (ball.is_frozen) {
            return false;
        }
        if (iq < 0.35f) {
            return (dist_ball < 1400.0f && (ball.pos.y * own_sign > 0.0f));
        }
        if (iq < 0.75f) {
            return (dist_own < 2150.0f && moving_toward_own && on_target_x);
        }
        // High IQ: never freeze own team's incoming shot; freeze threats & opponent spikes
        if (own_team_shooting_in) {
            return false;
        }
        return own_goal_threat || opp_spikes_near_own;
    }

    case RumbleItem::Plunger: {
        // Plunger pulls ball TOWARD car.pos within 2500 uu
        if (dist_ball >= 2450.0f) {
            return false;
        }
        if (iq < 0.35f) {
            return (dist_ball < 1800.0f);
        }
        const Vec3 pull_dir = (car.pos - ball.pos).NormalizedSafe(car_fwd);
        if (iq < 0.75f) {
            const bool off_goal_pull = (dist_opp < 3400.0f && pull_dir.Dot(dir_ball_opp) > 0.25f);
            const bool def_pull = (dist_own < 1650.0f && pull_dir.Dot((ball.pos - own_goal).NormalizedSafe()) > 0.20f);
            return (dist_ball < 1650.0f && (off_goal_pull || def_pull));
        }
        // High IQ: pull toward open corner of opp_goal or pull away from threatened own goal
        Vec3 aim_goal = opp_goal;
        if (opp_goalie_dist < 2000.0f) {
            aim_goal.x = (opp_goalie_pos.x >= 0.0f) ? -540.0f : 540.0f;
            aim_goal.z = 420.0f;
        }
        const Vec3 dir_to_corner = (aim_goal - ball.pos).NormalizedSafe(dir_ball_opp);
        const bool unsaveable_pull =
            (dist_ball < 1700.0f) && (dist_ball > 160.0f) &&
            (dist_opp < 3500.0f) &&
            (pull_dir.Dot(dir_to_corner) > 0.42f);
        const bool emergency_def_pull =
            (own_goal_threat || dist_own < 1750.0f) &&
            (pull_dir.Dot((ball.pos - own_goal).NormalizedSafe()) > 0.30f);
        return unsaveable_pull || emergency_def_pull;
    }

    case RumbleItem::Haymaker: {
        // Haymaker punches ball ALONG (ball.pos - car.pos) within 1100 uu
        if (dist_ball >= 1080.0f) {
            return false;
        }
        if (iq < 0.35f) {
            return (dist_ball < 1000.0f);
        }
        if (iq < 0.75f) {
            const bool good_shot = (dir_car_ball.Dot(dir_ball_opp) > 0.40f);
            const bool urgent_clear = (dist_own < 1750.0f) &&
                                      (dir_car_ball.Dot((ball.pos - own_goal).NormalizedSafe()) > 0.30f);
            return (dist_ball < 980.0f && (good_shot || urgent_clear));
        }
        Vec3 aim_goal = opp_goal;
        if (opp_goalie_dist < 2000.0f) {
            aim_goal.x = (opp_goalie_pos.x >= 0.0f) ? -560.0f : 560.0f;
            aim_goal.z = 380.0f;
        }
        const Vec3 dir_to_corner = (aim_goal - ball.pos).NormalizedSafe(dir_ball_opp);
        const bool good_shot =
            (dist_opp < 4300.0f) && (dir_car_ball.Dot(dir_to_corner) > 0.48f);
        const bool urgent_clear =
            (own_goal_threat || dist_own < 1850.0f) &&
            (dir_car_ball.Dot((ball.pos - own_goal).NormalizedSafe()) > 0.35f);
        return (dist_ball < 1050.0f) && (good_shot || urgent_clear || opp_spikes_near_own);
    }

    case RumbleItem::Spikes: {
        if (ball.is_frozen || ball.spiked_by_car_id >= 0) {
            return false;
        }
        if (iq < 0.35f) {
            return (dist_ball < 650.0f);
        }
        if (iq < 0.75f) {
            return (dist_ball < 340.0f);
        }
        return (dist_ball < 260.0f && dir_car_ball.Dot(car_fwd) > 0.15f);
    }

    case RumbleItem::GrapplingHook: {
        if (dist_ball >= 3450.0f || dist_ball <= 320.0f) {
            return false;
        }
        if (iq < 0.35f) {
            return (dist_ball < 2400.0f);
        }
        const bool good_angle = (dir_car_ball.Dot(dir_ball_opp) > 0.25f) || (dist_own < 2200.0f);
        if (iq < 0.75f) {
            return (dist_ball < 2400.0f && good_angle);
        }
        const bool follow_up = (dist_opp < 3600.0f) && (dir_car_ball.Dot(dir_ball_opp) > 0.35f);
        const bool emergency_save = (own_goal_threat || dist_own < 2300.0f) &&
                                    (Vec3::Distance(car.pos, own_goal) > dist_own - 200.0f);
        return follow_up || emergency_save;
    }

    case RumbleItem::Magnetizer: {
        if (dist_ball >= 1080.0f || ball.is_frozen) {
            return false;
        }
        if (iq < 0.35f) {
            return (dist_ball < 1050.0f);
        }
        if (iq < 0.75f) {
            return (dist_ball < 1050.0f && car.vel.Dot(dir_ball_opp) > 350.0f);
        }
        return (dist_ball < 1000.0f &&
                (car.vel.Dot(dir_ball_opp) > 260.0f || car.pos.y * (-own_sign) > -400.0f));
    }

    case RumbleItem::Boot: {
        if (closest_opp_dist >= 3450.0f) {
            return false;
        }
        if (iq < 0.35f) {
            return (closest_opp_dist < 2200.0f);
        }
        if (iq < 0.75f) {
            return (closest_opp_dist < 1800.0f &&
                    (closest_opp_to_ball < 1000.0f || closest_opp_to_own_goal < 1800.0f));
        }
        const bool goalie_in_way =
            (opp_goalie_dist < 1600.0f) &&
            (Vec3::Distance(car.pos, opp_goalie_pos) < 3400.0f) &&
            (dist_opp < 3600.0f);
        return goalie_in_way ||
               (closest_opp_to_own_goal < 2100.0f && closest_opp_to_ball < 1100.0f) ||
               opp_spikes_near_own;
    }

    case RumbleItem::Disruptor: {
        if (closest_opp_dist >= 3450.0f) {
            return false;
        }
        if (iq < 0.35f) {
            return (closest_opp_dist < 2800.0f);
        }
        if (iq < 0.75f) {
            return (closest_opp_dist < 2600.0f && closest_opp_to_ball < 1400.0f);
        }
        const bool goalie_threat =
            (opp_goalie_dist < 1700.0f) &&
            (Vec3::Distance(car.pos, opp_goalie_pos) < 3400.0f) &&
            (dist_opp < 3400.0f);
        const bool striker_breakaway = (closest_opp_to_ball < 900.0f && dist_own < 3600.0f);
        return goalie_threat || striker_breakaway;
    }

    case RumbleItem::Swapper: {
        if (closest_opp_dist >= 3450.0f) {
            return false;
        }
        if (iq < 0.35f) {
            return (dist_ball > 2200.0f);
        }
        if (iq < 0.75f) {
            return (closest_opp_dist < 3200.0f && dist_ball > 2200.0f && closest_opp_to_ball < 1000.0f);
        }
        const bool pull_goalie =
            own_team_shooting_in &&
            (opp_goalie_dist < 1500.0f) &&
            (Vec3::Distance(car.pos, opp_goalie_pos) < 3400.0f);
        const bool rescue_back =
            (own_goal_threat || dist_own < 2200.0f) &&
            (Vec3::Distance(car.pos, own_goal) > 2800.0f) &&
            (closest_opp_to_ball < 1200.0f);
        return pull_goalie || rescue_back;
    }

    case RumbleItem::PowerHitter: {
        if (iq < 0.35f) {
            return (dist_ball < 3000.0f);
        }
        if (iq < 0.75f) {
            return (dist_ball < 2400.0f);
        }
        return (dist_ball < 1800.0f) || (closest_opp_dist < 900.0f && dist_ball < 2600.0f);
    }

    case RumbleItem::None:
    default:
        return false;
    }
}

TacticalDecision PlanTactics(
    uint8_t car_index,
    const CarState& car,
    const BallState& delayed_ball,
    const PhysicsWorld& world,
    const MatchState& match,
    const BallPrediction& prediction,
    const DifficultyProfile& profile) noexcept {
    TacticalDecision dec{};

    const BallState& live_ball = world.GetBall();
    const float R_eff = EffectiveBallRadius(live_ball);
    const Vec3 own_goal = GetGoalPos(car.team);
    const Vec3 opp_goal = GetGoalPos(OppositeTeam(car.team));
    const float own_sign = (own_goal.y < 0.0f) ? -1.0f : 1.0f;

    // Check Rumble item activation using live world/match state + difficulty IQ + prediction
    if (car_index < cfg::MAX_CARS &&
        match.rumble.slots[car_index].held_item != RumbleItem::None) {
        dec.use_rumble_item = ShouldActivateRumbleItem(
            car_index, car, live_ball, world, match, &profile, &prediction);
    }

    dec.role = AssignTeamRole(car_index, world, match, prediction);

    // Kickoff special handling (pad alignment, lowered speedflip threshold, 2nd/3rd man roles)
    if (IsKickoffBall(live_ball)) {
        dec.is_kickoff = true;
        if (dec.role == TacticalRole::OnBallAttacker) {
            const Vec3 dir = (opp_goal - live_ball.pos).NormalizedSafe(Vec3{0.0f, -own_sign, 0.0f});
            Vec3 ball_target = live_ball.pos - dir * (R_eff * 0.6f);
            ball_target.z = cfg::CAR_RESTING_Z;

            dec.target_pos = ball_target;
            dec.target_speed = cfg::CAR_MAX_SPEED;
            dec.allow_boost = true;

            // Align diagonal & straight/back kickoffs through kickoff boost pad en route to ball
            bool has_kickoff_pad = false;
            float pad_clear_dist = 220.0f;
            Vec3 kickoff_pad{};
            if (std::fabs(car.pos.x) > 1200.0f && std::fabs(car.pos.y) > 2200.0f) {
                kickoff_pad = Vec3{std::copysign(1788.0f, car.pos.x), own_sign * 2300.0f, cfg::CAR_RESTING_Z};
                has_kickoff_pad = true;
            } else if (std::fabs(car.pos.x) < 500.0f && (car.pos.y * own_sign) > 2900.0f) {
                kickoff_pad = Vec3{0.0f, own_sign * 2816.0f, cfg::CAR_RESTING_Z};
                has_kickoff_pad = true;
                pad_clear_dist = 420.0f;
            }
            const bool pad_ahead = has_kickoff_pad &&
                ((car.pos.y * own_sign) > (kickoff_pad.y * own_sign) + 120.0f) &&
                (Vec3::Distance(car.pos, kickoff_pad) > pad_clear_dist);
            if (pad_ahead) {
                dec.target_pos = kickoff_pad;
            }

            // Single speedflip per kickoff when past kickoff pad and BOTH nose AND velocity
            // are cleanly lined up on ball target (prevents back-spawn diagonal whiff!),
            // plus close contact frontflip to win 50/50 kickoffs cleanly.
            const float dist_ball = Vec3::Distance(car.pos, live_ball.pos);
            const float ball_steer_err = std::fabs(ComputeSignedSteerAngle(car, ball_target));
            const Vec3 to_ball_xy = Vec3{
                ball_target.x - car.pos.x,
                ball_target.y - car.pos.y,
                0.0f
            }.NormalizedSafe(Vec3{0.0f, -own_sign, 0.0f});
            const Vec3 vel_xy = Vec3{car.vel.x, car.vel.y, 0.0f}.NormalizedSafe(to_ball_xy);
            const float vel_align = vel_xy.Dot(to_ball_xy);
            if (profile.allow_speedflip && car.on_ground && !car.has_flipped &&
                car.boost >= 12.0f && !pad_ahead &&
                car.vel.Length() >= 620.0f && car.vel.Length() < 2050.0f &&
                dist_ball > 1350.0f &&
                ball_steer_err < 0.10f &&
                vel_align > 0.992f) {
                dec.target_pos = ball_target;
                dec.want_speedflip = true;
            } else if (profile.allow_flip && profile.tier >= BotDifficulty::Platinum &&
                       car.on_ground && !car.has_flipped &&
                       dist_ball < 340.0f &&
                       ball_steer_err < 0.22f) {
                dec.target_pos = ball_target;
                dec.want_frontflip = true;
            }
            return dec;
        }

        if (dec.role == TacticalRole::SecondManSupport) {
            // 2nd man cheats up toward midfield without colliding with attacker's kickoff pad
            const float cheat_x = (std::fabs(car.pos.x) > 150.0f)
                ? std::clamp(car.pos.x * 0.45f, -500.0f, 500.0f)
                : ((car.pos.x >= 0.0f) ? 380.0f : -380.0f);
            dec.target_pos = ClampToArenaInterior(Vec3{
                cheat_x,
                own_goal.y * 0.45f,
                cfg::CAR_RESTING_Z
            });
            dec.target_speed = 1650.0f;
            dec.allow_boost = (car.boost > 24.0f);
            return dec;
        }

        // 3rd man guards net or grabs back corner boost if aligned on side spawn
        Vec3 corner_pad{std::copysign(3072.0f, (car.pos.x >= 0.0f) ? 1.0f : -1.0f),
                        own_sign * 4096.0f, cfg::CAR_RESTING_Z};
        bool corner_active = false;
        if (car.boost < 45.0f && std::fabs(car.pos.x) > 100.0f) {
            for (const auto& pad : world.GetBoostPads()) {
                if (pad.is_large && pad.is_active &&
                    std::fabs(pad.pos.x - corner_pad.x) < 40.0f &&
                    std::fabs(pad.pos.y - corner_pad.y) < 40.0f) {
                    corner_active = true;
                    break;
                }
            }
        }
        if (corner_active) {
            dec.target_pos = corner_pad;
            dec.target_speed = 1950.0f;
            dec.allow_boost = (car.boost > 12.0f);
        } else {
            const float guard_y = own_goal.y - own_sign * 260.0f;
            const Vec3 guard_pos{0.0f, guard_y, cfg::CAR_RESTING_Z};
            if (Vec3::Distance(car.pos, guard_pos) < 300.0f) {
                const Vec3 face_ball = Vec3{0.0f, -own_sign, 0.0f};
                if (car.orient.ToMat3().Forward().Dot(face_ball) > 0.90f) {
                    dec.target_pos = guard_pos;
                    dec.target_speed = 0.0f;
                } else {
                    dec.target_pos = car.pos + face_ball * 140.0f;
                    dec.target_pos.z = cfg::CAR_RESTING_Z;
                    dec.target_speed = 120.0f;
                }
                dec.allow_boost = false;
            } else {
                dec.target_pos = guard_pos;
                dec.target_speed = 1600.0f;
                dec.allow_boost = (car.boost > 35.0f);
            }
        }
        return dec;
    }

    // Goal-exit safety: if inside either goal pocket (and ball is not right beside it),
    // escape through the goal mouth cleanly (reversing straight out when facing into the net).
    if (car.on_ground && std::fabs(car.pos.y) > cfg::ARENA_EXTENT_Y + 5.0f &&
        Vec3::Distance(car.pos, live_ball.pos) > 550.0f) {
        const float goal_y_sign = (car.pos.y >= 0.0f) ? 1.0f : -1.0f;
        const bool facing_into_net = (car.orient.ToMat3().Forward().y * goal_y_sign > 0.20f);
        if (facing_into_net && car.vel.Length() < 600.0f) {
            dec.target_pos = Vec3{
                0.0f,
                goal_y_sign * (cfg::ARENA_EXTENT_Y - 460.0f),
                cfg::CAR_RESTING_Z
            };
        } else if (std::fabs(car.pos.x) > 480.0f) {
            dec.target_pos = Vec3{
                0.0f,
                goal_y_sign * (cfg::ARENA_EXTENT_Y + 260.0f),
                cfg::CAR_RESTING_Z
            };
        } else {
            dec.target_pos = Vec3{
                0.0f,
                goal_y_sign * (cfg::ARENA_EXTENT_Y - 460.0f),
                cfg::CAR_RESTING_Z
            };
        }
        dec.target_speed = 1350.0f;
        dec.allow_boost = false;
        return dec;
    }

    // Emergency Goal-Line Save Override (Soccar / Rumble / Beach Ball)
    if (dec.role != TacticalRole::SpikesCarrier &&
        dec.role != TacticalRole::HeatseekerSave) {
        const Vec3 to_own = (own_goal - live_ball.pos).NormalizedSafe(Vec3{0.0f, own_sign, 0.0f});
        const bool pred_threat =
            (prediction.goal_crossing_idx >= 0) &&
            (prediction.goal_crossing_idx < 264) &&
            (prediction.goal_crossing_team != static_cast<uint8_t>(car.team));
        const bool close_threat =
            (Vec3::Distance(live_ball.pos, own_goal) < 1600.0f) &&
            (live_ball.vel.Dot(to_own) > 120.0f);
        const bool goal_mouth_threat =
            (live_ball.pos.y * own_sign > 4300.0f) &&
            (std::fabs(live_ball.pos.x) < cfg::GOAL_HALF_WIDTH + 220.0f) &&
            (live_ball.pos.z < 520.0f) &&
            (live_ball.vel.Dot(to_own) > -150.0f);

        if ((pred_threat || close_threat || goal_mouth_threat) &&
            IsClosestGoalSideTeammate(car_index, world, live_ball.pos, own_goal)) {
            Vec3 save_ball_pos = live_ball.pos;
            float save_t = 0.2f;
            const bool can_reach_high = profile.allow_aerial &&
                                        (car.boost >= 18.0f ||
                                         (Vec3::Distance(car.pos, save_ball_pos) < 320.0f &&
                                          car.orient.ToMat3().Forward().Dot((save_ball_pos - car.pos).NormalizedSafe()) > 0.85f));
            bool is_high_save = (save_ball_pos.z > R_eff + 145.0f) && can_reach_high;

            if (prediction.count > 0) {
                const int32_t max_save_idx = std::min<int32_t>(
                    std::min(prediction.count, profile.prediction_horizon_steps),
                    (prediction.goal_crossing_idx >= 0) ? (prediction.goal_crossing_idx + 1) : 180);
                bool found_pt = false;
                for (int32_t i = 0; i < max_save_idx; i += 2) {
                    const auto& pt = prediction.points[static_cast<size_t>(i)];
                    if (pt.pos.y * own_sign >= cfg::ARENA_EXTENT_Y - 110.0f) {
                        continue;
                    }
                    if (pt.pos.z > profile.max_aerial_height + R_eff) {
                        continue;
                    }
                    const float d = Vec3::Distance(car.pos, pt.pos);
                    const bool high_pt = (pt.pos.z > R_eff + 145.0f);
                    const bool beach_low_boost_save =
                        live_ball.is_beach_ball && profile.allow_aerial &&
                        (pt.pos.z <= 420.0f) && (d < 500.0f) && (pt.time_offset < 0.52f);
                    const bool beach_hop_save =
                        live_ball.is_beach_ball &&
                        profile.allow_aerial && profile.allow_flip &&
                        (pt.pos.z <= R_eff + 225.0f);
                    if (high_pt && !beach_hop_save && !beach_low_boost_save &&
                        (!profile.allow_aerial || car.boost < std::max(profile.min_boost_for_aerial, 18.0f))) {
                        continue;
                    }
                    const float turn_ang = std::fabs(ComputeSignedSteerAngle(car, pt.pos));
                    const float avg_spd = std::max(0.5f * (car.vel.Length() + 1950.0f), 950.0f);
                    const float est_t = d / avg_spd + turn_ang * 0.16f;
                    if (est_t <= pt.time_offset + 0.12f) {
                        save_ball_pos = pt.pos;
                        save_t = pt.time_offset;
                        is_high_save = high_pt && profile.allow_aerial &&
                                       (car.boost >= 18.0f || beach_low_boost_save);
                        found_pt = true;
                        break;
                    }
                }
                if (!found_pt) {
                    // Fallback: race straight to the goal-line block point in front of net
                    // (taking the inside lane when trailing far behind the ball).
                    Vec3 cross_pt = live_ball.pos;
                    if (prediction.goal_crossing_idx >= 0 && prediction.goal_crossing_idx < prediction.count) {
                        cross_pt = prediction.points[static_cast<size_t>(prediction.goal_crossing_idx)].pos;
                    }
                    const bool trailing_far =
                        ((car.pos.y - live_ball.pos.y) * own_sign < -120.0f) &&
                        (Vec3::Distance(live_ball.pos, own_goal) > 1600.0f);
                    const float safe_x = trailing_far
                        ? std::clamp(cross_pt.x * 0.5f, -520.0f, 520.0f)
                        : std::clamp(cross_pt.x, -cfg::GOAL_HALF_WIDTH + 90.0f, cfg::GOAL_HALF_WIDTH - 90.0f);
                    const float safe_y = trailing_far
                        ? (own_goal.y - own_sign * 220.0f)
                        : (own_goal.y - own_sign * 130.0f);
                    dec.target_pos = Vec3{safe_x, safe_y, cfg::CAR_RESTING_Z};
                    dec.target_speed = cfg::CAR_MAX_SPEED;
                    dec.allow_boost = true;
                    dec.is_aerial = false;
                    return dec;
                }
            }

            // Clear laterally to corners (never across own goal mouth)
            const float corner_x = (std::fabs(save_ball_pos.x) > 120.0f)
                ? std::copysign(3400.0f, save_ball_pos.x)
                : ((car.pos.x <= save_ball_pos.x) ? 3400.0f : -3400.0f);
            const Vec3 clear_target{corner_x, own_goal.y - own_sign * 2200.0f, 200.0f};
            const Vec3 clear_dir = (clear_target - save_ball_pos).NormalizedSafe(Vec3{0.0f, -own_sign, 0.0f});

            Vec3 aim_pt = save_ball_pos - clear_dir * (R_eff * 0.72f);
            if (!is_high_save) {
                aim_pt.z = cfg::CAR_RESTING_Z;
                aim_pt.x = std::clamp(aim_pt.x, -cfg::ARENA_EXTENT_X + 160.0f, cfg::ARENA_EXTENT_X - 160.0f);
                aim_pt.y = std::clamp(aim_pt.y, -cfg::ARENA_EXTENT_Y + 110.0f, cfg::ARENA_EXTENT_Y - 110.0f);
            }

            // Own-goal bypass: only when ground ball is directly in front of car's bumper
            // before the goal line and car is overtaking it toward own net.
            if (!is_high_save &&
                live_ball.pos.z < R_eff + 55.0f &&
                live_ball.pos.y * own_sign > 3600.0f &&
                live_ball.pos.y * own_sign < cfg::ARENA_EXTENT_Y - 170.0f &&
                std::fabs(live_ball.pos.x) < cfg::GOAL_HALF_WIDTH + 160.0f &&
                (car.pos.y - live_ball.pos.y) * own_sign < -5.0f &&
                (aim_pt.y - car.pos.y) * own_sign > 20.0f &&
                Vec3::Distance(car.pos, live_ball.pos) < 280.0f &&
                (car.vel.y - live_ball.vel.y) * own_sign > 200.0f &&
                std::fabs(live_ball.pos.x - car.pos.x) < R_eff + 45.0f) {
                const float bypass_side = (car.pos.x >= live_ball.pos.x) ? 1.0f : -1.0f;
                const float safe_x = std::clamp(
                    live_ball.pos.x + bypass_side * (R_eff + 220.0f), -680.0f, 680.0f);
                const float safe_y = own_goal.y - own_sign * 185.0f;
                dec.target_pos = Vec3{safe_x, safe_y, cfg::CAR_RESTING_Z};
                dec.target_speed = cfg::CAR_MAX_SPEED;
                dec.allow_boost = true;
                dec.is_aerial = false;
                dec.intercept_time = save_t;
                dec.want_frontflip = false;
                dec.want_fast_aerial = false;
                dec.want_low_hop_shot = false;
                return dec;
            }

            dec.target_pos = aim_pt;
            dec.target_speed = cfg::CAR_MAX_SPEED;
            dec.allow_boost = true;
            dec.is_aerial = is_high_save;
            dec.intercept_time = save_t;

            if (!is_high_save && save_t > 0.18f) {
                const float d_aim = Vec3::Distance(car.pos, aim_pt);
                const float est_arr = d_aim / std::max(car.vel.Length(), 650.0f);
                if (d_aim < 550.0f && est_arr + 0.22f < save_t) {
                    dec.target_speed = std::clamp(d_aim / save_t, 200.0f, cfg::CAR_MAX_SPEED);
                    dec.allow_boost = false;
                }
            }

            const Vec3 car_fwd_xy = Vec3{
                car.orient.ToMat3().Forward().x,
                car.orient.ToMat3().Forward().y,
                0.0f
            }.NormalizedSafe(Vec3::UnitX());
            const Vec3 to_aim_xy = Vec3{
                aim_pt.x - car.pos.x,
                aim_pt.y - car.pos.y,
                0.0f
            }.NormalizedSafe(car_fwd_xy);
            const float xy_align = car_fwd_xy.Dot(to_aim_xy);

            if (is_high_save && profile.allow_fast_aerial &&
                car.on_ground && car.boost >= 24.0f && xy_align > 0.72f &&
                save_t < 1.15f && std::fabs(save_ball_pos.x) < 1200.0f &&
                save_ball_pos.z > R_eff + 165.0f) {
                dec.want_fast_aerial = true;
            } else if (!is_high_save && car.on_ground && !car.has_flipped &&
                       profile.allow_flip && profile.allow_aerial &&
                       save_ball_pos.z > R_eff + 56.0f &&
                       save_ball_pos.z <= R_eff + 210.0f &&
                       Vec3::Distance(car.pos, save_ball_pos) < 460.0f &&
                       std::fabs(ComputeSignedSteerAngle(car, aim_pt)) < 0.25f &&
                       save_t <= 0.34f &&
                       clear_dir.Dot(Vec3{0.0f, -own_sign, 0.0f}) > 0.35f &&
                       (save_ball_pos.y - car.pos.y) * (-own_sign) > 20.0f) {
                if (save_ball_pos.z <= R_eff + 115.0f) {
                    dec.want_frontflip = true;
                } else {
                    dec.want_low_hop_shot = true;
                    dec.intercept_time = std::clamp(save_t, 0.14f, 0.28f);
                }
            } else if (!is_high_save && car.on_ground && !car.has_flipped && profile.allow_flip &&
                       Vec3::Distance(car.pos, aim_pt) < 235.0f &&
                       std::fabs(ComputeSignedSteerAngle(car, aim_pt)) < 0.15f &&
                       car.vel.Length() > 900.0f &&
                       clear_dir.Dot(Vec3{0.0f, -own_sign, 0.0f}) > 0.45f &&
                       (save_ball_pos.y - car.pos.y) * (-own_sign) > 40.0f) {
                dec.want_frontflip = true;
            }
            return dec;
        }
    }

    // Spikes carrier: intercept ball if unattached, else weave & aerial carry / flip on goal
    if (dec.role == TacticalRole::SpikesCarrier) {
        if (live_ball.spiked_by_car_id != static_cast<int8_t>(car_index)) {
            const InterceptCandidate ic = FindBestIntercept(car, prediction, opp_goal, own_goal, profile, &world);
            dec.target_pos = ic.intercept_pos;
            dec.is_aerial = ic.is_aerial;
            dec.intercept_time = ic.time_offset;
            dec.target_speed = cfg::CAR_MAX_SPEED;
            dec.allow_boost = true;
            return dec;
        }

        float closest_def_dist = 1e9f;
        Vec3 closest_def_pos{};
        for (uint8_t i = 0; i < world.NumCars(); ++i) {
            const CarState& opp = world.GetCar(i);
            if (opp.team != car.team && !opp.is_demolished) {
                const float d = Vec3::Distance(car.pos, opp.pos);
                if (d < closest_def_dist) {
                    closest_def_dist = d;
                    closest_def_pos = opp.pos;
                }
            }
        }

        const float dist_goal = Vec3::Distance(car.pos, opp_goal);
        float aim_x = opp_goal.x;
        if (closest_def_dist < 1400.0f) {
            const float evade_dir = (car.pos.x >= closest_def_pos.x) ? 1.0f : -1.0f;
            if (dist_goal > 1500.0f) {
                aim_x = std::clamp(car.pos.x + evade_dir * 700.0f, -1800.0f, 1800.0f);
            } else {
                aim_x = (closest_def_pos.x >= 0.0f) ? -540.0f : 540.0f;
            }
        }

        const float slot_timer = (car_index < cfg::MAX_CARS)
            ? match.rumble.slots[car_index].item_active_timer
            : 1.0f;
        const Vec3 to_goal = (opp_goal - car.pos).NormalizedSafe(Vec3{0.0f, -own_sign, 0.0f});
        const float goal_align = car.orient.ToMat3().Forward().Dot(to_goal);

        if (!car.on_ground && profile.allow_aerial) {
            // Aerial carry at z = 350..550 over goal-line defenders (do not press jump until release)
            const float carry_z = std::clamp(440.0f, 350.0f, 550.0f);
            dec.target_pos = Vec3{aim_x, opp_goal.y, carry_z};
            dec.is_aerial = true;
            dec.intercept_time = std::clamp(dist_goal / 1900.0f, 0.2f, 1.5f);
        } else {
            dec.target_pos = Vec3{aim_x, opp_goal.y, cfg::CAR_RESTING_Z};
            if (profile.allow_flip && car.on_ground && !car.has_flipped &&
                ((dist_goal < 1300.0f && goal_align > 0.70f) ||
                 (slot_timer < 0.45f && goal_align > 0.45f))) {
                dec.want_frontflip = true;
            }
        }
        dec.target_speed = cfg::CAR_MAX_SPEED;
        dec.allow_boost = true;
        return dec;
    }

    // Wave-dash recovery when airborne descending upright in open midfield/offense away from ball/walls
    if (profile.allow_wavedash && !car.on_ground && !car.has_flipped &&
        car.pos.z < 56.0f && car.pos.z > 22.0f && car.vel.z < -70.0f &&
        car.orient.ToMat3().Up().z > 0.85f &&
        std::fabs(car.pos.x) < 3400.0f && std::fabs(car.pos.y) < 4200.0f &&
        (car.pos.y * own_sign < 1800.0f) &&
        Vec3::Distance(car.pos, live_ball.pos) > 1200.0f) {
        const float horiz_spd = std::hypot(car.vel.x, car.vel.y);
        if (horiz_spd > 550.0f && horiz_spd < 1750.0f) {
            dec.want_wavedash = true;
        }
    }

    // Heatseeker Defense: intercept predicted curving trajectory near our goal/backboard
    if (dec.role == TacticalRole::HeatseekerSave) {
        // Post-kickoff / midfield turnaround: if far from net and facing opponent end,
        // half-flip or turn immediately toward our goal line.
        if (car.on_ground &&
            car.orient.ToMat3().Forward().y * (-own_sign) > 0.30f &&
            car.pos.y * own_sign < 1500.0f) {
            const Vec3 retreat_pos{0.0f, own_goal.y - own_sign * 220.0f, cfg::CAR_RESTING_Z};
            dec.target_pos = retreat_pos;
            dec.target_speed = cfg::CAR_MAX_SPEED;
            dec.allow_boost = (car.boost > 18.0f);
            const float fwd_vel = car.vel.Dot(car.orient.ToMat3().Forward());
            if (profile.allow_halfflip && !car.has_flipped && fwd_vel < 1000.0f) {
                dec.want_halfflip = true;
            }
            return dec;
        }

        const int32_t max_scan = std::min(prediction.count, profile.prediction_horizon_steps);
        bool found_save = false;
        Vec3 best_save_pt{};
        float best_save_t = 0.5f;
        float pred_x_at_goal = delayed_ball.pos.x + delayed_ball.vel.x * 0.35f;
        float best_goal_y_diff = 1e9f;

        for (int32_t i = 0; i < max_scan; i += 2) {
            const auto& pt = prediction.points[static_cast<size_t>(i)];
            const float dy_goal = std::fabs(pt.pos.y - own_goal.y);
            if (dy_goal < best_goal_y_diff) {
                best_goal_y_diff = dy_goal;
                pred_x_at_goal = pt.pos.x;
            }
            if (!found_save &&
                pt.pos.y * own_sign > 3300.0f &&
                std::fabs(pt.pos.x) < 1650.0f &&
                pt.pos.z <= profile.max_aerial_height + 120.0f) {
                const bool high_pt = (pt.pos.z > 200.0f);
                if (high_pt && !profile.allow_aerial) {
                    continue;
                }
                const float req_t = Vec3::Distance(car.pos, pt.pos) / 1850.0f;
                if (req_t <= pt.time_offset + 0.14f) {
                    best_save_pt = pt.pos;
                    best_save_t = pt.time_offset;
                    found_save = true;
                }
            }
        }

        if (found_save) {
            dec.target_pos = best_save_pt;
            dec.intercept_time = best_save_t;
            const bool high_shot = (match.heatseeker.intensity > 0.35f) || (best_save_pt.z > 200.0f);
            dec.is_aerial = (best_save_pt.z > 195.0f) && profile.allow_aerial;
            dec.target_speed = cfg::CAR_MAX_SPEED;
            dec.allow_boost = true;
            if (dec.is_aerial && high_shot && profile.allow_fast_aerial &&
                car.on_ground && car.boost >= 22.0f && best_save_t < 1.65f) {
                dec.want_fast_aerial = true;
            }
            return dec;
        }

        // Waiting posture: hold curve-biased goal-line position facing outward toward incoming ball
        const Vec3 wait_pos{
            std::clamp(pred_x_at_goal * 0.55f, -720.0f, 720.0f),
            own_goal.y - own_sign * 220.0f,
            cfg::CAR_RESTING_Z
        };
        const float dist_wait = Vec3::Distance(car.pos, wait_pos);
        if (match.heatseeker.active && world.NumCars() == 2 &&
            match.heatseeker.target_team != car.team &&
            Vec3::Distance(live_ball.pos, own_goal) > 3200.0f &&
            dist_wait < 900.0f && car.boost < 36.0f) {
            Vec3 best_pad{};
            float best_score = 1e9f;
            bool found_pad = false;
            for (const auto& pad : world.GetBoostPads()) {
                if (!pad.is_active) continue;
                if (std::fabs(pad.pos.y - own_goal.y) >= 1200.0f || std::fabs(pad.pos.x) >= 1600.0f) {
                    continue;
                }
                const float d = Vec3::Distance(car.pos, pad.pos);
                if (d < best_score) {
                    best_score = d;
                    best_pad = pad.pos;
                    found_pad = true;
                }
            }
            if (found_pad) {
                dec.target_pos = best_pad;
                dec.target_speed = 1850.0f;
                dec.allow_boost = false;
                return dec;
            }
        }
        if (dist_wait < 340.0f) {
            const Vec3 flat_face = Vec3{
                delayed_ball.pos.x - car.pos.x,
                delayed_ball.pos.y - car.pos.y,
                0.0f
            }.NormalizedSafe(Vec3{0.0f, -own_sign, 0.0f});
            const float face_align = car.orient.ToMat3().Forward().Dot(flat_face);
            if (dist_wait < 200.0f && face_align > 0.90f) {
                dec.target_pos = wait_pos;
                dec.target_speed = 0.0f;
            } else {
                dec.target_pos = car.pos + flat_face * 150.0f;
                dec.target_pos.z = cfg::CAR_RESTING_Z;
                dec.target_speed = 140.0f;
            }
            dec.allow_boost = false;
        } else {
            dec.target_pos = wait_pos;
            dec.target_speed = std::clamp(dist_wait * 1.8f, 650.0f, cfg::CAR_MAX_SPEED);
            dec.allow_boost = (dist_wait > 900.0f && car.boost > 30.0f);
        }
        return dec;
    }

    // Heatseeker Redirect: position midfield/offensive box to deflect toward upper corners or demo keeper
    if (dec.role == TacticalRole::HeatseekerRedirect) {
        if (profile.allow_demo_plays &&
            (Vec3::Distance(car.pos, live_ball.pos) > 1500.0f || live_ball.pos.z > 600.0f)) {
            Vec3 demo_pos{};
            if (TryFindKeeperDemoTarget(car, world, opp_goal, demo_pos)) {
                dec.target_pos = demo_pos;
                dec.target_speed = cfg::CAR_MAX_SPEED;
                dec.allow_boost = true;
                return dec;
            }
        }

        Vec3 corner_target{
            (car.pos.x >= 0.0f) ? -620.0f : 620.0f,
            opp_goal.y,
            450.0f
        };
        float best_def_d = 2600.0f;
        for (uint8_t i = 0; i < world.NumCars(); ++i) {
            const CarState& opp = world.GetCar(i);
            if (opp.team != car.team && !opp.is_demolished) {
                const float dg = Vec3::Distance(opp.pos, opp_goal);
                if (dg < best_def_d) {
                    best_def_d = dg;
                    corner_target.x = (opp.pos.x >= 0.0f) ? -620.0f : 620.0f;
                }
            }
        }
        const InterceptCandidate ic = FindBestIntercept(car, prediction, corner_target, own_goal, profile, &world);
        if (ic.valid && ic.time_offset < 1.35f) {
            dec.target_pos = ic.intercept_pos;
            dec.is_aerial = ic.is_aerial;
            dec.intercept_time = ic.time_offset;
            if (ic.is_aerial && profile.allow_fast_aerial &&
                car.on_ground && car.boost >= 22.0f && ic.ball_pos.z > 320.0f) {
                dec.want_fast_aerial = true;
            }
        } else {
            dec.target_pos = Vec3{
                std::clamp(delayed_ball.pos.x * 0.45f, -1400.0f, 1400.0f),
                opp_goal.y * 0.45f,
                cfg::CAR_RESTING_Z
            };
        }
        dec.target_speed = cfg::CAR_MAX_SPEED;
        dec.allow_boost = true;
        return dec;
    }

    // On-Ball Attacker
    if (dec.role == TacticalRole::OnBallAttacker) {
        // Rumble Magnetizer active carry: match ball lead speed along opp_goal line
        if (car_index < cfg::MAX_CARS &&
            match.rumble.slots[car_index].item_active &&
            match.rumble.slots[car_index].target_car_id == -2 &&
            Vec3::Distance(car.pos, live_ball.pos) < 900.0f) {
            const Vec3 ball_to_goal = (opp_goal - live_ball.pos).NormalizedSafe(Vec3{0.0f, -own_sign, 0.0f});
            const Vec3 lead_ball = live_ball.pos + live_ball.vel * 0.08f;
            dec.target_pos = ClampToArenaInterior(lead_ball - ball_to_goal * (R_eff * 0.72f), 160.0f);
            dec.target_pos.z = (live_ball.pos.z > R_eff + 145.0f && profile.allow_aerial)
                ? live_ball.pos.z
                : cfg::CAR_RESTING_Z;
            dec.is_aerial = (dec.target_pos.z > R_eff + 145.0f);
            dec.target_speed = std::clamp(live_ball.vel.Length() + 180.0f, 950.0f, cfg::CAR_MAX_SPEED);
            dec.allow_boost = true;
            return dec;
        }

        // Check Dribble & Flick opportunity in attacking half for Diamond+
        if (profile.allow_dribble_flick &&
            (car.pos.y * (-own_sign) > -400.0f) &&
            CanDribbleBall(car, live_ball)) {
            dec.want_dribble = true;
            dec.target_pos = opp_goal;
            dec.target_speed = 1400.0f;
            dec.allow_boost = false;

            for (uint8_t i = 0; i < world.NumCars(); ++i) {
                const CarState& opp = world.GetCar(i);
                if (opp.team != car.team && !opp.is_demolished) {
                    const float d_opp = Vec3::Distance(car.pos, opp.pos);
                    const float d_goal = Vec3::Distance(car.pos, opp_goal);
                    if (d_opp < 540.0f || d_goal < 1350.0f) {
                        dec.want_flick = true;
                        break;
                    }
                }
            }
            return dec;
        }

        if (profile.reaction_delay_ticks >= 20 && !profile.allow_flip && !profile.allow_aerial) {
            // Bronze chases its delayed ball observation rather than computing 3s future rollouts
            const Vec3 shot_dir = (opp_goal - delayed_ball.pos).NormalizedSafe(Vec3{0.0f, -own_sign, 0.0f});
            dec.target_pos = ClampToArenaInterior(delayed_ball.pos - shot_dir * (R_eff * 0.80f), 90.0f);
            dec.target_pos.z = cfg::CAR_RESTING_Z;
            dec.is_aerial = false;
            dec.intercept_time = 0.25f;
            dec.target_speed = cfg::CAR_MAX_SPEED;
            dec.allow_boost = true;
            return dec;
        }

        // Flip reset trigger while airborne in attacking half within 650 uu of elevated ball
        if (profile.allow_flip_reset && !car.on_ground && car.has_flipped &&
            car.boost >= 22.0f && live_ball.pos.z > 550.0f &&
            (live_ball.pos.y * (-own_sign) > 0.0f) &&
            Vec3::Distance(car.pos, live_ball.pos) < 650.0f) {
            dec.want_flip_reset = true;
        }

        DifficultyProfile ic_profile = profile;
        if (profile.aim_noise_rad > 0.02f ||
            std::fabs(live_ball.pos.x) > 1500.0f ||
            live_ball.pos.y * (-own_sign) > 3750.0f) {
            ic_profile.allow_powershot = false;
        }
        ic_profile.min_boost_for_aerial = std::max(profile.min_boost_for_aerial, 32.0f);
        if (world.NumCars() == 2 && !live_ball.is_beach_ball) {
            ic_profile.prediction_horizon_steps = std::min(profile.prediction_horizon_steps, 240);
            ic_profile.max_bounce_reads = std::min(profile.max_bounce_reads, 2);
        }
        if (live_ball.pos.z < 300.0f && Vec3::Distance(car.pos, live_ball.pos) < 1400.0f) {
            ic_profile.prediction_horizon_steps = std::min(profile.prediction_horizon_steps, 150);
            ic_profile.max_bounce_reads = std::min(profile.max_bounce_reads, 1);
        }
        InterceptCandidate ic = FindBestIntercept(car, prediction, opp_goal, own_goal, ic_profile, &world);

        auto compute_xy_align = [&](const Vec3& pt) noexcept {
            const Vec3 car_fwd_xy = Vec3{
                car.orient.ToMat3().Forward().x,
                car.orient.ToMat3().Forward().y,
                0.0f
            }.NormalizedSafe(Vec3::UnitX());
            const Vec3 to_pt_xy = Vec3{
                pt.x - car.pos.x,
                pt.y - car.pos.y,
                0.0f
            }.NormalizedSafe(car_fwd_xy);
            return car_fwd_xy.Dot(to_pt_xy);
        };

        float xy_align = compute_xy_align(ic.intercept_pos);

        // If FindBestIntercept picks a risky high-altitude/multi-bounce aerial when
        // poorly aligned, far in time, or low on boost, fall back to a crisp grounded/low read.
        if (ic.is_aerial && !ic.is_redirect && ic.ball_pos.z > 750.0f &&
            (car.boost < 45.0f || xy_align < 0.84f || ic.time_offset > 1.35f)) {
            DifficultyProfile ground_pref = profile;
            ground_pref.max_aerial_height = std::min(profile.max_aerial_height, 650.0f);
            ground_pref.max_bounce_reads = std::min(profile.max_bounce_reads, 1);
            ground_pref.prediction_horizon_steps = std::min(profile.prediction_horizon_steps, 210);
            const InterceptCandidate alt = FindBestIntercept(car, prediction, opp_goal, own_goal, ground_pref, &world);
            if (alt.valid) {
                ic = alt;
                xy_align = compute_xy_align(ic.intercept_pos);
            }
        }

        dec.target_pos = ic.intercept_pos;
        dec.is_aerial = ic.is_aerial;
        dec.intercept_time = ic.time_offset;
        dec.target_speed = cfg::CAR_MAX_SPEED;
        dec.allow_boost = true;

        // Preserve boost once supersonic in midfield/offense, and grab pads when starving far from the ball
        const float dist_ball_own_now = Vec3::Distance(live_ball.pos, own_goal);
        const float dist_car_ball_now = Vec3::Distance(car.pos, live_ball.pos);
        if (profile.boost_conservation >= 0.65f && !dec.is_aerial &&
            dist_ball_own_now > 2400.0f &&
            Vec3::Distance(car.pos, dec.target_pos) > 700.0f &&
            car.is_supersonic && car.vel.Length() > 2180.0f) {
            dec.allow_boost = false;
        }
        const float boost_grab_thresh = (live_ball.is_beach_ball && profile.boost_conservation >= 0.90f)
            ? 42.0f
            : 26.0f;
        if (!dec.is_aerial && car.boost < boost_grab_thresh &&
            dist_ball_own_now > 2300.0f && dist_car_ball_now > 1100.0f) {
            Vec3 pad_pos{};
            if (SelectBoostPadAlongRoute(car, dec.target_pos, dec.role, world, profile, pad_pos)) {
                dec.target_pos = pad_pos;
                dec.allow_boost = false;
            }
        }

        const int32_t ic_idx = std::clamp(
            static_cast<int32_t>(ic.time_offset * static_cast<float>(cfg::TICK_RATE)) - 1,
            0, std::max(0, prediction.count - 1));
        const float ic_ball_vz = (prediction.count > 0)
            ? prediction.points[static_cast<size_t>(ic_idx)].vel.z
            : 0.0f;

        // Avoid low-value aerial commits:
        // - If airborne without enough boost or just popped off a wall/bump below z=120, recover to wheels
        // - On ground, don't float across the field for mid-height (z < 520) single-jump aerials > 550 uu away
        //   or risky high aerials when poorly aligned / low boost / ball dropping soon
        if (dec.is_aerial && !ic.is_redirect) {
            if (!car.on_ground && (car.boost < 32.0f || car.pos.z < 120.0f) &&
                Vec3::Distance(car.pos, ic.ball_pos) > 360.0f) {
                dec.is_aerial = false;
                dec.target_pos.z = cfg::CAR_RESTING_Z;
            } else if (car.on_ground) {
                bool drop_to_ground_soon = false;
                if (!live_ball.is_beach_ball &&
                    ic.ball_pos.z < 640.0f && ic_ball_vz < 120.0f &&
                    dist_ball_own_now > 2400.0f &&
                    prediction.count > 0) {
                    const int32_t check_end = std::min(prediction.count, ic_idx + 66);
                    for (int32_t k = ic_idx; k < check_end; k += 4) {
                        if (prediction.points[static_cast<size_t>(k)].pos.z <= R_eff + 125.0f) {
                            drop_to_ground_soon = true;
                            break;
                        }
                    }
                }
                const float horiz_ic_dist = std::hypot(ic.intercept_pos.x - car.pos.x, ic.intercept_pos.y - car.pos.y);
                const bool low_box_ball = (car.pos.y * own_sign > 3200.0f && ic.ball_pos.z < R_eff + 180.0f);
                const bool far_mid_aerial = (ic.ball_pos.z < 560.0f &&
                                             horiz_ic_dist > 480.0f &&
                                             dist_ball_own_now > 2200.0f &&
                                             (!profile.allow_fast_aerial || car.boost < 26.0f || xy_align <= 0.76f));
                const bool risky_1v1_high = (world.NumCars() == 2 &&
                                             !live_ball.is_beach_ball &&
                                             ic.ball_pos.z > 980.0f &&
                                             dist_ball_own_now > 2400.0f &&
                                             (car.boost < 42.0f || xy_align < 0.82f || ic.time_offset >= 1.15f));
                const bool poor_aerial_setup =
                    (xy_align < 0.72f) ||
                    (car.boost < (live_ball.is_beach_ball ? 22.0f : 30.0f) && ic.ball_pos.z > 300.0f) ||
                    (ic.time_offset > 1.55f && ic.ball_pos.z < 700.0f);
                if (drop_to_ground_soon || low_box_ball || far_mid_aerial || risky_1v1_high || poor_aerial_setup) {
                    dec.is_aerial = false;
                    dec.target_pos.z = cfg::CAR_RESTING_Z;
                }
            }
        }

        // Do not dive into opponent goal mouth when ball is high on the opponent backboard
        if (!dec.is_aerial) {
            if (dec.target_pos.y * (-own_sign) > cfg::ARENA_EXTENT_Y - 120.0f &&
                std::fabs(dec.target_pos.x) < cfg::GOAL_HALF_WIDTH + 60.0f &&
                live_ball.pos.z > cfg::GOAL_HEIGHT + 60.0f) {
                dec.target_pos.y = (-own_sign) * (cfg::ARENA_EXTENT_Y - 380.0f);
            }
            if (live_ball.is_beach_ball && car.on_ground && car.pos.z < 100.0f) {
                dec.target_pos.z = cfg::CAR_RESTING_Z;
            }
        }

        const bool aerial_is_faster = live_ball.is_beach_ball
            ? (ic.ball_pos.z > R_eff + 185.0f)
            : ((ic.ball_pos.z > 460.0f) || (ic.ball_pos.z > 360.0f && ic_ball_vz > 0.0f));
        const float min_fast_aerial_boost = live_ball.is_beach_ball
            ? std::max(profile.min_boost_for_aerial, 24.0f)
            : std::max(profile.min_boost_for_aerial, 32.0f);

        if (dec.is_aerial && aerial_is_faster &&
            profile.allow_fast_aerial && car.on_ground &&
            car.boost >= min_fast_aerial_boost &&
            xy_align > 0.72f &&
            ic.time_offset > 0.25f && ic.time_offset < 1.85f) {
            dec.want_fast_aerial = true;
            return dec;
        }

        // Half-flip when target is directly behind AND car is not carrying high forward momentum
        const float steer_ang = ComputeSignedSteerAngle(car, dec.target_pos);
        const float fwd_vel_now = car.vel.Dot(car.orient.ToMat3().Forward());
        if (profile.allow_halfflip && car.on_ground && !car.has_flipped &&
            std::fabs(steer_ang) > 2.40f &&
            fwd_vel_now < 720.0f &&
            Vec3::Distance(car.pos, dec.target_pos) > 650.0f) {
            dec.want_halfflip = true;
            return dec;
        }

        // Powershot / Boomer Timing / LowHopShot (hovering balls) + close finish flip + low-boost travel flip
        const float dist = Vec3::Distance(car.pos, dec.target_pos);
        if (!dec.is_aerial && car.on_ground && !car.has_flipped) {
            const Vec3 to_ic_ball = (ic.ball_pos - car.pos).NormalizedSafe(car.orient.ToMat3().Forward());
            const Vec3 ic_ball_vel = (prediction.count > 0)
                ? prediction.points[static_cast<size_t>(ic_idx)].vel
                : live_ball.vel;
            const float closing_speed = (car.vel - ic_ball_vel).Dot(to_ic_ball);
            const float dist_ic_ball = Vec3::Distance(car.pos, ic.ball_pos);
            const float t_impact = dist_ic_ball / std::max(closing_speed, 600.0f);
            const bool safe_clear_dir =
                (car.pos.y * own_sign <= 2200.0f) ||
                (ic.hit_dir.y * (-own_sign) > 0.45f && std::fabs(steer_ang) < 0.14f);

            const float hop_min_z = live_ball.is_beach_ball ? (R_eff + 85.0f) : (R_eff + 115.0f);
            const float hop_max_z = live_ball.is_beach_ball ? (R_eff + 225.0f) : (R_eff + 210.0f);
            if (profile.allow_powershot && profile.allow_flip && profile.allow_aerial &&
                (car.pos.y * (-own_sign) > 1200.0f || live_ball.is_beach_ball) &&
                ic.ball_pos.z > hop_min_z && ic.ball_pos.z <= hop_max_z &&
                ic.time_offset <= 0.34f && dist_ic_ball < 520.0f &&
                std::fabs(steer_ang) < (live_ball.is_beach_ball ? 0.20f : 0.16f) &&
                closing_speed > (live_ball.is_beach_ball ? 450.0f : 550.0f) &&
                car.orient.ToMat3().Forward().Dot(ic.hit_dir) > (live_ball.is_beach_ball ? 0.76f : 0.84f) &&
                safe_clear_dir &&
                t_impact >= 0.12f && t_impact <= (live_ball.is_beach_ball ? 0.30f : 0.28f)) {
                dec.want_low_hop_shot = true;
                dec.intercept_time = t_impact;
                return dec;
            }

            if (profile.allow_powershot) {
                const float aggr = std::clamp(profile.challenge_aggression, 0.0f, 1.0f);
                const float min_boomer_closing = 740.0f - 60.0f * aggr;
                const bool hit_height_ok =
                    (ic.ball_pos.z < R_eff + 102.0f) ||
                    (live_ball.vel.z > 40.0f && ic.ball_pos.z < R_eff + 128.0f);
                const float hit_align = car.orient.ToMat3().Forward().Dot(ic.hit_dir);
                const bool boomer_timing = (closing_speed > min_boomer_closing &&
                                            ic.time_offset <= 0.28f &&
                                            dist_ic_ball < 340.0f &&
                                            t_impact >= 0.10f && t_impact <= 0.18f &&
                                            hit_height_ok &&
                                            std::fabs(steer_ang) < 0.15f &&
                                            hit_align > 0.84f &&
                                            safe_clear_dir);
                const bool close_shot_flip = (dist < 225.0f &&
                                              ic.ball_pos.z < R_eff + 102.0f &&
                                              std::fabs(steer_ang) < 0.15f &&
                                              hit_align > 0.84f &&
                                              car.vel.Length() > 700.0f &&
                                              safe_clear_dir);
                if (boomer_timing || close_shot_flip) {
                    dec.want_frontflip = true;
                    return dec;
                }
            } else if (profile.allow_flip && car.vel.Length() > 820.0f) {
                const Vec3 to_opp_goal = (opp_goal - car.pos).NormalizedSafe(Vec3{0.0f, -own_sign, 0.0f});
                const float goal_align = car.orient.ToMat3().Forward().Dot(to_opp_goal);
                if (dist < 225.0f && std::fabs(steer_ang) < 0.14f &&
                    ic.ball_pos.z < R_eff + 72.0f && (car.pos.y * (-own_sign) > 0.0f) &&
                    goal_align > 0.85f) {
                    dec.want_frontflip = true;
                    return dec;
                }
            }

            if (profile.allow_flip && car.vel.Length() > 900.0f &&
                std::fabs(steer_ang) < 0.14f && dist > 1100.0f && car.boost < 24.0f &&
                dist_ball_own_now > 2400.0f &&
                dec.target_pos.y * own_sign < 1200.0f) {
                dec.want_frontflip = true;
            }
        }

        const Vec3 to_tgt_xy = Vec3{
            dec.target_pos.x - car.pos.x,
            dec.target_pos.y - car.pos.y,
            0.0f
        }.NormalizedSafe(Vec3::UnitX());
        auto is_corridor_pad = [&](const Vec3& pad_pos, float min_dot) noexcept {
            const Vec3 to_pad_xy{pad_pos.x - car.pos.x, pad_pos.y - car.pos.y, 0.0f};
            const float plen = std::hypot(to_pad_xy.x, to_pad_xy.y);
            if (plen < 1e-3f) return false;
            return ((to_pad_xy.x / plen) * to_tgt_xy.x + (to_pad_xy.y / plen) * to_tgt_xy.y) > min_dot;
        };

        // Tight inline boost pad pickup strictly along the direct route corridor
        if (!dec.is_aerial && !dec.want_fast_aerial && !dec.want_halfflip &&
            !dec.want_frontflip && !dec.want_low_hop_shot &&
            car.boost < 32.0f && dist > 1050.0f && dist_ball_own_now > 2400.0f &&
            Vec3::Distance(car.pos, live_ball.pos) > 750.0f) {
            Vec3 pad_pos{};
            if (SelectBoostPadAlongRoute(car, dec.target_pos, dec.role, world, profile, pad_pos) &&
                is_corridor_pad(pad_pos, 0.94f) &&
                Vec3::Distance(pad_pos, car.pos) < dist * 0.65f) {
                dec.target_pos = pad_pos;
            }
        }
        return dec;
    }

    // 2nd Man Support
    if (dec.role == TacticalRole::SecondManSupport) {
        const bool is_3v3 = (world.NumCars() > 4);
        const bool ball_in_opp_half = (delayed_ball.pos.y * (-own_sign) > 0.0f);
        const bool ball_deep_opp = (delayed_ball.pos.y * (-own_sign) > 2600.0f);
        const bool ball_deep_own = (delayed_ball.pos.y * own_sign > 2600.0f);

        // Tactical keeper demo when rotating past opponent net (Champ+)
        if (profile.allow_demo_plays &&
            (car.pos.y * (-own_sign) > 2600.0f) &&
            (live_ball.pos.y * (-own_sign) > 2200.0f)) {
            Vec3 demo_pos{};
            if (TryFindKeeperDemoTarget(car, world, opp_goal, demo_pos)) {
                dec.target_pos = demo_pos;
                dec.target_speed = cfg::CAR_MAX_SPEED;
                dec.allow_boost = true;
                return dec;
            }
        }

        if (ball_deep_own) {
            const float front_x = std::clamp(delayed_ball.pos.x * 0.35f, -650.0f, 650.0f);
            const float front_y = own_goal.y - own_sign * 520.0f;
            dec.target_pos = ClampToArenaInterior(Vec3{front_x, front_y, cfg::CAR_RESTING_Z});
            dec.target_speed = 1850.0f;
            dec.allow_boost = (Vec3::Distance(car.pos, dec.target_pos) > 750.0f && car.boost > 15.0f);
            return dec;
        }
        const float support_x = ball_in_opp_half
            ? -std::clamp(delayed_ball.pos.x * 0.22f, -650.0f, 650.0f)
            : -std::clamp(delayed_ball.pos.x * 0.35f, -1100.0f, 1100.0f);
        const float offset_y = ball_in_opp_half
            ? (is_3v3 ? (ball_deep_opp ? 850.0f : 1100.0f) : (ball_deep_opp ? 1200.0f : 1450.0f))
            : 1650.0f;
        float support_y = delayed_ball.pos.y + own_sign * offset_y;
        const float max_push_y = is_3v3
            ? (ball_deep_opp ? (opp_goal.y * 0.80f) : (opp_goal.y * 0.68f))
            : (ball_deep_opp ? (opp_goal.y * 0.62f) : (opp_goal.y * 0.50f));
        const float min_def_y = own_goal.y - own_sign * 950.0f;
        if (opp_goal.y > 0.0f) {
            support_y = std::clamp(support_y, min_def_y, max_push_y);
        } else {
            support_y = std::clamp(support_y, max_push_y, min_def_y);
        }
        dec.target_pos = ClampToArenaInterior(Vec3{support_x, support_y, cfg::CAR_RESTING_Z});
        dec.target_speed = ball_in_opp_half ? 1900.0f : 1650.0f;
        dec.allow_boost = ball_in_opp_half
            ? (Vec3::Distance(car.pos, dec.target_pos) > 850.0f && car.boost > 25.0f)
            : (Vec3::Distance(car.pos, dec.target_pos) > 1100.0f);

        Vec3 pad_pos{};
        if (SelectBoostPadAlongRoute(car, dec.target_pos, dec.role, world, profile, pad_pos)) {
            dec.target_pos = pad_pos;
        }

        const Vec3 to_supp = (dec.target_pos - car.pos).NormalizedSafe(Vec3::UnitX());
        const float supp_dist = Vec3::Distance(car.pos, dec.target_pos);
        const float fwd_speed = car.vel.Dot(car.orient.ToMat3().Forward());
        if (profile.allow_speedflip && car.on_ground && !car.has_flipped &&
            supp_dist > 3000.0f && fwd_speed > 950.0f &&
            car.orient.ToMat3().Forward().Dot(to_supp) > 0.96f &&
            car.boost >= 45.0f) {
            dec.want_speedflip = true;
        }
        return dec;
    }

    // Shadow Defender (1v1): match speed between ball and goal, challenge immediately on separation or box entry
    if (dec.role == TacticalRole::ShadowDefender) {
        float closest_opp_to_ball = 1e9f;
        for (uint8_t i = 0; i < world.NumCars(); ++i) {
            const CarState& opp = world.GetCar(i);
            if (opp.team != car.team && !opp.is_demolished) {
                const float d = Vec3::Distance(opp.pos, live_ball.pos);
                if (d < closest_opp_to_ball) {
                    closest_opp_to_ball = d;
                }
            }
        }
        const float aggr = std::clamp(profile.challenge_aggression, 0.0f, 1.0f);
        const float break_opp_sep = 270.0f - 80.0f * aggr;
        const float break_car_ball = 600.0f + 350.0f * aggr;
        const float break_box_dist = 1500.0f + 500.0f * aggr;
        const float dist_ball_own = Vec3::Distance(live_ball.pos, own_goal);
        const bool self_goalside = IsGoalSide(car, live_ball.pos, own_goal, own_sign);
        const float dist_car_ball = Vec3::Distance(car.pos, live_ball.pos);
        const Vec3 to_ball = (live_ball.pos - car.pos).NormalizedSafe(car.orient.ToMat3().Forward());
        const bool aligned_close_challenge =
            self_goalside &&
            (dist_car_ball < 1150.0f) &&
            (car.orient.ToMat3().Forward().Dot(to_ball) > 0.55f);
        const bool sideline_or_momentum =
            (std::fabs(live_ball.pos.x) > 1500.0f) ||
            (car.vel.Length() > 1300.0f && car.orient.ToMat3().Forward().Dot(to_ball) > 0.70f);
        if (closest_opp_to_ball > break_opp_sep || dist_ball_own < break_box_dist ||
            dist_car_ball < break_car_ball || std::fabs(live_ball.pos.x) > 1300.0f ||
            aligned_close_challenge || sideline_or_momentum) {
            const InterceptCandidate ic = FindBestIntercept(car, prediction, opp_goal, own_goal, profile, &world);
            dec.target_pos = ic.intercept_pos;
            dec.is_aerial = ic.is_aerial;
            dec.intercept_time = ic.time_offset;
            dec.target_speed = cfg::CAR_MAX_SPEED;
            dec.allow_boost = true;
            return dec;
        }

        const Vec3 ball_to_own = (own_goal - delayed_ball.pos).NormalizedSafe(Vec3{0.0f, own_sign, 0.0f});
        const float shadow_dist = std::clamp(dist_ball_own * (0.44f - 0.14f * aggr), 520.0f, 2200.0f);
        dec.target_pos = ClampToArenaInterior(delayed_ball.pos + ball_to_own * shadow_dist);
        dec.target_pos.z = cfg::CAR_RESTING_Z;
        dec.target_speed = std::clamp(delayed_ball.vel.Length() + 140.0f, 750.0f, 1950.0f);
        dec.allow_boost = (Vec3::Distance(car.pos, dec.target_pos) > 950.0f);
        return dec;
    }

    // Backpost Defender (2v2/3v3 3rd man)
    if (profile.allow_demo_plays &&
        (car.pos.y * (-own_sign) > 2600.0f) &&
        (live_ball.pos.y * (-own_sign) > 2200.0f)) {
        Vec3 demo_pos{};
        if (TryFindKeeperDemoTarget(car, world, opp_goal, demo_pos)) {
            dec.target_pos = demo_pos;
            dec.target_speed = cfg::CAR_MAX_SPEED;
            dec.allow_boost = true;
            return dec;
        }
    }

    Vec3 far_post{};
    if (profile.rotation_discipline < 0.30f) {
        const float wide_ball_side_x = (delayed_ball.pos.x >= 0.0f) ? 2400.0f : -2400.0f;
        const float chase_y = own_goal.y - own_sign * 1800.0f;
        far_post = Vec3{wide_ball_side_x, chase_y, cfg::CAR_RESTING_Z};
    } else if (profile.rotation_discipline < 0.45f) {
        const float chase_x = std::clamp(delayed_ball.pos.x * 0.75f, -2200.0f, 2200.0f);
        const float chase_y = own_goal.y - own_sign * 2100.0f;
        far_post = Vec3{chase_x, chase_y, cfg::CAR_RESTING_Z};
    } else if (profile.rotation_discipline < 0.60f) {
        const float wide_x = (delayed_ball.pos.x >= 0.0f) ? -1050.0f : 1050.0f;
        const float wide_y = own_goal.y - own_sign * 950.0f;
        far_post = Vec3{wide_x, wide_y, cfg::CAR_RESTING_Z};
    } else if (delayed_ball.pos.y * (-own_sign) > 1000.0f) {
        const float mid_x = std::clamp(delayed_ball.pos.x * 0.25f, -700.0f, 700.0f);
        const float mid_y = own_goal.y * 0.40f;
        far_post = Vec3{mid_x, mid_y, cfg::CAR_RESTING_Z};
    } else {
        const float far_post_x = (delayed_ball.pos.x >= 0.0f) ? -380.0f : 380.0f;
        const float far_post_y = own_goal.y - own_sign * 440.0f;
        far_post = Vec3{far_post_x, far_post_y, cfg::CAR_RESTING_Z};
    }
    const float dist_far_post = Vec3::Distance(car.pos, far_post);

    if (dist_far_post < 460.0f) {
        const Vec3 flat_face = Vec3{
            delayed_ball.pos.x - car.pos.x,
            delayed_ball.pos.y - car.pos.y,
            0.0f
        }.NormalizedSafe(Vec3{0.0f, -own_sign, 0.0f});
        const float face_align = car.orient.ToMat3().Forward().Dot(flat_face);
        if (dist_far_post < 260.0f && face_align > 0.90f) {
            dec.target_pos = far_post;
            dec.target_speed = 0.0f;
        } else {
            dec.target_pos = car.pos + flat_face * 140.0f;
            dec.target_pos.z = cfg::CAR_RESTING_Z;
            dec.target_speed = 120.0f;
        }
        dec.allow_boost = false;
    } else {
        dec.target_pos = far_post;
        dec.target_speed = std::clamp(dist_far_post * 1.55f, 450.0f, 1850.0f);
        dec.allow_boost = (car.boost > 35.0f && dist_far_post > 1300.0f);

        Vec3 pad_pos{};
        if (SelectBoostPadAlongRoute(car, dec.target_pos, dec.role, world, profile, pad_pos)) {
            dec.target_pos = pad_pos;
        }

        const Vec3 to_fp = (dec.target_pos - car.pos).NormalizedSafe(Vec3::UnitX());
        const float fp_dist = Vec3::Distance(car.pos, dec.target_pos);
        const float fwd_speed = car.vel.Dot(car.orient.ToMat3().Forward());
        if (profile.allow_speedflip && car.on_ground && !car.has_flipped &&
            fp_dist > 3000.0f && fwd_speed > 950.0f &&
            car.orient.ToMat3().Forward().Dot(to_fp) > 0.96f &&
            car.boost >= 45.0f) {
            dec.want_speedflip = true;
        }
    }

    // Goal-exit safety: if car is deep inside either goal box and not making an immediate
    // goal-line save, exit cleanly through the center of the goal mouth (staging to x=0 first if behind post).
    if (std::fabs(car.pos.y) > cfg::ARENA_EXTENT_Y + 5.0f &&
        Vec3::Distance(car.pos, live_ball.pos) > 850.0f) {
        const float goal_y_sign = (car.pos.y >= 0.0f) ? 1.0f : -1.0f;
        if (dec.target_pos.y * goal_y_sign < cfg::ARENA_EXTENT_Y - 140.0f) {
            if (std::fabs(car.pos.x) > 480.0f) {
                dec.target_pos = Vec3{
                    0.0f,
                    goal_y_sign * (cfg::ARENA_EXTENT_Y + 260.0f),
                    cfg::CAR_RESTING_Z
                };
            } else {
                dec.target_pos = Vec3{
                    0.0f,
                    goal_y_sign * (cfg::ARENA_EXTENT_Y - 420.0f),
                    cfg::CAR_RESTING_Z
                };
            }
            dec.target_speed = 1200.0f;
            dec.allow_boost = false;
            dec.want_speedflip = false;
            dec.want_fast_aerial = false;
            dec.want_halfflip = false;
        }
    }

    return dec;
}

} // namespace rl
