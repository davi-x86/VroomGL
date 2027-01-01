#include "ai/bot_controller.hpp"

#include "ai/pid_controllers.hpp"
#include "bridge/rl_nn_policy.hpp"
#include "bridge/rl_obs_builder.hpp"
#include "core/constants.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace rl {

namespace {

[[nodiscard]] inline float SanitizeObsFloat(float v) noexcept {
    return std::isfinite(v) ? v : 0.0f;
}

#if !defined(GEKKO) && !defined(VROOM_NO_NEURAL)
[[nodiscard]] nn::NNPolicy& SharedNeuralPolicyStorage() noexcept {
    static nn::NNPolicy s_policy;
    return s_policy;
}

[[nodiscard]] bool& NeuralLoadAttemptedFlag() noexcept {
    static bool s_attempted = false;
    return s_attempted;
}

[[nodiscard]] nn::NNPolicy& SharedNeuralProPolicyStorage() noexcept {
    static nn::NNPolicy s_pro_policy;
    return s_pro_policy;
}

[[nodiscard]] bool& NeuralProLoadAttemptedFlag() noexcept {
    static bool s_pro_attempted = false;
    return s_pro_attempted;
}
#endif

[[nodiscard]] inline float ClampUnit(float v) noexcept {
    if (!std::isfinite(v)) return 0.0f;
    return std::clamp(v, -1.0f, 1.0f);
}

// Fast deterministic stateless hash returning [-1.0f, +1.0f]
[[nodiscard]] inline float DeterministicNoise(uint32_t tick, uint8_t car_id, uint32_t salt) noexcept {
    uint32_t x = tick * 0x9E3779B9u ^ (static_cast<uint32_t>(car_id) * 0x85EBCA6Bu) ^ (salt * 0xC2B2AE35u);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    const float u = static_cast<float>(x & 0x00FFFFFFu) / static_cast<float>(0x00FFFFFFu);
    return u * 2.0f - 1.0f;
}

inline void SanitizeInput(CarInput& in) noexcept {
    in.throttle = ClampUnit(in.throttle);
    in.steer = ClampUnit(in.steer);
    in.pitch = ClampUnit(in.pitch);
    in.yaw = ClampUnit(in.yaw);
    in.roll = ClampUnit(in.roll);
}

[[nodiscard]] inline bool IsKickoffBallState(const BallState& ball) noexcept {
    return !ball.has_been_touched &&
           (ball.pos.x * ball.pos.x + ball.pos.y * ball.pos.y < 2500.0f) &&
           (ball.vel.LengthSq() < 25.0f);
}

[[nodiscard]] bool HasCloserOrGoalSideTeammate(uint8_t car_index,
                                               const PhysicsWorld& world,
                                               const Vec3& ball_pos,
                                               const Vec3& own_goal) noexcept {
    const CarState& self = world.GetCar(car_index);
    const float own_sign = (own_goal.y < 0.0f) ? -1.0f : 1.0f;

    auto is_goalside = [&](const CarState& c) noexcept {
        return ((c.pos.y - ball_pos.y) * own_sign >= -80.0f) ||
               (Vec3::Distance(c.pos, own_goal) <= Vec3::Distance(ball_pos, own_goal) + 80.0f);
    };

    const bool self_goalside = is_goalside(self);
    const float self_dist = Vec3::Distance(self.pos, ball_pos);
    const uint8_t n = world.NumCars();

    for (uint8_t i = 0; i < n; ++i) {
        if (i == car_index) {
            continue;
        }
        const CarState& mate = world.GetCar(i);
        if (mate.team != self.team || mate.is_demolished) {
            continue;
        }
        const bool mate_goalside = is_goalside(mate);
        const float mate_dist = Vec3::Distance(mate.pos, ball_pos);
        if (mate_goalside && (!self_goalside || mate_dist < self_dist)) {
            return true;
        }
        if (!self_goalside && mate_dist < self_dist) {
            return true;
        }
    }
    return false;
}

} // namespace

void BotController::ResetNnForesightState() noexcept {
    nn_skip_counter_ = 0;
    nn_opp_prev_vel_ = Vec3::Zero();
    nn_has_opp_prev_vel_ = false;
    nn_prev_opp_id_ = -1;
    nn_prev_opp_demolished_ = false;
    nn_prev_act_8_.fill(0.0f);
}

void BotController::Reset() {
    delay_ring_.fill(BallState{});
    delay_write_ = 0;
    delay_count_ = 0;
    mechanic_.Reset();
    cached_decision_ = TacticalDecision{};
    decision_age_ticks_ = 0;
    has_cached_decision_ = false;
    last_phase_ = MatchPhase::MainMenu;
    last_tick_seen_ = 0;
    has_seen_tick_ = false;
    low_speed_ticks_ = 0;
    unstick_ticks_ = 0;
    unstick_cooldown_ = 0;
    unstick_throttle_ = -1.0f;
    unstick_steer_ = 1.0f;
    nn_air_jump_hold_ticks_ = 0;
    nn_prev_jump_ = false;
    ResetNnForesightState();
    nn_cached_input_ = CarInput{};
}

#if defined(GEKKO) || defined(VROOM_NO_NEURAL)
bool BotController::LoadNeuralPolicy(const char*) noexcept { return false; }
bool BotController::LoadNeuralProPolicy(const char*) noexcept { return false; }
bool BotController::EnsureNeuralPolicyLoaded() noexcept { return false; }
bool BotController::EnsureNeuralProPolicyLoaded() noexcept { return false; }
void BotController::ClearNeuralPolicy() noexcept {}
bool BotController::IsNeuralPolicyLoaded() noexcept { return false; }
bool BotController::IsNeuralProPolicyLoaded() noexcept { return false; }
#else
bool BotController::LoadNeuralPolicy(const char* path) noexcept {
    NeuralLoadAttemptedFlag() = true;
    nn::NNPolicy& policy = SharedNeuralPolicyStorage();
    if (path != nullptr && path[0] != '\0') {
        return policy.LoadFromFile(path);
    }
    static constexpr std::array<const char*, 3> kDefaultPaths = {{
        "artifacts/rl_policy.bin",
        "../artifacts/rl_policy.bin",
        "../../artifacts/rl_policy.bin"
    }};
    for (const char* candidate : kDefaultPaths) {
        if (policy.LoadFromFile(candidate)) {
            return true;
        }
    }
    policy.Clear();
    return false;
}

bool BotController::LoadNeuralProPolicy(const char* path) noexcept {
    NeuralProLoadAttemptedFlag() = true;
    nn::NNPolicy& policy = SharedNeuralProPolicyStorage();
    if (path != nullptr && path[0] != '\0') {
        return policy.LoadFromFile(path);
    }
    static constexpr std::array<const char*, 3> kProPaths = {{
        "artifacts/rl_policy_v5_best.bin",
        "../artifacts/rl_policy_v5_best.bin",
        "../../artifacts/rl_policy_v5_best.bin"
    }};
    for (const char* candidate : kProPaths) {
        if (policy.LoadFromFile(candidate)) {
            return true;
        }
    }
    policy.Clear();
    return false;
}

bool BotController::EnsureNeuralPolicyLoaded() noexcept {
    const nn::NNPolicy& policy = SharedNeuralPolicyStorage();
    if (policy.IsLoaded()) {
        return true;
    }
    if (!NeuralLoadAttemptedFlag()) {
        return LoadNeuralPolicy(nullptr);
    }
    return false;
}

bool BotController::EnsureNeuralProPolicyLoaded() noexcept {
    const nn::NNPolicy& policy = SharedNeuralProPolicyStorage();
    if (policy.IsLoaded()) {
        return true;
    }
    if (!NeuralProLoadAttemptedFlag()) {
        return LoadNeuralProPolicy(nullptr);
    }
    return false;
}

void BotController::ClearNeuralPolicy() noexcept {
    SharedNeuralPolicyStorage().Clear();
    NeuralLoadAttemptedFlag() = false;
    SharedNeuralProPolicyStorage().Clear();
    NeuralProLoadAttemptedFlag() = false;
}

bool BotController::IsNeuralPolicyLoaded() noexcept {
    return SharedNeuralPolicyStorage().IsLoaded();
}

bool BotController::IsNeuralProPolicyLoaded() noexcept {
    return SharedNeuralProPolicyStorage().IsLoaded();
}
#endif

void BotController::BuildNeuralObservation(
    uint8_t car_index,
    const PhysicsWorld& world,
    float* out_obs_52) noexcept {
    nn::BuildCanonicalObs52(world, car_index, out_obs_52);
}

CarInput BotController::ComputeInput(
    uint8_t car_index,
    const PhysicsWorld& world,
    const MatchState& match,
    const BallPrediction& prediction,
    BotDifficulty difficulty) {
    CarInput out{};

    if (car_index >= world.NumCars()) {
        return out;
    }

    const CarState& car = world.GetCar(car_index);
    if (car.is_demolished) {
        mechanic_.Reset();
        has_cached_decision_ = false;
        decision_age_ticks_ = 0;
        nn_air_jump_hold_ticks_ = 0;
        nn_prev_jump_ = false;
        ResetNnForesightState();
        return out;
    }

    // Hold still during pre-kickoff countdown so mechanic timers start cleanly on GO
    if (match.phase == MatchPhase::KickoffCountdown) {
        mechanic_.Reset();
        has_cached_decision_ = false;
        decision_age_ticks_ = 0;
        last_phase_ = match.phase;
        low_speed_ticks_ = 0;
        unstick_ticks_ = 0;
        unstick_cooldown_ = 0;
        nn_air_jump_hold_ticks_ = 0;
        nn_prev_jump_ = false;
        ResetNnForesightState();
        return out;
    }

    // Immediate goal-pocket escape (shared by Neural and scripted tiers so no car gets stuck inside net)
    const BallState& raw_ball_now = world.GetBall();
    if (car.on_ground &&
        std::fabs(car.pos.y) > cfg::ARENA_EXTENT_Y - 5.0f &&
        std::fabs(car.pos.x) < cfg::GOAL_HALF_WIDTH + 40.0f &&
        std::fabs(raw_ball_now.pos.y) < cfg::ARENA_EXTENT_Y - 120.0f) {
        const float goal_y_sign = (car.pos.y >= 0.0f) ? 1.0f : -1.0f;
        const Vec3 exit_pt{0.0f, goal_y_sign * (cfg::ARENA_EXTENT_Y - 420.0f), cfg::CAR_RESTING_Z};
        const Vec3 fwd = car.orient.ToMat3().Forward();
        const bool facing_into_net = (fwd.y * goal_y_sign > 0.15f);
        mechanic_.Reset();
        has_cached_decision_ = false;
        nn_air_jump_hold_ticks_ = 0;
        nn_prev_jump_ = false;
        ResetNnForesightState();
        if (facing_into_net) {
            const Vec3 local = car.orient.UnrotateVec(exit_pt - car.pos);
            const float rev_err = std::atan2(-local.y, -local.x);
            out.throttle = -1.0f;
            out.steer = ClampUnit(rev_err * 2.4f);
            out.boost = false;
            out.handbrake = false;
        } else {
            ComputeGroundDriveInput(car, exit_pt, cfg::CAR_MAX_SPEED, true,
                                    GetDifficultyProfile(BotDifficulty::SSL), out);
        }
        SanitizeInput(out);
        return out;
    }

    // Zero-allocation neural policy evaluation (Neural SSL = V6, Neural Pro = V5; falls back to SSL if unloaded)
    if (difficulty == BotDifficulty::Neural || difficulty == BotDifficulty::NeuralPro) {
#if !defined(GEKKO) && !defined(VROOM_NO_NEURAL)
        const nn::NNPolicy& policy = (difficulty == BotDifficulty::NeuralPro && SharedNeuralProPolicyStorage().IsLoaded())
                                         ? SharedNeuralProPolicyStorage()
                                         : SharedNeuralPolicyStorage();
        if (policy.IsLoaded()) {
            bool ok = false;
            if (policy.IsV2() || policy.IsV3() || policy.IsV4()) {
                // RepeatAction(4) = 30 Hz decision rate matching V4/V5/V6 training!
                constexpr uint8_t kNnTickSkip = 4u;
                if (nn_skip_counter_ == 0u) {
                    uint32_t rng = nn_rng_state_ ^ (static_cast<uint32_t>(car_index) * 2654435761u + 1u);
                    if (rng == 0u) rng = 0x9E3779B9u;
                    if (policy.IsV3() || policy.IsV4()) {
                        const CarState* chosen_opp = nn::FindClosestOpponent(world, car);
                        const bool use_prev_vel =
                            (chosen_opp != nullptr) &&
                            !chosen_opp->is_demolished &&
                            nn_has_opp_prev_vel_ &&
                            !nn_prev_opp_demolished_ &&
                            (static_cast<int8_t>(chosen_opp->id) == nn_prev_opp_id_);

                        if (policy.IsV4()) {
                            std::array<float, nn::kObsDimV4> obs104{};
                            nn::BuildCanonicalObs104(
                                world,
                                car_index,
                                nn_prev_act_8_.data(),
                                prediction,
                                use_prev_vel ? &nn_opp_prev_vel_ : nullptr,
                                obs104.data());

                            std::array<uint8_t, nn::kActLogitsDimV2> mask90{};
                            const bool prev_jump = (nn_prev_act_8_[5] > 0.5f);
                            nn::ComputeActionMask90(car, prev_jump, mask90.data());

                            ok = policy.EvaluateV4(
                                obs104.data(), mask90.data(), 0.0f, rng, nn_cached_input_, nn_prev_act_8_.data());
                        } else {
                            std::array<float, nn::kObsDimV3> obs88{};
                            nn::BuildCanonicalObs88(
                                world,
                                car_index,
                                nn_prev_act_8_.data(),
                                prediction,
                                use_prev_vel ? &nn_opp_prev_vel_ : nullptr,
                                obs88.data());
                            // Phase 0A validated temp=0.0f beats 0.35f (53.7% H2H, 80.0% vs 78.0% League)
                            ok = policy.EvaluateV3(obs88.data(), 0.0f, rng, nn_cached_input_, nn_prev_act_8_.data());
                        }

                        // Update tracker right after building obs (for the next 30 Hz eval)
                        if (chosen_opp != nullptr && !chosen_opp->is_demolished) {
                            nn_opp_prev_vel_ = chosen_opp->vel;
                            nn_prev_opp_id_ = static_cast<int8_t>(chosen_opp->id);
                            nn_prev_opp_demolished_ = false;
                            nn_has_opp_prev_vel_ = true;
                        } else if (chosen_opp != nullptr) {
                            nn_opp_prev_vel_ = Vec3::Zero();
                            nn_prev_opp_id_ = static_cast<int8_t>(chosen_opp->id);
                            nn_prev_opp_demolished_ = true;
                            nn_has_opp_prev_vel_ = false;
                        } else {
                            nn_opp_prev_vel_ = Vec3::Zero();
                            nn_prev_opp_id_ = -1;
                            nn_prev_opp_demolished_ = false;
                            nn_has_opp_prev_vel_ = false;
                        }
                    } else {
                        std::array<float, nn::kObsDimV2> obs64{};
                        nn::BuildCanonicalObs64(world, car_index, nn_prev_act_8_.data(), obs64.data());
                        ok = policy.EvaluateV2(obs64.data(), 0.0f, rng, nn_cached_input_, nn_prev_act_8_.data());
                    }
                    nn_rng_state_ = rng;
                } else {
                    ok = true;
                }
                if (ok) {
                    out = nn_cached_input_;
                    nn_skip_counter_ = static_cast<uint8_t>((nn_skip_counter_ + 1u) % kNnTickSkip);
                }
            } else {
                std::array<float, nn::kObsDim> obs{};
                BuildNeuralObservation(car_index, world, obs.data());
                ok = policy.Evaluate(obs.data(), out);
                if (ok) {
                    // Safe 1-tick Post-Jump-Hold Release Pulse for legacy v1 argmax evaluation
                    if (!car.on_ground && out.jump && nn_prev_jump_) {
                        const bool can_flip = !car.has_double_jumped && !car.has_flipped &&
                            (!car.has_jumped || car.air_time_since_jump <= cfg::FLIP_WINDOW_SECONDS);
                        if (can_flip && !car.is_jumping) {
                            out.jump = false;
                        }
                    }
                    nn_prev_jump_ = out.jump;
                }
            }
            if (ok) {
                if (car_index < cfg::MAX_CARS &&
                    match.rumble.slots[car_index].held_item != RumbleItem::None) {
                    out.use_item = ShouldActivateRumbleItem(
                        car_index, car, world.GetBall(), world, match,
                        &GetDifficultyProfile(BotDifficulty::SSL), &prediction);
                }
                SanitizeInput(out);
                return out;
            }
        }
#endif
        ResetNnForesightState();
        difficulty = BotDifficulty::SSL;
    } else {
        ResetNnForesightState();
    }

    const DifficultyProfile& profile = GetDifficultyProfile(difficulty);

    // Active unstick recovery if pinned against a goalpost/wall or car deadlock at near-zero speed
    if (unstick_ticks_ > 0) {
        --unstick_ticks_;
        out.throttle = unstick_throttle_;
        if (std::fabs(car.pos.y) > cfg::ARENA_EXTENT_Y + 5.0f && unstick_throttle_ < 0.0f) {
            const float goal_y_sign = (car.pos.y >= 0.0f) ? 1.0f : -1.0f;
            const Vec3 exit_pt{0.0f, goal_y_sign * (cfg::ARENA_EXTENT_Y - 460.0f), cfg::CAR_RESTING_Z};
            const Vec3 local = car.orient.UnrotateVec(exit_pt - car.pos);
            // When reversing, +steer swings the rear right toward target angle
            const float rev_err = std::atan2(-local.y, -local.x);
            out.steer = ClampUnit(rev_err * 2.5f);
        } else {
            out.steer = unstick_steer_;
        }
        out.boost = false;
        out.handbrake = false;
        if (!car.on_ground && (unstick_ticks_ == 20 || unstick_ticks_ == 14)) {
            out.jump = true;
            out.pitch = 1.0f;
            out.roll = out.steer;
        }
        if (unstick_ticks_ == 0) {
            unstick_cooldown_ = 28;
        }
        SanitizeInput(out);
        return out;
    }

    if (unstick_cooldown_ > 0) {
        --unstick_cooldown_;
    }

    const float speed_now = car.vel.Length();
    const int unstick_trigger = std::max(14, 34 - static_cast<int>(profile.recovery_skill * 20.0f));
    const bool near_boundary_or_post =
        (std::fabs(car.pos.y) > cfg::ARENA_EXTENT_Y - 80.0f ||
         std::fabs(car.pos.x) > cfg::ARENA_EXTENT_X - 180.0f);
    bool near_car_deadlock = false;
    float deadlock_steer = (car.pos.x >= 0.0f) ? -0.8f : 0.8f;
    if (!near_boundary_or_post && profile.recovery_skill >= 0.70f && speed_now < 85.0f && car.on_ground) {
        const Vec3 right = car.orient.ToMat3().Right();
        for (uint8_t i = 0; i < world.NumCars(); ++i) {
            if (i == car_index) continue;
            const CarState& other = world.GetCar(i);
            if (other.is_demolished) continue;
            if (Vec3::Distance(car.pos, other.pos) < 230.0f) {
                near_car_deadlock = true;
                const float side = (other.pos - car.pos).Dot(right);
                deadlock_steer = (side >= 0.0f) ? 1.0f : -1.0f;
                break;
            }
        }
    }
    if (unstick_cooldown_ == 0 && car.pos.z < 160.0f && speed_now < 115.0f &&
        (near_boundary_or_post || near_car_deadlock)) {
        if (++low_speed_ticks_ > unstick_trigger) {
            low_speed_ticks_ = 0;
            unstick_ticks_ = 22;
            const float goal_y_sign = (car.pos.y >= 0.0f) ? 1.0f : -1.0f;
            const bool inside_goal_facing_out =
                (std::fabs(car.pos.y) > cfg::ARENA_EXTENT_Y + 40.0f) &&
                (car.orient.ToMat3().Forward().y * (-goal_y_sign) > 0.35f);
            unstick_throttle_ = inside_goal_facing_out ? 1.0f : -1.0f;
            if (std::fabs(car.pos.y) > cfg::ARENA_EXTENT_Y + 5.0f && unstick_throttle_ < 0.0f) {
                const Vec3 exit_pt{0.0f, goal_y_sign * (cfg::ARENA_EXTENT_Y - 460.0f), cfg::CAR_RESTING_Z};
                const Vec3 local = car.orient.UnrotateVec(exit_pt - car.pos);
                unstick_steer_ = ClampUnit(std::atan2(-local.y, -local.x) * 2.5f);
            } else {
                unstick_steer_ = near_car_deadlock
                    ? deadlock_steer
                    : ((car.pos.x >= 0.0f) ? -0.8f : 0.8f);
            }
            mechanic_.Reset();
            has_cached_decision_ = false;
            out.throttle = unstick_throttle_;
            out.steer = unstick_steer_;
            SanitizeInput(out);
            return out;
        }
    } else {
        low_speed_ticks_ = 0;
    }

    const BallState& live_ball = world.GetBall();

    // Update fixed-size reaction delay ring buffer (zero heap allocations)
    delay_ring_[static_cast<size_t>(delay_write_)] = live_ball;
    delay_write_ = (delay_write_ + 1) % MAX_REACTION_DELAY_TICKS;
    if (delay_count_ < MAX_REACTION_DELAY_TICKS) {
        ++delay_count_;
    }

    const int32_t clamped_delay = std::clamp(profile.reaction_delay_ticks, 0, delay_count_ - 1);
    const int32_t read_idx =
        (delay_write_ - 1 - clamped_delay + MAX_REACTION_DELAY_TICKS) % MAX_REACTION_DELAY_TICKS;
    const BallState& delayed_ball = delay_ring_[static_cast<size_t>(read_idx)];

    float dt = cfg::DT;
    if (has_seen_tick_ && match.tick_count > last_tick_seen_) {
        const uint32_t delta_ticks = std::min<uint32_t>(match.tick_count - last_tick_seen_, 12u);
        dt = static_cast<float>(delta_ticks) * cfg::DT;
    }
    last_tick_seen_ = match.tick_count;
    has_seen_tick_ = true;

    const Vec3 own_goal = GetGoalPos(car.team);
    const Team opp_team = (car.team == Team::Blue) ? Team::Orange : Team::Blue;
    const Vec3 opp_goal = GetGoalPos(opp_team);

    // Immediate Save Override Abort: abort non-aerial ground mechanics when an
    // imminent goal-line threat requires immediate save response.
    if (mechanic_.active != MechanicType::None) {
        const bool abortable_mechanic =
            (mechanic_.active == MechanicType::FrontFlipDrive) ||
            (mechanic_.active == MechanicType::LowHopShot) ||
            (mechanic_.active == MechanicType::WaveDash) ||
            (mechanic_.active == MechanicType::HalfFlip && mechanic_.elapsed > 0.35f) ||
            (mechanic_.active == MechanicType::Speedflip && mechanic_.elapsed > 0.15f);
        if (abortable_mechanic &&
            prediction.goal_crossing_idx >= 0 &&
            prediction.goal_crossing_idx < 192 &&
            prediction.goal_crossing_team != static_cast<uint8_t>(car.team) &&
            !HasCloserOrGoalSideTeammate(car_index, world, live_ball.pos, own_goal)) {
            mechanic_.Reset();
            has_cached_decision_ = false;
        }
    }

    // 1. Step active mechanic state machine if one is running
    if (mechanic_.active != MechanicType::None) {
        if (StepActiveMechanic(mechanic_, car, live_ball, opp_goal, profile, dt, out)) {
            if (car_index < cfg::MAX_CARS &&
                match.rumble.slots[car_index].held_item != RumbleItem::None) {
                out.use_item = ShouldActivateRumbleItem(
                    car_index, car, live_ball, world, match, &profile, &prediction);
            }
            SanitizeInput(out);
            return out;
        }
    }

    // 2. Plan tactics on difficulty-scaled cadence (forcing immediate refresh on kickoff or phase change)
    const int32_t refresh_ticks = std::max<int32_t>(1, profile.reaction_delay_ticks / 2);
    const bool phase_changed = (match.phase != last_phase_);
    const bool kickoff_now = IsKickoffBallState(live_ball);
    last_phase_ = match.phase;

    TacticalDecision dec{};
    if (!has_cached_decision_ || phase_changed || kickoff_now ||
        static_cast<int32_t>(decision_age_ticks_) >= refresh_ticks) {
        dec = PlanTactics(car_index, car, delayed_ball, world, match, prediction, profile);
        cached_decision_ = dec;
        decision_age_ticks_ = 1;
        has_cached_decision_ = true;
    } else {
        dec = cached_decision_;
        ++decision_age_ticks_;
        // Clear one-shot mechanic triggers when reusing cached decision
        dec.want_speedflip = false;
        dec.want_fast_aerial = false;
        dec.want_halfflip = false;
        dec.want_wavedash = false;
        dec.want_flick = false;
        dec.want_frontflip = false;
        dec.want_low_hop_shot = false;
        dec.want_flip_reset = false;
        dec.use_rumble_item = false;
    }

    // Apply deterministic low-frequency angular aim noise for lower skill tiers
    Vec3 aimed_target = dec.target_pos;
    if (profile.aim_noise_rad > 1e-4f && !dec.is_kickoff) {
        const uint32_t noise_window = world.TickCount() / 45u;
        const float n_yaw = DeterministicNoise(noise_window, car_index, 1u) * profile.aim_noise_rad;
        const Vec3 delta = aimed_target - car.pos;
        const float c = std::cos(n_yaw);
        const float s = std::sin(n_yaw);
        aimed_target.x = car.pos.x + (delta.x * c - delta.y * s);
        aimed_target.y = car.pos.y + (delta.x * s + delta.y * c);
    }

    // 3. Trigger newly requested mechanics
    bool mechanic_started = false;
    if (dec.want_speedflip) {
        mechanic_started = TryStartSpeedflip(mechanic_, car, aimed_target);
    } else if (dec.want_fast_aerial) {
        mechanic_started = TryStartFastAerial(mechanic_, car, aimed_target, dec.intercept_time);
    } else if (dec.want_flip_reset) {
        mechanic_started = TryStartFlipReset(
            mechanic_, car, live_ball.pos, opp_goal, live_ball.is_beach_ball);
    } else if (dec.want_halfflip) {
        mechanic_started = TryStartHalfFlip(mechanic_, car, aimed_target);
    } else if (dec.want_wavedash) {
        mechanic_started = TryStartWaveDash(mechanic_, car, aimed_target);
    } else if (dec.want_flick) {
        const float flick_side = (car.pos.x >= 0.0f) ? -1.0f : 1.0f;
        mechanic_started = TryStartFlick(mechanic_, car, flick_side);
    } else if (dec.want_low_hop_shot) {
        mechanic_started = TryStartLowHopShot(mechanic_, car, aimed_target, dec.intercept_time);
    } else if (dec.want_frontflip) {
        mechanic_started = TryStartFrontFlip(mechanic_, car, 0.0f);
    }

    if (mechanic_started &&
        StepActiveMechanic(mechanic_, car, live_ball, opp_goal, profile, dt, out)) {
        out.use_item = dec.use_rumble_item;
        SanitizeInput(out);
        return out;
    }

    // 4. Dribble roof carry
    if (dec.want_dribble) {
        ComputeDribbleInput(car, live_ball, opp_goal, profile, out);
        out.use_item = dec.use_rumble_item;
        SanitizeInput(out);
        return out;
    }

    // 5. Aerial flight vs Ground drive
    if (!car.on_ground && car.pos.z < 45.0f &&
        car.orient.ToMat3().Up().z < 0.35f &&
        std::fabs(car.vel.z) < 60.0f) {
        // Turtle recovery: car is upside down / on its side on the floor.
        out.throttle = 1.0f;
        out.roll = 1.0f;
        out.pitch = 0.0f;
        out.yaw = 0.0f;
        out.jump = (world.TickCount() % 4u == 0u);
        out.boost = false;
    } else if (dec.is_aerial) {
        if (car.on_ground && !car.has_jumped) {
            const Vec3 fwd_xy = Vec3{
                car.orient.ToMat3().Forward().x,
                car.orient.ToMat3().Forward().y,
                0.0f
            }.NormalizedSafe(Vec3::UnitX());
            const Vec3 to_tgt_xy{aimed_target.x - car.pos.x, aimed_target.y - car.pos.y, 0.0f};
            const float d_xy = std::hypot(to_tgt_xy.x, to_tgt_xy.y);
            const float xy_align = (d_xy > 1e-3f) ? fwd_xy.Dot(to_tgt_xy / d_xy) : 1.0f;
            ComputeGroundDriveInput(car, aimed_target, dec.target_speed, dec.allow_boost, profile, out);
            if (xy_align > 0.86f && d_xy < 900.0f) {
                // Take off for single/regular aerial only when lined up and in range
                out.jump = true;
                out.pitch = 0.55f;
            }
        } else if (!car.on_ground) {
            ComputeAerialBoostFlightInput(
                car, aimed_target, dec.intercept_time, Vec3::UnitZ(), profile, out);
        } else {
            ComputeGroundDriveInput(car, aimed_target, dec.target_speed, dec.allow_boost, profile, out);
        }
    } else if (!car.on_ground) {
        // Wall-aware landing recovery onto nearest arena surface normal
        const Vec3 surface_up = ComputeNearestSurfaceNormal(car, world);
        const Vec3 to_target = (aimed_target - car.pos).NormalizedSafe(car.orient.ToMat3().Forward());
        Vec3 recovery_fwd{};
        if (surface_up.z < 0.7f) {
            recovery_fwd = to_target - surface_up * to_target.Dot(surface_up);
            if (recovery_fwd.LengthSq() < 1e-4f) {
                recovery_fwd = car.orient.ToMat3().Forward() -
                               surface_up * car.orient.ToMat3().Forward().Dot(surface_up);
            }
            recovery_fwd = recovery_fwd.NormalizedSafe(Vec3::UnitZ());
        } else {
            const bool bumper_stuck =
                (car.pos.z < 32.0f && std::fabs(car.vel.z) < 15.0f &&
                 car.vel.Length() < 220.0f && car.orient.ToMat3().Forward().z < -0.04f);
            recovery_fwd = Vec3{to_target.x, to_target.y, bumper_stuck ? 0.08f : -0.15f}.NormalizedSafe(Vec3::UnitX());
        }
        ComputeAerialAttitudeInput(car, recovery_fwd, surface_up, out);
        out.throttle = 1.0f;
        const float fwd_align = car.orient.ToMat3().Forward().Dot(recovery_fwd);
        out.boost = (car.boost > 2.0f && fwd_align > 0.72f &&
                     (car.vel.Length() < 1950.0f || car.vel.z < -120.0f));
    } else {
        ComputeGroundDriveInput(car, aimed_target, dec.target_speed, dec.allow_boost, profile, out);
        // Allow 180-degree powerslide turns to finish cleanly until aligned (< 0.55 rad) or slow,
        // and lift throttle briefly only when not handbraking on a tight close-range miss (< 320 uu).
        const float abs_ang = std::fabs(ComputeSignedSteerAngle(car, aimed_target));
        const float tgt_dist = Vec3::Distance(car.pos, aimed_target);
        const float spd = car.vel.Length();
        if (out.handbrake) {
            if (abs_ang < 0.55f || spd < 260.0f) {
                out.handbrake = false;
            }
        } else if (!dec.is_kickoff && abs_ang > 0.85f && tgt_dist < 320.0f && spd > 420.0f) {
            out.throttle = 0.45f;
            out.boost = false;
        }
    }

    // Subtle analog noise on lower ranks
    if (profile.aim_noise_rad > 1e-4f) {
        const float jitter = DeterministicNoise(world.TickCount(), car_index, 2u) *
                             std::min(profile.aim_noise_rad * 0.45f, 0.14f);
        out.steer += jitter;
        if (!car.on_ground) {
            out.pitch += jitter;
            out.yaw -= jitter;
        }
    }

    out.use_item = dec.use_rumble_item;
    SanitizeInput(out);
    return out;
}

} // namespace rl
