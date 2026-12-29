#include "bridge/rl_physics_c.h"

#include "ai/ball_predictor.hpp"
#include "ai/bot_controller.hpp"
#include "bridge/rl_nn_policy.hpp"
#include "bridge/rl_obs_builder.hpp"
#include "core/constants.hpp"
#include "core/types.hpp"
#include "game/kickoffs.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <vector>

static_assert(std::is_standard_layout_v<RLCarInput>, "RLCarInput must be standard layout");
static_assert(std::is_standard_layout_v<RLCarState>, "RLCarState must be standard layout");
static_assert(std::is_standard_layout_v<RLBallState>, "RLBallState must be standard layout");
static_assert(std::is_standard_layout_v<RLStepEvents>, "RLStepEvents must be standard layout");
static_assert(std::is_standard_layout_v<RLBatchConfig>, "RLBatchConfig must be standard layout");

struct RLWorld {
    explicit RLWorld(const rl::MatchConfig& cfg) : world(cfg) {}
    rl::PhysicsWorld world;
    std::array<rl::BotController, RL_MAX_CARS> bots{};
    rl::BallPredictor predictor{};
};

struct V4EnvState {
    std::array<uint16_t, RL_MAX_CARS> shot_cd{};
    std::array<uint16_t, RL_MAX_CARS> save_cd{};
    std::array<uint16_t, RL_MAX_CARS> aerial_cd{};
    std::array<uint16_t, RL_MAX_CARS> flip_cd{};
    std::array<uint8_t, RL_MAX_CARS> prev_has_flipped{};
    std::array<rl::Vec3, RL_MAX_CARS> opp_prev_vel{};
    std::array<int8_t, RL_MAX_CARS> opp_prev_id{{-1, -1, -1, -1, -1, -1}};
    std::array<uint8_t, RL_MAX_CARS> opp_prev_demo{};
    std::array<uint8_t, RL_MAX_CARS> has_opp_prev_vel{};
    uint32_t ticks_since_touch = 9999u;
    uint32_t kickoff_ft_tick = 0u;
    float prev_field_pot_blue = 0.0f;
    uint8_t last_touch_team = 0u;
    bool has_prev_touch = false;
    bool first_touch_awarded = false;
    bool kickoff_win_awarded = false;
    bool is_kickoff_ep = false;
};

// Zero-allocation persistent thread pool for parallel env stepping.
// Caller thread executes slice 0; worker threads execute slices 1..N-1.
class BatchThreadPool {
public:
    using TaskFn = void (*)(uint32_t begin, uint32_t end, void* ctx);

    explicit BatchThreadPool(uint32_t total_threads) {
        if (total_threads <= 1u) {
            return;
        }
        const uint32_t n_workers = total_threads - 1u;
        workers_.reserve(n_workers);
        for (uint32_t i = 0; i < n_workers; ++i) {
            workers_.emplace_back([this, wid = i]() { WorkerLoop(wid); });
        }
    }

    ~BatchThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    BatchThreadPool(const BatchThreadPool&) = delete;
    BatchThreadPool& operator=(const BatchThreadPool&) = delete;

    [[nodiscard]] uint32_t NumThreads() const noexcept {
        return static_cast<uint32_t>(workers_.size() + 1u);
    }

    void ParallelFor(uint32_t count, TaskFn fn, void* ctx) {
        const uint32_t nt = NumThreads();
        if (nt <= 1u || count <= 1u) {
            fn(0u, count, ctx);
            return;
        }
        const uint32_t chunk = (count + nt - 1u) / nt;
        const uint32_t active_threads = (count + chunk - 1u) / chunk;
        if (active_threads <= 1u) {
            fn(0u, count, ctx);
            return;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = fn;
            ctx_ = ctx;
            total_ = count;
            chunk_ = chunk;
            remaining_.store(active_threads - 1u, std::memory_order_release);
            ++epoch_;
        }
        cv_work_.notify_all();

        // Caller executes slice 0
        fn(0u, std::min(chunk, count), ctx);

        // Wait for all active workers to complete
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return remaining_.load(std::memory_order_acquire) == 0u; });
    }

private:
    void WorkerLoop(uint32_t worker_idx) {
        uint64_t seen_epoch = 0u;
        for (;;) {
            TaskFn fn = nullptr;
            void* ctx = nullptr;
            uint32_t begin = 0u;
            uint32_t end = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, seen_epoch]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) {
                    return;
                }
                seen_epoch = epoch_;
                const uint32_t slice = worker_idx + 1u;
                begin = slice * chunk_;
                if (begin < total_) {
                    end = std::min(begin + chunk_, total_);
                    fn = fn_;
                    ctx = ctx_;
                }
            }
            if (fn != nullptr) {
                fn(begin, end, ctx);
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::atomic<uint32_t> remaining_{0u};
    uint64_t epoch_ = 0u;
    bool stop_ = false;
    TaskFn fn_ = nullptr;
    void* ctx_ = nullptr;
    uint32_t total_ = 0u;
    uint32_t chunk_ = 0u;
    std::vector<std::thread> workers_;
};

[[nodiscard]] inline uint32_t ResolveBatchThreadCount(uint32_t num_envs) noexcept {
    if (num_envs < 8u) {
        return 1u;
    }
    if (const char* env_s = std::getenv("RL_BATCH_THREADS")) {
        const long v = std::strtol(env_s, nullptr, 10);
        if (v >= 1L) {
            return std::min<uint32_t>(num_envs, std::min<uint32_t>(static_cast<uint32_t>(v), 64u));
        }
    }
    const uint32_t hw = std::thread::hardware_concurrency();
    const uint32_t auto_t = (hw > 0u) ? hw : 1u;
    return std::min<uint32_t>(num_envs, std::min<uint32_t>(auto_t, 32u));
}

struct RLBatchEnv {
    RLBatchConfig cfg{};
    RLV4RewardWeights v4_rw{1.5f, 1.1f, 0.25f, 0.6f, 1.2f, 0.0f, 0.45f};
    RLV6RewardWeights v6_rw{
        40.0f, 1.2f, 0.05f, 0.0015f, 0.20f, 0.0010f, 0.008f, 0.002f,
        0.50f, 1.5f, 1.0f, 1.2f, 1.2f, 0.8f, 1.5f, 0.15f
    };
    rl::MatchConfig match_cfg{};
    uint32_t cars_per_env = 2u;
    std::vector<std::unique_ptr<rl::PhysicsWorld>> worlds;
    std::vector<std::array<rl::BotController, RL_MAX_CARS>> bots;
    std::vector<rl::BallPredictor> predictors;
    std::vector<uint32_t> episode_ticks;
    std::vector<uint64_t> rng_states;
    std::vector<std::array<std::array<float, 8>, RL_MAX_CARS>> prev_acts;
    std::vector<std::array<uint8_t, RL_MAX_CARS>> touch_cooldowns;
    std::vector<V4EnvState> v4_states;
    std::vector<RLV4Stats> v4_env_stats;
    std::vector<RLV6Stats> v6_env_stats;
    std::unique_ptr<BatchThreadPool> pool;
};

struct RLNNHandle {
    rl::nn::NNPolicy policy;
};

namespace {

[[nodiscard]] inline float SanitizeFloat(float v) noexcept {
    return std::isfinite(v) ? v : 0.0f;
}

[[nodiscard]] inline float SanitizeAxis(float v) noexcept {
    const float s = SanitizeFloat(v);
    return std::clamp(s, -1.0f, 1.0f);
}

[[nodiscard]] inline rl::Vec3 SanitizeVec3(const float* v) noexcept {
    return rl::Vec3{
        SanitizeFloat(v[0]),
        SanitizeFloat(v[1]),
        SanitizeFloat(v[2])
    };
}

[[nodiscard]] inline rl::Quat SanitizeQuat(const float* q) noexcept {
    const float qx = SanitizeFloat(q[0]);
    const float qy = SanitizeFloat(q[1]);
    const float qz = SanitizeFloat(q[2]);
    const float qw = SanitizeFloat(q[3]);
    const float max_abs = std::max({std::fabs(qx), std::fabs(qy), std::fabs(qz), std::fabs(qw)});
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
        return rl::Quat::Identity();
    }
    const rl::Quat scaled{qx / max_abs, qy / max_abs, qz / max_abs, qw / max_abs};
    const float len_sq = scaled.LengthSq();
    if (!(len_sq > 0.0f) || !std::isfinite(len_sq)) {
        return rl::Quat::Identity();
    }
    const float inv = 1.0f / std::sqrt(len_sq);
    return rl::Quat{scaled.x * inv, scaled.y * inv, scaled.z * inv, scaled.w * inv};
}

[[nodiscard]] inline rl::GameMode ModeFromU8(uint8_t mode) noexcept {
    if (mode == static_cast<uint8_t>(rl::GameMode::FreePlay)) {
        return rl::GameMode::FreePlay;
    }
    return rl::GameMode::Soccar;
}

[[nodiscard]] inline rl::MatchConfig MakeMatchConfig(uint8_t team_size, uint8_t mode) noexcept {
    rl::MatchConfig cfg{};
    cfg.mode = ModeFromU8(mode);
    cfg.team_size = std::clamp<uint8_t>(team_size, 1u, 3u);
    return cfg;
}

[[nodiscard]] inline rl::CarInput ToCarInput(const RLCarInput& in) noexcept {
    rl::CarInput out{};
    out.throttle = SanitizeAxis(in.throttle);
    out.steer = SanitizeAxis(in.steer);
    out.pitch = SanitizeAxis(in.pitch);
    out.yaw = SanitizeAxis(in.yaw);
    out.roll = SanitizeAxis(in.roll);
    out.jump = (in.jump != 0u);
    out.boost = (in.boost != 0u);
    out.handbrake = (in.handbrake != 0u);
    out.use_item = (in.use_item != 0u);
    return out;
}

[[nodiscard]] inline rl::CarInput ToCarInputFromActionFloats(const float* act) noexcept {
    rl::CarInput out{};
    out.throttle = SanitizeAxis(act[0]);
    out.steer = SanitizeAxis(act[1]);
    out.pitch = SanitizeAxis(act[2]);
    out.yaw = SanitizeAxis(act[3]);
    out.roll = SanitizeAxis(act[4]);
    out.jump = (SanitizeFloat(act[5]) > 0.5f);
    out.boost = (SanitizeFloat(act[6]) > 0.5f);
    out.handbrake = (SanitizeFloat(act[7]) > 0.5f);
    out.use_item = false;
    return out;
}

[[nodiscard]] inline uint64_t SplitMix64Step(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

[[nodiscard]] inline uint32_t NextKickoffIndex(uint64_t& state) noexcept {
    return static_cast<uint32_t>(SplitMix64Step(state) % 5ULL);
}

[[nodiscard]] inline uint64_t SeedForEnv(uint32_t seed, uint32_t env_idx) noexcept {
    uint64_t s = (static_cast<uint64_t>(seed) << 32u) ^
                 (static_cast<uint64_t>(env_idx) + 1ULL) * 0x9E3779B97F4A7C15ULL;
    (void)SplitMix64Step(s);
    return s;
}

void BuildCanonicalObs(const rl::PhysicsWorld& world, uint8_t car_index, float* out_obs_52) noexcept {
    rl::nn::BuildCanonicalObs52(world, car_index, out_obs_52);
}

[[nodiscard]] inline float RandUnit(uint64_t& state) noexcept {
    return static_cast<float>(SplitMix64Step(state) >> 40u) * (1.0f / 16777216.0f);
}

[[nodiscard]] inline float RandRange(uint64_t& state, float lo, float hi) noexcept {
    return lo + (hi - lo) * RandUnit(state);
}

[[nodiscard]] inline float ComputeFieldDangerPotentialBlue(const rl::Vec3& ball_pos) noexcept {
    const float ny = std::clamp(ball_pos.y / rl::cfg::ARENA_EXTENT_Y, -1.0f, 1.0f);
    const float box = ny * ny * ny;
    const float center_w = 1.0f - 0.5f * std::clamp(std::fabs(ball_pos.x) / rl::cfg::ARENA_EXTENT_X, 0.0f, 1.0f);
    return 0.55f * ny + 0.45f * box * center_w;
}

[[nodiscard]] inline bool IsBallHeadingToGoal(
    const rl::Vec3& pos,
    const rl::Vec3& vel,
    float target_y,
    float dir_y,
    float min_vy,
    float max_t,
    float x_pad,
    float z_pad,
    float* out_t_hit) noexcept {
    if (vel.y * dir_y <= min_vy) {
        return false;
    }
    const float t_hit = (target_y - pos.y) / vel.y;
    if (!(t_hit > 0.0f && t_hit <= max_t)) {
        return false;
    }
    const float x_hit = pos.x + vel.x * t_hit;
    const float z_hit = std::max(
        rl::cfg::BALL_RADIUS,
        pos.z + vel.z * t_hit + 0.5f * rl::cfg::GRAVITY_Z * t_hit * t_hit);
    if (std::fabs(x_hit) <= rl::cfg::GOAL_HALF_WIDTH + x_pad &&
        z_hit <= rl::cfg::GOAL_HEIGHT + z_pad) {
        if (out_t_hit != nullptr) {
            *out_t_hit = t_hit;
        }
        return true;
    }
    return false;
}

// 4-mode GigaLearnCPP / RLGym WeightedSampleSetter for V4/V5 Open-Play Mastery:
//   V4 (`v5_mode=false`): 25% Kickoff, 45% Open-Play Ground, 15% Low-Boost, 15% Aerial
//   V5 (`v5_mode=true`):  20% Kickoff, 35% Open-Play Ground, 15% Low-Boost, 30% Aerial (40% goal-front high ball)
void ResetEnvV4(
    rl::PhysicsWorld& world,
    const rl::MatchConfig& match_cfg,
    uint8_t team_size,
    uint64_t& rng,
    std::array<std::array<float, 8>, RL_MAX_CARS>& prev_acts,
    std::array<uint8_t, RL_MAX_CARS>& touch_cd,
    V4EnvState& v4_st,
    bool v5_mode = false) noexcept {
    world.Reset(match_cfg);
    for (auto& a : prev_acts) {
        a.fill(0.0f);
    }
    touch_cd.fill(0u);
    v4_st = V4EnvState{};

    const float kickoff_thresh = v5_mode ? 0.20f : 0.25f;
    const float low_boost_lo = v5_mode ? 0.55f : 0.70f;
    const float aerial_lo = v5_mode ? 0.70f : 0.85f;

    const float mode_r = RandUnit(rng);
    if (mode_r < kickoff_thresh) {
        rl::SetupKickoff(world, team_size, NextKickoffIndex(rng));
        world.SyncSnapshots();
        v4_st.is_kickoff_ep = true;
        v4_st.prev_field_pot_blue = ComputeFieldDangerPotentialBlue(world.GetBall().pos);
        return;
    }

    const bool low_boost = (mode_r >= low_boost_lo && mode_r < aerial_lo);
    const bool aerial = (mode_r >= aerial_lo);

    // Randomize boost pad cooldowns so the bot learns to look at active pad states
    auto& pads = world.MutableBoostPads();
    const uint32_t num_cd = static_cast<uint32_t>(RandRange(rng, 2.0f, 10.0f));
    for (uint32_t k = 0; k < num_cd; ++k) {
        const size_t pi = static_cast<size_t>(SplitMix64Step(rng) % pads.size());
        pads[pi].is_active = false;
        pads[pi].cooldown_timer = RandRange(rng, 1.0f, pads[pi].is_large ? 9.0f : 3.5f);
    }

    // Place ball
    rl::Vec3 ball_pos{};
    rl::Vec3 ball_vel{};
    if (aerial) {
        if (v5_mode && RandUnit(rng) < 0.40f) {
            const float y_sign = (RandUnit(rng) < 0.5f) ? -1.0f : 1.0f;
            ball_pos = {RandRange(rng, -1600.0f, 1600.0f),
                        y_sign * RandRange(rng, 2200.0f, 3900.0f),
                        RandRange(rng, 350.0f, 1150.0f)};
            ball_vel = {RandRange(rng, -550.0f, 550.0f),
                        RandRange(rng, -550.0f, 550.0f),
                        RandRange(rng, -100.0f, 450.0f)};
        } else {
            ball_pos = {RandRange(rng, -2400.0f, 2400.0f),
                        RandRange(rng, -3200.0f, 3200.0f),
                        RandRange(rng, 260.0f, v5_mode ? 1150.0f : 1050.0f)};
            ball_vel = {RandRange(rng, -1100.0f, 1100.0f),
                        RandRange(rng, -1200.0f, 1200.0f),
                        RandRange(rng, -150.0f, 550.0f)};
        }
    } else {
        ball_pos = {RandRange(rng, -2800.0f, 2800.0f),
                    RandRange(rng, -3600.0f, 3600.0f),
                    RandRange(rng, rl::cfg::BALL_RADIUS, low_boost ? 280.0f : 520.0f)};
        ball_vel = {RandRange(rng, -1300.0f, 1300.0f),
                    RandRange(rng, -1400.0f, 1400.0f),
                    RandRange(rng, -200.0f, 350.0f)};
    }
    world.PlaceBall(ball_pos, ball_vel, {RandRange(rng, -3.0f, 3.0f), RandRange(rng, -3.0f, 3.0f), 0.0f});

    // Place cars cleanly on ground with varied speeds, headings, and boost amounts
    const uint8_t n_cars = world.NumCars();
    for (uint8_t c = 0; c < n_cars; ++c) {
        const bool is_blue = (world.GetCar(c).team == rl::Team::Blue);
        const float y_sign = is_blue ? -1.0f : 1.0f;

        rl::Vec3 car_pos{};
        for (int tries = 0; tries < 6; ++tries) {
            if (low_boost) {
                car_pos = {RandRange(rng, -3200.0f, 3200.0f),
                           y_sign * RandRange(rng, 600.0f, 4100.0f),
                           rl::cfg::CAR_RESTING_Z};
            } else if (aerial) {
                car_pos = {std::clamp(ball_pos.x + RandRange(rng, -1500.0f, 1500.0f), -3400.0f, 3400.0f),
                           std::clamp(ball_pos.y + y_sign * RandRange(rng, 500.0f, 1900.0f), -4400.0f, 4400.0f),
                           rl::cfg::CAR_RESTING_Z};
            } else {
                car_pos = {RandRange(rng, -3200.0f, 3200.0f),
                           RandRange(rng, -4100.0f, 4100.0f),
                           rl::cfg::CAR_RESTING_Z};
            }
            if (rl::Vec3::DistanceSq(car_pos, ball_pos) > 360.0f * 360.0f) {
                break;
            }
        }

        const float yaw_to_ball = std::atan2(ball_pos.y - car_pos.y, ball_pos.x - car_pos.x);
        const float yaw = yaw_to_ball + RandRange(rng, -1.4f, 1.4f);
        const float spd = RandRange(rng, 0.0f, low_boost ? 1400.0f : 1850.0f);
        const rl::Vec3 vel{std::cos(yaw) * spd, std::sin(yaw) * spd, 0.0f};
        world.PlaceCar(c, car_pos, rl::Quat::FromEuler(0.0f, yaw, 0.0f), vel, rl::Vec3::Zero());
        rl::CarState& mc = world.MutableCar(c);
        mc.boost = low_boost
            ? RandRange(rng, 0.0f, 15.0f)
            : (aerial ? RandRange(rng, v5_mode ? 45.0f : 40.0f, 100.0f) : RandRange(rng, 0.0f, 100.0f));
    }
    world.SyncSnapshots();
    v4_st.prev_field_pot_blue = ComputeFieldDangerPotentialBlue(world.GetBall().pos);
}

void BuildObs88AndUpdateOppTracker(
    const rl::PhysicsWorld& world,
    uint32_t cars_per_env,
    const std::array<std::array<float, 8>, RL_MAX_CARS>& prev_acts,
    const rl::BallPrediction& pred,
    V4EnvState& v4_st,
    float* out_env_obs_88) noexcept {
    for (uint32_t ci = 0; ci < cars_per_env && ci < RL_MAX_CARS; ++ci) {
        const rl::CarState& self = world.GetCar(static_cast<uint8_t>(ci));
        const rl::CarState* chosen_opp = rl::nn::FindClosestOpponent(world, self);
        const bool can_use_prev =
            (chosen_opp != nullptr) &&
            !chosen_opp->is_demolished &&
            (v4_st.has_opp_prev_vel[ci] != 0u) &&
            (v4_st.opp_prev_demo[ci] == 0u) &&
            (static_cast<int8_t>(chosen_opp->id) == v4_st.opp_prev_id[ci]);

        float* obs_dst = out_env_obs_88 + static_cast<size_t>(ci) * RL_OBS_DIM_V3;
        rl::nn::BuildCanonicalObs88(
            world,
            static_cast<uint8_t>(ci),
            prev_acts[ci].data(),
            pred,
            can_use_prev ? &v4_st.opp_prev_vel[ci] : nullptr,
            obs_dst);

        if (chosen_opp != nullptr && !chosen_opp->is_demolished) {
            v4_st.opp_prev_vel[ci] = chosen_opp->vel;
            v4_st.opp_prev_id[ci] = static_cast<int8_t>(chosen_opp->id);
            v4_st.opp_prev_demo[ci] = 0u;
            v4_st.has_opp_prev_vel[ci] = 1u;
        } else if (chosen_opp != nullptr) {
            v4_st.opp_prev_vel[ci] = rl::Vec3::Zero();
            v4_st.opp_prev_id[ci] = static_cast<int8_t>(chosen_opp->id);
            v4_st.opp_prev_demo[ci] = 1u;
            v4_st.has_opp_prev_vel[ci] = 0u;
        } else {
            v4_st.opp_prev_vel[ci] = rl::Vec3::Zero();
            v4_st.opp_prev_id[ci] = -1;
            v4_st.opp_prev_demo[ci] = 0u;
            v4_st.has_opp_prev_vel[ci] = 0u;
        }
    }
}

// GigaLearnCPP / Nexto / V4.2 Anti-Farming Substep Reward Accumulation
void AccumulateV4Rewards(
    const RLBatchConfig& cfg,
    const RLV4RewardWeights& rw,
    RLV4Stats& stats,
    const rl::PhysicsWorld& world,
    uint32_t cars_per_env,
    uint32_t episode_ticks,
    const rl::Vec3& pre_ball_pos,
    const rl::Vec3& pre_ball_vel,
    const std::array<float, RL_MAX_CARS>& pre_boost,
    float inv_skip,
    std::array<uint8_t, RL_MAX_CARS>& touch_cd,
    V4EnvState& v4_st,
    std::array<float, RL_MAX_CARS>& rewards,
    bool v5_mode = false) noexcept {
    const rl::StepEvents& ev = world.LastStepEvents();
    const rl::BallState& ball = world.GetBall();
    const rl::Vec3 ball_dv = ball.vel - pre_ball_vel;
    const float ball_dv_mag = ball_dv.Length();

    const uint8_t n_touches = std::min<uint8_t>(
        ev.num_ball_touches, static_cast<uint8_t>(ev.ball_touches.size()));
    const uint8_t n_demos = std::min<uint8_t>(
        ev.num_demos, static_cast<uint8_t>(ev.demos.size()));
    const uint8_t n_pickups = std::min<uint8_t>(
        ev.num_boost_pickups, static_cast<uint8_t>(ev.boost_pickups.size()));

    if (v4_st.ticks_since_touch < 1000000u) {
        ++v4_st.ticks_since_touch;
    }

    // 0. Zero-sum Field Danger Potential delta (and optional danger-zone pressure)
    const float pot_now_blue = ComputeFieldDangerPotentialBlue(ball.pos);
    const float pot_delta_blue = pot_now_blue - v4_st.prev_field_pot_blue;
    v4_st.prev_field_pot_blue = pot_now_blue;
    const float ny_blue = std::clamp(ball.pos.y / rl::cfg::ARENA_EXTENT_Y, -1.0f, 1.0f);
    const float box_blue = ny_blue * ny_blue * ny_blue;

    std::array<float, RL_MAX_CARS> c2b_raw{};
    std::array<float, RL_MAX_CARS> pickup_raw{};
    std::array<float, RL_MAX_CARS> zs_event_raw{};

    for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
        if (touch_cd[c] > 0u) {
            --touch_cd[c];
        }
        if (v4_st.shot_cd[c] > 0u) {
            --v4_st.shot_cd[c];
        }
        if (v4_st.save_cd[c] > 0u) {
            --v4_st.save_cd[c];
        }
        if (v4_st.aerial_cd[c] > 0u) {
            --v4_st.aerial_cd[c];
        }
        if (v4_st.flip_cd[c] > 0u) {
            --v4_st.flip_cd[c];
        }

        const rl::CarState& car = world.GetCar(static_cast<uint8_t>(c));
        const float team_sign = (car.team == rl::Team::Blue) ? 1.0f : -1.0f;
        float r = 0.0f;

        const rl::Vec3 opp_goal{
            0.0f,
            (car.team == rl::Team::Blue) ? rl::cfg::ARENA_EXTENT_Y : -rl::cfg::ARENA_EXTENT_Y,
            0.0f
        };
        const rl::Vec3 dir_b2g = (opp_goal - ball.pos).NormalizedSafe();

        // 1. VelocityBallToGoal + FieldDangerPotential delta (both naturally zero-sum)
        r += cfg.w_ball_vel_to_goal * (ball.vel.Dot(dir_b2g) / rl::cfg::CAR_MAX_SPEED) * inv_skip;
        r += rw.w_field_pos_delta * (pot_delta_blue * team_sign);
        if (rw.w_danger_zone > 0.0f) {
            r += rw.w_danger_zone * (box_blue * team_sign) * inv_skip;
        }

        // 2. Closing speed toward ball (disabled inside 320 uu to prevent nose-gluing!)
        //    Bonus when closing > 1450 uu/s (requires boost spending or flipping!)
        if (!car.is_demolished) {
            const rl::Vec3 to_ball = ball.pos - car.pos;
            const float dist = to_ball.Length();
            if (dist > 320.0f) {
                const rl::Vec3 dir_c2b = to_ball / dist;
                const float approach = car.vel.Dot(dir_c2b);
                float spd_r = approach / rl::cfg::CAR_MAX_SPEED;
                if (approach > 1450.0f) {
                    spd_r += 0.35f * ((approach - 1450.0f) / (rl::cfg::CAR_MAX_SPEED - 1450.0f));
                }
                c2b_raw[c] = cfg.w_car_to_ball * spd_r * inv_skip;
            }
            // Light SaveBoost sqrt potential (values 0->35 steep, spending 100->40 cheap)
            r += 0.002f * std::sqrt(std::max(0.0f, car.boost) * 0.01f) * inv_skip;

            // V4.3 Smart Flip / Dodge reward (strict zero-sum, anti-farming):
            //   Triggers ONCE on false -> true transition of car.has_flipped,
            //   requires speed > 900 uu/s, heading within ~44 deg of ball,
            //   either close strike (< 750 uu) or speedflip approach (1400..4500 uu),
            //   with 2.0s (240-tick) cooldown.
            const uint8_t cur_flipped = car.has_flipped ? 1u : 0u;
            if (rw.w_smart_flip > 0.0f && cur_flipped && !v4_st.prev_has_flipped[c] && v4_st.flip_cd[c] == 0u) {
                const float spd = car.vel.Length();
                if (spd > 900.0f && dist > 1.0f) {
                    const float align = car.vel.Dot(to_ball) / (spd * dist);
                    const bool in_strike = (dist < 750.0f);
                    const bool in_approach = (dist > 1400.0f && dist < 4500.0f);
                    if (align > 0.72f && (in_strike || in_approach)) {
                        const float mult = in_strike ? 1.25f : 1.0f;
                        zs_event_raw[c] += rw.w_smart_flip * mult * align;
                        v4_st.flip_cd[c] = 240u;
                        ++stats.smart_flips;
                    }
                }
            }
            v4_st.prev_has_flipped[c] = cur_flipped;
        }

        // 3. TouchVelChangeReward + V4.2 Match Indicators (Shot, Save/Epic Save, Aerial Hit, First Touch)
        bool touched_by_car = false;
        for (uint8_t t = 0; t < n_touches; ++t) {
            if (ev.ball_touches[t].car_id == car.id) {
                touched_by_car = true;
                break;
            }
        }
        if (touched_by_car) {
            // 3a. TouchVelChange (NO 0.5 base floor!) + Flip/Aerial bonus + 18-tick (0.15s) cooldown
            if (touch_cd[c] == 0u && ball_dv_mag > 60.0f) {
                const float norm_dv = std::min(2.5f, ball_dv_mag / rl::cfg::CAR_MAX_SPEED);
                const float air_z = std::clamp(ball.pos.z / 500.0f, 0.0f, 1.0f);
                const float flip_mult = car.has_flipped ? 1.5f : 0.0f;
                const float mech_mult = 1.0f + flip_mult + 0.6f * air_z;
                const float toward_goal = std::max(0.0f, ball_dv.Dot(dir_b2g) / rl::cfg::CAR_MAX_SPEED);
                r += cfg.w_touch * (norm_dv * mech_mult + 0.5f * toward_goal);
                touch_cd[c] = 18u;
            }

            // 3b. First Touch on Kickoff (zero-sum, once per kickoff, <= 3.5s)
            if (rw.w_first_touch > 0.0f && v4_st.is_kickoff_ep &&
                !v4_st.first_touch_awarded && episode_ticks <= 420u && ball_dv_mag > 200.0f) {
                v4_st.first_touch_awarded = true;
                zs_event_raw[c] += rw.w_first_touch;
                ++stats.first_touches;
            }

            // 3c. Shot on Goal (zero-sum; requires !pre_on_target + 1.5s cooldown)
            if (rw.w_shot > 0.0f && v4_st.shot_cd[c] == 0u) {
                const float target_y =
                    (car.team == rl::Team::Blue) ? rl::cfg::ARENA_EXTENT_Y : -rl::cfg::ARENA_EXTENT_Y;
                const float dir_y = team_sign;
                const bool pre_on_target = IsBallHeadingToGoal(
                    pre_ball_pos, pre_ball_vel, target_y, dir_y, 350.0f, 3.0f, 180.0f, 160.0f, nullptr);
                const bool post_on_target = IsBallHeadingToGoal(
                    ball.pos, ball.vel, target_y, dir_y, 450.0f, 3.0f, 180.0f, 160.0f, nullptr);
                if (!pre_on_target && post_on_target) {
                    zs_event_raw[c] += rw.w_shot;
                    v4_st.shot_cd[c] = 180u;
                    ++stats.shots;
                }
            }

            // 3d. Save & Epic Save (zero-sum; anti-self-save + 2.0s cooldown)
            const bool opponent_scored_this_step =
                (ev.goal_scored && ev.scoring_team != car.team);
            if (rw.w_save > 0.0f && v4_st.save_cd[c] == 0u && !opponent_scored_this_step) {
                const float own_y =
                    (car.team == rl::Team::Blue) ? -rl::cfg::ARENA_EXTENT_Y : rl::cfg::ARENA_EXTENT_Y;
                const float defend_dir_y = -team_sign;
                const bool self_save =
                    v4_st.has_prev_touch &&
                    (v4_st.last_touch_team == static_cast<uint8_t>(car.team)) &&
                    (v4_st.ticks_since_touch < 42u);
                float t_in = 0.0f;
                if (!self_save && IsBallHeadingToGoal(
                        pre_ball_pos, pre_ball_vel, own_y, defend_dir_y, 250.0f, 2.2f, 140.0f, 140.0f, &t_in)) {
                    bool deflected =
                        (ball.vel.y * defend_dir_y < pre_ball_vel.y * defend_dir_y - 200.0f) ||
                        (ball.vel.y * (-defend_dir_y) > 0.0f);
                    if (!deflected && ball.vel.y * defend_dir_y > 1e-3f) {
                        const float t_post = (own_y - ball.pos.y) / ball.vel.y;
                        if (t_post > 0.0f) {
                            const float x_post = ball.pos.x + ball.vel.x * t_post;
                            if (std::fabs(x_post) > rl::cfg::GOAL_HALF_WIDTH + 160.0f) {
                                deflected = true;
                            }
                        }
                    }
                    if (deflected) {
                        const bool is_epic =
                            (std::fabs(pre_ball_pos.y - own_y) <= 1350.0f || t_in <= 0.65f);
                        zs_event_raw[c] += rw.w_save * (is_epic ? 1.35f : 1.0f);
                        v4_st.save_cd[c] = 240u;
                        ++stats.saves;
                        if (is_epic) {
                            ++stats.epic_saves;
                        }
                    }
                }
            }

            // 3e. Aerial Hit (zero-sum; airborne z >= 300, ball z >= 280, dv > 120, 1.5s cooldown)
            if (rw.w_aerial_hit > 0.0f && v4_st.aerial_cd[c] == 0u &&
                !car.on_ground && car.wheels_on_ground == 0u &&
                car.pos.z >= 300.0f && ball.pos.z >= 280.0f && ball_dv_mag > 120.0f) {
                zs_event_raw[c] += rw.w_aerial_hit;
                v4_st.aerial_cd[c] = 180u;
                ++stats.aerial_hits;
            }
        }

        // 4. Demos
        for (uint8_t d = 0; d < n_demos; ++d) {
            if (ev.demos[d].attacker_id == car.id) {
                r += cfg.w_demo;
                ++stats.demos;
            }
            if (ev.demos[d].victim_id == car.id) {
                r -= cfg.w_demo;
            }
        }

        // 5. Boost pickups scaled by tank emptiness (huge when empty, tiny when nearly full)
        for (uint8_t p = 0; p < n_pickups; ++p) {
            if (ev.boost_pickups[p].car_id == car.id) {
                const float empty_frac = std::clamp(1.0f - pre_boost[c] * 0.01f, 0.0f, 1.0f);
                const float pad_w = ev.boost_pickups[p].is_large ? 1.0f : 0.35f;
                const float low_boost_mult = (v5_mode && pre_boost[c] < 35.0f) ? 2.0f : 1.0f;
                pickup_raw[c] += cfg.w_boost_pickup * pad_w * (0.4f + 0.6f * empty_frac) * low_boost_mult;
                ++stats.boost_pickups;
            }
        }

        // 6. Goal reward with shot-speed bonus
        if (ev.goal_scored) {
            const float spd_bonus = 1.0f + 0.35f * std::min(1.5f, ball.vel.Length() / 3000.0f);
            r += ((ev.scoring_team == car.team) ? cfg.w_goal : -cfg.w_goal) * spd_bonus;
        }

        rewards[c] += r;
    }

    if (ev.goal_scored) {
        if (ev.scoring_team == rl::Team::Blue) {
            ++stats.goals_blue;
        } else {
            ++stats.goals_orange;
        }
    }

    if (n_touches > 0u) {
        v4_st.has_prev_touch = true;
        v4_st.last_touch_team = static_cast<uint8_t>(ev.ball_touches[n_touches - 1u].team);
        v4_st.ticks_since_touch = 0u;
    }

    // Apply zero-sum opponent subtraction:
    //   - car_to_ball and boost pickups: opponent_scale = 0.5
    //   - match indicator events (shot, save, aerial, first_touch): opponent_scale = 1.0 (strict zero-sum!)
    for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
        const rl::Team my_team = world.GetCar(static_cast<uint8_t>(c)).team;
        float opp_c2b = 0.0f;
        float opp_pick = 0.0f;
        float opp_zs = 0.0f;
        uint32_t opp_n = 0u;
        for (uint32_t o = 0; o < cars_per_env && o < RL_MAX_CARS; ++o) {
            if (world.GetCar(static_cast<uint8_t>(o)).team != my_team) {
                opp_c2b += c2b_raw[o];
                opp_pick += pickup_raw[o];
                opp_zs += zs_event_raw[o];
                ++opp_n;
            }
        }
        const float inv_opp = (opp_n > 0u) ? (1.0f / static_cast<float>(opp_n)) : 0.0f;
        const float inv_opp_half = 0.5f * inv_opp;
        rewards[c] += (c2b_raw[c] - opp_c2b * inv_opp_half)
                    + (pickup_raw[c] - opp_pick * inv_opp_half)
                    + (zs_event_raw[c] - opp_zs * inv_opp);
    }
}

int32_t BatchResetV4V5(RLBatchEnv* b, float* out_obs_f32, bool v5_mode) noexcept {
    if (b == nullptr || out_obs_f32 == nullptr) {
        return -1;
    }
    const uint32_t num_envs = b->cfg.num_envs;
    struct ResetCtx {
        RLBatchEnv* b;
        float* out_obs;
        bool v5_mode;
    } ctx{b, out_obs_f32, v5_mode};
    b->pool->ParallelFor(num_envs, [](uint32_t begin, uint32_t end, void* raw_ctx) {
        auto* c = static_cast<ResetCtx*>(raw_ctx);
        RLBatchEnv* env = c->b;
        const uint32_t cars_per_env = env->cars_per_env;
        const uint8_t team_size = static_cast<uint8_t>(env->cfg.team_size);
        const size_t obs_stride = c->v5_mode ? RL_OBS_DIM_V3 : RL_OBS_DIM_V2;
        for (uint32_t e = begin; e < end; ++e) {
            env->rng_states[e] = SeedForEnv(env->cfg.seed, e);
            env->episode_ticks[e] = 0u;
            env->v4_env_stats[e] = RLV4Stats{};
            rl::PhysicsWorld& world = *env->worlds[e];
            ResetEnvV4(world, env->match_cfg, team_size, env->rng_states[e],
                       env->prev_acts[e], env->touch_cooldowns[e], env->v4_states[e], c->v5_mode);
            for (uint32_t ci = 0; ci < cars_per_env && ci < RL_MAX_CARS; ++ci) {
                env->bots[e][ci].Reset();
            }
            env->predictors[e].Invalidate();
            float* env_obs = c->out_obs + static_cast<size_t>(e) * cars_per_env * obs_stride;
            if (c->v5_mode) {
                env->predictors[e].Update(world, rl::HeatseekerState{}, rl::cfg::BALL_PREDICTION_STEPS);
                BuildObs88AndUpdateOppTracker(
                    world, cars_per_env, env->prev_acts[e],
                    env->predictors[e].GetPrediction(), env->v4_states[e], env_obs);
            } else {
                for (uint32_t ci = 0; ci < cars_per_env; ++ci) {
                    float* obs_dst = env_obs + static_cast<size_t>(ci) * RL_OBS_DIM_V2;
                    rl::nn::BuildCanonicalObs64(
                        world, static_cast<uint8_t>(ci), env->prev_acts[e][ci].data(), obs_dst);
                }
            }
        }
    }, &ctx);
    return 0;
}

int32_t BatchStepV4V5(
    RLBatchEnv* b,
    const float* actions_f32,
    float* out_obs_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32,
    bool v5_mode) noexcept {
    if (b == nullptr || actions_f32 == nullptr || out_obs_f32 == nullptr ||
        out_rewards_f32 == nullptr || out_dones_u8 == nullptr) {
        return -1;
    }

    struct StepV4Ctx {
        RLBatchEnv* b;
        const float* actions;
        float* out_obs;
        float* out_rew;
        uint8_t* out_done;
        float* out_info;
        bool v5_mode;
    } ctx{b, actions_f32, out_obs_f32, out_rewards_f32, out_dones_u8, out_info_f32, v5_mode};

    b->pool->ParallelFor(b->cfg.num_envs, [](uint32_t begin, uint32_t end, void* raw_ctx) {
        auto* ctxp = static_cast<StepV4Ctx*>(raw_ctx);
        RLBatchEnv* env = ctxp->b;
        const uint32_t cars_per_env = env->cars_per_env;
        const uint32_t tick_skip = env->cfg.tick_skip;
        const uint32_t max_ticks = env->cfg.max_episode_ticks;
        const uint8_t team_size = static_cast<uint8_t>(env->cfg.team_size);
        const float inv_skip = 1.0f / static_cast<float>(tick_skip);
        const size_t obs_stride = ctxp->v5_mode ? RL_OBS_DIM_V3 : RL_OBS_DIM_V2;

        for (uint32_t e = begin; e < end; ++e) {
            rl::PhysicsWorld& world = *env->worlds[e];
            for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                const float* act = ctxp->actions +
                                   (static_cast<size_t>(e) * cars_per_env + c) * RL_ACT_CHANNELS;
                for (int k = 0; k < 8; ++k) {
                    env->prev_acts[e][c][static_cast<size_t>(k)] = SanitizeAxis(act[k]);
                }
                world.SetCarInput(static_cast<uint8_t>(c), ToCarInputFromActionFloats(act));
            }

            std::array<float, RL_MAX_CARS> rewards{};
            bool goal_scored = false;
            rl::Team scoring_team = rl::Team::Blue;
            uint32_t accum_pickups = 0u;

            for (uint32_t sub = 0; sub < tick_skip; ++sub) {
                const rl::Vec3 pre_ball_pos = world.GetBall().pos;
                const rl::Vec3 pre_ball_vel = world.GetBall().vel;
                std::array<float, RL_MAX_CARS> pre_boost{};
                for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                    pre_boost[c] = world.GetCar(static_cast<uint8_t>(c)).boost;
                }

                world.Step(rl::cfg::DT);
                ++env->episode_ticks[e];

                const rl::StepEvents& ev = world.LastStepEvents();
                accum_pickups += ev.num_boost_pickups;
                AccumulateV4Rewards(env->cfg, env->v4_rw, env->v4_env_stats[e], world, cars_per_env,
                                    env->episode_ticks[e], pre_ball_pos, pre_ball_vel, pre_boost,
                                    inv_skip, env->touch_cooldowns[e], env->v4_states[e], rewards,
                                    ctxp->v5_mode);

                if (ev.goal_scored) {
                    goal_scored = true;
                    scoring_team = ev.scoring_team;
                    break;
                }
                if (env->episode_ticks[e] >= max_ticks) {
                    break;
                }
            }

            const bool timed_out = (!goal_scored && env->episode_ticks[e] >= max_ticks);
            const uint8_t done = goal_scored ? 1u : (timed_out ? 2u : 0u);
            ctxp->out_done[e] = done;

            for (uint32_t c = 0; c < cars_per_env; ++c) {
                ctxp->out_rew[static_cast<size_t>(e) * cars_per_env + c] = SanitizeFloat(rewards[c]);
            }

            if (ctxp->out_info != nullptr) {
                float* info = ctxp->out_info + static_cast<size_t>(e) * 4u;
                info[0] = (goal_scored && scoring_team == rl::Team::Blue) ? 1.0f : 0.0f;
                info[1] = (goal_scored && scoring_team == rl::Team::Orange) ? 1.0f : 0.0f;
                info[2] = SanitizeFloat(world.GetBall().vel.Length());
                info[3] = static_cast<float>(accum_pickups);
            }

            if (done != 0u) {
                ResetEnvV4(world, env->match_cfg, team_size, env->rng_states[e],
                           env->prev_acts[e], env->touch_cooldowns[e], env->v4_states[e], ctxp->v5_mode);
                env->episode_ticks[e] = 0u;
                for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                    env->bots[e][c].Reset();
                }
                env->predictors[e].Invalidate();
            }

            float* env_obs = ctxp->out_obs + static_cast<size_t>(e) * cars_per_env * obs_stride;
            if (ctxp->v5_mode) {
                env->predictors[e].Update(world, rl::HeatseekerState{}, rl::cfg::BALL_PREDICTION_STEPS);
                BuildObs88AndUpdateOppTracker(
                    world, cars_per_env, env->prev_acts[e],
                    env->predictors[e].GetPrediction(), env->v4_states[e], env_obs);
            } else {
                for (uint32_t c = 0; c < cars_per_env; ++c) {
                    float* obs_dst = env_obs + static_cast<size_t>(c) * RL_OBS_DIM_V2;
                    rl::nn::BuildCanonicalObs64(
                        world, static_cast<uint8_t>(c), env->prev_acts[e][c].data(), obs_dst);
                }
            }
        }
    }, &ctx);
    return 0;
}

int32_t BatchStepScriptedV4V5(
    RLBatchEnv* b,
    const float* slot0_actions_f32,
    uint8_t opp_difficulty,
    float* out_obs_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32,
    bool v5_mode) noexcept {
    if (b == nullptr || b->cars_per_env < 2u || slot0_actions_f32 == nullptr ||
        out_obs_f32 == nullptr || out_rewards_f32 == nullptr || out_dones_u8 == nullptr) {
        return -1;
    }

    const auto opp_diff = static_cast<rl::BotDifficulty>(
        std::min<uint8_t>(opp_difficulty, static_cast<uint8_t>(rl::BotDifficulty::SSL)));

    struct StepScrV4Ctx {
        RLBatchEnv* b;
        const float* slot0_actions;
        rl::BotDifficulty opp_diff;
        float* out_obs;
        float* out_rew;
        uint8_t* out_done;
        float* out_info;
        bool v5_mode;
    } ctx{b, slot0_actions_f32, opp_diff, out_obs_f32, out_rewards_f32, out_dones_u8, out_info_f32, v5_mode};

    b->pool->ParallelFor(b->cfg.num_envs, [](uint32_t begin, uint32_t end, void* raw_ctx) {
        auto* ctxp = static_cast<StepScrV4Ctx*>(raw_ctx);
        RLBatchEnv* env = ctxp->b;
        const uint32_t cars_per_env = env->cars_per_env;
        const uint32_t tick_skip = env->cfg.tick_skip;
        const uint32_t max_ticks = env->cfg.max_episode_ticks;
        const uint8_t team_size = static_cast<uint8_t>(env->cfg.team_size);
        const float inv_skip = 1.0f / static_cast<float>(tick_skip);
        const size_t obs_stride = ctxp->v5_mode ? RL_OBS_DIM_V3 : RL_OBS_DIM_V2;

        for (uint32_t e = begin; e < end; ++e) {
            rl::PhysicsWorld& world = *env->worlds[e];
            const float* act0 = ctxp->slot0_actions + static_cast<size_t>(e) * RL_ACT_CHANNELS;
            for (int k = 0; k < 8; ++k) {
                env->prev_acts[e][0][static_cast<size_t>(k)] = SanitizeAxis(act0[k]);
            }
            const rl::CarInput ext_s0 = ToCarInputFromActionFloats(act0);

            std::array<float, RL_MAX_CARS> rewards{};
            bool goal_scored = false;
            rl::Team scoring_team = rl::Team::Blue;
            uint32_t accum_pickups = 0u;

            for (uint32_t sub = 0; sub < tick_skip; ++sub) {
                const rl::Vec3 pre_ball_pos = world.GetBall().pos;
                const rl::Vec3 pre_ball_vel = world.GetBall().vel;
                std::array<float, RL_MAX_CARS> pre_boost{};
                for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                    pre_boost[c] = world.GetCar(static_cast<uint8_t>(c)).boost;
                }

                rl::MatchState ms{};
                ms.phase = rl::MatchPhase::ActivePlay;
                env->predictors[e].Update(world, ms.heatseeker);
                const rl::BallPrediction& pred = env->predictors[e].GetPrediction();

                world.SetCarInput(0u, ext_s0);
                const rl::CarInput o_in = env->bots[e][1].ComputeInput(1u, world, ms, pred, ctxp->opp_diff);
                world.SetCarInput(1u, o_in);

                world.Step(rl::cfg::DT);
                ++env->episode_ticks[e];

                const rl::StepEvents& ev = world.LastStepEvents();
                accum_pickups += ev.num_boost_pickups;
                AccumulateV4Rewards(env->cfg, env->v4_rw, env->v4_env_stats[e], world, cars_per_env,
                                    env->episode_ticks[e], pre_ball_pos, pre_ball_vel, pre_boost,
                                    inv_skip, env->touch_cooldowns[e], env->v4_states[e], rewards,
                                    ctxp->v5_mode);

                if (ev.goal_scored) {
                    goal_scored = true;
                    scoring_team = ev.scoring_team;
                    break;
                }
                if (env->episode_ticks[e] >= max_ticks) {
                    break;
                }
            }

            const bool timed_out = (!goal_scored && env->episode_ticks[e] >= max_ticks);
            const uint8_t done = goal_scored ? 1u : (timed_out ? 2u : 0u);
            ctxp->out_done[e] = done;

            for (uint32_t c = 0; c < cars_per_env; ++c) {
                ctxp->out_rew[static_cast<size_t>(e) * cars_per_env + c] = SanitizeFloat(rewards[c]);
            }

            if (ctxp->out_info != nullptr) {
                float* info = ctxp->out_info + static_cast<size_t>(e) * 4u;
                info[0] = (goal_scored && scoring_team == rl::Team::Blue) ? 1.0f : 0.0f;
                info[1] = (goal_scored && scoring_team == rl::Team::Orange) ? 1.0f : 0.0f;
                info[2] = SanitizeFloat(world.GetBall().vel.Length());
                info[3] = static_cast<float>(accum_pickups);
            }

            if (done != 0u) {
                ResetEnvV4(world, env->match_cfg, team_size, env->rng_states[e],
                           env->prev_acts[e], env->touch_cooldowns[e], env->v4_states[e], ctxp->v5_mode);
                env->episode_ticks[e] = 0u;
                for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                    env->bots[e][c].Reset();
                }
                env->predictors[e].Invalidate();
            }

            float* env_obs = ctxp->out_obs + static_cast<size_t>(e) * cars_per_env * obs_stride;
            if (ctxp->v5_mode) {
                env->predictors[e].Update(world, rl::HeatseekerState{}, rl::cfg::BALL_PREDICTION_STEPS);
                BuildObs88AndUpdateOppTracker(
                    world, cars_per_env, env->prev_acts[e],
                    env->predictors[e].GetPrediction(), env->v4_states[e], env_obs);
            } else {
                for (uint32_t c = 0; c < cars_per_env; ++c) {
                    float* obs_dst = env_obs + static_cast<size_t>(c) * RL_OBS_DIM_V2;
                    rl::nn::BuildCanonicalObs64(
                        world, static_cast<uint8_t>(c), env->prev_acts[e][c].data(), obs_dst);
                }
            }
        }
    }, &ctx);
    return 0;
}

// 4-mode V6 Curriculum State Setter:
//   25% Kickoff | 30% Open-Play Ground | 20% Low-Boost & Pad Routing | 25% Aerial / High-Ball / Save-Shot
void ResetEnvV6(
    rl::PhysicsWorld& world,
    const rl::MatchConfig& match_cfg,
    uint8_t team_size,
    uint64_t& rng,
    std::array<std::array<float, 8>, RL_MAX_CARS>& prev_acts,
    std::array<uint8_t, RL_MAX_CARS>& touch_cd,
    V4EnvState& v4_st) noexcept {
    world.Reset(match_cfg);
    for (auto& a : prev_acts) {
        a.fill(0.0f);
    }
    touch_cd.fill(0u);
    v4_st = V4EnvState{};

    const float mode_r = RandUnit(rng);
    if (mode_r < 0.25f) {
        rl::SetupKickoff(world, team_size, NextKickoffIndex(rng));
        world.SyncSnapshots();
        v4_st.is_kickoff_ep = true;
        v4_st.prev_field_pot_blue = ComputeFieldDangerPotentialBlue(world.GetBall().pos);
        return;
    }

    const bool low_boost = (mode_r >= 0.55f && mode_r < 0.75f);
    const bool aerial = (mode_r >= 0.75f);

    // Randomize boost pad cooldowns so the bot learns to use pad timers [90..95] and small pads [88..89]
    auto& pads = world.MutableBoostPads();
    const uint32_t num_cd = static_cast<uint32_t>(RandRange(rng, 2.0f, 10.0f));
    for (uint32_t k = 0; k < num_cd; ++k) {
        const size_t pi = static_cast<size_t>(SplitMix64Step(rng) % pads.size());
        pads[pi].is_active = false;
        pads[pi].cooldown_timer = RandRange(rng, 1.0f, pads[pi].is_large ? 9.0f : 3.5f);
    }

    rl::Vec3 ball_pos{};
    rl::Vec3 ball_vel{};
    if (aerial) {
        if (RandUnit(rng) < 0.45f) {
            // Goal-front high ball / save-shot scenario
            const float y_sign = (RandUnit(rng) < 0.5f) ? -1.0f : 1.0f;
            ball_pos = {RandRange(rng, -1600.0f, 1600.0f),
                        y_sign * RandRange(rng, 2200.0f, 3900.0f),
                        RandRange(rng, 350.0f, 1150.0f)};
            ball_vel = {RandRange(rng, -550.0f, 550.0f),
                        RandRange(rng, -600.0f, 600.0f),
                        RandRange(rng, -100.0f, 450.0f)};
        } else {
            ball_pos = {RandRange(rng, -2400.0f, 2400.0f),
                        RandRange(rng, -3200.0f, 3200.0f),
                        RandRange(rng, 260.0f, 1150.0f)};
            ball_vel = {RandRange(rng, -1100.0f, 1100.0f),
                        RandRange(rng, -1200.0f, 1200.0f),
                        RandRange(rng, -150.0f, 550.0f)};
        }
    } else {
        ball_pos = {RandRange(rng, -2800.0f, 2800.0f),
                    RandRange(rng, -3600.0f, 3600.0f),
                    RandRange(rng, rl::cfg::BALL_RADIUS, low_boost ? 280.0f : 520.0f)};
        ball_vel = {RandRange(rng, -1300.0f, 1300.0f),
                    RandRange(rng, -1400.0f, 1400.0f),
                    RandRange(rng, -200.0f, 350.0f)};
    }
    world.PlaceBall(ball_pos, ball_vel, {RandRange(rng, -3.0f, 3.0f), RandRange(rng, -3.0f, 3.0f), 0.0f});

    const uint8_t n_cars = world.NumCars();
    for (uint8_t c = 0; c < n_cars; ++c) {
        const bool is_blue = (world.GetCar(c).team == rl::Team::Blue);
        const float y_sign = is_blue ? -1.0f : 1.0f;

        rl::Vec3 car_pos{};
        for (int tries = 0; tries < 6; ++tries) {
            if (low_boost) {
                car_pos = {RandRange(rng, -3200.0f, 3200.0f),
                           y_sign * RandRange(rng, 600.0f, 4100.0f),
                           rl::cfg::CAR_RESTING_Z};
            } else if (aerial) {
                car_pos = {std::clamp(ball_pos.x + RandRange(rng, -1500.0f, 1500.0f), -3400.0f, 3400.0f),
                           std::clamp(ball_pos.y + y_sign * RandRange(rng, 500.0f, 1900.0f), -4400.0f, 4400.0f),
                           rl::cfg::CAR_RESTING_Z};
            } else {
                car_pos = {RandRange(rng, -3200.0f, 3200.0f),
                           RandRange(rng, -4100.0f, 4100.0f),
                           rl::cfg::CAR_RESTING_Z};
            }
            if (rl::Vec3::DistanceSq(car_pos, ball_pos) > 360.0f * 360.0f) {
                break;
            }
        }

        const float yaw_to_ball = std::atan2(ball_pos.y - car_pos.y, ball_pos.x - car_pos.x);
        const float yaw = yaw_to_ball + RandRange(rng, -1.4f, 1.4f);
        const float spd = RandRange(rng, 0.0f, low_boost ? 1400.0f : 1850.0f);
        const rl::Vec3 vel{std::cos(yaw) * spd, std::sin(yaw) * spd, 0.0f};
        world.PlaceCar(c, car_pos, rl::Quat::FromEuler(0.0f, yaw, 0.0f), vel, rl::Vec3::Zero());
        rl::CarState& mc = world.MutableCar(c);
        mc.boost = low_boost
            ? RandRange(rng, 0.0f, 20.0f)
            : (aerial ? RandRange(rng, 45.0f, 100.0f) : RandRange(rng, 0.0f, 100.0f));
    }
    world.SyncSnapshots();
    v4_st.prev_field_pot_blue = ComputeFieldDangerPotentialBlue(world.GetBall().pos);
}

void BuildObs104MasksAndUpdateOppTracker(
    const rl::PhysicsWorld& world,
    uint32_t cars_per_env,
    const std::array<std::array<float, 8>, RL_MAX_CARS>& prev_acts,
    const rl::BallPrediction& pred,
    V4EnvState& v4_st,
    float* out_env_obs_104,
    uint8_t* out_env_mask_90) noexcept {
    for (uint32_t ci = 0; ci < cars_per_env && ci < RL_MAX_CARS; ++ci) {
        const rl::CarState& self = world.GetCar(static_cast<uint8_t>(ci));
        const rl::CarState* chosen_opp = rl::nn::FindClosestOpponent(world, self);
        const bool can_use_prev =
            (chosen_opp != nullptr) &&
            !chosen_opp->is_demolished &&
            (v4_st.has_opp_prev_vel[ci] != 0u) &&
            (v4_st.opp_prev_demo[ci] == 0u) &&
            (static_cast<int8_t>(chosen_opp->id) == v4_st.opp_prev_id[ci]);

        float* obs_dst = out_env_obs_104 + static_cast<size_t>(ci) * RL_OBS_DIM_V4;
        rl::nn::BuildCanonicalObs104(
            world,
            static_cast<uint8_t>(ci),
            prev_acts[ci].data(),
            pred,
            can_use_prev ? &v4_st.opp_prev_vel[ci] : nullptr,
            obs_dst);

        if (out_env_mask_90 != nullptr) {
            uint8_t* mask_dst = out_env_mask_90 + static_cast<size_t>(ci) * RL_ACT_LOGITS_DIM_V2;
            const bool prev_jump = (prev_acts[ci][5] > 0.5f);
            rl::nn::ComputeActionMask90(self, prev_jump, mask_dst);
        }

        if (chosen_opp != nullptr && !chosen_opp->is_demolished) {
            v4_st.opp_prev_vel[ci] = chosen_opp->vel;
            v4_st.opp_prev_id[ci] = static_cast<int8_t>(chosen_opp->id);
            v4_st.opp_prev_demo[ci] = 0u;
            v4_st.has_opp_prev_vel[ci] = 1u;
        } else if (chosen_opp != nullptr) {
            v4_st.opp_prev_vel[ci] = rl::Vec3::Zero();
            v4_st.opp_prev_id[ci] = static_cast<int8_t>(chosen_opp->id);
            v4_st.opp_prev_demo[ci] = 1u;
            v4_st.has_opp_prev_vel[ci] = 0u;
        } else {
            v4_st.opp_prev_vel[ci] = rl::Vec3::Zero();
            v4_st.opp_prev_id[ci] = -1;
            v4_st.opp_prev_demo[ci] = 0u;
            v4_st.has_opp_prev_vel[ci] = 0u;
        }
    }
}

void AccumulateV6Rewards(
    const RLV6RewardWeights& rw,
    RLV6Stats& stats,
    const rl::PhysicsWorld& world,
    uint32_t cars_per_env,
    uint32_t episode_ticks,
    const std::array<std::array<float, 8>, RL_MAX_CARS>& cur_acts,
    const rl::Vec3& pre_ball_pos,
    const rl::Vec3& pre_ball_vel,
    const std::array<float, RL_MAX_CARS>& pre_boost,
    float inv_skip,
    std::array<uint8_t, RL_MAX_CARS>& touch_cd,
    V4EnvState& v4_st,
    std::array<float, RL_MAX_CARS>& rewards) noexcept {
    const rl::StepEvents& ev = world.LastStepEvents();
    const rl::BallState& ball = world.GetBall();
    const rl::Vec3 ball_dv = ball.vel - pre_ball_vel;
    const float ball_dv_mag = ball_dv.Length();

    const uint8_t n_touches = std::min<uint8_t>(
        ev.num_ball_touches, static_cast<uint8_t>(ev.ball_touches.size()));
    const uint8_t n_demos = std::min<uint8_t>(
        ev.num_demos, static_cast<uint8_t>(ev.demos.size()));
    const uint8_t n_pickups = std::min<uint8_t>(
        ev.num_boost_pickups, static_cast<uint8_t>(ev.boost_pickups.size()));

    if (v4_st.ticks_since_touch < 1000000u) {
        ++v4_st.ticks_since_touch;
    }

    const bool is_kickoff_live =
        v4_st.is_kickoff_ep && !ball.has_been_touched && episode_ticks < 360u;

    const float pot_now_blue = ComputeFieldDangerPotentialBlue(ball.pos);
    const float pot_delta_blue = pot_now_blue - v4_st.prev_field_pot_blue;
    v4_st.prev_field_pot_blue = pot_now_blue;

    std::array<float, RL_MAX_CARS> r_goal{};
    std::array<float, RL_MAX_CARS> r_field{};
    std::array<float, RL_MAX_CARS> r_b2g{};
    std::array<float, RL_MAX_CARS> raw_save_boost{};
    std::array<float, RL_MAX_CARS> raw_pickup{};
    std::array<float, RL_MAX_CARS> raw_speed{};
    std::array<float, RL_MAX_CARS> raw_c2b{};
    std::array<float, RL_MAX_CARS> r_hb_pen{};
    std::array<float, RL_MAX_CARS> raw_touch{};
    std::array<float, RL_MAX_CARS> raw_kickoff{};
    std::array<float, RL_MAX_CARS> raw_events{};
    std::array<float, RL_MAX_CARS> raw_flip{};

    // Kickoff Win bonus: within 1.5s (180 ticks) after First Touch, if ball enters opponent half (>600 uu)
    int8_t kickoff_win_team = -1;
    if (rw.w_kickoff_win > 0.0f && v4_st.is_kickoff_ep &&
        v4_st.first_touch_awarded && !v4_st.kickoff_win_awarded &&
        (episode_ticks <= v4_st.kickoff_ft_tick + 180u)) {
        if (ball.pos.y > 600.0f) {
            kickoff_win_team = 0; // Blue won kickoff
            v4_st.kickoff_win_awarded = true;
            ++stats.kickoff_wins;
        } else if (ball.pos.y < -600.0f) {
            kickoff_win_team = 1; // Orange won kickoff
            v4_st.kickoff_win_awarded = true;
            ++stats.kickoff_wins;
        }
    }

    for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
        if (touch_cd[c] > 0u) --touch_cd[c];
        if (v4_st.shot_cd[c] > 0u) --v4_st.shot_cd[c];
        if (v4_st.save_cd[c] > 0u) --v4_st.save_cd[c];
        if (v4_st.aerial_cd[c] > 0u) --v4_st.aerial_cd[c];
        if (v4_st.flip_cd[c] > 0u) --v4_st.flip_cd[c];

        const rl::CarState& car = world.GetCar(static_cast<uint8_t>(c));
        const float team_sign = (car.team == rl::Team::Blue) ? 1.0f : -1.0f;
        const rl::Vec3 opp_goal{0.0f, team_sign * rl::cfg::ARENA_EXTENT_Y, 0.0f};
        const rl::Vec3 own_goal{0.0f, -team_sign * (rl::cfg::ARENA_EXTENT_Y - 800.0f), 0.0f};
        const rl::Vec3 dir_b2g = (opp_goal - ball.pos).NormalizedSafe();

        // 1. VelocityBallToGoal (strictly signed) & FieldDangerPotentialDelta (telescoping)
        r_b2g[c] = rw.w_ball_vel_to_goal * (ball.vel.Dot(dir_b2g) / rl::cfg::CAR_MAX_SPEED) * inv_skip;
        r_field[c] = rw.w_field_pos_delta * (pot_delta_blue * team_sign);

        if (kickoff_win_team >= 0 && static_cast<uint8_t>(car.team) == static_cast<uint8_t>(kickoff_win_team)) {
            raw_kickoff[c] += rw.w_kickoff_win;
        }

        if (!car.is_demolished) {
            const rl::Vec3 to_ball = ball.pos - car.pos;
            const float dist = to_ball.Length();
            const float car_spd = car.vel.Length();

            // 2. Signed CarToBall (disabled inside 320 uu; 2.5x during kickoff)
            if (dist > 320.0f) {
                const rl::Vec3 dir_c2b = to_ball / dist;
                const float approach = car.vel.Dot(dir_c2b) / rl::cfg::CAR_MAX_SPEED;
                const float ko_mult = is_kickoff_live ? 2.5f : 1.0f;
                raw_c2b[c] = rw.w_car_to_ball * ko_mult * approach * inv_skip;
            }

            // 3. Signed SpeedMomentum (aligned toward ball if goal-side, else toward own goal)
            const bool is_goal_side = ((ball.pos.y - car.pos.y) * team_sign >= -200.0f);
            const rl::Vec3 target_pt = is_goal_side ? ball.pos : own_goal;
            const rl::Vec3 dir_target = (target_pt - car.pos).NormalizedSafe();
            const float signed_mom = std::clamp(car.vel.Dot(dir_target) / rl::cfg::CAR_MAX_SPEED, -1.0f, 1.0f);
            raw_speed[c] = rw.w_speed_momentum * signed_mom * inv_skip;

            // 4. Strict Zero-Sum SaveBoost (sqrt potential)
            raw_save_boost[c] = rw.w_save_boost * std::sqrt(std::max(0.0f, car.boost) * 0.01f) * inv_skip;

            // 5. Straight-line Handbrake Penalty (allows sharp powerslide turns |steer| >= 0.25)
            if (rw.w_straight_hb_pen > 0.0f && car.on_ground &&
                cur_acts[c][7] > 0.5f && std::fabs(cur_acts[c][1]) < 0.25f && car_spd > 200.0f) {
                r_hb_pen[c] = -rw.w_straight_hb_pen * inv_skip;
            }

            // 6. Smart Flip (strict zero-sum; only when boost < 65 OR kickoff OR strike < 650 uu)
            const uint8_t cur_flipped = car.has_flipped ? 1u : 0u;
            if (rw.w_smart_flip > 0.0f && cur_flipped && !v4_st.prev_has_flipped[c] && v4_st.flip_cd[c] == 0u) {
                if (car_spd > 900.0f && dist > 1.0f) {
                    const float align = car.vel.Dot(to_ball) / (car_spd * dist);
                    const bool in_strike = (dist < 650.0f);
                    const bool in_useful_approach =
                        (dist > 1200.0f && dist < 4500.0f && (car.boost < 65.0f || is_kickoff_live));
                    if (align > 0.72f && (in_strike || in_useful_approach)) {
                        const float mult = in_strike ? 1.25f : 1.0f;
                        raw_flip[c] += rw.w_smart_flip * mult * align;
                        v4_st.flip_cd[c] = 240u;
                        ++stats.smart_flips;
                    }
                }
            }
            v4_st.prev_has_flipped[c] = cur_flipped;
        }

        // 7. Ball Touch + Match Indicators
        bool touched_by_car = false;
        for (uint8_t t = 0; t < n_touches; ++t) {
            if (ev.ball_touches[t].car_id == car.id) {
                touched_by_car = true;
                break;
            }
        }
        if (touched_by_car) {
            if (touch_cd[c] == 0u && ball_dv_mag > 60.0f) {
                const float norm_dv = std::min(2.5f, ball_dv_mag / rl::cfg::CAR_MAX_SPEED);
                const float air_z = std::clamp(ball.pos.z / 500.0f, 0.0f, 1.0f);
                const float flip_mult = car.has_flipped ? 1.2f : 0.0f;
                const float mech_mult = 1.0f + flip_mult + 0.7f * air_z;
                const float toward_goal = std::max(0.0f, ball_dv.Dot(dir_b2g) / rl::cfg::CAR_MAX_SPEED);
                raw_touch[c] += rw.w_touch * (norm_dv * mech_mult + 0.5f * toward_goal);
                touch_cd[c] = 18u;
            }

            if (rw.w_first_touch > 0.0f && v4_st.is_kickoff_ep &&
                !v4_st.first_touch_awarded && episode_ticks <= 420u && ball_dv_mag > 200.0f) {
                v4_st.first_touch_awarded = true;
                v4_st.kickoff_ft_tick = episode_ticks;
                raw_kickoff[c] += rw.w_first_touch;
                ++stats.first_touches;
                if (c == 0u) {
                    ++stats.kickoff_ft_slot0;
                }
            }

            if (rw.w_shot > 0.0f && v4_st.shot_cd[c] == 0u) {
                const float target_y = team_sign * rl::cfg::ARENA_EXTENT_Y;
                const bool pre_on_target = IsBallHeadingToGoal(
                    pre_ball_pos, pre_ball_vel, target_y, team_sign, 350.0f, 3.0f, 180.0f, 160.0f, nullptr);
                const bool post_on_target = IsBallHeadingToGoal(
                    ball.pos, ball.vel, target_y, team_sign, 450.0f, 3.0f, 180.0f, 160.0f, nullptr);
                if (!pre_on_target && post_on_target) {
                    raw_events[c] += rw.w_shot;
                    v4_st.shot_cd[c] = 180u;
                    ++stats.shots;
                }
            }

            const bool opponent_scored_this_step =
                (ev.goal_scored && ev.scoring_team != car.team);
            if (rw.w_save > 0.0f && v4_st.save_cd[c] == 0u && !opponent_scored_this_step) {
                const float own_y = -team_sign * rl::cfg::ARENA_EXTENT_Y;
                const float defend_dir_y = -team_sign;
                const bool self_save =
                    v4_st.has_prev_touch &&
                    (v4_st.last_touch_team == static_cast<uint8_t>(car.team)) &&
                    (v4_st.ticks_since_touch < 42u);
                float t_in = 0.0f;
                if (!self_save && IsBallHeadingToGoal(
                        pre_ball_pos, pre_ball_vel, own_y, defend_dir_y, 250.0f, 2.2f, 140.0f, 140.0f, &t_in)) {
                    bool deflected =
                        (ball.vel.y * defend_dir_y < pre_ball_vel.y * defend_dir_y - 200.0f) ||
                        (ball.vel.y * (-defend_dir_y) > 0.0f);
                    if (!deflected && ball.vel.y * defend_dir_y > 1e-3f) {
                        const float t_post = (own_y - ball.pos.y) / ball.vel.y;
                        if (t_post > 0.0f) {
                            const float x_post = ball.pos.x + ball.vel.x * t_post;
                            if (std::fabs(x_post) > rl::cfg::GOAL_HALF_WIDTH + 160.0f) {
                                deflected = true;
                            }
                        }
                    }
                    if (deflected) {
                        const bool is_epic =
                            (std::fabs(pre_ball_pos.y - own_y) <= 1350.0f || t_in <= 0.65f);
                        raw_events[c] += rw.w_save * (is_epic ? 1.5f : 1.0f);
                        v4_st.save_cd[c] = 240u;
                        ++stats.saves;
                        if (is_epic) ++stats.epic_saves;
                    }
                }
            }

            if (rw.w_aerial_hit > 0.0f && v4_st.aerial_cd[c] == 0u &&
                !car.on_ground && car.wheels_on_ground == 0u &&
                car.pos.z >= 300.0f && ball.pos.z >= 280.0f && ball_dv_mag > 120.0f) {
                raw_events[c] += rw.w_aerial_hit;
                v4_st.aerial_cd[c] = 180u;
                ++stats.aerial_hits;
            }
        }

        // 8. Demos (strict zero-sum)
        for (uint8_t d = 0; d < n_demos; ++d) {
            if (ev.demos[d].attacker_id == car.id) {
                raw_events[c] += rw.w_demo;
                ++stats.demos;
            }
        }

        // 9. Boost Pickups (large=1.0, small=0.40, 2x if boost < 35, scaled by empty_frac)
        for (uint8_t p = 0; p < n_pickups; ++p) {
            if (ev.boost_pickups[p].car_id == car.id) {
                const float empty_frac = std::clamp(1.0f - pre_boost[c] * 0.01f, 0.0f, 1.0f);
                const bool is_lg = ev.boost_pickups[p].is_large;
                const float pad_w = is_lg ? 1.0f : 0.40f;
                const float low_mult = (pre_boost[c] < 35.0f) ? 2.0f : 1.0f;
                raw_pickup[c] += rw.w_boost_pickup * pad_w * (0.3f + 0.7f * empty_frac) * low_mult;
                if (is_lg) ++stats.large_pads;
                else ++stats.small_pads;
            }
        }

        // 10. Goal (+ speed bonus up to 1.35x, strict zero-sum)
        if (ev.goal_scored) {
            const float spd_bonus = 1.0f + 0.35f * std::min(1.5f, ball.vel.Length() / 3000.0f);
            r_goal[c] = ((ev.scoring_team == car.team) ? rw.w_goal : -rw.w_goal) * spd_bonus;
        }
    }

    if (ev.goal_scored) {
        if (ev.scoring_team == rl::Team::Blue) ++stats.goals_blue;
        else ++stats.goals_orange;
    }

    if (n_touches > 0u) {
        v4_st.has_prev_touch = true;
        v4_st.last_touch_team = static_cast<uint8_t>(ev.ball_touches[n_touches - 1u].team);
        v4_st.ticks_since_touch = 0u;
    }

    // Apply zero-sum opponent subtraction & log empirical per-term magnitudes for slot 0
    for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
        const rl::Team my_team = world.GetCar(static_cast<uint8_t>(c)).team;
        float opp_sb = 0.0f, opp_pk = 0.0f, opp_sp = 0.0f, opp_c2b = 0.0f;
        float opp_tch = 0.0f, opp_ko = 0.0f, opp_ev = 0.0f, opp_fl = 0.0f;
        uint32_t opp_n = 0u;
        for (uint32_t o = 0; o < cars_per_env && o < RL_MAX_CARS; ++o) {
            if (world.GetCar(static_cast<uint8_t>(o)).team != my_team) {
                opp_sb += raw_save_boost[o];
                opp_pk += raw_pickup[o];
                opp_sp += raw_speed[o];
                opp_c2b += raw_c2b[o];
                opp_tch += raw_touch[o];
                opp_ko += raw_kickoff[o];
                opp_ev += raw_events[o];
                opp_fl += raw_flip[o];
                ++opp_n;
            }
        }
        const float inv_opp = (opp_n > 0u) ? (1.0f / static_cast<float>(opp_n)) : 0.0f;
        const float inv_opp_half = 0.5f * inv_opp;

        const float net_sb = raw_save_boost[c] - opp_sb * inv_opp;         // strict 1.0 ZS
        const float net_pk = raw_pickup[c] - opp_pk * inv_opp_half;        // 0.5 ZS
        const float net_sp = raw_speed[c] - opp_sp * inv_opp_half;         // 0.5 ZS
        const float net_c2b = raw_c2b[c] - opp_c2b * inv_opp_half;         // 0.5 ZS
        const float net_tch = raw_touch[c] - opp_tch * inv_opp_half;       // 0.5 ZS
        const float net_ko = raw_kickoff[c] - opp_ko * inv_opp;            // strict 1.0 ZS
        const float net_ev = raw_events[c] - opp_ev * inv_opp;             // strict 1.0 ZS
        const float net_fl = raw_flip[c] - opp_fl * inv_opp;               // strict 1.0 ZS

        rewards[c] += r_goal[c] + r_field[c] + r_b2g[c] + net_sb + net_pk +
                      net_sp + net_c2b + r_hb_pen[c] + net_tch + net_ko + net_ev + net_fl;

        if (c == 0u) {
            stats.sum_abs_goal += std::fabs(r_goal[0]);
            stats.sum_abs_field += std::fabs(r_field[0]);
            stats.sum_abs_b2g += std::fabs(r_b2g[0]);
            stats.sum_abs_save_boost += std::fabs(net_sb);
            stats.sum_abs_pickup += std::fabs(net_pk);
            stats.sum_abs_speed += std::fabs(net_sp);
            stats.sum_abs_c2b += std::fabs(net_c2b);
            stats.sum_abs_hb_pen += std::fabs(r_hb_pen[0]);
            stats.sum_abs_touch += std::fabs(net_tch);
            stats.sum_abs_kickoff += std::fabs(net_ko);
            stats.sum_abs_events += std::fabs(net_ev);
            stats.sum_abs_flip += std::fabs(net_fl);
        }
    }
}

void RecordSlot0TelemetryV6(
    const rl::CarState& car0,
    const float* act0,
    RLV6Stats& st) noexcept {
    ++st.agent_steps;
    st.sum_boost += car0.boost;
    st.sum_speed_kmh += car0.vel.Length() * 0.036f;
    if (car0.on_ground) {
        ++st.ground_steps;
        if (act0[7] > 0.5f) ++st.ground_hb_steps;
    } else {
        ++st.air_steps;
    }
    if (act0[6] > 0.5f && car0.boost < 1.0f) ++st.empty_boost_steps;
    if (car0.is_supersonic) ++st.supersonic_steps;
}

int32_t BatchResetV6(RLBatchEnv* b, float* out_obs_104, uint8_t* out_mask_90) noexcept {
    if (b == nullptr || out_obs_104 == nullptr) {
        return -1;
    }
    struct ResetV6Ctx {
        RLBatchEnv* b;
        float* out_obs;
        uint8_t* out_mask;
    } ctx{b, out_obs_104, out_mask_90};

    b->pool->ParallelFor(b->cfg.num_envs, [](uint32_t begin, uint32_t end, void* raw_ctx) {
        auto* c = static_cast<ResetV6Ctx*>(raw_ctx);
        RLBatchEnv* env = c->b;
        const uint32_t cars_per_env = env->cars_per_env;
        const uint8_t team_size = static_cast<uint8_t>(env->cfg.team_size);
        for (uint32_t e = begin; e < end; ++e) {
            env->rng_states[e] = SeedForEnv(env->cfg.seed, e);
            env->episode_ticks[e] = 0u;
            env->v6_env_stats[e] = RLV6Stats{};
            rl::PhysicsWorld& world = *env->worlds[e];
            ResetEnvV6(world, env->match_cfg, team_size, env->rng_states[e],
                       env->prev_acts[e], env->touch_cooldowns[e], env->v4_states[e]);
            for (uint32_t ci = 0; ci < cars_per_env && ci < RL_MAX_CARS; ++ci) {
                env->bots[e][ci].Reset();
            }
            env->predictors[e].Invalidate();
            env->predictors[e].Update(world, rl::HeatseekerState{}, rl::cfg::BALL_PREDICTION_STEPS);
            float* env_obs = c->out_obs + static_cast<size_t>(e) * cars_per_env * RL_OBS_DIM_V4;
            uint8_t* env_mask = (c->out_mask != nullptr)
                ? (c->out_mask + static_cast<size_t>(e) * cars_per_env * RL_ACT_LOGITS_DIM_V2)
                : nullptr;
            BuildObs104MasksAndUpdateOppTracker(
                world, cars_per_env, env->prev_acts[e],
                env->predictors[e].GetPrediction(), env->v4_states[e], env_obs, env_mask);
        }
    }, &ctx);
    return 0;
}

int32_t BatchStepV6(
    RLBatchEnv* b,
    const float* actions_f32,
    float* out_obs_104,
    uint8_t* out_mask_90,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32) noexcept {
    if (b == nullptr || actions_f32 == nullptr || out_obs_104 == nullptr ||
        out_rewards_f32 == nullptr || out_dones_u8 == nullptr) {
        return -1;
    }
    struct StepV6Ctx {
        RLBatchEnv* b;
        const float* actions;
        float* out_obs;
        uint8_t* out_mask;
        float* out_rew;
        uint8_t* out_done;
        float* out_info;
    } ctx{b, actions_f32, out_obs_104, out_mask_90, out_rewards_f32, out_dones_u8, out_info_f32};

    b->pool->ParallelFor(b->cfg.num_envs, [](uint32_t begin, uint32_t end, void* raw_ctx) {
        auto* ctxp = static_cast<StepV6Ctx*>(raw_ctx);
        RLBatchEnv* env = ctxp->b;
        const uint32_t cars_per_env = env->cars_per_env;
        const uint32_t tick_skip = env->cfg.tick_skip;
        const uint32_t max_ticks = env->cfg.max_episode_ticks;
        const uint8_t team_size = static_cast<uint8_t>(env->cfg.team_size);
        const float inv_skip = 1.0f / static_cast<float>(tick_skip);

        for (uint32_t e = begin; e < end; ++e) {
            rl::PhysicsWorld& world = *env->worlds[e];
            for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                const float* act = ctxp->actions +
                                   (static_cast<size_t>(e) * cars_per_env + c) * RL_ACT_CHANNELS;
                for (int k = 0; k < 8; ++k) {
                    env->prev_acts[e][c][static_cast<size_t>(k)] = SanitizeAxis(act[k]);
                }
                world.SetCarInput(static_cast<uint8_t>(c), ToCarInputFromActionFloats(act));
            }
            RecordSlot0TelemetryV6(world.GetCar(0u), env->prev_acts[e][0].data(), env->v6_env_stats[e]);

            std::array<float, RL_MAX_CARS> rewards{};
            bool goal_scored = false;
            rl::Team scoring_team = rl::Team::Blue;
            uint32_t accum_pickups = 0u;

            for (uint32_t sub = 0; sub < tick_skip; ++sub) {
                const rl::Vec3 pre_ball_pos = world.GetBall().pos;
                const rl::Vec3 pre_ball_vel = world.GetBall().vel;
                std::array<float, RL_MAX_CARS> pre_boost{};
                for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                    pre_boost[c] = world.GetCar(static_cast<uint8_t>(c)).boost;
                }

                world.Step(rl::cfg::DT);
                ++env->episode_ticks[e];

                const rl::StepEvents& ev = world.LastStepEvents();
                accum_pickups += ev.num_boost_pickups;
                AccumulateV6Rewards(env->v6_rw, env->v6_env_stats[e], world, cars_per_env,
                                    env->episode_ticks[e], env->prev_acts[e], pre_ball_pos, pre_ball_vel,
                                    pre_boost, inv_skip, env->touch_cooldowns[e], env->v4_states[e], rewards);

                if (ev.goal_scored) {
                    goal_scored = true;
                    scoring_team = ev.scoring_team;
                    break;
                }
                if (env->episode_ticks[e] >= max_ticks) {
                    break;
                }
            }

            const bool timed_out = (!goal_scored && env->episode_ticks[e] >= max_ticks);
            const uint8_t done = goal_scored ? 1u : (timed_out ? 2u : 0u);
            ctxp->out_done[e] = done;

            for (uint32_t c = 0; c < cars_per_env; ++c) {
                ctxp->out_rew[static_cast<size_t>(e) * cars_per_env + c] = SanitizeFloat(rewards[c]);
            }

            if (ctxp->out_info != nullptr) {
                float* info = ctxp->out_info + static_cast<size_t>(e) * 4u;
                info[0] = (goal_scored && scoring_team == rl::Team::Blue) ? 1.0f : 0.0f;
                info[1] = (goal_scored && scoring_team == rl::Team::Orange) ? 1.0f : 0.0f;
                info[2] = SanitizeFloat(world.GetBall().vel.Length());
                info[3] = static_cast<float>(accum_pickups);
            }

            if (done != 0u) {
                ++env->v6_env_stats[e].episodes;
                if (env->v4_states[e].is_kickoff_ep) {
                    ++env->v6_env_stats[e].kickoff_episodes;
                }
                ResetEnvV6(world, env->match_cfg, team_size, env->rng_states[e],
                           env->prev_acts[e], env->touch_cooldowns[e], env->v4_states[e]);
                env->episode_ticks[e] = 0u;
                for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                    env->bots[e][c].Reset();
                }
                env->predictors[e].Invalidate();
            }

            env->predictors[e].Update(world, rl::HeatseekerState{}, rl::cfg::BALL_PREDICTION_STEPS);
            float* env_obs = ctxp->out_obs + static_cast<size_t>(e) * cars_per_env * RL_OBS_DIM_V4;
            uint8_t* env_mask = (ctxp->out_mask != nullptr)
                ? (ctxp->out_mask + static_cast<size_t>(e) * cars_per_env * RL_ACT_LOGITS_DIM_V2)
                : nullptr;
            BuildObs104MasksAndUpdateOppTracker(
                world, cars_per_env, env->prev_acts[e],
                env->predictors[e].GetPrediction(), env->v4_states[e], env_obs, env_mask);
        }
    }, &ctx);
    return 0;
}

int32_t BatchStepScriptedV6(
    RLBatchEnv* b,
    const float* slot0_actions_f32,
    uint8_t opp_difficulty,
    float* out_obs_104,
    uint8_t* out_mask_90,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32) noexcept {
    if (b == nullptr || b->cars_per_env < 2u || slot0_actions_f32 == nullptr ||
        out_obs_104 == nullptr || out_rewards_f32 == nullptr || out_dones_u8 == nullptr) {
        return -1;
    }

    const auto opp_diff = static_cast<rl::BotDifficulty>(
        std::min<uint8_t>(opp_difficulty, static_cast<uint8_t>(rl::BotDifficulty::SSL)));

    struct StepScrV6Ctx {
        RLBatchEnv* b;
        const float* slot0_actions;
        rl::BotDifficulty opp_diff;
        float* out_obs;
        uint8_t* out_mask;
        float* out_rew;
        uint8_t* out_done;
        float* out_info;
    } ctx{b, slot0_actions_f32, opp_diff, out_obs_104, out_mask_90, out_rewards_f32, out_dones_u8, out_info_f32};

    b->pool->ParallelFor(b->cfg.num_envs, [](uint32_t begin, uint32_t end, void* raw_ctx) {
        auto* ctxp = static_cast<StepScrV6Ctx*>(raw_ctx);
        RLBatchEnv* env = ctxp->b;
        const uint32_t cars_per_env = env->cars_per_env;
        const uint32_t tick_skip = env->cfg.tick_skip;
        const uint32_t max_ticks = env->cfg.max_episode_ticks;
        const uint8_t team_size = static_cast<uint8_t>(env->cfg.team_size);
        const float inv_skip = 1.0f / static_cast<float>(tick_skip);

        for (uint32_t e = begin; e < end; ++e) {
            rl::PhysicsWorld& world = *env->worlds[e];
            const float* act0 = ctxp->slot0_actions + static_cast<size_t>(e) * RL_ACT_CHANNELS;
            for (int k = 0; k < 8; ++k) {
                env->prev_acts[e][0][static_cast<size_t>(k)] = SanitizeAxis(act0[k]);
            }
            const rl::CarInput ext_s0 = ToCarInputFromActionFloats(act0);
            RecordSlot0TelemetryV6(world.GetCar(0u), env->prev_acts[e][0].data(), env->v6_env_stats[e]);

            std::array<float, RL_MAX_CARS> rewards{};
            bool goal_scored = false;
            rl::Team scoring_team = rl::Team::Blue;
            uint32_t accum_pickups = 0u;
            bool need_pred_refresh = false; // Already fresh from previous step/reset!

            rl::MatchState ms{};
            ms.phase = rl::MatchPhase::ActivePlay;

            for (uint32_t sub = 0; sub < tick_skip; ++sub) {
                const rl::Vec3 pre_ball_pos = world.GetBall().pos;
                const rl::Vec3 pre_ball_vel = world.GetBall().vel;
                std::array<float, RL_MAX_CARS> pre_boost{};
                for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                    pre_boost[c] = world.GetCar(static_cast<uint8_t>(c)).boost;
                }

                // Optimization: only re-run BallPredictor inside substeps if ball was just touched!
                if (need_pred_refresh) {
                    env->predictors[e].Update(world, ms.heatseeker, rl::cfg::BALL_PREDICTION_STEPS);
                    need_pred_refresh = false;
                }
                const rl::BallPrediction& pred = env->predictors[e].GetPrediction();

                world.SetCarInput(0u, ext_s0);
                const rl::CarInput o_in = env->bots[e][1].ComputeInput(1u, world, ms, pred, ctxp->opp_diff);
                world.SetCarInput(1u, o_in);

                world.Step(rl::cfg::DT);
                ++env->episode_ticks[e];

                const rl::StepEvents& ev = world.LastStepEvents();
                if (ev.num_ball_touches > 0u) {
                    need_pred_refresh = true;
                }
                accum_pickups += ev.num_boost_pickups;
                AccumulateV6Rewards(env->v6_rw, env->v6_env_stats[e], world, cars_per_env,
                                    env->episode_ticks[e], env->prev_acts[e], pre_ball_pos, pre_ball_vel,
                                    pre_boost, inv_skip, env->touch_cooldowns[e], env->v4_states[e], rewards);

                if (ev.goal_scored) {
                    goal_scored = true;
                    scoring_team = ev.scoring_team;
                    break;
                }
                if (env->episode_ticks[e] >= max_ticks) {
                    break;
                }
            }

            const bool timed_out = (!goal_scored && env->episode_ticks[e] >= max_ticks);
            const uint8_t done = goal_scored ? 1u : (timed_out ? 2u : 0u);
            ctxp->out_done[e] = done;

            for (uint32_t c = 0; c < cars_per_env; ++c) {
                ctxp->out_rew[static_cast<size_t>(e) * cars_per_env + c] = SanitizeFloat(rewards[c]);
            }

            if (ctxp->out_info != nullptr) {
                float* info = ctxp->out_info + static_cast<size_t>(e) * 4u;
                info[0] = (goal_scored && scoring_team == rl::Team::Blue) ? 1.0f : 0.0f;
                info[1] = (goal_scored && scoring_team == rl::Team::Orange) ? 1.0f : 0.0f;
                info[2] = SanitizeFloat(world.GetBall().vel.Length());
                info[3] = static_cast<float>(accum_pickups);
            }

            if (done != 0u) {
                ++env->v6_env_stats[e].episodes;
                if (env->v4_states[e].is_kickoff_ep) {
                    ++env->v6_env_stats[e].kickoff_episodes;
                }
                ResetEnvV6(world, env->match_cfg, team_size, env->rng_states[e],
                           env->prev_acts[e], env->touch_cooldowns[e], env->v4_states[e]);
                env->episode_ticks[e] = 0u;
                for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                    env->bots[e][c].Reset();
                }
                env->predictors[e].Invalidate();
            }

            env->predictors[e].Update(world, rl::HeatseekerState{}, rl::cfg::BALL_PREDICTION_STEPS);
            float* env_obs = ctxp->out_obs + static_cast<size_t>(e) * cars_per_env * RL_OBS_DIM_V4;
            uint8_t* env_mask = (ctxp->out_mask != nullptr)
                ? (ctxp->out_mask + static_cast<size_t>(e) * cars_per_env * RL_ACT_LOGITS_DIM_V2)
                : nullptr;
            BuildObs104MasksAndUpdateOppTracker(
                world, cars_per_env, env->prev_acts[e],
                env->predictors[e].GetPrediction(), env->v4_states[e], env_obs, env_mask);
        }
    }, &ctx);
    return 0;
}

} // namespace

extern "C" {

RLWorld* rl_world_create(uint8_t team_size, uint8_t mode) {
    RLWorld* w = new (std::nothrow) RLWorld(MakeMatchConfig(team_size, mode));
    return w;
}

void rl_world_destroy(RLWorld* w) {
    delete w;
}

void rl_world_reset(RLWorld* w, uint8_t team_size, uint8_t mode) {
    if (w == nullptr) {
        return;
    }
    w->world.Reset(MakeMatchConfig(team_size, mode));
    for (auto& bot : w->bots) {
        bot.Reset();
    }
    w->predictor.Invalidate();
}

void rl_world_reset_kickoff(RLWorld* w, uint8_t team_size, uint32_t kickoff_index) {
    if (w == nullptr) {
        return;
    }
    const uint8_t clamped = std::clamp<uint8_t>(team_size, 1u, 3u);
    w->world.Reset(MakeMatchConfig(clamped, static_cast<uint8_t>(rl::GameMode::Soccar)));
    rl::SetupKickoff(w->world, clamped, kickoff_index);
    w->world.SyncSnapshots();
    for (auto& bot : w->bots) {
        bot.Reset();
    }
    w->predictor.Invalidate();
}

int32_t rl_world_set_input(RLWorld* w, uint8_t car_index, const RLCarInput* in) {
    if (w == nullptr || in == nullptr || car_index >= w->world.NumCars()) {
        return -1;
    }
    w->world.SetCarInput(car_index, ToCarInput(*in));
    return 0;
}

void rl_world_step(RLWorld* w, float dt) {
    if (w == nullptr) {
        return;
    }
    const float eff_dt = (std::isfinite(dt) && dt > 0.0f) ? dt : rl::cfg::DT;
    w->world.Step(eff_dt);
}

void rl_world_step_n(RLWorld* w, int32_t n_ticks) {
    if (w == nullptr || n_ticks <= 0) {
        return;
    }
    for (int32_t i = 0; i < n_ticks; ++i) {
        w->world.Step(rl::cfg::DT);
    }
}

uint8_t rl_world_num_cars(const RLWorld* w) {
    return (w != nullptr) ? w->world.NumCars() : 0u;
}

uint32_t rl_world_tick_count(const RLWorld* w) {
    return (w != nullptr) ? w->world.TickCount() : 0u;
}

uint64_t rl_world_state_hash(const RLWorld* w) {
    return (w != nullptr) ? w->world.StateHash() : 0ULL;
}

int32_t rl_world_get_car(const RLWorld* w, uint8_t car_index, RLCarState* out) {
    if (w == nullptr || out == nullptr || car_index >= w->world.NumCars()) {
        return -1;
    }
    const rl::CarState& c = w->world.GetCar(car_index);
    out->pos[0] = c.pos.x;
    out->pos[1] = c.pos.y;
    out->pos[2] = c.pos.z;
    out->vel[0] = c.vel.x;
    out->vel[1] = c.vel.y;
    out->vel[2] = c.vel.z;
    out->ang_vel[0] = c.ang_vel.x;
    out->ang_vel[1] = c.ang_vel.y;
    out->ang_vel[2] = c.ang_vel.z;
    out->orient[0] = c.orient.x;
    out->orient[1] = c.orient.y;
    out->orient[2] = c.orient.z;
    out->orient[3] = c.orient.w;
    out->boost = c.boost;
    out->handbrake_val = c.handbrake_val;
    out->air_time_since_jump = c.air_time_since_jump;
    out->flip_timer = c.flip_timer;
    out->demo_timer = c.demo_timer;
    out->id = c.id;
    out->team = static_cast<uint8_t>(c.team);
    out->on_ground = c.on_ground ? 1u : 0u;
    out->wheels_on_ground = c.wheels_on_ground;
    out->wheels_on_ball = c.wheels_on_ball ? 1u : 0u;
    out->is_supersonic = c.is_supersonic ? 1u : 0u;
    out->is_jumping = c.is_jumping ? 1u : 0u;
    out->has_jumped = c.has_jumped ? 1u : 0u;
    out->has_double_jumped = c.has_double_jumped ? 1u : 0u;
    out->has_flipped = c.has_flipped ? 1u : 0u;
    out->has_world_contact = c.has_world_contact ? 1u : 0u;
    out->is_demolished = c.is_demolished ? 1u : 0u;
    return 0;
}

int32_t rl_world_set_car(RLWorld* w, uint8_t car_index, const RLCarState* in) {
    if (w == nullptr || in == nullptr || car_index >= w->world.NumCars()) {
        return -1;
    }
    rl::CarState& c = w->world.MutableCar(car_index);
    c.pos = SanitizeVec3(in->pos);
    c.vel = SanitizeVec3(in->vel);
    c.ang_vel = SanitizeVec3(in->ang_vel);
    c.orient = SanitizeQuat(in->orient);
    c.boost = std::clamp(SanitizeFloat(in->boost), 0.0f, rl::cfg::CAR_BOOST_MAX);
    c.handbrake_val = std::clamp(SanitizeFloat(in->handbrake_val), 0.0f, 1.0f);
    c.air_time_since_jump = std::max(0.0f, SanitizeFloat(in->air_time_since_jump));
    c.flip_timer = std::max(0.0f, SanitizeFloat(in->flip_timer));
    c.demo_timer = std::max(0.0f, SanitizeFloat(in->demo_timer));
    if (in->team <= 1u) {
        c.team = (in->team == 0u) ? rl::Team::Blue : rl::Team::Orange;
    }
    c.on_ground = (in->on_ground != 0u);
    c.wheels_on_ground = std::min<uint8_t>(in->wheels_on_ground, 4u);
    c.wheels_on_ball = (in->wheels_on_ball != 0u);
    c.is_supersonic = (in->is_supersonic != 0u);
    c.is_jumping = (in->is_jumping != 0u);
    c.has_jumped = (in->has_jumped != 0u);
    c.has_double_jumped = (in->has_double_jumped != 0u);
    c.has_flipped = (in->has_flipped != 0u);
    c.has_world_contact = (in->has_world_contact != 0u);
    c.is_demolished = (in->is_demolished != 0u);
    w->world.SyncSnapshots();
    return 0;
}

int32_t rl_world_get_ball(const RLWorld* w, RLBallState* out) {
    if (w == nullptr || out == nullptr) {
        return -1;
    }
    const rl::BallState& b = w->world.GetBall();
    out->pos[0] = b.pos.x;
    out->pos[1] = b.pos.y;
    out->pos[2] = b.pos.z;
    out->vel[0] = b.vel.x;
    out->vel[1] = b.vel.y;
    out->vel[2] = b.vel.z;
    out->ang_vel[0] = b.ang_vel.x;
    out->ang_vel[1] = b.ang_vel.y;
    out->ang_vel[2] = b.ang_vel.z;
    out->orient[0] = b.orient.x;
    out->orient[1] = b.orient.y;
    out->orient[2] = b.orient.z;
    out->orient[3] = b.orient.w;
    out->last_touch_car_id = b.last_touch_car_id;
    out->last_touch_team = static_cast<uint8_t>(b.last_touch_team);
    out->has_been_touched = b.has_been_touched ? 1u : 0u;
    out->pad = 0u;
    return 0;
}

int32_t rl_world_set_ball(RLWorld* w, const RLBallState* in) {
    if (w == nullptr || in == nullptr) {
        return -1;
    }
    rl::BallState& b = w->world.MutableBall();
    b.pos = SanitizeVec3(in->pos);
    b.vel = SanitizeVec3(in->vel);
    b.ang_vel = SanitizeVec3(in->ang_vel);
    b.orient = SanitizeQuat(in->orient);
    b.last_touch_car_id = in->last_touch_car_id;
    b.last_touch_team = (in->last_touch_team == 1u) ? rl::Team::Orange : rl::Team::Blue;
    b.has_been_touched = (in->has_been_touched != 0u);
    w->world.SyncSnapshots();
    return 0;
}

int32_t rl_world_get_events(const RLWorld* w, RLStepEvents* out) {
    if (w == nullptr || out == nullptr) {
        return -1;
    }
    const rl::StepEvents& ev = w->world.LastStepEvents();
    const rl::BallState& b = w->world.GetBall();

    out->num_ball_touches = ev.num_ball_touches;
    out->num_demos = ev.num_demos;
    out->num_boost_pickups = ev.num_boost_pickups;
    out->goal_scored = ev.goal_scored ? 1u : 0u;
    out->scoring_team = static_cast<uint8_t>(ev.scoring_team);
    out->last_touch_car_id = b.last_touch_car_id;
    out->last_touch_team = static_cast<uint8_t>(b.last_touch_team);
    out->pad = 0u;

    float max_impulse = 0.0f;
    const uint8_t n_touches = std::min<uint8_t>(
        ev.num_ball_touches, static_cast<uint8_t>(ev.ball_touches.size()));
    for (uint8_t i = 0; i < n_touches; ++i) {
        if (ev.ball_touches[i].impulse_mag > max_impulse) {
            max_impulse = ev.ball_touches[i].impulse_mag;
        }
    }
    out->max_ball_impulse = max_impulse;
    return 0;
}

int32_t rl_world_get_boost_pads_mask(const RLWorld* w, uint64_t* out_mask) {
    if (w == nullptr || out_mask == nullptr) {
        return -1;
    }
    uint64_t mask = 0ULL;
    const auto& pads = w->world.GetBoostPads();
    for (size_t i = 0; i < pads.size(); ++i) {
        if (pads[i].is_active) {
            mask |= (uint64_t{1} << i);
        }
    }
    *out_mask = mask;
    return 0;
}

int32_t rl_world_build_obs(const RLWorld* w, uint8_t car_index, float* out_obs_52) {
    if (w == nullptr || out_obs_52 == nullptr || car_index >= w->world.NumCars()) {
        return -1;
    }
    BuildCanonicalObs(w->world, car_index, out_obs_52);
    return 0;
}

int32_t rl_world_bot_input(RLWorld* w, uint8_t car_index, uint8_t difficulty, RLCarInput* out_input) {
    if (w == nullptr || out_input == nullptr || car_index >= w->world.NumCars() || car_index >= RL_MAX_CARS) {
        return -1;
    }
    const uint8_t clamped_diff = std::min<uint8_t>(
        difficulty, static_cast<uint8_t>(rl::BotDifficulty::SSL));
    rl::MatchState ms{};
    ms.phase = rl::MatchPhase::ActivePlay;
    w->predictor.Update(w->world, ms.heatseeker);
    const rl::CarInput ci = w->bots[car_index].ComputeInput(
        car_index,
        w->world,
        ms,
        w->predictor.GetPrediction(),
        static_cast<rl::BotDifficulty>(clamped_diff));
    out_input->throttle = SanitizeAxis(ci.throttle);
    out_input->steer = SanitizeAxis(ci.steer);
    out_input->pitch = SanitizeAxis(ci.pitch);
    out_input->yaw = SanitizeAxis(ci.yaw);
    out_input->roll = SanitizeAxis(ci.roll);
    out_input->jump = ci.jump ? 1u : 0u;
    out_input->boost = ci.boost ? 1u : 0u;
    out_input->handbrake = ci.handbrake ? 1u : 0u;
    out_input->use_item = ci.use_item ? 1u : 0u;
    return 0;
}

RLBatchEnv* rl_batch_create(const RLBatchConfig* cfg) {
    if (cfg == nullptr ||
        cfg->num_envs == 0u ||
        cfg->team_size < 1u || cfg->team_size > 3u ||
        cfg->tick_skip == 0u ||
        cfg->max_episode_ticks == 0u) {
        return nullptr;
    }

    auto env = std::make_unique<RLBatchEnv>();
    env->cfg = *cfg;
    env->cfg.w_goal = SanitizeFloat(cfg->w_goal);
    env->cfg.w_ball_vel_to_goal = SanitizeFloat(cfg->w_ball_vel_to_goal);
    env->cfg.w_touch = SanitizeFloat(cfg->w_touch);
    env->cfg.w_car_to_ball = SanitizeFloat(cfg->w_car_to_ball);
    env->cfg.w_demo = SanitizeFloat(cfg->w_demo);
    env->cfg.w_boost_pickup = SanitizeFloat(cfg->w_boost_pickup);

    env->match_cfg = MakeMatchConfig(static_cast<uint8_t>(cfg->team_size),
                                     static_cast<uint8_t>(rl::GameMode::Soccar));
    env->cars_per_env = cfg->team_size * 2u;
    env->worlds.reserve(cfg->num_envs);
    env->bots.resize(cfg->num_envs);
    env->predictors.resize(cfg->num_envs);
    env->episode_ticks.assign(cfg->num_envs, 0u);
    env->rng_states.resize(cfg->num_envs);
    env->prev_acts.assign(cfg->num_envs, {});
    env->touch_cooldowns.assign(cfg->num_envs, {});
    env->v4_states.assign(cfg->num_envs, {});
    env->v4_env_stats.assign(cfg->num_envs, {});
    env->v6_env_stats.assign(cfg->num_envs, {});
    env->pool = std::make_unique<BatchThreadPool>(ResolveBatchThreadCount(cfg->num_envs));

    for (uint32_t e = 0; e < cfg->num_envs; ++e) {
        env->rng_states[e] = SeedForEnv(cfg->seed, e);
        auto w = std::make_unique<rl::PhysicsWorld>(env->match_cfg);
        rl::SetupKickoff(*w, static_cast<uint8_t>(cfg->team_size),
                         NextKickoffIndex(env->rng_states[e]));
        w->SyncSnapshots();
        env->worlds.push_back(std::move(w));
    }

    return env.release();
}

void rl_batch_destroy(RLBatchEnv* b) {
    delete b;
}

uint32_t rl_batch_num_envs(const RLBatchEnv* b) {
    return (b != nullptr) ? b->cfg.num_envs : 0u;
}

uint32_t rl_batch_cars_per_env(const RLBatchEnv* b) {
    return (b != nullptr) ? b->cars_per_env : 0u;
}

int32_t rl_batch_reset(RLBatchEnv* b, float* out_obs_f32) {
    if (b == nullptr || out_obs_f32 == nullptr) {
        return -1;
    }

    const uint32_t num_envs = b->cfg.num_envs;
    const uint32_t cars_per_env = b->cars_per_env;
    const uint8_t team_size = static_cast<uint8_t>(b->cfg.team_size);

    for (uint32_t e = 0; e < num_envs; ++e) {
        b->rng_states[e] = SeedForEnv(b->cfg.seed, e);
        b->episode_ticks[e] = 0u;
        rl::PhysicsWorld& world = *b->worlds[e];
        world.Reset(b->match_cfg);
        rl::SetupKickoff(world, team_size, NextKickoffIndex(b->rng_states[e]));
        world.SyncSnapshots();
        for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
            b->bots[e][c].Reset();
        }
        b->predictors[e].Invalidate();

        for (uint32_t c = 0; c < cars_per_env; ++c) {
            float* obs_dst = out_obs_f32 +
                             (static_cast<size_t>(e) * cars_per_env + c) * RL_OBS_DIM;
            BuildCanonicalObs(world, static_cast<uint8_t>(c), obs_dst);
        }
    }
    return 0;
}

int32_t rl_batch_step(
    RLBatchEnv* b,
    const float* actions_f32,
    float* out_obs_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32) {
    if (b == nullptr ||
        actions_f32 == nullptr ||
        out_obs_f32 == nullptr ||
        out_rewards_f32 == nullptr ||
        out_dones_u8 == nullptr) {
        return -1;
    }

    const uint32_t num_envs = b->cfg.num_envs;
    const uint32_t cars_per_env = b->cars_per_env;
    const uint32_t tick_skip = b->cfg.tick_skip;
    const uint32_t max_ticks = b->cfg.max_episode_ticks;
    const uint8_t team_size = static_cast<uint8_t>(b->cfg.team_size);
    const float inv_skip = 1.0f / static_cast<float>(tick_skip);

    for (uint32_t e = 0; e < num_envs; ++e) {
        rl::PhysicsWorld& world = *b->worlds[e];

        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const float* act = actions_f32 +
                               (static_cast<size_t>(e) * cars_per_env + c) * RL_ACT_CHANNELS;
            world.SetCarInput(static_cast<uint8_t>(c), ToCarInputFromActionFloats(act));
        }

        std::array<float, RL_MAX_CARS> rewards{};
        bool goal_scored = false;
        rl::Team scoring_team = rl::Team::Blue;
        uint32_t accum_touches = 0u;

        for (uint32_t sub = 0; sub < tick_skip; ++sub) {
            world.Step(rl::cfg::DT);
            ++b->episode_ticks[e];

            const rl::StepEvents& ev = world.LastStepEvents();
            const rl::BallState& ball = world.GetBall();
            accum_touches += ev.num_ball_touches;

            const uint8_t n_touches = std::min<uint8_t>(
                ev.num_ball_touches, static_cast<uint8_t>(ev.ball_touches.size()));
            const uint8_t n_demos = std::min<uint8_t>(
                ev.num_demos, static_cast<uint8_t>(ev.demos.size()));
            const uint8_t n_pickups = std::min<uint8_t>(
                ev.num_boost_pickups, static_cast<uint8_t>(ev.boost_pickups.size()));

            for (uint32_t c = 0; c < cars_per_env; ++c) {
                const rl::CarState& car = world.GetCar(static_cast<uint8_t>(c));
                float r = 0.0f;

                const rl::Vec3 opp_goal{
                    0.0f,
                    (car.team == rl::Team::Blue) ? rl::cfg::ARENA_EXTENT_Y : -rl::cfg::ARENA_EXTENT_Y,
                    0.0f
                };
                const rl::Vec3 dir_b2g = (opp_goal - ball.pos).NormalizedSafe();
                r += b->cfg.w_ball_vel_to_goal *
                     (ball.vel.Dot(dir_b2g) / rl::cfg::CAR_MAX_SPEED) * inv_skip;

                if (!car.is_demolished) {
                    const rl::Vec3 dir_c2b = (ball.pos - car.pos).NormalizedSafe();
                    r += b->cfg.w_car_to_ball *
                         (car.vel.Dot(dir_c2b) / rl::cfg::CAR_MAX_SPEED) * inv_skip;
                }

                for (uint8_t t = 0; t < n_touches; ++t) {
                    if (ev.ball_touches[t].car_id == car.id) {
                        const float touch_scale = std::min(
                            1.5f, 0.5f + ev.ball_touches[t].impulse_mag / 1500.0f);
                        r += b->cfg.w_touch * touch_scale;
                    }
                }

                for (uint8_t d = 0; d < n_demos; ++d) {
                    if (ev.demos[d].attacker_id == car.id) {
                        r += b->cfg.w_demo;
                    }
                    if (ev.demos[d].victim_id == car.id) {
                        r -= b->cfg.w_demo;
                    }
                }

                for (uint8_t p = 0; p < n_pickups; ++p) {
                    if (ev.boost_pickups[p].car_id == car.id) {
                        r += b->cfg.w_boost_pickup * (ev.boost_pickups[p].is_large ? 1.0f : 0.4f);
                    }
                }

                if (ev.goal_scored) {
                    r += (ev.scoring_team == car.team) ? b->cfg.w_goal : -b->cfg.w_goal;
                }

                rewards[c] += r;
            }

            if (ev.goal_scored) {
                goal_scored = true;
                scoring_team = ev.scoring_team;
                break;
            }
            if (b->episode_ticks[e] >= max_ticks) {
                break;
            }
        }

        const bool timed_out = (!goal_scored && b->episode_ticks[e] >= max_ticks);
        const uint8_t done = goal_scored ? 1u : (timed_out ? 2u : 0u);
        out_dones_u8[e] = done;

        for (uint32_t c = 0; c < cars_per_env; ++c) {
            out_rewards_f32[static_cast<size_t>(e) * cars_per_env + c] = SanitizeFloat(rewards[c]);
        }

        if (out_info_f32 != nullptr) {
            float* info = out_info_f32 + static_cast<size_t>(e) * 4u;
            info[0] = (goal_scored && scoring_team == rl::Team::Blue) ? 1.0f : 0.0f;
            info[1] = (goal_scored && scoring_team == rl::Team::Orange) ? 1.0f : 0.0f;
            info[2] = SanitizeFloat(world.GetBall().vel.Length());
            info[3] = static_cast<float>(accum_touches);
        }

        if (done != 0u) {
            world.Reset(b->match_cfg);
            rl::SetupKickoff(world, team_size, NextKickoffIndex(b->rng_states[e]));
            world.SyncSnapshots();
            b->episode_ticks[e] = 0u;
            for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                b->bots[e][c].Reset();
            }
            b->predictors[e].Invalidate();
        }

        for (uint32_t c = 0; c < cars_per_env; ++c) {
            float* obs_dst = out_obs_f32 +
                             (static_cast<size_t>(e) * cars_per_env + c) * RL_OBS_DIM;
            BuildCanonicalObs(world, static_cast<uint8_t>(c), obs_dst);
        }
    }

    return 0;
}

int32_t rl_batch_bot_actions(
    RLBatchEnv* b,
    uint8_t car_slot,
    uint8_t difficulty,
    float* out_actions_f32) {
    if (b == nullptr || out_actions_f32 == nullptr) {
        return -1;
    }
    const bool all_slots = (car_slot == 0xFFu);
    if (!all_slots && car_slot >= b->cars_per_env) {
        return -1;
    }
    const uint8_t clamped_diff = std::min<uint8_t>(
        difficulty, static_cast<uint8_t>(rl::BotDifficulty::SSL));
    const auto diff_enum = static_cast<rl::BotDifficulty>(clamped_diff);
    const uint32_t num_envs = b->cfg.num_envs;
    const uint32_t cars_per_env = b->cars_per_env;

    for (uint32_t e = 0; e < num_envs; ++e) {
        rl::PhysicsWorld& world = *b->worlds[e];
        rl::MatchState ms{};
        ms.phase = rl::MatchPhase::ActivePlay;
        b->predictors[e].Update(world, ms.heatseeker);
        const rl::BallPrediction& pred = b->predictors[e].GetPrediction();

        const uint32_t c_begin = all_slots ? 0u : static_cast<uint32_t>(car_slot);
        const uint32_t c_end = all_slots ? cars_per_env : (c_begin + 1u);

        for (uint32_t c = c_begin; c < c_end; ++c) {
            const rl::CarInput ci = b->bots[e][c].ComputeInput(
                static_cast<uint8_t>(c), world, ms, pred, diff_enum);
            float* dst = all_slots
                ? (out_actions_f32 + (static_cast<size_t>(e) * cars_per_env + c) * RL_ACT_CHANNELS)
                : (out_actions_f32 + static_cast<size_t>(e) * RL_ACT_CHANNELS);
            dst[0] = SanitizeAxis(ci.throttle);
            dst[1] = SanitizeAxis(ci.steer);
            dst[2] = SanitizeAxis(ci.pitch);
            dst[3] = SanitizeAxis(ci.yaw);
            dst[4] = SanitizeAxis(ci.roll);
            dst[5] = ci.jump ? 1.0f : 0.0f;
            dst[6] = ci.boost ? 1.0f : 0.0f;
            dst[7] = ci.handbrake ? 1.0f : 0.0f;
        }
    }
    return 0;
}

int32_t rl_batch_step_scripted(
    RLBatchEnv* b,
    const float* slot0_actions_f32,
    uint8_t teacher_difficulty,
    uint8_t opp_difficulty,
    float* out_teacher_act_f32,
    float* out_obs_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32) {
    if (b == nullptr ||
        b->cars_per_env < 2u ||
        out_obs_f32 == nullptr ||
        out_rewards_f32 == nullptr ||
        out_dones_u8 == nullptr) {
        return -1;
    }

    const uint32_t num_envs = b->cfg.num_envs;
    const uint32_t cars_per_env = b->cars_per_env;
    const uint32_t tick_skip = b->cfg.tick_skip;
    const uint32_t max_ticks = b->cfg.max_episode_ticks;
    const uint8_t team_size = static_cast<uint8_t>(b->cfg.team_size);
    const float inv_skip = 1.0f / static_cast<float>(tick_skip);

    const auto teach_diff = static_cast<rl::BotDifficulty>(
        std::min<uint8_t>(teacher_difficulty, static_cast<uint8_t>(rl::BotDifficulty::SSL)));
    const auto opp_diff = static_cast<rl::BotDifficulty>(
        std::min<uint8_t>(opp_difficulty, static_cast<uint8_t>(rl::BotDifficulty::SSL)));

    for (uint32_t e = 0; e < num_envs; ++e) {
        rl::PhysicsWorld& world = *b->worlds[e];
        const rl::CarInput ext_s0 = (slot0_actions_f32 != nullptr)
            ? ToCarInputFromActionFloats(slot0_actions_f32 + static_cast<size_t>(e) * RL_ACT_CHANNELS)
            : rl::CarInput{};

        std::array<float, RL_MAX_CARS> rewards{};
        bool goal_scored = false;
        rl::Team scoring_team = rl::Team::Blue;
        uint32_t accum_touches = 0u;

        for (uint32_t sub = 0; sub < tick_skip; ++sub) {
            rl::MatchState ms{};
            ms.phase = rl::MatchPhase::ActivePlay;
            b->predictors[e].Update(world, ms.heatseeker);
            const rl::BallPrediction& pred = b->predictors[e].GetPrediction();

            if (slot0_actions_f32 == nullptr || (sub == 0u && out_teacher_act_f32 != nullptr)) {
                const rl::CarInput t_in = b->bots[e][0].ComputeInput(0u, world, ms, pred, teach_diff);
                if (sub == 0u && out_teacher_act_f32 != nullptr) {
                    float* dst = out_teacher_act_f32 + static_cast<size_t>(e) * RL_ACT_CHANNELS;
                    dst[0] = SanitizeAxis(t_in.throttle);
                    dst[1] = SanitizeAxis(t_in.steer);
                    dst[2] = SanitizeAxis(t_in.pitch);
                    dst[3] = SanitizeAxis(t_in.yaw);
                    dst[4] = SanitizeAxis(t_in.roll);
                    dst[5] = t_in.jump ? 1.0f : 0.0f;
                    dst[6] = t_in.boost ? 1.0f : 0.0f;
                    dst[7] = t_in.handbrake ? 1.0f : 0.0f;
                }
                world.SetCarInput(0u, (slot0_actions_f32 == nullptr) ? t_in : ext_s0);
            } else {
                world.SetCarInput(0u, ext_s0);
            }

            const rl::CarInput o_in = b->bots[e][1].ComputeInput(1u, world, ms, pred, opp_diff);
            world.SetCarInput(1u, o_in);

            world.Step(rl::cfg::DT);
            ++b->episode_ticks[e];

            const rl::StepEvents& ev = world.LastStepEvents();
            const rl::BallState& ball = world.GetBall();
            accum_touches += ev.num_ball_touches;

            const uint8_t n_touches = std::min<uint8_t>(
                ev.num_ball_touches, static_cast<uint8_t>(ev.ball_touches.size()));
            const uint8_t n_demos = std::min<uint8_t>(
                ev.num_demos, static_cast<uint8_t>(ev.demos.size()));
            const uint8_t n_pickups = std::min<uint8_t>(
                ev.num_boost_pickups, static_cast<uint8_t>(ev.boost_pickups.size()));

            for (uint32_t c = 0; c < cars_per_env; ++c) {
                const rl::CarState& car = world.GetCar(static_cast<uint8_t>(c));
                float r = 0.0f;

                const rl::Vec3 opp_goal{
                    0.0f,
                    (car.team == rl::Team::Blue) ? rl::cfg::ARENA_EXTENT_Y : -rl::cfg::ARENA_EXTENT_Y,
                    0.0f
                };
                const rl::Vec3 dir_b2g = (opp_goal - ball.pos).NormalizedSafe();
                r += b->cfg.w_ball_vel_to_goal *
                     (ball.vel.Dot(dir_b2g) / rl::cfg::CAR_MAX_SPEED) * inv_skip;

                if (!car.is_demolished) {
                    const rl::Vec3 dir_c2b = (ball.pos - car.pos).NormalizedSafe();
                    r += b->cfg.w_car_to_ball *
                         (car.vel.Dot(dir_c2b) / rl::cfg::CAR_MAX_SPEED) * inv_skip;
                }

                for (uint8_t t = 0; t < n_touches; ++t) {
                    if (ev.ball_touches[t].car_id == car.id) {
                        const float touch_scale = std::min(
                            1.5f, 0.5f + ev.ball_touches[t].impulse_mag / 1500.0f);
                        r += b->cfg.w_touch * touch_scale;
                    }
                }

                for (uint8_t d = 0; d < n_demos; ++d) {
                    if (ev.demos[d].attacker_id == car.id) {
                        r += b->cfg.w_demo;
                    }
                    if (ev.demos[d].victim_id == car.id) {
                        r -= b->cfg.w_demo;
                    }
                }

                for (uint8_t p = 0; p < n_pickups; ++p) {
                    if (ev.boost_pickups[p].car_id == car.id) {
                        r += b->cfg.w_boost_pickup * (ev.boost_pickups[p].is_large ? 1.0f : 0.4f);
                    }
                }

                if (ev.goal_scored) {
                    r += (ev.scoring_team == car.team) ? b->cfg.w_goal : -b->cfg.w_goal;
                }

                rewards[c] += r;
            }

            if (ev.goal_scored) {
                goal_scored = true;
                scoring_team = ev.scoring_team;
                break;
            }
            if (b->episode_ticks[e] >= max_ticks) {
                break;
            }
        }

        const bool timed_out = (!goal_scored && b->episode_ticks[e] >= max_ticks);
        const uint8_t done = goal_scored ? 1u : (timed_out ? 2u : 0u);
        out_dones_u8[e] = done;

        for (uint32_t c = 0; c < cars_per_env; ++c) {
            out_rewards_f32[static_cast<size_t>(e) * cars_per_env + c] = SanitizeFloat(rewards[c]);
        }

        if (out_info_f32 != nullptr) {
            float* info = out_info_f32 + static_cast<size_t>(e) * 4u;
            info[0] = (goal_scored && scoring_team == rl::Team::Blue) ? 1.0f : 0.0f;
            info[1] = (goal_scored && scoring_team == rl::Team::Orange) ? 1.0f : 0.0f;
            info[2] = SanitizeFloat(world.GetBall().vel.Length());
            info[3] = static_cast<float>(accum_touches);
        }

        if (done != 0u) {
            world.Reset(b->match_cfg);
            rl::SetupKickoff(world, team_size, NextKickoffIndex(b->rng_states[e]));
            world.SyncSnapshots();
            b->episode_ticks[e] = 0u;
            for (uint32_t c = 0; c < cars_per_env && c < RL_MAX_CARS; ++c) {
                b->bots[e][c].Reset();
            }
            b->predictors[e].Invalidate();
        }

        for (uint32_t c = 0; c < cars_per_env; ++c) {
            float* obs_dst = out_obs_f32 +
                             (static_cast<size_t>(e) * cars_per_env + c) * RL_OBS_DIM;
            BuildCanonicalObs(world, static_cast<uint8_t>(c), obs_dst);
        }
    }

    return 0;
}

RLNNHandle* rl_nn_load(const char* path) {
    if (path == nullptr) {
        return nullptr;
    }
    auto handle = std::make_unique<RLNNHandle>();
    if (!handle->policy.LoadFromFile(path)) {
        return nullptr;
    }
    return handle.release();
}

void rl_nn_destroy(RLNNHandle* nn) {
    delete nn;
}

int32_t rl_nn_forward_logits(const RLNNHandle* nn, const float* obs_52, float* out_logits_21) {
    if (nn == nullptr || obs_52 == nullptr || out_logits_21 == nullptr) {
        return -1;
    }
    return nn->policy.ForwardLogits(obs_52, out_logits_21) ? 0 : -1;
}

int32_t rl_nn_eval_input(const RLNNHandle* nn, const float* obs_52, RLCarInput* out_input) {
    if (nn == nullptr || obs_52 == nullptr || out_input == nullptr) {
        return -1;
    }
    rl::CarInput ci{};
    if (!nn->policy.Evaluate(obs_52, ci)) {
        return -1;
    }
    out_input->throttle = ci.throttle;
    out_input->steer = ci.steer;
    out_input->pitch = ci.pitch;
    out_input->yaw = ci.yaw;
    out_input->roll = ci.roll;
    out_input->jump = ci.jump ? 1u : 0u;
    out_input->boost = ci.boost ? 1u : 0u;
    out_input->handbrake = ci.handbrake ? 1u : 0u;
    out_input->use_item = ci.use_item ? 1u : 0u;
    return 0;
}

int32_t rl_world_build_obs64(const RLWorld* w, uint8_t car_index, const float* prev_act_8, float* out_obs_64) {
    if (w == nullptr || out_obs_64 == nullptr || car_index >= w->world.NumCars()) {
        return -1;
    }
    rl::nn::BuildCanonicalObs64(w->world, car_index, prev_act_8, out_obs_64);
    return 0;
}

void rl_get_lookup_table_90(float* out_90x8) {
    if (out_90x8 == nullptr) {
        return;
    }
    const auto& tbl = rl::nn::GetLookupTable90();
    for (uint32_t r = 0; r < rl::nn::kActLogitsDimV2; ++r) {
        for (uint32_t c = 0; c < 8u; ++c) {
            out_90x8[r * 8u + c] = tbl[r][c];
        }
    }
}

int32_t rl_batch_set_v4_reward_weights(RLBatchEnv* b, const RLV4RewardWeights* rw) {
    if (b == nullptr || rw == nullptr) {
        return -1;
    }
    b->v4_rw.w_shot = std::max(0.0f, SanitizeFloat(rw->w_shot));
    b->v4_rw.w_save = std::max(0.0f, SanitizeFloat(rw->w_save));
    b->v4_rw.w_aerial_hit = std::max(0.0f, SanitizeFloat(rw->w_aerial_hit));
    b->v4_rw.w_first_touch = std::max(0.0f, SanitizeFloat(rw->w_first_touch));
    b->v4_rw.w_field_pos_delta = std::max(0.0f, SanitizeFloat(rw->w_field_pos_delta));
    b->v4_rw.w_danger_zone = std::max(0.0f, SanitizeFloat(rw->w_danger_zone));
    b->v4_rw.w_smart_flip = std::max(0.0f, SanitizeFloat(rw->w_smart_flip));
    return 0;
}

int32_t rl_batch_pop_v4_stats(RLBatchEnv* b, RLV4Stats* out_stats) {
    if (b == nullptr || out_stats == nullptr) {
        return -1;
    }
    RLV4Stats total{};
    for (auto& st : b->v4_env_stats) {
        total.shots += st.shots;
        total.saves += st.saves;
        total.epic_saves += st.epic_saves;
        total.aerial_hits += st.aerial_hits;
        total.first_touches += st.first_touches;
        total.demos += st.demos;
        total.boost_pickups += st.boost_pickups;
        total.goals_blue += st.goals_blue;
        total.goals_orange += st.goals_orange;
        total.smart_flips += st.smart_flips;
        st = RLV4Stats{};
    }
    *out_stats = total;
    return 0;
}

int32_t rl_batch_reset_v4(RLBatchEnv* b, float* out_obs_64_f32) {
    return BatchResetV4V5(b, out_obs_64_f32, /*v5_mode=*/false);
}

int32_t rl_batch_step_v4(
    RLBatchEnv* b,
    const float* actions_f32,
    float* out_obs_64_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32) {
    return BatchStepV4V5(
        b, actions_f32, out_obs_64_f32, out_rewards_f32, out_dones_u8, out_info_f32, /*v5_mode=*/false);
}

int32_t rl_batch_step_scripted_v4(
    RLBatchEnv* b,
    const float* slot0_actions_f32,
    uint8_t opp_difficulty,
    float* out_obs_64_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32) {
    return BatchStepScriptedV4V5(
        b, slot0_actions_f32, opp_difficulty, out_obs_64_f32, out_rewards_f32, out_dones_u8, out_info_f32,
        /*v5_mode=*/false);
}

int32_t rl_nn_eval_input_v2(
    const RLNNHandle* nn,
    const float* obs_64,
    float temperature,
    uint32_t* rng_state,
    RLCarInput* out_input,
    float* out_action_8) {
    if (nn == nullptr || obs_64 == nullptr || out_input == nullptr) {
        return -1;
    }
    uint32_t local_rng = (rng_state != nullptr) ? *rng_state : 0xA341316Cu;
    rl::CarInput ci{};
    if (!nn->policy.EvaluateV2(obs_64, temperature, local_rng, ci, out_action_8)) {
        return -1;
    }
    if (rng_state != nullptr) {
        *rng_state = local_rng;
    }
    out_input->throttle = ci.throttle;
    out_input->steer = ci.steer;
    out_input->pitch = ci.pitch;
    out_input->yaw = ci.yaw;
    out_input->roll = ci.roll;
    out_input->jump = ci.jump ? 1u : 0u;
    out_input->boost = ci.boost ? 1u : 0u;
    out_input->handbrake = ci.handbrake ? 1u : 0u;
    out_input->use_item = ci.use_item ? 1u : 0u;
    return 0;
}

int32_t rl_world_build_obs88(
    RLWorld* w,
    uint8_t car_index,
    const float* prev_act_8,
    const float* opp_prev_vel_3,
    float* out_obs_88) {
    if (w == nullptr || out_obs_88 == nullptr || car_index >= w->world.NumCars()) {
        return -1;
    }
    w->predictor.Update(w->world, rl::HeatseekerState{}, rl::cfg::BALL_PREDICTION_STEPS);
    rl::Vec3 opp_prev_v{};
    const rl::Vec3* opp_prev_ptr = nullptr;
    if (opp_prev_vel_3 != nullptr &&
        std::isfinite(opp_prev_vel_3[0]) &&
        std::isfinite(opp_prev_vel_3[1]) &&
        std::isfinite(opp_prev_vel_3[2])) {
        opp_prev_v = rl::Vec3{opp_prev_vel_3[0], opp_prev_vel_3[1], opp_prev_vel_3[2]};
        opp_prev_ptr = &opp_prev_v;
    }
    rl::nn::BuildCanonicalObs88(
        w->world,
        car_index,
        prev_act_8,
        w->predictor.GetPrediction(),
        opp_prev_ptr,
        out_obs_88);
    return 0;
}

int32_t rl_batch_reset_v5(RLBatchEnv* b, float* out_obs_88_f32) {
    return BatchResetV4V5(b, out_obs_88_f32, /*v5_mode=*/true);
}

int32_t rl_batch_step_v5(
    RLBatchEnv* b,
    const float* actions_f32,
    float* out_obs_88_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32) {
    return BatchStepV4V5(
        b, actions_f32, out_obs_88_f32, out_rewards_f32, out_dones_u8, out_info_f32, /*v5_mode=*/true);
}

int32_t rl_batch_step_scripted_v5(
    RLBatchEnv* b,
    const float* slot0_actions_f32,
    uint8_t opp_difficulty,
    float* out_obs_88_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32) {
    return BatchStepScriptedV4V5(
        b, slot0_actions_f32, opp_difficulty, out_obs_88_f32, out_rewards_f32, out_dones_u8, out_info_f32,
        /*v5_mode=*/true);
}

int32_t rl_nn_eval_input_v3(
    const RLNNHandle* nn,
    const float* obs_88,
    float temperature,
    uint32_t* rng_state,
    RLCarInput* out_input,
    float* out_action_8) {
    if (nn == nullptr || obs_88 == nullptr || out_input == nullptr) {
        return -1;
    }
    uint32_t local_rng = (rng_state != nullptr) ? *rng_state : 0xA341316Cu;
    rl::CarInput ci{};
    if (!nn->policy.EvaluateV3(obs_88, temperature, local_rng, ci, out_action_8)) {
        return -1;
    }
    if (rng_state != nullptr) {
        *rng_state = local_rng;
    }
    out_input->throttle = ci.throttle;
    out_input->steer = ci.steer;
    out_input->pitch = ci.pitch;
    out_input->yaw = ci.yaw;
    out_input->roll = ci.roll;
    out_input->jump = ci.jump ? 1u : 0u;
    out_input->boost = ci.boost ? 1u : 0u;
    out_input->handbrake = ci.handbrake ? 1u : 0u;
    out_input->use_item = ci.use_item ? 1u : 0u;
    return 0;
}

void rl_get_lookup_table_90_v6(float* out_90x8) {
    if (out_90x8 == nullptr) {
        return;
    }
    const auto& tbl = rl::nn::GetLookupTable90V6();
    for (uint32_t i = 0u; i < rl::nn::kActLogitsDimV2; ++i) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            out_90x8[i * 8u + k] = tbl[i][k];
        }
    }
}

int32_t rl_world_action_mask_90(
    const RLWorld* w,
    uint8_t car_index,
    uint8_t prev_jump,
    uint8_t* out_mask_90) {
    if (w == nullptr || out_mask_90 == nullptr || car_index >= w->world.NumCars()) {
        return -1;
    }
    const rl::CarState& car = w->world.GetCar(car_index);
    rl::nn::ComputeActionMask90(car, prev_jump != 0u, out_mask_90);
    return 0;
}

int32_t rl_nn_eval_input_v3_masked(
    const RLNNHandle* nn,
    const float* obs_88,
    const uint8_t* action_mask_90,
    uint8_t use_v6_lut,
    float temperature,
    uint32_t* rng_state,
    RLCarInput* out_input,
    float* out_action_8) {
    if (nn == nullptr || obs_88 == nullptr || out_input == nullptr) {
        return -1;
    }
    uint32_t local_rng = (rng_state != nullptr) ? *rng_state : 0xA341316Cu;
    rl::CarInput ci{};
    if (!nn->policy.EvaluateV3Masked(
            obs_88, action_mask_90, use_v6_lut != 0u, temperature, local_rng, ci, out_action_8)) {
        return -1;
    }
    if (rng_state != nullptr) {
        *rng_state = local_rng;
    }
    out_input->throttle = ci.throttle;
    out_input->steer = ci.steer;
    out_input->pitch = ci.pitch;
    out_input->yaw = ci.yaw;
    out_input->roll = ci.roll;
    out_input->jump = ci.jump ? 1u : 0u;
    out_input->boost = ci.boost ? 1u : 0u;
    out_input->handbrake = ci.handbrake ? 1u : 0u;
    out_input->use_item = ci.use_item ? 1u : 0u;
    return 0;
}

int32_t rl_world_build_obs104(
    RLWorld* w,
    uint8_t car_index,
    const float* prev_act_8,
    const float* opp_prev_vel_3,
    float* out_obs_104) {
    if (w == nullptr || out_obs_104 == nullptr || car_index >= w->world.NumCars()) {
        return -1;
    }
    w->predictor.Update(w->world, rl::HeatseekerState{}, rl::cfg::BALL_PREDICTION_STEPS);
    rl::Vec3 opp_prev_v{};
    const rl::Vec3* opp_prev_ptr = nullptr;
    if (opp_prev_vel_3 != nullptr &&
        std::isfinite(opp_prev_vel_3[0]) &&
        std::isfinite(opp_prev_vel_3[1]) &&
        std::isfinite(opp_prev_vel_3[2])) {
        opp_prev_v = rl::Vec3{opp_prev_vel_3[0], opp_prev_vel_3[1], opp_prev_vel_3[2]};
        opp_prev_ptr = &opp_prev_v;
    }
    rl::nn::BuildCanonicalObs104(
        w->world,
        car_index,
        prev_act_8,
        w->predictor.GetPrediction(),
        opp_prev_ptr,
        out_obs_104);
    return 0;
}

int32_t rl_batch_set_v6_reward_weights(RLBatchEnv* b, const RLV6RewardWeights* rw) {
    if (b == nullptr || rw == nullptr) {
        return -1;
    }
    b->v6_rw.w_goal = std::max(0.0f, SanitizeFloat(rw->w_goal));
    b->v6_rw.w_field_pos_delta = std::max(0.0f, SanitizeFloat(rw->w_field_pos_delta));
    b->v6_rw.w_ball_vel_to_goal = std::max(0.0f, SanitizeFloat(rw->w_ball_vel_to_goal));
    b->v6_rw.w_save_boost = std::max(0.0f, SanitizeFloat(rw->w_save_boost));
    b->v6_rw.w_boost_pickup = std::max(0.0f, SanitizeFloat(rw->w_boost_pickup));
    b->v6_rw.w_speed_momentum = std::max(0.0f, SanitizeFloat(rw->w_speed_momentum));
    b->v6_rw.w_car_to_ball = std::max(0.0f, SanitizeFloat(rw->w_car_to_ball));
    b->v6_rw.w_straight_hb_pen = std::max(0.0f, SanitizeFloat(rw->w_straight_hb_pen));
    b->v6_rw.w_touch = std::max(0.0f, SanitizeFloat(rw->w_touch));
    b->v6_rw.w_first_touch = std::max(0.0f, SanitizeFloat(rw->w_first_touch));
    b->v6_rw.w_kickoff_win = std::max(0.0f, SanitizeFloat(rw->w_kickoff_win));
    b->v6_rw.w_shot = std::max(0.0f, SanitizeFloat(rw->w_shot));
    b->v6_rw.w_save = std::max(0.0f, SanitizeFloat(rw->w_save));
    b->v6_rw.w_aerial_hit = std::max(0.0f, SanitizeFloat(rw->w_aerial_hit));
    b->v6_rw.w_demo = std::max(0.0f, SanitizeFloat(rw->w_demo));
    b->v6_rw.w_smart_flip = std::max(0.0f, SanitizeFloat(rw->w_smart_flip));
    return 0;
}

int32_t rl_batch_pop_v6_stats(RLBatchEnv* b, RLV6Stats* out_stats) {
    if (b == nullptr || out_stats == nullptr) {
        return -1;
    }
    RLV6Stats total{};
    for (auto& st : b->v6_env_stats) {
        total.episodes += st.episodes;
        total.goals_blue += st.goals_blue;
        total.goals_orange += st.goals_orange;
        total.shots += st.shots;
        total.saves += st.saves;
        total.epic_saves += st.epic_saves;
        total.aerial_hits += st.aerial_hits;
        total.first_touches += st.first_touches;
        total.kickoff_wins += st.kickoff_wins;
        total.demos += st.demos;
        total.large_pads += st.large_pads;
        total.small_pads += st.small_pads;
        total.smart_flips += st.smart_flips;
        total.agent_steps += st.agent_steps;
        total.ground_steps += st.ground_steps;
        total.ground_hb_steps += st.ground_hb_steps;
        total.empty_boost_steps += st.empty_boost_steps;
        total.supersonic_steps += st.supersonic_steps;
        total.air_steps += st.air_steps;
        total.kickoff_episodes += st.kickoff_episodes;
        total.kickoff_ft_slot0 += st.kickoff_ft_slot0;
        total.sum_boost += st.sum_boost;
        total.sum_speed_kmh += st.sum_speed_kmh;
        total.sum_abs_goal += st.sum_abs_goal;
        total.sum_abs_field += st.sum_abs_field;
        total.sum_abs_b2g += st.sum_abs_b2g;
        total.sum_abs_save_boost += st.sum_abs_save_boost;
        total.sum_abs_pickup += st.sum_abs_pickup;
        total.sum_abs_speed += st.sum_abs_speed;
        total.sum_abs_c2b += st.sum_abs_c2b;
        total.sum_abs_hb_pen += st.sum_abs_hb_pen;
        total.sum_abs_touch += st.sum_abs_touch;
        total.sum_abs_kickoff += st.sum_abs_kickoff;
        total.sum_abs_events += st.sum_abs_events;
        total.sum_abs_flip += st.sum_abs_flip;
        st = RLV6Stats{};
    }
    *out_stats = total;
    return 0;
}

int32_t rl_batch_reset_v6(
    RLBatchEnv* b,
    float* out_obs_104_f32,
    uint8_t* out_mask_90_u8) {
    return BatchResetV6(b, out_obs_104_f32, out_mask_90_u8);
}

int32_t rl_batch_step_v6(
    RLBatchEnv* b,
    const float* actions_f32,
    float* out_obs_104_f32,
    uint8_t* out_mask_90_u8,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32) {
    return BatchStepV6(
        b, actions_f32, out_obs_104_f32, out_mask_90_u8, out_rewards_f32, out_dones_u8, out_info_f32);
}

int32_t rl_batch_step_scripted_v6(
    RLBatchEnv* b,
    const float* slot0_actions_f32,
    uint8_t opp_difficulty,
    float* out_obs_104_f32,
    uint8_t* out_mask_90_u8,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32) {
    return BatchStepScriptedV6(
        b, slot0_actions_f32, opp_difficulty, out_obs_104_f32, out_mask_90_u8,
        out_rewards_f32, out_dones_u8, out_info_f32);
}

int32_t rl_nn_eval_input_v4(
    const RLNNHandle* nn,
    const float* obs_104,
    const uint8_t* action_mask_90,
    float temperature,
    uint32_t* rng_state,
    RLCarInput* out_input,
    float* out_action_8) {
    if (nn == nullptr || obs_104 == nullptr || out_input == nullptr) {
        return -1;
    }
    uint32_t local_rng = (rng_state != nullptr) ? *rng_state : 0xA341316Cu;
    rl::CarInput ci{};
    if (!nn->policy.EvaluateV4(obs_104, action_mask_90, temperature, local_rng, ci, out_action_8)) {
        return -1;
    }
    if (rng_state != nullptr) {
        *rng_state = local_rng;
    }
    out_input->throttle = ci.throttle;
    out_input->steer = ci.steer;
    out_input->pitch = ci.pitch;
    out_input->yaw = ci.yaw;
    out_input->roll = ci.roll;
    out_input->jump = ci.jump ? 1u : 0u;
    out_input->boost = ci.boost ? 1u : 0u;
    out_input->handbrake = ci.handbrake ? 1u : 0u;
    out_input->use_item = ci.use_item ? 1u : 0u;
    return 0;
}

} // extern "C"
