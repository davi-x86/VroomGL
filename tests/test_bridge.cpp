#include "test_harness.hpp"

#include "bridge/rl_nn_policy.hpp"
#include "bridge/rl_obs_builder.hpp"
#include "bridge/rl_physics_c.h"
#include "core/constants.hpp"
#include "math/quat.hpp"
#include "physics/physics_world.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kAllPadsMask = (uint64_t{1} << rl::cfg::NUM_BOOST_PADS) - 1ULL;

void AppendU32LE(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void AppendF32LE(std::vector<uint8_t>& buf, float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    AppendU32LE(buf, bits);
}

struct LayerSpec {
    uint32_t in_dim;
    uint32_t out_dim;
    std::vector<float> weights;
    std::vector<float> bias;
};

std::vector<uint8_t> BuildPolicyBlob(
    uint32_t magic,
    uint32_t version,
    uint32_t obs_dim,
    uint32_t act_dim,
    uint32_t activation,
    const std::vector<LayerSpec>& layers) {
    std::vector<uint8_t> out;
    AppendU32LE(out, magic);
    AppendU32LE(out, version);
    AppendU32LE(out, obs_dim);
    AppendU32LE(out, act_dim);
    AppendU32LE(out, static_cast<uint32_t>(layers.size()));
    AppendU32LE(out, activation);
    for (const auto& l : layers) {
        AppendU32LE(out, l.in_dim);
        AppendU32LE(out, l.out_dim);
        for (float w : l.weights) {
            AppendF32LE(out, w);
        }
        for (float b : l.bias) {
            AppendF32LE(out, b);
        }
    }
    return out;
}

std::vector<LayerSpec> MakeValidTwoLayerSpecs() {
    LayerSpec l0{};
    l0.in_dim = 52u;
    l0.out_dim = 16u;
    l0.weights.resize(static_cast<size_t>(l0.out_dim) * l0.in_dim);
    l0.bias.resize(l0.out_dim);
    for (size_t i = 0; i < l0.weights.size(); ++i) {
        l0.weights[i] = 0.03f * static_cast<float>((static_cast<int>(i % 11u)) - 5);
    }
    for (size_t o = 0; o < l0.bias.size(); ++o) {
        l0.bias[o] = 0.05f * static_cast<float>(o % 4u);
    }

    LayerSpec l1{};
    l1.in_dim = 16u;
    l1.out_dim = 21u;
    l1.weights.resize(static_cast<size_t>(l1.out_dim) * l1.in_dim);
    l1.bias.resize(l1.out_dim);
    for (size_t i = 0; i < l1.weights.size(); ++i) {
        l1.weights[i] = 0.04f * static_cast<float>((static_cast<int>(i % 7u)) - 3);
    }
    // Craft clear biases so logits decode deterministically for zero-ish hidden activations
    for (size_t o = 0; o < l1.bias.size(); ++o) {
        l1.bias[o] = 0.0f;
    }
    return {l0, l1};
}

bool WriteBytesToFile(const char* path, const std::vector<uint8_t>& bytes) {
    std::FILE* fp = std::fopen(path, "wb");
    if (!fp) {
        return false;
    }
    const size_t written = std::fwrite(bytes.data(), 1u, bytes.size(), fp);
    std::fclose(fp);
    return written == bytes.size();
}

} // namespace

RL_TEST(Bridge_CAbiDeterminismAndKickoffReset) {
    RLWorld* w1 = rl_world_create(1u, 0u);
    RLWorld* w2 = rl_world_create(1u, 0u);
    RL_ASSERT(w1 != nullptr);
    RL_ASSERT(w2 != nullptr);

    RL_ASSERT_EQ(rl_world_num_cars(w1), static_cast<uint8_t>(2u));
    rl_world_reset_kickoff(w1, 1u, 4u);
    rl_world_reset_kickoff(w2, 1u, 4u);

    uint64_t mask = 0ULL;
    RL_ASSERT_EQ(rl_world_get_boost_pads_mask(w1, &mask), 0);
    RL_ASSERT_EQ(mask, kAllPadsMask);
    RL_ASSERT_EQ(rl_world_tick_count(w1), 0u);
    RL_ASSERT_EQ(rl_world_state_hash(w1), rl_world_state_hash(w2));

    RLCarInput blue_in{};
    blue_in.throttle = 1.0f;
    blue_in.boost = 1u;
    blue_in.steer = 0.25f;

    RLCarInput orange_in{};
    orange_in.throttle = 1.0f;
    orange_in.steer = -0.3f;

    for (int t = 0; t < 240; ++t) {
        RL_ASSERT_EQ(rl_world_set_input(w1, 0u, &blue_in), 0);
        RL_ASSERT_EQ(rl_world_set_input(w1, 1u, &orange_in), 0);
        RL_ASSERT_EQ(rl_world_set_input(w2, 0u, &blue_in), 0);
        RL_ASSERT_EQ(rl_world_set_input(w2, 1u, &orange_in), 0);
        rl_world_step(w1, 0.0f);
        rl_world_step(w2, -1.0f);
    }

    RL_ASSERT_EQ(rl_world_tick_count(w1), 240u);
    RL_ASSERT_EQ(rl_world_state_hash(w1), rl_world_state_hash(w2));

    // Consume a large boost pad and confirm reset_kickoff restores all pads & tick count
    RLCarState cs{};
    RL_ASSERT_EQ(rl_world_get_car(w1, 0u, &cs), 0);
    cs.pos[0] = -3072.0f;
    cs.pos[1] = -4096.0f;
    cs.pos[2] = rl::cfg::CAR_RESTING_Z;
    cs.boost = 10.0f;
    RL_ASSERT_EQ(rl_world_set_car(w1, 0u, &cs), 0);
    rl_world_step_n(w1, 2);
    RL_ASSERT_EQ(rl_world_get_boost_pads_mask(w1, &mask), 0);
    RL_ASSERT((mask & 1ULL) == 0ULL);

    rl_world_reset_kickoff(w1, 1u, 0u);
    RL_ASSERT_EQ(rl_world_tick_count(w1), 0u);
    RL_ASSERT_EQ(rl_world_get_boost_pads_mask(w1, &mask), 0);
    RL_ASSERT_EQ(mask, kAllPadsMask);

    // Team size clamping & FreePlay mode
    RLWorld* w_clamp_lo = rl_world_create(0u, 0u);
    RLWorld* w_clamp_hi = rl_world_create(9u, 0u);
    RLWorld* w_freeplay = rl_world_create(3u, 4u);
    RL_ASSERT_EQ(rl_world_num_cars(w_clamp_lo), static_cast<uint8_t>(2u));
    RL_ASSERT_EQ(rl_world_num_cars(w_clamp_hi), static_cast<uint8_t>(6u));
    RL_ASSERT_EQ(rl_world_num_cars(w_freeplay), static_cast<uint8_t>(1u));

    rl_world_destroy(w1);
    rl_world_destroy(w2);
    rl_world_destroy(w_clamp_lo);
    rl_world_destroy(w_clamp_hi);
    rl_world_destroy(w_freeplay);
}

RL_TEST(Bridge_PhysicsMechanicsSmoke) {
    RLWorld* w = rl_world_create(1u, 4u); // FreePlay single car
    RL_ASSERT(w != nullptr);

    // 1. Flip torque & Z-damping
    RLCarState cs{};
    RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
    cs.pos[0] = 0.0f;
    cs.pos[1] = 0.0f;
    cs.pos[2] = 600.0f;
    cs.vel[0] = 800.0f;
    cs.vel[1] = 0.0f;
    cs.vel[2] = 0.0f;
    cs.ang_vel[0] = 0.0f;
    cs.ang_vel[1] = 0.0f;
    cs.ang_vel[2] = 0.0f;
    cs.orient[0] = 0.0f;
    cs.orient[1] = 0.0f;
    cs.orient[2] = 0.0f;
    cs.orient[3] = 1.0f; // facing +X
    cs.on_ground = 0u;
    cs.has_jumped = 1u;
    cs.has_double_jumped = 0u;
    cs.has_flipped = 0u;
    cs.air_time_since_jump = 0.1f;
    RL_ASSERT_EQ(rl_world_set_car(w, 0u, &cs), 0);

    RLCarInput flip_in{};
    flip_in.pitch = -1.0f; // forward dodge
    flip_in.jump = 1u;
    RL_ASSERT_EQ(rl_world_set_input(w, 0u, &flip_in), 0);
    rl_world_step_n(w, 30); // 0.25s into flip (Z-damping active after 0.15s)

    RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
    RL_ASSERT_EQ(cs.has_flipped, static_cast<uint8_t>(1u));
    RL_ASSERT(cs.vel[0] > 1100.0f);
    // Undamped 0.25s free-fall would be -650*0.25 = -162.5; Z-damping keeps |vz| much smaller
    RL_ASSERT(cs.vel[2] > -120.0f);

    // 2. Wavedash: forward dodge just above ground -> lands on ground with speed boost
    rl_world_reset(w, 1u, 4u);
    RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
    cs.pos[0] = 0.0f;
    cs.pos[1] = -2000.0f;
    cs.pos[2] = 28.0f;
    cs.vel[0] = 600.0f;
    cs.vel[1] = 0.0f;
    cs.vel[2] = -60.0f;
    const rl::Quat tilt = rl::Quat::FromEuler(0.15f, 0.0f, 0.0f);
    cs.orient[0] = tilt.x;
    cs.orient[1] = tilt.y;
    cs.orient[2] = tilt.z;
    cs.orient[3] = tilt.w;
    cs.on_ground = 0u;
    cs.has_jumped = 1u;
    cs.has_double_jumped = 0u;
    cs.has_flipped = 0u;
    cs.air_time_since_jump = 0.2f;
    RL_ASSERT_EQ(rl_world_set_car(w, 0u, &cs), 0);

    RLCarInput wd_in{};
    wd_in.pitch = -1.0f;
    wd_in.jump = 1u;
    wd_in.throttle = 1.0f;
    RL_ASSERT_EQ(rl_world_set_input(w, 0u, &wd_in), 0);
    rl_world_step_n(w, 1);

    wd_in.pitch = 0.0f;
    wd_in.jump = 0u;
    RL_ASSERT_EQ(rl_world_set_input(w, 0u, &wd_in), 0);
    rl_world_step_n(w, 30); // 0.25s to land cleanly on all 4 wheels
    RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
    RL_ASSERT(cs.vel[0] > 950.0f);
    RL_ASSERT_EQ(cs.on_ground, static_cast<uint8_t>(1u));

    // 3. Car-ball extra impulse
    rl_world_reset(w, 1u, 4u);
    RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
    cs.pos[0] = -220.0f;
    cs.pos[1] = 0.0f;
    cs.pos[2] = rl::cfg::CAR_RESTING_Z;
    cs.vel[0] = 1500.0f;
    cs.vel[1] = 0.0f;
    cs.vel[2] = 0.0f;
    cs.orient[0] = 0.0f;
    cs.orient[1] = 0.0f;
    cs.orient[2] = 0.0f;
    cs.orient[3] = 1.0f;
    cs.on_ground = 1u;
    RL_ASSERT_EQ(rl_world_set_car(w, 0u, &cs), 0);

    RLBallState bs{};
    RL_ASSERT_EQ(rl_world_get_ball(w, &bs), 0);
    bs.pos[0] = 0.0f;
    bs.pos[1] = 0.0f;
    bs.pos[2] = rl::cfg::BALL_RADIUS;
    bs.vel[0] = 0.0f;
    bs.vel[1] = 0.0f;
    bs.vel[2] = 0.0f;
    RL_ASSERT_EQ(rl_world_set_ball(w, &bs), 0);

    RLCarInput drive_in{};
    drive_in.throttle = 1.0f;
    RL_ASSERT_EQ(rl_world_set_input(w, 0u, &drive_in), 0);
    bool touched = false;
    float recorded_impulse = 0.0f;
    for (int t = 0; t < 30; ++t) {
        rl_world_step(w, rl::cfg::DT);
        RLStepEvents ev{};
        RL_ASSERT_EQ(rl_world_get_events(w, &ev), 0);
        if (ev.num_ball_touches > 0u) {
            touched = true;
            recorded_impulse = ev.max_ball_impulse;
            RL_ASSERT_EQ(ev.last_touch_car_id, static_cast<uint8_t>(0u));
            RL_ASSERT_EQ(ev.last_touch_team, static_cast<uint8_t>(0u));
            break;
        }
    }
    RL_ASSERT(touched);
    RL_ASSERT(recorded_impulse > 1000.0f);
    RL_ASSERT_EQ(rl_world_get_ball(w, &bs), 0);
    RL_ASSERT(bs.vel[0] > 1500.0f); // Extra impulse pushes ball faster than car speed

    // 4. Analog powerslide rise (5/s) & fall (2/s)
    rl_world_reset(w, 1u, 4u);
    RLCarInput slide_on{};
    slide_on.throttle = 1.0f;
    slide_on.steer = 1.0f;
    slide_on.handbrake = 1u;
    RL_ASSERT_EQ(rl_world_set_input(w, 0u, &slide_on), 0);
    rl_world_step_n(w, 12); // 0.1s -> ~0.5
    RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
    RL_ASSERT_NEAR(cs.handbrake_val, 0.5f, 0.05f);

    RLCarInput slide_off{};
    slide_off.throttle = 1.0f;
    slide_off.handbrake = 0u;
    RL_ASSERT_EQ(rl_world_set_input(w, 0u, &slide_off), 0);
    rl_world_step_n(w, 12); // 0.1s -> ~0.5 - 0.2 = 0.3
    RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
    RL_ASSERT_NEAR(cs.handbrake_val, 0.3f, 0.05f);

    rl_world_destroy(w);
}

RL_TEST(Bridge_InputSanitizationAndBoundsSafety) {
    RL_ASSERT_EQ(rl_world_num_cars(nullptr), static_cast<uint8_t>(0u));
    RL_ASSERT_EQ(rl_world_tick_count(nullptr), 0u);
    RL_ASSERT_EQ(rl_world_state_hash(nullptr), 0ULL);
    rl_world_destroy(nullptr);
    rl_world_reset(nullptr, 1u, 0u);
    rl_world_reset_kickoff(nullptr, 1u, 0u);
    rl_world_step(nullptr, 0.01f);
    rl_world_step_n(nullptr, 5);

    RLWorld* w = rl_world_create(1u, 0u);
    RL_ASSERT(w != nullptr);

    RLCarInput in{};
    RLCarState cs{};
    RLBallState bs{};
    RLStepEvents ev{};
    uint64_t mask = 0ULL;
    float obs[RL_OBS_DIM]{};

    RL_ASSERT_EQ(rl_world_set_input(nullptr, 0u, &in), -1);
    RL_ASSERT_EQ(rl_world_set_input(w, 0u, nullptr), -1);
    RL_ASSERT_EQ(rl_world_set_input(w, 2u, &in), -1);
    RL_ASSERT_EQ(rl_world_get_car(w, 2u, &cs), -1);
    RL_ASSERT_EQ(rl_world_get_car(w, 0u, nullptr), -1);
    RL_ASSERT_EQ(rl_world_set_car(w, 2u, &cs), -1);
    RL_ASSERT_EQ(rl_world_set_car(w, 0u, nullptr), -1);
    RL_ASSERT_EQ(rl_world_get_ball(w, nullptr), -1);
    RL_ASSERT_EQ(rl_world_set_ball(w, nullptr), -1);
    RL_ASSERT_EQ(rl_world_get_events(w, nullptr), -1);
    RL_ASSERT_EQ(rl_world_get_boost_pads_mask(w, nullptr), -1);
    RL_ASSERT_EQ(rl_world_build_obs(w, 2u, obs), -1);
    RL_ASSERT_EQ(rl_world_build_obs(w, 0u, nullptr), -1);

    // NaN / Inf sanitization
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    in.throttle = qnan;
    in.steer = pinf;
    in.pitch = -pinf;
    in.yaw = 5.0f;
    in.roll = -5.0f;
    RL_ASSERT_EQ(rl_world_set_input(w, 0u, &in), 0);

    RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
    cs.pos[0] = qnan;
    cs.vel[1] = pinf;
    cs.ang_vel[2] = -pinf;
    cs.orient[0] = qnan;
    cs.orient[1] = 0.0f;
    cs.orient[2] = 0.0f;
    cs.orient[3] = 2.0f; // non-unit
    cs.boost = 500.0f;   // > 100
    RL_ASSERT_EQ(rl_world_set_car(w, 0u, &cs), 0);

    RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
    RL_ASSERT(std::isfinite(cs.pos[0]));
    RL_ASSERT(std::isfinite(cs.vel[1]));
    RL_ASSERT(std::isfinite(cs.ang_vel[2]));
    const float qnorm = std::sqrt(
        cs.orient[0] * cs.orient[0] + cs.orient[1] * cs.orient[1] +
        cs.orient[2] * cs.orient[2] + cs.orient[3] * cs.orient[3]);
    RL_ASSERT_NEAR(qnorm, 1.0f, 1e-5f);
    RL_ASSERT_NEAR(cs.boost, 100.0f, 1e-5f);

    bs.pos[0] = qnan;
    bs.pos[1] = 0.0f;
    bs.pos[2] = 92.75f;
    bs.vel[0] = pinf;
    bs.orient[3] = 3.0f;
    RL_ASSERT_EQ(rl_world_set_ball(w, &bs), 0);
    rl_world_step(w, qnan);

    RL_ASSERT_EQ(rl_world_build_obs(w, 0u, obs), 0);
    for (int i = 0; i < RL_OBS_DIM; ++i) {
        RL_ASSERT(std::isfinite(obs[i]));
    }
    RL_ASSERT_EQ(rl_world_get_events(w, &ev), 0);
    RL_ASSERT_EQ(rl_world_get_boost_pads_mask(w, &mask), 0);

    // Extreme finite quaternion magnitudes (e.g. 1e20f, 1e35f, 1e-30f) must normalize without overflow/underflow
    for (float scale : {1e20f, -1e20f, 1e35f, 1e-30f}) {
        cs.orient[0] = scale;
        cs.orient[1] = scale;
        cs.orient[2] = scale;
        cs.orient[3] = scale;
        RL_ASSERT_EQ(rl_world_set_car(w, 0u, &cs), 0);
        RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
        const float cq = std::sqrt(
            cs.orient[0] * cs.orient[0] + cs.orient[1] * cs.orient[1] +
            cs.orient[2] * cs.orient[2] + cs.orient[3] * cs.orient[3]);
        RL_ASSERT_NEAR(cq, 1.0f, 1e-5f);

        bs.orient[0] = scale;
        bs.orient[1] = 0.0f;
        bs.orient[2] = 0.0f;
        bs.orient[3] = 0.0f;
        RL_ASSERT_EQ(rl_world_set_ball(w, &bs), 0);
        RL_ASSERT_EQ(rl_world_get_ball(w, &bs), 0);
        const float bq = std::sqrt(
            bs.orient[0] * bs.orient[0] + bs.orient[1] * bs.orient[1] +
            bs.orient[2] * bs.orient[2] + bs.orient[3] * bs.orient[3]);
        RL_ASSERT_NEAR(bq, 1.0f, 1e-5f);
    }

    // Invalid RLBatchConfig checks
    RLBatchConfig bad{};
    RL_ASSERT(rl_batch_create(nullptr) == nullptr);
    RL_ASSERT(rl_batch_create(&bad) == nullptr);
    bad.num_envs = 1u;
    bad.team_size = 0u;
    bad.tick_skip = 1u;
    bad.max_episode_ticks = 10u;
    RL_ASSERT(rl_batch_create(&bad) == nullptr);
    bad.team_size = 4u;
    RL_ASSERT(rl_batch_create(&bad) == nullptr);
    bad.team_size = 1u;
    bad.tick_skip = 0u;
    RL_ASSERT(rl_batch_create(&bad) == nullptr);
    bad.tick_skip = 1u;
    bad.max_episode_ticks = 0u;
    RL_ASSERT(rl_batch_create(&bad) == nullptr);

    RL_ASSERT_EQ(rl_batch_num_envs(nullptr), 0u);
    RL_ASSERT_EQ(rl_batch_cars_per_env(nullptr), 0u);
    RL_ASSERT_EQ(rl_batch_reset(nullptr, obs), -1);
    rl_batch_destroy(nullptr);

    rl_world_destroy(w);
}

RL_TEST(Bridge_ObsSymmetryAndClosestOpponent) {
    RLWorld* w = rl_world_create(1u, 0u);
    RL_ASSERT(w != nullptr);

    // Symmetric Blue & Orange car states + symmetric ball at origin
    const rl::Quat q_blue = rl::Quat::FromEuler(0.15f, 0.7f, -0.25f);
    const rl::Quat q_rz{0.0f, 0.0f, 1.0f, 0.0f};
    const rl::Quat q_orange = q_rz * q_blue;

    RLCarState blue{};
    blue.pos[0] = -800.0f;
    blue.pos[1] = -1500.0f;
    blue.pos[2] = 220.0f;
    blue.vel[0] = 450.0f;
    blue.vel[1] = 900.0f;
    blue.vel[2] = 120.0f;
    blue.ang_vel[0] = 0.8f;
    blue.ang_vel[1] = -1.4f;
    blue.ang_vel[2] = 2.1f;
    blue.orient[0] = q_blue.x;
    blue.orient[1] = q_blue.y;
    blue.orient[2] = q_blue.z;
    blue.orient[3] = q_blue.w;
    blue.boost = 64.0f;
    blue.team = 0u;
    blue.on_ground = 0u;
    blue.has_jumped = 1u;
    blue.air_time_since_jump = 0.5f;

    RLCarState orange{};
    orange.pos[0] = -blue.pos[0];
    orange.pos[1] = -blue.pos[1];
    orange.pos[2] = blue.pos[2];
    orange.vel[0] = -blue.vel[0];
    orange.vel[1] = -blue.vel[1];
    orange.vel[2] = blue.vel[2];
    orange.ang_vel[0] = -blue.ang_vel[0];
    orange.ang_vel[1] = -blue.ang_vel[1];
    orange.ang_vel[2] = blue.ang_vel[2];
    orange.orient[0] = q_orange.x;
    orange.orient[1] = q_orange.y;
    orange.orient[2] = q_orange.z;
    orange.orient[3] = q_orange.w;
    orange.boost = blue.boost;
    orange.team = 1u;
    orange.on_ground = 0u;
    orange.has_jumped = 1u;
    orange.air_time_since_jump = 0.5f;

    RLBallState ball{};
    ball.pos[2] = rl::cfg::BALL_RADIUS;
    RL_ASSERT_EQ(rl_world_set_ball(w, &ball), 0);
    RL_ASSERT_EQ(rl_world_set_car(w, 0u, &blue), 0);
    RL_ASSERT_EQ(rl_world_set_car(w, 1u, &orange), 0);

    float obs_blue[RL_OBS_DIM]{};
    float obs_orange[RL_OBS_DIM]{};
    RL_ASSERT_EQ(rl_world_build_obs(w, 0u, obs_blue), 0);
    RL_ASSERT_EQ(rl_world_build_obs(w, 1u, obs_orange), 0);

    for (int i = 0; i < RL_OBS_DIM; ++i) {
        RL_ASSERT_NEAR(obs_blue[i], obs_orange[i], 1e-5f);
    }
    RL_ASSERT_NEAR(obs_blue[26], 1.0f, 1e-6f); // within 1.25s flip window

    // Exceed flip window -> has_flip == 0
    blue.air_time_since_jump = rl::cfg::FLIP_WINDOW_SECONDS + 0.05f;
    RL_ASSERT_EQ(rl_world_set_car(w, 0u, &blue), 0);
    RL_ASSERT_EQ(rl_world_build_obs(w, 0u, obs_blue), 0);
    RL_ASSERT_NEAR(obs_blue[26], 0.0f, 1e-6f);

    // Large boost pad mirroring: consume pad 0 (-3072, -4096) with Blue car
    blue.pos[0] = -3072.0f;
    blue.pos[1] = -4096.0f;
    blue.pos[2] = rl::cfg::CAR_RESTING_Z;
    blue.boost = 0.0f;
    RL_ASSERT_EQ(rl_world_set_car(w, 0u, &blue), 0);
    rl_world_step_n(w, 1);

    RL_ASSERT_EQ(rl_world_build_obs(w, 0u, obs_blue), 0);
    RL_ASSERT_EQ(rl_world_build_obs(w, 1u, obs_orange), 0);
    RL_ASSERT_NEAR(obs_blue[46], 0.0f, 1e-6f);  // Blue sees pad 0 inactive at slot 0
    RL_ASSERT_NEAR(obs_orange[51], 0.0f, 1e-6f); // Orange sees pad 0 inactive at mirrored slot 5

    rl_world_destroy(w);

    // Closest opponent selection (2v2): prefer non-demolished, fallback to demolished
    RLWorld* w2v2 = rl_world_create(2u, 0u);
    RL_ASSERT(w2v2 != nullptr);
    rl_world_reset_kickoff(w2v2, 2u, 0u);

    RLCarState c0{};
    RLCarState o2{};
    RLCarState o3{};
    RL_ASSERT_EQ(rl_world_get_car(w2v2, 0u, &c0), 0);
    RL_ASSERT_EQ(rl_world_get_car(w2v2, 2u, &o2), 0);
    RL_ASSERT_EQ(rl_world_get_car(w2v2, 3u, &o3), 0);

    c0.pos[0] = 0.0f;
    c0.pos[1] = 0.0f;
    o2.pos[0] = 100.0f;
    o2.pos[1] = 0.0f;
    o2.is_demolished = 1u; // Closer but demolished
    o3.pos[0] = 1000.0f;
    o3.pos[1] = 0.0f;
    o3.is_demolished = 0u; // Farther but alive
    o3.boost = 88.0f;

    RL_ASSERT_EQ(rl_world_set_car(w2v2, 0u, &c0), 0);
    RL_ASSERT_EQ(rl_world_set_car(w2v2, 2u, &o2), 0);
    RL_ASSERT_EQ(rl_world_set_car(w2v2, 3u, &o3), 0);

    float obs_2v2[RL_OBS_DIM]{};
    RL_ASSERT_EQ(rl_world_build_obs(w2v2, 0u, obs_2v2), 0);
    RL_ASSERT_NEAR(obs_2v2[34], 1000.0f / rl::cfg::ARENA_EXTENT_X, 1e-5f);
    RL_ASSERT_NEAR(obs_2v2[45], 0.0f, 1e-6f);

    // Mark alive opponent demolished too -> fallback to closest demolished (o2)
    o3.is_demolished = 1u;
    RL_ASSERT_EQ(rl_world_set_car(w2v2, 3u, &o3), 0);
    RL_ASSERT_EQ(rl_world_build_obs(w2v2, 0u, obs_2v2), 0);
    RL_ASSERT_NEAR(obs_2v2[34], 100.0f / rl::cfg::ARENA_EXTENT_X, 1e-5f);
    RL_ASSERT_NEAR(obs_2v2[45], 1.0f, 1e-6f);

    rl_world_destroy(w2v2);

    // FreePlay zero-padded opponent obs
    RLWorld* wfp = rl_world_create(1u, 4u);
    RL_ASSERT(wfp != nullptr);
    RL_ASSERT_EQ(rl_world_build_obs(wfp, 0u, obs_2v2), 0);
    for (int i = 34; i < 46; ++i) {
        RL_ASSERT_NEAR(obs_2v2[i], 0.0f, 1e-6f);
    }
    rl_world_destroy(wfp);
}

RL_TEST(Bridge_BatchEnvEarlyBreakAndAutoReset) {
    // 1. Timeout truncation & early break at max_episode_ticks = 10 with tick_skip = 8
    RLBatchConfig cfg{};
    cfg.num_envs = 2u;
    cfg.team_size = 1u;
    cfg.tick_skip = 8u;
    cfg.max_episode_ticks = 10u;
    cfg.seed = 42u;
    cfg.w_goal = 10.0f;
    cfg.w_ball_vel_to_goal = 0.02f;
    cfg.w_touch = 0.15f;
    cfg.w_car_to_ball = 0.005f;
    cfg.w_demo = 0.50f;
    cfg.w_boost_pickup = 0.05f;

    RLBatchEnv* b1 = rl_batch_create(&cfg);
    RLBatchEnv* b2 = rl_batch_create(&cfg);
    RL_ASSERT(b1 != nullptr);
    RL_ASSERT(b2 != nullptr);
    RL_ASSERT_EQ(rl_batch_num_envs(b1), 2u);
    RL_ASSERT_EQ(rl_batch_cars_per_env(b1), 2u);

    std::vector<float> obs1(2u * 2u * RL_OBS_DIM, 0.0f);
    std::vector<float> obs2(2u * 2u * RL_OBS_DIM, 0.0f);
    std::vector<float> acts(2u * 2u * RL_ACT_CHANNELS, 0.0f);
    std::vector<float> rew1(2u * 2u, 0.0f);
    std::vector<float> rew2(2u * 2u, 0.0f);
    std::vector<uint8_t> done1(2u, 0u);
    std::vector<uint8_t> done2(2u, 0u);
    std::vector<float> info1(2u * 4u, 0.0f);

    RL_ASSERT_EQ(rl_batch_reset(b1, obs1.data()), 0);
    RL_ASSERT_EQ(rl_batch_reset(b2, obs2.data()), 0);
    for (size_t i = 0; i < obs1.size(); ++i) {
        RL_ASSERT_NEAR(obs1[i], obs2[i], 1e-6f);
    }

    // Drive Blue forward
    acts[0] = 1.0f;
    acts[RL_ACT_CHANNELS * 2 + 0] = 1.0f;

    RL_ASSERT_EQ(rl_batch_step(b1, acts.data(), obs1.data(), rew1.data(), done1.data(), info1.data()), 0);
    RL_ASSERT_EQ(rl_batch_step(b2, acts.data(), obs2.data(), rew2.data(), done2.data(), nullptr), 0);
    RL_ASSERT_EQ(done1[0], static_cast<uint8_t>(0u)); // 8 < 10
    RL_ASSERT_EQ(done1[1], static_cast<uint8_t>(0u));

    // Step 2: reaches tick 10 on substep 2 -> breaks early, done == 2 (timeout), auto-resets!
    RL_ASSERT_EQ(rl_batch_step(b1, acts.data(), obs1.data(), rew1.data(), done1.data(), info1.data()), 0);
    RL_ASSERT_EQ(rl_batch_step(b2, acts.data(), obs2.data(), rew2.data(), done2.data(), nullptr), 0);
    RL_ASSERT_EQ(done1[0], static_cast<uint8_t>(2u));
    RL_ASSERT_EQ(done1[1], static_cast<uint8_t>(2u));
    for (size_t i = 0; i < obs1.size(); ++i) {
        RL_ASSERT_NEAR(obs1[i], obs2[i], 1e-6f);
    }
    // After auto-reset, ball is back at (0, 0, BALL_RADIUS) and all 6 large boost pads are active
    RL_ASSERT_NEAR(obs1[0], 0.0f, 1e-5f);
    RL_ASSERT_NEAR(obs1[1], 0.0f, 1e-5f);
    for (int p = 46; p < 52; ++p) {
        RL_ASSERT_NEAR(obs1[p], 1.0f, 1e-6f);
    }

    // Verify episode_ticks reset to 0: takes 2 steps again to reach timeout
    RL_ASSERT_EQ(rl_batch_step(b1, acts.data(), obs1.data(), rew1.data(), done1.data(), info1.data()), 0);
    RL_ASSERT_EQ(done1[0], static_cast<uint8_t>(0u));
    RL_ASSERT_EQ(rl_batch_step(b1, acts.data(), obs1.data(), rew1.data(), done1.data(), info1.data()), 0);
    RL_ASSERT_EQ(done1[0], static_cast<uint8_t>(2u));

    rl_batch_destroy(b1);
    rl_batch_destroy(b2);

    // 2. Full goal + auto-reset check with StraightCenter kickoff (seed producing kickoff 4)
    RLBatchConfig gcfg{};
    gcfg.num_envs = 1u;
    gcfg.team_size = 1u;
    gcfg.tick_skip = 8u;
    gcfg.max_episode_ticks = 2400u;
    gcfg.w_goal = 10.0f;
    gcfg.w_ball_vel_to_goal = 0.02f;
    gcfg.w_touch = 0.15f;
    gcfg.w_car_to_ball = 0.005f;
    gcfg.w_demo = 0.50f;
    gcfg.w_boost_pickup = 0.05f;

    // Find a seed whose initial kickoff puts Blue at StraightCenter (car x=0, y=-4608)
    RLBatchEnv* gb = nullptr;
    std::vector<float> gobs(2u * RL_OBS_DIM, 0.0f);
    for (uint32_t s = 0; s < 50u; ++s) {
        gcfg.seed = s;
        gb = rl_batch_create(&gcfg);
        RL_ASSERT(gb != nullptr);
        RL_ASSERT_EQ(rl_batch_reset(gb, gobs.data()), 0);
        if (std::fabs(gobs[9]) < 1e-4f && gobs[10] < -0.8f) {
            break;
        }
        rl_batch_destroy(gb);
        gb = nullptr;
    }
    RL_ASSERT(gb != nullptr);

    std::vector<float> gacts(2u * RL_ACT_CHANNELS, 0.0f);
    // Blue drives straight toward ball & Orange goal (low shot under crossbar); Orange steers away
    gacts[0] = 1.0f;
    gacts[RL_ACT_CHANNELS + 0] = 1.0f;
    gacts[RL_ACT_CHANNELS + 1] = 1.0f;

    std::vector<float> grew(2u, 0.0f);
    std::vector<uint8_t> gdone(1u, 0u);
    std::vector<float> ginfo(4u, 0.0f);

    bool scored = false;
    for (int step = 0; step < 300; ++step) {
        RL_ASSERT_EQ(rl_batch_step(gb, gacts.data(), gobs.data(), grew.data(), gdone.data(), ginfo.data()), 0);
        if (gdone[0] == 1u) {
            scored = true;
            RL_ASSERT_NEAR(ginfo[0], 1.0f, 1e-6f); // Blue scored
            RL_ASSERT_NEAR(ginfo[1], 0.0f, 1e-6f);
            RL_ASSERT(grew[0] > 9.0f);
            RL_ASSERT(grew[1] < -9.0f);
            // Auto-reset puts ball back at center
            RL_ASSERT_NEAR(gobs[0], 0.0f, 1e-5f);
            RL_ASSERT_NEAR(gobs[1], 0.0f, 1e-5f);
            break;
        }
    }
    RL_ASSERT(scored);
    rl_batch_destroy(gb);
}

RL_TEST(Bridge_NNPolicyValidationAndRoundTrip) {
    const auto specs = MakeValidTwoLayerSpecs();
    // Set layer 1 biases so zero input yields deterministic action decoding
    auto crafted = specs;
    // [3,3,3,3,3]: (-1,0,+1) -> pick +1, 0, -1, +1, 0
    crafted[1].bias[2] = 5.0f;   // throttle = +1
    crafted[1].bias[4] = 5.0f;   // steer = 0
    crafted[1].bias[6] = 5.0f;   // pitch = -1
    crafted[1].bias[11] = 5.0f;  // yaw = +1
    crafted[1].bias[13] = 5.0f;  // roll = 0
    // [2,2,2]: jump=1, boost=0, handbrake=1
    crafted[1].bias[16] = 5.0f;
    crafted[1].bias[17] = 5.0f;
    crafted[1].bias[20] = 5.0f;

    const auto blob = BuildPolicyBlob(
        rl::nn::kFormatMagic, rl::nn::kFormatVersion,
        rl::nn::kObsDim, rl::nn::kActLogitsDim,
        static_cast<uint32_t>(rl::nn::Activation::ReLU),
        crafted);

    const char* tmp_path = "/tmp/rl_test_bridge_policy.bin";
    RL_ASSERT(WriteBytesToFile(tmp_path, blob));

    RLNNHandle* nn = rl_nn_load(tmp_path);
    RL_ASSERT(nn != nullptr);

    std::array<float, RL_OBS_DIM> obs{};
    for (size_t i = 0; i < obs.size(); ++i) {
        obs[i] = 0.02f * static_cast<float>((static_cast<int>(i % 5u)) - 2);
    }

    // Reference C++ computation
    std::array<float, 16> h{};
    for (uint32_t o = 0; o < 16u; ++o) {
        float acc = crafted[0].bias[o];
        for (uint32_t i = 0; i < 52u; ++i) {
            acc += crafted[0].weights[o * 52u + i] * obs[i];
        }
        h[o] = acc > 0.0f ? acc : 0.0f;
    }
    std::array<float, RL_ACT_LOGITS_DIM> ref_logits{};
    for (uint32_t o = 0; o < 21u; ++o) {
        float acc = crafted[1].bias[o];
        for (uint32_t i = 0; i < 16u; ++i) {
            acc += crafted[1].weights[o * 16u + i] * h[i];
        }
        ref_logits[o] = acc;
    }

    std::array<float, RL_ACT_LOGITS_DIM> got_logits{};
    RL_ASSERT_EQ(rl_nn_forward_logits(nn, obs.data(), got_logits.data()), 0);
    for (size_t i = 0; i < RL_ACT_LOGITS_DIM; ++i) {
        RL_ASSERT_NEAR(got_logits[i], ref_logits[i], 1e-5f);
    }

    RLCarInput decoded{};
    RL_ASSERT_EQ(rl_nn_eval_input(nn, obs.data(), &decoded), 0);
    RL_ASSERT_NEAR(decoded.throttle, 1.0f, 1e-6f);
    RL_ASSERT_NEAR(decoded.steer, 0.0f, 1e-6f);
    RL_ASSERT_NEAR(decoded.pitch, -1.0f, 1e-6f);
    RL_ASSERT_NEAR(decoded.yaw, 1.0f, 1e-6f);
    RL_ASSERT_NEAR(decoded.roll, 0.0f, 1e-6f);
    RL_ASSERT_EQ(decoded.jump, static_cast<uint8_t>(1u));
    RL_ASSERT_EQ(decoded.boost, static_cast<uint8_t>(0u));
    RL_ASSERT_EQ(decoded.handbrake, static_cast<uint8_t>(1u));

    // Reject NaN obs
    obs[0] = std::numeric_limits<float>::quiet_NaN();
    RL_ASSERT_EQ(rl_nn_forward_logits(nn, obs.data(), got_logits.data()), -1);
    RL_ASSERT_EQ(rl_nn_eval_input(nn, obs.data(), &decoded), -1);

    rl_nn_destroy(nn);
    rl_nn_destroy(nullptr);
    std::remove(tmp_path);

    // Test Tanh & Identity activations via NNPolicy::LoadFromMemory
    auto policy = std::make_unique<rl::nn::NNPolicy>();
    const auto tanh_blob = BuildPolicyBlob(
        rl::nn::kFormatMagic, rl::nn::kFormatVersion,
        rl::nn::kObsDim, rl::nn::kActLogitsDim,
        static_cast<uint32_t>(rl::nn::Activation::Tanh),
        specs);
    RL_ASSERT(policy->LoadFromMemory(tanh_blob.data(), tanh_blob.size()));

    // Malformed payload rejections
    auto check_reject = [&](const std::vector<uint8_t>& bad_blob) {
        RL_ASSERT(!policy->LoadFromMemory(bad_blob.data(), bad_blob.size()));
        RL_ASSERT(WriteBytesToFile(tmp_path, bad_blob));
        RL_ASSERT(rl_nn_load(tmp_path) == nullptr);
        std::remove(tmp_path);
    };

    check_reject(BuildPolicyBlob(0x12345678u, 1u, 52u, 21u, 1u, specs)); // bad magic
    check_reject(BuildPolicyBlob(rl::nn::kFormatMagic, 2u, 52u, 21u, 1u, specs)); // bad version
    check_reject(BuildPolicyBlob(rl::nn::kFormatMagic, 1u, 51u, 21u, 1u, specs)); // bad obs_dim
    check_reject(BuildPolicyBlob(rl::nn::kFormatMagic, 1u, 52u, 20u, 1u, specs)); // bad act_dim
    check_reject(BuildPolicyBlob(rl::nn::kFormatMagic, 1u, 52u, 21u, 3u, specs)); // bad act fn
    check_reject(BuildPolicyBlob(rl::nn::kFormatMagic, 1u, 52u, 21u, 1u, {})); // 0 layers

    {
        std::vector<LayerSpec> seven(7);
        for (int i = 0; i < 7; ++i) {
            seven[i].in_dim = (i == 0) ? 52u : 16u;
            seven[i].out_dim = (i == 6) ? 21u : 16u;
            seven[i].weights.assign(seven[i].in_dim * seven[i].out_dim, 0.0f);
            seven[i].bias.assign(seven[i].out_dim, 0.0f);
        }
        check_reject(BuildPolicyBlob(rl::nn::kFormatMagic, 1u, 52u, 21u, 1u, seven)); // > 6 layers
    }
    {
        auto bad_dim = specs;
        bad_dim[1].in_dim = 15u; // mismatch with layer 0 out_dim=16
        bad_dim[1].weights.assign(15u * 21u, 0.0f);
        check_reject(BuildPolicyBlob(rl::nn::kFormatMagic, 1u, 52u, 21u, 1u, bad_dim));
    }
    {
        auto bad_out = specs;
        bad_out[1].out_dim = 22u; // last layer != 21
        bad_out[1].weights.assign(16u * 22u, 0.0f);
        bad_out[1].bias.assign(22u, 0.0f);
        check_reject(BuildPolicyBlob(rl::nn::kFormatMagic, 1u, 52u, 21u, 1u, bad_out));
    }
    {
        auto bad_nan = specs;
        bad_nan[0].weights[3] = std::numeric_limits<float>::quiet_NaN();
        check_reject(BuildPolicyBlob(rl::nn::kFormatMagic, 1u, 52u, 21u, 1u, bad_nan));
    }
    {
        auto truncated = blob;
        truncated.pop_back();
        check_reject(truncated);
    }
    {
        auto trailing = blob;
        trailing.push_back(0x00u);
        check_reject(trailing);
    }
    RL_ASSERT(rl_nn_load("/tmp/does_not_exist_rl_policy_12345.bin") == nullptr);
}

RL_TEST(Bridge_ZeroAllocationHotPath) {
    RLWorld* w = rl_world_create(1u, 0u);
    RL_ASSERT(w != nullptr);

    RLBatchConfig cfg{};
    cfg.num_envs = 4u;
    cfg.team_size = 1u;
    cfg.tick_skip = 8u;
    cfg.max_episode_ticks = 24u; // forces auto-reset every 3 steps
    cfg.seed = 99u;
    cfg.w_goal = 10.0f;
    cfg.w_ball_vel_to_goal = 0.02f;
    cfg.w_touch = 0.15f;
    cfg.w_car_to_ball = 0.005f;
    cfg.w_demo = 0.50f;
    cfg.w_boost_pickup = 0.05f;

    RLBatchEnv* b = rl_batch_create(&cfg);
    RL_ASSERT(b != nullptr);

    const auto specs = MakeValidTwoLayerSpecs();
    const auto blob = BuildPolicyBlob(
        rl::nn::kFormatMagic, rl::nn::kFormatVersion,
        rl::nn::kObsDim, rl::nn::kActLogitsDim,
        static_cast<uint32_t>(rl::nn::Activation::ReLU),
        specs);
    const char* tmp_path = "/tmp/rl_test_zero_alloc_policy.bin";
    RL_ASSERT(WriteBytesToFile(tmp_path, blob));
    RLNNHandle* nn = rl_nn_load(tmp_path);
    RL_ASSERT(nn != nullptr);

    std::vector<float> obs(4u * 2u * RL_OBS_DIM, 0.0f);
    std::vector<float> acts(4u * 2u * RL_ACT_CHANNELS, 0.0f);
    std::vector<float> rew(4u * 2u, 0.0f);
    std::vector<uint8_t> done(4u, 0u);
    std::vector<float> info(4u * 4u, 0.0f);
    std::array<float, RL_OBS_DIM> single_obs{};
    std::array<float, RL_ACT_LOGITS_DIM> logits{};
    RLCarInput car_in{};
    car_in.throttle = 1.0f;
    RLStepEvents ev{};

    // Warm up once before counting
    RL_ASSERT_EQ(rl_batch_reset(b, obs.data()), 0);

#if RL_HAS_ALLOC_COUNTER
    rl::test::ResetAllocCount();
    rl::test::SetAllocCounting(true);
#endif

    for (int i = 0; i < 60; ++i) {
        RL_ASSERT_EQ(rl_world_set_input(w, 0u, &car_in), 0);
        rl_world_step(w, rl::cfg::DT);
        RL_ASSERT_EQ(rl_world_build_obs(w, 0u, single_obs.data()), 0);
        RL_ASSERT_EQ(rl_world_get_events(w, &ev), 0);

        RL_ASSERT_EQ(rl_nn_forward_logits(nn, single_obs.data(), logits.data()), 0);
        RL_ASSERT_EQ(rl_nn_eval_input(nn, single_obs.data(), &car_in), 0);

        RL_ASSERT_EQ(rl_batch_step(b, acts.data(), obs.data(), rew.data(), done.data(), info.data()), 0);
        if (i % 15 == 0) {
            RL_ASSERT_EQ(rl_batch_reset(b, obs.data()), 0);
        }
    }

#if RL_HAS_ALLOC_COUNTER
    rl::test::SetAllocCounting(false);
    RL_ASSERT_EQ(rl::test::GetAllocCount(), static_cast<std::size_t>(0));
#endif

    rl_nn_destroy(nn);
    std::remove(tmp_path);
    rl_batch_destroy(b);
    rl_world_destroy(w);
}

namespace {

struct LayerSpecLN {
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    bool has_ln = false;
    std::vector<float> weights;
    std::vector<float> bias;
    std::vector<float> ln_weight;
    std::vector<float> ln_bias;
};

std::vector<uint8_t> BuildPolicyBlobWithLN(
    uint32_t magic,
    uint32_t version,
    uint32_t obs_dim,
    uint32_t act_dim,
    uint32_t activation,
    const std::vector<LayerSpecLN>& layers) {
    std::vector<uint8_t> out;
    AppendU32LE(out, magic);
    AppendU32LE(out, version);
    AppendU32LE(out, obs_dim);
    AppendU32LE(out, act_dim);
    AppendU32LE(out, static_cast<uint32_t>(layers.size()));
    AppendU32LE(out, activation);
    for (const auto& l : layers) {
        AppendU32LE(out, l.in_dim);
        AppendU32LE(out, l.out_dim);
        for (float w : l.weights) {
            AppendF32LE(out, w);
        }
        for (float b : l.bias) {
            AppendF32LE(out, b);
        }
        if (l.has_ln) {
            for (float g : l.ln_weight) {
                AppendF32LE(out, g);
            }
            for (float lb : l.ln_bias) {
                AppendF32LE(out, lb);
            }
        }
    }
    return out;
}

std::vector<LayerSpecLN> MakeV2LayerSpecs(uint32_t width = 256u) {
    std::vector<LayerSpecLN> layers(4);
    const std::array<uint32_t, 4> in_dims = {{64u, width, width, width}};
    const std::array<uint32_t, 4> out_dims = {{width, width, width, 90u}};
    for (size_t l = 0; l < 4; ++l) {
        layers[l].in_dim = in_dims[l];
        layers[l].out_dim = out_dims[l];
        layers[l].has_ln = (l < 3);
        layers[l].weights.resize(static_cast<size_t>(out_dims[l]) * in_dims[l]);
        layers[l].bias.resize(out_dims[l]);
        for (size_t i = 0; i < layers[l].weights.size(); ++i) {
            const int v = static_cast<int>((i + l * 7u) % 13u) - 6;
            layers[l].weights[i] = 0.015f * static_cast<float>(v);
        }
        for (size_t o = 0; o < out_dims[l]; ++o) {
            layers[l].bias[o] = 0.01f * static_cast<float>(static_cast<int>((o + l) % 5u) - 2);
        }
        if (layers[l].has_ln) {
            layers[l].ln_weight.resize(out_dims[l]);
            layers[l].ln_bias.resize(out_dims[l]);
            for (size_t o = 0; o < out_dims[l]; ++o) {
                layers[l].ln_weight[o] = 0.9f + 0.02f * static_cast<float>(o % 9u);
                layers[l].ln_bias[o] = -0.05f + 0.01f * static_cast<float>(o % 11u);
            }
        }
    }
    return layers;
}

std::vector<LayerSpecLN> WarmStartV2ToV3Specs(const std::vector<LayerSpecLN>& v2) {
    std::vector<LayerSpecLN> v3 = v2;
    const uint32_t out_d = v2[0].out_dim;
    v3[0].in_dim = 88u;
    v3[0].weights.assign(static_cast<size_t>(out_d) * 88u, 0.0f);
    for (uint32_t o = 0; o < out_d; ++o) {
        for (uint32_t i = 0; i < 64u; ++i) {
            v3[0].weights[static_cast<size_t>(o) * 88u + i] =
                v2[0].weights[static_cast<size_t>(o) * 64u + i];
        }
    }
    return v3;
}

class ScopedBatchThreadsEnv {
public:
    explicit ScopedBatchThreadsEnv(const char* val) {
        if (const char* cur = std::getenv("RL_BATCH_THREADS")) {
            had_prev_ = true;
            prev_ = cur;
        }
        if (val != nullptr) {
            ::setenv("RL_BATCH_THREADS", val, 1);
        } else {
            ::unsetenv("RL_BATCH_THREADS");
        }
    }
    ~ScopedBatchThreadsEnv() {
        if (had_prev_) {
            ::setenv("RL_BATCH_THREADS", prev_.c_str(), 1);
        } else {
            ::unsetenv("RL_BATCH_THREADS");
        }
    }
private:
    bool had_prev_ = false;
    std::string prev_;
};

} // namespace

RL_TEST(Bridge_Obs88SymmetryHorizonsAndEdgeCases) {
    // 1. Blue <-> Orange R_z(pi) symmetry across all 88 floats via rl_world_build_obs88
    {
        RLWorld* w = rl_world_create(1u, 0u);
        RL_ASSERT(w != nullptr);

        const rl::Quat q_blue = rl::Quat::FromEuler(0.18f, 0.65f, -0.32f);
        const rl::Quat q_rz{0.0f, 0.0f, 1.0f, 0.0f};
        const rl::Quat q_orange = q_rz * q_blue;

        RLCarState blue{};
        blue.pos[0] = -750.0f;
        blue.pos[1] = -1400.0f;
        blue.pos[2] = 240.0f;
        blue.vel[0] = 520.0f;
        blue.vel[1] = 880.0f;
        blue.vel[2] = 160.0f;
        blue.ang_vel[0] = 0.7f;
        blue.ang_vel[1] = -1.2f;
        blue.ang_vel[2] = 1.9f;
        blue.orient[0] = q_blue.x;
        blue.orient[1] = q_blue.y;
        blue.orient[2] = q_blue.z;
        blue.orient[3] = q_blue.w;
        blue.boost = 55.0f;
        blue.team = 0u;
        blue.on_ground = 0u;
        blue.has_jumped = 1u;
        blue.air_time_since_jump = 0.4f;

        RLCarState orange = blue;
        orange.pos[0] = -blue.pos[0];
        orange.pos[1] = -blue.pos[1];
        orange.vel[0] = -blue.vel[0];
        orange.vel[1] = -blue.vel[1];
        orange.ang_vel[0] = -blue.ang_vel[0];
        orange.ang_vel[1] = -blue.ang_vel[1];
        orange.orient[0] = q_orange.x;
        orange.orient[1] = q_orange.y;
        orange.orient[2] = q_orange.z;
        orange.orient[3] = q_orange.w;
        orange.team = 1u;

        // Place ball at origin with non-zero z-spin-free velocity (Wait: keep ball symmetric under R_z(pi) -> (0,0,z) with (0,0,vz), OR run two mirrored worlds!)
        // Use two R_z(pi)-mirrored worlds so even asymmetric ball pos/vel/goal-heading can be checked!
        RLWorld* w_mir = rl_world_create(1u, 0u);
        RL_ASSERT(w_mir != nullptr);

        RLBallState ball{};
        ball.pos[0] = 320.0f;
        ball.pos[1] = 2800.0f;
        ball.pos[2] = 450.0f;
        ball.vel[0] = -150.0f;
        ball.vel[1] = 1950.0f; // heading into Orange net (+Y) -> +1 for Blue, -1 for Orange
        ball.vel[2] = 280.0f;
        ball.orient[3] = 1.0f;

        RLBallState ball_mir = ball;
        ball_mir.pos[0] = -ball.pos[0];
        ball_mir.pos[1] = -ball.pos[1];
        ball_mir.vel[0] = -ball.vel[0];
        ball_mir.vel[1] = -ball.vel[1]; // heading into Blue net (-Y) -> +1 for Orange in w_mir

        RL_ASSERT_EQ(rl_world_set_ball(w, &ball), 0);
        RL_ASSERT_EQ(rl_world_set_car(w, 0u, &blue), 0);
        RL_ASSERT_EQ(rl_world_set_car(w, 1u, &orange), 0);

        // In w_mir, swap Blue/Orange roles via R_z(pi): Orange car at mirrored Blue pos, Blue car at mirrored Orange pos
        RLCarState mir_orange = orange;
        mir_orange.id = 1u;
        RLCarState mir_blue = blue;
        mir_blue.id = 0u;
        RL_ASSERT_EQ(rl_world_set_ball(w_mir, &ball_mir), 0);
        RL_ASSERT_EQ(rl_world_set_car(w_mir, 0u, &mir_blue), 0);
        RL_ASSERT_EQ(rl_world_set_car(w_mir, 1u, &mir_orange), 0);

        const std::array<float, 8> prev_act = {{0.5f, -0.5f, 0.25f, -0.75f, 0.0f, 1.0f, 0.0f, 1.0f}};
        const std::array<float, 3> opp_prev_vel_for_blue = {{-220.0f, -640.0f, 80.0f}};
        const std::array<float, 3> opp_prev_vel_for_orange = {{-opp_prev_vel_for_blue[0], -opp_prev_vel_for_blue[1], opp_prev_vel_for_blue[2]}};

        std::array<float, RL_OBS_DIM_V3> obs_b{};
        std::array<float, RL_OBS_DIM_V3> obs_o_mir{};
        RL_ASSERT_EQ(rl_world_build_obs88(w, 0u, prev_act.data(), opp_prev_vel_for_blue.data(), obs_b.data()), 0);
        RL_ASSERT_EQ(rl_world_build_obs88(w_mir, 1u, prev_act.data(), opp_prev_vel_for_orange.data(), obs_o_mir.data()), 0);

        for (int i = 0; i < RL_OBS_DIM_V3; ++i) {
            RL_ASSERT(std::isfinite(obs_b[static_cast<size_t>(i)]));
            RL_ASSERT_NEAR(obs_b[static_cast<size_t>(i)], obs_o_mir[static_cast<size_t>(i)], 1e-5f);
        }
        // Ball heads into Orange net in w -> +1 for Blue; heads into Blue net in w_mir -> +1 for Orange
        RL_ASSERT_NEAR(obs_b[83], 1.0f, 1e-6f);
        RL_ASSERT_NEAR(obs_o_mir[83], 1.0f, 1e-6f);
        // First bounce occurs within 3s (< 1.0)
        RL_ASSERT(obs_b[82] > 0.0f && obs_b[82] < 1.0f);

        // In w itself, Orange sees goal_crossing_signed == -1.0f (own net)
        std::array<float, RL_OBS_DIM_V3> obs_o_same{};
        RL_ASSERT_EQ(rl_world_build_obs88(w, 1u, prev_act.data(), nullptr, obs_o_same.data()), 0);
        RL_ASSERT_NEAR(obs_o_same[83], -1.0f, 1e-6f);

        rl_world_destroy(w_mir);
        rl_world_destroy(w);
    }

    // 2. Exact 0-indexed horizons (points[59], points[119], points[179]), bounce, goal, opp_dv & edge cases
    {
        rl::MatchConfig mcfg{};
        mcfg.mode = rl::GameMode::Soccar;
        mcfg.team_size = 1u;
        rl::PhysicsWorld world(mcfg);
        world.PlaceCar(0u, rl::Vec3{0.0f, -1000.0f, rl::cfg::CAR_RESTING_Z}, rl::Quat::Identity(),
                       rl::Vec3{100.0f, 0.0f, 0.0f});
        world.PlaceCar(1u, rl::Vec3{0.0f, 1000.0f, rl::cfg::CAR_RESTING_Z}, rl::Quat::Identity(),
                       rl::Vec3{500.0f, -300.0f, 200.0f});
        world.PlaceBall(rl::Vec3{123.0f, -456.0f, 321.0f}, rl::Vec3{10.0f, 20.0f, 30.0f});

        rl::BallPrediction pred{};
        pred.count = rl::cfg::BALL_PREDICTION_STEPS;
        for (int i = 0; i < pred.count; ++i) {
            pred.points[static_cast<size_t>(i)].pos = rl::Vec3{
                static_cast<float>(i) * 10.0f,
                static_cast<float>(i) * -5.0f,
                100.0f + static_cast<float>(i)
            };
            pred.points[static_cast<size_t>(i)].vel = rl::Vec3{
                static_cast<float>(i) * 12.0f,
                static_cast<float>(i) * 6.0f,
                -static_cast<float>(i) * 3.0f
            };
        }
        pred.first_bounce_idx = 89; // (89 + 1) * (1/120) = 0.75s -> 0.75 / 3.0 = 0.25f
        pred.goal_crossing_idx = 140;
        pred.goal_crossing_team = static_cast<uint8_t>(rl::Team::Blue);

        const std::array<float, 8> prev_act{};
        const rl::Vec3 opp_prev{200.0f, 0.0f, -100.0f}; // dv = {300, -300, 300}
        std::array<float, RL_OBS_DIM_V3> obs{};
        rl::nn::BuildCanonicalObs88(world, 0u, prev_act.data(), pred, &opp_prev, obs.data());

        // Exact indices 59, 119, 179
        const std::array<int, 3> expected_idx = {{59, 119, 179}};
        for (int k = 0; k < 3; ++k) {
            const float idx_f = static_cast<float>(expected_idx[static_cast<size_t>(k)]);
            const int base = 64 + k * 6;
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 0)], (idx_f * 10.0f) / rl::cfg::ARENA_EXTENT_X, 1e-6f);
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 1)], (idx_f * -5.0f) / rl::cfg::ARENA_EXTENT_Y, 1e-6f);
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 2)], (100.0f + idx_f) / 2044.0f, 1e-6f);
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 3)], (idx_f * 12.0f) / rl::cfg::BALL_MAX_SPEED, 1e-6f);
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 4)], (idx_f * 6.0f) / rl::cfg::BALL_MAX_SPEED, 1e-6f);
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 5)], (-idx_f * 3.0f) / rl::cfg::BALL_MAX_SPEED, 1e-6f);
        }
        RL_ASSERT_NEAR(obs[82], 0.25f, 1e-6f);
        RL_ASSERT_NEAR(obs[83], 1.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[84], 300.0f / 600.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[85], -300.0f / 600.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[86], 300.0f / 600.0f, 1e-6f);

        // Orange perspective: goal_crossing_signed == -1.0f
        std::array<float, RL_OBS_DIM_V3> obs_orange{};
        rl::nn::BuildCanonicalObs88(world, 1u, prev_act.data(), pred, nullptr, obs_orange.data());
        RL_ASSERT_NEAR(obs_orange[83], -1.0f, 1e-6f);
        RL_ASSERT_NEAR(obs_orange[84], 0.0f, 1e-6f);
        RL_ASSERT_NEAR(obs_orange[85], 0.0f, 1e-6f);
        RL_ASSERT_NEAR(obs_orange[86], 0.0f, 1e-6f);

        // Clamping opp_dv to [-2, 2] and opp_time_to_ball_diff to [-2, 2]
        const rl::Vec3 huge_prev{-5000.0f, 5000.0f, -5000.0f};
        rl::nn::BuildCanonicalObs88(world, 0u, prev_act.data(), pred, &huge_prev, obs.data());
        RL_ASSERT_NEAR(obs[84], 2.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[85], -2.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[86], 2.0f, 1e-6f);

        // Non-finite opp_prev_vel -> opp_dv == 0
        const rl::Vec3 nan_prev{std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
        rl::nn::BuildCanonicalObs88(world, 0u, prev_act.data(), pred, &nan_prev, obs.data());
        RL_ASSERT_NEAR(obs[84], 0.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[85], 0.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[86], 0.0f, 1e-6f);

        // Demolished opponent -> opp_dv == 0 and opp_time_to_ball_diff == 0
        world.MutableCar(1u).is_demolished = true;
        rl::nn::BuildCanonicalObs88(world, 0u, prev_act.data(), pred, &opp_prev, obs.data());
        RL_ASSERT_NEAR(obs[84], 0.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[85], 0.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[86], 0.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[87], 0.0f, 1e-6f);
        world.MutableCar(1u).is_demolished = false;

        // prediction.count == 0 -> falls back to current ball pos/vel, bounce=1.0, goal=0.0
        rl::BallPrediction empty_pred{};
        empty_pred.count = 0;
        empty_pred.first_bounce_idx = 10;
        empty_pred.goal_crossing_idx = 20;
        rl::nn::BuildCanonicalObs88(world, 0u, prev_act.data(), empty_pred, &opp_prev, obs.data());
        for (int k = 0; k < 3; ++k) {
            const int base = 64 + k * 6;
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 0)], 123.0f / rl::cfg::ARENA_EXTENT_X, 1e-6f);
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 1)], -456.0f / rl::cfg::ARENA_EXTENT_Y, 1e-6f);
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 2)], 321.0f / 2044.0f, 1e-6f);
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 3)], 10.0f / rl::cfg::BALL_MAX_SPEED, 1e-6f);
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 4)], 20.0f / rl::cfg::BALL_MAX_SPEED, 1e-6f);
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 5)], 30.0f / rl::cfg::BALL_MAX_SPEED, 1e-6f);
        }
        RL_ASSERT_NEAR(obs[82], 1.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[83], 0.0f, 1e-6f);

        // Short prediction.count == 10 -> clamps indices to 9, ignores out-of-range bounce/goal
        rl::BallPrediction short_pred = pred;
        short_pred.count = 10;
        short_pred.first_bounce_idx = 25;
        short_pred.goal_crossing_idx = 50;
        rl::nn::BuildCanonicalObs88(world, 0u, prev_act.data(), short_pred, nullptr, obs.data());
        for (int k = 0; k < 3; ++k) {
            const int base = 64 + k * 6;
            RL_ASSERT_NEAR(obs[static_cast<size_t>(base + 0)], 90.0f / rl::cfg::ARENA_EXTENT_X, 1e-6f);
        }
        RL_ASSERT_NEAR(obs[82], 1.0f, 1e-6f);
        RL_ASSERT_NEAR(obs[83], 0.0f, 1e-6f);
    }

    // 3. FreePlay (no opponent) -> opp_dv == 0 and opp_time_to_ball_diff == 0
    {
        RLWorld* wfp = rl_world_create(1u, 4u);
        RL_ASSERT(wfp != nullptr);
        std::array<float, RL_OBS_DIM_V3> obs{};
        const std::array<float, 3> opp_prev = {{100.0f, 200.0f, 300.0f}};
        RL_ASSERT_EQ(rl_world_build_obs88(wfp, 0u, nullptr, opp_prev.data(), obs.data()), 0);
        for (int i = 84; i <= 87; ++i) {
            RL_ASSERT_NEAR(obs[static_cast<size_t>(i)], 0.0f, 1e-6f);
        }
        // Null/OOB bounds checks
        RL_ASSERT_EQ(rl_world_build_obs88(nullptr, 0u, nullptr, nullptr, obs.data()), -1);
        RL_ASSERT_EQ(rl_world_build_obs88(wfp, 1u, nullptr, nullptr, obs.data()), -1);
        RL_ASSERT_EQ(rl_world_build_obs88(wfp, 0u, nullptr, nullptr, nullptr), -1);
        rl_world_destroy(wfp);
    }
}

RL_TEST(Bridge_RLNNv3WarmStartBoundsAndZeroAlloc) {
    const auto v2_specs = MakeV2LayerSpecs(256u);
    const auto v3_specs = WarmStartV2ToV3Specs(v2_specs);

    const auto v2_blob = BuildPolicyBlobWithLN(
        rl::nn::kFormatMagic, rl::nn::kFormatVersionV2,
        rl::nn::kObsDimV2, rl::nn::kActLogitsDimV2,
        static_cast<uint32_t>(rl::nn::Activation::ReLU), v2_specs);
    const auto v3_blob = BuildPolicyBlobWithLN(
        rl::nn::kFormatMagic, rl::nn::kFormatVersionV3,
        rl::nn::kObsDimV3, rl::nn::kActLogitsDimV2,
        static_cast<uint32_t>(rl::nn::Activation::ReLU), v3_specs);

    const char* v2_path = "/tmp/rl_test_v2_policy.bin";
    const char* v3_path = "/tmp/rl_test_v3_policy.bin";
    RL_ASSERT(WriteBytesToFile(v2_path, v2_blob));
    RL_ASSERT(WriteBytesToFile(v3_path, v3_blob));

    RLNNHandle* nn_v2 = rl_nn_load(v2_path);
    RLNNHandle* nn_v3 = rl_nn_load(v3_path);
    RL_ASSERT(nn_v2 != nullptr);
    RL_ASSERT(nn_v3 != nullptr);

    // 1. Warm-start parity: v3 with arbitrary non-zero obs_88[64..87] matches v2 on obs_88[0..63]
    std::array<float, RL_OBS_DIM_V3> obs88{};
    for (size_t i = 0; i < 64u; ++i) {
        obs88[i] = 0.05f * static_cast<float>((static_cast<int>(i % 9u)) - 4);
    }
    for (size_t i = 64u; i < 88u; ++i) {
        obs88[i] = 1.75f * ((i % 2u == 0u) ? 1.0f : -1.0f);
    }
    std::array<float, RL_ACT_LOGITS_DIM_V2> logits_v2{};
    std::array<float, RL_ACT_LOGITS_DIM_V2> logits_v3{};
    RL_ASSERT_EQ(rl_nn_forward_logits(nn_v2, obs88.data(), logits_v2.data()), 0);
    RL_ASSERT_EQ(rl_nn_forward_logits(nn_v3, obs88.data(), logits_v3.data()), 0);
    for (size_t i = 0; i < RL_ACT_LOGITS_DIM_V2; ++i) {
        RL_ASSERT_NEAR(logits_v3[i], logits_v2[i], 1e-5f);
    }

    RLCarInput in_v2{};
    RLCarInput in_v3{};
    uint32_t rng_v2 = 123u;
    uint32_t rng_v3 = 123u;
    RL_ASSERT_EQ(rl_nn_eval_input_v2(nn_v2, obs88.data(), 0.0f, &rng_v2, &in_v2, nullptr), 0);
    RL_ASSERT_EQ(rl_nn_eval_input_v3(nn_v3, obs88.data(), 0.0f, &rng_v3, &in_v3, nullptr), 0);
    RL_ASSERT_NEAR(in_v2.throttle, in_v3.throttle, 1e-6f);
    RL_ASSERT_NEAR(in_v2.steer, in_v3.steer, 1e-6f);
    RL_ASSERT_EQ(in_v2.jump, in_v3.jump);
    RL_ASSERT_EQ(in_v2.boost, in_v3.boost);

    // 2. Strict cross-version bounds safety (v2 rejects v3, v3 rejects v2 & v1)
    RL_ASSERT_EQ(rl_nn_eval_input_v2(nn_v3, obs88.data(), 0.0f, &rng_v3, &in_v3, nullptr), -1);
    RL_ASSERT_EQ(rl_nn_eval_input_v3(nn_v2, obs88.data(), 0.0f, &rng_v2, &in_v2, nullptr), -1);

    const auto v1_blob = BuildPolicyBlob(
        rl::nn::kFormatMagic, rl::nn::kFormatVersion,
        rl::nn::kObsDim, rl::nn::kActLogitsDim,
        static_cast<uint32_t>(rl::nn::Activation::ReLU),
        MakeValidTwoLayerSpecs());
    const char* v1_path = "/tmp/rl_test_v1_compat_policy.bin";
    RL_ASSERT(WriteBytesToFile(v1_path, v1_blob));
    RLNNHandle* nn_v1 = rl_nn_load(v1_path);
    RL_ASSERT(nn_v1 != nullptr);
    RL_ASSERT_EQ(rl_nn_eval_input(nn_v1, obs88.data(), &in_v2), 0);
    RL_ASSERT_EQ(rl_nn_eval_input_v2(nn_v1, obs88.data(), 0.0f, &rng_v2, &in_v2, nullptr), -1);
    RL_ASSERT_EQ(rl_nn_eval_input_v3(nn_v1, obs88.data(), 0.0f, &rng_v3, &in_v3, nullptr), -1);
    rl_nn_destroy(nn_v1);
    std::remove(v1_path);

    // 3. Malformed v3 header/dimensions/truncation/NaN rejection
    auto policy = std::make_unique<rl::nn::NNPolicy>();
    auto check_reject_v3 = [&](const std::vector<uint8_t>& bad_blob) {
        RL_ASSERT(!policy->LoadFromMemory(bad_blob.data(), bad_blob.size()));
        const char* bad_path = "/tmp/rl_test_bad_v3_policy.bin";
        RL_ASSERT(WriteBytesToFile(bad_path, bad_blob));
        RL_ASSERT(rl_nn_load(bad_path) == nullptr);
        std::remove(bad_path);
    };
    check_reject_v3(BuildPolicyBlobWithLN(
        rl::nn::kFormatMagic, rl::nn::kFormatVersionV3, 64u, 90u, 1u, v2_specs)); // wrong obs_dim
    check_reject_v3(BuildPolicyBlobWithLN(
        rl::nn::kFormatMagic, rl::nn::kFormatVersionV3, 88u, 21u, 1u, v3_specs)); // wrong act_dim
    {
        auto bad_in = v3_specs;
        bad_in[0].in_dim = 87u;
        bad_in[0].weights.assign(static_cast<size_t>(bad_in[0].out_dim) * 87u, 0.0f);
        check_reject_v3(BuildPolicyBlobWithLN(
            rl::nn::kFormatMagic, rl::nn::kFormatVersionV3, 88u, 90u, 1u, bad_in));
    }
    {
        auto bad_nan = v3_specs;
        bad_nan[1].ln_weight[5] = std::numeric_limits<float>::quiet_NaN();
        check_reject_v3(BuildPolicyBlobWithLN(
            rl::nn::kFormatMagic, rl::nn::kFormatVersionV3, 88u, 90u, 1u, bad_nan));
    }
    {
        auto trunc = v3_blob;
        trunc.pop_back();
        check_reject_v3(trunc);
    }
    {
        auto extra = v3_blob;
        extra.push_back(0xAAu);
        check_reject_v3(extra);
    }

    // 4. Zero heap allocation across V5 C API & RLNN v3 hot path
    RLWorld* w = rl_world_create(1u, 0u);
    RL_ASSERT(w != nullptr);

    RLBatchConfig cfg{};
    cfg.num_envs = 4u;
    cfg.team_size = 1u;
    cfg.tick_skip = 4u;
    cfg.max_episode_ticks = 20u;
    cfg.seed = 321u;
    cfg.w_goal = 10.0f;
    cfg.w_ball_vel_to_goal = 0.02f;
    cfg.w_touch = 0.15f;
    cfg.w_car_to_ball = 0.005f;
    cfg.w_demo = 0.50f;
    cfg.w_boost_pickup = 0.05f;

    RLBatchEnv* b_sp = rl_batch_create(&cfg);
    RLBatchEnv* b_scr = rl_batch_create(&cfg);
    RL_ASSERT(b_sp != nullptr);
    RL_ASSERT(b_scr != nullptr);

    std::vector<float> obs_sp(4u * 2u * RL_OBS_DIM_V3, 0.0f);
    std::vector<float> obs_scr(4u * 2u * RL_OBS_DIM_V3, 0.0f);
    std::vector<float> acts_sp(4u * 2u * RL_ACT_CHANNELS, 0.0f);
    std::vector<float> acts_s0(4u * RL_ACT_CHANNELS, 0.0f);
    std::vector<float> rew(4u * 2u, 0.0f);
    std::vector<uint8_t> done(4u, 0u);
    std::vector<float> info(4u * 4u, 0.0f);
    std::array<float, 8> act_out{};
    const std::array<float, 3> opp_vel = {{100.0f, -50.0f, 0.0f}};

    RL_ASSERT_EQ(rl_batch_reset_v5(b_sp, obs_sp.data()), 0);
    RL_ASSERT_EQ(rl_batch_reset_v5(b_scr, obs_scr.data()), 0);
    RL_ASSERT_EQ(rl_world_build_obs88(w, 0u, nullptr, opp_vel.data(), obs88.data()), 0);

#if RL_HAS_ALLOC_COUNTER
    rl::test::ResetAllocCount();
    rl::test::SetAllocCounting(true);
#endif
    for (int i = 0; i < 40; ++i) {
        rl_world_step(w, rl::cfg::DT);
        RL_ASSERT_EQ(rl_world_build_obs88(w, 0u, act_out.data(), opp_vel.data(), obs88.data()), 0);
        RL_ASSERT_EQ(rl_nn_forward_logits(nn_v3, obs88.data(), logits_v3.data()), 0);
        RL_ASSERT_EQ(rl_nn_eval_input_v3(nn_v3, obs88.data(), 0.35f, &rng_v3, &in_v3, act_out.data()), 0);
        RL_ASSERT_EQ(rl_batch_step_v5(b_sp, acts_sp.data(), obs_sp.data(), rew.data(), done.data(), info.data()), 0);
        RL_ASSERT_EQ(rl_batch_step_scripted_v5(b_scr, acts_s0.data(), 7u, obs_scr.data(), rew.data(), done.data(), info.data()), 0);
        if (i % 12 == 0) {
            RL_ASSERT_EQ(rl_batch_reset_v5(b_sp, obs_sp.data()), 0);
            RL_ASSERT_EQ(rl_batch_reset_v5(b_scr, obs_scr.data()), 0);
        }
    }
#if RL_HAS_ALLOC_COUNTER
    rl::test::SetAllocCounting(false);
    RL_ASSERT_EQ(rl::test::GetAllocCount(), static_cast<std::size_t>(0));
#endif

    rl_batch_destroy(b_sp);
    rl_batch_destroy(b_scr);
    rl_world_destroy(w);
    rl_nn_destroy(nn_v2);
    rl_nn_destroy(nn_v3);
    std::remove(v2_path);
    std::remove(v3_path);
}

RL_TEST(Bridge_V5MultithreadDeterminismCurriculumAndBoostReward) {
    // 1. Bit-exact multithread determinism: RL_BATCH_THREADS=1 vs RL_BATCH_THREADS=4 (num_envs=12)
    {
        RLBatchConfig cfg{};
        cfg.num_envs = 12u;
        cfg.team_size = 1u;
        cfg.tick_skip = 4u;
        cfg.max_episode_ticks = 32u; // forces multiple auto-resets
        cfg.seed = 777u;
        cfg.w_goal = 10.0f;
        cfg.w_ball_vel_to_goal = 0.02f;
        cfg.w_touch = 0.15f;
        cfg.w_car_to_ball = 0.005f;
        cfg.w_demo = 0.50f;
        cfg.w_boost_pickup = 0.05f;

        auto run_v5_trace = [&](const char* threads_str,
                                std::vector<float>& out_sp_obs,
                                std::vector<float>& out_sp_rew,
                                std::vector<uint8_t>& out_sp_done,
                                std::vector<float>& out_scr_obs,
                                std::vector<float>& out_scr_rew,
                                std::vector<uint8_t>& out_scr_done) {
            ScopedBatchThreadsEnv guard(threads_str);
            RLBatchEnv* b_sp = rl_batch_create(&cfg);
            RLBatchEnv* b_scr = rl_batch_create(&cfg);
            RL_ASSERT(b_sp != nullptr);
            RL_ASSERT(b_scr != nullptr);

            const size_t obs_n = cfg.num_envs * 2u * RL_OBS_DIM_V3;
            const size_t rew_n = cfg.num_envs * 2u;
            std::vector<float> obs(obs_n, 0.0f);
            std::vector<float> acts_sp(cfg.num_envs * 2u * RL_ACT_CHANNELS, 0.0f);
            std::vector<float> acts_s0(cfg.num_envs * RL_ACT_CHANNELS, 0.0f);
            std::vector<float> rew(rew_n, 0.0f);
            std::vector<uint8_t> done(cfg.num_envs, 0u);
            std::vector<float> info(cfg.num_envs * 4u, 0.0f);

            for (uint32_t e = 0; e < cfg.num_envs; ++e) {
                acts_sp[(e * 2u + 0u) * RL_ACT_CHANNELS + 0u] = 1.0f;
                acts_sp[(e * 2u + 0u) * RL_ACT_CHANNELS + 6u] = 1.0f;
                acts_sp[(e * 2u + 1u) * RL_ACT_CHANNELS + 0u] = 1.0f;
                acts_sp[(e * 2u + 1u) * RL_ACT_CHANNELS + 1u] = (e % 2u == 0u) ? 0.4f : -0.4f;
                acts_s0[e * RL_ACT_CHANNELS + 0u] = 1.0f;
                acts_s0[e * RL_ACT_CHANNELS + 6u] = 1.0f;
            }

            RL_ASSERT_EQ(rl_batch_reset_v5(b_sp, obs.data()), 0);
            out_sp_obs = obs;
            for (int step = 0; step < 20; ++step) {
                RL_ASSERT_EQ(rl_batch_step_v5(b_sp, acts_sp.data(), obs.data(), rew.data(), done.data(), info.data()), 0);
                out_sp_obs.insert(out_sp_obs.end(), obs.begin(), obs.end());
                out_sp_rew.insert(out_sp_rew.end(), rew.begin(), rew.end());
                out_sp_done.insert(out_sp_done.end(), done.begin(), done.end());
            }

            RL_ASSERT_EQ(rl_batch_reset_v5(b_scr, obs.data()), 0);
            out_scr_obs = obs;
            for (int step = 0; step < 20; ++step) {
                RL_ASSERT_EQ(rl_batch_step_scripted_v5(b_scr, acts_s0.data(), 5u, obs.data(), rew.data(), done.data(), info.data()), 0);
                out_scr_obs.insert(out_scr_obs.end(), obs.begin(), obs.end());
                out_scr_rew.insert(out_scr_rew.end(), rew.begin(), rew.end());
                out_scr_done.insert(out_scr_done.end(), done.begin(), done.end());
            }

            rl_batch_destroy(b_sp);
            rl_batch_destroy(b_scr);
        };

        std::vector<float> sp_obs1, sp_rew1, scr_obs1, scr_rew1;
        std::vector<uint8_t> sp_done1, scr_done1;
        std::vector<float> sp_obs4, sp_rew4, scr_obs4, scr_rew4;
        std::vector<uint8_t> sp_done4, scr_done4;

        run_v5_trace("1", sp_obs1, sp_rew1, sp_done1, scr_obs1, scr_rew1, scr_done1);
        run_v5_trace("4", sp_obs4, sp_rew4, sp_done4, scr_obs4, scr_rew4, scr_done4);

        RL_ASSERT_EQ(sp_obs1.size(), sp_obs4.size());
        for (size_t i = 0; i < sp_obs1.size(); ++i) {
            RL_ASSERT_EQ(sp_obs1[i], sp_obs4[i]);
        }
        for (size_t i = 0; i < sp_rew1.size(); ++i) {
            RL_ASSERT_EQ(sp_rew1[i], sp_rew4[i]);
        }
        for (size_t i = 0; i < sp_done1.size(); ++i) {
            RL_ASSERT_EQ(sp_done1[i], sp_done4[i]);
        }
        for (size_t i = 0; i < scr_obs1.size(); ++i) {
            RL_ASSERT_EQ(scr_obs1[i], scr_obs4[i]);
        }
        for (size_t i = 0; i < scr_rew1.size(); ++i) {
            RL_ASSERT_EQ(scr_rew1[i], scr_rew4[i]);
        }
        for (size_t i = 0; i < scr_done1.size(); ++i) {
            RL_ASSERT_EQ(scr_done1[i], scr_done4[i]);
        }
    }

    // 2. opp_dv lifecycle in rl_batch_reset_v5 / rl_batch_step_v5 (0 on reset, non-zero on accel, 0 on auto-reset)
    {
        RLBatchConfig cfg{};
        cfg.num_envs = 2u;
        cfg.team_size = 1u;
        cfg.tick_skip = 4u;
        cfg.max_episode_ticks = 8u; // step 1: tick 4, step 2: tick 8 -> timeout auto-reset!
        cfg.seed = 1234u;
        cfg.w_goal = 10.0f;

        RLBatchEnv* b = rl_batch_create(&cfg);
        RL_ASSERT(b != nullptr);
        std::vector<float> obs(2u * 2u * RL_OBS_DIM_V3, 0.0f);
        std::vector<float> acts(2u * 2u * RL_ACT_CHANNELS, 0.0f);
        std::vector<float> rew(2u * 2u, 0.0f);
        std::vector<uint8_t> done(2u, 0u);
        std::vector<float> info(2u * 4u, 0.0f);

        RL_ASSERT_EQ(rl_batch_reset_v5(b, obs.data()), 0);
        for (uint32_t e = 0; e < 2u; ++e) {
            for (uint32_t c = 0; c < 2u; ++c) {
                const size_t base = (e * 2u + c) * RL_OBS_DIM_V3;
                RL_ASSERT_NEAR(obs[base + 84], 0.0f, 1e-6f);
                RL_ASSERT_NEAR(obs[base + 85], 0.0f, 1e-6f);
                RL_ASSERT_NEAR(obs[base + 86], 0.0f, 1e-6f);
            }
        }

        // Accelerate Orange (car 1) hard while Blue (car 0) stays still
        for (uint32_t e = 0; e < 2u; ++e) {
            acts[(e * 2u + 1u) * RL_ACT_CHANNELS + 0u] = 1.0f; // throttle
            acts[(e * 2u + 1u) * RL_ACT_CHANNELS + 6u] = 1.0f; // boost
        }
        RL_ASSERT_EQ(rl_batch_step_v5(b, acts.data(), obs.data(), rew.data(), done.data(), info.data()), 0);
        RL_ASSERT_EQ(done[0], static_cast<uint8_t>(0u));
        for (uint32_t e = 0; e < 2u; ++e) {
            const size_t base0 = (e * 2u + 0u) * RL_OBS_DIM_V3;
            const float dv_norm = std::fabs(obs[base0 + 84]) + std::fabs(obs[base0 + 85]) + std::fabs(obs[base0 + 86]);
            RL_ASSERT(dv_norm > 0.01f);
        }

        // Step 2 triggers timeout auto-reset (done == 2) -> opp_dv must reset cleanly to 0
        RL_ASSERT_EQ(rl_batch_step_v5(b, acts.data(), obs.data(), rew.data(), done.data(), info.data()), 0);
        RL_ASSERT_EQ(done[0], static_cast<uint8_t>(2u));
        RL_ASSERT_EQ(done[1], static_cast<uint8_t>(2u));
        for (uint32_t e = 0; e < 2u; ++e) {
            for (uint32_t c = 0; c < 2u; ++c) {
                const size_t base = (e * 2u + c) * RL_OBS_DIM_V3;
                RL_ASSERT_NEAR(obs[base + 84], 0.0f, 1e-6f);
                RL_ASSERT_NEAR(obs[base + 85], 0.0f, 1e-6f);
                RL_ASSERT_NEAR(obs[base + 86], 0.0f, 1e-6f);
            }
        }
        rl_batch_destroy(b);
    }

    // 3. V5 aerial curriculum (~30% aerial vs V4 ~15%)
    {
        constexpr uint32_t kNumEnvs = 400u;
        RLBatchConfig cfg{};
        cfg.num_envs = kNumEnvs;
        cfg.team_size = 1u;
        cfg.tick_skip = 4u;
        cfg.max_episode_ticks = 3600u;
        cfg.seed = 2026u;

        RLBatchEnv* b_v4 = rl_batch_create(&cfg);
        RLBatchEnv* b_v5 = rl_batch_create(&cfg);
        RL_ASSERT(b_v4 != nullptr && b_v5 != nullptr);

        std::vector<float> obs_v4(kNumEnvs * 2u * RL_OBS_DIM_V2, 0.0f);
        std::vector<float> obs_v5(kNumEnvs * 2u * RL_OBS_DIM_V3, 0.0f);
        RL_ASSERT_EQ(rl_batch_reset_v4(b_v4, obs_v4.data()), 0);
        RL_ASSERT_EQ(rl_batch_reset_v5(b_v5, obs_v5.data()), 0);

        int high_ball_v4 = 0;
        int high_ball_v5 = 0;
        for (uint32_t e = 0; e < kNumEnvs; ++e) {
            const float bz_v4 = obs_v4[e * 2u * RL_OBS_DIM_V2 + 2u] * 2044.0f;
            const float bz_v5 = obs_v5[e * 2u * RL_OBS_DIM_V3 + 2u] * 2044.0f;
            if (bz_v4 > 520.5f) {
                ++high_ball_v4;
            }
            if (bz_v5 > 520.5f) {
                ++high_ball_v5;
                // All V5 aerial spawns grant >= 45 boost
                const float boost_b = obs_v5[e * 2u * RL_OBS_DIM_V3 + 24u] * 100.0f;
                RL_ASSERT(boost_b >= 44.9f);
            }
        }
        // V4 (~10% >520 uu from 15% aerial) vs V5 (~22% >520 uu from 30% aerial)
        RL_ASSERT(high_ball_v4 >= 20 && high_ball_v4 <= 65);
        RL_ASSERT(high_ball_v5 >= 65 && high_ball_v5 <= 120);
        RL_ASSERT(high_ball_v5 > high_ball_v4 + 20);

        rl_batch_destroy(b_v4);
        rl_batch_destroy(b_v5);
    }

    // 4. V5 boost < 35 x2 pickup scaling vs V4 preservation
    {
        // Find a seed whose ResetEnvV4 places car 0 at StraightCenter kickoff (boost=33.3 < 35)
        uint32_t chosen_seed = 0u;
        bool found = false;
        RLBatchConfig probe_cfg{};
        probe_cfg.num_envs = 1u;
        probe_cfg.team_size = 1u;
        probe_cfg.tick_skip = 4u;
        probe_cfg.max_episode_ticks = 3600u;
        for (uint32_t s = 0u; s < 100u; ++s) {
            probe_cfg.seed = s;
            RLBatchEnv* bp = rl_batch_create(&probe_cfg);
            RL_ASSERT(bp != nullptr);
            std::vector<float> o(2u * RL_OBS_DIM_V3, 0.0f);
            RL_ASSERT_EQ(rl_batch_reset_v5(bp, o.data()), 0);
            // StraightCenter kickoff: ball at (0,0), car 0 at (0, -4608), boost == 33.3
            if (std::fabs(o[0]) < 1e-4f && std::fabs(o[1]) < 1e-4f &&
                std::fabs(o[9]) < 1e-4f && o[10] < -0.89f &&
                std::fabs(o[24] * 100.0f - 33.3f) < 0.2f) {
                chosen_seed = s;
                found = true;
                rl_batch_destroy(bp);
                break;
            }
            rl_batch_destroy(bp);
        }
        RL_ASSERT(found);

        RLBatchConfig bcfg{};
        bcfg.num_envs = 1u;
        bcfg.team_size = 1u;
        bcfg.tick_skip = 4u;
        bcfg.max_episode_ticks = 3600u;
        bcfg.seed = chosen_seed;
        bcfg.w_goal = 0.0f;
        bcfg.w_ball_vel_to_goal = 0.0f;
        bcfg.w_touch = 0.0f;
        bcfg.w_car_to_ball = 0.0f;
        bcfg.w_demo = 0.0f;
        bcfg.w_boost_pickup = 10.0f;

        RLBatchEnv* b4 = rl_batch_create(&bcfg);
        RLBatchEnv* b5 = rl_batch_create(&bcfg);
        RL_ASSERT(b4 != nullptr && b5 != nullptr);

        const RLV4RewardWeights zero_rw{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        RL_ASSERT_EQ(rl_batch_set_v4_reward_weights(b4, &zero_rw), 0);
        RL_ASSERT_EQ(rl_batch_set_v4_reward_weights(b5, &zero_rw), 0);

        std::vector<float> o4(2u * RL_OBS_DIM_V2, 0.0f);
        std::vector<float> o5(2u * RL_OBS_DIM_V3, 0.0f);
        RL_ASSERT_EQ(rl_batch_reset_v4(b4, o4.data()), 0);
        RL_ASSERT_EQ(rl_batch_reset_v5(b5, o5.data()), 0);

        std::array<float, 2u * RL_ACT_CHANNELS> acts{};
        acts[0] = 1.0f; // car 0 drives straight north over small pad at (0, -4240), then (0, -2816)
        std::array<float, 2u> r4{};
        std::array<float, 2u> r5{};
        uint8_t d4 = 0u, d5 = 0u;
        std::array<float, 4> info4{};
        std::array<float, 4> info5{};

        int pickup_events = 0;
        for (int step = 0; step < 60; ++step) {
            RL_ASSERT_EQ(rl_batch_step_v4(b4, acts.data(), o4.data(), r4.data(), &d4, info4.data()), 0);
            RL_ASSERT_EQ(rl_batch_step_v5(b5, acts.data(), o5.data(), r5.data(), &d5, info5.data()), 0);
            if (info4[3] > 0.5f) {
                ++pickup_events;
                if (pickup_events == 1) {
                    // First pad at boost=33.3 < 35 -> V5 is 2x V4
                    RL_ASSERT(r4[0] > 2.5f && r4[0] < 3.2f);
                    RL_ASSERT(r5[0] > 5.2f && r5[0] < 6.2f);
                    RL_ASSERT_NEAR(r5[0], 2.0f * r4[0], 0.02f);
                } else if (pickup_events == 2) {
                    // Second pad at boost=45.3 >= 35 -> V5 matches V4 (1x)
                    RL_ASSERT_NEAR(r5[0], r4[0], 0.02f);
                    break;
                }
            }
        }
        RL_ASSERT_EQ(pickup_events, 2);

        rl_batch_destroy(b4);
        rl_batch_destroy(b5);
    }
}

RL_TEST(Bridge_ActionMask90SpeedflipAutoFlipAndMirrorEquivariance) {
    const auto& lut_v3 = rl::nn::GetLookupTable90();
    const auto& lut_v6 = rl::nn::GetLookupTable90V6();

    // 1. Verify LUT90V6 aerial rows [42..89] have handbrake=0 and jump rows [24..41] have throttle=1, hb=0
    for (uint32_t i = 0u; i < 24u; ++i) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            RL_ASSERT_NEAR(lut_v6[i][k], lut_v3[i][k], 1e-6f);
        }
    }
    for (uint32_t i = 24u; i < 42u; ++i) {
        RL_ASSERT_NEAR(lut_v6[i][0], 1.0f, 1e-6f);
        RL_ASSERT_NEAR(lut_v6[i][5], 1.0f, 1e-6f);
        RL_ASSERT_NEAR(lut_v6[i][7], 0.0f, 1e-6f);
    }
    for (uint32_t i = 42u; i < 90u; ++i) {
        RL_ASSERT_NEAR(lut_v6[i][5], 0.0f, 1e-6f);
        RL_ASSERT_NEAR(lut_v6[i][7], 0.0f, 1e-6f);
    }

    // 2. Build exact Left<->Right mirror permutation on LUT90
    std::array<uint32_t, 90> mirror_perm{};
    for (uint32_t i = 0u; i < 90u; ++i) {
        auto m = lut_v3[i];
        m[1] = -m[1]; // steer
        m[3] = -m[3]; // yaw
        m[4] = -m[4]; // roll
        uint32_t best = 0u;
        float best_d = 1e9f;
        for (uint32_t j = 0u; j < 90u; ++j) {
            float d = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const float diff = lut_v3[j][k] - m[k];
                d += diff * diff;
            }
            if (d < best_d) {
                best_d = d;
                best = j;
            }
        }
        RL_ASSERT_NEAR(best_d, 0.0f, 1e-6f);
        mirror_perm[i] = best;
    }

    // 3. Exhaustive 1024-state check: perm(mask(s)) == mask(Ms), zero aerial on ground, zero boost when empty
    for (uint32_t bits = 0u; bits < 1024u; ++bits) {
        rl::CarState car{};
        car.on_ground = ((bits & 1u) != 0u);
        car.boost = ((bits & 2u) != 0u) ? 50.0f : 0.0f;
        const bool prev_jump = ((bits & 4u) != 0u);
        car.is_jumping = ((bits & 8u) != 0u);
        car.has_jumped = ((bits & 16u) != 0u);
        car.has_double_jumped = ((bits & 32u) != 0u);
        car.has_flipped = ((bits & 64u) != 0u);
        car.air_time_since_jump = ((bits & 128u) != 0u) ? 2.0f : 0.1f;
        car.is_auto_flipping = ((bits & 256u) != 0u);
        car.has_world_contact = ((bits & 512u) != 0u);

        std::array<uint8_t, 90> mask{};
        rl::nn::ComputeActionMask90(car, prev_jump, mask.data());

        uint32_t valid_cnt = 0u;
        for (uint32_t i = 0u; i < 90u; ++i) {
            valid_cnt += mask[i];
            // Exact L<->R equivariance: perm(mask(s)) == mask(Ms) (prevents KL -1e9 explosion!)
            RL_ASSERT_EQ(mask[i], mask[mirror_perm[i]]);
            if (car.on_ground && i >= 42u) {
                RL_ASSERT_EQ(mask[i], static_cast<uint8_t>(0u));
            }
            if (car.boost < 1.0f && lut_v3[i][6] > 0.5f) {
                RL_ASSERT_EQ(mask[i], static_cast<uint8_t>(0u));
            }
        }
        RL_ASSERT(valid_cnt > 0u);
    }

    // 4. Live physics Speedflip test: tick 0 jump=1 -> tick 4 jump=0 -> tick 8 diagonal flip unmasked & executes!
    {
        RLWorld* w = rl_world_create(1u, static_cast<uint8_t>(rl::GameMode::Soccar));
        RL_ASSERT(w != nullptr);
        rl_world_reset_kickoff(w, 1u, 0u);

        // Drive forward 16 ticks to build speed
        RLCarInput drive{};
        drive.throttle = 1.0f;
        drive.boost = 1u;
        RL_ASSERT_EQ(rl_world_set_input(w, 0u, &drive), 0);
        rl_world_step_n(w, 16);

        // Decision tick 0: verify on ground, jump=1 (roll==0) unmasked, aerials masked
        std::array<uint8_t, 90> mask0{};
        RL_ASSERT_EQ(rl_world_action_mask_90(w, 0u, 0u, mask0.data()), 0);
        RL_ASSERT_EQ(mask0[42], static_cast<uint8_t>(0u));
        // Find jump action (pitch=0, roll=0, boost=1) in [24..41]
        uint32_t jump_idx = 90u;
        uint32_t diag_flip_idx = 90u;
        for (uint32_t i = 24u; i < 42u; ++i) {
            if (std::fabs(lut_v6[i][2]) < 0.1f && std::fabs(lut_v6[i][4]) < 0.1f && lut_v6[i][6] > 0.5f) {
                jump_idx = i;
            }
            if (lut_v6[i][2] < -0.5f && lut_v6[i][4] > 0.5f && lut_v6[i][6] > 0.5f) {
                diag_flip_idx = i;
            }
        }
        RL_ASSERT(jump_idx < 42u && diag_flip_idx < 42u);
        RL_ASSERT_EQ(mask0[jump_idx], static_cast<uint8_t>(1u));
        RL_ASSERT_EQ(mask0[diag_flip_idx], static_cast<uint8_t>(0u)); // on ground: no redundant roll!=0 jumps

        // Apply jump=1 for 4 physics ticks (decision tick 0)
        RLCarInput in_jump{};
        in_jump.throttle = 1.0f;
        in_jump.jump = 1u;
        in_jump.boost = 1u;
        RL_ASSERT_EQ(rl_world_set_input(w, 0u, &in_jump), 0);
        rl_world_step_n(w, 4);

        // Decision tick 1 (tick 4): release jump (jump=0) for 4 physics ticks
        RLCarInput in_rel{};
        in_rel.throttle = 1.0f;
        in_rel.jump = 0u;
        in_rel.boost = 1u;
        RL_ASSERT_EQ(rl_world_set_input(w, 0u, &in_rel), 0);
        rl_world_step_n(w, 4);

        // Decision tick 2 (tick 8): prev_jump=0 -> ALL 18 directional flips (including diagonal speedflip) MUST be unmasked!
        std::array<uint8_t, 90> mask2{};
        RL_ASSERT_EQ(rl_world_action_mask_90(w, 0u, 0u, mask2.data()), 0);
        for (uint32_t i = 24u; i < 42u; ++i) {
            RL_ASSERT_EQ(mask2[i], static_cast<uint8_t>(1u));
        }
        RL_ASSERT_EQ(mask2[diag_flip_idx], static_cast<uint8_t>(1u));

        // Execute diagonal speedflip and verify physics sets has_flipped == 1
        RLCarInput in_flip{};
        in_flip.throttle = lut_v6[diag_flip_idx][0];
        in_flip.pitch = lut_v6[diag_flip_idx][2];
        in_flip.roll = lut_v6[diag_flip_idx][4];
        in_flip.jump = 1u;
        in_flip.boost = 1u;
        RL_ASSERT_EQ(rl_world_set_input(w, 0u, &in_flip), 0);
        rl_world_step_n(w, 4);

        RLCarState cs{};
        RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
        RL_ASSERT_EQ(cs.has_flipped, static_cast<uint8_t>(1u));

        // After flip is used, all [24..41] dodge actions must be masked while airborne
        std::array<uint8_t, 90> mask3{};
        RL_ASSERT_EQ(rl_world_action_mask_90(w, 0u, 0u, mask3.data()), 0);
        for (uint32_t i = 24u; i < 42u; ++i) {
            RL_ASSERT_EQ(mask3[i], static_cast<uint8_t>(0u));
        }
        rl_world_destroy(w);
    }

    // 5. Upside-down roof Auto-Flip test: jump=1 must stay unmasked and trigger auto-flip
    {
        RLWorld* w = rl_world_create(1u, static_cast<uint8_t>(rl::GameMode::Soccar));
        RL_ASSERT(w != nullptr);
        rl_world_reset_kickoff(w, 1u, 0u);

        RLCarState cs{};
        RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
        // Flip car 180 deg around X axis (upside down on roof)
        cs.pos[2] = 30.0f;
        cs.orient[0] = 1.0f;
        cs.orient[1] = 0.0f;
        cs.orient[2] = 0.0f;
        cs.orient[3] = 0.0f;
        cs.on_ground = 0u;
        cs.has_jumped = 1u;
        cs.has_double_jumped = 1u;
        cs.has_flipped = 1u;
        cs.boost = 0.0f;
        RL_ASSERT_EQ(rl_world_set_car(w, 0u, &cs), 0);

        RLCarInput idle{};
        RL_ASSERT_EQ(rl_world_set_input(w, 0u, &idle), 0);
        rl_world_step_n(w, 12);

        RL_ASSERT_EQ(rl_world_get_car(w, 0u, &cs), 0);
        RL_ASSERT_EQ(cs.on_ground, static_cast<uint8_t>(0u));
        RL_ASSERT_EQ(cs.has_world_contact, static_cast<uint8_t>(1u));

        std::array<uint8_t, 90> mask_roof{};
        RL_ASSERT_EQ(rl_world_action_mask_90(w, 0u, 0u, mask_roof.data()), 0);
        uint32_t roof_jump_valid = 0u;
        for (uint32_t i = 24u; i < 42u; ++i) {
            roof_jump_valid += mask_roof[i];
        }
        // boost==0, roll==0 -> 3 pitch bins allowed for auto-flip
        RL_ASSERT_EQ(roof_jump_valid, 3u);

        rl_world_destroy(w);
    }

    // 6. Verify EvaluateV3Masked respects mask and use_v6_lut toggle
    {
        auto make_v3_blob = [](uint32_t winning_idx) {
            std::vector<uint8_t> buf;
            auto push_u32 = [&](uint32_t v) {
                for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (b * 8)) & 0xFFu));
            };
            auto push_f32 = [&](float v) {
                uint32_t bits = 0u;
                std::memcpy(&bits, &v, sizeof(bits));
                push_u32(bits);
            };
            push_u32(rl::nn::kFormatMagic);
            push_u32(rl::nn::kFormatVersionV3);
            push_u32(rl::nn::kObsDimV3);
            push_u32(rl::nn::kActLogitsDimV2);
            push_u32(1u); // single linear layer 88 -> 90
            push_u32(static_cast<uint32_t>(rl::nn::Activation::ReLU));
            push_u32(rl::nn::kObsDimV3);
            push_u32(rl::nn::kActLogitsDimV2);
            for (uint32_t i = 0u; i < rl::nn::kObsDimV3 * rl::nn::kActLogitsDimV2; ++i) push_f32(0.0f);
            for (uint32_t i = 0u; i < rl::nn::kActLogitsDimV2; ++i) {
                float bias = -1.0f;
                if (i == winning_idx) bias = 10.0f;
                else if (i == 16u) bias = 5.0f; // ground fallback
                push_f32(bias);
            }
            return buf;
        };

        auto blob = make_v3_blob(50u); // aerial index 50 wins logits
        rl::nn::NNPolicy pol;
        RL_ASSERT(pol.LoadFromMemory(blob.data(), blob.size()));

        std::array<float, rl::nn::kObsDimV3> obs{};
        uint32_t rng = 1u;
        rl::CarInput ci_v3{};
        rl::CarInput ci_v6{};
        rl::CarInput ci_masked{};
        RL_ASSERT(pol.EvaluateV3Masked(obs.data(), nullptr, false, 0.0f, rng, ci_v3, nullptr));
        RL_ASSERT(pol.EvaluateV3Masked(obs.data(), nullptr, true, 0.0f, rng, ci_v6, nullptr));
        RL_ASSERT(ci_v3.handbrake);   // legacy LUT90 has hb=1 on aerial idx 50
        RL_ASSERT(!ci_v6.handbrake);  // V6 LUT90 has hb=0 on aerial idx 50

        // Mask out aerial idx 50 -> must pick idx 16 (ground) instead!
        std::array<uint8_t, 90> m{};
        m.fill(1u);
        m[50] = 0u;
        std::array<float, 8> act8{};
        RL_ASSERT(pol.EvaluateV3Masked(obs.data(), m.data(), true, 0.0f, rng, ci_masked, act8.data()));
        for (int k = 0; k < 8; ++k) {
            RL_ASSERT_NEAR(act8[k], lut_v6[16][k], 1e-6f);
        }
    }
}

RL_TEST(Bridge_Obs104RLNNv4AndBatchV6Stats) {
    // 1. obs_104 extends obs_88 bit-identically and preserves Blue<->Orange R_z(pi) symmetry
    {
        RLWorld* w = rl_world_create(1u, static_cast<uint8_t>(rl::GameMode::Soccar));
        RL_ASSERT(w != nullptr);
        rl_world_reset_kickoff(w, 1u, 0u);

        std::array<float, RL_OBS_DIM_V3> o88{};
        std::array<float, RL_OBS_DIM_V4> o104_b{};
        std::array<float, RL_OBS_DIM_V4> o104_o{};
        RL_ASSERT_EQ(rl_world_build_obs88(w, 0u, nullptr, nullptr, o88.data()), 0);
        RL_ASSERT_EQ(rl_world_build_obs104(w, 0u, nullptr, nullptr, o104_b.data()), 0);
        RL_ASSERT_EQ(rl_world_build_obs104(w, 1u, nullptr, nullptr, o104_o.data()), 0);

        for (uint32_t i = 0u; i < RL_OBS_DIM_V3; ++i) {
            RL_ASSERT_NEAR(o104_b[i], o88[i], 1e-6f);
        }
        // Symmetric kickoff: Blue and Orange obs_104 must match identically!
        for (uint32_t i = 0u; i < RL_OBS_DIM_V4; ++i) {
            RL_ASSERT(std::isfinite(o104_b[i]) && std::isfinite(o104_o[i]));
            RL_ASSERT_NEAR(o104_b[i], o104_o[i], 1e-4f);
        }
        // Kickoff flag [99] == 1.0, small pad dist [89] < 1.0, opp_has_flip [103] == 1.0
        RL_ASSERT_NEAR(o104_b[99], 1.0f, 1e-6f);
        RL_ASSERT(o104_b[89] < 1.0f);
        RL_ASSERT_NEAR(o104_b[103], 1.0f, 1e-6f);
        rl_world_destroy(w);
    }

    // 2. RLNN v4 (104 -> 384x3 + LN -> 90) round-trip + EvaluateV4 masked
    {
        auto build_v4 = []() {
            constexpr uint32_t kW = 384u;
            std::vector<uint8_t> buf;
            auto push_u32 = [&](uint32_t v) {
                for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (b * 8)) & 0xFFu));
            };
            auto push_f32 = [&](float v) {
                uint32_t bits = 0u;
                std::memcpy(&bits, &v, sizeof(bits));
                push_u32(bits);
            };
            push_u32(rl::nn::kFormatMagic);
            push_u32(rl::nn::kFormatVersionV4);
            push_u32(rl::nn::kObsDimV4);
            push_u32(rl::nn::kActLogitsDimV2);
            push_u32(4u);
            push_u32(static_cast<uint32_t>(rl::nn::Activation::ReLU));
            const uint32_t dims[4][2] = {{104u, kW}, {kW, kW}, {kW, kW}, {kW, 90u}};
            for (int l = 0; l < 4; ++l) {
                const uint32_t in_d = dims[l][0], out_d = dims[l][1];
                push_u32(in_d);
                push_u32(out_d);
                for (uint32_t i = 0; i < in_d * out_d; ++i) push_f32(0.0f);
                for (uint32_t o = 0; o < out_d; ++o) {
                    float b = 0.0f;
                    if (l == 3) {
                        b = (o == 55u) ? 9.0f : ((o == 14u) ? 4.0f : -1.0f);
                    }
                    push_f32(b);
                }
                if (l < 3) {
                    for (uint32_t o = 0; o < out_d; ++o) push_f32(1.0f);
                    for (uint32_t o = 0; o < out_d; ++o) push_f32(0.0f);
                }
            }
            return buf;
        };

        auto blob = build_v4();
        RL_ASSERT_EQ(blob.size(), static_cast<size_t>(1491872u));
        rl::nn::NNPolicy pol;
        RL_ASSERT(pol.LoadFromMemory(blob.data(), blob.size()));
        RL_ASSERT(pol.IsV4());

        std::array<float, 104> obs{};
        std::array<uint8_t, 90> mask{};
        mask.fill(1u);
        mask[55] = 0u; // mask out winning aerial idx 55 -> must pick idx 14
        uint32_t rng = 1u;
        rl::CarInput ci{};
        std::array<float, 8> act8{};
        RL_ASSERT(pol.EvaluateV4(obs.data(), mask.data(), 0.0f, rng, ci, act8.data()));
        const auto& lut_v6 = rl::nn::GetLookupTable90V6();
        for (int k = 0; k < 8; ++k) {
            RL_ASSERT_NEAR(act8[k], lut_v6[14][k], 1e-6f);
        }
    }

    // 3. Batch V6 selfplay + scripted stepping + RLV6Stats per-term accounting
    {
        RLBatchConfig cfg{};
        cfg.num_envs = 8u;
        cfg.team_size = 1u;
        cfg.tick_skip = 4u;
        cfg.max_episode_ticks = 120u;
        cfg.seed = 606u;

        RLBatchEnv* b_sp = rl_batch_create(&cfg);
        RLBatchEnv* b_lg = rl_batch_create(&cfg);
        RL_ASSERT(b_sp != nullptr && b_lg != nullptr);

        RLV6RewardWeights rw{};
        rw.w_goal = 40.0f;
        rw.w_field_pos_delta = 1.2f;
        rw.w_ball_vel_to_goal = 0.05f;
        rw.w_save_boost = 0.0015f;
        rw.w_boost_pickup = 0.20f;
        rw.w_speed_momentum = 0.0010f;
        rw.w_car_to_ball = 0.008f;
        rw.w_straight_hb_pen = 0.002f;
        rw.w_touch = 0.50f;
        rw.w_first_touch = 1.5f;
        rw.w_kickoff_win = 1.0f;
        rw.w_shot = 1.2f;
        rw.w_save = 1.2f;
        rw.w_aerial_hit = 0.8f;
        rw.w_demo = 1.5f;
        rw.w_smart_flip = 0.15f;
        RL_ASSERT_EQ(rl_batch_set_v6_reward_weights(b_sp, &rw), 0);
        RL_ASSERT_EQ(rl_batch_set_v6_reward_weights(b_lg, &rw), 0);

        std::vector<float> obs(8u * 2u * RL_OBS_DIM_V4, 0.0f);
        std::vector<uint8_t> mask(8u * 2u * RL_ACT_LOGITS_DIM_V2, 0u);
        std::vector<float> rew(8u * 2u, 0.0f);
        std::vector<uint8_t> done(8u, 0u);
        std::vector<float> info(8u * 4u, 0.0f);
        std::vector<float> act_sp(8u * 2u * RL_ACT_CHANNELS, 0.0f);
        std::vector<float> act_lg(8u * RL_ACT_CHANNELS, 0.0f);
        for (uint32_t i = 0; i < 16u; ++i) {
            act_sp[i * 8u + 0u] = 1.0f;
            act_sp[i * 8u + 6u] = 1.0f;
        }
        for (uint32_t i = 0; i < 8u; ++i) {
            act_lg[i * 8u + 0u] = 1.0f;
        }

        RL_ASSERT_EQ(rl_batch_reset_v6(b_sp, obs.data(), mask.data()), 0);
        RL_ASSERT_EQ(rl_batch_reset_v6(b_lg, obs.data(), mask.data()), 0);
        for (int s = 0; s < 35; ++s) {
            RL_ASSERT_EQ(rl_batch_step_v6(b_sp, act_sp.data(), obs.data(), mask.data(), rew.data(), done.data(), info.data()), 0);
            RL_ASSERT_EQ(rl_batch_step_scripted_v6(b_lg, act_lg.data(), 2u, obs.data(), mask.data(), rew.data(), done.data(), info.data()), 0);
            for (float v : obs) RL_ASSERT(std::isfinite(v));
            for (float r : rew) RL_ASSERT(std::isfinite(r));
        }

        RLV6Stats st_sp{};
        RLV6Stats st_lg{};
        RL_ASSERT_EQ(rl_batch_pop_v6_stats(b_sp, &st_sp), 0);
        RL_ASSERT_EQ(rl_batch_pop_v6_stats(b_lg, &st_lg), 0);
        RL_ASSERT(st_sp.agent_steps == 8u * 35u);
        RL_ASSERT(st_lg.agent_steps == 8u * 35u);
        RL_ASSERT(st_sp.episodes >= 8u);
        RL_ASSERT(st_sp.sum_speed_kmh > 0.0f);
        RL_ASSERT(std::isfinite(st_sp.sum_abs_c2b) && std::isfinite(st_sp.sum_abs_save_boost));

        rl_batch_destroy(b_sp);
        rl_batch_destroy(b_lg);
    }
}
