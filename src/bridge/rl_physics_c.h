#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
    #if defined(RL_PHYSICS_C_EXPORTS)
        #define RL_API __declspec(dllexport)
    #else
        #define RL_API __declspec(dllimport)
    #endif
#elif defined(__GNUC__) || defined(__clang__)
    #define RL_API __attribute__((visibility("default")))
#else
    #define RL_API
#endif

#define RL_OBS_DIM 52
#define RL_OBS_DIM_V2 64
#define RL_OBS_DIM_V3 88
#define RL_ACT_CHANNELS 8
#define RL_ACT_LOGITS_DIM 21
#define RL_ACT_LOGITS_DIM_V2 90
#define RL_MAX_CARS 6
#define RL_NUM_LARGE_PADS 6
#define RL_TICK_RATE 120

typedef struct RLCarInput {
    float throttle;
    float steer;
    float pitch;
    float yaw;
    float roll;
    uint8_t jump;
    uint8_t boost;
    uint8_t handbrake;
    uint8_t use_item;
} RLCarInput;

typedef struct RLCarState {
    float pos[3];
    float vel[3];
    float ang_vel[3];
    float orient[4]; /* (x, y, z, w) */
    float boost;
    float handbrake_val;
    float air_time_since_jump;
    float flip_timer;
    float demo_timer;
    uint8_t id;
    uint8_t team;
    uint8_t on_ground;
    uint8_t wheels_on_ground;
    uint8_t wheels_on_ball;
    uint8_t is_supersonic;
    uint8_t is_jumping;
    uint8_t has_jumped;
    uint8_t has_double_jumped;
    uint8_t has_flipped;
    uint8_t has_world_contact;
    uint8_t is_demolished;
} RLCarState;

typedef struct RLBallState {
    float pos[3];
    float vel[3];
    float ang_vel[3];
    float orient[4]; /* (x, y, z, w) */
    uint8_t last_touch_car_id;
    uint8_t last_touch_team;
    uint8_t has_been_touched;
    uint8_t pad;
} RLBallState;

typedef struct RLStepEvents {
    uint8_t num_ball_touches;
    uint8_t num_demos;
    uint8_t num_boost_pickups;
    uint8_t goal_scored;
    uint8_t scoring_team;
    uint8_t last_touch_car_id;
    uint8_t last_touch_team;
    uint8_t pad;
    float max_ball_impulse;
} RLStepEvents;

typedef struct RLBatchConfig {
    uint32_t num_envs;           /* must be >= 1 */
    uint32_t team_size;          /* 1..3 (default 1) */
    uint32_t tick_skip;          /* must be >= 1 (default 8 -> 15 Hz) */
    uint32_t max_episode_ticks;  /* must be >= 1 (default 3600 -> 30s) */
    uint32_t seed;
    float w_goal;                /* default 10.0f */
    float w_ball_vel_to_goal;    /* default 0.02f */
    float w_touch;               /* default 0.15f */
    float w_car_to_ball;         /* default 0.005f */
    float w_demo;                /* default 0.50f */
    float w_boost_pickup;        /* default 0.05f */
} RLBatchConfig;

typedef struct RLWorld RLWorld;
typedef struct RLBatchEnv RLBatchEnv;
typedef struct RLNNHandle RLNNHandle;

/* Single-World API */
RL_API RLWorld* rl_world_create(uint8_t team_size, uint8_t mode);
RL_API void rl_world_destroy(RLWorld* w);
RL_API void rl_world_reset(RLWorld* w, uint8_t team_size, uint8_t mode);
RL_API void rl_world_reset_kickoff(RLWorld* w, uint8_t team_size, uint32_t kickoff_index);
RL_API int32_t rl_world_set_input(RLWorld* w, uint8_t car_index, const RLCarInput* in);
RL_API void rl_world_step(RLWorld* w, float dt);
RL_API void rl_world_step_n(RLWorld* w, int32_t n_ticks);
RL_API uint8_t rl_world_num_cars(const RLWorld* w);
RL_API uint32_t rl_world_tick_count(const RLWorld* w);
RL_API uint64_t rl_world_state_hash(const RLWorld* w);
RL_API int32_t rl_world_get_car(const RLWorld* w, uint8_t car_index, RLCarState* out);
RL_API int32_t rl_world_set_car(RLWorld* w, uint8_t car_index, const RLCarState* in);
RL_API int32_t rl_world_get_ball(const RLWorld* w, RLBallState* out);
RL_API int32_t rl_world_set_ball(RLWorld* w, const RLBallState* in);
RL_API int32_t rl_world_get_events(const RLWorld* w, RLStepEvents* out);
RL_API int32_t rl_world_get_boost_pads_mask(const RLWorld* w, uint64_t* out_mask);
RL_API int32_t rl_world_build_obs(const RLWorld* w, uint8_t car_index, float* out_obs_52);
RL_API int32_t rl_world_bot_input(RLWorld* w, uint8_t car_index, uint8_t difficulty, RLCarInput* out_input);

/* Batched Vectorized RL API */
RL_API RLBatchEnv* rl_batch_create(const RLBatchConfig* cfg);
RL_API void rl_batch_destroy(RLBatchEnv* b);
RL_API uint32_t rl_batch_num_envs(const RLBatchEnv* b);
RL_API uint32_t rl_batch_cars_per_env(const RLBatchEnv* b);
RL_API int32_t rl_batch_reset(RLBatchEnv* b, float* out_obs_f32);
RL_API int32_t rl_batch_step(
    RLBatchEnv* b,
    const float* actions_f32,
    float* out_obs_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32);
/* car_slot < cars_per_env fills (num_envs, 8); car_slot == 0xFF fills (num_envs, cars_per_env, 8) */
RL_API int32_t rl_batch_bot_actions(
    RLBatchEnv* b,
    uint8_t car_slot,
    uint8_t difficulty,
    float* out_actions_f32);
/* 1v1 scripted/DAgger/league step: slot 1 always driven at 120Hz by opp_difficulty;
   slot 0 driven by slot0_actions_f32 (or at 120Hz by teacher_difficulty when NULL).
   If out_teacher_act_f32 != NULL, writes slot 0 teacher_difficulty action at step start. */
RL_API int32_t rl_batch_step_scripted(
    RLBatchEnv* b,
    const float* slot0_actions_f32,
    uint8_t teacher_difficulty,
    uint8_t opp_difficulty,
    float* out_teacher_act_f32,
    float* out_obs_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32);

/* Compact Pure-C++ NN Inference API */
RL_API RLNNHandle* rl_nn_load(const char* path);
RL_API void rl_nn_destroy(RLNNHandle* nn);
RL_API int32_t rl_nn_forward_logits(const RLNNHandle* nn, const float* obs_52, float* out_logits_21);
RL_API int32_t rl_nn_eval_input(const RLNNHandle* nn, const float* obs_52, RLCarInput* out_input);

typedef struct RLV4RewardWeights {
    float w_shot;            /* default 1.5f  (zero-sum) */
    float w_save;            /* default 1.1f  (zero-sum; epic save x1.35) */
    float w_aerial_hit;      /* default 0.25f (zero-sum) */
    float w_first_touch;     /* default 0.6f  (zero-sum, kickoff <= 3.5s) */
    float w_field_pos_delta; /* default 1.2f  (zero-sum potential delta) */
    float w_danger_zone;     /* default 0.0f  (off by default) */
    float w_smart_flip;      /* default 0.45f (zero-sum, aligned toward ball + 2.0s cd) */
} RLV4RewardWeights;

typedef struct RLV4Stats {
    uint32_t shots;
    uint32_t saves;
    uint32_t epic_saves;
    uint32_t aerial_hits;
    uint32_t first_touches;
    uint32_t demos;
    uint32_t boost_pickups;
    uint32_t goals_blue;
    uint32_t goals_orange;
    uint32_t smart_flips;
} RLV4Stats;

/* V4 RocketSim / GigaLearnCPP / Nexto API (obs_64 + 90-LUT + Open-Play State Setter + Anti-Farming Rewards) */
RL_API int32_t rl_world_build_obs64(const RLWorld* w, uint8_t car_index, const float* prev_act_8, float* out_obs_64);
RL_API void rl_get_lookup_table_90(float* out_90x8);
RL_API int32_t rl_batch_set_v4_reward_weights(RLBatchEnv* b, const RLV4RewardWeights* rw);
RL_API int32_t rl_batch_pop_v4_stats(RLBatchEnv* b, RLV4Stats* out_stats);
RL_API int32_t rl_batch_reset_v4(RLBatchEnv* b, float* out_obs_64_f32);
RL_API int32_t rl_batch_step_v4(
    RLBatchEnv* b,
    const float* actions_f32,
    float* out_obs_64_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32);
RL_API int32_t rl_batch_step_scripted_v4(
    RLBatchEnv* b,
    const float* slot0_actions_f32,
    uint8_t opp_difficulty,
    float* out_obs_64_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32);
RL_API int32_t rl_nn_eval_input_v2(
    const RLNNHandle* nn,
    const float* obs_64,
    float temperature,
    uint32_t* rng_state,
    RLCarInput* out_input,
    float* out_action_8);

/* V5 Foresight API (obs_88 + BallPredictor + opp_dv + 30% Aerial Curriculum) */
/* opp_prev_vel_3 is world-space (vx, vy, vz), or NULL when unavailable. */
RL_API int32_t rl_world_build_obs88(
    RLWorld* w,
    uint8_t car_index,
    const float* prev_act_8,
    const float* opp_prev_vel_3,
    float* out_obs_88);
RL_API int32_t rl_batch_reset_v5(RLBatchEnv* b, float* out_obs_88_f32);
RL_API int32_t rl_batch_step_v5(
    RLBatchEnv* b,
    const float* actions_f32,
    float* out_obs_88_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32);
RL_API int32_t rl_batch_step_scripted_v5(
    RLBatchEnv* b,
    const float* slot0_actions_f32,
    uint8_t opp_difficulty,
    float* out_obs_88_f32,
    float* out_rewards_f32,
    uint8_t* out_dones_u8,
    float* out_info_f32);
RL_API int32_t rl_nn_eval_input_v3(
    const RLNNHandle* nn,
    const float* obs_88,
    float temperature,
    uint32_t* rng_state,
    RLCarInput* out_input,
    float* out_action_8);

#ifdef __cplusplus
}
#endif
