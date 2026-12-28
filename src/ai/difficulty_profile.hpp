#pragma once

#include "core/types.hpp"

#include <array>
#include <cstdint>

namespace rl {

inline constexpr int32_t MAX_REACTION_DELAY_TICKS = 24;

struct DifficultyProfile {
    BotDifficulty tier = BotDifficulty::Gold;
    int32_t reaction_delay_ticks = 0; // [0..23]
    float aim_noise_rad = 0.0f;       // max angular jitter in radians
    float max_aerial_height = 2044.0f;
    float max_speed_fraction = 1.0f;  // [0.5..1.0]
    float min_boost_for_aerial = 28.0f;
    float rotation_discipline = 1.0f; // [0..1]: backpost & shadow weighting
    float boost_greed = 0.2f;         // [0..1]: higher = greedier for big 100% pads
    int32_t rollout_candidates = 8;   // candidate intercept timestamps evaluated

    bool allow_powerslide = true;
    bool allow_flip = true;
    bool allow_aerial = true;
    bool allow_fast_aerial = true;
    bool allow_speedflip = true;
    bool allow_wavedash = true;
    bool allow_halfflip = true;
    bool allow_dribble_flick = true;
    bool allow_redirects = true;
    bool allow_demo_plays = true;

    int32_t prediction_horizon_steps = 360; // max ticks ahead bot reads [45..360]
    int32_t max_bounce_reads = 4;           // max arena bounces ahead bot can read [0..4]
    float boost_conservation = 1.0f;        // [0..1]: avoids wasteful boost when supersonic/aligned
    float challenge_aggression = 1.0f;      // [0..1]: proactive 50/50 & shadow challenge timing
    float recovery_skill = 1.0f;            // [0..1]: wall air-roll, wavedash/halfflip urgency, unstick speed
    float rumble_item_iq = 1.0f;            // [0..1]: Rumble item timing & combo quality
    float beach_spin_read = 1.0f;           // [0..1]: Magnus curve read accuracy vs naive linear
    bool allow_powershot = true;            // dodge-into-ball boomer timing & corner placement
    bool allow_double_tap = true;           // backboard rebound aerial follow-up
    bool allow_flip_reset = true;           // airborne belly-to-ball flip reset
    bool allow_wall_play = true;            // curved wall driving & wall clears/shots
    bool allow_curve_strike = true;         // Beach Ball off-center spin transfer strike
};

inline constexpr std::array<DifficultyProfile, 8> kDifficultyProfiles = {{
    // Bronze
    DifficultyProfile{
        BotDifficulty::Bronze,
        22,     // reaction_delay_ticks (183ms)
        0.42f,  // aim_noise_rad
        120.0f, // max_aerial_height
        0.65f,  // max_speed_fraction
        85.0f,  // min_boost_for_aerial
        0.15f,  // rotation_discipline
        0.88f,  // boost_greed
        4,      // rollout_candidates
        false,  // allow_powerslide
        false,  // allow_flip
        false,  // allow_aerial
        false,  // allow_fast_aerial
        false,  // allow_speedflip
        false,  // allow_wavedash
        false,  // allow_halfflip
        false,  // allow_dribble_flick
        false,  // allow_redirects
        false,  // allow_demo_plays
        36,     // prediction_horizon_steps (0.30s)
        0,      // max_bounce_reads
        0.05f,  // boost_conservation
        0.20f,  // challenge_aggression
        0.10f,  // recovery_skill
        0.10f,  // rumble_item_iq
        0.05f,  // beach_spin_read
        false,  // allow_powershot
        false,  // allow_double_tap
        false,  // allow_flip_reset
        false,  // allow_wall_play
        false   // allow_curve_strike
    },
    // Silver
    DifficultyProfile{
        BotDifficulty::Silver,
        16,     // reaction_delay_ticks (133ms)
        0.25f,  // aim_noise_rad
        220.0f, // max_aerial_height
        0.80f,  // max_speed_fraction
        70.0f,  // min_boost_for_aerial
        0.32f,  // rotation_discipline
        0.74f,  // boost_greed
        6,      // rollout_candidates
        false,  // allow_powerslide
        true,   // allow_flip
        false,  // allow_aerial
        false,  // allow_fast_aerial
        false,  // allow_speedflip
        false,  // allow_wavedash
        false,  // allow_halfflip
        false,  // allow_dribble_flick
        false,  // allow_redirects
        false,  // allow_demo_plays
        60,     // prediction_horizon_steps (0.50s)
        0,      // max_bounce_reads
        0.15f,  // boost_conservation
        0.35f,  // challenge_aggression
        0.25f,  // recovery_skill
        0.26f,  // rumble_item_iq
        0.20f,  // beach_spin_read
        false,  // allow_powershot
        false,  // allow_double_tap
        false,  // allow_flip_reset
        false,  // allow_wall_play
        false   // allow_curve_strike
    },
    // Gold
    DifficultyProfile{
        BotDifficulty::Gold,
        11,     // reaction_delay_ticks (92ms)
        0.15f,  // aim_noise_rad
        420.0f, // max_aerial_height
        0.88f,  // max_speed_fraction
        52.0f,  // min_boost_for_aerial
        0.48f,  // rotation_discipline
        0.58f,  // boost_greed
        10,     // rollout_candidates
        true,   // allow_powerslide
        true,   // allow_flip
        true,   // allow_aerial
        false,  // allow_fast_aerial
        false,  // allow_speedflip
        false,  // allow_wavedash
        false,  // allow_halfflip
        false,  // allow_dribble_flick
        false,  // allow_redirects
        false,  // allow_demo_plays
        120,    // prediction_horizon_steps (1.00s)
        1,      // max_bounce_reads
        0.30f,  // boost_conservation
        0.50f,  // challenge_aggression
        0.42f,  // recovery_skill
        0.44f,  // rumble_item_iq
        0.40f,  // beach_spin_read
        false,  // allow_powershot
        false,  // allow_double_tap
        false,  // allow_flip_reset
        false,  // allow_wall_play
        false   // allow_curve_strike
    },
    // Platinum
    DifficultyProfile{
        BotDifficulty::Platinum,
        7,      // reaction_delay_ticks (58ms)
        0.08f,  // aim_noise_rad
        860.0f, // max_aerial_height
        0.93f,  // max_speed_fraction
        42.0f,  // min_boost_for_aerial
        0.65f,  // rotation_discipline
        0.44f,  // boost_greed
        16,     // rollout_candidates
        true,   // allow_powerslide
        true,   // allow_flip
        true,   // allow_aerial
        false,  // allow_fast_aerial
        false,  // allow_speedflip
        false,  // allow_wavedash
        true,   // allow_halfflip
        false,  // allow_dribble_flick
        false,  // allow_redirects
        false,  // allow_demo_plays
        195,    // prediction_horizon_steps (1.63s)
        1,      // max_bounce_reads
        0.50f,  // boost_conservation
        0.64f,  // challenge_aggression
        0.60f,  // recovery_skill
        0.62f,  // rumble_item_iq
        0.65f,  // beach_spin_read
        true,   // allow_powershot
        false,  // allow_double_tap
        false,  // allow_flip_reset
        true,   // allow_wall_play
        false   // allow_curve_strike
    },
    // Diamond
    DifficultyProfile{
        BotDifficulty::Diamond,
        5,      // reaction_delay_ticks (42ms)
        0.068f, // aim_noise_rad
        1350.0f,// max_aerial_height
        0.95f,  // max_speed_fraction
        32.0f,  // min_boost_for_aerial
        0.78f,  // rotation_discipline
        0.32f,  // boost_greed
        24,     // rollout_candidates
        true,   // allow_powerslide
        true,   // allow_flip
        true,   // allow_aerial
        true,   // allow_fast_aerial
        false,  // allow_speedflip
        true,   // allow_wavedash
        true,   // allow_halfflip
        true,   // allow_dribble_flick
        false,  // allow_redirects
        false,  // allow_demo_plays
        270,    // prediction_horizon_steps (2.25s)
        2,      // max_bounce_reads
        0.68f,  // boost_conservation
        0.76f,  // challenge_aggression
        0.76f,  // recovery_skill
        0.78f,  // rumble_item_iq
        0.82f,  // beach_spin_read
        true,   // allow_powershot
        false,  // allow_double_tap
        false,  // allow_flip_reset
        true,   // allow_wall_play
        true    // allow_curve_strike
    },
    // Champion
    DifficultyProfile{
        BotDifficulty::Champion,
        2,      // reaction_delay_ticks (17ms)
        0.018f, // aim_noise_rad
        1780.0f,// max_aerial_height
        0.98f,  // max_speed_fraction
        24.0f,  // min_boost_for_aerial
        0.88f,  // rotation_discipline
        0.22f,  // boost_greed
        36,     // rollout_candidates
        true,   // allow_powerslide
        true,   // allow_flip
        true,   // allow_aerial
        true,   // allow_fast_aerial
        true,   // allow_speedflip
        true,   // allow_wavedash
        true,   // allow_halfflip
        true,   // allow_dribble_flick
        true,   // allow_redirects
        true,   // allow_demo_plays
        315,    // prediction_horizon_steps (2.63s)
        3,      // max_bounce_reads
        0.82f,  // boost_conservation
        0.86f,  // challenge_aggression
        0.88f,  // recovery_skill
        0.89f,  // rumble_item_iq
        0.92f,  // beach_spin_read
        true,   // allow_powershot
        true,   // allow_double_tap
        false,  // allow_flip_reset
        true,   // allow_wall_play
        true    // allow_curve_strike
    },
    // GrandChampion
    DifficultyProfile{
        BotDifficulty::GrandChampion,
        1,      // reaction_delay_ticks (8ms)
        0.006f, // aim_noise_rad
        1980.0f,// max_aerial_height
        0.99f,  // max_speed_fraction
        18.0f,  // min_boost_for_aerial
        0.95f,  // rotation_discipline
        0.15f,  // boost_greed
        48,     // rollout_candidates
        true,   // allow_powerslide
        true,   // allow_flip
        true,   // allow_aerial
        true,   // allow_fast_aerial
        true,   // allow_speedflip
        true,   // allow_wavedash
        true,   // allow_halfflip
        true,   // allow_dribble_flick
        true,   // allow_redirects
        true,   // allow_demo_plays
        345,    // prediction_horizon_steps (2.88s)
        4,      // max_bounce_reads
        0.92f,  // boost_conservation
        0.94f,  // challenge_aggression
        0.96f,  // recovery_skill
        0.96f,  // rumble_item_iq
        0.97f,  // beach_spin_read
        true,   // allow_powershot
        true,   // allow_double_tap
        true,   // allow_flip_reset
        true,   // allow_wall_play
        true    // allow_curve_strike
    },
    // SSL
    DifficultyProfile{
        BotDifficulty::SSL,
        0,      // reaction_delay_ticks (0ms)
        0.0f,   // aim_noise_rad
        2044.0f,// max_aerial_height
        1.00f,  // max_speed_fraction
        14.0f,  // min_boost_for_aerial
        1.00f,  // rotation_discipline
        0.10f,  // boost_greed
        60,     // rollout_candidates
        true,   // allow_powerslide
        true,   // allow_flip
        true,   // allow_aerial
        true,   // allow_fast_aerial
        true,   // allow_speedflip
        true,   // allow_wavedash
        true,   // allow_halfflip
        true,   // allow_dribble_flick
        true,   // allow_redirects
        true,   // allow_demo_plays
        360,    // prediction_horizon_steps (3.00s)
        4,      // max_bounce_reads
        1.00f,  // boost_conservation
        1.00f,  // challenge_aggression
        1.00f,  // recovery_skill
        1.00f,  // rumble_item_iq
        1.00f,  // beach_spin_read
        true,   // allow_powershot
        true,   // allow_double_tap
        true,   // allow_flip_reset
        true,   // allow_wall_play
        true    // allow_curve_strike
    }
}};

[[nodiscard]] constexpr const DifficultyProfile& GetDifficultyProfile(BotDifficulty d) noexcept {
    const auto idx = static_cast<size_t>(d);
    if (idx < kDifficultyProfiles.size()) {
        return kDifficultyProfiles[idx];
    }
    return kDifficultyProfiles[static_cast<size_t>(BotDifficulty::SSL)];
}

} // namespace rl
