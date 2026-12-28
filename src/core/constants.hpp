#pragma once

namespace rl::cfg {

inline constexpr int   TICK_RATE = 120;
inline constexpr float DT = 1.0f / 120.0f;
inline constexpr float GRAVITY_Z = -650.0f;

// Arena (uu)
inline constexpr float ARENA_EXTENT_X = 4096.0f;
inline constexpr float ARENA_EXTENT_Y = 5120.0f;
inline constexpr float ARENA_HEIGHT_Z = 2048.0f;
inline constexpr float CORNER_BEVEL_SUM = 8064.0f; // |x| + |y| <= 8064 in corners
inline constexpr float FLOOR_WALL_RADIUS = 256.0f;
inline constexpr float WALL_CEILING_RADIUS = 512.0f;
inline constexpr float CORNER_WALL_RADIUS = 512.0f;
inline constexpr float GOAL_HALF_WIDTH = 892.755f;
inline constexpr float GOAL_HEIGHT = 642.775f;
inline constexpr float GOAL_DEPTH = 880.0f;
inline constexpr float GOAL_POST_RADIUS = 32.0f;

// Boost pads
inline constexpr int   NUM_BOOST_PADS = 34; // 6 large + 28 small
inline constexpr float BOOST_PAD_SMALL_AMOUNT = 12.0f;
inline constexpr float BOOST_PAD_LARGE_AMOUNT = 100.0f;
inline constexpr float BOOST_PAD_SMALL_COOLDOWN = 4.0f;
inline constexpr float BOOST_PAD_LARGE_COOLDOWN = 10.0f;
inline constexpr float BOOST_PAD_SMALL_RADIUS = 144.0f;
inline constexpr float BOOST_PAD_LARGE_RADIUS = 208.0f;
inline constexpr float BOOST_PAD_PICKUP_HEIGHT = 95.0f; // RocketSim BoostPads::CYL_HEIGHT

// Ball
inline constexpr float BALL_RADIUS = 92.75f;
inline constexpr float BALL_MASS = 30.0f;
inline constexpr float BALL_MAX_SPEED = 6000.0f;
inline constexpr float BALL_MAX_ANG_SPEED = 6.0f;
inline constexpr float BALL_RESTITUTION = 0.6f;
inline constexpr float BALL_FRICTION = 0.35f;
inline constexpr float BALL_AIR_DRAG = 0.03f; // 1/s exponential decay
inline constexpr float CAR_BALL_RESTITUTION = 0.0f; // RocketSim CARBALL_COLLISION_RESTITUTION
inline constexpr float CAR_BALL_FRICTION = 2.0f;    // RocketSim CARBALL_COLLISION_FRICTION

// Car (Octane Hitbox)
inline constexpr int   MAX_CARS = 6;
inline constexpr int   MAX_LOCAL_PLAYERS = 4;
inline constexpr float CAR_HITBOX_X = 118.007f;
inline constexpr float CAR_HITBOX_Y = 84.200f;
inline constexpr float CAR_HITBOX_Z = 36.159f;
inline constexpr float CAR_HITBOX_OFFSET_X = 13.87566f;
inline constexpr float CAR_HITBOX_OFFSET_Z = 20.75499f;
inline constexpr float CAR_MASS = 180.0f;
inline constexpr float CAR_RESTING_Z = 17.01f;
inline constexpr float CAR_RESPAWN_Z = 36.0f;
inline constexpr float CAR_STOPPING_FORWARD_VEL = 25.0f;
inline constexpr float CAR_MAX_GROUND_SPEED = 1410.0f;
inline constexpr float CAR_MAX_SPEED = 2300.0f;
inline constexpr float CAR_BOOST_ACCEL = 991.666f;
inline constexpr float CAR_BOOST_MAX = 100.0f;
inline constexpr float CAR_BOOST_SPAWN = 33.3f;
inline constexpr float CAR_BOOST_DRAIN_PER_SEC = 33.3f;
inline constexpr float CAR_BOOST_MIN_TIME = 0.10f;
inline constexpr float CAR_SUPERSONIC_ENTER = 2200.0f;
inline constexpr float CAR_SUPERSONIC_EXIT = 2100.0f;
inline constexpr float CAR_DEMO_RESPAWN_TIME = 3.0f;
inline constexpr float CAR_BUMP_COOLDOWN_TIME = 0.25f;
inline constexpr float CAR_BUMP_MIN_FORWARD_DIST = 64.5f;
inline constexpr float CAR_CAR_RESTITUTION = 0.1f;

// Jump / Flip
inline constexpr float JUMP_IMPULSE = 291.667f;
inline constexpr float JUMP_HOLD_ACCEL = 1458.333f;
inline constexpr float JUMP_MAX_TIME = 0.2f;
inline constexpr float DOUBLE_JUMP_IMPULSE = 291.667f;
inline constexpr float FLIP_WINDOW_SECONDS = 1.25f;
inline constexpr float FLIP_TORQUE_TIME = 0.65f;
inline constexpr float FLIP_IMPULSE = 500.0f;

// Auto-Flip / Recovery (RocketSim-matched roof/side recovery)
inline constexpr float CAR_AUTOFLIP_IMPULSE = 200.0f;
inline constexpr float CAR_AUTOFLIP_TORQUE = 50.0f;
inline constexpr float CAR_AUTOFLIP_TIME = 0.40f;
inline constexpr float CAR_AUTOFLIP_NORMZ_THRESH = 0.70710678f; // RocketSim M_SQRT1_2
inline constexpr float CAR_AUTOFLIP_ROLL_THRESH = 1.0f;

// Game Modes
inline constexpr float SOCCAR_MATCH_SECONDS = 300.0f; // 5:00
inline constexpr float RUMBLE_RECHARGE_SECONDS = 10.0f;
inline constexpr int   REPLAY_BUFFER_SECONDS = 8;
inline constexpr int   REPLAY_BUFFER_FRAMES = REPLAY_BUFFER_SECONDS * TICK_RATE; // 960
inline constexpr int   BALL_PREDICTION_STEPS = 360; // 3.0 s @ 120 Hz

} // namespace rl::cfg
