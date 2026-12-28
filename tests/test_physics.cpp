#include "test_harness.hpp"

#include "core/constants.hpp"
#include "core/types.hpp"
#include "physics/arena.hpp"
#include "physics/ball_physics.hpp"
#include "physics/boost_pads.hpp"
#include "physics/physics_world.hpp"
#include "physics/replay_buffer.hpp"

#include <cmath>

namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr float kHalfPi = 1.57079632679489661923f;
} // namespace

RL_TEST(M1_ZeroAllocationHotLoop3v3) {
    rl::MatchConfig cfg{};
    cfg.team_size = 3;
    rl::PhysicsWorld world(cfg);

    rl::CarInput fwd{};
    fwd.throttle = 1.0f;
    fwd.boost = true;
    fwd.steer = 0.25f;

#if RL_HAS_ALLOC_COUNTER
    rl::test::ResetAllocCount();
    rl::test::SetAllocCounting(true);
#endif

    for (int tick = 0; tick < 1000; ++tick) {
        for (uint8_t i = 0; i < world.NumCars(); ++i) {
            world.SetCarInput(i, fwd);
        }
        world.Step();
    }

#if RL_HAS_ALLOC_COUNTER
    rl::test::SetAllocCounting(false);
    RL_ASSERT_EQ(rl::test::GetAllocCount(), static_cast<size_t>(0));
#endif
    RL_ASSERT_EQ(world.TickCount(), 1000u);
}

RL_TEST(M1_ArenaBoundsCornersGoalsAndRollingShot) {
    rl::Arena arena{};
    rl::Vec3 normal{};
    float pen = 0.0f;

    // Center of arena should be deep inside
    RL_ASSERT(!arena.ClosestSurfacePoint({0.0f, 0.0f, 500.0f}, rl::cfg::BALL_RADIUS, normal, pen));
    RL_ASSERT_NEAR(arena.SignedDistance({0.0f, 0.0f, 500.0f}, normal), 500.0f, 1e-3f);

    // Side wall at X = +4096
    RL_ASSERT(arena.ClosestSurfacePoint({4050.0f, 0.0f, 1000.0f}, rl::cfg::BALL_RADIUS, normal, pen));
    RL_ASSERT_NEAR(normal.x, -1.0f, 1e-3f);
    RL_ASSERT_NEAR(pen, rl::cfg::BALL_RADIUS - 46.0f, 1e-2f);

    // Ceiling at Z = ARENA_HEIGHT_Z (2048)
    RL_ASSERT(arena.ClosestSurfacePoint({0.0f, 0.0f, 2000.0f}, rl::cfg::BALL_RADIUS, normal, pen));
    RL_ASSERT_NEAR(normal.z, -1.0f, 1e-3f);
    RL_ASSERT_NEAR(pen, rl::cfg::BALL_RADIUS - (rl::cfg::ARENA_HEIGHT_Z - 2000.0f), 1e-2f);

    // 45-degree corner bevel |x| + |y| = 8064 (flat bevel segment) & R=512 corner fillet
    const float d_corner_bevel = arena.SignedDistance({3300.0f, 4300.0f, 1000.0f}, normal);
    const float expected_corner = (8064.0f - 7600.0f) / std::sqrt(2.0f);
    RL_ASSERT_NEAR(d_corner_bevel, expected_corner, 1.0f);
    RL_ASSERT_NEAR(normal.x, -1.0f / std::sqrt(2.0f), 1e-2f);
    RL_ASSERT_NEAR(normal.y, -1.0f / std::sqrt(2.0f), 1e-2f);

    const float d_corner_fillet = arena.SignedDistance({3800.0f, 3800.0f, 1000.0f}, normal);
    RL_ASSERT(d_corner_fillet > 280.0f && d_corner_fillet < 310.0f);

    // Rolling floor shot inside goal mouth (|x| < GOAL_HALF_WIDTH) must enter cleanly to |y| = 6000
    rl::BallState ball{};
    ball.pos = {200.0f, 4700.0f, rl::cfg::BALL_RADIUS};
    ball.vel = {0.0f, 1500.0f, 0.0f};
    bool scored = false;
    rl::Team scorer = rl::Team::Orange;
    for (int i = 0; i < 120; ++i) {
        rl::StepBall(ball, arena, rl::cfg::DT, nullptr);
        if (arena.IsInsideGoal(ball.pos, rl::cfg::BALL_RADIUS, scorer)) {
            scored = true;
            break;
        }
    }
    RL_ASSERT(scored);
    RL_ASSERT(scorer == rl::Team::Blue);
    RL_ASSERT_NEAR(ball.pos.z, rl::cfg::BALL_RADIUS, 2.0f); // Did NOT ramp upward!

    // Orange scores when ball crosses Y < -5120 - BALL_RADIUS
    RL_ASSERT(arena.IsInsideGoal({0.0f, -5220.0f, 200.0f}, rl::cfg::BALL_RADIUS, scorer));
    RL_ASSERT(scorer == rl::Team::Orange);
}

RL_TEST(M1_BallRestitutionSpeedCapMagnusAndFreeze) {
    rl::Arena arena{};

    // Restitution 0.6 on floor drop
    rl::BallState ball{};
    ball.pos = {0.0f, 0.0f, 600.0f};
    ball.vel = {0.0f, 0.0f, -2000.0f};
    for (int i = 0; i < 40; ++i) {
        rl::StepBall(ball, arena, rl::cfg::DT, nullptr);
        if (ball.vel.z > 0.0f) {
            break;
        }
    }
    // Just after bounce, speed upward should be ~0.6 * speed_before_bounce
    RL_ASSERT(ball.vel.z > 1050.0f && ball.vel.z < 1350.0f);

    // Speed cap 6000 uu/s
    rl::BallState fast_ball{};
    fast_ball.pos = {0.0f, 0.0f, 500.0f};
    fast_ball.vel = {9000.0f, 0.0f, 0.0f};
    rl::StepBall(fast_ball, arena, rl::cfg::DT, nullptr);
    RL_ASSERT(fast_ball.vel.Length() <= rl::cfg::BALL_MAX_SPEED + 1e-2f);

    // Authentic Rocket League standard ball: NO Magnus curve in mid-air (straight parabola!)
    rl::BallState spin_ball{};
    spin_ball.pos = {0.0f, 0.0f, 800.0f};
    spin_ball.vel = {2000.0f, 0.0f, 0.0f};
    spin_ball.ang_vel = {0.0f, 0.0f, 6.0f};
    for (int i = 0; i < 60; ++i) {
        rl::StepBall(spin_ball, arena, rl::cfg::DT, nullptr);
    }
    RL_ASSERT_NEAR(spin_ball.pos.y, 0.0f, 1e-3f);

    // Beach Ball mode: sidespin curves strongly horizontally, while backspin floats gently without rising!
    rl::BallState beach_ball{};
    beach_ball.is_beach_ball = true;
    beach_ball.pos = {0.0f, 0.0f, 800.0f};
    beach_ball.vel = {2000.0f, 0.0f, 0.0f};
    beach_ball.ang_vel = {0.0f, 0.0f, 6.0f};
    for (int i = 0; i < 60; ++i) {
        rl::StepBall(beach_ball, arena, rl::cfg::DT, nullptr);
    }
    RL_ASSERT(beach_ball.pos.y > 75.0f && beach_ball.pos.y < 220.0f); // Controlled Curveball bend
    RL_ASSERT(beach_ball.pos.z > spin_ball.pos.z);                     // Lighter/floatier gravity falls slower!

    // Max backspin on Beach Ball must NEVER overpower gravity and accelerate upward!
    rl::BallState backspin_beach{};
    backspin_beach.is_beach_ball = true;
    backspin_beach.pos = {0.0f, 0.0f, 800.0f};
    backspin_beach.vel = {0.0f, 2500.0f, 0.0f};
    backspin_beach.ang_vel = {6.5f, 0.0f, 0.0f}; // +X spin x +Y vel -> +Z lift
    for (int i = 0; i < 60; ++i) {
        rl::StepBall(backspin_beach, arena, rl::cfg::DT, nullptr);
    }
    RL_ASSERT(backspin_beach.pos.z < 800.0f); // Still descends in a gentle floaty arc
    RL_ASSERT(backspin_beach.vel.z < -50.0f);

    // Freeze stops ball and ignores gravity until timer expires
    rl::BallState frozen_ball{};
    frozen_ball.pos = {0.0f, 0.0f, 900.0f};
    frozen_ball.vel = {1000.0f, 500.0f, 300.0f};
    frozen_ball.is_frozen = true;
    frozen_ball.frozen_timer = 0.5f;
    for (int i = 0; i < 30; ++i) {
        rl::StepBall(frozen_ball, arena, rl::cfg::DT, nullptr);
    }
    RL_ASSERT_NEAR(frozen_ball.pos.z, 900.0f, 1e-3f);
    RL_ASSERT_NEAR(frozen_ball.vel.Length(), 0.0f, 1e-3f);
    for (int i = 0; i < 60; ++i) {
        rl::StepBall(frozen_ball, arena, rl::cfg::DT, nullptr);
    }
    RL_ASSERT(!frozen_ball.is_frozen);
    RL_ASSERT(frozen_ball.vel.z < -50.0f); // Gravity resumed
}

RL_TEST(M1_CarSpeedsBoostDrainAnd34Pads) {
    rl::MatchConfig cfg{};
    cfg.team_size = 1;
    rl::PhysicsWorld world(cfg);

    // Resting Z stability (move ball aside so straight-line drive test is unobstructed)
    world.PlaceBall({2000.0f, 0.0f, rl::cfg::BALL_RADIUS});
    world.PlaceCar(0, {0.0f, -2000.0f, rl::cfg::CAR_RESTING_Z}, rl::Quat::FromEuler(0.0f, kHalfPi, 0.0f));
    for (int i = 0; i < 120; ++i) {
        world.Step();
    }
    RL_ASSERT_NEAR(world.GetCar(0).pos.z, rl::cfg::CAR_RESTING_Z, 0.1f);

    // Max ground speed without boost = 1410 uu/s
    rl::CarInput drive{};
    drive.throttle = 1.0f;
    for (int i = 0; i < 480; ++i) {
        world.SetCarInput(0, drive);
        world.Step();
    }
    const float ground_speed = world.GetCar(0).vel.Length();
    RL_ASSERT_NEAR(ground_speed, rl::cfg::CAR_MAX_GROUND_SPEED, 10.0f);
    RL_ASSERT(!world.GetCar(0).is_supersonic);

    // Boosted max speed = 2300 uu/s & drain = 33.3/s
    world.PlaceCar(0, {0.0f, -4000.0f, rl::cfg::CAR_RESTING_Z}, rl::Quat::FromEuler(0.0f, kHalfPi, 0.0f));
    world.MutableCar(0).boost = 100.0f;
    rl::CarInput boost_in{};
    boost_in.throttle = 1.0f;
    boost_in.boost = true;
    for (int i = 0; i < 120; ++i) { // 1.0 second
        world.SetCarInput(0, boost_in);
        world.Step();
    }
    RL_ASSERT_NEAR(world.GetCar(0).boost, 100.0f - rl::cfg::CAR_BOOST_DRAIN_PER_SEC, 0.5f);
    for (int i = 0; i < 120; ++i) {
        world.SetCarInput(0, boost_in);
        world.Step();
    }
    RL_ASSERT_NEAR(world.GetCar(0).vel.Length(), rl::cfg::CAR_MAX_SPEED, 25.0f);
    RL_ASSERT(world.GetCar(0).is_supersonic);

    // Verify 34 boost pads (6 large, 28 small) & pickup/respawn
    const auto& pads = world.GetBoostPads();
    int large_cnt = 0;
    int small_cnt = 0;
    for (const auto& p : pads) {
        if (p.is_large) ++large_cnt;
        else ++small_cnt;
    }
    RL_ASSERT_EQ(large_cnt, 6);
    RL_ASSERT_EQ(small_cnt, 28);

    // Pick up large corner pad (-3072, -4096, 73)
    world.Reset(cfg);
    world.MutableCar(0).boost = 10.0f;
    world.PlaceCar(0, {-3072.0f, -4096.0f, rl::cfg::CAR_RESTING_Z}, rl::Quat::Identity());
    world.SetCarInput(0, rl::CarInput{});
    world.Step();
    RL_ASSERT_NEAR(world.GetCar(0).boost, 100.0f, 1e-2f);
    RL_ASSERT(!world.GetBoostPads()[0].is_active);
    RL_ASSERT(world.LastStepEvents().num_boost_pickups >= 1);
}

RL_TEST(M1_JumpHoldFlipWindowAndDirectionalDodge) {
    rl::MatchConfig cfg{};
    cfg.team_size = 1;
    rl::PhysicsWorld world(cfg);

    auto measure_jump_apex = [&](int hold_ticks) -> float {
        world.Reset(cfg);
        world.PlaceCar(0, {0.0f, -1500.0f, rl::cfg::CAR_RESTING_Z}, rl::Quat::Identity());
        float max_z = 0.0f;
        for (int t = 0; t < 120; ++t) {
            rl::CarInput in{};
            in.jump = (t < hold_ticks);
            world.SetCarInput(0, in);
            world.Step();
            max_z = std::max(max_z, world.GetCar(0).pos.z);
        }
        return max_z;
    };

    const float tap_apex = measure_jump_apex(1);
    const float full_hold_apex = measure_jump_apex(25);
    RL_ASSERT(full_hold_apex > tap_apex + 100.0f);

    // Flip window: succeeds at 1.20s after jump hold ends
    world.Reset(cfg);
    world.PlaceCar(0, {0.0f, -1500.0f, rl::cfg::CAR_RESTING_Z}, rl::Quat::FromEuler(0.0f, kHalfPi, 0.0f));
    for (int t = 0; t < 170; ++t) {
        rl::CarInput in{};
        if (t < 24) {
            in.jump = true; // 0.2s jump hold so car stays airborne > 1.7s
        } else if (t == 168) { // 1.20s after jump release (t=24)
            in.jump = true;
            in.pitch = -1.0f; // W = frontflip along +Y
        }
        world.SetCarInput(0, in);
        world.Step();
    }
    RL_ASSERT(world.GetCar(0).has_flipped);
    RL_ASSERT(world.GetCar(0).vel.y > 400.0f);

    // Flip window: expires after 1.25s (fails at 1.30s)
    world.Reset(cfg);
    world.PlaceCar(0, {0.0f, -1500.0f, 1200.0f}, rl::Quat::FromEuler(0.0f, kHalfPi, 0.0f));
    // Give upward velocity after tapping jump from ground
    world.PlaceCar(0, {0.0f, -1500.0f, rl::cfg::CAR_RESTING_Z}, rl::Quat::FromEuler(0.0f, kHalfPi, 0.0f));
    world.MutableCar(0).vel.z = 900.0f; // stay airborne past 1.30s
    for (int t = 0; t < 160; ++t) {
        rl::CarInput in{};
        if (t == 0) {
            in.jump = true;
        } else if (t == 157) { // 1.30s after jump release
            in.jump = true;
            in.pitch = -1.0f;
        }
        world.SetCarInput(0, in);
        world.Step();
    }
    RL_ASSERT(!world.GetCar(0).has_flipped);
}

RL_TEST(M1_InfiniteFlipResetBallAndCeiling) {
    rl::MatchConfig cfg{};
    cfg.team_size = 1;
    rl::PhysicsWorld world(cfg);

    // 1. Ball flip reset: car airborne upside-down with 4 wheels touching ball
    world.PlaceBall({0.0f, 0.0f, 500.0f});
    world.PlaceCar(0, {0.0f, 0.0f, 500.0f + rl::cfg::BALL_RADIUS + 8.0f},
                   rl::Quat::Identity(), {0.0f, 0.0f, -50.0f});
    world.MutableCar(0).on_ground = false;
    world.MutableCar(0).has_jumped = true;
    world.MutableCar(0).has_double_jumped = true;
    world.MutableCar(0).has_flipped = true;
    world.MutableCar(0).air_time_since_jump = 1.0f;

    world.SetCarInput(0, rl::CarInput{});
    world.Step();
    RL_ASSERT(world.GetCar(0).wheels_on_ball);
    RL_ASSERT(!world.GetCar(0).has_flipped);
    RL_ASSERT(!world.GetCar(0).has_jumped);
    RL_ASSERT_NEAR(world.GetCar(0).air_time_since_jump, 0.0f, 1e-4f);

    // 2. Ceiling flip reset + unlimited flip window after falling off ceiling without jumping
    world.Reset(cfg);
    // Upside-down car planted on ceiling Z = 2044 - 17.01
    world.PlaceCar(0, {0.0f, 0.0f, rl::cfg::ARENA_HEIGHT_Z - rl::cfg::CAR_RESTING_Z},
                   rl::Quat::FromEuler(0.0f, kHalfPi, kPi));
    world.MutableCar(0).has_jumped = true;
    world.MutableCar(0).has_flipped = true;
    for (int t = 0; t < 15; ++t) {
        rl::CarInput in{};
        in.throttle = 1.0f;
        world.SetCarInput(0, in);
        world.Step();
    }
    RL_ASSERT(world.GetCar(0).on_ground);
    RL_ASSERT(!world.GetCar(0).has_flipped);
    RL_ASSERT(!world.GetCar(0).has_jumped);

    // Let car fall off ceiling (no throttle/sticky loss -> drop to mid-air) for >1.4s, then flip!
    world.PlaceCar(0, {0.0f, 0.0f, 1800.0f}, rl::Quat::FromEuler(0.0f, kHalfPi, kPi),
                   {0.0f, 0.0f, -200.0f});
    for (int t = 0; t < 170; ++t) { // 1.41s falling without jumping
        rl::CarInput in{};
        if (t == 168) {
            in.jump = true;
            in.pitch = -1.0f;
        }
        world.SetCarInput(0, in);
        world.Step();
    }
    RL_ASSERT(world.GetCar(0).has_flipped);
}

RL_TEST(M1_WaveDashHalfFlipKuxirPinchAndDemo) {
    rl::MatchConfig cfg{};
    cfg.team_size = 1;
    rl::PhysicsWorld world(cfg);

    // 1. Wave Dash: descending just above floor, front-flip gains speed & lands cleanly
    world.PlaceCar(0, {0.0f, -2000.0f, 24.0f},
                   rl::Quat::FromEuler(0.15f, kHalfPi, 0.0f),
                   {0.0f, 400.0f, -150.0f});
    world.MutableCar(0).on_ground = false;
    world.MutableCar(0).has_jumped = true;
    for (int t = 0; t < 20; ++t) {
        rl::CarInput in{};
        in.throttle = 1.0f;
        if (t == 0) {
            in.jump = true;
            in.pitch = -1.0f; // Forward wavedash
        }
        world.SetCarInput(0, in);
        world.Step();
    }
    RL_ASSERT(world.GetCar(0).on_ground);
    RL_ASSERT(world.GetCar(0).vel.y > 800.0f);

    // 2. Half-Flip: backflip + pitch cancel at ~180 deg + 180 air roll -> lands facing opposite way
    world.Reset(cfg);
    world.PlaceCar(0, {0.0f, 0.0f, rl::cfg::CAR_RESTING_Z}, rl::Quat::FromEuler(0.0f, kHalfPi, 0.0f));
    for (int t = 0; t < 160; ++t) {
        rl::CarInput in{};
        if (t < 15) {
            in.jump = true; // jump high enough to complete 180 air-roll before landing
        } else if (t == 16) {
            in.jump = true;
            in.pitch = 1.0f; // S = backflip
        } else if (t >= 48 && t < 140) { // cancel ~0.27s after backflip (upside down)
            in.pitch = -1.0f; // W = flip cancel
            in.roll = 1.0f;   // E = 180 air roll
        }
        world.SetCarInput(0, in);
        world.Step();
    }
    const rl::Vec3 fwd_after = world.GetCar(0).orient.RotateVec(rl::Vec3::UnitX());
    RL_ASSERT(fwd_after.y < -0.5f); // Facing -Y instead of +Y!

    // 3. Kuxir Wall Pinch: car slams ball against side wall X = +4096 toward +Y goal
    world.Reset(cfg);
    world.PlaceBall({4000.0f, 0.0f, 150.0f}, {200.0f, 100.0f, 0.0f});
    world.PlaceCar(0, {3910.0f, -95.0f, 150.0f},
                   rl::Quat::FromEuler(0.0f, 0.78f, 0.0f),
                   {1600.0f, 1600.0f, 0.0f});
    for (int t = 0; t < 15; ++t) {
        rl::CarInput in{};
        in.throttle = 1.0f;
        in.boost = true;
        world.SetCarInput(0, in);
        world.Step();
    }
    RL_ASSERT(world.GetBall().vel.y > 2000.0f);
    RL_ASSERT(world.GetBall().vel.Length() > 2200.0f);
    RL_ASSERT(world.GetBall().pos.x <= rl::cfg::ARENA_EXTENT_X - rl::cfg::BALL_RADIUS + 2.0f);

    // 4. Supersonic Demolition & 3.0s Respawn
    world.Reset(cfg);
    world.PlaceCar(0, {0.0f, -400.0f, rl::cfg::CAR_RESTING_Z},
                   rl::Quat::FromEuler(0.0f, kHalfPi, 0.0f),
                   {0.0f, 2250.0f, 0.0f});
    world.PlaceCar(1, {0.0f, -250.0f, rl::cfg::CAR_RESTING_Z},
                   rl::Quat::Identity(),
                   {0.0f, 0.0f, 0.0f});
    bool saw_demo = false;
    for (int t = 0; t < 20; ++t) {
        rl::CarInput in{};
        in.throttle = 1.0f;
        in.boost = true;
        world.SetCarInput(0, in);
        world.Step();
        if (world.LastStepEvents().num_demos > 0) {
            saw_demo = true;
            break;
        }
    }
    RL_ASSERT(saw_demo);
    RL_ASSERT(world.GetCar(1).is_demolished);
    RL_ASSERT_EQ(world.GetCar(0).demos, 1);

    // Advance 3.0s (360 ticks) -> car 1 respawns
    for (int t = 0; t < 365; ++t) {
        world.Step();
    }
    RL_ASSERT(!world.GetCar(1).is_demolished);
}

RL_TEST(M1_ReplayRingBufferAndBitExactDeterminism) {
    // Replay ring buffer chronological indexing across wraparound
    rl::ReplayRingBuffer buf;
    RL_ASSERT(buf.Empty());
    for (int i = 0; i < rl::cfg::REPLAY_BUFFER_FRAMES + 100; ++i) {
        rl::PhysicsSnapshot s{};
        s.tick = static_cast<uint32_t>(i + 1);
        buf.Push(s);
    }
    RL_ASSERT_EQ(buf.Count(), rl::cfg::REPLAY_BUFFER_FRAMES);
    RL_ASSERT_EQ(buf.GetFrame(0).tick, 101u);
    RL_ASSERT_EQ(buf.GetFrame(buf.Count() - 1).tick,
                 static_cast<uint32_t>(rl::cfg::REPLAY_BUFFER_FRAMES + 100));

    // Bit-exact determinism across two independent runs
    rl::MatchConfig cfg{};
    cfg.team_size = 3;
    rl::PhysicsWorld w1(cfg);
    rl::PhysicsWorld w2(cfg);

    for (int t = 0; t < 600; ++t) {
        for (uint8_t c = 0; c < w1.NumCars(); ++c) {
            rl::CarInput in{};
            in.throttle = (t % 120 < 90) ? 1.0f : -0.5f;
            in.steer = ((c + t / 40) % 2 == 0) ? 0.6f : -0.6f;
            in.boost = (t % 90 < 40);
            in.jump = (t == 50 || t == 58 || t == 300);
            in.pitch = (t > 55 && t < 80) ? -1.0f : 0.0f;
            w1.SetCarInput(c, in);
            w2.SetCarInput(c, in);
        }
        w1.Step();
        w2.Step();
    }

    RL_ASSERT_EQ(w1.StateHash(), w2.StateHash());
}

RL_TEST(M1_AutoFlipAutoRollAndClean360Flips) {
    rl::MatchConfig cfg{};
    cfg.team_size = 1;
    rl::PhysicsWorld world(cfg);

    // 1. Tap-jump + Front Flip completes full 360 and lands upright on wheels
    world.PlaceBall({2000.0f, 0.0f, rl::cfg::BALL_RADIUS});
    world.PlaceCar(0, {0.0f, -2000.0f, rl::cfg::CAR_RESTING_Z},
                   rl::Quat::FromEuler(0.0f, kHalfPi, 0.0f),
                   {0.0f, 800.0f, 0.0f});
    for (int t = 0; t < 160; ++t) {
        rl::CarInput in{};
        in.throttle = 1.0f;
        if (t < 4) {
            in.jump = true;
        } else if (t == 12) {
            in.jump = true;
            in.pitch = -1.0f; // W = front flip
        }
        world.SetCarInput(0, in);
        world.Step();
    }
    RL_ASSERT(world.GetCar(0).on_ground);
    RL_ASSERT(world.GetCar(0).orient.ToMat3().Up().z > 0.90f);

    // 2. Tap-jump + Side Flip completes full 360 and lands upright on wheels
    world.Reset(cfg);
    world.PlaceBall({2000.0f, 0.0f, rl::cfg::BALL_RADIUS});
    world.PlaceCar(0, {0.0f, -2000.0f, rl::cfg::CAR_RESTING_Z},
                   rl::Quat::FromEuler(0.0f, kHalfPi, 0.0f),
                   {0.0f, 600.0f, 0.0f});
    for (int t = 0; t < 160; ++t) {
        rl::CarInput in{};
        if (t < 4) {
            in.jump = true;
        } else if (t == 12) {
            in.jump = true;
            in.steer = 1.0f;
            in.yaw = 1.0f; // Right side flip
        }
        world.SetCarInput(0, in);
        world.Step();
    }
    RL_ASSERT(world.GetCar(0).on_ground);
    RL_ASSERT(world.GetCar(0).orient.ToMat3().Up().z > 0.90f);

    // 3. Auto-Flip: upside-down on roof, single Jump press flips upright onto wheels
    world.Reset(cfg);
    world.PlaceBall({2000.0f, 0.0f, rl::cfg::BALL_RADIUS});
    world.PlaceCar(0, {0.0f, -1500.0f, 22.0f},
                   rl::Quat::FromEuler(0.0f, kHalfPi, kPi));
    world.MutableCar(0).on_ground = false;
    world.MutableCar(0).has_jumped = true;
    world.MutableCar(0).has_double_jumped = true;
    world.MutableCar(0).has_flipped = true;
    for (int t = 0; t < 140; ++t) {
        rl::CarInput in{};
        if (t == 5) {
            in.jump = true; // Press Jump while upside-down on ground -> Auto-Flip!
        }
        world.SetCarInput(0, in);
        world.Step();
    }
    RL_ASSERT(world.GetCar(0).on_ground);
    RL_ASSERT(world.GetCar(0).orient.ToMat3().Up().z > 0.90f);

    // 4. Auto-Roll: car on its side on the floor rights itself automatically with zero input
    world.Reset(cfg);
    world.PlaceBall({2000.0f, 0.0f, rl::cfg::BALL_RADIUS});
    world.PlaceCar(0, {0.0f, -1500.0f, 44.0f},
                   rl::Quat::FromEuler(0.0f, kHalfPi, kHalfPi));
    world.MutableCar(0).on_ground = false;
    for (int t = 0; t < 180; ++t) {
        world.SetCarInput(0, rl::CarInput{});
        world.Step();
    }
    RL_ASSERT(world.GetCar(0).on_ground);
    RL_ASSERT(world.GetCar(0).orient.ToMat3().Up().z > 0.90f);

    // 5. Roof + Steer: upside-down on roof, holding steer rolls car back upright
    world.Reset(cfg);
    world.PlaceBall({2000.0f, 0.0f, rl::cfg::BALL_RADIUS});
    world.PlaceCar(0, {0.0f, -1500.0f, 22.0f},
                   rl::Quat::FromEuler(0.0f, kHalfPi, kPi));
    world.MutableCar(0).on_ground = false;
    for (int t = 0; t < 180; ++t) {
        rl::CarInput in{};
        if (t < 90) {
            in.steer = 1.0f;
            in.yaw = 1.0f;
        }
        world.SetCarInput(0, in);
        world.Step();
    }
    RL_ASSERT(world.GetCar(0).on_ground);
    RL_ASSERT(world.GetCar(0).orient.ToMat3().Up().z > 0.90f);
}
