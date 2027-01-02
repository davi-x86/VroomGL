#include "core/constants.hpp"
#include "core/types.hpp"
#include "game/heatseeker_mode.hpp"
#include "game/kickoffs.hpp"
#include "game/match_manager.hpp"
#include "game/rumble_mode.hpp"
#include "game/season_mode.hpp"
#include "game/soccar_mode.hpp"
#include "game/training_packs.hpp"
#include "physics/ball_physics.hpp"
#include "physics/physics_world.hpp"
#include "ui/menu_hud.hpp"
#include "test_harness.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace rl;

constexpr float kPi = 3.14159265358979323846f;

void VerifySymmetricTeamPositions(const PhysicsWorld& world, uint8_t team_size) {
    RL_ASSERT_EQ(world.NumCars(), static_cast<uint8_t>(team_size * 2));

    std::array<Vec3, 3> blue_pos{};
    std::array<Vec3, 3> orange_pos{};
    std::array<Vec3, 3> blue_fwd{};
    std::array<Vec3, 3> orange_fwd{};
    uint8_t nb = 0;
    uint8_t no = 0;

    for (uint8_t i = 0; i < world.NumCars(); ++i) {
        const CarState& c = world.GetCar(i);
        RL_ASSERT_NEAR(c.pos.z, cfg::CAR_RESTING_Z, 0.05f);
        RL_ASSERT_NEAR(c.boost, cfg::CAR_BOOST_SPAWN, 0.05f);
        RL_ASSERT_NEAR(c.vel.Length(), 0.0f, 1e-3f);

        // Official RL kickoff orientations face generally toward center (~within 6.5 deg on 45-deg diagonals)
        const Vec3 fwd = c.orient.ToMat3().Forward();
        const Vec3 to_center = Vec3{-c.pos.x, -c.pos.y, 0.0f}.Normalized();
        RL_ASSERT(fwd.Dot(to_center) > 0.99f);

        if (c.team == Team::Blue) {
            RL_ASSERT(c.pos.y < 0.0f);
            blue_fwd[nb] = fwd;
            blue_pos[nb++] = c.pos;
        } else {
            RL_ASSERT(c.pos.y > 0.0f);
            orange_fwd[no] = fwd;
            orange_pos[no++] = c.pos;
        }
    }

    RL_ASSERT_EQ(nb, team_size);
    RL_ASSERT_EQ(no, team_size);

    for (uint8_t i = 0; i < team_size; ++i) {
        RL_ASSERT_NEAR(orange_pos[i].x, -blue_pos[i].x, 0.05f);
        RL_ASSERT_NEAR(orange_pos[i].y, -blue_pos[i].y, 0.05f);
        RL_ASSERT_NEAR(orange_pos[i].z, blue_pos[i].z, 0.05f);
        RL_ASSERT_NEAR(orange_fwd[i].x, -blue_fwd[i].x, 1e-4f);
        RL_ASSERT_NEAR(orange_fwd[i].y, -blue_fwd[i].y, 1e-4f);
    }

    const BallState& ball = world.GetBall();
    RL_ASSERT_NEAR(ball.pos.x, 0.0f, 1e-3f);
    RL_ASSERT_NEAR(ball.pos.y, 0.0f, 1e-3f);
    RL_ASSERT_NEAR(ball.pos.z, cfg::BALL_RADIUS, 0.05f);
    RL_ASSERT_NEAR(ball.vel.Length(), 0.0f, 1e-3f);
}

void AdvancePastCountdown(MatchManager& mm) {
    mm.RunHeadlessSteps(365);
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::ActivePlay);
}

} // namespace

RL_TEST(Game_KickoffSpawnsSymmetricAllModesAndTeamSizes) {
    // Verify all 5 standard kickoff slots individually
    const std::array<KickoffSlot, 5> slots = {
        KickoffSlot::LeftDiagonal,
        KickoffSlot::RightDiagonal,
        KickoffSlot::BackLeft,
        KickoffSlot::BackRight,
        KickoffSlot::StraightCenter
    };
    for (KickoffSlot slot : slots) {
        const KickoffSpawn b = GetKickoffSpawn(Team::Blue, slot);
        const KickoffSpawn o = GetKickoffSpawn(Team::Orange, slot);
        RL_ASSERT_NEAR(o.pos.x, -b.pos.x, 1e-3f);
        RL_ASSERT_NEAR(o.pos.y, -b.pos.y, 1e-3f);
        RL_ASSERT_NEAR(b.pos.z, cfg::CAR_RESTING_Z, 1e-3f);
        RL_ASSERT_NEAR(o.pos.z, cfg::CAR_RESTING_Z, 1e-3f);

        const Vec3 bf = b.orient.ToMat3().Forward();
        const Vec3 of = o.orient.ToMat3().Forward();
        // Exact 180-degree Blue <-> Orange symmetry
        RL_ASSERT_NEAR(of.x, -bf.x, 1e-4f);
        RL_ASSERT_NEAR(of.y, -bf.y, 1e-4f);
        RL_ASSERT_NEAR(of.z, 0.0f, 1e-4f);
        // Official RL CAR_SPAWN_LOCATIONS_SOCCAR yaw angles: 45/135 deg on diagonals, 90 deg on back/center
        if (slot == KickoffSlot::LeftDiagonal) {
            RL_ASSERT_NEAR(bf.x, 0.70710678f, 1e-4f);
            RL_ASSERT_NEAR(bf.y, 0.70710678f, 1e-4f);
        } else if (slot == KickoffSlot::RightDiagonal) {
            RL_ASSERT_NEAR(bf.x, -0.70710678f, 1e-4f);
            RL_ASSERT_NEAR(bf.y, 0.70710678f, 1e-4f);
        } else {
            RL_ASSERT_NEAR(bf.x, 0.0f, 1e-4f);
            RL_ASSERT_NEAR(bf.y, 1.0f, 1e-4f);
        }
    }

    // Verify 1v1, 2v2, and 3v3 across all 5 formation indices
    PhysicsWorld world;
    for (uint8_t team_size = 1; team_size <= 3; ++team_size) {
        MatchConfig cfg{};
        cfg.team_size = team_size;
        world.Reset(cfg);
        for (uint32_t k = 0; k < 5; ++k) {
            SetupKickoff(world, team_size, k);
            VerifySymmetricTeamPositions(world, team_size);
        }
    }
}

RL_TEST(Game_SoccarClockGoalReplayAndNextKickoff) {
    MatchManager mm;
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 1;
    cfg.bot_difficulty = BotDifficulty::Bronze;
    cfg.match_duration_sec = cfg::SOCCAR_MATCH_SECONDS;

    mm.StartMatch(cfg);
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::KickoffCountdown);
    RL_ASSERT_NEAR(mm.State().time_remaining, 300.0f, 1e-3f);

    // During countdown, clock remains at 300.0s
    mm.RunHeadlessSteps(120);
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::KickoffCountdown);
    RL_ASSERT_NEAR(mm.State().time_remaining, 300.0f, 1e-3f);

    // Finish remaining 2s of countdown -> ActivePlay
    mm.RunHeadlessSteps(245);
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::ActivePlay);

    const float time_before = mm.State().time_remaining;
    mm.RunHeadlessSteps(120); // 1.0s of ActivePlay
    RL_ASSERT_NEAR(time_before - mm.State().time_remaining, 1.0f, 0.05f);

    // Build some replay frames, then fire ball into Orange goal (+Y)
    mm.MutableWorld().PlaceBall(Vec3{0.0f, 4900.0f, 200.0f}, Vec3{0.0f, 2400.0f, 0.0f});
    bool scored = false;
    for (int i = 0; i < 60; ++i) {
        mm.Step(CarInput{});
        if (mm.State().phase == MatchPhase::GoalScored) {
            scored = true;
            break;
        }
    }
    RL_ASSERT(scored);
    RL_ASSERT_EQ(mm.State().blue_score, 1);
    RL_ASSERT_EQ(mm.State().orange_score, 0);

    // Step through 2.0s GoalScored celebration -> ReplayPlayback
    mm.RunHeadlessSteps(245);
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::ReplayPlayback);

    // Verify GetRenderSnapshot returns buffered replay motion
    const PhysicsSnapshot snap_start = mm.GetRenderSnapshot(0.0f);
    mm.RunHeadlessSteps(30);
    const PhysicsSnapshot snap_mid = mm.GetRenderSnapshot(0.5f);
    RL_ASSERT(snap_mid.tick >= snap_start.tick);

    // Run through remaining replay until next kickoff
    bool back_to_kickoff = false;
    for (int i = 0; i < 700; ++i) {
        mm.Step(CarInput{});
        if (mm.State().phase == MatchPhase::KickoffCountdown) {
            back_to_kickoff = true;
            break;
        }
    }
    RL_ASSERT(back_to_kickoff);
    RL_ASSERT_NEAR(mm.World().GetBall().pos.x, 0.0f, 1e-2f);
    RL_ASSERT_NEAR(mm.World().GetBall().pos.y, 0.0f, 1e-2f);
    RL_ASSERT_NEAR(mm.World().GetBall().pos.z, cfg::BALL_RADIUS, 0.1f);
}

RL_TEST(Game_SoccarOvertimeTriggerAndGoldenGoalWin) {
    MatchManager mm;
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 1;
    cfg.bot_difficulty = BotDifficulty::Bronze;
    cfg.match_duration_sec = 1.0f;

    mm.StartMatch(cfg);
    AdvancePastCountdown(mm);

    // Keep ball high in the air while clock hits 0:00 -> must NOT end or enter OT yet
    mm.MutableWorld().PlaceBall(Vec3{0.0f, 0.0f, 800.0f}, Vec3{0.0f, 0.0f, 50.0f});
    mm.RunHeadlessSteps(130); // > 1.0s
    RL_ASSERT_NEAR(mm.State().time_remaining, 0.0f, 1e-4f);
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::ActivePlay);
    RL_ASSERT(!mm.State().is_overtime);

    // Drop ball onto floor -> tied (0-0) triggers OvertimeCountdown
    mm.MutableWorld().PlaceBall(Vec3{0.0f, 0.0f, cfg::BALL_RADIUS + 1.0f}, Vec3{0.0f, 0.0f, -20.0f});
    mm.Step(CarInput{});
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::OvertimeCountdown);
    RL_ASSERT(mm.State().is_overtime);
    RL_ASSERT_NEAR(mm.State().time_remaining, 0.0f, 1e-4f);

    // Finish 3.0s OvertimeCountdown -> ActivePlay with count-up clock
    mm.RunHeadlessSteps(365);
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::ActivePlay);
    mm.RunHeadlessSteps(60);
    RL_ASSERT(mm.State().time_remaining > 0.4f);

    // Score golden goal for Orange (-Y)
    mm.MutableWorld().PlaceBall(Vec3{0.0f, -4900.0f, 200.0f}, Vec3{0.0f, -2400.0f, 0.0f});
    for (int i = 0; i < 60; ++i) {
        mm.Step(CarInput{});
        if (mm.State().phase == MatchPhase::GoalScored) {
            break;
        }
    }
    RL_ASSERT_EQ(mm.State().orange_score, 1);

    // After celebration -> MatchOver immediately (no second kickoff)
    mm.RunHeadlessSteps(250);
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::MatchOver);
}

RL_TEST(Game_SoccarMatchOverWhenNotTiedAtZero) {
    MatchManager mm;
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 1;
    cfg.bot_difficulty = BotDifficulty::Bronze;
    cfg.match_duration_sec = 1.0f;

    mm.StartMatch(cfg);
    AdvancePastCountdown(mm);

    mm.MutableWorld().PlaceBall(Vec3{0.0f, 5050.0f, 200.0f}, Vec3{0.0f, 2400.0f, 0.0f});
    for (int i = 0; i < 40; ++i) {
        mm.Step(CarInput{});
        if (mm.State().phase == MatchPhase::GoalScored) {
            break;
        }
    }
    RL_ASSERT_EQ(mm.State().blue_score, 1);

    // Wait through celebration + replay + next kickoff + remaining <1s clock while keeping ball on floor
    for (int i = 0; i < 1200; ++i) {
        mm.Step(CarInput{});
        if (mm.State().phase == MatchPhase::MatchOver) {
            break;
        }
        if (mm.State().phase == MatchPhase::ActivePlay && mm.State().time_remaining <= 0.05f) {
            mm.MutableWorld().PlaceBall(Vec3{0.0f, 0.0f, cfg::BALL_RADIUS}, Vec3::Zero());
        }
    }
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::MatchOver);
    RL_ASSERT(!mm.State().is_overtime);
}

RL_TEST(Game_HeatseekerHomingCurveAndEscalation) {
    MatchManager mm;
    MatchConfig cfg{};
    cfg.mode = GameMode::Heatseeker;
    cfg.team_size = 2;
    cfg.bot_difficulty = BotDifficulty::Bronze;
    cfg.random_seed = 2027u;
    mm.StartMatch(cfg);

    // Before first touch: ball must be neutral (is_seeking == false), cars facing straight (+/-Y),
    // and ball aligned directly ahead of one of the serving team's players!
    RL_ASSERT(mm.State().heatseeker.active);
    RL_ASSERT(!mm.State().heatseeker.is_seeking);
    const BallState& init_ball = mm.World().GetBall();
    RL_ASSERT_NEAR(std::fabs(init_ball.pos.y), 2220.0f, 1.0f);
    bool aligned_with_server = false;
    for (uint8_t i = 0; i < mm.World().NumCars(); ++i) {
        const CarState& c = mm.World().GetCar(i);
        const Vec3 fwd = c.orient.ToMat3().Forward();
        RL_ASSERT_NEAR(fwd.x, 0.0f, 1e-3f);
        RL_ASSERT_NEAR(fwd.y, (c.team == Team::Blue) ? 1.0f : -1.0f, 1e-3f);
        if ((init_ball.pos.y < 0.0f && c.team == Team::Blue) ||
            (init_ball.pos.y > 0.0f && c.team == Team::Orange)) {
            if (std::fabs(c.pos.x - init_ball.pos.x) < 1.0f) {
                aligned_with_server = true;
            }
        }
    }
    RL_ASSERT(aligned_with_server);

    AdvancePastCountdown(mm);

    RL_ASSERT(mm.State().heatseeker.active);
    RL_ASSERT(!mm.State().heatseeker.is_seeking);
    RL_ASSERT_EQ(mm.State().heatseeker.touch_count, 0);
    RL_ASSERT_NEAR(mm.State().heatseeker.intensity, 0.0f, 1e-4f);

    // Blue car (car 0) drives straight into ball
    mm.MutableWorld().PlaceCar(
        0, Vec3{0.0f, -300.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f));
    for (uint8_t i = 1; i < mm.World().NumCars(); ++i) {
        mm.MutableWorld().PlaceCar(
            i, Vec3{3000.0f, 4000.0f - 300.0f * static_cast<float>(i), cfg::CAR_RESTING_Z},
            Quat::FromEuler(0.0f, -kPi * 0.5f, 0.0f));
    }
    mm.MutableWorld().PlaceBall(Vec3{0.0f, 0.0f, cfg::BALL_RADIUS}, Vec3::Zero());

    CarInput drive_fwd{};
    drive_fwd.throttle = 1.0f;
    drive_fwd.boost = true;

    for (int i = 0; i < 120; ++i) {
        mm.Step(drive_fwd);
        if (mm.State().heatseeker.touch_count > 0) {
            break;
        }
    }
    RL_ASSERT(mm.State().heatseeker.is_seeking);
    RL_ASSERT(mm.State().heatseeker.touch_count >= 1);
    RL_ASSERT_EQ(mm.State().heatseeker.target_team, Team::Orange);
    RL_ASSERT(mm.State().heatseeker.current_target_speed >= HeatseekerMode::kBaseTargetSpeed);
    RL_ASSERT(mm.State().heatseeker.intensity > 0.0f);

    const float speed_after_touch = mm.State().heatseeker.current_target_speed;
    const float intensity_after_touch = mm.State().heatseeker.intensity;

    // Launch ball off-axis at +X and verify Heatseeker curves it back toward Orange goal (0, +5120)
    mm.MutableWorld().PlaceBall(Vec3{1500.0f, 0.0f, 400.0f}, Vec3{1100.0f, 1500.0f, 200.0f});
    mm.MutableWorld().MutableBall().has_been_touched = true;
    mm.RunHeadlessSteps(160);
    // Real RocketSim Heatseeker curve turns smoothly inward (vx becomes negative) toward X = 0
    RL_ASSERT(mm.World().GetBall().vel.x < 0.0f);
    RL_ASSERT(mm.World().GetBall().vel.y > 0.0f);

    // Backboard save: hit high Orange backboard above goal height
    mm.MutableWorld().PlaceBall(Vec3{0.0f, 4980.0f, 950.0f}, Vec3{0.0f, 2500.0f, 0.0f});
    mm.MutableWorld().MutableBall().has_been_touched = true;
    for (int i = 0; i < 40; ++i) {
        mm.Step(CarInput{});
        if (mm.State().heatseeker.backboard_saves > 0) {
            break;
        }
    }
    RL_ASSERT(mm.State().heatseeker.backboard_saves >= 1);
    RL_ASSERT_EQ(mm.State().heatseeker.target_team, Team::Blue);
    RL_ASSERT(mm.State().heatseeker.current_target_speed > speed_after_touch);
    RL_ASSERT(mm.State().heatseeker.intensity > intensity_after_touch);
}

RL_TEST(Game_RumbleRechargeCycleStartAndPostGoal) {
    MatchManager mm;
    MatchConfig cfg{};
    cfg.mode = GameMode::Rumble;
    cfg.team_size = 1;
    cfg.bot_difficulty = BotDifficulty::Bronze;
    cfg.random_seed = 4242u;

    mm.StartMatch(cfg);
    AdvancePastCountdown(mm);

    // Keep bot and ball far apart in opposite corners so no goal interrupts the 10s recharge
    mm.MutableWorld().PlaceCar(1, Vec3{-3500.0f, 4500.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
    mm.MutableWorld().MutableCar(1).boost = 0.0f;
    mm.MutableWorld().PlaceBall(Vec3{3500.0f, -4500.0f, cfg::BALL_RADIUS}, Vec3::Zero());

    RL_ASSERT_EQ(mm.State().rumble.slots[0].held_item, RumbleItem::None);
    RL_ASSERT_NEAR(mm.State().rumble.slots[0].recharge_timer, cfg::RUMBLE_RECHARGE_SECONDS, 0.05f);

    // 9.5s: not yet granted
    mm.RunHeadlessSteps(static_cast<int32_t>(9.5f * cfg::TICK_RATE));
    RL_ASSERT_EQ(mm.State().rumble.slots[0].held_item, RumbleItem::None);

    // +0.7s (total 10.2s): granted!
    mm.RunHeadlessSteps(static_cast<int32_t>(0.7f * cfg::TICK_RATE));
    RL_ASSERT(mm.State().rumble.slots[0].held_item != RumbleItem::None);
    RL_ASSERT(mm.State().rumble.slots[1].held_item != RumbleItem::None);

    // Score a goal -> celebration -> replay -> next kickoff resets Rumble timers and clears held items
    mm.MutableWorld().PlaceBall(Vec3{0.0f, 4950.0f, 200.0f}, Vec3{0.0f, 2400.0f, 0.0f});
    for (int i = 0; i < 40; ++i) {
        mm.Step(CarInput{});
        if (mm.State().phase == MatchPhase::GoalScored) {
            break;
        }
    }
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::GoalScored);

    for (int i = 0; i < 1400; ++i) {
        mm.Step(CarInput{});
        if (mm.State().phase == MatchPhase::KickoffCountdown) {
            break;
        }
    }
    RL_ASSERT_EQ(mm.State().phase, MatchPhase::KickoffCountdown);
    RL_ASSERT_EQ(mm.State().rumble.slots[0].held_item, RumbleItem::None);
    RL_ASSERT_NEAR(mm.State().rumble.slots[0].recharge_timer, cfg::RUMBLE_RECHARGE_SECONDS, 0.05f);
    RL_ASSERT(!mm.World().GetCar(0).has_spikes);
    RL_ASSERT(!mm.World().GetCar(0).power_hitter_active);
    RL_ASSERT(!mm.World().GetCar(0).disruptor_active);
    RL_ASSERT(!mm.World().GetBall().is_frozen);
    RL_ASSERT_EQ(mm.World().GetBall().spiked_by_car_id, static_cast<int8_t>(-1));
}

RL_TEST(Game_RumbleAllTenPowerUpsFunctional) {
    auto world_ptr = std::make_unique<PhysicsWorld>();
    PhysicsWorld& world = *world_ptr;
    MatchState state{};
    RumbleMode rumble{};

    auto reset_case = [&]() {
        MatchConfig cfg{};
        cfg.mode = GameMode::Rumble;
        cfg.team_size = 1;
        cfg.random_seed = 777u;
        world.Reset(cfg);
        state = MatchState{};
        state.phase = MatchPhase::ActivePlay;
        rumble.Reset(cfg, state);
        world.PlaceCar(0, Vec3{0.0f, 0.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f));
        world.PlaceCar(1, Vec3{0.0f, 1500.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, -kPi * 0.5f, 0.0f));
        world.PlaceBall(Vec3{0.0f, 500.0f, cfg::BALL_RADIUS}, Vec3::Zero());
    };

    auto step_rumble = [&](const std::array<CarInput, cfg::MAX_CARS>& inputs, int ticks) {
        for (int t = 0; t < ticks; ++t) {
            rumble.PreStep(state, world, inputs, cfg::DT);
            for (uint8_t i = 0; i < world.NumCars(); ++i) {
                CarInput in = inputs[i];
                if (world.GetCar(i).disruptor_active) {
                    in.throttle = 1.0f;
                    in.boost = true;
                }
                world.SetCarInput(i, in);
            }
            world.Step(cfg::DT);
            rumble.PostStep(state, world);
        }
    };

    // 1. Plunger
    {
        reset_case();
        world.PlaceBall(Vec3{0.0f, 1200.0f, 300.0f}, Vec3::Zero());
        state.rumble.slots[0].held_item = RumbleItem::Plunger;
        std::array<CarInput, cfg::MAX_CARS> inputs{};
        inputs[0].use_item = true;
        step_rumble(inputs, 1);
        RL_ASSERT_EQ(state.rumble.slots[0].held_item, RumbleItem::None);
        RL_ASSERT(state.rumble.slots[0].item_active);
        inputs[0].use_item = false;
        step_rumble(inputs, 45);
        RL_ASSERT(world.GetBall().pos.y < 1000.0f);
        RL_ASSERT(world.GetBall().vel.y < -300.0f);
    }

    // 2. GrapplingHook
    {
        reset_case();
        world.PlaceBall(Vec3{0.0f, 1800.0f, 300.0f}, Vec3::Zero());
        state.rumble.slots[0].held_item = RumbleItem::GrapplingHook;
        std::array<CarInput, cfg::MAX_CARS> inputs{};
        inputs[0].use_item = true;
        step_rumble(inputs, 1);
        RL_ASSERT_EQ(state.rumble.slots[0].held_item, RumbleItem::None);
        inputs[0].use_item = false;
        step_rumble(inputs, 45);
        RL_ASSERT(world.GetCar(0).pos.y > 400.0f);
        RL_ASSERT(world.GetCar(0).vel.y > 500.0f);
    }

    // 3. Haymaker
    {
        reset_case();
        world.PlaceBall(Vec3{0.0f, 600.0f, cfg::BALL_RADIUS}, Vec3::Zero());
        state.rumble.slots[0].held_item = RumbleItem::Haymaker;
        std::array<CarInput, cfg::MAX_CARS> inputs{};
        inputs[0].use_item = true;
        step_rumble(inputs, 1);
        RL_ASSERT_EQ(state.rumble.slots[0].held_item, RumbleItem::None);
        RL_ASSERT(world.GetBall().vel.y > 1000.0f);
    }

    // 4. Spikes
    {
        reset_case();
        world.PlaceBall(Vec3{0.0f, 140.0f, cfg::BALL_RADIUS}, Vec3::Zero());
        state.rumble.slots[0].held_item = RumbleItem::Spikes;
        std::array<CarInput, cfg::MAX_CARS> inputs{};
        inputs[0].use_item = true;
        inputs[0].throttle = 1.0f;
        step_rumble(inputs, 1);
        RL_ASSERT(world.GetCar(0).has_spikes);
        RL_ASSERT_EQ(world.GetBall().spiked_by_car_id, static_cast<int8_t>(0));
        inputs[0].use_item = false;
        step_rumble(inputs, 60);
        RL_ASSERT_EQ(world.GetBall().spiked_by_car_id, static_cast<int8_t>(0));
        // Ball travels with car
        RL_ASSERT(world.GetBall().pos.y > 200.0f);
        // After 5.0s total duration, spikes detach (1:1 with RL)
        step_rumble(inputs, 550);
        RL_ASSERT(!world.GetCar(0).has_spikes);
        RL_ASSERT_EQ(world.GetBall().spiked_by_car_id, static_cast<int8_t>(-1));
    }

    // 5. Magnetizer
    {
        reset_case();
        world.PlaceBall(Vec3{0.0f, 800.0f, cfg::BALL_RADIUS}, Vec3::Zero());
        state.rumble.slots[0].held_item = RumbleItem::Magnetizer;
        std::array<CarInput, cfg::MAX_CARS> inputs{};
        inputs[0].use_item = true;
        step_rumble(inputs, 1);
        RL_ASSERT(state.rumble.slots[0].item_active);
        RL_ASSERT_EQ(state.rumble.slots[0].target_car_id, static_cast<int8_t>(-2));
        inputs[0].use_item = false;
        step_rumble(inputs, 60);
        RL_ASSERT(world.GetBall().pos.y < 750.0f);
        RL_ASSERT(world.GetBall().vel.y < -100.0f);
    }

    // 6. Freeze
    {
        reset_case();
        world.PlaceBall(Vec3{0.0f, 500.0f, 500.0f}, Vec3{900.0f, 1200.0f, 400.0f});
        state.rumble.slots[0].held_item = RumbleItem::Freeze;
        std::array<CarInput, cfg::MAX_CARS> inputs{};
        inputs[0].use_item = true;
        step_rumble(inputs, 1);
        RL_ASSERT(world.GetBall().is_frozen);
        RL_ASSERT_NEAR(world.GetBall().vel.Length(), 0.0f, 1e-3f);
        inputs[0].use_item = false;
        step_rumble(inputs, 30);
        RL_ASSERT(world.GetBall().is_frozen);
        RL_ASSERT_NEAR(world.GetBall().pos.z, 500.0f, 1.0f);
    }

    // 7. Swapper
    {
        reset_case();
        const Vec3 p0{-800.0f, -900.0f, cfg::CAR_RESTING_Z};
        const Vec3 p1{700.0f, 1100.0f, cfg::CAR_RESTING_Z};
        world.PlaceCar(0, p0, Quat::FromEuler(0.0f, kPi * 0.25f, 0.0f));
        world.PlaceCar(1, p1, Quat::FromEuler(0.0f, -kPi * 0.75f, 0.0f));
        state.rumble.slots[0].held_item = RumbleItem::Swapper;
        std::array<CarInput, cfg::MAX_CARS> inputs{};
        inputs[0].use_item = true;
        step_rumble(inputs, 1);
        RL_ASSERT_NEAR(world.GetCar(0).pos.x, p1.x, 5.0f);
        RL_ASSERT_NEAR(world.GetCar(0).pos.y, p1.y, 5.0f);
        RL_ASSERT_NEAR(world.GetCar(1).pos.x, p0.x, 5.0f);
        RL_ASSERT_NEAR(world.GetCar(1).pos.y, p0.y, 5.0f);
    }

    // 8. Disruptor (forces uncontrollable infinite boost while active, even from 0 boost)
    {
        reset_case();
        world.MutableCar(1).boost = 0.0f;
        state.rumble.slots[0].held_item = RumbleItem::Disruptor;
        std::array<CarInput, cfg::MAX_CARS> inputs{};
        inputs[0].use_item = true;
        step_rumble(inputs, 1);
        RL_ASSERT(world.GetCar(1).disruptor_active);
        inputs[0].use_item = false;
        step_rumble(inputs, 60);
        RL_ASSERT(world.GetCar(1).boost >= 99.0f);
        RL_ASSERT(world.GetCar(1).vel.Length() > 500.0f);
        // After 5.0s total, disruptor expires (1:1 with RL)
        step_rumble(inputs, 550);
        RL_ASSERT(!world.GetCar(1).disruptor_active);
    }

    // 9. Boot
    {
        reset_case();
        state.rumble.slots[0].held_item = RumbleItem::Boot;
        std::array<CarInput, cfg::MAX_CARS> inputs{};
        inputs[0].use_item = true;
        step_rumble(inputs, 3);
        RL_ASSERT(world.GetCar(1).vel.y > 700.0f);
        RL_ASSERT(world.GetCar(1).vel.z > 300.0f);
        RL_ASSERT(world.GetCar(1).pos.z > cfg::CAR_RESTING_Z + 10.0f);
    }

    // 10. PowerHitter
    {
        reset_case();
        state.rumble.slots[0].held_item = RumbleItem::PowerHitter;
        std::array<CarInput, cfg::MAX_CARS> inputs{};
        inputs[0].use_item = true;
        step_rumble(inputs, 1);
        RL_ASSERT(world.GetCar(0).power_hitter_active);
        inputs[0].use_item = false;
        // Expires after 10.0s
        step_rumble(inputs, 1210);
        RL_ASSERT(!world.GetCar(0).power_hitter_active);
    }
}

RL_TEST(Game_RumbleFreezeDetachesSpikesAndStaysFrozen) {
    auto world_ptr = std::make_unique<PhysicsWorld>();
    PhysicsWorld& world = *world_ptr;

    MatchConfig cfg{};
    cfg.mode = GameMode::Rumble;
    cfg.team_size = 1;
    cfg.random_seed = 909u;
    world.Reset(cfg);

    MatchState state{};
    state.phase = MatchPhase::ActivePlay;
    RumbleMode rumble{};
    rumble.Reset(cfg, state);

    world.PlaceCar(0, Vec3{0.0f, 0.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f));
    world.PlaceCar(1, Vec3{0.0f, 1800.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, -kPi * 0.5f, 0.0f));
    world.PlaceBall(Vec3{0.0f, 140.0f, cfg::BALL_RADIUS}, Vec3::Zero());

    auto step_once = [&](const std::array<CarInput, cfg::MAX_CARS>& inputs) {
        rumble.PreStep(state, world, inputs, cfg::DT);
        for (uint8_t i = 0; i < world.NumCars(); ++i) {
            world.SetCarInput(i, inputs[i]);
        }
        world.Step(cfg::DT);
        rumble.PostStep(state, world);
    };

    // Car 0 activates Spikes and attaches the ball while driving
    state.rumble.slots[0].held_item = RumbleItem::Spikes;
    std::array<CarInput, cfg::MAX_CARS> inputs{};
    inputs[0].use_item = true;
    inputs[0].throttle = 1.0f;
    step_once(inputs);
    inputs[0].use_item = false;
    for (int i = 0; i < 15; ++i) {
        step_once(inputs);
    }
    RL_ASSERT(world.GetCar(0).has_spikes);
    RL_ASSERT_EQ(world.GetBall().spiked_by_car_id, static_cast<int8_t>(0));

    // Car 1 activates Freeze while Car 0 is carrying the spiked ball
    state.rumble.slots[1].held_item = RumbleItem::Freeze;
    inputs[1].use_item = true;
    step_once(inputs);
    inputs[1].use_item = false;

    RL_ASSERT_EQ(world.GetBall().spiked_by_car_id, static_cast<int8_t>(-1));
    RL_ASSERT(!world.GetCar(0).has_spikes);
    RL_ASSERT(world.GetBall().is_frozen);
    RL_ASSERT_NEAR(world.GetBall().vel.Length(), 0.0f, 1e-3f);

    // Ball remains frozen on subsequent ticks as Car 0 drives past underneath
    for (int i = 0; i < 10; ++i) {
        step_once(inputs);
    }
    RL_ASSERT(world.GetBall().is_frozen);
    RL_ASSERT_EQ(world.GetBall().spiked_by_car_id, static_cast<int8_t>(-1));
}

RL_TEST(Game_BotNamesScorerAttributionAndSkipReplay) {
    auto mgr = std::make_unique<MatchManager>();
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 3;
    cfg.random_seed = 42u;
    mgr->SetHumanControlled(true);
    mgr->StartMatch(cfg);

    // Human car 0 is "YOU"; all 5 bots get unique non-empty names from the roster
    RL_ASSERT(std::string(mgr->State().car_names[0].data()) == "YOU");
    for (uint8_t i = 1; i < 6; ++i) {
        std::string name_i(mgr->State().car_names[i].data());
        RL_ASSERT(!name_i.empty());
        RL_ASSERT(name_i != "YOU");
        for (uint8_t j = 1; j < i; ++j) {
            RL_ASSERT(name_i != std::string(mgr->State().car_names[j].data()));
        }
    }

    // Advance past 3s kickoff countdown
    mgr->RunHeadlessSteps(365);
    RL_ASSERT(mgr->State().phase == MatchPhase::ActivePlay);

    // Have bot car 1 (Blue team) touch the ball and launch it into Orange goal (+Y)
    mgr->MutableWorld().PlaceCar(1, Vec3{0.0f, 4700.0f, cfg::CAR_RESTING_Z},
                                 Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f),
                                 Vec3{0.0f, 1800.0f, 0.0f});
    mgr->MutableWorld().PlaceBall(Vec3{0.0f, 4880.0f, cfg::BALL_RADIUS},
                                  Vec3{0.0f, 1200.0f, 0.0f});
    for (int t = 0; t < 120 && mgr->State().phase == MatchPhase::ActivePlay; ++t) {
        mgr->Step(CarInput{});
    }
    RL_ASSERT(mgr->State().phase == MatchPhase::GoalScored);
    RL_ASSERT_EQ(mgr->State().last_scorer_car_id, static_cast<int8_t>(1));
    RL_ASSERT(!mgr->State().last_goal_was_own_goal);
    RL_ASSERT(mgr->State().last_goal_speed_kmh > 30.0f);

    // Advance through 2s goal celebration into ReplayPlayback
    mgr->RunHeadlessSteps(250);
    RL_ASSERT(mgr->State().phase == MatchPhase::ReplayPlayback);
    RL_ASSERT(mgr->State().replay_duration_sec > 0.5f);

    // SkipReplay immediately transitions to KickoffCountdown and resets ball to center
    RL_ASSERT(mgr->SkipReplay());
    RL_ASSERT(mgr->State().phase == MatchPhase::KickoffCountdown);
    RL_ASSERT_NEAR(mgr->World().GetBall().pos.x, 0.0f, 1e-2f);
    RL_ASSERT_NEAR(mgr->World().GetBall().pos.y, 0.0f, 1e-2f);
    RL_ASSERT(!mgr->SkipReplay()); // No-op outside ReplayPlayback
}

RL_TEST(Game_ScoreboardStatsAndPlayCallouts) {
    // 1. Verify 3v3 scoreboard rows contain all 6 participants, bot flags, names, and stats
    {
        auto mgr3 = std::make_unique<MatchManager>();
        MatchConfig cfg3{};
        cfg3.mode = GameMode::Soccar;
        cfg3.team_size = 3;
        cfg3.bot_difficulty = BotDifficulty::Gold;
        cfg3.random_seed = 77u;
        mgr3->SetHumanControlled(true);
        mgr3->StartMatch(cfg3);

        const PhysicsSnapshot snap3 = mgr3->GetRenderSnapshot(1.0f);
        const std::vector<ScoreboardRow> rows = MenuHud::BuildScoreboardRows(snap3, mgr3->State());
        RL_ASSERT_EQ(rows.size(), static_cast<size_t>(6));

        int blue_rows = 0;
        int orange_rows = 0;
        bool saw_human = false;
        for (size_t i = 0; i < rows.size(); ++i) {
            const ScoreboardRow& r = rows[i];
            RL_ASSERT(r.name[0] != '\0');
            if (r.team == Team::Blue) {
                ++blue_rows;
                RL_ASSERT(orange_rows == 0); // Blue grouped before Orange
            } else {
                ++orange_rows;
            }
            if (r.car_id == 0) {
                RL_ASSERT(!r.is_bot);
                RL_ASSERT_EQ(std::string(r.name.data()), std::string("YOU"));
                saw_human = true;
            } else {
                RL_ASSERT(r.is_bot);
                RL_ASSERT(std::string(r.name.data()) != "YOU");
            }
        }
        RL_ASSERT(saw_human);
        RL_ASSERT_EQ(blue_rows, 3);
        RL_ASSERT_EQ(orange_rows, 3);
    }

    // 2. Verify First Touch, Shots (Chutes), Aerial Hit, Epic Save (Defesas), Demolition & cooldowns
    auto mgr = std::make_unique<MatchManager>();
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 1;
    cfg.bot_difficulty = BotDifficulty::Bronze;
    cfg.random_seed = 101u;
    mgr->SetHumanControlled(true);
    mgr->StartMatch(cfg);
    AdvancePastCountdown(*mgr);

    auto step_has_callout = [&](PlayCalloutType t) {
        const StepEvents& ev = mgr->LastStepEvents();
        for (uint8_t i = 0; i < ev.num_callouts; ++i) {
            if (ev.callouts[i].type == t) {
                return true;
            }
        }
        return false;
    };
    auto state_has_callout = [&](PlayCalloutType t) {
        const MatchState& st = mgr->State();
        for (uint8_t i = 0; i < st.num_active_callouts; ++i) {
            if (st.active_callouts[i].type == t) {
                return true;
            }
        }
        return false;
    };

    // Park Orange bot out of the way
    mgr->MutableWorld().PlaceCar(1, Vec3{3000.0f, 4200.0f, cfg::CAR_RESTING_Z},
                                 Quat::FromEuler(0.0f, -kPi * 0.5f, 0.0f));

    // 2a. FIRST TOUCH! triggers once on first ball touch after kickoff, never on ground Aerial
    mgr->MutableWorld().PlaceCar(0, Vec3{0.0f, -240.0f, cfg::CAR_RESTING_Z},
                                 Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f),
                                 Vec3{0.0f, 1100.0f, 0.0f});
    mgr->MutableWorld().PlaceBall(Vec3{0.0f, 0.0f, cfg::BALL_RADIUS}, Vec3::Zero());
    CarInput drive_fwd{};
    drive_fwd.throttle = 1.0f;
    drive_fwd.boost = true;

    bool got_first_touch = false;
    bool got_ground_aerial = false;
    for (int i = 0; i < 60; ++i) {
        mgr->Step(drive_fwd);
        if (step_has_callout(PlayCalloutType::FirstTouch)) {
            got_first_touch = true;
            break;
        }
        if (step_has_callout(PlayCalloutType::AerialHit)) {
            got_ground_aerial = true;
        }
    }
    RL_ASSERT(got_first_touch);
    RL_ASSERT(!got_ground_aerial);
    RL_ASSERT(mgr->State().first_touch_awarded);
    RL_ASSERT(state_has_callout(PlayCalloutType::FirstTouch));

    // Second touch in same kickoff must NOT emit FirstTouch again
    mgr->MutableWorld().PlaceCar(0, Vec3{0.0f, 500.0f, cfg::CAR_RESTING_Z},
                                 Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f),
                                 Vec3{0.0f, 1400.0f, 0.0f});
    mgr->MutableWorld().PlaceBall(Vec3{0.0f, 760.0f, cfg::BALL_RADIUS}, Vec3::Zero());
    bool got_second_first_touch = false;
    for (int i = 0; i < 60; ++i) {
        mgr->Step(drive_fwd);
        if (step_has_callout(PlayCalloutType::FirstTouch)) {
            got_second_first_touch = true;
        }
        if (mgr->World().GetCar(0).shots >= 1) {
            break;
        }
    }
    RL_ASSERT(!got_second_first_touch);
    RL_ASSERT(mgr->World().GetCar(0).shots >= 1);

    // 2b. AERIAL HIT! (both car and ball airborne >= 320 / 300 uu) + anti-spam cooldown
    mgr->MutableWorld().PlaceCar(0, Vec3{0.0f, 0.0f, 440.0f},
                                 Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f),
                                 Vec3{0.0f, 1200.0f, 80.0f});
    mgr->MutableWorld().MutableCar(0).on_ground = false;
    mgr->MutableWorld().MutableCar(0).wheels_on_ground = 0;
    mgr->MutableWorld().PlaceBall(Vec3{0.0f, 180.0f, 445.0f}, Vec3::Zero());

    bool got_aerial = false;
    for (int i = 0; i < 45; ++i) {
        mgr->Step(CarInput{});
        if (step_has_callout(PlayCalloutType::AerialHit)) {
            got_aerial = true;
            break;
        }
    }
    RL_ASSERT(got_aerial);
    RL_ASSERT(state_has_callout(PlayCalloutType::AerialHit));

    // Immediate second airborne touch within cooldown (< 2.0s) must NOT spam AerialHit
    mgr->MutableWorld().PlaceCar(0, Vec3{0.0f, 0.0f, 440.0f},
                                 Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f),
                                 Vec3{0.0f, 1200.0f, 80.0f});
    mgr->MutableWorld().MutableCar(0).on_ground = false;
    mgr->MutableWorld().MutableCar(0).wheels_on_ground = 0;
    mgr->MutableWorld().PlaceBall(Vec3{0.0f, 180.0f, 445.0f}, Vec3::Zero());
    bool spammed_aerial = false;
    for (int i = 0; i < 35; ++i) {
        mgr->Step(CarInput{});
        if (step_has_callout(PlayCalloutType::AerialHit)) {
            spammed_aerial = true;
        }
    }
    RL_ASSERT(!spammed_aerial);

    // 2c. EPIC SAVE! (PlaceBall threat into Blue goal box deflected away -> saves++ & EpicSave)
    mgr->MutableWorld().PlaceCar(1, Vec3{3000.0f, 4200.0f, cfg::CAR_RESTING_Z},
                                 Quat::FromEuler(0.0f, -kPi * 0.5f, 0.0f));
    mgr->MutableWorld().PlaceCar(0, Vec3{0.0f, -4750.0f, cfg::CAR_RESTING_Z},
                                 Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f),
                                 Vec3{0.0f, 1100.0f, 0.0f});
    mgr->MutableWorld().PlaceBall(Vec3{0.0f, -4450.0f, 130.0f},
                                  Vec3{0.0f, -1800.0f, 30.0f});
    bool got_epic_save = false;
    for (int i = 0; i < 45; ++i) {
        mgr->Step(drive_fwd);
        if (step_has_callout(PlayCalloutType::EpicSave)) {
            got_epic_save = true;
            break;
        }
    }
    RL_ASSERT(got_epic_save);
    RL_ASSERT(mgr->World().GetCar(0).saves >= 1);
    RL_ASSERT(state_has_callout(PlayCalloutType::EpicSave));

    // 2d. DEMOLITION! (supersonic car 0 slams stationary car 1 -> demos++ & Demolition)
    mgr->MutableWorld().PlaceBall(Vec3{-3000.0f, 0.0f, cfg::BALL_RADIUS}, Vec3::Zero());
    mgr->MutableWorld().PlaceCar(0, Vec3{0.0f, -220.0f, cfg::CAR_RESTING_Z},
                                 Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f),
                                 Vec3{0.0f, 2260.0f, 0.0f});
    mgr->MutableWorld().MutableCar(0).is_supersonic = true;
    mgr->MutableWorld().MutableCar(0).boost = 100.0f;
    mgr->MutableWorld().PlaceCar(1, Vec3{0.0f, 60.0f, cfg::CAR_RESTING_Z},
                                 Quat::FromEuler(0.0f, -kPi * 0.5f, 0.0f),
                                 Vec3::Zero());
    bool got_demo = false;
    for (int i = 0; i < 35; ++i) {
        mgr->Step(drive_fwd);
        if (step_has_callout(PlayCalloutType::Demolition)) {
            got_demo = true;
            break;
        }
    }
    RL_ASSERT(got_demo);
    RL_ASSERT(mgr->World().GetCar(0).demos >= 1);
    RL_ASSERT(state_has_callout(PlayCalloutType::Demolition));

    // Verify BuildScoreboardRows reflects accumulated stats on Car 0
    const PhysicsSnapshot snap_after = mgr->GetRenderSnapshot(1.0f);
    const std::vector<ScoreboardRow> rows_after = MenuHud::BuildScoreboardRows(snap_after, mgr->State());
    RL_ASSERT_EQ(rows_after.size(), static_cast<size_t>(2));
    RL_ASSERT(rows_after[0].car_id == 0);
    RL_ASSERT(rows_after[0].shots >= 1);
    RL_ASSERT(rows_after[0].saves >= 1);
    RL_ASSERT(rows_after[0].demos >= 1);

    // 2e. Scoring resets first_touch_awarded on the next KickoffCountdown
    mgr->MutableWorld().PlaceBall(Vec3{0.0f, 4980.0f, 200.0f}, Vec3{0.0f, 2400.0f, 0.0f});
    for (int i = 0; i < 40 && mgr->State().phase == MatchPhase::ActivePlay; ++i) {
        mgr->Step(CarInput{});
    }
    RL_ASSERT_EQ(mgr->State().phase, MatchPhase::GoalScored);
    mgr->RunHeadlessSteps(250);
    RL_ASSERT_EQ(mgr->State().phase, MatchPhase::ReplayPlayback);
    RL_ASSERT(mgr->SkipReplay());
    RL_ASSERT_EQ(mgr->State().phase, MatchPhase::KickoffCountdown);
    RL_ASSERT(!mgr->State().first_touch_awarded);
    RL_ASSERT_EQ(mgr->State().num_active_callouts, static_cast<uint8_t>(0));
}

RL_TEST(Game_TrainingPacksStrikerGoalieAerial) {
    // 1. Verify all 3 categories have >= 4 varied shots with distinct initial states
    for (TrainingPackCategory cat : {TrainingPackCategory::Striker,
                                     TrainingPackCategory::Goalie,
                                     TrainingPackCategory::Aerial}) {
        const char* cat_name = TrainingCategoryName(cat);
        RL_ASSERT(cat_name != nullptr && cat_name[0] != '\0');
        const uint8_t count = GetTrainingShotCount(cat);
        RL_ASSERT(count >= 4);

        for (uint8_t i = 0; i < count; ++i) {
            const TrainingShotSpec& si = GetTrainingShot(cat, i);
            RL_ASSERT(si.name != nullptr && si.name[0] != '\0');
            RL_ASSERT(si.time_limit_sec > 0.0f);
            for (uint8_t j = 0; j < i; ++j) {
                const TrainingShotSpec& sj = GetTrainingShot(cat, j);
                const bool same_car = (si.car_pos - sj.car_pos).Length() < 1.0f;
                const bool same_ball = (si.ball_pos - sj.ball_pos).Length() < 1.0f &&
                                       (si.ball_vel - sj.ball_vel).Length() < 1.0f;
                RL_ASSERT(!(same_car && same_ball));
            }
        }
    }

    auto mgr = std::make_unique<MatchManager>();

    // 2. Striker pack: single-car world, goal completion advances shot without double-counting,
    //    and PrevShot / NextShot / ResetShot / RestartPack commands work cleanly.
    {
        MatchConfig cfg{};
        cfg.mode = GameMode::TrainingPack;
        cfg.training_category = TrainingPackCategory::Striker;
        mgr->SetHumanControlled(true);
        mgr->StartMatch(cfg);

        RL_ASSERT_EQ(mgr->World().NumCars(), static_cast<uint8_t>(1));
        RL_ASSERT_EQ(mgr->State().phase, MatchPhase::ActivePlay);
        RL_ASSERT(mgr->State().training.active);
        RL_ASSERT_EQ(mgr->State().training.category, TrainingPackCategory::Striker);
        RL_ASSERT_EQ(mgr->State().training.shot_index, static_cast<uint8_t>(0));
        RL_ASSERT_EQ(mgr->State().training.shots_completed, static_cast<uint8_t>(0));
        RL_ASSERT_NEAR(mgr->World().GetCar(0).boost, cfg::CAR_BOOST_MAX, 1e-2f);

        // Score Blue goal on shot 0
        mgr->MutableWorld().PlaceBall(Vec3{0.0f, 5020.0f, 200.0f}, Vec3{0.0f, 2400.0f, 0.0f});
        for (int i = 0; i < 40 && !mgr->State().training.shot_succeeded; ++i) {
            mgr->Step(CarInput{});
        }
        RL_ASSERT(mgr->State().training.shot_succeeded);
        RL_ASSERT_EQ(mgr->State().training.shots_completed, static_cast<uint8_t>(1));
        RL_ASSERT((mgr->State().training.completed_mask & 1u) != 0u);

        // Wait through banner_timer -> auto-advances to shot 1 with no double-counting
        mgr->RunHeadlessSteps(200);
        RL_ASSERT_EQ(mgr->State().training.shot_index, static_cast<uint8_t>(1));
        RL_ASSERT_EQ(mgr->State().training.shots_completed, static_cast<uint8_t>(1));
        RL_ASSERT(!mgr->State().training.shot_succeeded);

        // Navigation & reset commands
        RL_ASSERT(mgr->ExecuteTrainingCommand(TrainingCommand::NextShot));
        RL_ASSERT_EQ(mgr->State().training.shot_index, static_cast<uint8_t>(2));
        RL_ASSERT(mgr->ExecuteTrainingCommand(TrainingCommand::PrevShot));
        RL_ASSERT_EQ(mgr->State().training.shot_index, static_cast<uint8_t>(1));

        // Drive off shot 1, then ResetShot restores shot 1 initial car/ball pos & timer
        mgr->RunHeadlessSteps(60, CarInput{1.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, true, false, false});
        RL_ASSERT(mgr->ExecuteTrainingCommand(TrainingCommand::ResetShot));
        const TrainingShotSpec& s1 = GetTrainingShot(TrainingPackCategory::Striker, 1);
        RL_ASSERT_NEAR((mgr->World().GetCar(0).pos - s1.car_pos).Length(), 0.0f, 1.0f);
        RL_ASSERT_NEAR((mgr->World().GetBall().pos - s1.ball_pos).Length(), 0.0f, 1.0f);
        RL_ASSERT_NEAR(mgr->State().training.shot_timer, s1.time_limit_sec, 1e-3f);

        RL_ASSERT(mgr->ExecuteTrainingCommand(TrainingCommand::RestartPack));
        RL_ASSERT_EQ(mgr->State().training.shot_index, static_cast<uint8_t>(0));
        RL_ASSERT_EQ(mgr->State().training.shots_completed, static_cast<uint8_t>(0));
        RL_ASSERT_EQ(mgr->State().training.completed_mask, 0u);
    }

    // 3. Goalie pack: conceding Orange goal fails & reloads same shot; saving/clearing advances shot
    {
        MatchConfig cfg{};
        cfg.mode = GameMode::TrainingPack;
        cfg.training_category = TrainingPackCategory::Goalie;
        mgr->StartMatch(cfg);

        RL_ASSERT_EQ(mgr->World().NumCars(), static_cast<uint8_t>(1));
        RL_ASSERT_EQ(mgr->State().training.category, TrainingPackCategory::Goalie);

        // Concede into Blue goal (-Y) -> shot_failed, reloads shot 0 after banner
        mgr->MutableWorld().PlaceBall(Vec3{0.0f, -5020.0f, 200.0f}, Vec3{0.0f, -2400.0f, 0.0f});
        for (int i = 0; i < 40 && !mgr->State().training.shot_failed; ++i) {
            mgr->Step(CarInput{});
        }
        RL_ASSERT(mgr->State().training.shot_failed);
        RL_ASSERT_EQ(mgr->State().training.shots_completed, static_cast<uint8_t>(0));
        mgr->RunHeadlessSteps(180);
        RL_ASSERT_EQ(mgr->State().training.shot_index, static_cast<uint8_t>(0));
        RL_ASSERT(!mgr->State().training.shot_failed);

        // Clear/save the ball away from Blue goal and hold >= 1.0s -> shot_succeeded & advances
        mgr->MutableWorld().PlaceCar(0, Vec3{0.0f, -4700.0f, cfg::CAR_RESTING_Z},
                                     Quat::FromEuler(0.0f, kPi * 0.5f, 0.0f),
                                     Vec3{0.0f, 1200.0f, 0.0f});
        mgr->MutableWorld().PlaceBall(Vec3{0.0f, -4450.0f, cfg::BALL_RADIUS},
                                      Vec3{0.0f, -400.0f, 0.0f});
        CarInput drive_fwd{};
        drive_fwd.throttle = 1.0f;
        drive_fwd.boost = true;
        for (int i = 0; i < 240 && !mgr->State().training.shot_succeeded; ++i) {
            mgr->Step(drive_fwd);
        }
        RL_ASSERT(mgr->State().training.shot_succeeded);
        RL_ASSERT_EQ(mgr->State().training.shots_completed, static_cast<uint8_t>(1));
        mgr->RunHeadlessSteps(200);
        RL_ASSERT_EQ(mgr->State().training.shot_index, static_cast<uint8_t>(1));
    }

    // 4. Aerial pack: single-car world, elevated ball launch, goal completes shot
    {
        MatchConfig cfg{};
        cfg.mode = GameMode::TrainingPack;
        cfg.training_category = TrainingPackCategory::Aerial;
        mgr->StartMatch(cfg);

        RL_ASSERT_EQ(mgr->World().NumCars(), static_cast<uint8_t>(1));
        RL_ASSERT_EQ(mgr->State().training.category, TrainingPackCategory::Aerial);
        const TrainingShotSpec& a0 = GetTrainingShot(TrainingPackCategory::Aerial, 0);
        RL_ASSERT(a0.ball_pos.z > 200.0f || a0.ball_vel.z > 500.0f);

        mgr->MutableWorld().PlaceBall(Vec3{0.0f, 5020.0f, 200.0f}, Vec3{0.0f, 2400.0f, 0.0f});
        for (int i = 0; i < 40 && !mgr->State().training.shot_succeeded; ++i) {
            mgr->Step(CarInput{});
        }
        RL_ASSERT(mgr->State().training.shot_succeeded);
        RL_ASSERT_EQ(mgr->State().training.shots_completed, static_cast<uint8_t>(1));
    }
}

RL_TEST(Game_SplitScreenMultiHumanSlotsAndZeroAlloc) {
    auto mgr = std::make_unique<MatchManager>();

    // 1. 2P Versus in 1v1: P1 Blue(0), P2 Orange(1), named P1 & P2
    {
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        cfg.num_local_players = 2;
        cfg.local_team_split = LocalTeamSplit::Versus;
        mgr->StartMatch(cfg);

        RL_ASSERT_EQ(mgr->NumLocalPlayers(), static_cast<uint8_t>(2));
        RL_ASSERT_EQ(mgr->Config().team_size, static_cast<uint8_t>(1));
        RL_ASSERT_EQ(mgr->HumanCarId(0), static_cast<uint8_t>(0));
        RL_ASSERT_EQ(mgr->HumanCarId(1), static_cast<uint8_t>(1));
        RL_ASSERT(mgr->World().GetCar(0).team == Team::Blue);
        RL_ASSERT(mgr->World().GetCar(1).team == Team::Orange);
        RL_ASSERT(mgr->World().GetCar(0).is_human && mgr->World().GetCar(1).is_human);
        RL_ASSERT(std::string(MenuHud::CarDisplayName(mgr->State(), 0)) == "P1");
        RL_ASSERT(std::string(MenuHud::CarDisplayName(mgr->State(), 1)) == "P2");
    }

    // 2. 2P Co-op in 1v1 auto-bumps to 2v2: P1 Blue(0), P2 Blue(1), bots Orange(2,3)
    {
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        cfg.num_local_players = 2;
        cfg.local_team_split = LocalTeamSplit::Coop;
        mgr->StartMatch(cfg);

        RL_ASSERT_EQ(mgr->Config().team_size, static_cast<uint8_t>(2));
        RL_ASSERT(mgr->World().GetCar(mgr->HumanCarId(0)).team == Team::Blue);
        RL_ASSERT(mgr->World().GetCar(mgr->HumanCarId(1)).team == Team::Blue);
        RL_ASSERT(!mgr->World().GetCar(2).is_human);
        RL_ASSERT(!mgr->World().GetCar(3).is_human);
    }

    // 3. 4P Versus in 3v3: P1,P3 Blue; P2,P4 Orange; independent inputs + 0 heap allocs in hot loop
    {
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 3;
        cfg.num_local_players = 4;
        cfg.local_team_split = LocalTeamSplit::Versus;
        mgr->StartMatch(cfg);

        RL_ASSERT_EQ(mgr->NumLocalPlayers(), static_cast<uint8_t>(4));
        RL_ASSERT_EQ(mgr->World().NumCars(), static_cast<uint8_t>(6));
        RL_ASSERT(mgr->World().GetCar(mgr->HumanCarId(0)).team == Team::Blue);
        RL_ASSERT(mgr->World().GetCar(mgr->HumanCarId(1)).team == Team::Orange);
        RL_ASSERT(mgr->World().GetCar(mgr->HumanCarId(2)).team == Team::Blue);
        RL_ASSERT(mgr->World().GetCar(mgr->HumanCarId(3)).team == Team::Orange);

        AdvancePastCountdown(*mgr);

        std::array<CarInput, cfg::MAX_LOCAL_PLAYERS> inputs{};
        inputs[0].throttle = 1.0f;
        inputs[0].boost = true;
        inputs[1].throttle = -1.0f;
        inputs[2].jump = true;
        inputs[3].throttle = 1.0f;

        const Vec3 p0_before = mgr->World().GetCar(mgr->HumanCarId(0)).pos;
        const Vec3 p1_before = mgr->World().GetCar(mgr->HumanCarId(1)).pos;

        {
            rl::test::ResetAllocCount();
            rl::test::SetAllocCounting(true);
            for (int i = 0; i < 60; ++i) {
                mgr->StepMulti(inputs);
            }
            rl::test::SetAllocCounting(false);
            RL_ASSERT_EQ(rl::test::GetAllocCount(), static_cast<size_t>(0));
        }

        const CarState& c0 = mgr->World().GetCar(mgr->HumanCarId(0));
        const CarState& c1 = mgr->World().GetCar(mgr->HumanCarId(1));
        const CarState& c2 = mgr->World().GetCar(mgr->HumanCarId(2));
        // P1 drove forward (+Y), P2 reversed (+Y since Orange faces -Y), P3 jumped off ground
        RL_ASSERT(c0.pos.y > p0_before.y + 100.0f);
        RL_ASSERT(c1.pos.y > p1_before.y + 50.0f);
        RL_ASSERT(c2.pos.z > cfg::CAR_RESTING_Z + 10.0f || c2.has_jumped);
    }
}

RL_TEST(Game_SeasonLeagueStandingsFixturesAndPersistence) {
    // 1. Create a 6-team, 2v2, 2P Co-op Season -> 5 rounds, 15 total fixtures
    SeasonState s = SeasonManager::CreateSeason(
        6, 1 /*auto-bumped to 2 for 2P co-op*/, 2, BotDifficulty::Diamond, ArenaTheme::NeoTokyo, 4242u);
    RL_ASSERT(s.active && !s.completed);
    RL_ASSERT_EQ(s.num_teams, static_cast<uint8_t>(6));
    RL_ASSERT_EQ(s.team_size, static_cast<uint8_t>(2));
    RL_ASSERT_EQ(s.local_players, static_cast<uint8_t>(2));
    RL_ASSERT_EQ(s.total_rounds, static_cast<uint8_t>(5));
    RL_ASSERT_EQ(s.num_fixtures, static_cast<uint8_t>(15));

    // Verify player club plays every other team exactly once across the 5 rounds
    std::array<int, 6> opp_seen{};
    for (uint8_t r = 0; r < s.total_rounds; ++r) {
        const SeasonFixture* fx = SeasonManager::NextPlayerFixture(s);
        RL_ASSERT(fx != nullptr);
        RL_ASSERT_EQ(fx->round, r);
        const uint8_t opp = (fx->home_team == 0u) ? fx->away_team : fx->home_team;
        RL_ASSERT(opp >= 1u && opp < 6u);
        ++opp_seen[opp];

        // Player wins every match 3-1
        RL_ASSERT(SeasonManager::RecordPlayerMatchResult(s, 3, 1));
    }
    for (uint8_t i = 1; i < 6; ++i) {
        RL_ASSERT_EQ(opp_seen[i], 1);
    }

    RL_ASSERT(s.completed);
    RL_ASSERT(SeasonManager::NextPlayerFixture(s) == nullptr);
    RL_ASSERT_EQ(s.teams[0].wins, 5);
    RL_ASSERT_EQ(s.teams[0].losses, 0);
    RL_ASSERT_EQ(s.teams[0].goals_for, 15);
    RL_ASSERT_EQ(s.teams[0].goals_against, 5);
    RL_ASSERT_EQ(s.teams[0].points, 15);
    RL_ASSERT_EQ(SeasonManager::PlayerRank(s), static_cast<uint8_t>(1));

    // 2. Round-trip persistence (Serialize / Deserialize)
    const std::string serialized = SeasonManager::Serialize(s);
    SeasonState loaded{};
    RL_ASSERT(SeasonManager::Deserialize(serialized, loaded));
    RL_ASSERT_EQ(loaded.active, s.active);
    RL_ASSERT_EQ(loaded.completed, s.completed);
    RL_ASSERT_EQ(loaded.num_teams, s.num_teams);
    RL_ASSERT_EQ(loaded.team_size, s.team_size);
    RL_ASSERT_EQ(loaded.local_players, s.local_players);
    RL_ASSERT(loaded.difficulty == s.difficulty);
    RL_ASSERT(loaded.arena_theme == s.arena_theme);
    RL_ASSERT_EQ(loaded.teams[0].points, 15);
    RL_ASSERT_EQ(loaded.teams[0].wins, 5);
    RL_ASSERT_EQ(SeasonManager::PlayerRank(loaded), static_cast<uint8_t>(1));
}

RL_TEST(Game_SplitScreenPerPlayerLoadoutsAppliedAndZeroAlloc) {
    auto mgr = std::make_unique<MatchManager>();
    std::array<CarLoadout, cfg::MAX_LOCAL_PLAYERS> loadouts{};
    loadouts[0].body = CarBodyId::Octane;
    loadouts[0].blue_primary_idx = 2;
    loadouts[0].wheels = WheelStyle::GoldAlloy;
    loadouts[0].boost = BoostStyle::Emerald;

    loadouts[1].body = CarBodyId::Dominus;
    loadouts[1].orange_primary_idx = 5;
    loadouts[1].wheels = WheelStyle::NeonRing;
    loadouts[1].boost = BoostStyle::PlasmaBlue;

    loadouts[2].body = CarBodyId::Breakout;
    loadouts[2].blue_primary_idx = 7;
    loadouts[2].wheels = WheelStyle::CyberBlade;

    loadouts[3].body = CarBodyId::Plank;
    loadouts[3].orange_primary_idx = 3;
    loadouts[3].wheels = WheelStyle::CrimsonRim;

    mgr->SetHumanControlled(true);
    mgr->SetHumanLoadouts(loadouts);

    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 2;
    cfg.num_local_players = 4;
    cfg.local_team_split = LocalTeamSplit::Versus;
    mgr->StartMatch(cfg);

    for (uint8_t p = 0; p < 4u; ++p) {
        const uint8_t cid = mgr->HumanCarId(p);
        RL_ASSERT(mgr->State().car_loadouts[cid] == loadouts[p]);
        RL_ASSERT(mgr->World().GetCar(cid).body == loadouts[p].body);
    }

    AdvancePastCountdown(*mgr);
    std::array<CarInput, cfg::MAX_LOCAL_PLAYERS> inputs{};
    inputs[0].throttle = 1.0f;
    inputs[1].throttle = 1.0f;

    rl::test::ResetAllocCount();
    rl::test::SetAllocCounting(true);
    for (int i = 0; i < 60; ++i) {
        mgr->StepMulti(inputs);
    }
    rl::test::SetAllocCounting(false);
    RL_ASSERT_EQ(rl::test::GetAllocCount(), static_cast<size_t>(0));
}

RL_TEST(Game_SpectatorModeBotVsBotAndDirectorCam) {
    auto mgr = std::make_unique<MatchManager>();
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 2;
    cfg.bot_difficulty = BotDifficulty::SSL;
    cfg.separate_orange_difficulty = true;
    cfg.orange_bot_difficulty = BotDifficulty::Diamond;
    cfg.spectator_mode = true;
    cfg.random_seed = 777u;

    mgr->StartMatch(cfg);
    RL_ASSERT(!mgr->IsHumanControlled());
    RL_ASSERT_EQ(mgr->World().NumCars(), static_cast<uint8_t>(4));
    for (uint8_t i = 0; i < 4u; ++i) {
        RL_ASSERT(!mgr->World().GetCar(i).is_human);
    }

    AdvancePastCountdown(*mgr);
    mgr->RunHeadlessSteps(180);

    // Cars must move autonomously under AI control with zero human input
    float total_disp = 0.0f;
    for (uint8_t i = 0; i < 4u; ++i) {
        total_disp += mgr->World().GetCar(i).vel.Length();
    }
    RL_ASSERT(total_disp > 500.0f);
}

RL_TEST(Game_ZeroSecondBeachBallGroundAndZeroSecondGoal) {
    // 1. Beach Ball at 0:00: stays active in air, ends/enters OT when touching ground at EffectiveBallRadius
    {
        auto mm = std::make_unique<MatchManager>();
        MatchConfig cfg{};
        cfg.mode = GameMode::BeachBall;
        cfg.team_size = 1;
        cfg.bot_difficulty = BotDifficulty::Bronze;
        cfg.match_duration_sec = 0.5f;
        mm->StartMatch(cfg);
        AdvancePastCountdown(*mm);

        const float beach_r = EffectiveBallRadius(mm->World().GetBall());
        RL_ASSERT(beach_r > cfg::BALL_RADIUS + 20.0f);

        // Keep ball airborne past 0:00 -> must stay in ActivePlay
        mm->MutableWorld().PlaceBall(Vec3{0.0f, 0.0f, 900.0f}, Vec3{0.0f, 0.0f, 50.0f});
        mm->RunHeadlessSteps(70);
        RL_ASSERT_NEAR(mm->State().time_remaining, 0.0f, 1e-4f);
        RL_ASSERT_EQ(mm->State().phase, MatchPhase::ActivePlay);

        // Drop Beach Ball onto floor (z == beach_r) -> tied 0-0 triggers OvertimeCountdown
        mm->MutableWorld().PlaceBall(Vec3{0.0f, 0.0f, beach_r + 1.0f}, Vec3{0.0f, 0.0f, -20.0f});
        mm->Step(CarInput{});
        RL_ASSERT_EQ(mm->State().phase, MatchPhase::OvertimeCountdown);
        RL_ASSERT(mm->State().is_overtime);
    }

    // 2. Zero-second goal breaking a tie (0-0 -> 1-0 at 0:00) -> Replay -> MatchOver (NO extra kickoff!)
    {
        auto mm = std::make_unique<MatchManager>();
        MatchConfig cfg{};
        cfg.mode = GameMode::BeachBall;
        cfg.team_size = 1;
        cfg.bot_difficulty = BotDifficulty::Bronze;
        cfg.match_duration_sec = 0.5f;
        mm->StartMatch(cfg);
        AdvancePastCountdown(*mm);

        mm->MutableWorld().PlaceBall(Vec3{0.0f, 0.0f, 900.0f}, Vec3{0.0f, 0.0f, 50.0f});
        mm->RunHeadlessSteps(70);
        RL_ASSERT_NEAR(mm->State().time_remaining, 0.0f, 1e-4f);
        RL_ASSERT_EQ(mm->State().phase, MatchPhase::ActivePlay);

        // Score buzzer-beater into Orange goal (+Y) at 0:00
        mm->MutableWorld().PlaceBall(Vec3{0.0f, 4950.0f, 300.0f}, Vec3{0.0f, 2400.0f, 0.0f});
        bool scored = false;
        for (int i = 0; i < 60; ++i) {
            mm->Step(CarInput{});
            if (mm->State().phase == MatchPhase::GoalScored) {
                scored = true;
                break;
            }
        }
        RL_ASSERT(scored);
        RL_ASSERT_EQ(mm->State().blue_score, 1);

        // Celebration -> ReplayPlayback -> MatchOver when replay finishes
        mm->RunHeadlessSteps(250);
        RL_ASSERT_EQ(mm->State().phase, MatchPhase::ReplayPlayback);
        bool ended = false;
        for (int i = 0; i < 1200; ++i) {
            mm->Step(CarInput{});
            if (mm->State().phase == MatchPhase::MatchOver) {
                ended = true;
                break;
            }
        }
        RL_ASSERT(ended);
        RL_ASSERT(!mm->State().is_overtime);
    }

    // 3. Zero-second goal tying the game (0-1 -> 1-1 at 0:00) -> SkipReplay -> OvertimeCountdown!
    {
        auto mm = std::make_unique<MatchManager>();
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        cfg.bot_difficulty = BotDifficulty::Bronze;
        cfg.match_duration_sec = 0.5f;
        mm->StartMatch(cfg);
        AdvancePastCountdown(*mm);

        // Orange scores first during regulation
        mm->MutableWorld().PlaceBall(Vec3{0.0f, -4950.0f, 200.0f}, Vec3{0.0f, -2400.0f, 0.0f});
        for (int i = 0; i < 60 && mm->State().phase != MatchPhase::GoalScored; ++i) {
            mm->Step(CarInput{});
        }
        RL_ASSERT_EQ(mm->State().orange_score, 1);
        mm->RunHeadlessSteps(250);
        RL_ASSERT_EQ(mm->State().phase, MatchPhase::ReplayPlayback);
        RL_ASSERT(mm->SkipReplay());
        AdvancePastCountdown(*mm);

        // Keep ball airborne past 0:00, then Blue scores tying goal at 0:00
        mm->MutableWorld().PlaceBall(Vec3{0.0f, 0.0f, 900.0f}, Vec3{0.0f, 0.0f, 50.0f});
        mm->RunHeadlessSteps(80);
        RL_ASSERT_NEAR(mm->State().time_remaining, 0.0f, 1e-4f);
        RL_ASSERT_EQ(mm->State().phase, MatchPhase::ActivePlay);

        mm->MutableWorld().PlaceBall(Vec3{0.0f, 4950.0f, 200.0f}, Vec3{0.0f, 2400.0f, 0.0f});
        for (int i = 0; i < 60 && mm->State().phase != MatchPhase::GoalScored; ++i) {
            mm->Step(CarInput{});
        }
        RL_ASSERT_EQ(mm->State().blue_score, 1);
        RL_ASSERT_EQ(mm->State().orange_score, 1);

        mm->RunHeadlessSteps(250);
        RL_ASSERT_EQ(mm->State().phase, MatchPhase::ReplayPlayback);
        RL_ASSERT(mm->SkipReplay());
        RL_ASSERT_EQ(mm->State().phase, MatchPhase::OvertimeCountdown);
        RL_ASSERT(mm->State().is_overtime);
    }
}
