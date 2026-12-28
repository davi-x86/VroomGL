#include "ai/ball_predictor.hpp"
#include "ai/bot_controller.hpp"
#include "ai/difficulty_profile.hpp"
#include "ai/mechanics.hpp"
#include "ai/pid_controllers.hpp"
#include "ai/tactics.hpp"
#include "bridge/rl_nn_policy.hpp"
#include "core/constants.hpp"
#include "core/types.hpp"
#include "game/match_manager.hpp"
#include "physics/ball_physics.hpp"
#include "physics/physics_world.hpp"
#include "test_harness.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {

using namespace rl;

bool IsFiniteAndBounded(const CarInput& in) {
    return std::isfinite(in.throttle) && std::fabs(in.throttle) <= 1.0001f &&
           std::isfinite(in.steer) && std::fabs(in.steer) <= 1.0001f &&
           std::isfinite(in.pitch) && std::fabs(in.pitch) <= 1.0001f &&
           std::isfinite(in.yaw) && std::fabs(in.yaw) <= 1.0001f &&
           std::isfinite(in.roll) && std::fabs(in.roll) <= 1.0001f;
}

} // namespace

RL_TEST(AI_BallPredictorMatchesPhysicsRollout) {
    PhysicsWorld world;
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 1;
    world.Reset(cfg);

    // Move cars far out of the way so only ball-arena physics acts
    world.PlaceCar(0, Vec3{3000.0f, -4000.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
    world.PlaceCar(1, Vec3{-3000.0f, 4000.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
    world.PlaceBall(Vec3{500.0f, -1200.0f, 450.0f}, Vec3{1800.0f, 2200.0f, 950.0f}, Vec3{1.0f, -2.0f, 0.5f});

    HeatseekerState hs{};
    hs.active = false;

    BallPredictor predictor;
    predictor.Invalidate();
    predictor.Update(world, hs, 240);
    const BallPrediction& pred = predictor.GetPrediction();
    RL_ASSERT_EQ(pred.count, 240);

    for (int i = 0; i < 240; ++i) {
        world.Step(cfg::DT);
        const Vec3 actual_pos = world.GetBall().pos;
        const Vec3 pred_pos = pred.points[static_cast<size_t>(i)].pos;
        RL_ASSERT_NEAR(Vec3::Distance(actual_pos, pred_pos), 0.0f, 1.5f);
    }
}

RL_TEST(AI_BallPredictorHeatseekerCurveAndInvalidate) {
    PhysicsWorld world;
    MatchConfig cfg{};
    cfg.mode = GameMode::Heatseeker;
    cfg.team_size = 1;
    world.Reset(cfg);

    world.PlaceCar(0, Vec3{3000.0f, -4000.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
    world.PlaceCar(1, Vec3{-3000.0f, 4000.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
    world.PlaceBall(Vec3{-1600.0f, -1500.0f, 400.0f}, Vec3{-1200.0f, 1600.0f, 300.0f});
    world.MutableBall().has_been_touched = true;

    HeatseekerState hs{};
    hs.active = true;
    hs.target_team = Team::Orange;
    hs.touch_count = 1;
    hs.current_target_speed = 2400.0f;

    BallPredictor predictor;
    predictor.Update(world, hs, 180);
    const BallPrediction first_pred = predictor.GetPrediction();
    RL_ASSERT_EQ(first_pred.count, 180);
    // Heatseeker should curve ball back toward X=0 / Orange goal (+Y)
    RL_ASSERT(first_pred.points[179].pos.y > 500.0f);
    RL_ASSERT(std::fabs(first_pred.points[179].pos.x) < 1600.0f);

    // Move ball at tick 0 and verify Invalidate forces recompute
    world.PlaceBall(Vec3{1400.0f, -1000.0f, 500.0f}, Vec3{900.0f, 1800.0f, 100.0f});
    predictor.Invalidate();
    predictor.Update(world, hs, 180);
    RL_ASSERT(predictor.GetPrediction().points[0].pos.x > 1000.0f);
}

RL_TEST(AI_AllDifficultyTiersBoundedAndReset) {
    PhysicsWorld world;
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 1;
    world.Reset(cfg);
    world.PlaceBall(Vec3{400.0f, 800.0f, 350.0f}, Vec3{300.0f, -400.0f, 200.0f});

    MatchState match{};
    match.phase = MatchPhase::ActivePlay;

    BallPredictor predictor;
    predictor.Update(world, match.heatseeker);

    for (int d = 0; d < 8; ++d) {
        BotController bot;
        const auto diff = static_cast<BotDifficulty>(d);
        for (int t = 0; t < 30; ++t) {
            match.tick_count = static_cast<uint32_t>(t);
            const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), diff);
            RL_ASSERT(IsFiniteAndBounded(in));
        }
        bot.Reset();
        const CarInput after_reset = bot.ComputeInput(0, world, match, predictor.GetPrediction(), diff);
        RL_ASSERT(IsFiniteAndBounded(after_reset));
    }
}

RL_TEST(AI_SpeedflipKickoffAndFastAerialMechanics) {
    // 1. Speedflip kickoff acceleration check
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);

        // Diagonal kickoff position facing center
        const Vec3 start_pos{-2048.0f, -2560.0f, cfg::CAR_RESTING_Z};
        const Vec3 dir = (Vec3{0.0f, 0.0f, cfg::CAR_RESTING_Z} - start_pos).Normalized();
        const float yaw = std::atan2(dir.y, dir.x);
        world.PlaceCar(0, start_pos, Quat::FromEuler(0.0f, yaw, 0.0f));
        world.MutableCar(0).boost = 33.3f;
        world.PlaceCar(1, Vec3{2048.0f, 2560.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, yaw + 3.14159f, 0.0f));
        world.PlaceBall(Vec3{0.0f, 0.0f, cfg::BALL_RADIUS});

        MatchState match{};
        match.phase = MatchPhase::ActivePlay;
        BallPredictor predictor;
        BotController bot;

        float peak_speed = 0.0f;
        for (int t = 0; t < 180; ++t) {
            match.tick_count = world.TickCount();
            predictor.Update(world, match.heatseeker);
            const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), BotDifficulty::SSL);
            world.SetCarInput(0, in);
            world.Step(cfg::DT);
            peak_speed = std::max(peak_speed, world.GetCar(0).vel.Length());
        }
        RL_ASSERT(peak_speed > 1750.0f);
    }

    // 2. Fast Aerial climbs cleanly toward elevated ball
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);

        world.PlaceCar(0, Vec3{0.0f, -950.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, 1.570796f, 0.0f),
                       Vec3{0.0f, 650.0f, 0.0f});
        world.MutableCar(0).boost = 100.0f;
        world.PlaceCar(1, Vec3{3000.0f, 4000.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, 0.0f, 920.0f}, Vec3{0.0f, 0.0f, 260.0f});

        MatchState match{};
        match.phase = MatchPhase::ActivePlay;
        BallPredictor predictor;
        BotController bot;

        float max_z = 0.0f;
        for (int t = 0; t < 150; ++t) {
            match.tick_count = world.TickCount();
            predictor.Update(world, match.heatseeker);
            const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), BotDifficulty::SSL);
            world.SetCarInput(0, in);
            world.Step(cfg::DT);
            max_z = std::max(max_z, world.GetCar(0).pos.z);
        }
        RL_ASSERT(max_z > 420.0f);
    }
}

RL_TEST(AI_HalfFlipRecoveryAndRoles) {
    PhysicsWorld world;
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 3;
    world.Reset(cfg);

    // Car 0 facing -Y (away from ball at +Y)
    world.PlaceCar(0, Vec3{0.0f, -1000.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, -1.570796f, 0.0f));
    world.PlaceCar(1, Vec3{-1200.0f, -2400.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, 1.570796f, 0.0f));
    world.PlaceCar(2, Vec3{1400.0f, -4200.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, 1.570796f, 0.0f));
    world.PlaceBall(Vec3{0.0f, 1200.0f, cfg::BALL_RADIUS});

    MatchState match{};
    match.phase = MatchPhase::ActivePlay;
    BallPredictor predictor;
    predictor.Update(world, match.heatseeker);

    const TacticalRole r0 = AssignTeamRole(0, world, match, predictor.GetPrediction());
    const TacticalRole r1 = AssignTeamRole(1, world, match, predictor.GetPrediction());
    const TacticalRole r2 = AssignTeamRole(2, world, match, predictor.GetPrediction());
    RL_ASSERT_EQ(r0, TacticalRole::OnBallAttacker);
    RL_ASSERT_EQ(r1, TacticalRole::SecondManSupport);
    RL_ASSERT_EQ(r2, TacticalRole::BackpostDefender);

    // Run half-flip recovery on Car 0
    BotController bot;
    for (int t = 0; t < 120; ++t) {
        match.tick_count = world.TickCount();
        predictor.Update(world, match.heatseeker);
        const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), BotDifficulty::SSL);
        world.SetCarInput(0, in);
        world.Step(cfg::DT);
    }
    // After 1s, Car 0 should have turned toward +Y (forward.y > 0.3)
    RL_ASSERT(world.GetCar(0).orient.ToMat3().Forward().y > 0.3f);
}

RL_TEST(AI_RumbleContextualItemsAndHeatseekerDefense) {
    PhysicsWorld world;
    MatchConfig cfg{};
    cfg.mode = GameMode::Rumble;
    cfg.team_size = 1;
    world.Reset(cfg);

    // Blue car in front of own goal, incoming fast shot toward Blue goal (-Y)
    world.PlaceCar(0, Vec3{0.0f, -4400.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, 1.570796f, 0.0f));
    world.PlaceBall(Vec3{50.0f, -3600.0f, 220.0f}, Vec3{0.0f, -1500.0f, 0.0f});

    MatchState match{};
    match.phase = MatchPhase::ActivePlay;
    match.rumble.slots[0].held_item = RumbleItem::Freeze;

    RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match));

    // Spikes should trigger when right next to ball
    match.rumble.slots[0].held_item = RumbleItem::Spikes;
    world.PlaceBall(Vec3{0.0f, -4220.0f, 120.0f}, Vec3{0.0f, 0.0f, 0.0f});
    RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match));

    // Heatseeker role assigns HeatseekerSave when curving toward own team
    match.rumble.slots[0].held_item = RumbleItem::None;
    match.heatseeker.active = true;
    match.heatseeker.target_team = Team::Blue;
    match.heatseeker.current_target_speed = 2600.0f;
    world.MutableBall().has_been_touched = true;

    BallPredictor predictor;
    predictor.Update(world, match.heatseeker);
    RL_ASSERT_EQ(AssignTeamRole(0, world, match, predictor.GetPrediction()), TacticalRole::HeatseekerSave);
}

RL_TEST(AI_WaveDashDribbleAndBoostPadPathing) {
    PhysicsWorld world;
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 1;
    world.Reset(cfg);

    // Wave dash trigger when descending close to ground with flip available
    world.PlaceCar(0, Vec3{0.0f, 0.0f, 52.0f}, Quat::Identity(), Vec3{900.0f, 0.0f, -150.0f});
    world.MutableCar(0).on_ground = false;
    world.MutableCar(0).has_flipped = false;
    MechanicState mech;
    RL_ASSERT(TryStartWaveDash(mech, world.GetCar(0), Vec3{2000.0f, 0.0f, cfg::CAR_RESTING_Z}));

    // Dribble check when ball rests near car roof
    world.PlaceCar(0, Vec3{0.0f, -500.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, 1.570796f, 0.0f),
                   Vec3{0.0f, 700.0f, 0.0f});
    world.PlaceBall(Vec3{10.0f, -480.0f, 145.0f}, Vec3{0.0f, 710.0f, 0.0f});
    RL_ASSERT(CanDribbleBall(world.GetCar(0), world.GetBall()));

    CarInput dribble_in{};
    ComputeDribbleInput(world.GetCar(0), world.GetBall(), GetGoalPos(Team::Orange),
                        GetDifficultyProfile(BotDifficulty::SSL), dribble_in);
    RL_ASSERT(IsFiniteAndBounded(dribble_in));

    // Boost pad pathing picks an active pad along route when low on boost
    world.PlaceCar(0, Vec3{0.0f, -2000.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, 1.570796f, 0.0f));
    world.MutableCar(0).boost = 10.0f;
    Vec3 pad_pos{};
    const bool found_pad = SelectBoostPadAlongRoute(
        world.GetCar(0), Vec3{0.0f, 2000.0f, cfg::CAR_RESTING_Z},
        TacticalRole::SecondManSupport, world,
        GetDifficultyProfile(BotDifficulty::SSL), pad_pos);
    RL_ASSERT(found_pad);
}

RL_TEST(AI_HeadlessSSLBeatsBronzeAndGold) {
    // Run 5 seeds (10..14) of 90s headless Soccar matches (+ golden-goal OT if tied)
    // in 1v1, 2v2, and 3v3 for SSL vs Bronze and SSL vs Gold.
    auto run_match = [](uint8_t team_size, BotDifficulty orange_diff, uint32_t seed,
                        int32_t& out_blue, int32_t& out_orange) {
        MatchManager mgr;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = team_size;
        cfg.bot_difficulty = BotDifficulty::SSL;
        cfg.random_seed = seed;
        cfg.match_duration_sec = 90.0f;

        mgr.StartMatch(cfg);
        mgr.SetHumanControlled(false);
        const uint8_t total_cars = static_cast<uint8_t>(team_size * 2);
        for (uint8_t i = 0; i < total_cars; ++i) {
            mgr.SetCarDifficulty(i, (i < team_size) ? BotDifficulty::SSL : orange_diff);
        }

        // Simulate 90 seconds @ 120 Hz (10800 steps) + OT until golden goal (up to 120s)
        mgr.RunHeadlessSteps(10800);
        int extra_chunks = 0;
        while (mgr.State().blue_score == mgr.State().orange_score && extra_chunks < 24) {
            mgr.RunHeadlessSteps(600);
            ++extra_chunks;
        }
        const MatchState& st = mgr.State();
        out_blue = st.blue_score;
        out_orange = st.orange_score;
    };

    for (uint8_t team_size : {uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
        for (BotDifficulty opp_diff : {BotDifficulty::Bronze, BotDifficulty::Gold}) {
            int wins = 0;
            int32_t total_ssl_goals = 0;
            int32_t total_opp_goals = 0;
            for (uint32_t seed = 10u; seed <= 14u; ++seed) {
                int32_t b = 0;
                int32_t o = 0;
                run_match(team_size, opp_diff, seed, b, o);
                if (b > o) {
                    ++wins;
                }
                total_ssl_goals += b;
                total_opp_goals += o;
            }
            RL_ASSERT(wins >= 4);
            RL_ASSERT(total_ssl_goals > total_opp_goals);
        }
    }
}

RL_TEST(AI_ZeroAllocation3v3HotLoop) {
#if RL_HAS_ALLOC_COUNTER
    const std::array<GameMode, 4> modes = {
        GameMode::Soccar,
        GameMode::Heatseeker,
        GameMode::Rumble,
        GameMode::BeachBall
    };
    const std::array<BotDifficulty, 2> diffs = {
        BotDifficulty::SSL,
        BotDifficulty::Bronze
    };

    for (GameMode mode : modes) {
        for (BotDifficulty diff : diffs) {
            auto mgr = std::make_unique<MatchManager>();
            MatchConfig cfg{};
            cfg.mode = mode;
            cfg.team_size = 3;
            cfg.bot_difficulty = diff;
            cfg.random_seed = 77u;
            cfg.match_duration_sec = 300.0f;

            mgr->StartMatch(cfg);
            mgr->SetHumanControlled(false);

            // Warmup past kickoff countdown (and past 10s Rumble recharge so items fire)
            const int warmup_ticks = (mode == GameMode::Rumble) ? 1620 : 420;
            mgr->RunHeadlessSteps(warmup_ticks);

            rl::test::ResetAllocCount();
            rl::test::SetAllocCounting(true);
            for (int tick = 0; tick < 1000; ++tick) {
                mgr->Step(CarInput{});
            }
            rl::test::SetAllocCounting(false);
            RL_ASSERT_EQ(rl::test::GetAllocCount(), static_cast<size_t>(0));
        }
    }
#else
    RL_ASSERT(true);
#endif
}

RL_TEST(AI_TierLadderAndSSLVsSilver) {
    // 1. Headless Soccar SSL vs Silver (1v1 & 2v2, 3 seeds x 90s + OT)
    auto run_soccar_match = [](uint8_t team_size, BotDifficulty blue_diff,
                               BotDifficulty orange_diff, uint32_t seed,
                               float duration_sec, int32_t& out_blue,
                               int32_t& out_orange, int32_t& out_blue_own_goals) {
        auto mgr = std::make_unique<MatchManager>();
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = team_size;
        cfg.bot_difficulty = blue_diff;
        cfg.random_seed = seed;
        cfg.match_duration_sec = duration_sec;

        mgr->StartMatch(cfg);
        mgr->SetHumanControlled(false);
        const uint8_t total_cars = static_cast<uint8_t>(team_size * 2);
        for (uint8_t i = 0; i < total_cars; ++i) {
            mgr->SetCarDifficulty(i, (i < team_size) ? blue_diff : orange_diff);
        }

        out_blue_own_goals = 0;
        auto step_and_track_own_goal = [&]() {
            const MatchPhase prev_phase = mgr->State().phase;
            mgr->Step(CarInput{});
            const StepEvents& ev = mgr->LastStepEvents();
            if (prev_phase == MatchPhase::ActivePlay &&
                ev.goal_scored &&
                ev.scoring_team == Team::Orange &&
                mgr->World().GetBall().last_touch_team == Team::Blue) {
                ++out_blue_own_goals;
            }
        };

        const int32_t reg_steps = static_cast<int32_t>(duration_sec * static_cast<float>(cfg::TICK_RATE));
        for (int32_t s = 0; s < reg_steps; ++s) {
            step_and_track_own_goal();
        }
        int extra_chunks = 0;
        while (mgr->State().blue_score == mgr->State().orange_score && extra_chunks < 24) {
            for (int32_t s = 0; s < 600; ++s) {
                step_and_track_own_goal();
            }
            ++extra_chunks;
        }
        out_blue = mgr->State().blue_score;
        out_orange = mgr->State().orange_score;
    };

    for (uint8_t team_size : {uint8_t{1}, uint8_t{2}}) {
        int wins = 0;
        int32_t total_ssl_goals = 0;
        int32_t total_opp_goals = 0;
        int32_t total_ssl_own_goals = 0;
        for (uint32_t seed = 101u; seed <= 103u; ++seed) {
            int32_t b = 0;
            int32_t o = 0;
            int32_t og = 0;
            run_soccar_match(team_size, BotDifficulty::SSL, BotDifficulty::Silver,
                             seed, 90.0f, b, o, og);
            if (b > o) {
                ++wins;
            }
            total_ssl_goals += b;
            total_opp_goals += o;
            total_ssl_own_goals += og;
        }
        RL_ASSERT_EQ(wins, 3);
        RL_ASSERT(total_ssl_goals > 0);
        RL_ASSERT(total_ssl_goals >= 3 * total_opp_goals);
        RL_ASSERT_EQ(total_ssl_own_goals, 0);
    }

    // 2. Strict monotonicity across all 8 tiers in kDifficultyProfiles
    for (int i = 1; i < 8; ++i) {
        const DifficultyProfile& prev = GetDifficultyProfile(static_cast<BotDifficulty>(i - 1));
        const DifficultyProfile& curr = GetDifficultyProfile(static_cast<BotDifficulty>(i));
        RL_ASSERT_EQ(static_cast<int>(prev.tier), i - 1);
        RL_ASSERT_EQ(static_cast<int>(curr.tier), i);
        RL_ASSERT(prev.reaction_delay_ticks > curr.reaction_delay_ticks);
        RL_ASSERT(prev.aim_noise_rad > curr.aim_noise_rad);
        RL_ASSERT(prev.prediction_horizon_steps < curr.prediction_horizon_steps);
        RL_ASSERT(prev.max_bounce_reads <= curr.max_bounce_reads);
        RL_ASSERT(prev.rollout_candidates < curr.rollout_candidates);
        RL_ASSERT(prev.max_aerial_height < curr.max_aerial_height);
        RL_ASSERT(prev.max_speed_fraction <= curr.max_speed_fraction);
        RL_ASSERT(prev.min_boost_for_aerial > curr.min_boost_for_aerial);
        RL_ASSERT(prev.rotation_discipline < curr.rotation_discipline);
        RL_ASSERT(prev.boost_greed > curr.boost_greed);
        RL_ASSERT(prev.boost_conservation < curr.boost_conservation);
        RL_ASSERT(prev.challenge_aggression < curr.challenge_aggression);
        RL_ASSERT(prev.recovery_skill < curr.recovery_skill);
        RL_ASSERT(prev.rumble_item_iq < curr.rumble_item_iq);
        RL_ASSERT(prev.beach_spin_read < curr.beach_spin_read);

        RL_ASSERT(!prev.allow_powerslide || curr.allow_powerslide);
        RL_ASSERT(!prev.allow_flip || curr.allow_flip);
        RL_ASSERT(!prev.allow_aerial || curr.allow_aerial);
        RL_ASSERT(!prev.allow_fast_aerial || curr.allow_fast_aerial);
        RL_ASSERT(!prev.allow_speedflip || curr.allow_speedflip);
        RL_ASSERT(!prev.allow_wavedash || curr.allow_wavedash);
        RL_ASSERT(!prev.allow_halfflip || curr.allow_halfflip);
        RL_ASSERT(!prev.allow_dribble_flick || curr.allow_dribble_flick);
        RL_ASSERT(!prev.allow_redirects || curr.allow_redirects);
        RL_ASSERT(!prev.allow_demo_plays || curr.allow_demo_plays);
        RL_ASSERT(!prev.allow_powershot || curr.allow_powershot);
        RL_ASSERT(!prev.allow_double_tap || curr.allow_double_tap);
        RL_ASSERT(!prev.allow_flip_reset || curr.allow_flip_reset);
        RL_ASSERT(!prev.allow_wall_play || curr.allow_wall_play);
        RL_ASSERT(!prev.allow_curve_strike || curr.allow_curve_strike);
    }

    // 3. Ladder head-to-head progression (Gold > Bronze, Diamond > Gold, SSL > Diamond)
    struct LadderRung {
        BotDifficulty high;
        BotDifficulty low;
    };
    const std::array<LadderRung, 3> rungs = {{
        {BotDifficulty::Gold, BotDifficulty::Bronze},
        {BotDifficulty::Diamond, BotDifficulty::Gold},
        {BotDifficulty::SSL, BotDifficulty::Diamond}
    }};
    for (const LadderRung& rung : rungs) {
        int wins = 0;
        int32_t hi_goals = 0;
        int32_t lo_goals = 0;
        for (uint32_t seed = 201u; seed <= 203u; ++seed) {
            int32_t b = 0;
            int32_t o = 0;
            int32_t og = 0;
            run_soccar_match(1, rung.high, rung.low, seed, 60.0f, b, o, og);
            if (b > o) {
                ++wins;
            }
            hi_goals += b;
            lo_goals += o;
        }
        RL_ASSERT(wins >= 2);
        RL_ASSERT(hi_goals > lo_goals);
    }

    // 4. Scenario drills across all 8 tiers: kickoff arrival & open-net shot speed
    std::array<int, 8> kickoff_ticks{};
    std::array<float, 8> open_shot_speeds{};
    for (int d = 0; d < 8; ++d) {
        const auto diff = static_cast<BotDifficulty>(d);

        // Kickoff arrival speed drill
        {
            PhysicsWorld world;
            MatchConfig cfg{};
            cfg.mode = GameMode::Soccar;
            cfg.team_size = 1;
            world.Reset(cfg);

            const Vec3 start_pos{-2048.0f, -2560.0f, cfg::CAR_RESTING_Z};
            const Vec3 dir = (Vec3{0.0f, 0.0f, cfg::CAR_RESTING_Z} - start_pos).Normalized();
            const float yaw = std::atan2(dir.y, dir.x);
            world.PlaceCar(0, start_pos, Quat::FromEuler(0.0f, yaw, 0.0f));
            world.MutableCar(0).boost = 33.3f;
            world.PlaceCar(1, Vec3{2048.0f, 2560.0f, cfg::CAR_RESTING_Z},
                           Quat::FromEuler(0.0f, yaw + 3.14159265f, 0.0f));
            world.PlaceBall(Vec3{0.0f, 0.0f, cfg::BALL_RADIUS});

            MatchState match{};
            match.phase = MatchPhase::ActivePlay;
            BallPredictor predictor;
            BotController bot;

            int touch_tick = 400;
            for (int t = 0; t < 360; ++t) {
                match.tick_count = world.TickCount();
                predictor.Update(world, match.heatseeker);
                const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), diff);
                world.SetCarInput(0, in);
                world.Step(cfg::DT);
                if (world.LastStepEvents().num_ball_touches > 0) {
                    touch_tick = t;
                    break;
                }
            }
            kickoff_ticks[static_cast<size_t>(d)] = touch_tick;
            RL_ASSERT(touch_tick < 360);
        }

        // Open-net shot speed drill
        {
            PhysicsWorld world;
            MatchConfig cfg{};
            cfg.mode = GameMode::Soccar;
            cfg.team_size = 1;
            world.Reset(cfg);

            world.PlaceCar(0, Vec3{0.0f, 1200.0f, cfg::CAR_RESTING_Z},
                           Quat::FromEuler(0.0f, 1.5707963f, 0.0f),
                           Vec3{0.0f, 1100.0f, 0.0f});
            world.MutableCar(0).boost = 80.0f;
            world.PlaceCar(1, Vec3{3600.0f, -4200.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
            world.PlaceBall(Vec3{0.0f, 2500.0f, cfg::BALL_RADIUS}, Vec3{0.0f, 120.0f, 0.0f});

            MatchState match{};
            match.phase = MatchPhase::ActivePlay;
            BallPredictor predictor;
            BotController bot;

            float peak_ball_spd = 0.0f;
            for (int t = 0; t < 240; ++t) {
                match.tick_count = world.TickCount();
                predictor.Update(world, match.heatseeker);
                const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), diff);
                world.SetCarInput(0, in);
                world.Step(cfg::DT);
                peak_ball_spd = std::max(peak_ball_spd, world.GetBall().vel.Length());
                if (world.LastStepEvents().goal_scored) {
                    break;
                }
            }
            open_shot_speeds[static_cast<size_t>(d)] = peak_ball_spd;
        }
    }
    RL_ASSERT(kickoff_ticks[7] < kickoff_ticks[0]);
    RL_ASSERT(kickoff_ticks[7] < kickoff_ticks[1]);
    RL_ASSERT(open_shot_speeds[7] > open_shot_speeds[0] + 300.0f);
    RL_ASSERT(open_shot_speeds[7] > open_shot_speeds[1]);
}

RL_TEST(AI_SoccarHighTierMechanics) {
    // 1. Open-net powershot conversion at high ball speed (> 2200 uu/s)
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);

        world.PlaceCar(0, Vec3{0.0f, -200.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 1.5707963f, 0.0f),
                       Vec3{0.0f, 1450.0f, 0.0f});
        world.MutableCar(0).boost = 100.0f;
        world.PlaceCar(1, Vec3{3600.0f, -4500.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, 1500.0f, cfg::BALL_RADIUS + 8.0f}, Vec3{0.0f, 80.0f, 0.0f});

        MatchState match{};
        match.phase = MatchPhase::ActivePlay;
        BallPredictor predictor;
        BotController bot;

        float peak_ball_speed = 0.0f;
        bool blue_scored = false;
        for (int t = 0; t < 320; ++t) {
            match.tick_count = world.TickCount();
            predictor.Update(world, match.heatseeker);
            const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), BotDifficulty::SSL);
            world.SetCarInput(0, in);
            world.Step(cfg::DT);
            peak_ball_speed = std::max(peak_ball_speed, world.GetBall().vel.Length());
            if (world.LastStepEvents().goal_scored &&
                world.LastStepEvents().scoring_team == Team::Blue) {
                blue_scored = true;
                break;
            }
        }
        RL_ASSERT(blue_scored);
        RL_ASSERT(peak_ball_speed > 2200.0f);
    }

    // 2. Goal-line save on 1800 uu/s incoming shot
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);

        world.PlaceCar(0, Vec3{-260.0f, -4680.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 0.35f, 0.0f));
        world.MutableCar(0).boost = 80.0f;
        world.PlaceCar(1, Vec3{3200.0f, 4000.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{120.0f, -1500.0f, 160.0f}, Vec3{-55.0f, -1800.0f, 110.0f});

        MatchState match{};
        match.phase = MatchPhase::ActivePlay;
        BallPredictor predictor;
        BotController bot;

        bool orange_scored = false;
        bool blue_touched = false;
        for (int t = 0; t < 240; ++t) {
            match.tick_count = world.TickCount();
            predictor.Update(world, match.heatseeker);
            const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), BotDifficulty::SSL);
            world.SetCarInput(0, in);
            world.Step(cfg::DT);
            for (uint8_t k = 0; k < world.LastStepEvents().num_ball_touches; ++k) {
                if (world.LastStepEvents().ball_touches[k].car_id == 0) {
                    blue_touched = true;
                }
            }
            if (world.LastStepEvents().goal_scored &&
                world.LastStepEvents().scoring_team == Team::Orange) {
                orange_scored = true;
                break;
            }
        }
        RL_ASSERT(!orange_scored);
        RL_ASSERT(blue_touched);
    }

    // 3. Speedflip kickoff high speed (> 2000 uu/s) & upright recovery (Up().z > 0.75)
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);

        const Vec3 start_pos{-2048.0f, -2560.0f, cfg::CAR_RESTING_Z};
        const Vec3 dir = (Vec3{0.0f, 0.0f, cfg::CAR_RESTING_Z} - start_pos).Normalized();
        const float yaw = std::atan2(dir.y, dir.x);
        world.PlaceCar(0, start_pos, Quat::FromEuler(0.0f, yaw, 0.0f));
        world.MutableCar(0).boost = 33.3f;
        world.PlaceCar(1, Vec3{2048.0f, 2560.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, yaw + 3.14159265f, 0.0f));
        world.PlaceBall(Vec3{0.0f, 0.0f, cfg::BALL_RADIUS});

        MatchState match{};
        match.phase = MatchPhase::ActivePlay;
        BallPredictor predictor;
        BotController bot;

        float peak_speed = 0.0f;
        float up_z_at_touch = 0.0f;
        bool touched_ball = false;
        for (int t = 0; t < 300; ++t) {
            match.tick_count = world.TickCount();
            predictor.Update(world, match.heatseeker);
            const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), BotDifficulty::SSL);
            world.SetCarInput(0, in);
            world.Step(cfg::DT);
            peak_speed = std::max(peak_speed, world.GetCar(0).vel.Length());
            if (world.LastStepEvents().num_ball_touches > 0 && !touched_ball) {
                touched_ball = true;
                up_z_at_touch = world.GetCar(0).orient.ToMat3().Up().z;
                break;
            }
        }
        RL_ASSERT(touched_ball);
        RL_ASSERT(peak_speed > 2000.0f);
        RL_ASSERT(up_z_at_touch > 0.75f);
    }

    // 4. Double-tap backboard read (backboard_bounce_idx >= 0 and FindBestIntercept is_redirect)
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);

        world.PlaceCar(0, Vec3{0.0f, 1900.0f, 520.0f},
                       Quat::FromEuler(0.15f, 1.5707963f, 0.0f),
                       Vec3{0.0f, 900.0f, 220.0f});
        world.MutableCar(0).on_ground = false;
        world.MutableCar(0).boost = 100.0f;
        world.PlaceCar(1, Vec3{3400.0f, -4000.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, 3400.0f, 960.0f}, Vec3{0.0f, 1700.0f, 420.0f});

        HeatseekerState hs{};
        BallPredictor predictor;
        predictor.Update(world, hs, 360);
        const BallPrediction& pred = predictor.GetPrediction();
        RL_ASSERT(pred.backboard_bounce_idx >= 0);

        const InterceptCandidate ic = FindBestIntercept(
            world.GetCar(0), pred, GetGoalPos(Team::Orange), GetGoalPos(Team::Blue),
            GetDifficultyProfile(BotDifficulty::SSL), &world);
        RL_ASSERT(ic.valid);
        RL_ASSERT(ic.is_redirect);
    }

    // 5. Airborne FlipReset (TryStartFlipReset + wheels_on_ball resetting has_flipped + phase-2 flip)
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);

        world.PlaceCar(0, Vec3{0.0f, 1520.0f, 640.0f},
                       Quat::FromEuler(0.0f, 1.5707963f, 3.14159265f),
                       Vec3{0.0f, 220.0f, 360.0f});
        world.MutableCar(0).on_ground = false;
        world.MutableCar(0).has_jumped = true;
        world.MutableCar(0).has_double_jumped = true;
        world.MutableCar(0).has_flipped = true;
        world.MutableCar(0).flip_timer = 1.0f;
        world.MutableCar(0).boost = 100.0f;
        world.PlaceCar(1, Vec3{3400.0f, -4000.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, 1650.0f, 860.0f}, Vec3{0.0f, 160.0f, 80.0f});

        MechanicState probe{};
        RL_ASSERT(TryStartFlipReset(probe, world.GetCar(0), world.GetBall().pos,
                                    GetGoalPos(Team::Orange)));

        MatchState match{};
        match.phase = MatchPhase::ActivePlay;
        BallPredictor predictor;
        BotController bot;

        bool saw_reset = false;
        bool saw_phase2_flip = false;
        for (int t = 0; t < 180; ++t) {
            match.tick_count = world.TickCount();
            predictor.Update(world, match.heatseeker);
            const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), BotDifficulty::SSL);
            world.SetCarInput(0, in);
            world.Step(cfg::DT);

            const CarState& c = world.GetCar(0);
            if (!c.on_ground && (c.wheels_on_ball || !c.has_flipped)) {
                saw_reset = true;
            }
            if (saw_reset && !c.on_ground && c.has_flipped) {
                saw_phase2_flip = true;
                break;
            }
        }
        RL_ASSERT(saw_reset);
        RL_ASSERT(saw_phase2_flip);
    }
}

RL_TEST(AI_HeatseekerPredictionSavesRedirectsDemos) {
    // 1. BallPredictor predicts Heatseeker backboard bounce reversal
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Heatseeker;
        cfg.team_size = 1;
        world.Reset(cfg);

        world.PlaceCar(0, Vec3{3200.0f, -4200.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceCar(1, Vec3{-3200.0f, 4200.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{150.0f, 4100.0f, 1050.0f}, Vec3{0.0f, 1900.0f, 180.0f});
        world.MutableBall().has_been_touched = true;

        HeatseekerState hs{};
        hs.active = true;
        hs.target_team = Team::Orange;
        hs.touch_count = 1;
        hs.current_target_speed = 2400.0f;

        BallPredictor predictor;
        predictor.Update(world, hs, 360);
        const BallPrediction& pred = predictor.GetPrediction();
        RL_ASSERT(pred.is_heatseeker);
        RL_ASSERT(pred.backboard_bounce_idx >= 0);
        RL_ASSERT(pred.points[static_cast<size_t>(pred.count - 1)].vel.y < -500.0f);
    }

    // 2. SSL goalkeeper saves escalating homing shot (intensity >= 0.4f)
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Heatseeker;
        cfg.team_size = 1;
        world.Reset(cfg);

        world.PlaceCar(0, Vec3{0.0f, -4860.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 1.5707963f, 0.0f));
        world.MutableCar(0).boost = 100.0f;
        world.PlaceCar(1, Vec3{3200.0f, 4200.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{650.0f, 900.0f, 420.0f}, Vec3{-240.0f, -1950.0f, 340.0f});
        world.MutableBall().has_been_touched = true;

        MatchState match{};
        match.mode = GameMode::Heatseeker;
        match.phase = MatchPhase::ActivePlay;
        match.heatseeker.active = true;
        match.heatseeker.target_team = Team::Blue;
        match.heatseeker.touch_count = 3;
        match.heatseeker.current_target_speed = 3400.0f;
        match.heatseeker.intensity = 0.45f;

        BallPredictor predictor;
        BotController bot;
        bool orange_scored = false;
        bool blue_saved = false;
        for (int t = 0; t < 260; ++t) {
            match.tick_count = world.TickCount();
            world.SetBallExternalAccel(ComputeHeatseekerAccel(world.GetBall(), match.heatseeker));
            predictor.Update(world, match.heatseeker);
            const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), BotDifficulty::SSL);
            world.SetCarInput(0, in);
            world.Step(cfg::DT);

            for (uint8_t k = 0; k < world.LastStepEvents().num_ball_touches; ++k) {
                if (world.LastStepEvents().ball_touches[k].car_id == 0) {
                    blue_saved = true;
                    match.heatseeker.target_team = Team::Orange;
                }
            }
            if (world.LastStepEvents().goal_scored &&
                world.LastStepEvents().scoring_team == Team::Orange) {
                orange_scored = true;
                break;
            }
        }
        RL_ASSERT(!orange_scored);
        RL_ASSERT(blue_saved);
    }

    // 3. Headless 2v2 Heatseeker: SSL beats Silver decisively (3 seeds x 60s + OT)
    {
        int wins = 0;
        int32_t total_ssl_goals = 0;
        int32_t total_opp_goals = 0;
        for (uint32_t seed = 301u; seed <= 303u; ++seed) {
            auto mgr = std::make_unique<MatchManager>();
            MatchConfig cfg{};
            cfg.mode = GameMode::Heatseeker;
            cfg.team_size = 2;
            cfg.bot_difficulty = BotDifficulty::SSL;
            cfg.random_seed = seed;
            cfg.match_duration_sec = 60.0f;

            mgr->StartMatch(cfg);
            mgr->SetHumanControlled(false);
            mgr->SetCarDifficulty(0, BotDifficulty::SSL);
            mgr->SetCarDifficulty(1, BotDifficulty::SSL);
            mgr->SetCarDifficulty(2, BotDifficulty::Silver);
            mgr->SetCarDifficulty(3, BotDifficulty::Silver);

            mgr->RunHeadlessSteps(7200);
            int extra = 0;
            while (mgr->State().blue_score == mgr->State().orange_score && extra < 24) {
                mgr->RunHeadlessSteps(600);
                ++extra;
            }
            if (mgr->State().blue_score > mgr->State().orange_score) {
                ++wins;
            }
            total_ssl_goals += mgr->State().blue_score;
            total_opp_goals += mgr->State().orange_score;
        }
        RL_ASSERT_EQ(wins, 3);
        RL_ASSERT(total_ssl_goals > total_opp_goals);
    }
}

RL_TEST(AI_RumbleCombosAndTierIQ) {
    const DifficultyProfile& ssl = GetDifficultyProfile(BotDifficulty::SSL);
    const DifficultyProfile& bronze = GetDifficultyProfile(BotDifficulty::Bronze);

    // 1. Goal-line Freeze on predicted threat & opponent Spikes detach, never freezing own shot
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Rumble;
        cfg.team_size = 1;
        world.Reset(cfg);

        MatchState match{};
        match.mode = GameMode::Rumble;
        match.phase = MatchPhase::ActivePlay;
        match.rumble.slots[0].held_item = RumbleItem::Freeze;

        // Threat toward Blue goal (-Y): SSL freezes
        world.PlaceCar(0, Vec3{-600.0f, -4500.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceCar(1, Vec3{0.0f, -1500.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{40.0f, -3400.0f, 220.0f}, Vec3{0.0f, -1650.0f, 0.0f});
        BallPredictor predictor;
        predictor.Update(world, match.heatseeker);
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &ssl, &predictor.GetPrediction()));

        // Opponent Spikes carrier near Blue goal: SSL freezes
        world.MutableCar(1).has_spikes = true;
        world.PlaceCar(1, Vec3{0.0f, -2900.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, -2900.0f, 140.0f}, Vec3{0.0f, -600.0f, 0.0f});
        world.MutableBall().spiked_by_car_id = 1;
        predictor.Invalidate();
        predictor.Update(world, match.heatseeker);
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &ssl, &predictor.GetPrediction()));

        // Own team's shot heading into Orange goal (+Y): SSL does NOT freeze, Bronze does
        world.MutableCar(1).has_spikes = false;
        world.MutableBall().spiked_by_car_id = -1;
        world.PlaceCar(0, Vec3{0.0f, -2800.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, 3600.0f, 220.0f}, Vec3{0.0f, 1800.0f, 0.0f});
        predictor.Invalidate();
        predictor.Update(world, match.heatseeker);
        RL_ASSERT(!ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                            &ssl, &predictor.GetPrediction()));

        // Tier IQ selectivity: Bronze triggers Spikes from 550 uu, SSL waits until < 260 uu
        match.rumble.slots[0].held_item = RumbleItem::Spikes;
        world.PlaceCar(0, Vec3{0.0f, 0.0f, cfg::CAR_RESTING_Z}, Quat::FromEuler(0.0f, 1.5707963f, 0.0f));
        world.PlaceBall(Vec3{0.0f, 550.0f, cfg::BALL_RADIUS}, Vec3::Zero());
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &bronze, &predictor.GetPrediction()));
        RL_ASSERT(!ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                            &ssl, &predictor.GetPrediction()));
    }

    // 2. SpikesCarrier evasive ground weave and aerial carry
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Rumble;
        cfg.team_size = 1;
        world.Reset(cfg);

        world.PlaceCar(0, Vec3{0.0f, 1600.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 1.5707963f, 0.0f));
        world.MutableCar(0).has_spikes = true;
        world.PlaceCar(1, Vec3{50.0f, 2600.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, 1600.0f, 140.0f}, Vec3{0.0f, 1200.0f, 0.0f});
        world.MutableBall().spiked_by_car_id = 0;

        MatchState match{};
        match.mode = GameMode::Rumble;
        match.phase = MatchPhase::ActivePlay;
        match.rumble.slots[0].item_active = true;
        match.rumble.slots[0].item_active_timer = 2.0f;

        BallPredictor predictor;
        predictor.Update(world, match.heatseeker);
        RL_ASSERT_EQ(AssignTeamRole(0, world, match, predictor.GetPrediction()),
                     TacticalRole::SpikesCarrier);

        const TacticalDecision evade_dec = PlanTactics(
            0, world.GetCar(0), world.GetBall(), world, match, predictor.GetPrediction(), ssl);
        RL_ASSERT(std::fabs(evade_dec.target_pos.x) > 300.0f);

        // Airborne carry over defender
        world.MutableCar(0).on_ground = false;
        world.MutableCar(0).pos.z = 380.0f;
        const TacticalDecision air_dec = PlanTactics(
            0, world.GetCar(0), world.GetBall(), world, match, predictor.GetPrediction(), ssl);
        RL_ASSERT(air_dec.is_aerial);
        RL_ASSERT(air_dec.target_pos.z >= 350.0f);
    }

    // 3. Contextual triggers for Plunger, Haymaker, Boot, Swapper, Disruptor, Magnetizer,
    //    GrapplingHook, and PowerHitter
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Rumble;
        cfg.team_size = 1;
        world.Reset(cfg);

        MatchState match{};
        match.mode = GameMode::Rumble;
        match.phase = MatchPhase::ActivePlay;
        BallPredictor predictor;

        // Plunger: car near open corner line of Orange net pulling ball in
        world.PlaceCar(0, Vec3{-540.0f, 4400.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceCar(1, Vec3{200.0f, 4700.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{-100.0f, 3200.0f, 180.0f}, Vec3{0.0f, 200.0f, 0.0f});
        predictor.Update(world, match.heatseeker);
        match.rumble.slots[0].held_item = RumbleItem::Plunger;
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &ssl, &predictor.GetPrediction()));

        // Haymaker: car behind ball punching toward open corner of Orange net
        world.PlaceCar(0, Vec3{100.0f, 2800.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 1.5707963f, 0.0f));
        world.PlaceCar(1, Vec3{250.0f, 4700.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{-150.0f, 3550.0f, 150.0f}, Vec3{0.0f, 100.0f, 0.0f});
        predictor.Invalidate();
        predictor.Update(world, match.heatseeker);
        match.rumble.slots[0].held_item = RumbleItem::Haymaker;
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &ssl, &predictor.GetPrediction()));

        // Boot & Disruptor: opponent goalie inside Orange net in range
        world.PlaceCar(0, Vec3{0.0f, 2600.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 1.5707963f, 0.0f));
        world.PlaceCar(1, Vec3{0.0f, 4750.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, 3200.0f, 150.0f}, Vec3{0.0f, 600.0f, 0.0f});
        predictor.Invalidate();
        predictor.Update(world, match.heatseeker);
        match.rumble.slots[0].held_item = RumbleItem::Boot;
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &ssl, &predictor.GetPrediction()));
        match.rumble.slots[0].held_item = RumbleItem::Disruptor;
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &ssl, &predictor.GetPrediction()));

        // Swapper: own team shooting into Orange net while opponent goalie guards net
        world.PlaceBall(Vec3{0.0f, 3600.0f, 200.0f}, Vec3{0.0f, 1800.0f, 0.0f});
        predictor.Invalidate();
        predictor.Update(world, match.heatseeker);
        match.rumble.slots[0].held_item = RumbleItem::Swapper;
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &ssl, &predictor.GetPrediction()));

        // Magnetizer: car driving in attacking half near ball
        world.PlaceCar(0, Vec3{0.0f, 2200.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 1.5707963f, 0.0f),
                       Vec3{0.0f, 1200.0f, 0.0f});
        world.PlaceBall(Vec3{0.0f, 2700.0f, 150.0f}, Vec3{0.0f, 900.0f, 0.0f});
        predictor.Invalidate();
        predictor.Update(world, match.heatseeker);
        match.rumble.slots[0].held_item = RumbleItem::Magnetizer;
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &ssl, &predictor.GetPrediction()));

        // GrapplingHook: car trailing ball in attacking half
        world.PlaceCar(0, Vec3{0.0f, 1800.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 1.5707963f, 0.0f));
        world.PlaceBall(Vec3{0.0f, 3000.0f, 250.0f}, Vec3{0.0f, 600.0f, 0.0f});
        predictor.Invalidate();
        predictor.Update(world, match.heatseeker);
        match.rumble.slots[0].held_item = RumbleItem::GrapplingHook;
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &ssl, &predictor.GetPrediction()));

        // PowerHitter: near ball/challenge
        match.rumble.slots[0].held_item = RumbleItem::PowerHitter;
        RL_ASSERT(ShouldActivateRumbleItem(0, world.GetCar(0), world.GetBall(), world, match,
                                           &ssl, &predictor.GetPrediction()));
    }

    // 4. Headless 2v2 Rumble: SSL beats Silver decisively (3 seeds x 60s + OT)
    {
        int wins = 0;
        int32_t total_ssl_goals = 0;
        int32_t total_opp_goals = 0;
        for (uint32_t seed = 401u; seed <= 403u; ++seed) {
            auto mgr = std::make_unique<MatchManager>();
            MatchConfig cfg{};
            cfg.mode = GameMode::Rumble;
            cfg.team_size = 2;
            cfg.bot_difficulty = BotDifficulty::SSL;
            cfg.random_seed = seed;
            cfg.match_duration_sec = 60.0f;

            mgr->StartMatch(cfg);
            mgr->SetHumanControlled(false);
            mgr->SetCarDifficulty(0, BotDifficulty::SSL);
            mgr->SetCarDifficulty(1, BotDifficulty::SSL);
            mgr->SetCarDifficulty(2, BotDifficulty::Silver);
            mgr->SetCarDifficulty(3, BotDifficulty::Silver);

            mgr->RunHeadlessSteps(7200);
            int extra = 0;
            while (mgr->State().blue_score == mgr->State().orange_score && extra < 24) {
                mgr->RunHeadlessSteps(600);
                ++extra;
            }
            if (mgr->State().blue_score > mgr->State().orange_score) {
                ++wins;
            }
            total_ssl_goals += mgr->State().blue_score;
            total_opp_goals += mgr->State().orange_score;
        }
        RL_ASSERT_EQ(wins, 3);
        RL_ASSERT(total_ssl_goals > total_opp_goals);
    }
}

RL_TEST(AI_BeachBallMagnusInterceptAndCurveStrike) {
    // 1. BallPredictor matches StepBall Magnus curve (< 2.0 uu over 180 ticks)
    //    and cache invalidates on ang_vel and is_beach_ball
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::BeachBall;
        cfg.team_size = 1;
        world.Reset(cfg);

        world.PlaceCar(0, Vec3{3200.0f, -4200.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceCar(1, Vec3{-3200.0f, 4200.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, -1000.0f, 700.0f}, Vec3{0.0f, 1800.0f, 250.0f},
                        Vec3{0.0f, 0.0f, 5.5f});
        RL_ASSERT(world.GetBall().is_beach_ball);

        HeatseekerState hs{};
        BallPredictor predictor;
        predictor.Update(world, hs, 180);
        const BallPrediction& pred = predictor.GetPrediction();
        RL_ASSERT(pred.is_beach_ball);
        RL_ASSERT_EQ(pred.count, 180);

        const float orig_end_x = pred.points[179].pos.x;

        // Cache invalidation on ang_vel change (without calling Invalidate())
        world.MutableBall().ang_vel.z = -5.5f;
        predictor.Update(world, hs, 180);
        const float flipped_end_x = predictor.GetPrediction().points[179].pos.x;
        RL_ASSERT(orig_end_x * flipped_end_x < -10000.0f);

        // Cache invalidation on is_beach_ball toggle (without calling Invalidate())
        world.MutableBall().is_beach_ball = false;
        predictor.Update(world, hs, 180);
        RL_ASSERT(!predictor.GetPrediction().is_beach_ball);
        RL_ASSERT_NEAR(predictor.GetPrediction().points[179].pos.x, 0.0f, 1.0f);

        // Restore Beach Ball and verify step-by-step accuracy < 2.0 uu over 180 ticks
        world.MutableBall().is_beach_ball = true;
        world.MutableBall().ang_vel = Vec3{0.0f, 0.0f, 5.5f};
        predictor.Update(world, hs, 180);
        const BallPrediction exact_pred = predictor.GetPrediction();
        for (int i = 0; i < 180; ++i) {
            world.Step(cfg::DT);
            const float err = Vec3::Distance(
                world.GetBall().pos, exact_pred.points[static_cast<size_t>(i)].pos);
            RL_ASSERT(err < 2.0f);
        }
    }

    // 2. SSL reads Magnus curve accurately vs Bronze & executes spin-transfer curve strike
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::BeachBall;
        cfg.team_size = 1;
        world.Reset(cfg);

        const float beach_r = EffectiveBallRadius(true);
        world.PlaceCar(0, Vec3{0.0f, 200.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 1.5707963f, 0.0f),
                       Vec3{0.0f, 1350.0f, 0.0f});
        world.MutableCar(0).boost = 100.0f;
        // Opponent defender directly in shot lane so SSL triggers off-center curve strike
        world.PlaceCar(1, Vec3{0.0f, 3400.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, -1.5707963f, 0.0f));

        // First verify Bronze vs SSL Magnus read divergence on curved incoming ball
        world.PlaceBall(Vec3{0.0f, 2200.0f, 450.0f}, Vec3{0.0f, -1400.0f, 180.0f},
                        Vec3{0.0f, 0.0f, 6.5f});
        HeatseekerState hs{};
        BallPredictor predictor;
        predictor.Update(world, hs, 180);
        const InterceptCandidate ic_ssl = FindBestIntercept(
            world.GetCar(0), predictor.GetPrediction(),
            GetGoalPos(Team::Orange), GetGoalPos(Team::Blue),
            GetDifficultyProfile(BotDifficulty::SSL), &world);
        const InterceptCandidate ic_bronze = FindBestIntercept(
            world.GetCar(0), predictor.GetPrediction(),
            GetGoalPos(Team::Orange), GetGoalPos(Team::Blue),
            GetDifficultyProfile(BotDifficulty::Bronze), &world);
        RL_ASSERT(ic_ssl.valid && ic_bronze.valid);
        RL_ASSERT(std::fabs(ic_ssl.intercept_pos.x - ic_bronze.intercept_pos.x) > 120.0f);

        // Now set slow Beach Ball ahead of SSL with defender directly between ball and net
        world.PlaceBall(Vec3{0.0f, 1450.0f, beach_r}, Vec3{0.0f, 80.0f, 0.0f}, Vec3::Zero());
        MatchState match{};
        match.mode = GameMode::BeachBall;
        match.phase = MatchPhase::ActivePlay;
        BotController bot;
        float max_spin_z = 0.0f;
        for (int t = 0; t < 180; ++t) {
            match.tick_count = world.TickCount();
            predictor.Update(world, match.heatseeker);
            const CarInput in = bot.ComputeInput(0, world, match, predictor.GetPrediction(), BotDifficulty::SSL);
            world.SetCarInput(0, in);
            world.Step(cfg::DT);
            max_spin_z = std::max(max_spin_z, std::fabs(world.GetBall().ang_vel.z));
            if (world.LastStepEvents().num_ball_touches > 0 && max_spin_z > 0.4f) {
                break;
            }
        }
        RL_ASSERT(max_spin_z > 0.4f);
    }

    // 3. Headless 1v1 Beach Ball: SSL beats Silver decisively (3 seeds x 90s + OT)
    {
        int wins = 0;
        int32_t total_ssl_goals = 0;
        int32_t total_opp_goals = 0;
        for (uint32_t seed = 501u; seed <= 503u; ++seed) {
            auto mgr = std::make_unique<MatchManager>();
            MatchConfig cfg{};
            cfg.mode = GameMode::BeachBall;
            cfg.team_size = 1;
            cfg.bot_difficulty = BotDifficulty::SSL;
            cfg.random_seed = seed;
            cfg.match_duration_sec = 90.0f;

            mgr->StartMatch(cfg);
            mgr->SetHumanControlled(false);
            mgr->SetCarDifficulty(0, BotDifficulty::SSL);
            mgr->SetCarDifficulty(1, BotDifficulty::Silver);

            mgr->RunHeadlessSteps(10800);
            int extra = 0;
            while (mgr->State().blue_score == mgr->State().orange_score && extra < 24) {
                mgr->RunHeadlessSteps(600);
                ++extra;
            }
            if (mgr->State().blue_score > mgr->State().orange_score) {
                ++wins;
            }
            total_ssl_goals += mgr->State().blue_score;
            total_opp_goals += mgr->State().orange_score;
        }
        RL_ASSERT_EQ(wins, 3);
        RL_ASSERT(total_ssl_goals > total_opp_goals);
    }
}

RL_TEST(AI_BoundaryInvariantsAndGoalPocketEscape) {
    // 1. Degenerate / out-of-bounds inputs never crash or emit NaN/unbounded inputs
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);

        MatchState match{};
        match.mode = GameMode::Soccar;
        match.phase = MatchPhase::ActivePlay;

        BallPredictor pred;
        pred.Update(world, match.heatseeker, 0);
        RL_ASSERT(pred.GetPrediction().count >= 1 &&
                  pred.GetPrediction().count <= cfg::BALL_PREDICTION_STEPS);
        pred.Update(world, match.heatseeker, 999);
        RL_ASSERT_EQ(pred.GetPrediction().count, cfg::BALL_PREDICTION_STEPS);

        BotController bot;
        BallPrediction empty_pred{};
        empty_pred.count = 0;

        for (uint8_t oob : {uint8_t{2}, uint8_t{255}}) {
            const CarInput in = bot.ComputeInput(oob, world, match, empty_pred, BotDifficulty::SSL);
            RL_ASSERT(IsFiniteAndBounded(in));
            RL_ASSERT_EQ(in.throttle, 0.0f);
            RL_ASSERT(!in.boost && !in.jump);
        }

        world.MutableCar(0).is_demolished = true;
        {
            const CarInput in = bot.ComputeInput(0, world, match, empty_pred, BotDifficulty::SSL);
            RL_ASSERT(IsFiniteAndBounded(in));
            RL_ASSERT_EQ(in.throttle, 0.0f);
        }
        world.MutableCar(0).is_demolished = false;

        match.phase = MatchPhase::KickoffCountdown;
        {
            const CarInput in = bot.ComputeInput(0, world, match, empty_pred, BotDifficulty::SSL);
            RL_ASSERT(IsFiniteAndBounded(in));
            RL_ASSERT_EQ(in.throttle, 0.0f);
        }

        match.phase = MatchPhase::ActivePlay;
        const CarInput empty_in = bot.ComputeInput(0, world, match, empty_pred, BotDifficulty::SSL);
        RL_ASSERT(IsFiniteAndBounded(empty_in));
    }

    // 2. Inverted 180-deg roll singularity produces pure roll
    {
        CarState car{};
        car.pos = Vec3{0.0f, 0.0f, 600.0f};
        car.orient = Quat::FromEuler(0.0f, 0.0f, 3.14159265f);
        CarInput out{};
        ComputeAerialAttitudeInput(car, Vec3::UnitX(), Vec3::UnitZ(), out);
        RL_ASSERT(IsFiniteAndBounded(out));
        RL_ASSERT(std::fabs(out.roll) > 0.9f);
        RL_ASSERT(std::fabs(out.pitch) < 0.05f);
        RL_ASSERT(std::fabs(out.yaw) < 0.05f);
    }

    // 3. Standard modes (Soccar/Heatseeker/Rumble) produce zero mid-air Magnus drift
    for (GameMode mode : {GameMode::Soccar, GameMode::Heatseeker, GameMode::Rumble}) {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = mode;
        cfg.team_size = 1;
        world.Reset(cfg);
        world.PlaceCar(0, Vec3{3200.0f, -4200.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceCar(1, Vec3{-3200.0f, 4200.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, -1200.0f, 900.0f}, Vec3{0.0f, 1500.0f, 400.0f},
                        Vec3{0.0f, 0.0f, 6.0f});

        HeatseekerState hs{};
        BallPredictor pred;
        pred.Update(world, hs, 120);
        const BallPrediction bp = pred.GetPrediction();
        for (int i = 0; i < 120; ++i) {
            world.Step(cfg::DT);
            RL_ASSERT_NEAR(world.GetBall().pos.x, 0.0f, 1e-4f);
            RL_ASSERT_NEAR(Vec3::Distance(world.GetBall().pos, bp.points[static_cast<size_t>(i)].pos), 0.0f, 1e-2f);
        }
    }

    // 4. Bit-exact determinism across all 4 modes (3v3)
    for (GameMode mode : {GameMode::Soccar, GameMode::Heatseeker, GameMode::Rumble, GameMode::BeachBall}) {
        auto run_hash = [mode]() {
            auto mgr = std::make_unique<MatchManager>();
            MatchConfig cfg{};
            cfg.mode = mode;
            cfg.team_size = 3;
            cfg.bot_difficulty = BotDifficulty::SSL;
            cfg.random_seed = 4242u;
            cfg.match_duration_sec = 30.0f;
            mgr->StartMatch(cfg);
            mgr->SetHumanControlled(false);
            mgr->RunHeadlessSteps(600);
            return mgr->World().StateHash();
        };
        RL_ASSERT_EQ(run_hash(), run_hash());
    }

    // 5. Car pinned inside goal pocket behind goalpost (-850, 5300) escapes within 2s
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);
        world.PlaceCar(0, Vec3{-850.0f, 5300.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 1.5707963f, 0.0f));
        world.PlaceCar(1, Vec3{0.0f, -4500.0f, cfg::CAR_RESTING_Z}, Quat::Identity());
        world.PlaceBall(Vec3{0.0f, 0.0f, cfg::BALL_RADIUS}, Vec3::Zero());

        MatchState match{};
        match.mode = GameMode::Soccar;
        match.phase = MatchPhase::ActivePlay;
        BallPredictor pred;
        BotController bot;
        for (int t = 0; t < 240; ++t) {
            match.tick_count = world.TickCount();
            pred.Update(world, match.heatseeker);
            const CarInput in = bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::SSL);
            world.SetCarInput(0, in);
            world.Step(cfg::DT);
        }
        RL_ASSERT(world.GetCar(0).pos.y < cfg::ARENA_EXTENT_Y);
    }
}

RL_TEST(AI_NeuralPolicyZeroAllocAndValidOutputs) {
    // 1. Loading artifacts/rl_policy.bin succeeds
    BotController::ClearNeuralPolicy();
    RL_ASSERT(!BotController::IsNeuralPolicyLoaded());
    RL_ASSERT(BotController::LoadNeuralPolicy());
    RL_ASSERT(BotController::IsNeuralPolicyLoaded());

    // 2. Observation symmetry (Blue vs mirrored Orange yields identical canonical obs)
    {
        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);

        world.PlaceBall(Vec3{0.0f, 0.0f, cfg::BALL_RADIUS}, Vec3::Zero());
        world.PlaceCar(0, Vec3{-2048.0f, -2560.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 0.78539816f, 0.0f));
        world.PlaceCar(1, Vec3{2048.0f, 2560.0f, cfg::CAR_RESTING_Z},
                       Quat::FromEuler(0.0f, 0.78539816f + 3.14159265f, 0.0f));
        world.MutableCar(0).boost = 33.3f;
        world.MutableCar(1).boost = 33.3f;

        std::array<float, 52> obs_blue{};
        std::array<float, 52> obs_orange{};
        BotController::BuildNeuralObservation(0, world, obs_blue.data());
        BotController::BuildNeuralObservation(1, world, obs_orange.data());

        for (size_t i = 0; i < 52; ++i) {
            RL_ASSERT(std::isfinite(obs_blue[i]));
            RL_ASSERT(std::isfinite(obs_orange[i]));
            RL_ASSERT_NEAR(obs_blue[i], obs_orange[i], 1e-4f);
        }

        MatchState match{};
        match.mode = GameMode::Soccar;
        match.phase = MatchPhase::ActivePlay;
        BallPredictor pred;
        pred.Update(world, match.heatseeker);

        BotController bot_blue;
        BotController bot_orange;
        const CarInput in_blue = bot_blue.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural);
        const CarInput in_orange = bot_orange.ComputeInput(1, world, match, pred.GetPrediction(), BotDifficulty::Neural);
        RL_ASSERT(IsFiniteAndBounded(in_blue));
        RL_ASSERT(IsFiniteAndBounded(in_orange));
        RL_ASSERT_NEAR(in_blue.throttle, in_orange.throttle, 1e-5f);
        RL_ASSERT_NEAR(in_blue.steer, in_orange.steer, 1e-5f);
        RL_ASSERT_NEAR(in_blue.pitch, in_orange.pitch, 1e-5f);
        RL_ASSERT_NEAR(in_blue.yaw, in_orange.yaw, 1e-5f);
        RL_ASSERT_NEAR(in_blue.roll, in_orange.roll, 1e-5f);
        RL_ASSERT_EQ(in_blue.jump, in_orange.jump);
        RL_ASSERT_EQ(in_blue.boost, in_orange.boost);
        RL_ASSERT_EQ(in_blue.handbrake, in_orange.handbrake);
    }

    // 3. Full 1v1 and 3v3 MatchManager stepping with BotDifficulty::Neural produces
    //    bounded, finite CarInput for Blue and Orange with 0 heap allocations in 120 Hz steps
    for (uint8_t team_size : {uint8_t{1}, uint8_t{3}}) {
        auto mgr = std::make_unique<MatchManager>();
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = team_size;
        cfg.bot_difficulty = BotDifficulty::Neural;
        cfg.random_seed = 9001u;
        cfg.match_duration_sec = 300.0f;

        mgr->StartMatch(cfg);
        mgr->SetHumanControlled(false);
        RL_ASSERT(BotController::IsNeuralPolicyLoaded());

        // Warmup past kickoff countdown into ActivePlay
        mgr->RunHeadlessSteps(420);

        BotController probe_bot;
        const uint8_t num_cars = mgr->World().NumCars();

#if RL_HAS_ALLOC_COUNTER
        rl::test::ResetAllocCount();
        rl::test::SetAllocCounting(true);
#endif
        for (int tick = 0; tick < 600; ++tick) {
            mgr->Step(CarInput{});
            if (tick % 120 == 0) {
                for (uint8_t c = 0; c < num_cars; ++c) {
                    const CarInput in = probe_bot.ComputeInput(
                        c, mgr->World(), mgr->State(), mgr->Prediction(), BotDifficulty::Neural);
                    RL_ASSERT(IsFiniteAndBounded(in));
                }
            }
        }
#if RL_HAS_ALLOC_COUNTER
        rl::test::SetAllocCounting(false);
        RL_ASSERT_EQ(rl::test::GetAllocCount(), static_cast<size_t>(0));
#endif
    }

    // 4. Clean SSL fallback when weights file is missing (no crash, valid bounded outputs)
    {
        RL_ASSERT(!BotController::LoadNeuralPolicy("artifacts/does_not_exist_policy.bin"));
        RL_ASSERT(!BotController::IsNeuralPolicyLoaded());

        PhysicsWorld world;
        MatchConfig cfg{};
        cfg.mode = GameMode::Soccar;
        cfg.team_size = 1;
        world.Reset(cfg);
        world.PlaceBall(Vec3{250.0f, 600.0f, cfg::BALL_RADIUS}, Vec3{100.0f, -200.0f, 0.0f});

        MatchState match{};
        match.mode = GameMode::Soccar;
        match.phase = MatchPhase::ActivePlay;
        BallPredictor pred;
        pred.Update(world, match.heatseeker);

        BotController bot;
#if RL_HAS_ALLOC_COUNTER
        rl::test::ResetAllocCount();
        rl::test::SetAllocCounting(true);
#endif
        for (int t = 0; t < 30; ++t) {
            match.tick_count = static_cast<uint32_t>(t);
            const CarInput b_in = bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural);
            const CarInput o_in = bot.ComputeInput(1, world, match, pred.GetPrediction(), BotDifficulty::Neural);
            RL_ASSERT(IsFiniteAndBounded(b_in));
            RL_ASSERT(IsFiniteAndBounded(o_in));
        }
#if RL_HAS_ALLOC_COUNTER
        rl::test::SetAllocCounting(false);
        RL_ASSERT_EQ(rl::test::GetAllocCount(), static_cast<size_t>(0));
#endif
        // Restore loaded policy so subsequent tests have valid weights
        RL_ASSERT(BotController::LoadNeuralPolicy());
    }
}

RL_TEST(AI_NeuralV3OppPrevVelLifecycleAndZeroAlloc) {
    auto append_u32 = [](std::vector<uint8_t>& buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>(v & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    };
    auto append_f32 = [&](std::vector<uint8_t>& buf, float f) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        append_u32(buf, bits);
    };

    const auto& lut = rl::nn::GetLookupTable90();
    RL_ASSERT_NEAR(lut[0][0], -1.0f, 1e-6f);
    RL_ASSERT_NEAR(lut[12][0], 1.0f, 1e-6f);

    // Build a 2-layer RLNN v3 (88 -> 256 + LN -> 90) probe policy sensitive only to obs_88[84] (opp_dv.x):
    //   |obs_88[84]| == 0 -> row 0 (throttle = -1.0f)
    //   |obs_88[84]| >= 1 -> row 12 (throttle = +1.0f)
    constexpr uint32_t kIn = rl::nn::kObsDimV3;
    constexpr uint32_t kHid = rl::nn::kMaxWidth;
    constexpr uint32_t kOut = rl::nn::kActLogitsDimV2;

    std::vector<float> w0(static_cast<size_t>(kHid) * kIn, 0.0f);
    std::vector<float> b0(kHid, 0.0f);
    std::vector<float> ln_w(kHid, 1.0f);
    std::vector<float> ln_b(kHid, 0.0f);
    w0[0u * kIn + 84u] = 10.0f;
    w0[1u * kIn + 84u] = -10.0f;
    for (uint32_t o = 2u; o < kHid; ++o) {
        b0[o] = (o % 2u == 0u) ? 1.0f : -1.0f;
    }

    std::vector<float> w1(static_cast<size_t>(kOut) * kHid, 0.0f);
    std::vector<float> b1(kOut, 0.0f);
    b1[0] = 30.0f;
    w1[0u * kHid + 0u] = -20.0f;
    w1[0u * kHid + 1u] = -20.0f;
    w1[12u * kHid + 0u] = 20.0f;
    w1[12u * kHid + 1u] = 20.0f;

    std::vector<uint8_t> blob;
    append_u32(blob, rl::nn::kFormatMagic);
    append_u32(blob, rl::nn::kFormatVersionV3);
    append_u32(blob, kIn);
    append_u32(blob, kOut);
    append_u32(blob, 2u);
    append_u32(blob, static_cast<uint32_t>(rl::nn::Activation::ReLU));
    append_u32(blob, kIn);
    append_u32(blob, kHid);
    for (float v : w0) append_f32(blob, v);
    for (float v : b0) append_f32(blob, v);
    for (float v : ln_w) append_f32(blob, v);
    for (float v : ln_b) append_f32(blob, v);
    append_u32(blob, kHid);
    append_u32(blob, kOut);
    for (float v : w1) append_f32(blob, v);
    for (float v : b1) append_f32(blob, v);

    const char* tmp_path = "/tmp/rl_test_ai_v3_policy.bin";
    std::FILE* fp = std::fopen(tmp_path, "wb");
    RL_ASSERT(fp != nullptr);
    RL_ASSERT_EQ(std::fwrite(blob.data(), 1u, blob.size(), fp), blob.size());
    std::fclose(fp);

    BotController::ClearNeuralPolicy();
    RL_ASSERT(BotController::LoadNeuralPolicy(tmp_path));
    RL_ASSERT(BotController::IsNeuralPolicyLoaded());

    PhysicsWorld world;
    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = 1;
    world.Reset(cfg);
    world.PlaceCar(0, Vec3{0.0f, -1500.0f, cfg::CAR_RESTING_Z}, Quat::Identity(), Vec3::Zero());
    world.PlaceCar(1, Vec3{0.0f, 1500.0f, cfg::CAR_RESTING_Z}, Quat::Identity(), Vec3::Zero());
    world.PlaceBall(Vec3{0.0f, 0.0f, cfg::BALL_RADIUS}, Vec3::Zero());

    MatchState match{};
    match.mode = GameMode::Soccar;
    match.phase = MatchPhase::ActivePlay;
    BallPredictor pred;
    pred.Update(world, match.heatseeker);

    // 1. Verify 30 Hz (every 4 ticks) update cadence of nn_opp_prev_vel_
    {
        BotController bot;
        // Tick 0 (eval): no prev vel -> opp_dv == 0 -> throttle == -1, captures opp.vel = 0
        CarInput in0 = bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural);
        RL_ASSERT_NEAR(in0.throttle, -1.0f, 1e-5f);

        // Ticks 1..3 (skipped): mutate opp.vel on ticks 1 & 2, end at 1200 on tick 3
        world.MutableCar(1).vel = Vec3{1200.0f, 0.0f, 0.0f};
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, -1.0f, 1e-5f);
        world.MutableCar(1).vel = Vec3{2000.0f, 0.0f, 0.0f};
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, -1.0f, 1e-5f);
        world.MutableCar(1).vel = Vec3{1200.0f, 0.0f, 0.0f};
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, -1.0f, 1e-5f);

        // Tick 4 (eval): sees dv = 1200 - 0 -> throttle == +1, captures opp.vel = 1200
        CarInput in4 = bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural);
        RL_ASSERT_NEAR(in4.throttle, 1.0f, 1e-5f);

        // Ticks 5..7 (skipped): spike to 2200 on tick 5, back to 1200 on tick 6 -> must NOT pollute tracker
        world.MutableCar(1).vel = Vec3{2200.0f, 0.0f, 0.0f};
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, 1.0f, 1e-5f);
        world.MutableCar(1).vel = Vec3{1200.0f, 0.0f, 0.0f};
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, 1.0f, 1e-5f);
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, 1.0f, 1e-5f);

        // Tick 8 (eval): sees dv = 1200 - 1200 = 0 -> throttle == -1
        CarInput in8 = bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural);
        RL_ASSERT_NEAR(in8.throttle, -1.0f, 1e-5f);
    }

    // 2. Verify resets on Reset(), KickoffCountdown, self/opp is_demolished, and Neural -> SSL -> Neural switch
    {
        auto prime_to_1200 = [&](BotController& bot) {
            bot.Reset();
            world.MutableCar(0).is_demolished = false;
            world.MutableCar(1).is_demolished = false;
            world.MutableCar(1).vel = Vec3{1200.0f, 0.0f, 0.0f};
            match.phase = MatchPhase::ActivePlay;
            RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, -1.0f, 1e-5f);
        };

        BotController bot;
        // 2a. Reset()
        prime_to_1200(bot);
        bot.Reset();
        world.MutableCar(1).vel = Vec3::Zero();
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, -1.0f, 1e-5f);

        // 2b. KickoffCountdown
        prime_to_1200(bot);
        match.phase = MatchPhase::KickoffCountdown;
        (void)bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural);
        match.phase = MatchPhase::ActivePlay;
        world.MutableCar(1).vel = Vec3::Zero();
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, -1.0f, 1e-5f);

        // 2c. Self is_demolished
        prime_to_1200(bot);
        world.MutableCar(0).is_demolished = true;
        (void)bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural);
        world.MutableCar(0).is_demolished = false;
        world.MutableCar(1).vel = Vec3::Zero();
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, -1.0f, 1e-5f);

        // 2d. Opponent is_demolished on eval tick 4 -> respawn on eval tick 8
        prime_to_1200(bot);
        for (int t = 1; t <= 3; ++t) {
            (void)bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural);
        }
        world.MutableCar(1).is_demolished = true;
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, -1.0f, 1e-5f);
        for (int t = 5; t <= 7; ++t) {
            (void)bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural);
        }
        world.MutableCar(1).is_demolished = false;
        world.MutableCar(1).vel = Vec3::Zero();
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, -1.0f, 1e-5f);

        // 2e. Difficulty switch Neural -> SSL -> Neural
        prime_to_1200(bot);
        const CarInput ssl_in = bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::SSL);
        RL_ASSERT(IsFiniteAndBounded(ssl_in));
        world.MutableCar(1).vel = Vec3::Zero();
        RL_ASSERT_NEAR(bot.ComputeInput(0, world, match, pred.GetPrediction(), BotDifficulty::Neural).throttle, -1.0f, 1e-5f);
    }

    // 3. Zero heap allocation in BotController::ComputeInput with RLNN v3 (1v1 & 3v3)
    {
        PhysicsWorld w3;
        MatchConfig cfg3{};
        cfg3.mode = GameMode::Soccar;
        cfg3.team_size = 3;
        w3.Reset(cfg3);
        w3.PlaceBall(Vec3{100.0f, 200.0f, cfg::BALL_RADIUS}, Vec3{300.0f, -400.0f, 0.0f});
        BallPredictor pred3;
        pred3.Update(w3, match.heatseeker);
        std::array<BotController, 6> bots{};

#if RL_HAS_ALLOC_COUNTER
        rl::test::ResetAllocCount();
        rl::test::SetAllocCounting(true);
#endif
        for (int t = 0; t < 240; ++t) {
            match.tick_count = static_cast<uint32_t>(t);
            for (uint8_t c = 0; c < w3.NumCars(); ++c) {
                const CarInput in = bots[c].ComputeInput(c, w3, match, pred3.GetPrediction(), BotDifficulty::Neural);
                RL_ASSERT(IsFiniteAndBounded(in));
            }
        }
#if RL_HAS_ALLOC_COUNTER
        rl::test::SetAllocCounting(false);
        RL_ASSERT_EQ(rl::test::GetAllocCount(), static_cast<size_t>(0));
#endif
    }

    BotController::ClearNeuralPolicy();
    std::remove(tmp_path);
    RL_ASSERT(BotController::LoadNeuralPolicy());
}
