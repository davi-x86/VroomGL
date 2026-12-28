#include "core/constants.hpp"
#include "core/types.hpp"
#include "game/match_manager.hpp"
#include "physics/physics_world.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>

int main() {
    rl::MatchConfig cfg{};
    cfg.mode = rl::GameMode::Soccar;
    cfg.team_size = 3; // 3v3 = 6 cars + ball + 34 boost pads

    rl::PhysicsWorld world(cfg);

    // Warmup
    for (int i = 0; i < 240; ++i) {
        for (uint8_t c = 0; c < world.NumCars(); ++c) {
            rl::CarInput in{};
            in.throttle = 1.0f;
            in.boost = (i % 60) < 30;
            in.steer = (c % 2 == 0) ? 0.3f : -0.3f;
            world.SetCarInput(c, in);
        }
        world.Step();
    }

    constexpr int kBenchTicks = 12000; // 100 simulated seconds at 120 Hz
    const auto t0 = std::chrono::steady_clock::now();

    for (int i = 0; i < kBenchTicks; ++i) {
        for (uint8_t c = 0; c < world.NumCars(); ++c) {
            rl::CarInput in{};
            in.throttle = 1.0f;
            in.boost = (i % 80) < 40;
            in.steer = ((i / 60 + c) % 2 == 0) ? 0.45f : -0.45f;
            in.jump = (i % 240 == 10 || i % 240 == 18);
            in.pitch = (i % 240 == 18) ? -1.0f : 0.0f;
            world.SetCarInput(c, in);
        }
        world.Step();
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double avg_ms = total_ms / static_cast<double>(kBenchTicks);
    const double avg_us = avg_ms * 1000.0;

    std::cout << "[BENCH] 3v3 PhysicsWorld::Step x " << kBenchTicks << " ticks: "
              << total_ms << " ms total | " << avg_us << " us/tick ("
              << avg_ms << " ms/tick) | hash=0x" << std::hex << world.StateHash() << std::dec << "\n";

    if (avg_ms >= 0.5) {
        std::cerr << "[FAIL] Average step time " << avg_ms << " ms exceeds 0.5 ms budget!\n";
        return 1;
    }

    // 3v3 MatchManager::Step benchmark (6 SSL bots + BallPredictor + PhysicsWorld)
    auto mgr = std::make_unique<rl::MatchManager>();
    rl::MatchConfig ai_cfg{};
    ai_cfg.mode = rl::GameMode::Soccar;
    ai_cfg.team_size = 3;
    ai_cfg.bot_difficulty = rl::BotDifficulty::SSL;
    ai_cfg.random_seed = 42u;
    ai_cfg.match_duration_sec = 300.0f;
    mgr->StartMatch(ai_cfg);
    mgr->SetHumanControlled(false);

    // Warmup past 3.0s kickoff countdown into ActivePlay
    mgr->RunHeadlessSteps(420);

    constexpr int kAiBenchTicks = 3600; // 30 simulated seconds at 120 Hz
    const auto ai_t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kAiBenchTicks; ++i) {
        mgr->Step(rl::CarInput{});
    }
    const auto ai_t1 = std::chrono::steady_clock::now();

    const double ai_total_ms = std::chrono::duration<double, std::milli>(ai_t1 - ai_t0).count();
    const double ai_avg_ms = ai_total_ms / static_cast<double>(kAiBenchTicks);
    const double ai_avg_us = ai_avg_ms * 1000.0;

    std::cout << "[BENCH] 3v3 MatchManager::Step (6 SSL bots) x " << kAiBenchTicks << " ticks: "
              << ai_total_ms << " ms total | " << ai_avg_us << " us/tick ("
              << ai_avg_ms << " ms/tick) | hash=0x" << std::hex << mgr->World().StateHash()
              << std::dec << "\n";

    if (ai_avg_ms >= 0.50) {
        std::cerr << "[FAIL] Average 3v3 AI+Physics step time " << ai_avg_ms
                  << " ms exceeds 0.50 ms budget!\n";
        return 1;
    }
    return 0;
}
