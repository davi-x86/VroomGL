#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"

#include <cstdint>

namespace rl {

class PhysicsWorld;

struct SoccarStepResult {
    bool request_kickoff_reset = false;
};

class SoccarMode {
public:
    static constexpr float kKickoffCountdownSec = 3.0f;
    static constexpr float kGoalCelebrationSec = 2.0f;
    static constexpr int32_t kReplayWindowMaxFrames = cfg::REPLAY_BUFFER_FRAMES; // full 8.0s ring buffer (960 frames)

    void Reset(const MatchConfig& cfg, MatchState& state) noexcept;

    // Advances match phase, clock, goal detection, overtime, and replay cursor.
    // Should be called once per MatchManager::Step tick (after PhysicsWorld::Step
    // during live phases, or standalone during ReplayPlayback).
    SoccarStepResult Update(
        const MatchConfig& cfg,
        MatchState& state,
        const PhysicsWorld& world,
        float dt = cfg::DT) noexcept;

    void OnKickoffStarted() noexcept;
    bool SkipReplay(MatchState& state) noexcept;

    [[nodiscard]] uint32_t KickoffIndex() const noexcept { return kickoff_index_; }
    [[nodiscard]] int32_t ReplayCursor() const noexcept { return replay_cursor_; }
    [[nodiscard]] int32_t ReplayEnd() const noexcept { return replay_end_; }

private:
    void BeginReplayOrFinish(MatchState& state, const PhysicsWorld& world) noexcept;
    bool FinishReplayOrRegulationEnd(MatchState& state) noexcept;

    uint32_t kickoff_index_ = 0;
    int32_t frames_since_kickoff_ = 0;
    int32_t replay_cursor_ = 0;
    int32_t replay_end_ = 0;
};

} // namespace rl
