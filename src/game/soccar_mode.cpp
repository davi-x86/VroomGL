#include "game/soccar_mode.hpp"

#include "physics/ball_physics.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

void SoccarMode::Reset(const MatchConfig& cfg, MatchState& state) noexcept {
    state.phase = MatchPhase::KickoffCountdown;
    state.blue_score = 0;
    state.orange_score = 0;
    state.time_remaining = cfg.match_duration_sec;
    state.phase_timer = kKickoffCountdownSec;
    state.is_overtime = false;
    state.tick_count = 0;
    state.last_scoring_team = 0;
    state.last_scorer_car_id = -1;
    state.last_goal_was_own_goal = false;
    state.last_goal_speed_kmh = 0.0f;
    state.replay_duration_sec = 0.0f;
    state.replay_skip_votes_mask = 0;
    state.replay_skip_votes_needed = 1;
    state.last_touch_by_team = {-1, -1};

    kickoff_index_ = cfg.random_seed % 5u;
    frames_since_kickoff_ = 0;
    replay_cursor_ = 0;
    replay_end_ = 0;
}

void SoccarMode::OnKickoffStarted() noexcept {
    ++kickoff_index_;
    frames_since_kickoff_ = 0;
}

bool SoccarMode::FinishReplayOrRegulationEnd(MatchState& state) noexcept {
    if (state.is_overtime) {
        state.phase = MatchPhase::MatchOver;
        state.phase_timer = 0.0f;
        return false;
    }
    if (state.time_remaining <= 0.0f) {
        if (state.blue_score == state.orange_score) {
            state.is_overtime = true;
            state.time_remaining = 0.0f;
            state.phase = MatchPhase::OvertimeCountdown;
            state.phase_timer = kKickoffCountdownSec;
            return true;
        }
        state.phase = MatchPhase::MatchOver;
        state.phase_timer = 0.0f;
        return false;
    }
    state.phase = MatchPhase::KickoffCountdown;
    state.phase_timer = kKickoffCountdownSec;
    return true;
}

bool SoccarMode::SkipReplay(MatchState& state) noexcept {
    if (state.phase != MatchPhase::ReplayPlayback) {
        return false;
    }
    replay_cursor_ = replay_end_;
    state.replay_skip_votes_mask = 0;
    (void)FinishReplayOrRegulationEnd(state);
    return true;
}

void SoccarMode::BeginReplayOrFinish(MatchState& state, const PhysicsWorld& world) noexcept {
    if (state.is_overtime) {
        state.phase = MatchPhase::MatchOver;
        state.phase_timer = 0.0f;
        return;
    }

    const ReplayRingBuffer& buf = world.ReplayBuffer();
    const int32_t buffered = static_cast<int32_t>(buf.Count());
    const int32_t max_window = std::min(kReplayWindowMaxFrames, frames_since_kickoff_);
    const int32_t fallback_window = std::min(buffered, std::max(1, max_window));

    if (buffered > 0 && fallback_window > 0) {
        const int32_t earliest = buffered - fallback_window;
        int32_t start_idx = earliest;

        // 1. Find the exact goal-crossing frame (last frame before ball.is_exploded flips true;
        //    falls back to goal-plane check if is_exploded was never set)
        int32_t goal_idx = buffered - 1;
        bool found_exploded_edge = false;
        for (int32_t i = earliest + 1; i < buffered; ++i) {
            if (buf.GetFrame(i).ball.is_exploded && !buf.GetFrame(i - 1).ball.is_exploded) {
                goal_idx = i - 1;
                found_exploded_edge = true;
                break;
            }
        }
        if (!found_exploded_edge) {
            for (int32_t i = buffered - 1; i > earliest; --i) {
                const BallState& fb = buf.GetFrame(i).ball;
                if (std::fabs(fb.pos.y) <= cfg::ARENA_EXTENT_Y + EffectiveBallRadius(fb)) {
                    goal_idx = i;
                    break;
                }
            }
        }

        // Keep ~1.5s of post-goal explosion/celebration aftermath in the replay
        constexpr int32_t kReplayPostGoalTicks = 180; // 1.5s
        const int32_t end_idx = std::min(buffered, goal_idx + 1 + kReplayPostGoalTicks);

        // 2. Walk backward from goal_idx to capture the full goal buildup (shot + pass/dribble):
        //    - Guarantees at least 6.5s pre-goal (up to full 12s buffer)
        //    - Guarantees at least 5.0s lead-in before the decisive shot / setup touch
        const BallState& goal_ball = buf.GetFrame(goal_idx).ball;
        constexpr int32_t kMinPreGoalTicks = 780;   // >= 6.5s before goal crossing
        constexpr int32_t kLeadInTicks = 600;       // >= 5.0s run-up before the decisive shot/setup
        constexpr int32_t kSetupSearchTicks = 300;  // up to 2.5s earlier for teammate pass/setup
        const int32_t max_start = std::max(earliest, goal_idx - kMinPreGoalTicks);

        if (goal_ball.has_been_touched) {
            const uint8_t target_car = goal_ball.last_touch_car_id;
            const Team target_team = goal_ball.last_touch_team;
            int32_t touch_idx = -1;

            for (int32_t i = goal_idx; i > earliest; --i) {
                const BallState& cur = buf.GetFrame(i).ball;
                const BallState& prev = buf.GetFrame(i - 1).ball;
                if (!cur.has_been_touched) {
                    continue;
                }
                const bool owner_changed =
                    (!prev.has_been_touched) ||
                    (prev.last_touch_car_id != cur.last_touch_car_id) ||
                    (prev.last_touch_team != cur.last_touch_team);
                const float dv_sq = (cur.vel - prev.vel).LengthSq();
                const bool same_target =
                    (cur.last_touch_car_id == target_car && cur.last_touch_team == target_team);
                if (same_target && (owner_changed || dv_sq > 220.0f * 220.0f)) {
                    touch_idx = i;
                    break;
                }
            }

            if (touch_idx >= 0) {
                // Also capture an earlier same-team pass / dribble initiation if within setup window
                int32_t anchor_idx = touch_idx;
                const int32_t setup_floor = std::max(earliest, touch_idx - kSetupSearchTicks);
                for (int32_t i = touch_idx - 1; i > setup_floor; --i) {
                    const BallState& cur = buf.GetFrame(i).ball;
                    const BallState& prev = buf.GetFrame(i - 1).ball;
                    if (!cur.has_been_touched) {
                        continue;
                    }
                    const bool same_team = (cur.last_touch_team == target_team);
                    const bool owner_changed =
                        (!prev.has_been_touched) ||
                        (prev.last_touch_car_id != cur.last_touch_car_id) ||
                        (prev.last_touch_team != cur.last_touch_team);
                    const float dv_sq = (cur.vel - prev.vel).LengthSq();
                    if (same_team && (owner_changed || dv_sq > 260.0f * 260.0f)) {
                        anchor_idx = i;
                    }
                }
                start_idx = std::clamp(anchor_idx - kLeadInTicks, earliest, max_start);
            } else {
                start_idx = max_start;
            }
        } else {
            start_idx = max_start;
        }

        const int32_t window = std::max(1, end_idx - start_idx);
        replay_end_ = end_idx;
        replay_cursor_ = start_idx;
        state.replay_skip_votes_mask = 0;
        state.phase = MatchPhase::ReplayPlayback;
        state.phase_timer = static_cast<float>(window) * cfg::DT;
        state.replay_duration_sec = state.phase_timer;
    } else {
        (void)FinishReplayOrRegulationEnd(state);
    }
}

SoccarStepResult SoccarMode::Update(
    const MatchConfig& /*cfg*/,
    MatchState& state,
    const PhysicsWorld& world,
    float dt) noexcept {
    SoccarStepResult result{};

    switch (state.phase) {
        case MatchPhase::MainMenu:
        case MatchPhase::MatchOver:
            return result;

        case MatchPhase::KickoffCountdown:
        case MatchPhase::OvertimeCountdown: {
            state.phase_timer -= dt;
            if (state.phase_timer <= 1e-5f) {
                state.phase_timer = 0.0f;
                state.phase = MatchPhase::ActivePlay;
            }
            return result;
        }

        case MatchPhase::ActivePlay: {
            ++frames_since_kickoff_;

            if (state.is_overtime) {
                state.time_remaining += dt;
            } else {
                state.time_remaining = std::max(0.0f, state.time_remaining - dt);
            }

            const StepEvents& ev = world.LastStepEvents();
            if (ev.goal_scored) {
                if (ev.scoring_team == Team::Blue) {
                    ++state.blue_score;
                } else {
                    ++state.orange_score;
                }
                state.last_scoring_team = static_cast<uint8_t>(ev.scoring_team);
                state.phase = MatchPhase::GoalScored;
                state.phase_timer = kGoalCelebrationSec;
                return result;
            }

            if (!state.is_overtime && state.time_remaining <= 0.0f) {
                const BallState& ball = world.GetBall();
                if (ball.pos.z <= EffectiveBallRadius(ball) + 4.0f) {
                    if (state.blue_score == state.orange_score) {
                        state.is_overtime = true;
                        state.time_remaining = 0.0f;
                        state.phase = MatchPhase::OvertimeCountdown;
                        state.phase_timer = kKickoffCountdownSec;
                        result.request_kickoff_reset = true;
                    } else {
                        state.phase = MatchPhase::MatchOver;
                        state.phase_timer = 0.0f;
                    }
                }
            }
            return result;
        }

        case MatchPhase::GoalScored: {
            ++frames_since_kickoff_;
            state.phase_timer -= dt;
            if (state.phase_timer <= 1e-5f) {
                state.phase_timer = 0.0f;
                BeginReplayOrFinish(state, world);
                if (state.phase == MatchPhase::KickoffCountdown ||
                    state.phase == MatchPhase::OvertimeCountdown) {
                    result.request_kickoff_reset = true;
                }
            }
            return result;
        }

        case MatchPhase::ReplayPlayback: {
            if (replay_cursor_ + 1 < replay_end_) {
                ++replay_cursor_;
                state.phase_timer =
                    static_cast<float>(replay_end_ - replay_cursor_) * cfg::DT;
            } else {
                result.request_kickoff_reset = FinishReplayOrRegulationEnd(state);
            }
            return result;
        }
    }

    return result;
}

} // namespace rl
