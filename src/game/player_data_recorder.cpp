#include "game/player_data_recorder.hpp"

#include "ai/bot_controller.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>

namespace rl {

namespace {

[[nodiscard]] inline float ClampAxis(float v) noexcept {
    return std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
}

[[nodiscard]] inline float SafeFloat(float v) noexcept {
    return std::isfinite(v) ? v : 0.0f;
}

[[nodiscard]] inline uint8_t ClampU8(int32_t v) noexcept {
    return static_cast<uint8_t>(std::clamp(v, 0, 255));
}

[[nodiscard]] const char* ModeTag(GameMode mode) noexcept {
    switch (mode) {
        case GameMode::Soccar: return "soccar";
        case GameMode::FreePlay: return "freeplay";
        default: return "other";
    }
}

[[nodiscard]] uint64_t BuildBoostPadsMask(const PhysicsWorld& world) noexcept {
    const auto& pads = world.GetBoostPads();
    uint64_t mask = 0ull;
    const size_t n = std::min<size_t>(pads.size(), 64u);
    for (size_t i = 0; i < n; ++i) {
        if (pads[i].is_active) {
            mask |= (1ull << i);
        }
    }
    return mask;
}

} // namespace

void PlayerDataRecorder::BeginSession(GameMode mode, uint8_t team_size) noexcept {
    FlushToDisk();
    mode_ = mode;
    team_size_ = team_size;
    prev_jump_.fill(false);
    pending_touch_.fill(false);
    pending_touch_count_.fill(0u);
    pending_boost_.fill(false);
    pending_large_boost_.fill(false);
    pending_boost_amount_.fill(0u);
    pending_impulse_.fill(0.0f);
    pending_callout_mask_.fill(0u);
    pending_demo_victim_.fill(false);
    pending_demo_attacker_.fill(false);
    pending_backboard_hit_ = false;
    pending_backboard_speed_ = 0.0f;
    segment_id_ = 0u;
    segment_start_tick_ = 0u;
    segment_start_idx_ = 0u;
    segment_tick_initialized_ = false;
    has_user_input_ = false;
    active_ = (mode == GameMode::Soccar || mode == GameMode::FreePlay);
    if (active_) {
        try {
            if (samples_.capacity() < kMaxSessionSamples) {
                samples_.reserve(kMaxSessionSamples);
            }
            samples_.clear();
        } catch (...) {
            active_ = false;
        }
    } else {
        samples_.clear();
    }
}

void PlayerDataRecorder::RecordMatchTick(
    const PhysicsWorld& world,
    const MatchState& state,
    const std::array<CarInput, cfg::MAX_CARS>& inputs,
    const std::array<BotDifficulty, cfg::MAX_CARS>& difficulties,
    uint8_t human_car_id,
    bool human_controlled,
    uint32_t tick_count) noexcept {
    if (!active_) {
        return;
    }

    if (!segment_tick_initialized_) {
        segment_start_tick_ = tick_count;
        segment_tick_initialized_ = true;
    }

    const uint8_t num_cars = std::min<uint8_t>(world.NumCars(), cfg::MAX_CARS);
    const bool stride_hit = ((tick_count % kDefaultTickStride) == 0u);
    const uint64_t pads_mask = BuildBoostPadsMask(world);
    const BallState& ball = world.GetBall();
    const bool neural_ssl_loaded = BotController::IsNeuralPolicyLoaded();
    const bool neural_pro_loaded = BotController::IsNeuralProPolicyLoaded();
    const bool in_kickoff_window = (tick_count - segment_start_tick_) < 360u;

    for (uint8_t i = 0; i < num_cars; ++i) {
        const CarState& car = world.GetCar(i);
        const CarInput& in = inputs[i];
        const bool is_human = (human_controlled && i == human_car_id);

        if (car.is_demolished && !pending_demo_victim_[i]) {
            prev_jump_[i] = false;
            continue;
        }

        if (is_human) {
            const bool any_input =
                (std::fabs(in.throttle) > 0.05f) ||
                (std::fabs(in.steer) > 0.05f) ||
                in.jump || in.boost || in.handbrake;
            if (any_input) {
                has_user_input_ = true;
            }
        }

        const bool jump_rising = (in.jump && !prev_jump_[i]);
        prev_jump_[i] = in.jump;

        const bool event_edge =
            jump_rising ||
            pending_touch_[i] ||
            pending_large_boost_[i] ||
            (pending_callout_mask_[i] != 0u) ||
            pending_demo_victim_[i] ||
            pending_demo_attacker_[i];

        if (!stride_hit && !event_edge) {
            continue;
        }
        if (samples_.size() >= samples_.capacity()) {
            return;
        }

        const bool has_flip =
            car.on_ground ||
            (!car.has_double_jumped && !car.has_flipped &&
             (!car.has_jumped || car.air_time_since_jump <= cfg::FLIP_WINDOW_SECONDS));

        PlayerDataSample s{};
        nn::BuildCanonicalObs52(world, i, s.obs.data());
        s.act[0] = ClampAxis(in.throttle);
        s.act[1] = ClampAxis(in.steer);
        s.act[2] = ClampAxis(in.pitch);
        s.act[3] = ClampAxis(in.yaw);
        s.act[4] = ClampAxis(in.roll);
        s.act[5] = in.jump ? 1.0f : 0.0f;
        s.act[6] = in.boost ? 1.0f : 0.0f;
        s.act[7] = in.handbrake ? 1.0f : 0.0f;
        s.match_tick = tick_count;
        s.segment_id = segment_id_;
        s.car_id = i;

        uint8_t flags = 0u;
        if (is_human) flags |= 0x01u;
        if (car.team == Team::Orange) flags |= 0x02u;
        if (pending_touch_[i]) flags |= 0x04u;
        if (pending_boost_[i]) flags |= 0x08u;
        if (pending_large_boost_[i]) flags |= 0x10u;
        if (state.is_overtime) flags |= 0x40u;
        if (car.has_jumped) flags |= 0x80u;
        s.flags = flags;
        s.difficulty = is_human ? 255u : static_cast<uint8_t>(difficulties[i]);
        s.segment_outcome = 0;

        uint16_t flags2 = 0u;
        if (car.has_flipped) flags2 |= 0x0001u;
        if (car.has_double_jumped) flags2 |= 0x0002u;
        if (car.is_supersonic) flags2 |= 0x0004u;
        if (car.on_ground) flags2 |= 0x0008u;
        if (has_flip) flags2 |= 0x0010u;
        if (pending_demo_victim_[i]) flags2 |= 0x0020u;
        if (pending_demo_attacker_[i]) flags2 |= 0x0040u;
        if (in_kickoff_window) flags2 |= 0x0100u;
        if (pending_backboard_hit_) flags2 |= 0x0200u;
        const bool is_neural_tier =
            (difficulties[i] == BotDifficulty::Neural && neural_ssl_loaded) ||
            (difficulties[i] == BotDifficulty::NeuralPro && neural_pro_loaded);
        if (!is_human && is_neural_tier) flags2 |= 0x0400u;
        s.flags2 = flags2;

        s.touch_impulse = SafeFloat(pending_impulse_[i]);

        // Rich v3 tail
        s.boost_pads_mask = pads_mask;
        s.time_remaining = SafeFloat(state.time_remaining);
        s.callout_mask = pending_callout_mask_[i];
        s.ball_ang_vel[0] = SafeFloat(ball.ang_vel.x);
        s.ball_ang_vel[1] = SafeFloat(ball.ang_vel.y);
        s.ball_ang_vel[2] = SafeFloat(ball.ang_vel.z);
        s.last_goal_speed_kmh = 0.0f;
        s.car_speed_kmh = SafeFloat(car.vel.Length() * 0.036f);
        s.air_time = SafeFloat(car.air_time_since_jump);
        s.backboard_hit_speed = SafeFloat(pending_backboard_speed_);
        s.handbrake_val = SafeFloat(car.handbrake_val);
        s.blue_score = static_cast<int16_t>(std::clamp<int32_t>(state.blue_score, -32768, 32767));
        s.orange_score = static_cast<int16_t>(std::clamp<int32_t>(state.orange_score, -32768, 32767));
        s.demo_count = ClampU8(car.demos);
        s.shots_count = ClampU8(car.shots);
        s.saves_count = ClampU8(car.saves);
        s.goals_count = ClampU8(car.goals);
        s.last_touch_car_id = ball.has_been_touched ? static_cast<int8_t>(ball.last_touch_car_id) : -1;
        s.match_phase = static_cast<uint8_t>(state.phase);
        s.touch_count_window = pending_touch_count_[i];
        s.boost_amount_gained = pending_boost_amount_[i];
        s.car_team_size = team_size_;
        s.game_mode = static_cast<uint8_t>(mode_);
        s.scorer_car_id = -1;
        s.reserved_u8 = 0u;

        pending_touch_[i] = false;
        pending_touch_count_[i] = 0u;
        pending_boost_[i] = false;
        pending_large_boost_[i] = false;
        pending_boost_amount_[i] = 0u;
        pending_impulse_[i] = 0.0f;
        pending_callout_mask_[i] = 0u;
        pending_demo_victim_[i] = false;
        pending_demo_attacker_[i] = false;
        pending_backboard_hit_ = false;
        pending_backboard_speed_ = 0.0f;

        samples_.push_back(s);
    }
}

void PlayerDataRecorder::OnPostStepEvents(const StepEvents& events, const MatchState& state) noexcept {
    if (!active_) {
        return;
    }

    const uint8_t nt = std::min<uint8_t>(events.num_ball_touches, static_cast<uint8_t>(events.ball_touches.size()));
    for (uint8_t t = 0; t < nt; ++t) {
        const uint8_t cid = events.ball_touches[t].car_id;
        if (cid < cfg::MAX_CARS) {
            pending_touch_[cid] = true;
            if (pending_touch_count_[cid] < 255u) {
                ++pending_touch_count_[cid];
            }
            pending_impulse_[cid] = std::max(pending_impulse_[cid], events.ball_touches[t].impulse_mag);
        }
    }

    const uint8_t np = std::min<uint8_t>(events.num_boost_pickups, static_cast<uint8_t>(events.boost_pickups.size()));
    for (uint8_t p = 0; p < np; ++p) {
        const uint8_t cid = events.boost_pickups[p].car_id;
        if (cid < cfg::MAX_CARS) {
            pending_boost_[cid] = true;
            const uint32_t amt = events.boost_pickups[p].is_large ? 100u : 12u;
            if (events.boost_pickups[p].is_large) {
                pending_large_boost_[cid] = true;
            }
            pending_boost_amount_[cid] = static_cast<uint8_t>(
                std::min<uint32_t>(255u, static_cast<uint32_t>(pending_boost_amount_[cid]) + amt));
        }
    }

    const uint8_t nd = std::min<uint8_t>(events.num_demos, static_cast<uint8_t>(events.demos.size()));
    for (uint8_t d = 0; d < nd; ++d) {
        const uint8_t atk = events.demos[d].attacker_id;
        const uint8_t vic = events.demos[d].victim_id;
        if (atk < cfg::MAX_CARS) pending_demo_attacker_[atk] = true;
        if (vic < cfg::MAX_CARS) pending_demo_victim_[vic] = true;
    }

    const uint8_t nc = std::min<uint8_t>(events.num_callouts, static_cast<uint8_t>(events.callouts.size()));
    for (uint8_t c = 0; c < nc; ++c) {
        const auto& ev = events.callouts[c];
        const uint8_t type_val = static_cast<uint8_t>(ev.type);
        if (ev.car_id < cfg::MAX_CARS && type_val > 0u && type_val < 32u) {
            pending_callout_mask_[ev.car_id] |= (1u << type_val);
        }
    }

    if (events.ball_hit_backboard) {
        pending_backboard_hit_ = true;
        pending_backboard_speed_ = std::max(pending_backboard_speed_, events.backboard_hit_speed);
    }

    if (events.goal_scored) {
        const bool orange_scored = (events.scoring_team == Team::Orange);
        const float goal_speed = SafeFloat(state.last_goal_speed_kmh);
        const int8_t scorer_id = state.last_scorer_car_id;
        const bool own_goal = state.last_goal_was_own_goal;

        for (size_t idx = segment_start_idx_; idx < samples_.size(); ++idx) {
            auto& s = samples_[idx];
            const bool sample_orange = ((s.flags & 0x02u) != 0u);
            s.segment_outcome = (sample_orange == orange_scored) ? 1 : -1;
            s.last_goal_speed_kmh = goal_speed;
            s.scorer_car_id = scorer_id;
            if (own_goal) {
                s.flags2 |= 0x0080u;
            }
        }
        // Mark the most recent sample of each car at goal time
        if (!samples_.empty() && samples_.size() > segment_start_idx_) {
            samples_.back().flags |= 0x20u;
        }

        ++segment_id_;
        segment_start_idx_ = samples_.size();
        segment_tick_initialized_ = false;
        pending_touch_.fill(false);
        pending_touch_count_.fill(0u);
        pending_boost_.fill(false);
        pending_large_boost_.fill(false);
        pending_boost_amount_.fill(0u);
        pending_impulse_.fill(0.0f);
        pending_callout_mask_.fill(0u);
        pending_demo_victim_.fill(false);
        pending_demo_attacker_.fill(false);
        pending_backboard_hit_ = false;
        pending_backboard_speed_ = 0.0f;
    }
}

void PlayerDataRecorder::FlushToDisk() noexcept {
    if (!active_ || !has_user_input_ || samples_.size() < 120u) {
        samples_.clear();
        active_ = false;
        return;
    }

    try {
        const std::filesystem::path dir = std::filesystem::path("replays") / "player_data";
        std::filesystem::create_directories(dir);

        const std::time_t now = std::time(nullptr);
        std::tm tm_buf{};
#if defined(_WIN32)
        localtime_s(&tm_buf, &now);
#else
        localtime_r(&now, &tm_buf);
#endif
        char fname[128]{};
        std::snprintf(
            fname, sizeof(fname),
            "md_%04d%02d%02d_%02d%02d%02d_%s_%uv%u.rldata",
            tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday,
            tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec,
            ModeTag(mode_),
            static_cast<unsigned>(team_size_),
            static_cast<unsigned>(team_size_));

        const std::filesystem::path out_path = dir / fname;
        std::FILE* fp = std::fopen(out_path.string().c_str(), "wb");
        if (fp != nullptr) {
            const uint32_t header[6] = {
                kMagic,
                kVersion,
                nn::kCanonicalObsDim,
                8u,
                kDefaultTickStride,
                static_cast<uint32_t>(samples_.size())
            };
            std::fwrite(header, sizeof(uint32_t), 6u, fp);
            std::fwrite(samples_.data(), sizeof(PlayerDataSample), samples_.size(), fp);
            std::fclose(fp);

            size_t human_n = 0, pos_n = 0, neg_n = 0;
            for (const auto& s : samples_) {
                if (s.flags & 0x01u) ++human_n;
                if (s.segment_outcome > 0) ++pos_n;
                else if (s.segment_outcome < 0) ++neg_n;
            }
            std::printf(
                "[MatchData] Saved %s (%zu total: %zu human, %zu bot | goals +%zu / -%zu)\n",
                out_path.string().c_str(),
                samples_.size(), human_n, samples_.size() - human_n, pos_n, neg_n);
            std::fflush(stdout);
        }
    } catch (...) {
    }

    samples_.clear();
    active_ = false;
}

} // namespace rl
