#include "game/player_data_recorder.hpp"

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

[[nodiscard]] const char* ModeTag(GameMode mode) noexcept {
    switch (mode) {
        case GameMode::Soccar: return "soccar";
        case GameMode::FreePlay: return "freeplay";
        default: return "other";
    }
}

} // namespace

void PlayerDataRecorder::BeginSession(GameMode mode, uint8_t team_size) noexcept {
    FlushToDisk();
    mode_ = mode;
    team_size_ = team_size;
    prev_jump_.fill(false);
    pending_touch_.fill(false);
    pending_boost_.fill(false);
    pending_impulse_.fill(0.0f);
    segment_id_ = 0u;
    segment_start_idx_ = 0u;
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
    const std::array<CarInput, cfg::MAX_CARS>& inputs,
    const std::array<BotDifficulty, cfg::MAX_CARS>& difficulties,
    uint8_t human_car_id,
    bool human_controlled,
    uint32_t tick_count) noexcept {
    if (!active_) {
        return;
    }

    const uint8_t num_cars = std::min<uint8_t>(world.NumCars(), cfg::MAX_CARS);
    const bool stride_hit = ((tick_count % kDefaultTickStride) == 0u);

    for (uint8_t i = 0; i < num_cars; ++i) {
        const CarState& car = world.GetCar(i);
        const CarInput& in = inputs[i];
        const bool is_human = (human_controlled && i == human_car_id);

        if (car.is_demolished) {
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

        if (!stride_hit && !jump_rising) {
            continue;
        }
        if (samples_.size() >= samples_.capacity()) {
            return;
        }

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
        s.flags = flags;
        s.difficulty = is_human ? 255u : static_cast<uint8_t>(difficulties[i]);
        s.segment_outcome = 0;
        s.touch_impulse = pending_impulse_[i];

        pending_touch_[i] = false;
        pending_boost_[i] = false;
        pending_impulse_[i] = 0.0f;

        samples_.push_back(s);
    }
}

void PlayerDataRecorder::OnPostStepEvents(const StepEvents& events) noexcept {
    if (!active_) {
        return;
    }

    const uint8_t nt = std::min<uint8_t>(events.num_ball_touches, static_cast<uint8_t>(events.ball_touches.size()));
    for (uint8_t t = 0; t < nt; ++t) {
        const uint8_t cid = events.ball_touches[t].car_id;
        if (cid < cfg::MAX_CARS) {
            pending_touch_[cid] = true;
            pending_impulse_[cid] = std::max(pending_impulse_[cid], events.ball_touches[t].impulse_mag);
        }
    }

    const uint8_t np = std::min<uint8_t>(events.num_boost_pickups, static_cast<uint8_t>(events.boost_pickups.size()));
    for (uint8_t p = 0; p < np; ++p) {
        const uint8_t cid = events.boost_pickups[p].car_id;
        if (cid < cfg::MAX_CARS) {
            pending_boost_[cid] = true;
        }
    }

    if (events.goal_scored) {
        const bool orange_scored = (events.scoring_team == Team::Orange);
        for (size_t idx = segment_start_idx_; idx < samples_.size(); ++idx) {
            const bool sample_orange = ((samples_[idx].flags & 0x02u) != 0u);
            samples_[idx].segment_outcome = (sample_orange == orange_scored) ? 1 : -1;
        }
        ++segment_id_;
        segment_start_idx_ = samples_.size();
        pending_touch_.fill(false);
        pending_boost_.fill(false);
        pending_impulse_.fill(0.0f);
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
