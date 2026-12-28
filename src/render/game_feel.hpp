#pragma once

#include "core/constants.hpp"
#include "core/game_events.hpp"
#include "core/types.hpp"
#include "math/vec3.hpp"

#if defined(__ANDROID__)
#include <SDL_gamecontroller.h>
#else
#include <SDL2/SDL_gamecontroller.h>
#endif

#include <array>
#include <cstdint>

namespace rl {

struct RumbleCommand {
    uint16_t low_freq = 0;
    uint16_t high_freq = 0;
    uint32_t duration_ms = 0;
    bool active = false;
};

class GameFeelSystem {
public:
    static constexpr float kMaxPitchRad = 6.5f * (3.1415926535f / 180.0f);
    static constexpr float kMaxRollRad = 6.5f * (3.1415926535f / 180.0f);

    GameFeelSystem() noexcept = default;

    void Reset() noexcept;
    void Update(float dt,
                const PhysicsSnapshot& snap,
                const GameEvents& events,
                const std::array<CarInput, cfg::MAX_LOCAL_PLAYERS>& human_inputs,
                uint8_t num_local_players = 1,
                const std::array<uint8_t, cfg::MAX_LOCAL_PLAYERS>& human_car_ids = {0, 1, 2, 3}) noexcept;

    // Visual-only suspension tilt per car: Vec2{pitch_rad, roll_rad}
    [[nodiscard]] const std::array<Vec2, cfg::MAX_CARS>& GetCarTilts() const noexcept {
        return car_tilts_;
    }

    [[nodiscard]] const RumbleCommand& GetRumbleCommand(uint8_t player_idx = 0) const noexcept {
        const uint8_t idx = (player_idx < cfg::MAX_LOCAL_PLAYERS) ? player_idx : 0u;
        return rumbles_[idx];
    }

    static void ApplyRumble(SDL_GameController* pad, const RumbleCommand& cmd) noexcept;

private:
    std::array<Vec2, cfg::MAX_CARS> car_tilts_{};
    std::array<Vec2, cfg::MAX_CARS> car_tilt_vels_{};
    std::array<Vec3, cfg::MAX_CARS> prev_car_vels_{};
    std::array<bool, cfg::MAX_CARS> has_prev_car_{};

    std::array<RumbleCommand, cfg::MAX_LOCAL_PLAYERS> rumbles_{};
    std::array<float, cfg::MAX_LOCAL_PLAYERS> pulse_timers_{};
    std::array<float, cfg::MAX_LOCAL_PLAYERS> pulse_durations_{};
    std::array<float, cfg::MAX_LOCAL_PLAYERS> pulse_low_{};
    std::array<float, cfg::MAX_LOCAL_PLAYERS> pulse_high_{};
    std::array<float, cfg::MAX_LOCAL_PLAYERS> boost_rumble_{};
};

} // namespace rl
