#include "render/game_feel.hpp"

#include "math/mat3.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

namespace {

inline void StepDampedSpring(float& value,
                             float& velocity,
                             float target,
                             float omega,
                             float zeta,
                             float dt) noexcept {
    if (omega <= 1e-4f || dt <= 0.0f) {
        value = target;
        velocity = 0.0f;
        return;
    }
    const float z = std::clamp(zeta, 0.25f, 0.995f);
    const float omega_d = omega * std::sqrt(1.0f - z * z);
    const float err = value - target;
    const float decay = std::exp(-z * omega * dt);
    const float cos_d = std::cos(omega_d * dt);
    const float sin_d = std::sin(omega_d * dt);
    const float b = (velocity + z * omega * err) / omega_d;
    const float next_err = decay * (err * cos_d + b * sin_d);
    const float next_vel = decay * ((b * omega_d - err * z * omega) * cos_d -
                                    (err * omega_d + b * z * omega) * sin_d);
    value = target + next_err;
    velocity = next_vel;
}

} // namespace

void GameFeelSystem::Reset() noexcept {
    car_tilts_.fill(Vec2{});
    car_tilt_vels_.fill(Vec2{});
    prev_car_vels_.fill(Vec3{});
    has_prev_car_.fill(false);
    rumbles_.fill(RumbleCommand{});
    pulse_timers_.fill(0.0f);
    pulse_durations_.fill(0.0f);
    pulse_low_.fill(0.0f);
    pulse_high_.fill(0.0f);
    boost_rumble_.fill(0.0f);
}

void GameFeelSystem::Update(float dt,
                            const PhysicsSnapshot& snap,
                            const GameEvents& events,
                            const std::array<CarInput, cfg::MAX_LOCAL_PLAYERS>& human_inputs,
                            uint8_t num_local_players,
                            const std::array<uint8_t, cfg::MAX_LOCAL_PLAYERS>& human_car_ids) noexcept {
    const float clamped_dt = std::isfinite(dt) ? std::clamp(dt, 0.0f, 0.1f) : 0.0f;
    if (clamped_dt <= 1e-6f) {
        return;
    }

    const uint8_t clamped_local = std::min<uint8_t>(
        num_local_players, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));

    std::array<int8_t, cfg::MAX_CARS> car_to_player{};
    car_to_player.fill(-1);
    for (uint8_t p = 0; p < clamped_local; ++p) {
        const uint8_t cid = human_car_ids[p];
        if (cid < cfg::MAX_CARS) {
            car_to_player[cid] = static_cast<int8_t>(p);
        }
    }

    std::array<bool, cfg::MAX_CARS> event_car_boosting{};
    const uint8_t ev_num_cars = std::min<uint8_t>(
        events.num_cars, static_cast<uint8_t>(events.cars.size()));
    for (uint8_t i = 0; i < ev_num_cars; ++i) {
        const uint8_t cid = events.cars[i].car_id;
        if (cid < cfg::MAX_CARS) {
            event_car_boosting[cid] = events.cars[i].is_boosting;
        }
    }

    const bool in_countdown =
        (events.match.phase == MatchPhase::KickoffCountdown ||
         events.match.phase == MatchPhase::OvertimeCountdown);

    // 1. Visual-only car body suspension tilt (Vec2{x = pitch_rad, y = roll_rad})
    const uint8_t num_cars = std::min<uint8_t>(
        snap.num_cars, static_cast<uint8_t>(cfg::MAX_CARS));

    for (uint8_t i = 0; i < num_cars; ++i) {
        const CarState& car = snap.cars[i];
        float target_pitch = 0.0f;
        float target_roll = 0.0f;

        if (car.on_ground && !car.is_demolished) {
            const Mat3 basis = car.orient.ToMat3();
            const float fwd_speed = car.vel.Dot(basis.Forward());
            const float yaw_rate = car.ang_vel.Dot(basis.Up());

            float accel_fwd = 0.0f;
            if (has_prev_car_[i]) {
                const Vec3 dv = car.vel - prev_car_vels_[i];
                if (dv.LengthSq() < (1800.0f * 1800.0f)) {
                    accel_fwd = std::clamp(dv.Dot(basis.Forward()) / clamped_dt, -3500.0f, 3500.0f);
                }
            }

            const int8_t pslot = (car.id < cfg::MAX_CARS) ? car_to_player[car.id] : -1;
            const bool has_human_in = (pslot >= 0 && pslot < static_cast<int8_t>(clamped_local));
            const bool is_boosting =
                !in_countdown &&
                (car.is_boosting ||
                 (car.id < cfg::MAX_CARS && event_car_boosting[car.id]) ||
                 (has_human_in && human_inputs[static_cast<size_t>(pslot)].boost && car.boost > 0.2f));

            // Pitch: positive = nose up (acceleration squat), negative = nose dive (braking/reversing)
            const float phys_pitch = std::clamp(accel_fwd / 1800.0f, -1.0f, 1.0f);
            float input_pitch = is_boosting ? 0.55f : 0.0f;
            if (has_human_in) {
                const float throttle = std::clamp(human_inputs[static_cast<size_t>(pslot)].throttle, -1.0f, 1.0f);
                input_pitch += throttle * 0.45f;
            }
            const float pitch_drive = std::clamp(phys_pitch * 0.70f + input_pitch, -1.0f, 1.0f);
            target_pitch = pitch_drive * kMaxPitchRad;

            // Roll: positive = right wing down (outward suspension roll on left turns), negative = left wing down
            const float lat_g = std::clamp((fwd_speed * yaw_rate) / 2200.0f, -1.0f, 1.0f);
            float input_roll = 0.0f;
            if (has_human_in) {
                const float steer = std::clamp(human_inputs[static_cast<size_t>(pslot)].steer, -1.0f, 1.0f);
                const float speed_factor = std::clamp(fwd_speed / 600.0f, -1.0f, 1.0f);
                input_roll = -steer * speed_factor * 0.40f;
            }
            const float roll_drive = std::clamp(lat_g * 0.85f + input_roll, -1.0f, 1.0f);
            target_roll = roll_drive * kMaxRollRad;

            prev_car_vels_[i] = car.vel;
            has_prev_car_[i] = true;
        } else {
            // Smoothly return to 0 when airborne or demolished
            has_prev_car_[i] = false;
            prev_car_vels_[i] = Vec3{};
        }

        const float omega = (car.on_ground && !car.is_demolished) ? 16.0f : 12.0f;
        const float zeta = (car.on_ground && !car.is_demolished) ? 0.82f : 0.92f;
        StepDampedSpring(car_tilts_[i].x, car_tilt_vels_[i].x, target_pitch, omega, zeta, clamped_dt);
        StepDampedSpring(car_tilts_[i].y, car_tilt_vels_[i].y, target_roll, omega, zeta, clamped_dt);
        car_tilts_[i].x = std::clamp(car_tilts_[i].x, -kMaxPitchRad, kMaxPitchRad);
        car_tilts_[i].y = std::clamp(car_tilts_[i].y, -kMaxRollRad, kMaxRollRad);
    }

    for (uint8_t i = num_cars; i < cfg::MAX_CARS; ++i) {
        car_tilts_[i] = Vec2{};
        car_tilt_vels_[i] = Vec2{};
        prev_car_vels_[i] = Vec3{};
        has_prev_car_[i] = false;
    }

    // 2. Gamepad rumble per local player (0..num_local_players-1)
    auto trigger_pulse = [&](uint8_t p, float low, float high, float duration_sec) noexcept {
        const float cur_env = (pulse_timers_[p] > 0.0f && pulse_durations_[p] > 1e-4f)
                                  ? std::clamp(pulse_timers_[p] / pulse_durations_[p], 0.0f, 1.0f)
                                  : 0.0f;
        const float cur_peak = std::max(pulse_low_[p], pulse_high_[p]) * cur_env;
        const float new_peak = std::max(low, high);
        if (new_peak >= cur_peak || pulse_timers_[p] <= 0.0f) {
            pulse_low_[p] = std::clamp(low, 0.0f, 1.0f);
            pulse_high_[p] = std::clamp(high, 0.0f, 1.0f);
            pulse_durations_[p] = std::clamp(duration_sec, 0.10f, 0.22f);
            pulse_timers_[p] = pulse_durations_[p];
        }
    };

    const uint8_t num_ball_impacts = std::min<uint8_t>(
        events.num_ball_impacts, static_cast<uint8_t>(events.ball_impacts.size()));
    const uint8_t num_world_impacts = std::min<uint8_t>(
        events.num_world_impacts, static_cast<uint8_t>(events.world_impacts.size()));

    for (uint8_t p = 0; p < clamped_local; ++p) {
        pulse_timers_[p] = std::max(0.0f, pulse_timers_[p] - clamped_dt);
        if (pulse_timers_[p] <= 1e-5f) {
            pulse_timers_[p] = 0.0f;
            pulse_durations_[p] = 0.0f;
            pulse_low_[p] = 0.0f;
            pulse_high_[p] = 0.0f;
        }

        const uint8_t cid = human_car_ids[p];

        if (events.goal.scored || events.match.replay_goal_fx_fired) {
            trigger_pulse(p, 0.95f, 0.85f, 0.21f);
        }

        for (uint8_t b = 0; b < num_ball_impacts; ++b) {
            const BallImpactEvent& bi = events.ball_impacts[b];
            if (bi.car_id == cid) {
                const float s = std::clamp((bi.impact_force - 500.0f) / 5500.0f, 0.15f, 1.0f);
                trigger_pulse(p, 0.30f + 0.60f * s, 0.20f + 0.55f * s, 0.11f + 0.06f * s);
            }
        }

        for (uint8_t w = 0; w < num_world_impacts; ++w) {
            const WorldImpactEvent& wi = events.world_impacts[w];
            const bool involves_player =
                (wi.car_id == cid) || (wi.other_car_id == static_cast<int8_t>(cid));
            if (!involves_player) {
                continue;
            }
            if (wi.is_demo) {
                trigger_pulse(p, 1.0f, 0.90f, 0.22f);
            } else if (wi.impact_force > 180.0f) {
                const float s = std::clamp((wi.impact_force - 180.0f) / 2000.0f, 0.12f, 0.85f);
                trigger_pulse(p, 0.22f + 0.55f * s, 0.15f + 0.45f * s, 0.10f + 0.06f * s);
            }
        }

        bool player_boosting = false;
        if (cid < cfg::MAX_CARS && event_car_boosting[cid]) {
            player_boosting = true;
        } else {
            for (uint8_t i = 0; i < num_cars; ++i) {
                if (snap.cars[i].id == cid && !snap.cars[i].is_demolished) {
                    player_boosting = snap.cars[i].is_boosting ||
                                      (!in_countdown && snap.cars[i].boost > 0.2f && human_inputs[p].boost);
                    break;
                }
            }
        }

        if (player_boosting) {
            const float alpha_b = 1.0f - std::exp(-22.0f * clamped_dt);
            boost_rumble_[p] += (1.0f - boost_rumble_[p]) * alpha_b;
        } else {
            // Decays cleanly to 0 within 100ms after boost stops
            boost_rumble_[p] = std::max(0.0f, boost_rumble_[p] - 10.0f * clamped_dt);
        }

        const float env = (pulse_timers_[p] > 0.0f && pulse_durations_[p] > 1e-4f)
                              ? std::clamp(pulse_timers_[p] / pulse_durations_[p], 0.0f, 1.0f)
                              : 0.0f;
        const float low = std::clamp(std::max(pulse_low_[p] * env, boost_rumble_[p] * 0.16f), 0.0f, 1.0f);
        const float high = std::clamp(std::max(pulse_high_[p] * env, boost_rumble_[p] * 0.24f), 0.0f, 1.0f);

        if (low > 0.005f || high > 0.005f) {
            const float rem_s = std::max(pulse_timers_[p], boost_rumble_[p] > 0.005f ? 0.10f : 0.0f);
            rumbles_[p].active = true;
            rumbles_[p].low_freq = static_cast<uint16_t>(std::lround(low * 65535.0f));
            rumbles_[p].high_freq = static_cast<uint16_t>(std::lround(high * 65535.0f));
            rumbles_[p].duration_ms = static_cast<uint32_t>(std::clamp(std::ceil(rem_s * 1000.0f), 40.0f, 220.0f));
        } else {
            rumbles_[p] = RumbleCommand{};
        }
    }

    for (uint8_t p = clamped_local; p < cfg::MAX_LOCAL_PLAYERS; ++p) {
        pulse_timers_[p] = 0.0f;
        pulse_durations_[p] = 0.0f;
        pulse_low_[p] = 0.0f;
        pulse_high_[p] = 0.0f;
        boost_rumble_[p] = 0.0f;
        rumbles_[p] = RumbleCommand{};
    }
}

void GameFeelSystem::ApplyRumble(SDL_GameController* pad, const RumbleCommand& cmd) noexcept {
    if (!pad) {
        return;
    }
    if (cmd.active) {
        (void)SDL_GameControllerRumble(pad, cmd.low_freq, cmd.high_freq, cmd.duration_ms);
    } else {
        (void)SDL_GameControllerRumble(pad, 0, 0, 0);
    }
}

} // namespace rl
