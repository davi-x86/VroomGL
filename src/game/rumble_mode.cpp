#include "game/rumble_mode.hpp"

#include "physics/physics_world.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

void RumbleMode::Reset(const MatchConfig& cfg, MatchState& state) noexcept {
    rng_state_ = (cfg.random_seed != 0u) ? cfg.random_seed : 0x9E3779B9u;
    for (auto& slot : state.rumble.slots) {
        slot = RumbleCarSlot{};
        slot.recharge_timer = cfg::RUMBLE_RECHARGE_SECONDS;
    }
    active_items_.fill(RumbleItem::None);
    prev_use_item_.fill(false);
}

void RumbleMode::OnGoalReset(MatchState& state, PhysicsWorld& world) noexcept {
    for (auto& slot : state.rumble.slots) {
        slot = RumbleCarSlot{};
        slot.recharge_timer = cfg::RUMBLE_RECHARGE_SECONDS;
    }
    active_items_.fill(RumbleItem::None);
    prev_use_item_.fill(false);

    const uint8_t num_cars = world.NumCars();
    for (uint8_t i = 0; i < num_cars; ++i) {
        CarState& car = world.MutableCar(i);
        car.has_spikes = false;
        car.power_hitter_active = false;
        car.disruptor_active = false;
        car.external_force = Vec3::Zero();
    }

    BallState& ball = world.MutableBall();
    ball.is_frozen = false;
    ball.frozen_timer = 0.0f;
    ball.spiked_by_car_id = -1;
}

RumbleItem RumbleMode::NextRandomItem() noexcept {
    // xorshift32 deterministic PRNG (zero heap allocations)
    uint32_t x = rng_state_;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state_ = x;
    return static_cast<RumbleItem>(1u + (x % 10u));
}

int8_t RumbleMode::FindTargetOpponent(uint8_t car_idx, const PhysicsWorld& world) const noexcept {
    const CarState& self = world.GetCar(car_idx);
    const Vec3 forward = self.orient.ToMat3().Forward();
    const uint8_t num_cars = world.NumCars();

    int8_t best_id = -1;
    float best_score = 1e9f;

    for (uint8_t j = 0; j < num_cars; ++j) {
        if (j == car_idx) {
            continue;
        }
        const CarState& other = world.GetCar(j);
        if (other.team == self.team || other.is_demolished) {
            continue;
        }
        const Vec3 delta = other.pos - self.pos;
        const float dist = delta.Length();
        if (dist >= kTargetCarRange) {
            continue;
        }
        const float in_front_dot = (dist > 1e-3f) ? forward.Dot(delta / dist) : 1.0f;
        const float score = (in_front_dot > 0.2f) ? (dist * 0.7f) : dist;
        if (score < best_score) {
            best_score = score;
            best_id = static_cast<int8_t>(j);
        }
    }

    return best_id;
}

void RumbleMode::RefreshDisruptorFlags(const MatchState& state, PhysicsWorld& world) const noexcept {
    const uint8_t num_cars = world.NumCars();
    for (uint8_t i = 0; i < num_cars; ++i) {
        bool disrupted = false;
        for (uint8_t s = 0; s < num_cars; ++s) {
            const RumbleCarSlot& slot = state.rumble.slots[s];
            if (slot.item_active &&
                active_items_[s] == RumbleItem::Disruptor &&
                slot.target_car_id == static_cast<int8_t>(i) &&
                slot.item_active_timer > 0.0f) {
                disrupted = true;
                break;
            }
        }
        CarState& target_car = world.MutableCar(i);
        target_car.disruptor_active = disrupted;
        if (disrupted) {
            target_car.boost = cfg::CAR_BOOST_MAX;
        }
    }
}

bool RumbleMode::TryActivateItem(
    uint8_t car_idx,
    RumbleCarSlot& slot,
    PhysicsWorld& world) noexcept {
    const RumbleItem item = slot.held_item;
    if (item == RumbleItem::None) {
        return false;
    }

    CarState& car = world.MutableCar(car_idx);
    BallState& ball = world.MutableBall();

    switch (item) {
        case RumbleItem::None:
            return false;

        case RumbleItem::Plunger: {
            if (Vec3::Distance(car.pos, ball.pos) >= kPlungerRange) {
                return false;
            }
            ball.is_frozen = false;
            ball.frozen_timer = 0.0f;
            active_items_[car_idx] = RumbleItem::Plunger;
            slot.active_item = RumbleItem::Plunger;
            slot.item_active = true;
            slot.item_active_timer = kPlungerDuration;
            slot.target_car_id = -1;
            slot.hook_anchor = car.pos;
            return true;
        }

        case RumbleItem::GrapplingHook: {
            if (Vec3::Distance(car.pos, ball.pos) >= kGrappleRange) {
                return false;
            }
            active_items_[car_idx] = RumbleItem::GrapplingHook;
            slot.active_item = RumbleItem::GrapplingHook;
            slot.item_active = true;
            slot.item_active_timer = kGrappleDuration;
            slot.target_car_id = -1;
            slot.hook_anchor = ball.pos;
            return true;
        }

        case RumbleItem::Haymaker: {
            const Vec3 delta = ball.pos - car.pos;
            const float dist = delta.Length();
            if (dist >= kHaymakerRange) {
                return false;
            }
            const Vec3 dir = (dist > 1e-3f)
                ? (delta / dist)
                : car.orient.ToMat3().Forward();

            ball.is_frozen = false;
            ball.frozen_timer = 0.0f;
            if (ball.spiked_by_car_id >= 0 &&
                static_cast<uint8_t>(ball.spiked_by_car_id) < world.NumCars()) {
                world.MutableCar(static_cast<uint8_t>(ball.spiked_by_car_id)).has_spikes = false;
                ball.spiked_by_car_id = -1;
            }
            ball.vel = (ball.vel * 0.25f + dir * kHaymakerImpulse + Vec3{0.0f, 0.0f, 180.0f})
                           .ClampLength(cfg::BALL_MAX_SPEED);
            ball.last_touch_car_id = car_idx;
            ball.last_touch_team = car.team;
            ball.has_been_touched = true;
            active_items_[car_idx] = RumbleItem::None;
            slot.active_item = RumbleItem::None;
            slot.item_active = false;
            slot.item_active_timer = 0.0f;
            slot.target_car_id = -1;
            slot.fx_item = RumbleItem::Haymaker;
            slot.fx_duration = 0.34f;
            slot.fx_timer = 0.34f;
            slot.fx_target_pos = ball.pos;
            slot.fx_target_car_id = -1;
            return true;
        }

        case RumbleItem::Spikes: {
            car.has_spikes = true;
            active_items_[car_idx] = RumbleItem::Spikes;
            slot.active_item = RumbleItem::Spikes;
            slot.item_active = true;
            slot.item_active_timer = kSpikesDuration;
            slot.target_car_id = -1;
            if (ball.spiked_by_car_id < 0 &&
                Vec3::Distance(car.pos, ball.pos) <= cfg::BALL_RADIUS + 120.0f) {
                ball.spiked_by_car_id = static_cast<int8_t>(car_idx);
                ball.is_frozen = false;
                ball.frozen_timer = 0.0f;
                ball.last_touch_car_id = car_idx;
                ball.last_touch_team = car.team;
                ball.has_been_touched = true;
            }
            return true;
        }

        case RumbleItem::Magnetizer: {
            active_items_[car_idx] = RumbleItem::Magnetizer;
            slot.active_item = RumbleItem::Magnetizer;
            slot.item_active = true;
            slot.item_active_timer = kMagnetizerDuration;
            slot.target_car_id = -2; // Sentinel for renderer Magnetizer aura VFX
            return true;
        }

        case RumbleItem::Freeze: {
            ball.is_frozen = true;
            ball.frozen_timer = kFreezeDuration;
            ball.vel = Vec3::Zero();
            ball.ang_vel = Vec3::Zero();
            ball.external_accel = Vec3::Zero();
            if (ball.spiked_by_car_id >= 0 &&
                static_cast<uint8_t>(ball.spiked_by_car_id) < world.NumCars()) {
                CarState& host = world.MutableCar(static_cast<uint8_t>(ball.spiked_by_car_id));
                host.has_spikes = false;
                ball.spiked_by_car_id = -1;

                // Push ball clear of host car's OBB so ResolveCarBallCollision
                // on this tick does not immediately unfreeze the ball.
                const Mat3 host_basis = host.orient.ToMat3();
                const Vec3 host_fwd = host_basis.Forward();
                const Vec3 host_left = host_basis.Left();
                const Vec3 host_up = host_basis.Up();
                const CarHitboxSpec hb = GetCarHitbox(host.body);
                const Vec3 obb_center =
                    host.pos + host_fwd * hb.offset.x + host_up * hb.offset.z;
                const float clear_z =
                    hb.offset.z + hb.size.z * 0.5f + cfg::BALL_RADIUS + 6.0f;
                ball.pos = host.pos + host_fwd * hb.offset.x + host_up * clear_z;

                Vec3 arena_n{};
                float arena_pen = 0.0f;
                if (world.GetArena().ClosestSurfacePoint(ball.pos, cfg::BALL_RADIUS, arena_n, arena_pen)) {
                    ball.pos += arena_n * arena_pen;
                }

                // Verify ball is clear of host OBB (e.g. if ceiling pushed it back down)
                const Vec3 rel = ball.pos - obb_center;
                const Vec3 local{rel.Dot(host_fwd), rel.Dot(host_left), rel.Dot(host_up)};
                const Vec3 half_ext = hb.size * 0.5f;
                const Vec3 clamped{
                    std::clamp(local.x, -half_ext.x, half_ext.x),
                    std::clamp(local.y, -half_ext.y, half_ext.y),
                    std::clamp(local.z, -half_ext.z, half_ext.z)
                };
                const float obb_dist_sq = (local - clamped).LengthSq();
                const float min_clear = cfg::BALL_RADIUS + 4.0f;
                if (obb_dist_sq < min_clear * min_clear) {
                    const Vec3 to_center{-host.pos.x, -host.pos.y, 0.0f};
                    Vec3 side = host_left;
                    if (std::fabs(host_left.Dot(to_center)) > 1e-3f) {
                        side = (host_left.Dot(to_center) >= 0.0f) ? host_left : -host_left;
                    } else {
                        side = to_center.NormalizedSafe(Vec3::UnitX());
                    }
                    side.z = 0.0f;
                    side = side.NormalizedSafe(Vec3::UnitX());

                    ball.pos = obb_center + side * (hb.size.x * 0.5f + cfg::BALL_RADIUS + 8.0f);
                    ball.pos.z = std::max(ball.pos.z, cfg::BALL_RADIUS + 2.0f);
                    if (world.GetArena().ClosestSurfacePoint(ball.pos, cfg::BALL_RADIUS, arena_n, arena_pen)) {
                        ball.pos += arena_n * arena_pen;
                    }
                }
            }
            active_items_[car_idx] = RumbleItem::None;
            slot.active_item = RumbleItem::None;
            slot.item_active = false;
            slot.item_active_timer = 0.0f;
            slot.target_car_id = -1;
            slot.fx_item = RumbleItem::Freeze;
            slot.fx_duration = 0.45f;
            slot.fx_timer = 0.45f;
            slot.fx_target_pos = ball.pos;
            slot.fx_target_car_id = -1;
            return true;
        }

        case RumbleItem::Swapper: {
            const int8_t target_id = FindTargetOpponent(car_idx, world);
            if (target_id < 0) {
                return false;
            }
            CarState& target = world.MutableCar(static_cast<uint8_t>(target_id));
            const Vec3 tmp_pos = car.pos;
            const Quat tmp_orient = car.orient;
            const Vec3 tmp_vel = car.vel;
            const Vec3 tmp_ang_vel = car.ang_vel;
            car.pos = target.pos;
            car.orient = target.orient;
            car.vel = target.vel;
            car.ang_vel = target.ang_vel;
            target.pos = tmp_pos;
            target.orient = tmp_orient;
            target.vel = tmp_vel;
            target.ang_vel = tmp_ang_vel;
            active_items_[car_idx] = RumbleItem::None;
            slot.active_item = RumbleItem::None;
            slot.item_active = false;
            slot.item_active_timer = 0.0f;
            slot.target_car_id = -1;
            slot.fx_item = RumbleItem::Swapper;
            slot.fx_duration = 0.45f;
            slot.fx_timer = 0.45f;
            slot.fx_target_pos = car.pos;
            slot.fx_target_car_id = target_id;
            return true;
        }

        case RumbleItem::Disruptor: {
            const int8_t target_id = FindTargetOpponent(car_idx, world);
            if (target_id < 0) {
                return false;
            }
            world.MutableCar(static_cast<uint8_t>(target_id)).disruptor_active = true;
            active_items_[car_idx] = RumbleItem::Disruptor;
            slot.active_item = RumbleItem::Disruptor;
            slot.item_active = true;
            slot.item_active_timer = kDisruptorDuration;
            slot.target_car_id = target_id;
            return true;
        }

        case RumbleItem::Boot: {
            const int8_t target_id = FindTargetOpponent(car_idx, world);
            if (target_id < 0) {
                return false;
            }
            CarState& target = world.MutableCar(static_cast<uint8_t>(target_id));
            Vec3 away = target.pos - car.pos;
            away.z = 0.0f;
            const Vec3 horiz = away.NormalizedSafe(car.orient.ToMat3().Forward());
            const Vec3 kick_dir = (horiz * 0.82f + Vec3{0.0f, 0.0f, 0.57f}).Normalized();
            target.vel = (target.vel * 0.2f + kick_dir * kBootImpulse)
                             .ClampLength(cfg::CAR_MAX_SPEED);
            target.on_ground = false;
            target.pos.z += 2.0f;
            target.ang_vel += Vec3{2.5f, -3.0f, 4.0f};
            active_items_[car_idx] = RumbleItem::None;
            slot.active_item = RumbleItem::None;
            slot.item_active = false;
            slot.item_active_timer = 0.0f;
            slot.target_car_id = -1;
            slot.fx_item = RumbleItem::Boot;
            slot.fx_duration = 0.34f;
            slot.fx_timer = 0.34f;
            slot.fx_target_pos = target.pos;
            slot.fx_target_car_id = target_id;
            return true;
        }

        case RumbleItem::PowerHitter: {
            car.power_hitter_active = true;
            active_items_[car_idx] = RumbleItem::PowerHitter;
            slot.active_item = RumbleItem::PowerHitter;
            slot.item_active = true;
            slot.item_active_timer = kPowerHitterDuration;
            slot.target_car_id = -1;
            return true;
        }
    }

    return false;
}

void RumbleMode::UpdateActiveItem(
    uint8_t car_idx,
    RumbleCarSlot& slot,
    PhysicsWorld& world,
    float dt) noexcept {
    if (!slot.item_active) {
        active_items_[car_idx] = RumbleItem::None;
        slot.active_item = RumbleItem::None;
        return;
    }

    CarState& car = world.MutableCar(car_idx);
    BallState& ball = world.MutableBall();

    slot.item_active_timer -= dt;
    if (car.is_demolished || slot.item_active_timer <= 1e-5f) {
        slot.item_active = false;
        slot.item_active_timer = 0.0f;
        slot.target_car_id = -1;
        if (active_items_[car_idx] == RumbleItem::Spikes) {
            car.has_spikes = false;
            if (ball.spiked_by_car_id == static_cast<int8_t>(car_idx)) {
                ball.spiked_by_car_id = -1;
            }
        } else if (active_items_[car_idx] == RumbleItem::PowerHitter) {
            car.power_hitter_active = false;
        }
        active_items_[car_idx] = RumbleItem::None;
        slot.active_item = RumbleItem::None;
        return;
    }

    switch (active_items_[car_idx]) {
        case RumbleItem::Plunger: {
            slot.hook_anchor = car.pos;
            if (!ball.is_frozen) {
                const Vec3 to_car = car.pos - ball.pos;
                const float dist = to_car.Length();
                if (dist > 1e-3f) {
                    const Vec3 dir = to_car / dist;
                    const float pull_speed = std::clamp(dist * 3.0f, 1200.0f, 2600.0f);
                    ball.vel = Vec3::Lerp(ball.vel, dir * pull_speed, std::min(1.0f, 8.0f * dt))
                                   .ClampLength(cfg::BALL_MAX_SPEED);
                }
            }
            break;
        }

        case RumbleItem::GrapplingHook: {
            slot.hook_anchor = ball.pos;
            const Vec3 to_ball = ball.pos - car.pos;
            const float dist = to_ball.Length();
            if (dist <= cfg::BALL_RADIUS + 85.0f) {
                slot.item_active = false;
                slot.item_active_timer = 0.0f;
                active_items_[car_idx] = RumbleItem::None;
                slot.active_item = RumbleItem::None;
                return;
            }
            if (dist > 1e-3f) {
                const Vec3 dir = to_ball / dist;
                car.vel = Vec3::Lerp(car.vel, dir * 2100.0f, std::min(1.0f, 14.0f * dt))
                              .ClampLength(cfg::CAR_MAX_SPEED);
                if (car.on_ground && dir.z > 0.12f) {
                    car.on_ground = false;
                }
            }
            break;
        }

        case RumbleItem::Spikes: {
            if (!car.has_spikes) {
                // Detached by PhysicsWorld (e.g., jump/flip)
                slot.item_active = false;
                slot.item_active_timer = 0.0f;
                active_items_[car_idx] = RumbleItem::None;
                slot.active_item = RumbleItem::None;
                return;
            }
            if (ball.spiked_by_car_id < 0 &&
                Vec3::Distance(car.pos, ball.pos) <= cfg::BALL_RADIUS + 120.0f) {
                ball.spiked_by_car_id = static_cast<int8_t>(car_idx);
                ball.is_frozen = false;
                ball.frozen_timer = 0.0f;
                ball.last_touch_car_id = car_idx;
                ball.last_touch_team = car.team;
                ball.has_been_touched = true;
            }
            break;
        }

        case RumbleItem::Magnetizer: {
            if (!ball.is_frozen && ball.spiked_by_car_id < 0) {
                const Vec3 to_car = car.pos - ball.pos;
                const float dist = to_car.Length();
                if (dist < kMagnetizerRange && dist > 1e-3f) {
                    const Vec3 dir = to_car / dist;
                    const float strength =
                        2400.0f * (1.0f - 0.35f * (dist / kMagnetizerRange));
                    ball.vel = (ball.vel + dir * (strength * dt))
                                   .ClampLength(cfg::BALL_MAX_SPEED);
                }
            }
            break;
        }

        case RumbleItem::Disruptor: {
            const uint8_t target_idx = static_cast<uint8_t>(slot.target_car_id);
            if (slot.target_car_id < 0 ||
                target_idx >= world.NumCars() ||
                world.GetCar(target_idx).is_demolished) {
                slot.item_active = false;
                slot.item_active_timer = 0.0f;
                slot.target_car_id = -1;
                active_items_[car_idx] = RumbleItem::None;
                slot.active_item = RumbleItem::None;
            }
            break;
        }

        case RumbleItem::PowerHitter:
            car.power_hitter_active = true;
            break;

        default:
            break;
    }
}

void RumbleMode::PreStep(
    MatchState& state,
    PhysicsWorld& world,
    const std::array<CarInput, cfg::MAX_CARS>& inputs,
    float dt) noexcept {
    if (state.phase != MatchPhase::ActivePlay) {
        return;
    }

    const uint8_t num_cars = world.NumCars();
    for (uint8_t i = 0; i < num_cars; ++i) {
        RumbleCarSlot& slot = state.rumble.slots[i];
        const CarState& car = world.GetCar(i);

        if (slot.fx_timer > 0.0f) {
            slot.fx_timer = std::max(0.0f, slot.fx_timer - dt);
            if (slot.fx_timer <= 0.0f) {
                slot.fx_item = RumbleItem::None;
                slot.fx_target_car_id = -1;
            }
        }

        const bool use_edge = inputs[i].use_item && !prev_use_item_[i];
        prev_use_item_[i] = inputs[i].use_item;

        if (slot.item_active &&
            active_items_[i] == RumbleItem::Spikes &&
            use_edge &&
            world.GetBall().spiked_by_car_id == static_cast<int8_t>(i)) {
            // Pressing use_item again while carrying the ball releases Spikes (1:1 with RL)
            CarState& mut_car = world.MutableCar(i);
            mut_car.has_spikes = false;
            world.MutableBall().spiked_by_car_id = -1;
            slot.item_active = false;
            slot.item_active_timer = 0.0f;
            active_items_[i] = RumbleItem::None;
            slot.active_item = RumbleItem::None;
        }

        if (slot.item_active) {
            UpdateActiveItem(i, slot, world, dt);
        }

        if (slot.held_item == RumbleItem::None && !slot.item_active) {
            slot.recharge_timer -= dt;
            if (slot.recharge_timer <= 1e-5f) {
                slot.recharge_timer = 0.0f;
                slot.held_item = NextRandomItem();
            }
        }

        if (slot.held_item != RumbleItem::None && inputs[i].use_item && !car.is_demolished) {
            if (TryActivateItem(i, slot, world)) {
                slot.held_item = RumbleItem::None;
                slot.recharge_timer = cfg::RUMBLE_RECHARGE_SECONDS;
            }
        }
    }

    RefreshDisruptorFlags(state, world);
}

void RumbleMode::PostStep(MatchState& state, PhysicsWorld& world) noexcept {
    if (state.phase != MatchPhase::ActivePlay) {
        return;
    }

    const StepEvents& ev = world.LastStepEvents();
    const uint8_t num_cars = world.NumCars();
    BallState& ball = world.MutableBall();

    for (uint8_t i = 0; i < num_cars; ++i) {
        RumbleCarSlot& slot = state.rumble.slots[i];
        const CarState& car = world.GetCar(i);

        if (!slot.item_active) {
            continue;
        }

        if (active_items_[i] == RumbleItem::Spikes && !car.has_spikes) {
            // Detached by PhysicsWorld (jump/flip/demo)
            slot.item_active = false;
            slot.item_active_timer = 0.0f;
            active_items_[i] = RumbleItem::None;
            slot.active_item = RumbleItem::None;
            continue;
        }

        for (uint8_t t = 0; t < ev.num_ball_touches; ++t) {
            if (ev.ball_touches[t].car_id != i) {
                continue;
            }
            if (active_items_[i] == RumbleItem::Spikes &&
                car.has_spikes &&
                ball.spiked_by_car_id < 0) {
                ball.spiked_by_car_id = static_cast<int8_t>(i);
                ball.is_frozen = false;
                ball.frozen_timer = 0.0f;
            } else if (active_items_[i] == RumbleItem::GrapplingHook) {
                slot.item_active = false;
                slot.item_active_timer = 0.0f;
                active_items_[i] = RumbleItem::None;
                slot.active_item = RumbleItem::None;
            }
        }
    }
}

} // namespace rl
