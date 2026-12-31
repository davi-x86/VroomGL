#include "physics/physics_world.hpp"

#include "physics/ball_physics.hpp"
#include "physics/boost_pads.hpp"
#include "physics/car_physics.hpp"
#include "physics/collision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rl {

namespace {

constexpr float kHalfPi = 1.5707963267948966f;

inline void HashBytes(uint64_t& h, const void* data, size_t len) noexcept {
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= bytes[i];
        h *= kFnvPrime;
    }
}

template <typename T>
inline void HashScalar(uint64_t& h, T val) noexcept {
    HashBytes(h, &val, sizeof(T));
}

inline void HashFloat(uint64_t& h, float v) noexcept {
    if (v == 0.0f) {
        v = 0.0f; // Canonicalize -0.0f
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    HashScalar(h, bits);
}

inline void HashVec3(uint64_t& h, const Vec3& v) noexcept {
    HashFloat(h, v.x);
    HashFloat(h, v.y);
    HashFloat(h, v.z);
}

inline void HashQuat(uint64_t& h, const Quat& q) noexcept {
    HashFloat(h, q.x);
    HashFloat(h, q.y);
    HashFloat(h, q.z);
    HashFloat(h, q.w);
}

} // namespace

PhysicsWorld::PhysicsWorld() {
    Reset(MatchConfig{});
}

PhysicsWorld::PhysicsWorld(const MatchConfig& cfg) {
    Reset(cfg);
}

void PhysicsWorld::Reset(const MatchConfig& cfg) {
    const bool is_freeplay = (cfg.mode == GameMode::FreePlay);
    const uint8_t team_sz = is_freeplay ? 1 : std::clamp<uint8_t>(cfg.team_size, 1, 3);
    num_cars_ = is_freeplay ? 1 : static_cast<uint8_t>(team_sz * 2);
    tick_count_ = 0;
    last_events_ = StepEvents{};
    rumble_snapshot_ = RumbleState{};
    replay_buffer_.Clear();

    ball_ = BallState{};
    ball_.is_beach_ball = (cfg.mode == GameMode::BeachBall);
    ball_.pos = Vec3{0.0f, 0.0f, EffectiveBallRadius(ball_)};

    InitDefaultBoostPads(boost_pads_);

    for (uint8_t i = 0; i < cfg::MAX_CARS; ++i) {
        cars_[i] = CarState{};
        inputs_[i] = CarInput{};
        prev_jump_[i] = false;

        const bool is_blue = is_freeplay ? (cfg.freeplay.player_team == Team::Blue) : (i < team_sz);
        const uint8_t slot = is_blue ? i : static_cast<uint8_t>(is_freeplay ? 0 : (i - team_sz));
        cars_[i].id = i;
        cars_[i].team = is_blue ? Team::Blue : Team::Orange;
        cars_[i].is_human = (i == 0);
        cars_[i].boost = (is_freeplay && cfg.freeplay.boost_mode == TrainingBoostMode::Unlimited)
                             ? cfg::CAR_BOOST_MAX
                             : cfg::CAR_BOOST_SPAWN;

        if (i < num_cars_) {
            if (is_freeplay) {
                const float y = is_blue ? -2048.0f : 2048.0f;
                const float yaw = is_blue ? kHalfPi : -kHalfPi;
                cars_[i].pos = Vec3{0.0f, y, cfg::CAR_RESTING_Z};
                cars_[i].orient = Quat::FromEuler(0.0f, yaw, 0.0f);
            } else {
                const float x_sign = (slot % 2 == 0) ? -1.0f : 1.0f;
                const float x = (slot == 2) ? 0.0f : x_sign * 2048.0f;
                const float y = is_blue ? (-3072.0f - slot * 300.0f) : (3072.0f + slot * 300.0f);
                const float yaw = is_blue ? kHalfPi : -kHalfPi;
                cars_[i].pos = Vec3{x, y, cfg::CAR_RESTING_Z};
                cars_[i].orient = Quat::FromEuler(0.0f, yaw, 0.0f);
            }
        }
    }

    curr_snapshot_ = BuildSnapshot();
    prev_snapshot_ = curr_snapshot_;
}

void PhysicsWorld::SetCarInput(uint8_t car_index, const CarInput& input) {
    if (car_index < num_cars_) {
        inputs_[car_index] = input;
    }
}

const CarInput& PhysicsWorld::GetCarInput(uint8_t car_index) const {
    const uint8_t idx = std::min<uint8_t>(car_index, cfg::MAX_CARS - 1);
    return inputs_[idx];
}

CarState& PhysicsWorld::MutableCar(uint8_t car_index) {
    const uint8_t idx = std::min<uint8_t>(car_index, cfg::MAX_CARS - 1);
    return cars_[idx];
}

const CarState& PhysicsWorld::GetCar(uint8_t car_index) const {
    const uint8_t idx = std::min<uint8_t>(car_index, cfg::MAX_CARS - 1);
    return cars_[idx];
}

void PhysicsWorld::PlaceCar(
    uint8_t car_index,
    const Vec3& pos,
    const Quat& orient,
    const Vec3& vel,
    const Vec3& ang_vel) {
    if (car_index >= cfg::MAX_CARS) {
        return;
    }
    CarState& car = cars_[car_index];
    car.pos = pos;
    car.orient = orient.Normalized();
    car.vel = vel;
    car.ang_vel = ang_vel;
    car.is_demolished = false;
    car.demo_timer = 0.0f;
    car.bump_cooldown_timer = 0.0f;
    car.bump_air_timer = 0.0f;
    car.ball_hit_extra_cooldown = 0.0f;
    car.last_bumped_car_id = -1;
    car.is_supersonic = (vel.Length() >= cfg::CAR_SUPERSONIC_ENTER);
    car.supersonic_timer = 0.0f;
    car.is_boosting = false;
    car.boosting_timer = 0.0f;
    car.is_jumping = false;
    car.jump_timer = 0.0f;
    car.has_jumped = false;
    car.has_double_jumped = false;
    car.has_flipped = false;
    car.air_time_since_jump = 0.0f;
    car.flip_timer = 0.0f;
    car.flip_dir = Vec3::Zero();
    car.has_world_contact = false;
    car.world_contact_normal = Vec3::Zero();
    car.is_auto_flipping = false;
    car.auto_flip_timer = 0.0f;
    car.auto_flip_torque_scale = 0.0f;
    car.handbrake_val = 0.0f;
    car.wheels_on_ball = false;
    car.external_force = Vec3::Zero();
    prev_jump_[car_index] = false;

    Vec3 n{};
    const Vec3 up = car.orient.RotateVec(Vec3::UnitZ());
    Vec3 hit_pt{};
    float hit_dist = 0.0f;
    car.on_ground = arena_.Raycast(car.pos, -up, 28.0f, hit_pt, n, hit_dist);
    car.wheels_on_ground = car.on_ground ? 4 : 0;

    curr_snapshot_ = BuildSnapshot();
}

void PhysicsWorld::PlaceBall(const Vec3& pos, const Vec3& vel, const Vec3& ang_vel) {
    ball_.pos = pos;
    ball_.vel = vel;
    ball_.ang_vel = ang_vel;
    ball_.is_frozen = false;
    ball_.frozen_timer = 0.0f;
    ball_.spiked_by_car_id = -1;
    ball_.is_exploded = false;
    curr_snapshot_ = BuildSnapshot();
}

void PhysicsWorld::SetBallExternalAccel(const Vec3& accel) noexcept {
    ball_.external_accel = accel;
}

void PhysicsWorld::RespawnCar(uint8_t car_index) noexcept {
    CarState& car = cars_[car_index];
    const bool is_blue = (car.team == Team::Blue);
    // Official RocketSim CAR_RESPAWN_LOCATIONS_SOCCAR: {-2304, -2688, +2304, +2688} at Y=+-4608, Z=36
    constexpr std::array<float, 4> kRespawnXs = {-2304.0f, -2688.0f, 2304.0f, 2688.0f};
    const float y = is_blue ? -4608.0f : 4608.0f;
    const float yaw = is_blue ? kHalfPi : -kHalfPi;

    const size_t start_slot = static_cast<size_t>((tick_count_ + car_index * 3u) % 4u);
    float best_x = kRespawnXs[start_slot];
    float best_min_dist_sq = -1.0f;
    for (size_t s = 0; s < 4; ++s) {
        const float cand_x = kRespawnXs[(start_slot + s) % 4u];
        const Vec3 cand_pos{cand_x, y, cfg::CAR_RESPAWN_Z};
        float min_d2 = 1e30f;
        for (uint8_t j = 0; j < num_cars_; ++j) {
            if (j == car_index || cars_[j].is_demolished) {
                continue;
            }
            min_d2 = std::min(min_d2, Vec3::DistanceSq(cand_pos, cars_[j].pos));
        }
        if (min_d2 > 320.0f * 320.0f) {
            best_x = cand_x;
            break;
        }
        if (min_d2 > best_min_dist_sq) {
            best_min_dist_sq = min_d2;
            best_x = cand_x;
        }
    }

    car.pos = Vec3{best_x, y, cfg::CAR_RESPAWN_Z};
    car.orient = Quat::FromEuler(0.0f, yaw, 0.0f);
    car.vel = Vec3::Zero();
    car.ang_vel = Vec3::Zero();
    car.boost = cfg::CAR_BOOST_SPAWN;
    car.is_demolished = false;
    car.demo_timer = 0.0f;
    car.bump_cooldown_timer = 0.0f;
    car.bump_air_timer = 0.0f;
    car.ball_hit_extra_cooldown = 0.0f;
    car.last_bumped_car_id = -1;
    car.is_supersonic = false;
    car.supersonic_timer = 0.0f;
    car.is_boosting = false;
    car.boosting_timer = 0.0f;
    car.on_ground = false;
    car.wheels_on_ground = 0;
    car.wheels_on_ball = false;
    car.is_jumping = false;
    car.jump_timer = 0.0f;
    car.has_jumped = false;
    car.has_double_jumped = false;
    car.has_flipped = false;
    car.air_time_since_jump = 0.0f;
    car.flip_timer = 0.0f;
    car.flip_dir = Vec3::Zero();
    car.has_world_contact = false;
    car.world_contact_normal = Vec3::Zero();
    car.is_auto_flipping = false;
    car.auto_flip_timer = 0.0f;
    car.auto_flip_torque_scale = 0.0f;
    car.handbrake_val = 0.0f;
    car.has_spikes = false;
    car.external_force = Vec3::Zero();
    prev_jump_[car_index] = false;
}

void PhysicsWorld::Step(float dt) {
    prev_snapshot_ = curr_snapshot_;
    last_events_ = StepEvents{};
    ++tick_count_;

    if (dt <= 0.0f) {
        return;
    }

    // 1. Update demolished respawn timers
    for (uint8_t i = 0; i < num_cars_; ++i) {
        CarState& car = cars_[i];
        if (car.is_demolished) {
            car.demo_timer -= dt;
            if (car.demo_timer <= 0.0f) {
                RespawnCar(i);
            }
        }
    }

    // 2. Check spike detachment if host jumped, lost spikes, or was demolished
    if (!ball_.is_exploded) {
        if (ball_.spiked_by_car_id >= 0 && ball_.spiked_by_car_id < static_cast<int8_t>(num_cars_)) {
            CarState& host = cars_[ball_.spiked_by_car_id];
            const bool jump_triggered = inputs_[host.id].jump && !prev_jump_[host.id];
            if (host.is_demolished || !host.has_spikes || jump_triggered) {
                ball_.spiked_by_car_id = -1;
                host.has_spikes = false;
                ball_.vel = host.vel + host.orient.RotateVec(Vec3{0.0f, 0.0f, 180.0f});
            }
        } else if (ball_.spiked_by_car_id >= static_cast<int8_t>(num_cars_)) {
            ball_.spiked_by_car_id = -1;
        }
    }

    // 3. Step cars
    for (uint8_t i = 0; i < num_cars_; ++i) {
        StepCar(cars_[i], inputs_[i], prev_jump_[i], arena_, ball_, dt);
        prev_jump_[i] = inputs_[i].jump;
    }

    // 4. Step ball (or lock onto spike host; skipped once ball has exploded post-goal)
    if (!ball_.is_exploded) {
        if (ball_.spiked_by_car_id >= 0 && ball_.spiked_by_car_id < static_cast<int8_t>(num_cars_)) {
            const CarState& host = cars_[ball_.spiked_by_car_id];
            ball_.pos = host.pos + host.orient.RotateVec(Vec3{45.0f, 0.0f, 95.0f});
            ball_.vel = host.vel;
            ball_.ang_vel = host.ang_vel;
            ball_.orient = host.orient;
            ball_.is_frozen = false;
            ball_.frozen_timer = 0.0f;
            ResolveBallArenaCollision(ball_, arena_, &last_events_);
        } else {
            StepBall(ball_, arena_, dt, &last_events_);
        }
    }

    // 5. Iterative Car-Ball, Ball-Arena, Car-Car, Car-Arena resolution (handles pinches & demos)
    for (uint8_t i = 0; i < num_cars_; ++i) {
        cars_[i].has_world_contact = false;
    }
    ResolveWorldCollisions(cars_, num_cars_, ball_, arena_, last_events_);

    // 6. Step boost pads
    StepBoostPads(boost_pads_, cars_, num_cars_, dt, last_events_);

    // 7. Goal detection (skipped once ball has already exploded post-goal)
    if (!ball_.is_exploded) {
        Team scorer = Team::Blue;
        if (arena_.IsInsideGoal(ball_.pos, EffectiveBallRadius(ball_), scorer)) {
            last_events_.goal_scored = true;
            last_events_.scoring_team = scorer;
        }
    }

    // 8. Snapshot & replay ring buffer
    curr_snapshot_ = BuildSnapshot();
    if (replay_recording_enabled_) {
        replay_buffer_.Push(curr_snapshot_);
    }
}

PhysicsSnapshot PhysicsWorld::BuildSnapshot() const noexcept {
    PhysicsSnapshot snap{};
    snap.tick = tick_count_;
    snap.ball = ball_;
    snap.num_cars = num_cars_;
    for (uint8_t i = 0; i < num_cars_; ++i) {
        snap.cars[i] = cars_[i];
    }
    uint64_t mask = 0;
    for (size_t i = 0; i < boost_pads_.size(); ++i) {
        if (boost_pads_[i].is_active) {
            mask |= (uint64_t{1} << i);
        }
    }
    snap.boost_pad_active_mask = mask;
    snap.rumble = rumble_snapshot_;
    return snap;
}

PhysicsSnapshot PhysicsWorld::InterpolateSnapshot(
    const PhysicsSnapshot& prev,
    const PhysicsSnapshot& curr,
    float alpha) {
    const float t = std::clamp(alpha, 0.0f, 1.0f);
    PhysicsSnapshot out = (t >= 0.5f) ? curr : prev;

    out.ball.pos = Vec3::Lerp(prev.ball.pos, curr.ball.pos, t);
    out.ball.vel = Vec3::Lerp(prev.ball.vel, curr.ball.vel, t);
    out.ball.ang_vel = Vec3::Lerp(prev.ball.ang_vel, curr.ball.ang_vel, t);
    out.ball.orient = Quat::Slerp(prev.ball.orient, curr.ball.orient, t);

    const uint8_t count = std::min(prev.num_cars, curr.num_cars);
    for (uint8_t i = 0; i < count; ++i) {
        out.cars[i].pos = Vec3::Lerp(prev.cars[i].pos, curr.cars[i].pos, t);
        out.cars[i].vel = Vec3::Lerp(prev.cars[i].vel, curr.cars[i].vel, t);
        out.cars[i].ang_vel = Vec3::Lerp(prev.cars[i].ang_vel, curr.cars[i].ang_vel, t);
        out.cars[i].orient = Quat::Slerp(prev.cars[i].orient, curr.cars[i].orient, t);
        out.cars[i].boost = prev.cars[i].boost + (curr.cars[i].boost - prev.cars[i].boost) * t;
    }

    return out;
}

uint64_t PhysicsWorld::StateHash() const noexcept {
    uint64_t h = 14695981039346656037ULL; // FNV-1a 64-bit offset basis

    HashScalar(h, tick_count_);
    HashScalar(h, num_cars_);

    // Canonical BallState fields
    HashVec3(h, ball_.pos);
    HashVec3(h, ball_.vel);
    HashVec3(h, ball_.ang_vel);
    HashQuat(h, ball_.orient);
    HashVec3(h, ball_.external_accel);
    HashScalar(h, ball_.last_touch_car_id);
    HashScalar(h, static_cast<uint8_t>(ball_.last_touch_team));
    HashScalar(h, static_cast<uint8_t>(ball_.has_been_touched ? 1 : 0));
    HashScalar(h, static_cast<uint8_t>(ball_.is_frozen ? 1 : 0));
    HashFloat(h, ball_.frozen_timer);
    HashScalar(h, ball_.spiked_by_car_id);

    // Canonical CarState fields
    for (uint8_t i = 0; i < num_cars_; ++i) {
        const CarState& c = cars_[i];
        HashScalar(h, c.id);
        HashScalar(h, static_cast<uint8_t>(c.team));
        HashScalar(h, static_cast<uint8_t>(c.is_human ? 1 : 0));
        HashScalar(h, static_cast<uint8_t>(c.is_demolished ? 1 : 0));
        HashVec3(h, c.pos);
        HashVec3(h, c.vel);
        HashVec3(h, c.ang_vel);
        HashQuat(h, c.orient);
        HashFloat(h, c.boost);
        HashFloat(h, c.demo_timer);
        HashFloat(h, c.supersonic_timer);
        HashScalar(h, static_cast<uint8_t>(c.is_supersonic ? 1 : 0));
        HashScalar(h, static_cast<uint8_t>(c.on_ground ? 1 : 0));
        HashScalar(h, c.wheels_on_ground);
        HashScalar(h, static_cast<uint8_t>(c.wheels_on_ball ? 1 : 0));
        HashScalar(h, static_cast<uint8_t>(c.is_jumping ? 1 : 0));
        HashFloat(h, c.jump_timer);
        HashScalar(h, static_cast<uint8_t>(c.has_jumped ? 1 : 0));
        HashScalar(h, static_cast<uint8_t>(c.has_double_jumped ? 1 : 0));
        HashScalar(h, static_cast<uint8_t>(c.has_flipped ? 1 : 0));
        HashFloat(h, c.air_time_since_jump);
        HashFloat(h, c.flip_timer);
        HashVec3(h, c.flip_dir);
        HashScalar(h, static_cast<uint8_t>(c.has_world_contact ? 1 : 0));
        HashVec3(h, c.world_contact_normal);
        HashScalar(h, static_cast<uint8_t>(c.is_auto_flipping ? 1 : 0));
        HashFloat(h, c.auto_flip_timer);
        HashFloat(h, c.auto_flip_torque_scale);
        HashFloat(h, c.handbrake_val);
        HashScalar(h, static_cast<uint8_t>(c.has_spikes ? 1 : 0));
        HashScalar(h, static_cast<uint8_t>(c.power_hitter_active ? 1 : 0));
        HashScalar(h, static_cast<uint8_t>(c.disruptor_active ? 1 : 0));
        HashVec3(h, c.external_force);
    }

    // Canonical BoostPadState fields
    for (const BoostPadState& p : boost_pads_) {
        HashScalar(h, static_cast<uint8_t>(p.is_active ? 1 : 0));
        HashFloat(h, p.cooldown_timer);
    }

    return h;
}

} // namespace rl
