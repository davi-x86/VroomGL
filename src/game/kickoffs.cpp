#include "game/kickoffs.hpp"

#include "core/constants.hpp"
#include "physics/ball_physics.hpp"
#include "physics/physics_world.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

namespace {

[[nodiscard]] Vec3 BlueSlotPositionXY(KickoffSlot slot) noexcept {
    switch (slot) {
        case KickoffSlot::LeftDiagonal:
            return {-2048.0f, -2560.0f, cfg::CAR_RESTING_Z};
        case KickoffSlot::RightDiagonal:
            return {2048.0f, -2560.0f, cfg::CAR_RESTING_Z};
        case KickoffSlot::BackLeft:
            return {-256.0f, -3840.0f, cfg::CAR_RESTING_Z};
        case KickoffSlot::BackRight:
            return {256.0f, -3840.0f, cfg::CAR_RESTING_Z};
        case KickoffSlot::StraightCenter:
            return {0.0f, -4608.0f, cfg::CAR_RESTING_Z};
    }
    return {0.0f, -4608.0f, cfg::CAR_RESTING_Z};
}

[[nodiscard]] float BlueSlotYaw(KickoffSlot slot) noexcept {
    constexpr float kQuarterPi = 0.7853981633974483f; // pi / 4
    constexpr float kHalfPi = 1.5707963267948966f;    // pi / 2
    switch (slot) {
        case KickoffSlot::LeftDiagonal:
            return kQuarterPi;         // 45 deg (official RL CAR_SPAWN_LOCATIONS_SOCCAR)
        case KickoffSlot::RightDiagonal:
            return 3.0f * kQuarterPi;  // 135 deg
        case KickoffSlot::BackLeft:
        case KickoffSlot::BackRight:
        case KickoffSlot::StraightCenter:
            return kHalfPi;            // 90 deg straight north
    }
    return kHalfPi;
}

} // namespace

KickoffSpawn GetKickoffSpawn(Team team, KickoffSlot slot) noexcept {
    constexpr float kPi = 3.1415926535897932f;
    Vec3 pos = BlueSlotPositionXY(slot);
    float yaw = BlueSlotYaw(slot);
    if (team == Team::Orange) {
        pos.x = -pos.x;
        pos.y = -pos.y;
        yaw -= kPi;
    }
    return KickoffSpawn{pos, Quat::FromEuler(0.0f, yaw, 0.0f)};
}

std::array<KickoffSlot, 3> GetKickoffFormation(
    uint8_t team_size, uint32_t kickoff_index) noexcept {
    const uint32_t idx = kickoff_index % 5u;
    const uint8_t size = std::clamp<uint8_t>(team_size, 1, 3);

    if (size == 1) {
        static constexpr std::array<KickoffSlot, 5> kFormations1v1 = {
            KickoffSlot::LeftDiagonal,
            KickoffSlot::RightDiagonal,
            KickoffSlot::BackLeft,
            KickoffSlot::BackRight,
            KickoffSlot::StraightCenter
        };
        return {kFormations1v1[idx], kFormations1v1[idx], kFormations1v1[idx]};
    }

    if (size == 2) {
        static constexpr std::array<std::array<KickoffSlot, 2>, 5> kFormations2v2 = {{
            {KickoffSlot::LeftDiagonal, KickoffSlot::RightDiagonal},
            {KickoffSlot::LeftDiagonal, KickoffSlot::StraightCenter},
            {KickoffSlot::RightDiagonal, KickoffSlot::StraightCenter},
            {KickoffSlot::BackLeft, KickoffSlot::BackRight},
            {KickoffSlot::LeftDiagonal, KickoffSlot::BackRight}
        }};
        const auto& f = kFormations2v2[idx];
        return {f[0], f[1], f[1]};
    }

    static constexpr std::array<std::array<KickoffSlot, 3>, 5> kFormations3v3 = {{
        {KickoffSlot::LeftDiagonal, KickoffSlot::RightDiagonal, KickoffSlot::StraightCenter},
        {KickoffSlot::LeftDiagonal, KickoffSlot::BackRight, KickoffSlot::StraightCenter},
        {KickoffSlot::RightDiagonal, KickoffSlot::BackLeft, KickoffSlot::StraightCenter},
        {KickoffSlot::LeftDiagonal, KickoffSlot::BackLeft, KickoffSlot::BackRight},
        {KickoffSlot::RightDiagonal, KickoffSlot::BackLeft, KickoffSlot::BackRight}
    }};
    return kFormations3v3[idx];
}

void SetupKickoff(PhysicsWorld& world, uint8_t team_size, uint32_t kickoff_index) noexcept {
    const uint8_t clamped_team_size = std::clamp<uint8_t>(team_size, 1, 3);
    const auto formation = GetKickoffFormation(clamped_team_size, kickoff_index);

    uint8_t blue_idx = 0;
    uint8_t orange_idx = 0;
    const uint8_t num_cars = world.NumCars();

    for (uint8_t i = 0; i < num_cars; ++i) {
        CarState& car = world.MutableCar(i);
        const uint8_t slot_idx = (car.team == Team::Blue)
            ? std::min<uint8_t>(blue_idx++, 2)
            : std::min<uint8_t>(orange_idx++, 2);
        const KickoffSpawn spawn = GetKickoffSpawn(car.team, formation[slot_idx]);

        car.is_demolished = false;
        car.demo_timer = 0.0f;
        car.bump_cooldown_timer = 0.0f;
        car.bump_air_timer = 0.0f;
        car.ball_hit_extra_cooldown = 0.0f;
        car.last_bumped_car_id = -1;
        car.boost = cfg::CAR_BOOST_SPAWN;
        car.supersonic_timer = 0.0f;
        car.is_supersonic = false;
        car.is_boosting = false;
        car.boosting_timer = 0.0f;
        car.on_ground = true;
        car.wheels_on_ground = 4;
        car.wheels_on_ball = false;
        for (auto& w : car.wheels) {
            w.in_contact = true;
            w.contact_point = spawn.pos;
            w.contact_normal = Vec3::UnitZ();
            w.suspension_compression = 0.5f;
        }

        car.is_jumping = false;
        car.jump_timer = 0.0f;
        car.has_jumped = false;
        car.has_double_jumped = false;
        car.has_flipped = false;
        car.air_time_since_jump = 0.0f;
        car.flip_timer = 0.0f;
        car.flip_dir = Vec3::Zero();

        car.has_spikes = false;
        car.power_hitter_active = false;
        car.disruptor_active = false;
        car.external_force = Vec3::Zero();

        world.PlaceCar(i, spawn.pos, spawn.orient, Vec3::Zero(), Vec3::Zero());
    }

    BallState& ball = world.MutableBall();
    ball.has_been_touched = false;
    ball.last_touch_car_id = 0;
    ball.last_touch_team = Team::Blue;
    ball.is_frozen = false;
    ball.frozen_timer = 0.0f;
    ball.spiked_by_car_id = -1;
    ball.is_exploded = false;

    world.PlaceBall(Vec3{0.0f, 0.0f, EffectiveBallRadius(ball)}, Vec3::Zero(), Vec3::Zero());
    world.SetBallExternalAccel(Vec3::Zero());
}

void SetupHeatseekerKickoff(PhysicsWorld& world, uint8_t team_size) noexcept {
    // Authentic Heatseeker kickoff: every car lines up straight ahead facing the opponent goal.
    constexpr float kHalfPi = 1.5707963267948966f;
    const uint8_t size = std::clamp<uint8_t>(team_size, 1, 3);

    std::array<float, 3> lanes{0.0f, 0.0f, 0.0f};
    if (size == 1) {
        lanes = {0.0f, 0.0f, 0.0f};
    } else if (size == 2) {
        lanes = {-1000.0f, 1000.0f, 0.0f};
    } else {
        lanes = {-1024.0f, 0.0f, 1024.0f};
    }

    uint8_t blue_idx = 0;
    uint8_t orange_idx = 0;
    const uint8_t num_cars = world.NumCars();

    for (uint8_t i = 0; i < num_cars; ++i) {
        CarState& car = world.MutableCar(i);
        const bool is_blue = (car.team == Team::Blue);
        const uint8_t slot_idx = is_blue
            ? std::min<uint8_t>(blue_idx++, 2)
            : std::min<uint8_t>(orange_idx++, 2);

        const float x = is_blue ? lanes[slot_idx] : -lanes[slot_idx];
        const float y = is_blue ? -3840.0f : 3840.0f;
        const Vec3 pos{x, y, cfg::CAR_RESTING_Z};
        const Quat orient = Quat::FromEuler(0.0f, is_blue ? kHalfPi : -kHalfPi, 0.0f);

        car.is_demolished = false;
        car.demo_timer = 0.0f;
        car.bump_cooldown_timer = 0.0f;
        car.bump_air_timer = 0.0f;
        car.ball_hit_extra_cooldown = 0.0f;
        car.last_bumped_car_id = -1;
        car.boost = cfg::CAR_BOOST_SPAWN;
        car.supersonic_timer = 0.0f;
        car.is_supersonic = false;
        car.is_boosting = false;
        car.boosting_timer = 0.0f;
        car.on_ground = true;
        car.wheels_on_ground = 4;
        car.wheels_on_ball = false;
        for (auto& w : car.wheels) {
            w.in_contact = true;
            w.contact_point = pos;
            w.contact_normal = Vec3::UnitZ();
            w.suspension_compression = 0.5f;
        }

        car.is_jumping = false;
        car.jump_timer = 0.0f;
        car.has_jumped = false;
        car.has_double_jumped = false;
        car.has_flipped = false;
        car.air_time_since_jump = 0.0f;
        car.flip_timer = 0.0f;
        car.flip_dir = Vec3::Zero();

        car.has_spikes = false;
        car.power_hitter_active = false;
        car.disruptor_active = false;
        car.external_force = Vec3::Zero();

        world.PlaceCar(i, pos, orient, Vec3::Zero(), Vec3::Zero());
    }

    BallState& ball = world.MutableBall();
    ball.has_been_touched = false;
    ball.last_touch_car_id = 0;
    ball.last_touch_team = Team::Blue;
    ball.is_frozen = false;
    ball.frozen_timer = 0.0f;
    ball.spiked_by_car_id = -1;
    ball.is_exploded = false;

    world.PlaceBall(Vec3{0.0f, 0.0f, EffectiveBallRadius(ball)}, Vec3::Zero(), Vec3::Zero());
    world.SetBallExternalAccel(Vec3::Zero());
}

} // namespace rl
