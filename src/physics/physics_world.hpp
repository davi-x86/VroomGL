#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"
#include "physics/arena.hpp"
#include "physics/replay_buffer.hpp"

#include <array>
#include <cstdint>

namespace rl {

class PhysicsWorld {
public:
    PhysicsWorld();
    explicit PhysicsWorld(const MatchConfig& cfg);

    void Reset(const MatchConfig& cfg);

    void SetCarInput(uint8_t car_index, const CarInput& input);
    [[nodiscard]] const CarInput& GetCarInput(uint8_t car_index) const;

    void Step(float dt = cfg::DT);

    [[nodiscard]] uint8_t NumCars() const noexcept { return num_cars_; }
    [[nodiscard]] uint32_t TickCount() const noexcept { return tick_count_; }

    [[nodiscard]] CarState& MutableCar(uint8_t car_index);
    [[nodiscard]] const CarState& GetCar(uint8_t car_index) const;

    [[nodiscard]] BallState& MutableBall() noexcept { return ball_; }
    [[nodiscard]] const BallState& GetBall() const noexcept { return ball_; }

    void PlaceCar(
        uint8_t car_index,
        const Vec3& pos,
        const Quat& orient,
        const Vec3& vel = Vec3{},
        const Vec3& ang_vel = Vec3{});

    void PlaceBall(
        const Vec3& pos,
        const Vec3& vel = Vec3{},
        const Vec3& ang_vel = Vec3{});

    void SetBallExternalAccel(const Vec3& accel) noexcept;
    void SetRumbleSnapshotState(const RumbleState& rumble) noexcept { rumble_snapshot_ = rumble; }

    [[nodiscard]] const Arena& GetArena() const noexcept { return arena_; }
    [[nodiscard]] const std::array<BoostPadState, cfg::NUM_BOOST_PADS>& GetBoostPads() const noexcept {
        return boost_pads_;
    }
    [[nodiscard]] std::array<BoostPadState, cfg::NUM_BOOST_PADS>& MutableBoostPads() noexcept {
        return boost_pads_;
    }

    void SyncSnapshots() noexcept {
        curr_snapshot_ = BuildSnapshot();
        prev_snapshot_ = curr_snapshot_;
    }

    [[nodiscard]] const StepEvents& LastStepEvents() const noexcept { return last_events_; }

    [[nodiscard]] const PhysicsSnapshot& CurrentSnapshot() const noexcept { return curr_snapshot_; }
    [[nodiscard]] const PhysicsSnapshot& PreviousSnapshot() const noexcept { return prev_snapshot_; }

    [[nodiscard]] static PhysicsSnapshot InterpolateSnapshot(
        const PhysicsSnapshot& prev,
        const PhysicsSnapshot& curr,
        float alpha);

    [[nodiscard]] const ReplayRingBuffer& ReplayBuffer() const noexcept { return replay_buffer_; }
    void SetReplayRecordingEnabled(bool enabled) noexcept { replay_recording_enabled_ = enabled; }

    [[nodiscard]] uint64_t StateHash() const noexcept;

private:
    [[nodiscard]] PhysicsSnapshot BuildSnapshot() const noexcept;
    void RespawnCar(uint8_t car_index) noexcept;

    Arena arena_{};
    BallState ball_{};
    std::array<CarState, cfg::MAX_CARS> cars_{};
    std::array<CarInput, cfg::MAX_CARS> inputs_{};
    std::array<bool, cfg::MAX_CARS> prev_jump_{};
    std::array<BoostPadState, cfg::NUM_BOOST_PADS> boost_pads_{};

    uint8_t num_cars_ = 2;
    uint32_t tick_count_ = 0;

    StepEvents last_events_{};
    RumbleState rumble_snapshot_{};
    PhysicsSnapshot prev_snapshot_{};
    PhysicsSnapshot curr_snapshot_{};
    ReplayRingBuffer replay_buffer_{};
    bool replay_recording_enabled_ = true;
};

} // namespace rl
