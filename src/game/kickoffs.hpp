#pragma once

#include "core/types.hpp"

#include <array>
#include <cstdint>

namespace rl {

class PhysicsWorld;

enum class KickoffSlot : uint8_t {
    LeftDiagonal = 0,
    RightDiagonal = 1,
    BackLeft = 2,
    BackRight = 3,
    StraightCenter = 4
};

struct KickoffSpawn {
    Vec3 pos{};
    Quat orient = Quat::Identity();
};

// Returns the official symmetric kickoff spawn for a given team and slot.
// Cars sit on the ground (Z = CAR_RESTING_Z) facing (0, 0, 0).
[[nodiscard]] KickoffSpawn GetKickoffSpawn(Team team, KickoffSlot slot) noexcept;

// Returns the 5 standard symmetric kickoff formations mapped for 1v1, 2v2, and 3v3.
// Only the first `team_size` entries (clamped to [1, 3]) are populated.
[[nodiscard]] std::array<KickoffSlot, 3> GetKickoffFormation(
    uint8_t team_size, uint32_t kickoff_index) noexcept;

// Places all cars into symmetric kickoff positions with CAR_BOOST_SPAWN (33.3f),
// resets ball to (0, 0, BALL_RADIUS) with zero velocity/spin, and clears transient
// jump/flip/demo/rumble/touch state on cars and ball.
void SetupKickoff(PhysicsWorld& world, uint8_t team_size, uint32_t kickoff_index) noexcept;

// Heatseeker kickoff formation: all cars spawn facing straight ahead (+/-Y)
// lined up in front of their own goal (Y = +/-3840).
void SetupHeatseekerKickoff(PhysicsWorld& world, uint8_t team_size) noexcept;

} // namespace rl
