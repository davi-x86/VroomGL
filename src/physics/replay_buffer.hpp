#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"

#include <array>
#include <cstdint>

namespace rl {

class ReplayRingBuffer {
public:
    ReplayRingBuffer() noexcept = default;

    void Clear() noexcept;
    void Push(const PhysicsSnapshot& snap) noexcept;

    [[nodiscard]] int32_t Count() const noexcept { return count_; }
    [[nodiscard]] bool Empty() const noexcept { return count_ == 0; }

    // 0 = oldest retained frame, Count() - 1 = newest frame
    [[nodiscard]] const PhysicsSnapshot& GetFrame(int32_t chronological_idx) const noexcept;

private:
    std::array<PhysicsSnapshot, cfg::REPLAY_BUFFER_FRAMES> frames_{};
    int32_t head_ = 0;
    int32_t count_ = 0;
};

} // namespace rl
