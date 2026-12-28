#include "physics/replay_buffer.hpp"

#include <algorithm>

namespace rl {

void ReplayRingBuffer::Clear() noexcept {
    head_ = 0;
    count_ = 0;
}

void ReplayRingBuffer::Push(const PhysicsSnapshot& snap) noexcept {
    frames_[head_] = snap;
    head_ = (head_ + 1) % cfg::REPLAY_BUFFER_FRAMES;
    if (count_ < cfg::REPLAY_BUFFER_FRAMES) {
        ++count_;
    }
}

const PhysicsSnapshot& ReplayRingBuffer::GetFrame(int32_t chronological_idx) const noexcept {
    if (count_ <= 0) {
        return frames_[0];
    }
    const int32_t clamped = std::clamp(chronological_idx, 0, count_ - 1);
    const int32_t oldest = (head_ - count_ + cfg::REPLAY_BUFFER_FRAMES) % cfg::REPLAY_BUFFER_FRAMES;
    const int32_t idx = (oldest + clamped) % cfg::REPLAY_BUFFER_FRAMES;
    return frames_[idx];
}

} // namespace rl
