#pragma once

#include "core/types.hpp"

#include <array>
#include <cstdint>

namespace rl::nn {

inline constexpr uint32_t kFormatMagic = 0x4E4E4C52u; // "RLNN" little-endian
inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kFormatVersionV2 = 2u;
inline constexpr uint32_t kFormatVersionV3 = 3u;
inline constexpr uint32_t kObsDim = 52u;
inline constexpr uint32_t kObsDimV2 = 64u;
inline constexpr uint32_t kObsDimV3 = 88u;
inline constexpr uint32_t kActLogitsDim = 21u;
inline constexpr uint32_t kActLogitsDimV2 = 90u;
inline constexpr uint32_t kMaxLayers = 6u;
inline constexpr uint32_t kMaxWidth = 256u;

enum class Activation : uint32_t {
    Identity = 0,
    ReLU = 1,
    Tanh = 2
};

struct DenseLayer {
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    bool has_layernorm = false;
    std::array<float, kMaxWidth * kMaxWidth> weight{}; // row-major: [out_dim, in_dim]
    std::array<float, kMaxWidth> bias{};
    std::array<float, kMaxWidth> ln_weight{};
    std::array<float, kMaxWidth> ln_bias{};
};

// Canonical Nexto/RLGym 90-action LookupTable:
//   [0..23]  24 Ground actions (jump=0, pitch=0, roll=0, yaw=steer)
//   [24..41] 18 Jump/Dodge actions (jump=1, yaw=0, steer=0, handbrake=0 -> StepCar uses roll!)
//   [42..89] 48 Aerial actions (jump=0, throttle=boost, handbrake=any_rot)
[[nodiscard]] const std::array<std::array<float, 8>, kActLogitsDimV2>& GetLookupTable90() noexcept;

class NNPolicy {
public:
    NNPolicy() noexcept = default;

    [[nodiscard]] bool LoadFromFile(const char* path) noexcept;
    [[nodiscard]] bool LoadFromMemory(const uint8_t* data, size_t size_bytes) noexcept;

    void Clear() noexcept;

    [[nodiscard]] bool IsLoaded() const noexcept { return loaded_; }
    [[nodiscard]] bool IsV2() const noexcept { return version_ == kFormatVersionV2; }
    [[nodiscard]] bool IsV3() const noexcept { return version_ == kFormatVersionV3; }
    [[nodiscard]] uint32_t Version() const noexcept { return version_; }
    [[nodiscard]] uint32_t ObsDim() const noexcept { return obs_dim_; }
    [[nodiscard]] uint32_t ActLogitsDim() const noexcept { return act_logits_dim_; }
    [[nodiscard]] uint32_t NumLayers() const noexcept { return num_layers_; }
    [[nodiscard]] Activation HiddenActivation() const noexcept { return hidden_activation_; }
    [[nodiscard]] const DenseLayer& Layer(uint32_t idx) const noexcept { return layers_[idx]; }

    // Zero-allocation forward pass (supports v1 obs_52->21, v2 obs_64->90, and v3 obs_88->90).
    [[nodiscard]] bool ForwardLogits(const float* obs, float* out_logits) const noexcept;

    // Zero-allocation forward pass + deterministic greedy action decoding.
    [[nodiscard]] bool Evaluate(const float* obs, CarInput& out_input) const noexcept;

    // Zero-allocation v2 stochastic/temperature sampling (top-p=0.85 when temp > 0, argmax when temp <= 0).
    [[nodiscard]] bool EvaluateV2(
        const float* obs_64,
        float temperature,
        uint32_t& rng_state,
        CarInput& out_input,
        float* out_action_8 = nullptr) const noexcept;

    // Zero-allocation v3 stochastic/temperature sampling (requires version == kFormatVersionV3).
    [[nodiscard]] bool EvaluateV3(
        const float* obs_88,
        float temperature,
        uint32_t& rng_state,
        CarInput& out_input,
        float* out_action_8 = nullptr) const noexcept;

    static void DecodeLogits(const float* logits_21, CarInput& out_input) noexcept;
    static void DecodeActionIndex90(uint32_t action_idx, CarInput& out_input, float* out_action_8 = nullptr) noexcept;

private:
    [[nodiscard]] bool EvaluateLut90(
        const float* obs,
        float temperature,
        uint32_t& rng_state,
        CarInput& out_input,
        float* out_action_8) const noexcept;

    bool loaded_ = false;
    uint32_t version_ = 0;
    uint32_t obs_dim_ = 0;
    uint32_t act_logits_dim_ = 0;
    uint32_t num_layers_ = 0;
    Activation hidden_activation_ = Activation::ReLU;
    std::array<DenseLayer, kMaxLayers> layers_{};
};

} // namespace rl::nn
