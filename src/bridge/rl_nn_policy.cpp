#include "bridge/rl_nn_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace rl::nn {

namespace {

[[nodiscard]] inline uint32_t ReadU32LE(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

[[nodiscard]] inline float ReadF32LE(const uint8_t* p) noexcept {
    const uint32_t bits = ReadU32LE(p);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

[[nodiscard]] inline float ApplyActivation(float x, Activation act) noexcept {
    switch (act) {
        case Activation::Identity:
            return x;
        case Activation::ReLU:
            return x > 0.0f ? x : 0.0f;
        case Activation::Tanh:
            return std::tanh(x);
    }
    return x;
}

[[nodiscard]] inline float ArgmaxAxis3(const float* logits) noexcept {
    int best_idx = 0;
    float best_val = logits[0];
    if (logits[1] > best_val) {
        best_val = logits[1];
        best_idx = 1;
    }
    if (logits[2] > best_val) {
        best_idx = 2;
    }
    static constexpr float kAxisMap[3] = {-1.0f, 0.0f, 1.0f};
    return kAxisMap[best_idx];
}

[[nodiscard]] inline float XorShift32Unit(uint32_t& state) noexcept {
    uint32_t x = (state != 0u) ? state : 0x9E3779B9u;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    state = x;
    return static_cast<float>(x >> 8u) * (1.0f / 16777216.0f);
}

[[nodiscard]] std::array<std::array<float, 8>, kActLogitsDimV2> BuildLookupTable90() noexcept {
    std::array<std::array<float, 8>, kActLogitsDimV2> tbl{};
    uint32_t idx = 0u;
    constexpr float kBins[3] = {-1.0f, 0.0f, 1.0f};

    // 1. 24 Ground actions: (throttle, steer, boost, handbrake)
    // Skip boost=1 when throttle != 1 (36 - 12 = 24)
    for (float throttle : kBins) {
        for (float steer : kBins) {
            for (int boost = 0; boost <= 1; ++boost) {
                for (int hb = 0; hb <= 1; ++hb) {
                    if (boost == 1 && throttle != 1.0f) {
                        continue;
                    }
                    tbl[idx++] = {throttle, steer, 0.0f, steer, 0.0f, 0.0f,
                                  static_cast<float>(boost), static_cast<float>(hb)};
                }
            }
        }
    }

    // 2. 18 Jump/Dodge/Wavedash actions:
    // IMPORTANT: handbrake=0 and yaw=0 on ALL jump=1 rows so StepCar uses eff_roll
    // for side & diagonal dodges (car_physics.cpp:336-338)!
    for (float pitch : kBins) {
        for (float roll : kBins) {
            for (int boost = 0; boost <= 1; ++boost) {
                const float throttle = (boost == 1) ? 1.0f : 0.0f;
                tbl[idx++] = {throttle, 0.0f, pitch, 0.0f, roll, 1.0f,
                              static_cast<float>(boost), 0.0f};
            }
        }
    }

    // 3. 48 Aerial actions: (pitch, yaw, roll, boost), excluding 6 pitch==0 && roll==0 duplicates
    for (float pitch : kBins) {
        for (float yaw : kBins) {
            for (float roll : kBins) {
                if (pitch == 0.0f && roll == 0.0f) {
                    continue;
                }
                for (int boost = 0; boost <= 1; ++boost) {
                    const float throttle = static_cast<float>(boost);
                    const float hb = (pitch != 0.0f || yaw != 0.0f || roll != 0.0f) ? 1.0f : 0.0f;
                    tbl[idx++] = {throttle, 0.0f, pitch, yaw, roll, 0.0f,
                                  static_cast<float>(boost), hb};
                }
            }
        }
    }
    return tbl;
}

[[nodiscard]] std::array<std::array<float, 8>, kActLogitsDimV2> BuildLookupTable90V6() noexcept {
    std::array<std::array<float, 8>, kActLogitsDimV2> tbl{};
    uint32_t idx = 0u;
    constexpr float kBins[3] = {-1.0f, 0.0f, 1.0f};

    // 1. 24 Ground actions: identical to legacy LUT90
    for (float throttle : kBins) {
        for (float steer : kBins) {
            for (int boost = 0; boost <= 1; ++boost) {
                for (int hb = 0; hb <= 1; ++hb) {
                    if (boost == 1 && throttle != 1.0f) {
                        continue;
                    }
                    tbl[idx++] = {throttle, steer, 0.0f, steer, 0.0f, 0.0f,
                                  static_cast<float>(boost), static_cast<float>(hb)};
                }
            }
        }
    }

    // 2. 18 Jump/Dodge/Wavedash actions: throttle=1.0, yaw=0, handbrake=0
    for (float pitch : kBins) {
        for (float roll : kBins) {
            for (int boost = 0; boost <= 1; ++boost) {
                tbl[idx++] = {1.0f, 0.0f, pitch, 0.0f, roll, 1.0f,
                              static_cast<float>(boost), 0.0f};
            }
        }
    }

    // 3. 48 Aerial actions: handbrake=0 so aerial yaw is never zeroed by StepCar!
    for (float pitch : kBins) {
        for (float yaw : kBins) {
            for (float roll : kBins) {
                if (pitch == 0.0f && roll == 0.0f) {
                    continue;
                }
                for (int boost = 0; boost <= 1; ++boost) {
                    const float throttle = static_cast<float>(boost);
                    tbl[idx++] = {throttle, 0.0f, pitch, yaw, roll, 0.0f,
                                  static_cast<float>(boost), 0.0f};
                }
            }
        }
    }
    return tbl;
}

[[nodiscard]] inline bool ValidateHeader(
    uint32_t magic,
    uint32_t version,
    uint32_t obs_dim,
    uint32_t act_logits_dim,
    uint32_t num_layers,
    uint32_t hidden_act) noexcept {
    if (magic != kFormatMagic ||
        num_layers < 1u ||
        num_layers > kMaxLayers ||
        hidden_act > static_cast<uint32_t>(Activation::Tanh)) {
        return false;
    }
    if (version == kFormatVersion) {
        return obs_dim == kObsDim && act_logits_dim == kActLogitsDim;
    }
    if (version == kFormatVersionV2) {
        return obs_dim == kObsDimV2 && act_logits_dim == kActLogitsDimV2;
    }
    if (version == kFormatVersionV3) {
        return obs_dim == kObsDimV3 && act_logits_dim == kActLogitsDimV2;
    }
    if (version == kFormatVersionV4) {
        return obs_dim == kObsDimV4 && act_logits_dim == kActLogitsDimV2;
    }
    return false;
}

} // namespace

const std::array<std::array<float, 8>, kActLogitsDimV2>& GetLookupTable90() noexcept {
    static const std::array<std::array<float, 8>, kActLogitsDimV2> kTable = BuildLookupTable90();
    return kTable;
}

const std::array<std::array<float, 8>, kActLogitsDimV2>& GetLookupTable90V6() noexcept {
    static const std::array<std::array<float, 8>, kActLogitsDimV2> kTable = BuildLookupTable90V6();
    return kTable;
}

void ComputeActionMask90(const CarState& car, bool prev_jump, uint8_t* out_mask_90) noexcept {
    if (out_mask_90 == nullptr) {
        return;
    }
    const auto& tbl = GetLookupTable90();
    const bool has_boost = (car.boost >= 1.0f);
    const bool within_flip_window =
        (!car.has_jumped) || (car.air_time_since_jump <= cfg::FLIP_WINDOW_SECONDS);
    const bool can_dodge_now =
        !car.on_ground && !car.is_auto_flipping && !prev_jump &&
        !car.has_double_jumped && !car.has_flipped && within_flip_window;
    const bool can_hold_jump =
        !car.on_ground && car.is_jumping && prev_jump;
    const bool can_auto_flip =
        !car.on_ground && car.has_world_contact && !prev_jump;

    uint32_t valid_count = 0u;

    // [0..23] Ground actions (6 neutral hb=0 throttle==boost rows also serve as neutral-air yaw/coast)
    for (uint32_t i = 0u; i < 24u; ++i) {
        const auto& row = tbl[i];
        const bool uses_boost = (row[6] > 0.5f);
        uint8_t ok = 0u;
        if (!uses_boost || has_boost) {
            if (car.on_ground) {
                ok = 1u;
            } else {
                const bool neutral_air = (row[7] < 0.5f) && (std::fabs(row[0] - row[6]) < 0.1f);
                ok = neutral_air ? 1u : 0u;
            }
        }
        out_mask_90[i] = ok;
        valid_count += ok;
    }

    // [24..41] Jump / Dodge actions
    for (uint32_t i = 24u; i < 42u; ++i) {
        const auto& row = tbl[i];
        const bool uses_boost = (row[6] > 0.5f);
        uint8_t ok = 0u;
        if (!uses_boost || has_boost) {
            if (can_dodge_now) {
                ok = 1u;
            } else if (car.on_ground || can_hold_jump || can_auto_flip) {
                ok = (std::fabs(row[4]) < 0.1f) ? 1u : 0u; // 6 roll==0 rows
            }
        }
        out_mask_90[i] = ok;
        valid_count += ok;
    }

    // [42..89] Aerial actions
    for (uint32_t i = 42u; i < kActLogitsDimV2; ++i) {
        const auto& row = tbl[i];
        const bool uses_boost = (row[6] > 0.5f);
        uint8_t ok = 0u;
        if (!car.on_ground && (!uses_boost || has_boost)) {
            ok = 1u;
        }
        out_mask_90[i] = ok;
        valid_count += ok;
    }

    // Safety fallback: neutral coast (idx 8: throttle=0, steer=0, boost=0, hb=0)
    if (valid_count == 0u) {
        out_mask_90[8u] = 1u;
    }
}

void NNPolicy::Clear() noexcept {
    loaded_ = false;
    version_ = 0;
    obs_dim_ = 0;
    act_logits_dim_ = 0;
    num_layers_ = 0;
    hidden_activation_ = Activation::ReLU;
}

bool NNPolicy::LoadFromMemory(const uint8_t* data, size_t size_bytes) noexcept {
    Clear();

    constexpr size_t kHeaderBytes = 24u;
    if (data == nullptr || size_bytes < kHeaderBytes) {
        return false;
    }

    const uint32_t magic = ReadU32LE(data + 0u);
    const uint32_t version = ReadU32LE(data + 4u);
    const uint32_t obs_dim = ReadU32LE(data + 8u);
    const uint32_t act_logits_dim = ReadU32LE(data + 12u);
    const uint32_t num_layers = ReadU32LE(data + 16u);
    const uint32_t hidden_act = ReadU32LE(data + 20u);

    if (!ValidateHeader(magic, version, obs_dim, act_logits_dim, num_layers, hidden_act)) {
        return false;
    }

    const bool expect_ln =
        (version == kFormatVersionV2 || version == kFormatVersionV3 || version == kFormatVersionV4);
    size_t offset = kHeaderBytes;
    uint32_t expected_in_dim = obs_dim;

    for (uint32_t l = 0; l < num_layers; ++l) {
        if (size_bytes - offset < 8u) {
            Clear();
            return false;
        }
        const uint32_t in_dim = ReadU32LE(data + offset);
        const uint32_t out_dim = ReadU32LE(data + offset + 4u);
        offset += 8u;

        if (in_dim == 0u || out_dim == 0u ||
            in_dim > kMaxWidth || out_dim > kMaxWidth ||
            in_dim != expected_in_dim) {
            Clear();
            return false;
        }
        if (l + 1u == num_layers && out_dim != act_logits_dim) {
            Clear();
            return false;
        }

        const bool is_hidden = (l + 1u < num_layers);
        const bool has_ln = expect_ln && is_hidden;
        const size_t num_weights = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
        const size_t ln_bytes = has_ln ? (static_cast<size_t>(out_dim) * 2u * sizeof(float)) : 0u;
        const size_t layer_float_bytes = (num_weights + static_cast<size_t>(out_dim)) * sizeof(float) + ln_bytes;
        if (size_bytes - offset < layer_float_bytes) {
            Clear();
            return false;
        }

        DenseLayer& layer = layers_[l];
        layer.in_dim = in_dim;
        layer.out_dim = out_dim;
        layer.has_layernorm = has_ln;

        for (size_t i = 0; i < num_weights; ++i) {
            const float w = ReadF32LE(data + offset + i * sizeof(float));
            if (!std::isfinite(w)) {
                Clear();
                return false;
            }
            layer.weight[i] = w;
        }
        offset += num_weights * sizeof(float);

        for (uint32_t o = 0; o < out_dim; ++o) {
            const float b = ReadF32LE(data + offset + static_cast<size_t>(o) * sizeof(float));
            if (!std::isfinite(b)) {
                Clear();
                return false;
            }
            layer.bias[o] = b;
        }
        offset += static_cast<size_t>(out_dim) * sizeof(float);

        if (has_ln) {
            for (uint32_t o = 0; o < out_dim; ++o) {
                const float g = ReadF32LE(data + offset + static_cast<size_t>(o) * sizeof(float));
                if (!std::isfinite(g)) {
                    Clear();
                    return false;
                }
                layer.ln_weight[o] = g;
            }
            offset += static_cast<size_t>(out_dim) * sizeof(float);
            for (uint32_t o = 0; o < out_dim; ++o) {
                const float b = ReadF32LE(data + offset + static_cast<size_t>(o) * sizeof(float));
                if (!std::isfinite(b)) {
                    Clear();
                    return false;
                }
                layer.ln_bias[o] = b;
            }
            offset += static_cast<size_t>(out_dim) * sizeof(float);
        }

        expected_in_dim = out_dim;
    }

    if (offset != size_bytes) {
        Clear();
        return false;
    }

    version_ = version;
    obs_dim_ = obs_dim;
    act_logits_dim_ = act_logits_dim;
    num_layers_ = num_layers;
    hidden_activation_ = static_cast<Activation>(hidden_act);
    loaded_ = true;
    return true;
}

bool NNPolicy::LoadFromFile(const char* path) noexcept {
    Clear();
    if (path == nullptr || path[0] == '\0') {
        return false;
    }

    std::FILE* fp = std::fopen(path, "rb");
    if (!fp) {
        return false;
    }

    auto read_exact = [fp](void* dst, size_t nbytes) -> bool {
        return std::fread(dst, 1u, nbytes, fp) == nbytes;
    };

    uint8_t header[24]{};
    if (!read_exact(header, sizeof(header))) {
        std::fclose(fp);
        return false;
    }

    const uint32_t magic = ReadU32LE(header + 0u);
    const uint32_t version = ReadU32LE(header + 4u);
    const uint32_t obs_dim = ReadU32LE(header + 8u);
    const uint32_t act_logits_dim = ReadU32LE(header + 12u);
    const uint32_t num_layers = ReadU32LE(header + 16u);
    const uint32_t hidden_act = ReadU32LE(header + 20u);

    if (!ValidateHeader(magic, version, obs_dim, act_logits_dim, num_layers, hidden_act)) {
        std::fclose(fp);
        return false;
    }

    const bool expect_ln =
        (version == kFormatVersionV2 || version == kFormatVersionV3 || version == kFormatVersionV4);
    uint32_t expected_in_dim = obs_dim;
    uint8_t raw_buf[kMaxWidth * 4u]{};

    for (uint32_t l = 0; l < num_layers; ++l) {
        uint8_t dims[8]{};
        if (!read_exact(dims, sizeof(dims))) {
            Clear();
            std::fclose(fp);
            return false;
        }
        const uint32_t in_dim = ReadU32LE(dims + 0u);
        const uint32_t out_dim = ReadU32LE(dims + 4u);

        if (in_dim == 0u || out_dim == 0u ||
            in_dim > kMaxWidth || out_dim > kMaxWidth ||
            in_dim != expected_in_dim) {
            Clear();
            std::fclose(fp);
            return false;
        }
        if (l + 1u == num_layers && out_dim != act_logits_dim) {
            Clear();
            std::fclose(fp);
            return false;
        }

        const bool is_hidden = (l + 1u < num_layers);
        const bool has_ln = expect_ln && is_hidden;

        DenseLayer& layer = layers_[l];
        layer.in_dim = in_dim;
        layer.out_dim = out_dim;
        layer.has_layernorm = has_ln;

        const size_t row_bytes = static_cast<size_t>(in_dim) * sizeof(float);
        for (uint32_t o = 0; o < out_dim; ++o) {
            if (!read_exact(raw_buf, row_bytes)) {
                Clear();
                std::fclose(fp);
                return false;
            }
            const size_t row_base = static_cast<size_t>(o) * static_cast<size_t>(in_dim);
            for (uint32_t i = 0; i < in_dim; ++i) {
                const float w = ReadF32LE(raw_buf + static_cast<size_t>(i) * sizeof(float));
                if (!std::isfinite(w)) {
                    Clear();
                    std::fclose(fp);
                    return false;
                }
                layer.weight[row_base + i] = w;
            }
        }

        const size_t vec_bytes = static_cast<size_t>(out_dim) * sizeof(float);
        if (!read_exact(raw_buf, vec_bytes)) {
            Clear();
            std::fclose(fp);
            return false;
        }
        for (uint32_t o = 0; o < out_dim; ++o) {
            const float b = ReadF32LE(raw_buf + static_cast<size_t>(o) * sizeof(float));
            if (!std::isfinite(b)) {
                Clear();
                std::fclose(fp);
                return false;
            }
            layer.bias[o] = b;
        }

        if (has_ln) {
            if (!read_exact(raw_buf, vec_bytes)) {
                Clear();
                std::fclose(fp);
                return false;
            }
            for (uint32_t o = 0; o < out_dim; ++o) {
                const float g = ReadF32LE(raw_buf + static_cast<size_t>(o) * sizeof(float));
                if (!std::isfinite(g)) {
                    Clear();
                    std::fclose(fp);
                    return false;
                }
                layer.ln_weight[o] = g;
            }
            if (!read_exact(raw_buf, vec_bytes)) {
                Clear();
                std::fclose(fp);
                return false;
            }
            for (uint32_t o = 0; o < out_dim; ++o) {
                const float b = ReadF32LE(raw_buf + static_cast<size_t>(o) * sizeof(float));
                if (!std::isfinite(b)) {
                    Clear();
                    std::fclose(fp);
                    return false;
                }
                layer.ln_bias[o] = b;
            }
        }

        expected_in_dim = out_dim;
    }

    uint8_t extra = 0;
    if (std::fread(&extra, 1u, 1u, fp) != 0u || std::ferror(fp)) {
        Clear();
        std::fclose(fp);
        return false;
    }

    std::fclose(fp);
    version_ = version;
    obs_dim_ = obs_dim;
    act_logits_dim_ = act_logits_dim;
    num_layers_ = num_layers;
    hidden_activation_ = static_cast<Activation>(hidden_act);
    loaded_ = true;
    return true;
}

bool NNPolicy::ForwardLogits(const float* obs, float* out_logits) const noexcept {
    if (!loaded_ || obs == nullptr || out_logits == nullptr || num_layers_ == 0u) {
        return false;
    }

    std::array<float, kMaxWidth> buf_a{};
    std::array<float, kMaxWidth> buf_b{};

    for (uint32_t i = 0; i < obs_dim_; ++i) {
        if (!std::isfinite(obs[i])) {
            return false;
        }
        buf_a[i] = obs[i];
    }

    const float* cur_in = buf_a.data();
    float* cur_out = buf_b.data();

    for (uint32_t l = 0; l < num_layers_; ++l) {
        const DenseLayer& layer = layers_[l];
        const bool is_hidden = (l + 1u < num_layers_);
        const uint32_t in_dim = layer.in_dim;
        const uint32_t out_dim = layer.out_dim;

        for (uint32_t o = 0; o < out_dim; ++o) {
            const float* w_row = layer.weight.data() + static_cast<size_t>(o) * in_dim;
            float acc = layer.bias[o];
            for (uint32_t i = 0; i < in_dim; ++i) {
                acc += w_row[i] * cur_in[i];
            }
            cur_out[o] = acc;
        }

        if (is_hidden && layer.has_layernorm) {
            float mean = 0.0f;
            for (uint32_t o = 0; o < out_dim; ++o) {
                mean += cur_out[o];
            }
            mean /= static_cast<float>(out_dim);
            float var = 0.0f;
            for (uint32_t o = 0; o < out_dim; ++o) {
                const float d = cur_out[o] - mean;
                var += d * d;
            }
            var /= static_cast<float>(out_dim);
            const float inv_std = 1.0f / std::sqrt(var + 1e-5f);
            for (uint32_t o = 0; o < out_dim; ++o) {
                cur_out[o] = (cur_out[o] - mean) * inv_std * layer.ln_weight[o] + layer.ln_bias[o];
            }
        }

        for (uint32_t o = 0; o < out_dim; ++o) {
            float v = cur_out[o];
            if (is_hidden) {
                v = ApplyActivation(v, hidden_activation_);
            }
            if (!std::isfinite(v)) {
                return false;
            }
            cur_out[o] = v;
        }

        cur_in = cur_out;
        cur_out = (cur_in == buf_a.data()) ? buf_b.data() : buf_a.data();
    }

    for (uint32_t i = 0; i < act_logits_dim_; ++i) {
        out_logits[i] = cur_in[i];
    }
    return true;
}

void NNPolicy::DecodeLogits(const float* logits_21, CarInput& out_input) noexcept {
    out_input = CarInput{};
    if (logits_21 == nullptr) {
        return;
    }
    out_input.throttle = ArgmaxAxis3(logits_21 + 0);
    out_input.steer = ArgmaxAxis3(logits_21 + 3);
    out_input.pitch = ArgmaxAxis3(logits_21 + 6);
    out_input.yaw = ArgmaxAxis3(logits_21 + 9);
    out_input.roll = ArgmaxAxis3(logits_21 + 12);
    out_input.jump = (logits_21[16] > logits_21[15]);
    out_input.boost = (logits_21[18] > logits_21[17]);
    out_input.handbrake = (logits_21[20] > logits_21[19]);
    out_input.use_item = false;
}

void NNPolicy::DecodeActionIndex90(uint32_t action_idx, CarInput& out_input, float* out_action_8) noexcept {
    const auto& tbl = GetLookupTable90();
    const uint32_t clamped = (action_idx < kActLogitsDimV2) ? action_idx : 0u;
    const auto& row = tbl[clamped];
    out_input = CarInput{};
    out_input.throttle = row[0];
    out_input.steer = row[1];
    out_input.pitch = row[2];
    out_input.yaw = row[3];
    out_input.roll = row[4];
    out_input.jump = (row[5] > 0.5f);
    out_input.boost = (row[6] > 0.5f);
    out_input.handbrake = (row[7] > 0.5f);
    out_input.use_item = false;
    if (out_action_8 != nullptr) {
        for (int i = 0; i < 8; ++i) {
            out_action_8[i] = row[static_cast<size_t>(i)];
        }
    }
}

void NNPolicy::DecodeActionIndex90V6(uint32_t action_idx, CarInput& out_input, float* out_action_8) noexcept {
    const auto& tbl = GetLookupTable90V6();
    const uint32_t clamped = (action_idx < kActLogitsDimV2) ? action_idx : 0u;
    const auto& row = tbl[clamped];
    out_input = CarInput{};
    out_input.throttle = row[0];
    out_input.steer = row[1];
    out_input.pitch = row[2];
    out_input.yaw = row[3];
    out_input.roll = row[4];
    out_input.jump = (row[5] > 0.5f);
    out_input.boost = (row[6] > 0.5f);
    out_input.handbrake = (row[7] > 0.5f);
    out_input.use_item = false;
    if (out_action_8 != nullptr) {
        for (int i = 0; i < 8; ++i) {
            out_action_8[i] = row[static_cast<size_t>(i)];
        }
    }
}

bool NNPolicy::Evaluate(const float* obs, CarInput& out_input) const noexcept {
    if (!loaded_) {
        return false;
    }
    if (version_ == kFormatVersionV2) {
        uint32_t dummy_rng = 0u;
        return EvaluateV2(obs, 0.0f, dummy_rng, out_input, nullptr);
    }
    if (version_ == kFormatVersionV3) {
        uint32_t dummy_rng = 0u;
        return EvaluateV3(obs, 0.0f, dummy_rng, out_input, nullptr);
    }
    if (version_ == kFormatVersionV4) {
        uint32_t dummy_rng = 0u;
        return EvaluateV4(obs, nullptr, 0.0f, dummy_rng, out_input, nullptr);
    }
    std::array<float, kActLogitsDim> logits{};
    if (!ForwardLogits(obs, logits.data())) {
        return false;
    }
    DecodeLogits(logits.data(), out_input);
    return true;
}

bool NNPolicy::EvaluateLut90(
    const float* obs,
    const uint8_t* action_mask_90,
    bool use_v6_lut,
    float temperature,
    uint32_t& rng_state,
    CarInput& out_input,
    float* out_action_8) const noexcept {
    if (!loaded_ ||
        (version_ != kFormatVersionV2 && version_ != kFormatVersionV3 && version_ != kFormatVersionV4)) {
        return false;
    }
    std::array<float, kActLogitsDimV2> logits{};
    if (!ForwardLogits(obs, logits.data())) {
        return false;
    }

    auto is_valid = [action_mask_90](uint32_t i) noexcept -> bool {
        return (action_mask_90 == nullptr) || (action_mask_90[i] != 0u);
    };

    uint32_t first_valid = kActLogitsDimV2;
    for (uint32_t i = 0u; i < kActLogitsDimV2; ++i) {
        if (is_valid(i)) {
            first_valid = i;
            break;
        }
    }
    const bool use_mask = (action_mask_90 != nullptr && first_valid < kActLogitsDimV2);
    if (!use_mask) {
        first_valid = 0u;
    }

    uint32_t chosen = first_valid;
    if (temperature <= 1e-4f) {
        float best = logits[first_valid];
        for (uint32_t i = first_valid + 1u; i < kActLogitsDimV2; ++i) {
            if (use_mask && action_mask_90[i] == 0u) {
                continue;
            }
            if (logits[i] > best) {
                best = logits[i];
                chosen = i;
            }
        }
    } else {
        const float inv_t = 1.0f / temperature;
        float max_l = logits[first_valid] * inv_t;
        for (uint32_t i = first_valid + 1u; i < kActLogitsDimV2; ++i) {
            if (use_mask && action_mask_90[i] == 0u) {
                continue;
            }
            const float v = logits[i] * inv_t;
            if (v > max_l) {
                max_l = v;
            }
        }
        std::array<float, kActLogitsDimV2> probs{};
        float sum = 0.0f;
        uint32_t last_valid = first_valid;
        for (uint32_t i = 0u; i < kActLogitsDimV2; ++i) {
            if (use_mask && action_mask_90[i] == 0u) {
                probs[i] = 0.0f;
                continue;
            }
            const float e = std::exp(std::max(-40.0f, logits[i] * inv_t - max_l));
            probs[i] = e;
            sum += e;
            last_valid = i;
        }
        if (!(sum > 0.0f) || !std::isfinite(sum)) {
            chosen = first_valid;
        } else {
            const float target = XorShift32Unit(rng_state) * sum;
            float acc = 0.0f;
            chosen = last_valid;
            for (uint32_t i = 0u; i < kActLogitsDimV2; ++i) {
                if (probs[i] <= 0.0f) {
                    continue;
                }
                acc += probs[i];
                if (acc >= target) {
                    chosen = i;
                    break;
                }
            }
        }
    }

    if (use_v6_lut) {
        DecodeActionIndex90V6(chosen, out_input, out_action_8);
    } else {
        DecodeActionIndex90(chosen, out_input, out_action_8);
    }
    return true;
}

bool NNPolicy::EvaluateV2(
    const float* obs_64,
    float temperature,
    uint32_t& rng_state,
    CarInput& out_input,
    float* out_action_8) const noexcept {
    if (!loaded_ || version_ != kFormatVersionV2) {
        return false;
    }
    return EvaluateLut90(obs_64, nullptr, false, temperature, rng_state, out_input, out_action_8);
}

bool NNPolicy::EvaluateV3(
    const float* obs_88,
    float temperature,
    uint32_t& rng_state,
    CarInput& out_input,
    float* out_action_8) const noexcept {
    if (!loaded_ || version_ != kFormatVersionV3) {
        return false;
    }
    return EvaluateLut90(obs_88, nullptr, false, temperature, rng_state, out_input, out_action_8);
}

bool NNPolicy::EvaluateV3Masked(
    const float* obs_88,
    const uint8_t* action_mask_90,
    bool use_v6_lut,
    float temperature,
    uint32_t& rng_state,
    CarInput& out_input,
    float* out_action_8) const noexcept {
    if (!loaded_ || version_ != kFormatVersionV3) {
        return false;
    }
    return EvaluateLut90(obs_88, action_mask_90, use_v6_lut, temperature, rng_state, out_input, out_action_8);
}

bool NNPolicy::EvaluateV4(
    const float* obs_104,
    const uint8_t* action_mask_90,
    float temperature,
    uint32_t& rng_state,
    CarInput& out_input,
    float* out_action_8) const noexcept {
    if (!loaded_ || version_ != kFormatVersionV4) {
        return false;
    }
    return EvaluateLut90(obs_104, action_mask_90, true, temperature, rng_state, out_input, out_action_8);
}

} // namespace rl::nn
