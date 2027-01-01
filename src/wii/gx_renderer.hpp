#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"
#include "render/camera.hpp"
#include "render/mesh_gen.hpp"

#include <gccore.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace rl::wii {

struct GxDisplayListMesh {
    void* list_buf = nullptr;
    u32 list_size = 0;

    void Destroy() noexcept;
};

class GxRenderer {
public:
    bool Initialize() noexcept;
    void Shutdown() noexcept;

    void RenderFrame(const PhysicsSnapshot& snap,
                     const MatchState& match,
                     const Camera& cam,
                     const std::array<BoostPadState, cfg::NUM_BOOST_PADS>& pads,
                     uint8_t human_car_id,
                     const char* mode_label,
                     float time_sec) noexcept;

    [[nodiscard]] int ScreenWidth() const noexcept { return rmode_ ? rmode_->fbWidth : 640; }
    [[nodiscard]] int ScreenHeight() const noexcept { return rmode_ ? rmode_->efbHeight : 480; }

private:
    bool CompileDisplayList(const MeshData& mesh, GxDisplayListMesh& out,
                            const Vec3& tint = {1.0f, 1.0f, 1.0f},
                            u8 alpha = 255) noexcept;
    void SetupLighting(const Mtx view_mtx) noexcept;
    void DrawMesh(const GxDisplayListMesh& dl, const Mtx model_view, const Mtx normal_mtx) noexcept;
    void DrawFlatQuad2D(float x, float y, float w, float h, u8 r, u8 g, u8 b, u8 a) noexcept;
    void DrawText2D(float x, float y, float scale, const char* text, u8 r, u8 g, u8 b, u8 a = 255) noexcept;
    void DrawTextCentered2D(float cx, float y, float scale, const char* text, u8 r, u8 g, u8 b, u8 a = 255) noexcept;
    void DrawHud(const PhysicsSnapshot& snap, const MatchState& match,
                 uint8_t human_car_id, bool ball_cam, const char* mode_label) noexcept;

    GXRModeObj* rmode_ = nullptr;
    void* xfb_[2] = {nullptr, nullptr};
    u32 fb_idx_ = 0;
    void* gp_fifo_ = nullptr;

    GxDisplayListMesh arena_floor_dl_{};
    GxDisplayListMesh arena_walls_dl_{};
    GxDisplayListMesh car_blue_dl_{};
    GxDisplayListMesh car_orange_dl_{};
    GxDisplayListMesh wheel_dl_{};
    GxDisplayListMesh ball_dl_{};
    GxDisplayListMesh pad_active_dl_{};
    GxDisplayListMesh pad_cooldown_dl_{};
    GxDisplayListMesh shadow_disc_dl_{};
    GxDisplayListMesh ball_ring_dl_{};

    std::array<float, cfg::MAX_CARS> wheel_spin_{};
    float last_time_ = 0.0f;
};

} // namespace rl::wii
