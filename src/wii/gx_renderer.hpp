#pragma once

#include "core/constants.hpp"
#include "core/cosmetics.hpp"
#include "core/types.hpp"
#include "render/camera.hpp"
#include "render/mesh_gen.hpp"

#include <gccore.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace rl::wii {

enum class WiiMenuScreen : uint8_t {
    None = 0,
    MainMenu = 1,
    PauseMenu = 2
};

struct WiiMenuState {
    WiiMenuScreen screen = WiiMenuScreen::MainMenu;
    int cursor = 0;
    GameMode mode = GameMode::Soccar; // Soccar, Rumble, Heatseeker, BeachBall, FreePlay
    int team_size = 1;                // 1..3
    BotDifficulty bot_diff = BotDifficulty::Gold;
    CarBodyId car_body = CarBodyId::Octane;
};

struct GxDisplayListMesh {
    void* list_buf = nullptr;
    u32 list_size = 0;

    void Destroy() noexcept;
};

class GxRenderer {
public:
    bool Initialize(bool sd_mounted = false) noexcept;
    void Shutdown() noexcept;

    [[nodiscard]] int SdModelsLoaded() const noexcept { return sd_models_loaded_; }
    [[nodiscard]] bool IsSdMounted() const noexcept { return sd_mounted_; }

    void RenderFrame(const PhysicsSnapshot& snap,
                     const MatchState& match,
                     const Camera& cam,
                     const std::array<BoostPadState, cfg::NUM_BOOST_PADS>& pads,
                     uint8_t human_car_id,
                     const char* mode_label,
                     float time_sec,
                     const WiiMenuState& menu) noexcept;

    void SetSimTimeMs(float sim_ms) noexcept { last_sim_ms_ = sim_ms; }

    void ClearParticles() noexcept;
    void EmitStepEvents(const PhysicsSnapshot& snap, const StepEvents& ev) noexcept;
    void EmitCarEffects(const PhysicsSnapshot& snap, const MatchState& match, float dt) noexcept;

    [[nodiscard]] int ScreenWidth() const noexcept { return rmode_ ? rmode_->fbWidth : 640; }
    [[nodiscard]] int ScreenHeight() const noexcept { return rmode_ ? rmode_->efbHeight : 480; }

private:
    bool CompileDisplayList(const MeshData& mesh, GxDisplayListMesh& out,
                            const Vec3& tint = {1.0f, 1.0f, 1.0f},
                            u8 alpha = 255,
                            bool car_paint_only = false) noexcept;
    void SetupLighting(const Mtx view_mtx, const PhysicsSnapshot& snap, bool hide_ball) noexcept;
    void SetTevTint(u8 r, u8 g, u8 b, u8 a = 255) noexcept;
    void ResetTevTint() noexcept;
    void DrawMesh(const GxDisplayListMesh& dl, const Mtx model_view, const Mtx normal_mtx) noexcept;
    void DrawRumbleEffects(const PhysicsSnapshot& snap, const MatchState& match,
                           const Mtx view, float time_sec) noexcept;
    void DrawFlatQuad2D(float x, float y, float w, float h, u8 r, u8 g, u8 b, u8 a) noexcept;
    void DrawText2D(float x, float y, float scale, const char* text, u8 r, u8 g, u8 b, u8 a = 255) noexcept;
    void DrawTextCentered2D(float cx, float y, float scale, const char* text, u8 r, u8 g, u8 b, u8 a = 255) noexcept;
    void DrawHud(const PhysicsSnapshot& snap, const MatchState& match,
                 uint8_t human_car_id, bool ball_cam, const char* mode_label) noexcept;
    void DrawMenuOverlay(const WiiMenuState& menu, const MatchState& match, float time_sec) noexcept;

    GXRModeObj* rmode_ = nullptr;
    void* xfb_[2] = {nullptr, nullptr};
    u32 fb_idx_ = 0;
    void* gp_fifo_ = nullptr;

    GxDisplayListMesh arena_floor_dl_{};
    GxDisplayListMesh arena_walls_dl_{};
    std::array<GxDisplayListMesh, cosmetics::NUM_CAR_BODIES> car_blue_dls_{};
    std::array<GxDisplayListMesh, cosmetics::NUM_CAR_BODIES> car_orange_dls_{};
    GxDisplayListMesh wheel_dl_{};
    GxDisplayListMesh ball_dl_{};
    GxDisplayListMesh beach_ball_dl_{};
    GxDisplayListMesh halo_sphere_dl_{};
    GxDisplayListMesh pad_active_dl_{};
    GxDisplayListMesh pad_cooldown_dl_{};
    GxDisplayListMesh shadow_disc_dl_{};
    GxDisplayListMesh ball_ring_dl_{};

    // Rumble 3D power-up tool Display Lists (compiled once at startup)
    GxDisplayListMesh rumble_spikes_dl_{};
    GxDisplayListMesh rumble_glove_dl_{};
    GxDisplayListMesh rumble_boot_dl_{};
    GxDisplayListMesh rumble_plunger_dl_{};
    GxDisplayListMesh rumble_hook_dl_{};
    GxDisplayListMesh rumble_magnet_dl_{};
    GxDisplayListMesh rumble_ice_cage_dl_{};
    GxDisplayListMesh rumble_cable_dl_{};

    struct GxParticle {
        Vec3 pos{};
        Vec3 vel{};
        float size = 16.0f;
        float life = 0.0f;
        float max_life = 0.3f;
        u8 r = 255;
        u8 g = 180;
        u8 b = 60;
        bool active = false;
    };

    void SpawnParticle(const Vec3& pos, const Vec3& vel, float size, float life, u8 r, u8 g, u8 b) noexcept;
    float NextRand01() noexcept;
    void UpdateParticles(float dt) noexcept;
    void RenderParticles(const Camera& cam, const Mtx view,
                         const PhysicsSnapshot& snap, bool hide_ball, float time_sec) noexcept;

    std::array<float, cfg::MAX_CARS> wheel_spin_{};
    float last_time_ = 0.0f;
    float last_sim_ms_ = 0.0f;
    bool sd_mounted_ = false;
    int sd_models_loaded_ = 0;
    std::array<GxParticle, 256> particles_{};
    size_t particle_cursor_ = 0;
    uint32_t particle_rng_ = 0x517CC1B7u;
};

} // namespace rl::wii
