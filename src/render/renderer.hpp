#pragma once

#include "core/constants.hpp"
#include "core/cosmetics.hpp"
#include "core/game_events.hpp"
#include "core/types.hpp"
#include "render/camera.hpp"
#include "render/decal_manager.hpp"
#include "render/gl_loader.hpp"
#include "render/mesh_gen.hpp"
#include "render/particles.hpp"
#include "render/shader.hpp"

#include <array>
#include <cstdint>

namespace rl {

class Renderer {
public:
    struct FrameTelemetry {
        uint32_t draw_calls = 0;
        uint32_t shader_switches = 0;
        uint32_t active_particles = 0;
    };

    Renderer() noexcept = default;
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    bool Initialize(int window_w, int window_h, float resolution_scale);
    void Shutdown() noexcept;

    void Resize(int window_w, int window_h, float resolution_scale);

    void SetArenaTheme(ArenaTheme theme) noexcept { arena_theme_ = theme; }
    [[nodiscard]] ArenaTheme GetArenaTheme() const noexcept { return arena_theme_; }

    // Visual-only per-car suspension tilt (pitch_rad, roll_rad), applied in match DrawScenePass only.
    void SetCarVisualTilts(const std::array<Vec2, cfg::MAX_CARS>& pitch_roll_rad) noexcept {
        car_visual_tilts_ = pitch_roll_rad;
    }

    [[nodiscard]] const FrameTelemetry& LastFrameTelemetry() const noexcept { return last_telemetry_; }

    // Renders the 3D scene into the scaled offscreen FBO and blits to default framebuffer (0).
    // Leaves framebuffer 0 bound at native window viewport ready for 2D HUD/Menu rendering.
    void RenderScene(const PhysicsSnapshot& snap,
                     const MatchState& match,
                     const Camera& cam,
                     float time_sec,
                     const std::array<BoostPadState, cfg::NUM_BOOST_PADS>* boost_pads = nullptr);

    // Splitscreen multi-viewport rendering into the shared offscreen FBO using glViewport + glScissor.
    void BeginMultiView();
    void RenderViewport(const PhysicsSnapshot& snap,
                        const MatchState& match,
                        const Camera& cam,
                        float time_sec,
                        const ViewportRect& vp,
                        const std::array<BoostPadState, cfg::NUM_BOOST_PADS>* boost_pads = nullptr);
    void EndMultiView();

    // Renders a live rotating 3D car turntable preview directly into a screen-space viewport box
    // (used by the 60s Pre-Match Car Builder for P1..P4).
    void RenderCarPreviewViewport(const CarLoadout& loadout,
                                  Team team,
                                  const ViewportRect& vp,
                                  float time_sec,
                                  float phase_offset = 0.0f);

    ParticleSystem& Particles() noexcept { return particles_; }
    const ParticleSystem& Particles() const noexcept { return particles_; }
    DecalManager& Decals() noexcept { return decals_; }
    const DecalManager& Decals() const noexcept { return decals_; }

    // Training / FreePlay visual overlays (#9 Hitbox wireframe, #5 Ball trajectory preview)
    void SetTrainingOverlays(bool show_hitbox, const Vec3* traj_pts, size_t traj_count) noexcept {
        show_hitbox_overlay_ = show_hitbox;
        traj_count_ = std::min(traj_count, traj_points_.size());
        for (size_t i = 0; i < traj_count_; ++i) {
            traj_points_[i] = traj_pts[i];
        }
    }

    [[nodiscard]] int WindowWidth() const noexcept { return win_w_; }
    [[nodiscard]] int WindowHeight() const noexcept { return win_h_; }
    [[nodiscard]] int FboWidth() const noexcept { return fbo_w_; }
    [[nodiscard]] int FboHeight() const noexcept { return fbo_h_; }
    [[nodiscard]] float ResolutionScale() const noexcept { return res_scale_; }
    [[nodiscard]] bool IsReady() const noexcept { return ready_; }

private:
    struct GpuMesh {
        GLuint vao = 0;
        GLuint vbo = 0;
        GLuint ebo = 0;
        GLsizei index_count = 0;
        GLenum index_type = GL_UNSIGNED_INT;

        void Upload(const MeshData& data);
        void Destroy() noexcept;
        void Draw(GLenum mode = GL_TRIANGLES) const noexcept;
        void DrawInstanced(GLsizei instance_count, GLenum mode = GL_TRIANGLES) const noexcept;
    };

    struct BoostInstance {
        Vec3 pos{};
        Vec3 scale{1.0f, 1.0f, 1.0f};
        Vec3 tint{1.0f, 1.0f, 1.0f};
        Vec3 emissive{};
    };

    struct FrustumPlane {
        float a = 0.0f;
        float b = 0.0f;
        float c = 0.0f;
        float d = 0.0f;
    };

    bool CreateFBO(int w, int h);
    void DestroyFBO() noexcept;
    void UseShader(const Shader& s) noexcept;
    void UploadPassUniforms(const Shader& s,
                            const Mat4& view_proj,
                            const Vec3& cam_pos,
                            const Vec3& light_dir_norm,
                            const Vec3& light_color,
                            const Vec3& ambient_low,
                            const Vec3& ambient_high) const noexcept;
    void DrawSimpleMesh(const GpuMesh& mesh, const Mat4& model,
                        const Vec3& tint, const Vec3& emissive,
                        float alpha = 1.0f, GLenum mode = GL_TRIANGLES);
    void DrawCarMesh(const GpuMesh& mesh, const Mat4& model,
                     const Vec3& tint, const Vec3& emissive,
                     GLuint decal_tex, bool decal_tint_accent,
                     const Vec3& accent_color, const Vec3& finish_params,
                     bool is_pearlescent, GLuint& bound_decal_tex);
    void DrawArenaMesh(const GpuMesh& mesh, const Mat4& model,
                       const Vec3& tint, const Vec3& emissive,
                       float alpha, GLenum mode,
                       const Vec3& finish_params, int surface_mode);
    void DrawBallIndicators(const BallState& ball, const HeatseekerState& hs,
                            const std::array<FrustumPlane, 6>& frustum);
    void DrawRumbleEffects(const PhysicsSnapshot& snap, const MatchState& match,
                           const Mat4& view_proj, float time_sec) noexcept;
    void DrawScenePass(const PhysicsSnapshot& snap,
                       const MatchState& match,
                       const Camera& cam,
                       float time_sec,
                       float aspect,
                       const std::array<BoostPadState, cfg::NUM_BOOST_PADS>* boost_pads);
    void BlitFboToScreen();

    int win_w_ = 1280;
    int win_h_ = 720;
    int fbo_w_ = 1280;
    int fbo_h_ = 720;
    float res_scale_ = 1.0f;
    bool ready_ = false;

    Shader world_simple_shader_;
    Shader world_car_shader_;
    Shader world_floor_shader_;
    Shader world_glass_shader_;
    Shader world_arena_shader_;
    Shader boost_instanced_shader_;
    Shader blit_shader_;

    GLuint fbo_ = 0;
    GLuint fbo_color_tex_ = 0;
    GLuint fbo_depth_rbo_ = 0;
    GLuint quad_vao_ = 0;
    GLuint quad_vbo_ = 0;
    GLuint boost_base_inst_vbo_ = 0;
    GLuint boost_orb_inst_vbo_ = 0;
    std::array<BoostInstance, cfg::NUM_BOOST_PADS> scratch_boost_bases_{};
    std::array<BoostInstance, cfg::NUM_BOOST_PADS> scratch_boost_orbs_{};

    GpuMesh arena_floor_;
    GpuMesh arena_walls_;
    GpuMesh arena_ceiling_grid_;
    std::array<GpuMesh, cosmetics::NUM_ARENA_THEMES> arena_backdrops_;
    std::array<GpuMesh, cosmetics::NUM_CAR_BODIES> car_bodies_;
    std::array<GpuMesh, cosmetics::NUM_WHEEL_STYLES> wheels_;
    std::array<GpuMesh, cosmetics::NUM_TOPPER_STYLES> toppers_;
    GpuMesh ball_;
    GpuMesh beach_ball_;
    GpuMesh unit_sphere_;
    GpuMesh boost_base_;
    GpuMesh indicator_ring_;
    GpuMesh car_shadow_disc_;
    GpuMesh hitbox_wireframe_;
    GpuMesh spikes_;
    GpuMesh rumble_glove_;
    GpuMesh rumble_boot_;
    GpuMesh rumble_plunger_;
    GpuMesh rumble_hook_;
    GpuMesh rumble_magnet_;
    GpuMesh rumble_ice_cage_;
    GpuMesh rumble_cable_;

    DecalManager decals_;
    ParticleSystem particles_;
    std::array<float, cfg::MAX_CARS> wheel_spin_angles_{};
    std::array<float, cfg::MAX_CARS> wheel_steer_angles_{};
    std::array<Vec2, cfg::MAX_CARS> car_visual_tilts_{};
    float last_time_sec_ = 0.0f;
    ArenaTheme arena_theme_ = ArenaTheme::FuturaGarden;

    FrameTelemetry current_telemetry_{};
    FrameTelemetry last_telemetry_{};
    GLuint active_shader_ = 0;

    bool show_hitbox_overlay_ = false;
    std::array<Vec3, 40> traj_points_{};
    size_t traj_count_ = 0;
};

} // namespace rl
