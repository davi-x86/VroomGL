#pragma once

#include "core/game_events.hpp"
#include "core/types.hpp"
#include "math/vec3.hpp"
#include "render/camera.hpp"
#include "render/gl_loader.hpp"
#include "render/shader.hpp"

#include <array>
#include <cstdint>

namespace rl {

class ParticleSystem {
public:
    static constexpr size_t MAX_PARTICLES = 512;

    enum class BlendMode : uint8_t {
        Additive = 0,
        AlphaSmoke = 1
    };

    struct Particle {
        Vec3 pos{};
        Vec3 vel{};
        Vec3 color{1.0f, 0.7f, 0.2f};
        float size = 12.0f;
        float life = 0.0f;
        float max_life = 0.0f;
        bool active = false;
        BlendMode blend_mode = BlendMode::Additive;
    };

    ParticleSystem() noexcept = default;
    ~ParticleSystem();

    ParticleSystem(const ParticleSystem&) = delete;
    ParticleSystem& operator=(const ParticleSystem&) = delete;

    bool InitializeGL();
    void ShutdownGL() noexcept;
    void Clear() noexcept;

    void Spawn(const Vec3& pos, const Vec3& vel, const Vec3& color, float size, float max_life) noexcept;
    void SpawnSmoke(const Vec3& pos, const Vec3& vel, const Vec3& color, float size, float max_life) noexcept;

    void EmitFromEvents(const PhysicsSnapshot& snap, const StepEvents& events, float dt,
                        GoalExplosionStyle goal_style = GoalExplosionStyle::Classic,
                        bool emit_supersonic = true) noexcept;
    void EmitFromGameEvents(const PhysicsSnapshot& snap, const GameEvents& events,
                            GoalExplosionStyle goal_style = GoalExplosionStyle::Classic,
                            bool emit_car_effects = true) noexcept;
    void EmitCarEffects(const CarState& car, bool is_boosting, float dt,
                        BoostStyle boost_style = BoostStyle::Standard,
                        float time_sec = 0.0f,
                        TrailStyle trail_style = TrailStyle::Classic) noexcept;
    void Update(float dt) noexcept;

    void Render(const Camera& cam, const Mat4& view_proj);

    [[nodiscard]] size_t ActiveCount() const noexcept { return active_count_; }
    [[nodiscard]] uint32_t LastDrawCalls() const noexcept { return last_draw_calls_; }
    [[nodiscard]] GLuint ShaderProgramId() const noexcept { return shader_.ProgramId(); }

private:
    struct ParticleInstance {
        float px, py, pz;
        float size;
        float r, g, b, a;
    };

    void SpawnInternal(const Vec3& pos, const Vec3& vel, const Vec3& color,
                       float size, float max_life, BlendMode blend_mode) noexcept;
    float NextRand01() noexcept;

    std::array<Particle, MAX_PARTICLES> pool_{};
    std::array<ParticleInstance, MAX_PARTICLES> scratch_smoke_{};
    std::array<ParticleInstance, MAX_PARTICLES> scratch_additive_{};
    size_t next_slot_ = 0;
    size_t active_count_ = 0;
    uint32_t last_draw_calls_ = 0;
    uint32_t rng_state_ = 0x9E3779B9u;

    GLuint vao_ = 0;
    GLuint quad_vbo_ = 0;
    GLuint instance_vbo_ = 0;
    Shader shader_;
};

} // namespace rl
