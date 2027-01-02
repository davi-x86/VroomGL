#include "render/particles.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace rl {

namespace {
constexpr const char* kParticleVertSrc = R"GLSL(
#version 330 core
layout(location = 0) in vec2 a_corner;
layout(location = 1) in vec3 i_pos;
layout(location = 2) in float i_size;
layout(location = 3) in vec4 i_col;

uniform mat4 u_view_proj;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;

out vec4 v_col;
out vec2 v_uv;

void main() {
    vec3 world_pos = i_pos + u_cam_right * (a_corner.x * i_size) + u_cam_up * (a_corner.y * i_size);
    v_col = i_col;
    v_uv = a_corner * 0.5 + 0.5;
    gl_Position = u_view_proj * vec4(world_pos, 1.0);
}
)GLSL";

constexpr const char* kParticleFragSrc = R"GLSL(
#version 330 core
in vec4 v_col;
in vec2 v_uv;
out vec4 frag_color;

void main() {
    vec2 d = v_uv * 2.0 - 1.0;
    float r2 = dot(d, d);
    if (r2 > 1.0) discard;
    float soft = 1.0 - r2;
    frag_color = vec4(v_col.rgb, v_col.a * soft * soft);
}
)GLSL";

Vec3 RainbowColor(float phase) noexcept {
    constexpr float kTwoPi = 6.28318530718f;
    return Vec3{
        0.55f + 0.45f * std::sin(phase * kTwoPi),
        0.55f + 0.45f * std::sin(phase * kTwoPi + 2.0943951f),
        0.55f + 0.45f * std::sin(phase * kTwoPi + 4.1887902f)
    };
}
} // namespace

ParticleSystem::~ParticleSystem() {
    ShutdownGL();
}

float ParticleSystem::NextRand01() noexcept {
    rng_state_ ^= rng_state_ << 13;
    rng_state_ ^= rng_state_ >> 17;
    rng_state_ ^= rng_state_ << 5;
    return static_cast<float>(rng_state_ & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

bool ParticleSystem::InitializeGL() {
    ShutdownGL();
    if (!gl::IsLoaded()) {
        return false;
    }
    std::string err;
    if (!shader_.CompileFromSource(kParticleVertSrc, kParticleFragSrc, &err)) {
        std::fprintf(stderr, "[ParticleSystem] Shader compile failed: %s\n", err.c_str());
        return false;
    }

    static constexpr float kUnitQuad[12] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
         1.0f,  1.0f,
        -1.0f, -1.0f,
         1.0f,  1.0f,
        -1.0f,  1.0f
    };

    gl::GenVertexArrays(1, &vao_);
    gl::GenBuffers(1, &quad_vbo_);
    gl::GenBuffers(1, &instance_vbo_);

    gl::BindVertexArray(vao_);

    // Location 0: static unit quad corner (per-vertex)
    gl::BindBuffer(GL_ARRAY_BUFFER, quad_vbo_);
    gl::BufferData(GL_ARRAY_BUFFER, sizeof(kUnitQuad), kUnitQuad, GL_STATIC_DRAW);
    gl::EnableVertexAttribArray(0);
    gl::VertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), reinterpret_cast<const void*>(0));
    gl::VertexAttribDivisor(0, 0);

    // Locations 1..3: dynamic per-instance data (pos, size, color+alpha)
    gl::BindBuffer(GL_ARRAY_BUFFER, instance_vbo_);
    gl::BufferData(GL_ARRAY_BUFFER,
                   static_cast<GLsizeiptr>(MAX_PARTICLES * sizeof(ParticleInstance)),
                   nullptr,
                   GL_STREAM_DRAW);

    const GLsizei stride = static_cast<GLsizei>(sizeof(ParticleInstance));
    gl::EnableVertexAttribArray(1);
    gl::VertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(0));
    gl::VertexAttribDivisor(1, 1);

    gl::EnableVertexAttribArray(2);
    gl::VertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(3 * sizeof(float)));
    gl::VertexAttribDivisor(2, 1);

    gl::EnableVertexAttribArray(3);
    gl::VertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(4 * sizeof(float)));
    gl::VertexAttribDivisor(3, 1);

    gl::BindVertexArray(0);
    gl::BindBuffer(GL_ARRAY_BUFFER, 0);
    return true;
}

void ParticleSystem::ShutdownGL() noexcept {
    if (gl::IsLoaded()) {
        if (instance_vbo_ != 0) {
            gl::DeleteBuffers(1, &instance_vbo_);
        }
        if (quad_vbo_ != 0) {
            gl::DeleteBuffers(1, &quad_vbo_);
        }
        if (vao_ != 0) {
            gl::DeleteVertexArrays(1, &vao_);
        }
    }
    instance_vbo_ = 0;
    quad_vbo_ = 0;
    vao_ = 0;
    last_draw_calls_ = 0;
    shader_.Destroy();
}

void ParticleSystem::Clear() noexcept {
    for (auto& p : pool_) {
        p.active = false;
    }
    active_count_ = 0;
    last_draw_calls_ = 0;
}

void ParticleSystem::SpawnInternal(const Vec3& pos, const Vec3& vel, const Vec3& color,
                                   float size, float max_life, BlendMode blend_mode) noexcept {
    if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z) ||
        !std::isfinite(vel.x) || !std::isfinite(vel.y) || !std::isfinite(vel.z)) {
        return;
    }
    const float safe_life = std::isfinite(max_life) ? std::max(max_life, 0.01f) : 0.01f;
    const float safe_size = std::isfinite(size) ? std::max(size, 0.1f) : 1.0f;

    // Prefer an inactive slot before overwriting
    size_t idx = next_slot_;
    for (size_t i = 0; i < MAX_PARTICLES; ++i) {
        size_t candidate = (next_slot_ + i) % MAX_PARTICLES;
        if (!pool_[candidate].active) {
            idx = candidate;
            break;
        }
    }
    Particle& p = pool_[idx];
    p.pos = pos;
    p.vel = vel;
    p.color = color;
    p.size = safe_size;
    p.life = safe_life;
    p.max_life = safe_life;
    p.active = true;
    p.blend_mode = blend_mode;
    next_slot_ = (idx + 1) % MAX_PARTICLES;
}

void ParticleSystem::Spawn(const Vec3& pos, const Vec3& vel, const Vec3& color,
                           float size, float max_life) noexcept {
    SpawnInternal(pos, vel, color, size, max_life, BlendMode::Additive);
}

void ParticleSystem::SpawnSmoke(const Vec3& pos, const Vec3& vel, const Vec3& color,
                                float size, float max_life) noexcept {
    SpawnInternal(pos, vel, color, size, max_life, BlendMode::AlphaSmoke);
}

void ParticleSystem::EmitCarEffects(const CarState& car, bool is_boosting, float dt,
                                    BoostStyle boost_style, float time_sec,
                                    TrailStyle trail_style) noexcept {
    if (car.is_demolished) {
        return;
    }
    const Mat3 basis = car.orient.ToMat3();
    const Vec3 back = -basis.Forward();
    const Vec3 left = basis.Left();
    const Vec3 up = basis.Up();

    if (is_boosting && car.boost > 0.1f) {
        const int count = (dt > 0.01f) ? 2 : 1;
        for (int i = 0; i < count; ++i) {
            const float side = (count == 2) ? ((i == 0) ? -8.5f : 8.5f) : ((NextRand01() - 0.5f) * 14.0f);
            Vec3 nozzle = car.pos + back * 50.0f + left * side + up * 15.0f;
            Vec3 jitter{
                (NextRand01() - 0.5f) * 180.0f,
                (NextRand01() - 0.5f) * 180.0f,
                (NextRand01() - 0.5f) * 140.0f
            };
            Vec3 vel = car.vel * 0.25f + back * (480.0f + NextRand01() * 220.0f) + jitter;
            Vec3 col{1.0f, 0.58f + NextRand01() * 0.3f, 0.14f};
            if (car.disruptor_active) {
                col = Vec3{0.95f, 0.25f, 0.95f};
            } else {
                switch (boost_style) {
                case BoostStyle::Standard:
                    col = Vec3{1.0f, 0.58f + NextRand01() * 0.30f, 0.14f};
                    break;
                case BoostStyle::PlasmaBlue:
                    col = Vec3{0.18f + NextRand01() * 0.22f, 0.78f + NextRand01() * 0.20f, 1.0f};
                    break;
                case BoostStyle::Emerald:
                    col = Vec3{0.18f, 0.90f + NextRand01() * 0.10f, 0.38f + NextRand01() * 0.20f};
                    break;
                case BoostStyle::Inferno:
                    col = Vec3{1.0f, 0.18f + NextRand01() * 0.34f, 0.06f};
                    break;
                case BoostStyle::Rainbow:
                    col = RainbowColor(time_sec * 1.15f + NextRand01() * 0.25f);
                    break;
                case BoostStyle::Frost:
                    col = Vec3{0.72f + NextRand01() * 0.26f, 0.92f + NextRand01() * 0.08f, 1.0f};
                    break;
                case BoostStyle::DarkMatter:
                    col = (NextRand01() < 0.35f) ? Vec3{0.96f, 0.22f, 0.88f}
                                                 : Vec3{0.42f, 0.12f, 0.82f};
                    break;
                }
            }
            Spawn(nozzle, vel, col, 22.0f + NextRand01() * 10.0f, 0.24f + NextRand01() * 0.10f);
        }
    }

    if (car.is_supersonic) {
        Vec3 col = (car.team == Team::Blue) ? Vec3{0.45f, 0.85f, 1.0f} : Vec3{1.0f, 0.72f, 0.35f};
        switch (trail_style) {
        case TrailStyle::Classic:
            break;
        case TrailStyle::NeonCyan:
            col = (NextRand01() < 0.35f) ? Vec3{0.78f, 0.98f, 1.00f} : Vec3{0.08f, 0.92f, 1.00f};
            break;
        case TrailStyle::SolarGold:
            col = (NextRand01() < 0.35f) ? Vec3{1.00f, 0.94f, 0.45f} : Vec3{1.00f, 0.66f, 0.08f};
            break;
        case TrailStyle::Crimson:
            col = (NextRand01() < 0.30f) ? Vec3{1.00f, 0.36f, 0.28f} : Vec3{0.92f, 0.08f, 0.14f};
            break;
        case TrailStyle::Rainbow:
            col = RainbowColor(time_sec * 1.4f + NextRand01() * 0.18f);
            break;
        case TrailStyle::VoidPurple:
            col = (NextRand01() < 0.35f) ? Vec3{0.92f, 0.24f, 1.00f} : Vec3{0.44f, 0.10f, 0.86f};
            break;
        }
        for (float side : {-26.0f, 26.0f}) {
            Vec3 trail_pos = car.pos + back * 46.0f + up * 11.0f + left * side;
            Spawn(trail_pos, back * 140.0f, col, 13.0f, 0.22f);
        }
    }
}

void ParticleSystem::EmitFromEvents(const PhysicsSnapshot& snap, const StepEvents& events, float dt,
                                    GoalExplosionStyle goal_style, bool emit_supersonic) noexcept {
    // Ball touches -> warm fiery orange/gold sparks
    for (uint8_t i = 0; i < events.num_ball_touches; ++i) {
        const auto& touch = events.ball_touches[i];
        int burst = std::clamp(static_cast<int>(touch.impulse_mag / 1200.0f), 6, 20);
        for (int k = 0; k < burst; ++k) {
            Vec3 rand_dir{
                NextRand01() * 2.0f - 1.0f,
                NextRand01() * 2.0f - 1.0f,
                NextRand01() * 1.5f
            };
            Vec3 vel = rand_dir.NormalizedSafe(Vec3::UnitZ()) * (380.0f + NextRand01() * 720.0f);
            const float hot = NextRand01();
            Vec3 col = (hot > 0.78f)
                           ? Vec3{1.0f, 0.94f, 0.72f}
                           : Vec3{1.0f, 0.48f + hot * 0.36f, 0.08f + hot * 0.14f};
            Spawn(touch.contact_point, vel, col, 17.0f + NextRand01() * 10.0f, 0.32f + NextRand01() * 0.22f);
        }
    }

    // Demos -> fiery explosion
    for (uint8_t i = 0; i < events.num_demos; ++i) {
        const auto& demo = events.demos[i];
        for (int k = 0; k < 36; ++k) {
            Vec3 rand_dir{
                NextRand01() * 2.0f - 1.0f,
                NextRand01() * 2.0f - 1.0f,
                NextRand01() * 1.4f
            };
            Vec3 vel = rand_dir.NormalizedSafe(Vec3::UnitZ()) * (500.0f + NextRand01() * 1400.0f);
            Vec3 col = (k % 2 == 0) ? Vec3{1.0f, 0.45f, 0.12f} : Vec3{0.98f, 0.88f, 0.30f};
            Spawn(demo.pos, vel, col, 36.0f + NextRand01() * 22.0f, 0.55f + NextRand01() * 0.35f);
        }
    }

    // Goal explosion styled by scorer's loadout
    if (events.goal_scored) {
        Vec3 team_col = (events.scoring_team == Team::Blue) ? Vec3{0.00f, 0.72f, 1.0f} : Vec3{1.0f, 0.44f, 0.04f};
        constexpr float kTwoPi = 6.28318530718f;
        for (int k = 0; k < 110; ++k) {
            Vec3 vel{};
            Vec3 c = team_col;
            float sz = 44.0f + NextRand01() * 28.0f;
            float life = 0.85f + NextRand01() * 0.55f;

            if (goal_style == GoalExplosionStyle::Shockwave && k < 56) {
                float ang = (kTwoPi * static_cast<float>(k)) / 56.0f;
                vel = Vec3{std::cos(ang) * 2100.0f, std::sin(ang) * 2100.0f, (NextRand01() - 0.5f) * 180.0f};
                c = (k % 2 == 0) ? Vec3{0.92f, 0.98f, 1.0f} : team_col;
                sz = 56.0f;
            } else {
                Vec3 rand_dir{
                    NextRand01() * 2.0f - 1.0f,
                    NextRand01() * 2.0f - 1.0f,
                    NextRand01() * 1.6f - 0.2f
                };
                vel = rand_dir.NormalizedSafe(Vec3::UnitZ()) * (700.0f + NextRand01() * 2300.0f);
                switch (goal_style) {
                case GoalExplosionStyle::Classic:
                    c = (k % 3 == 0) ? Vec3{1.0f, 0.96f, 0.88f} : team_col;
                    break;
                case GoalExplosionStyle::Supernova:
                    c = (k % 3 == 0) ? Vec3{1.0f, 0.84f, 0.22f}
                                     : ((k % 3 == 1) ? Vec3{0.68f, 0.22f, 1.0f} : Vec3{1.0f, 0.96f, 1.0f});
                    sz += 12.0f;
                    break;
                case GoalExplosionStyle::Inferno:
                    c = (k % 2 == 0) ? Vec3{1.0f, 0.24f, 0.06f} : Vec3{1.0f, 0.78f, 0.14f};
                    break;
                case GoalExplosionStyle::Frostbite:
                    c = (k % 2 == 0) ? Vec3{0.42f, 0.92f, 1.0f} : Vec3{0.92f, 0.98f, 1.0f};
                    break;
                case GoalExplosionStyle::Rainbow:
                    c = RainbowColor(static_cast<float>(k) / 36.0f);
                    break;
                case GoalExplosionStyle::Shockwave:
                    c = Vec3{0.85f, 0.96f, 1.0f};
                    break;
                }
            }
            Spawn(snap.ball.pos, vel, c, sz, life);
        }
    }

    // Heatseeker ball trail (only after first touch when seeking is engaged!)
    if (snap.heatseeker.active && snap.heatseeker.is_seeking && snap.ball.vel.LengthSq() > 400.0f * 400.0f) {
        const Vec3 team_col = (snap.heatseeker.target_team == Team::Orange)
                                  ? Vec3{0.18f, 0.86f, 1.00f}
                                  : Vec3{1.00f, 0.46f, 0.10f};
        Vec3 c = Vec3::Lerp(team_col, Vec3{1.0f, 0.14f, 0.80f}, std::clamp(snap.heatseeker.intensity, 0.0f, 1.0f));
        Vec3 offset{
            (NextRand01() - 0.5f) * 35.0f,
            (NextRand01() - 0.5f) * 35.0f,
            (NextRand01() - 0.5f) * 35.0f
        };
        Spawn(snap.ball.pos + offset, -snap.ball.vel * 0.08f, c, 26.0f + snap.heatseeker.intensity * 18.0f,
              0.22f + dt);
    }

    if (emit_supersonic) {
        for (uint8_t i = 0; i < snap.num_cars; ++i) {
            const auto& car = snap.cars[i];
            if (car.is_supersonic || car.disruptor_active) {
                EmitCarEffects(car, car.disruptor_active, dt);
            }
        }
    }
}

void ParticleSystem::EmitFromGameEvents(const PhysicsSnapshot& snap,
                                        const GameEvents& events,
                                        GoalExplosionStyle goal_style,
                                        bool emit_car_effects) noexcept {
    // 1. Ball collision sparks (additive)
    const size_t n_ball = std::min<size_t>(events.num_ball_impacts, events.ball_impacts.size());
    for (size_t i = 0; i < n_ball; ++i) {
        const auto& bi = events.ball_impacts[i];
        const int burst = std::clamp(static_cast<int>(bi.impact_force / 1100.0f), 6, 22);
        for (int k = 0; k < burst; ++k) {
            Vec3 rand_dir{
                NextRand01() * 2.0f - 1.0f,
                NextRand01() * 2.0f - 1.0f,
                NextRand01() * 1.5f
            };
            Vec3 dir = (rand_dir + bi.normal * 0.45f).NormalizedSafe(Vec3::UnitZ());
            Vec3 vel = dir * (400.0f + NextRand01() * 760.0f);
            const float hot = NextRand01();
            Vec3 col = (hot > 0.78f)
                           ? Vec3{1.0f, 0.95f, 0.76f}
                           : ((bi.team == Team::Blue && hot < 0.25f)
                                  ? Vec3{0.25f, 0.80f, 1.0f}
                                  : Vec3{1.0f, 0.50f + hot * 0.36f, 0.08f + hot * 0.14f});
            Spawn(bi.world_pos, vel, col, 16.0f + NextRand01() * 10.0f, 0.28f + NextRand01() * 0.20f);
        }
    }

    // 2. World / car-car / demo impacts (additive sparks)
    const size_t n_world = std::min<size_t>(events.num_world_impacts, events.world_impacts.size());
    for (size_t i = 0; i < n_world; ++i) {
        const auto& wi = events.world_impacts[i];
        if (wi.is_demo) {
            for (int k = 0; k < 36; ++k) {
                Vec3 rand_dir{
                    NextRand01() * 2.0f - 1.0f,
                    NextRand01() * 2.0f - 1.0f,
                    NextRand01() * 1.4f
                };
                Vec3 vel = rand_dir.NormalizedSafe(Vec3::UnitZ()) * (500.0f + NextRand01() * 1400.0f);
                Vec3 col = (k % 2 == 0) ? Vec3{1.0f, 0.45f, 0.12f} : Vec3{0.98f, 0.88f, 0.30f};
                Spawn(wi.world_pos, vel, col, 36.0f + NextRand01() * 22.0f, 0.55f + NextRand01() * 0.35f);
            }
        } else if (wi.impact_force > 260.0f) {
            const int count = std::clamp(static_cast<int>(wi.impact_force / 220.0f), 3, 10);
            for (int k = 0; k < count; ++k) {
                Vec3 rand_dir{
                    NextRand01() * 2.0f - 1.0f,
                    NextRand01() * 2.0f - 1.0f,
                    NextRand01() * 1.2f
                };
                Vec3 dir = (rand_dir + wi.normal * 0.6f).NormalizedSafe(Vec3::UnitZ());
                Vec3 col = wi.is_car_car ? Vec3{1.0f, 0.72f, 0.28f} : Vec3{0.92f, 0.86f, 0.72f};
                Spawn(wi.world_pos, dir * (280.0f + NextRand01() * 480.0f),
                      col, 11.0f + NextRand01() * 7.0f, 0.20f + NextRand01() * 0.14f);
            }
            // Heavy floor landing dust ring
            if (wi.is_floor && wi.impact_force > 380.0f) {
                const int dust_n = std::clamp(static_cast<int>(wi.impact_force / 180.0f), 4, 9);
                for (int k = 0; k < dust_n; ++k) {
                    const float ang = (static_cast<float>(k) / static_cast<float>(dust_n)) * 6.2831853f +
                                      NextRand01() * 0.4f;
                    Vec3 radial{std::cos(ang), std::sin(ang), 0.22f + NextRand01() * 0.18f};
                    const float shade = 0.74f + NextRand01() * 0.16f;
                    SpawnSmoke(wi.world_pos + Vec3{0.0f, 0.0f, 6.0f},
                               radial * (210.0f + NextRand01() * 190.0f),
                               Vec3{shade, shade, shade * 0.96f},
                               16.0f + NextRand01() * 10.0f, 0.30f + NextRand01() * 0.16f);
                }
            }
        }
    }

    // 3. Goal explosion bursts (additive)
    if (events.goal.scored) {
        StepEvents goal_step{};
        goal_step.goal_scored = true;
        goal_step.scoring_team = events.goal.scoring_team;
        PhysicsSnapshot goal_snap = snap;
        goal_snap.ball.pos = events.goal.goal_pos;
        EmitFromEvents(goal_snap, goal_step, events.dt, goal_style, false);
    }

    // 4. Per-car boost trail, supersonic ribbons, and alpha-blended drift smoke
    const size_t n_cars = std::min<size_t>({
        static_cast<size_t>(events.num_cars),
        static_cast<size_t>(snap.num_cars),
        events.cars.size(),
        snap.cars.size()
    });
    for (size_t i = 0; i < n_cars; ++i) {
        const CarState& car = snap.cars[i];
        const CarEventFrame& cf = events.cars[i];
        if (car.is_demolished) {
            continue;
        }
        if (emit_car_effects && (cf.is_boosting || cf.is_supersonic)) {
            EmitCarEffects(car, cf.is_boosting, events.dt);
        }
        if (cf.boost_started) {
            const Mat3 basis = car.orient.ToMat3();
            const Vec3 back = -basis.Forward();
            const Vec3 up = basis.Up();
            for (int k = 0; k < 5; ++k) {
                Vec3 jitter{(NextRand01() - 0.5f) * 220.0f, (NextRand01() - 0.5f) * 220.0f, NextRand01() * 120.0f};
                Spawn(car.pos + back * 50.0f + up * 14.0f, back * 520.0f + jitter,
                      Vec3{1.0f, 0.78f, 0.30f}, 26.0f, 0.24f);
            }
        }
        if (cf.is_drifting && cf.drift_intensity > 0.05f) {
            const Mat3 basis = car.orient.ToMat3();
            const Vec3 back = -basis.Forward();
            const Vec3 left = basis.Left();
            const Vec3 up = basis.Up();
            for (float side : {-30.5f, 30.5f}) {
                Vec3 tire_pos = car.pos + back * 34.0f + left * side + up * 4.5f;
                Vec3 drift_vel = -car.vel * 0.14f + up * (65.0f + 75.0f * cf.drift_intensity) +
                                 Vec3{(NextRand01() - 0.5f) * 90.0f, (NextRand01() - 0.5f) * 90.0f, 0.0f};
                const float shade = 0.72f + NextRand01() * 0.14f;
                SpawnSmoke(tire_pos, drift_vel, Vec3{shade, shade + 0.02f, shade + 0.05f},
                           14.0f + 12.0f * cf.drift_intensity, 0.32f + 0.18f * cf.drift_intensity);
                if (cf.drift_intensity > 0.50f && NextRand01() < 0.35f) {
                    Spawn(tire_pos, drift_vel * 1.4f + up * 90.0f,
                          Vec3{1.0f, 0.78f, 0.32f}, 8.0f + NextRand01() * 5.0f, 0.14f);
                }
            }
        }
    }
}

void ParticleSystem::Update(float dt) noexcept {
    if (!std::isfinite(dt) || dt <= 0.0f) {
        return;
    }
    size_t count = 0;
    for (auto& p : pool_) {
        if (!p.active) {
            continue;
        }
        p.life -= dt;
        if (p.life <= 0.0f) {
            p.active = false;
            continue;
        }
        p.pos += p.vel * dt;
        p.vel *= std::max(0.0f, 1.0f - 1.5f * dt);
        ++count;
    }
    active_count_ = count;
}

void ParticleSystem::Render(const Camera& cam, const Mat4& view_proj) {
    last_draw_calls_ = 0;
    if (!shader_.IsValid() || vao_ == 0 || quad_vbo_ == 0 || instance_vbo_ == 0) {
        return;
    }

    size_t smoke_count = 0;
    size_t add_count = 0;
    for (const auto& p : pool_) {
        if (!p.active) {
            continue;
        }
        const float t = std::clamp(p.life / p.max_life, 0.0f, 1.0f);
        if (p.blend_mode == BlendMode::AlphaSmoke) {
            const float half = p.size * (0.85f + 0.65f * (1.0f - t));
            const float a = t * 0.48f;
            scratch_smoke_[smoke_count++] = {p.pos.x, p.pos.y, p.pos.z, half, p.color.x, p.color.y, p.color.z, a};
        } else {
            const float half = p.size * (0.45f + 0.55f * t);
            const float a = t * 0.90f;
            scratch_additive_[add_count++] = {p.pos.x, p.pos.y, p.pos.z, half, p.color.x, p.color.y, p.color.z, a};
        }
    }

    if (smoke_count == 0 && add_count == 0) {
        return;
    }

    const Vec3 fwd = (cam.Target() - cam.Position()).NormalizedSafe(Vec3::UnitY());
    const Vec3 right = fwd.Cross(cam.Up()).NormalizedSafe(Vec3::UnitX());
    const Vec3 up = right.Cross(fwd).NormalizedSafe(Vec3::UnitZ());

    gl::Enable(GL_BLEND);
    gl::DepthMask(GL_FALSE);

    shader_.Use();
    shader_.SetMat4("u_view_proj", view_proj.Data());
    shader_.SetVec3("u_cam_right", right);
    shader_.SetVec3("u_cam_up", up);

    gl::BindVertexArray(vao_);
    gl::BindBuffer(GL_ARRAY_BUFFER, instance_vbo_);

    // Batch 1: Alpha-blended drift smoke
    if (smoke_count > 0) {
        gl::BlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        gl::BufferSubData(GL_ARRAY_BUFFER, 0,
                          static_cast<GLsizeiptr>(smoke_count * sizeof(ParticleInstance)),
                          scratch_smoke_.data());
        gl::DrawArraysInstanced(GL_TRIANGLES, 0, 6, static_cast<GLsizei>(smoke_count));
        ++last_draw_calls_;
    }

    // Batch 2: Additive boost trail, sparks, supersonic & goal explosions
    if (add_count > 0) {
        gl::BlendFunc(GL_SRC_ALPHA, GL_ONE);
        gl::BufferSubData(GL_ARRAY_BUFFER, 0,
                          static_cast<GLsizeiptr>(add_count * sizeof(ParticleInstance)),
                          scratch_additive_.data());
        gl::DrawArraysInstanced(GL_TRIANGLES, 0, 6, static_cast<GLsizei>(add_count));
        ++last_draw_calls_;
    }

    gl::BindVertexArray(0);
    gl::BindBuffer(GL_ARRAY_BUFFER, 0);

    gl::DepthMask(GL_TRUE);
    gl::BlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
}

} // namespace rl
