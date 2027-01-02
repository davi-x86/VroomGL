#include "render/renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace rl {

namespace {

constexpr const char* kWorldVertSrc = R"GLSL(
#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_color;
layout(location = 3) in vec2 a_uv;

uniform mat4 u_model;
uniform mat4 u_view_proj;

out vec3 v_world_pos;
out vec3 v_world_normal;
out vec3 v_color;
out vec2 v_uv;

void main() {
    vec4 wp = u_model * vec4(a_pos, 1.0);
    v_world_pos = wp.xyz;
    v_world_normal = normalize(mat3(u_model) * a_normal);
    v_color = a_color;
    v_uv = a_uv;
    gl_Position = u_view_proj * wp;
}
)GLSL";

constexpr const char* kWorldFragSrc = R"GLSL(
#version 330 core
in vec3 v_world_pos;
in vec3 v_world_normal;
in vec3 v_color;
in vec2 v_uv;

uniform vec3 u_cam_pos;
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient_low;
uniform vec3 u_ambient_high;
uniform vec3 u_tint;
uniform vec3 u_emissive;
uniform float u_alpha;
uniform sampler2D u_decal_tex;
uniform int u_has_decal;
uniform int u_decal_tint_mode;
uniform vec3 u_accent_color;
uniform vec3 u_finish_params; // x=spec_strength, y=shininess, z=rim_strength
uniform int u_is_pearlescent;
uniform int u_is_car_body;
uniform int u_surface_mode; // 0=default/car, 1=arena_floor, 2=arena_wall, 3=boost_pad, 4=ceiling
uniform float u_time;
uniform vec3 u_ball_light_pos;
uniform vec3 u_ball_light_color;
uniform float u_ball_light_strength;

out vec4 frag_color;

void main() {
    vec3 N = normalize(v_world_normal);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_light_dir);

    bool is_painted_panel = (u_is_car_body == 0) || (v_uv.x >= 0.0) ||
                            (v_color.r > 0.97 && v_color.g > 0.97 && v_color.b > 0.97);
    vec3 base = is_painted_panel ? (v_color * u_tint) : v_color;
    vec3 auto_emissive = vec3(0.0);
    if (u_is_car_body != 0 && !is_painted_panel && max(v_color.r, max(v_color.g, v_color.b)) > 0.80) {
        auto_emissive = v_color * 0.55;
    }

    // Custom / built-in decal overlay on UV-mapped painted car panels
    if (u_has_decal != 0 && v_uv.x >= 0.0 && v_uv.y >= 0.0) {
        vec4 d = texture(u_decal_tex, v_uv);
        vec3 decal_rgb = (u_decal_tint_mode != 0) ? (d.rgb * u_accent_color) : d.rgb;
        base = mix(base, decal_rgb, d.a);
    }

    // Lean geometric shader patterns for speed & distance perception (Intel HD 2500 budget)
    if (u_surface_mode == 1) {
        vec2 grid = abs(fract(v_world_pos.xy * (1.0 / 512.0)) - 0.5);
        float line = smoothstep(0.47, 0.495, max(grid.x, grid.y));
        vec2 micro = abs(fract(vec2(v_world_pos.x + v_world_pos.y, v_world_pos.x - v_world_pos.y) * (1.0 / 512.0)) - 0.5);
        float diag = smoothstep(0.475, 0.498, max(micro.x, micro.y));
        float pat = clamp(line * 0.22 + diag * 0.10, 0.0, 0.28);
        float is_line = smoothstep(0.55, 0.85, max(v_color.r, max(v_color.g, v_color.b)));
        base *= (1.0 + pat * (1.0 - is_line));
    } else if (u_surface_mode == 2) {
        float z_band = smoothstep(0.46, 0.50, abs(fract(v_world_pos.z * (1.0 / 256.0)) - 0.5));
        float diag_w = smoothstep(0.47, 0.50, abs(fract((v_world_pos.x + v_world_pos.y + v_world_pos.z) * (1.0 / 512.0)) - 0.5));
        if (u_alpha < 0.99) {
            // Architectural glass mullions & crisp cool Fresnel sheen for Futura Garden glass walls
            float pane_v = smoothstep(0.475, 0.50, abs(fract((v_world_pos.x + v_world_pos.y) * (1.0 / 512.0)) - 0.5));
            float frame = clamp(max(z_band * 0.72, pane_v * 0.65), 0.0, 1.0);
            base = mix(vec3(0.76, 0.92, 0.98), vec3(0.95, 0.98, 1.00), frame);
            auto_emissive += vec3(0.10, 0.22, 0.26) * frame;
        } else {
            base *= (1.0 + z_band * 0.14 + diag_w * 0.10);
        }
    } else if (u_surface_mode == 3) {
        float active_glow = step(0.01, dot(u_emissive, vec3(1.0)));
        float pulse = 0.72 + 0.28 * sin(u_time * 5.2);
        float ring_mask = smoothstep(0.65, 0.95, max(v_color.r, max(v_color.g, v_color.b)));
        auto_emissive += u_tint * (active_glow * ring_mask * pulse * 0.55);
    } else if (u_surface_mode == 4) {
        float wave = 0.88 + 0.12 * sin(u_time * 2.0 + v_world_pos.y * 0.002);
        auto_emissive *= wave;
    }

    // Per-arena hemisphere ambient (turf bounce below, sky dome above)
    float hemi = 0.5 + 0.5 * N.z;
    vec3 ambient = mix(u_ambient_low, u_ambient_high, hemi);

    // Directional diffuse + Blinn-Phong specular controlled by paint finish
    float ndotl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float spec_mult = is_painted_panel ? u_finish_params.x : 0.22;
    float shininess = is_painted_panel ? max(u_finish_params.y, 1.0) : 24.0;
    float spec = pow(max(dot(N, H), 0.0), shininess) * spec_mult;

    // Rim lighting (+ Pearlescent accent sheen on painted panels)
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    vec3 rim_col = (u_is_pearlescent != 0 && is_painted_panel) ? u_accent_color : vec3(0.60);
    float rim_str = is_painted_panel ? u_finish_params.z : 0.14;
    vec3 rim = rim_col * (fresnel * rim_str);

    vec3 lit = base * (ambient + u_light_color * ndotl) + vec3(spec) + rim + u_emissive + auto_emissive;

    // Dynamic Heatseeker neon ball point-light illuminating nearby turf, walls & cars
    if (u_ball_light_strength > 0.001) {
        vec3 to_ball = u_ball_light_pos - v_world_pos;
        float dist_sq = dot(to_ball, to_ball);
        float atten = 1.0 / (1.0 + dist_sq * 0.0000016);
        vec3 Lb = to_ball * inversesqrt(max(dist_sq, 1.0));
        float ndotlb = max(dot(N, Lb), 0.0) * 0.78 + 0.22;
        lit += (base * 0.85 + vec3(0.15)) * u_ball_light_color * (atten * ndotlb * u_ball_light_strength);
    }

    frag_color = vec4(lit, u_alpha);
}
)GLSL";

constexpr const char* kBlitVertSrc = R"GLSL(
#version 330 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;

out vec2 v_uv;

void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
)GLSL";

constexpr const char* kBlitFragSrc = R"GLSL(
#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 frag_color;

void main() {
    frag_color = texture(u_tex, v_uv);
}
)GLSL";

const std::array<BoostPadState, cfg::NUM_BOOST_PADS>& DefaultBoostPads() {
    static const std::array<BoostPadState, cfg::NUM_BOOST_PADS> kPads = {{
        // 6 Large pads
        {{-3072.0f, -4096.0f, 73.0f}, true, true, 0.0f},
        {{ 3072.0f, -4096.0f, 73.0f}, true, true, 0.0f},
        {{-3072.0f,  4096.0f, 73.0f}, true, true, 0.0f},
        {{ 3072.0f,  4096.0f, 73.0f}, true, true, 0.0f},
        {{-3584.0f,     0.0f, 73.0f}, true, true, 0.0f},
        {{ 3584.0f,     0.0f, 73.0f}, true, true, 0.0f},
        // 28 Small pads
        {{    0.0f, -4240.0f, 70.0f}, false, true, 0.0f},
        {{-1792.0f, -4184.0f, 70.0f}, false, true, 0.0f},
        {{ 1792.0f, -4184.0f, 70.0f}, false, true, 0.0f},
        {{ -940.0f, -3308.0f, 70.0f}, false, true, 0.0f},
        {{  940.0f, -3308.0f, 70.0f}, false, true, 0.0f},
        {{    0.0f, -2816.0f, 70.0f}, false, true, 0.0f},
        {{-3584.0f, -2484.0f, 70.0f}, false, true, 0.0f},
        {{ 3584.0f, -2484.0f, 70.0f}, false, true, 0.0f},
        {{-1788.0f, -2300.0f, 70.0f}, false, true, 0.0f},
        {{ 1788.0f, -2300.0f, 70.0f}, false, true, 0.0f},
        {{-2048.0f, -1036.0f, 70.0f}, false, true, 0.0f},
        {{ 2048.0f, -1036.0f, 70.0f}, false, true, 0.0f},
        {{    0.0f, -1024.0f, 70.0f}, false, true, 0.0f},
        {{-1024.0f,     0.0f, 70.0f}, false, true, 0.0f},
        {{ 1024.0f,     0.0f, 70.0f}, false, true, 0.0f},
        {{    0.0f,  1024.0f, 70.0f}, false, true, 0.0f},
        {{-2048.0f,  1036.0f, 70.0f}, false, true, 0.0f},
        {{ 2048.0f,  1036.0f, 70.0f}, false, true, 0.0f},
        {{-1788.0f,  2300.0f, 70.0f}, false, true, 0.0f},
        {{ 1788.0f,  2300.0f, 70.0f}, false, true, 0.0f},
        {{-3584.0f,  2484.0f, 70.0f}, false, true, 0.0f},
        {{ 3584.0f,  2484.0f, 70.0f}, false, true, 0.0f},
        {{    0.0f,  2816.0f, 70.0f}, false, true, 0.0f},
        {{ -940.0f,  3308.0f, 70.0f}, false, true, 0.0f},
        {{  940.0f,  3308.0f, 70.0f}, false, true, 0.0f},
        {{-1792.0f,  4184.0f, 70.0f}, false, true, 0.0f},
        {{ 1792.0f,  4184.0f, 70.0f}, false, true, 0.0f},
        {{    0.0f,  4240.0f, 70.0f}, false, true, 0.0f}
    }};
    return kPads;
}

} // namespace

void Renderer::GpuMesh::Upload(const MeshData& data) {
    Destroy();
    if (data.vertices.empty() || data.indices.empty() || !gl::IsLoaded()) {
        return;
    }

    gl::GenVertexArrays(1, &vao);
    gl::GenBuffers(1, &vbo);
    gl::GenBuffers(1, &ebo);

    gl::BindVertexArray(vao);
    gl::BindBuffer(GL_ARRAY_BUFFER, vbo);
    gl::BufferData(GL_ARRAY_BUFFER,
                   static_cast<GLsizeiptr>(data.vertices.size() * sizeof(MeshVertex)),
                   data.vertices.data(), GL_STATIC_DRAW);

    gl::BindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    gl::BufferData(GL_ELEMENT_ARRAY_BUFFER,
                   static_cast<GLsizeiptr>(data.indices.size() * sizeof(uint32_t)),
                   data.indices.data(), GL_STATIC_DRAW);

    const GLsizei stride = static_cast<GLsizei>(sizeof(MeshVertex));
    gl::EnableVertexAttribArray(0);
    gl::VertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(0));
    gl::EnableVertexAttribArray(1);
    gl::VertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(sizeof(Vec3)));
    gl::EnableVertexAttribArray(2);
    gl::VertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(2 * sizeof(Vec3)));
    gl::EnableVertexAttribArray(3);
    gl::VertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(3 * sizeof(Vec3)));

    gl::BindVertexArray(0);
    index_count = static_cast<GLsizei>(data.indices.size());
}

void Renderer::GpuMesh::Destroy() noexcept {
    if (gl::IsLoaded()) {
        if (ebo != 0) gl::DeleteBuffers(1, &ebo);
        if (vbo != 0) gl::DeleteBuffers(1, &vbo);
        if (vao != 0) gl::DeleteVertexArrays(1, &vao);
    }
    vao = 0;
    vbo = 0;
    ebo = 0;
    index_count = 0;
}

void Renderer::GpuMesh::Draw(GLenum mode) const noexcept {
    if (vao == 0 || index_count == 0) {
        return;
    }
    gl::BindVertexArray(vao);
    gl::DrawElements(mode, index_count, GL_UNSIGNED_INT, nullptr);
    gl::BindVertexArray(0);
}

Renderer::~Renderer() {
    Shutdown();
}

bool Renderer::Initialize(int window_w, int window_h, float resolution_scale) {
    Shutdown();
    if (!gl::IsLoaded()) {
        return false;
    }

    std::string err;
    if (!world_shader_.CompileFromSource(kWorldVertSrc, kWorldFragSrc, &err)) {
        std::fprintf(stderr, "[Renderer] World shader failed: %s\n", err.c_str());
        return false;
    }
    if (!blit_shader_.CompileFromSource(kBlitVertSrc, kBlitFragSrc, &err)) {
        std::fprintf(stderr, "[Renderer] Blit shader failed: %s\n", err.c_str());
        return false;
    }

    // Upload procedural meshes (arena, per-theme exterior backdrops, all 6 car bodies, wheels, toppers, ball)
    arena_floor_.Upload(mesh_gen::GenerateArenaFloor());
    arena_walls_.Upload(mesh_gen::GenerateArenaWalls());
    arena_ceiling_grid_.Upload(mesh_gen::GenerateArenaCeilingGridLines());
    for (size_t i = 0; i < cosmetics::NUM_ARENA_THEMES; ++i) {
        arena_backdrops_[i].Upload(mesh_gen::GenerateArenaBackdrop(static_cast<ArenaTheme>(i)));
    }
    for (size_t i = 0; i < cosmetics::NUM_CAR_BODIES; ++i) {
        car_bodies_[i].Upload(mesh_gen::GenerateCarBody(static_cast<CarBodyId>(i)));
    }
    for (size_t i = 0; i < cosmetics::NUM_WHEEL_STYLES; ++i) {
        wheels_[i].Upload(mesh_gen::GenerateWheelStyled(static_cast<WheelStyle>(i), 12.5f, 10.5f, 18));
    }
    for (size_t i = 0; i < cosmetics::NUM_TOPPER_STYLES; ++i) {
        toppers_[i].Upload(mesh_gen::GenerateTopper(static_cast<TopperStyle>(i)));
    }
    ball_.Upload(mesh_gen::GenerateBall(cfg::BALL_RADIUS, 2));
    beach_ball_.Upload(mesh_gen::GenerateBeachBall(cfg::BALL_RADIUS * 1.35f, 18, 24));
    unit_sphere_.Upload(mesh_gen::GenerateUnitSphere(1));
    boost_base_.Upload(mesh_gen::GenerateBoostPadBase(20));
    indicator_ring_.Upload(mesh_gen::GenerateFlatRing(0.84f, 1.0f, 32));
    car_shadow_disc_.Upload(mesh_gen::GenerateFlatRing(0.0f, 1.0f, 20));
    hitbox_wireframe_.Upload(mesh_gen::GenerateUnitCubeWireframe());
    spikes_.Upload(mesh_gen::GenerateRumbleSpikes());
    rumble_glove_.Upload(mesh_gen::GenerateRumbleBoxingGlove());
    rumble_boot_.Upload(mesh_gen::GenerateRumbleBoot());
    rumble_plunger_.Upload(mesh_gen::GenerateRumblePlunger());
    rumble_hook_.Upload(mesh_gen::GenerateRumbleGrappleHook());
    rumble_magnet_.Upload(mesh_gen::GenerateRumbleMagnet());
    rumble_ice_cage_.Upload(mesh_gen::GenerateRumbleIceCage());
    rumble_cable_.Upload(mesh_gen::GenerateRumbleCable(10));

    // Load built-in + custom decals and ensure UV templates exist on disk
    decals_.InitializeGL("decals");

    // Fullscreen quad for FBO blit
    static constexpr float kQuadVerts[] = {
        -1.0f, -1.0f, 0.0f, 0.0f,
         1.0f, -1.0f, 1.0f, 0.0f,
         1.0f,  1.0f, 1.0f, 1.0f,
        -1.0f, -1.0f, 0.0f, 0.0f,
         1.0f,  1.0f, 1.0f, 1.0f,
        -1.0f,  1.0f, 0.0f, 1.0f
    };
    gl::GenVertexArrays(1, &quad_vao_);
    gl::GenBuffers(1, &quad_vbo_);
    gl::BindVertexArray(quad_vao_);
    gl::BindBuffer(GL_ARRAY_BUFFER, quad_vbo_);
    gl::BufferData(GL_ARRAY_BUFFER, sizeof(kQuadVerts), kQuadVerts, GL_STATIC_DRAW);
    gl::EnableVertexAttribArray(0);
    gl::VertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), reinterpret_cast<const void*>(0));
    gl::EnableVertexAttribArray(1);
    gl::VertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), reinterpret_cast<const void*>(2 * sizeof(float)));
    gl::BindVertexArray(0);

    if (!particles_.InitializeGL()) {
        return false;
    }

    Resize(window_w, window_h, resolution_scale);
    ready_ = (fbo_ != 0);
    return ready_;
}

void Renderer::Shutdown() noexcept {
    decals_.ShutdownGL();
    particles_.ShutdownGL();
    DestroyFBO();

    if (gl::IsLoaded()) {
        if (quad_vbo_ != 0) gl::DeleteBuffers(1, &quad_vbo_);
        if (quad_vao_ != 0) gl::DeleteVertexArrays(1, &quad_vao_);
    }
    quad_vbo_ = 0;
    quad_vao_ = 0;

    arena_floor_.Destroy();
    arena_walls_.Destroy();
    arena_ceiling_grid_.Destroy();
    for (auto& m : arena_backdrops_) m.Destroy();
    for (auto& m : car_bodies_) m.Destroy();
    for (auto& m : wheels_) m.Destroy();
    for (auto& m : toppers_) m.Destroy();
    ball_.Destroy();
    beach_ball_.Destroy();
    unit_sphere_.Destroy();
    boost_base_.Destroy();
    indicator_ring_.Destroy();
    car_shadow_disc_.Destroy();
    hitbox_wireframe_.Destroy();
    spikes_.Destroy();
    rumble_glove_.Destroy();
    rumble_boot_.Destroy();
    rumble_plunger_.Destroy();
    rumble_hook_.Destroy();
    rumble_magnet_.Destroy();
    rumble_ice_cage_.Destroy();
    rumble_cable_.Destroy();

    world_shader_.Destroy();
    blit_shader_.Destroy();
    ready_ = false;
}

bool Renderer::CreateFBO(int w, int h) {
    DestroyFBO();
    fbo_w_ = std::max(1, w);
    fbo_h_ = std::max(1, h);

    gl::GenFramebuffers(1, &fbo_);
    gl::BindFramebuffer(GL_FRAMEBUFFER, fbo_);

    gl::GenTextures(1, &fbo_color_tex_);
    gl::BindTexture(GL_TEXTURE_2D, fbo_color_tex_);
    gl::TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, fbo_w_, fbo_h_, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    gl::FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fbo_color_tex_, 0);

    gl::GenRenderbuffers(1, &fbo_depth_rbo_);
    gl::BindRenderbuffer(GL_RENDERBUFFER, fbo_depth_rbo_);
    gl::RenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, fbo_w_, fbo_h_);
    gl::FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, fbo_depth_rbo_);

    GLenum status = gl::CheckFramebufferStatus(GL_FRAMEBUFFER);
    gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
    gl::BindTexture(GL_TEXTURE_2D, 0);
    gl::BindRenderbuffer(GL_RENDERBUFFER, 0);

    if (status != GL_FRAMEBUFFER_COMPLETE) {
        std::fprintf(stderr, "[Renderer] Offscreen FBO incomplete: 0x%x\n", status);
        DestroyFBO();
        return false;
    }
    return true;
}

void Renderer::DestroyFBO() noexcept {
    if (gl::IsLoaded()) {
        if (fbo_depth_rbo_ != 0) gl::DeleteRenderbuffers(1, &fbo_depth_rbo_);
        if (fbo_color_tex_ != 0) gl::DeleteTextures(1, &fbo_color_tex_);
        if (fbo_ != 0) gl::DeleteFramebuffers(1, &fbo_);
    }
    fbo_depth_rbo_ = 0;
    fbo_color_tex_ = 0;
    fbo_ = 0;
}

void Renderer::Resize(int window_w, int window_h, float resolution_scale) {
    win_w_ = std::max(1, window_w);
    win_h_ = std::max(1, window_h);
    res_scale_ = std::clamp(resolution_scale, 0.25f, 1.0f);

    int target_w = std::max(1, static_cast<int>(std::round(static_cast<float>(win_w_) * res_scale_)));
    int target_h = std::max(1, static_cast<int>(std::round(static_cast<float>(win_h_) * res_scale_)));
    if (fbo_ == 0 || target_w != fbo_w_ || target_h != fbo_h_) {
        CreateFBO(target_w, target_h);
    }
}

void Renderer::UseShader(const Shader& s) noexcept {
    const GLuint pid = s.ProgramId();
    if (pid != 0) {
        s.Use();
        if (active_shader_ != pid) {
            active_shader_ = pid;
            ++current_telemetry_.shader_switches;
        }
    }
}

void Renderer::DrawMeshTransform(const GpuMesh& mesh, const Mat4& model, const Mat4& view_proj,
                                 const Vec3& tint, const Vec3& emissive, float alpha, GLenum mode,
                                 GLuint decal_tex, bool decal_tint_accent,
                                 const Vec3& accent_color, const Vec3& finish_params,
                                 bool is_pearlescent, bool is_car_body,
                                 int surface_mode) {
    world_shader_.SetMat4("u_model", model.Data());
    world_shader_.SetMat4("u_view_proj", view_proj.Data());
    world_shader_.SetVec3("u_tint", tint);
    world_shader_.SetVec3("u_emissive", emissive);
    world_shader_.SetFloat("u_alpha", alpha);
    world_shader_.SetVec3("u_accent_color", accent_color);
    world_shader_.SetVec3("u_finish_params", finish_params);
    world_shader_.SetInt("u_is_pearlescent", is_pearlescent ? 1 : 0);
    world_shader_.SetInt("u_is_car_body", is_car_body ? 1 : 0);
    world_shader_.SetInt("u_surface_mode", surface_mode);

    if (decal_tex != 0) {
        gl::ActiveTexture(GL_TEXTURE0);
        gl::BindTexture(GL_TEXTURE_2D, decal_tex);
        world_shader_.SetInt("u_decal_tex", 0);
        world_shader_.SetInt("u_has_decal", 1);
        world_shader_.SetInt("u_decal_tint_mode", decal_tint_accent ? 1 : 0);
    } else {
        world_shader_.SetInt("u_has_decal", 0);
        world_shader_.SetInt("u_decal_tint_mode", 0);
    }

    mesh.Draw(mode);
    ++current_telemetry_.draw_calls;

    if (decal_tex != 0) {
        gl::BindTexture(GL_TEXTURE_2D, 0);
    }
}

void Renderer::DrawBallIndicators(const BallState& ball, const HeatseekerState& hs, const Mat4& view_proj) {
    const float ball_r = ball.is_beach_ball ? (cfg::BALL_RADIUS * 1.35f) : cfg::BALL_RADIUS;
    Vec3 base_col{0.86f, 0.94f, 1.0f};
    if (hs.active) {
        if (!hs.is_seeking) {
            base_col = Vec3{0.96f, 0.98f, 1.00f};
        } else {
            const Vec3 team_col = (hs.target_team == Team::Orange)
                                      ? Vec3{0.20f, 0.86f, 1.00f}
                                      : Vec3{1.00f, 0.48f, 0.12f};
            base_col = Vec3::Lerp(team_col, Vec3{1.00f, 0.15f, 0.80f}, std::clamp(hs.intensity, 0.0f, 1.0f));
        }
    } else if (ball.is_beach_ball) {
        base_col = Vec3{1.00f, 0.86f, 0.24f};
    }

    // 1. Floor projection circle (Z = 2.5 uu)
    {
        float height_frac = std::clamp(ball.pos.z / 1600.0f, 0.0f, 1.0f);
        float outer_scale = ball_r * (1.05f + 0.25f * height_frac);
        Mat4 m = Mat4::FromTranslationScale({ball.pos.x, ball.pos.y, 2.5f}, {outer_scale, outer_scale, 1.0f});
        DrawMeshTransform(indicator_ring_, m, view_proj, base_col, base_col * 0.45f, 0.85f);

        float inner_scale = ball_r * std::max(0.18f, 0.85f * (1.0f - height_frac));
        Mat4 m_in = Mat4::FromTranslationScale({ball.pos.x, ball.pos.y, 2.8f}, {inner_scale, inner_scale, 1.0f});
        DrawMeshTransform(indicator_ring_, m_in, view_proj, base_col, base_col * 0.55f, 0.65f);
    }

    // 2. Nearest wall / ceiling indicator when ball is near a boundary
    const float dx_wall = cfg::ARENA_EXTENT_X - std::fabs(ball.pos.x);
    const float dy_wall = cfg::ARENA_EXTENT_Y - std::fabs(ball.pos.y);
    const float dz_ceil = cfg::ARENA_HEIGHT_Z - ball.pos.z;
    const float min_d = std::min({dx_wall, dy_wall, dz_ceil});

    if (min_d < 1200.0f) {
        float fade = std::clamp(1.0f - min_d / 1200.0f, 0.15f, 0.85f);
        float r = ball_r * 0.92f;
        if (dz_ceil <= dx_wall && dz_ceil <= dy_wall) {
            Mat4 m = Mat4::FromTransform({ball.pos.x, ball.pos.y, cfg::ARENA_HEIGHT_Z - 4.0f},
                                         Quat::FromAxisAngle(Vec3::UnitX(), 3.14159265f), {r, r, 1.0f});
            DrawMeshTransform(indicator_ring_, m, view_proj, base_col, base_col * 0.35f, fade * 0.7f);
        } else if (dx_wall <= dy_wall) {
            float sign_x = (ball.pos.x >= 0.0f) ? 1.0f : -1.0f;
            Quat q = Quat::FromAxisAngle(Vec3::UnitY(), sign_x * 1.5707963f);
            Mat4 m = Mat4::FromTransform({sign_x * (cfg::ARENA_EXTENT_X - 4.0f), ball.pos.y, ball.pos.z},
                                         q, {r, r, 1.0f});
            DrawMeshTransform(indicator_ring_, m, view_proj, base_col, base_col * 0.35f, fade * 0.7f);
        } else {
            float sign_y = (ball.pos.y >= 0.0f) ? 1.0f : -1.0f;
            Quat q = Quat::FromAxisAngle(Vec3::UnitX(), -sign_y * 1.5707963f);
            Mat4 m = Mat4::FromTransform({ball.pos.x, sign_y * (cfg::ARENA_EXTENT_Y - 4.0f), ball.pos.z},
                                         q, {r, r, 1.0f});
            DrawMeshTransform(indicator_ring_, m, view_proj, base_col, base_col * 0.35f, fade * 0.7f);
        }
    }
}

void Renderer::RenderScene(const PhysicsSnapshot& snap,
                           const MatchState& match,
                           const Camera& cam,
                           float time_sec,
                           const std::array<BoostPadState, cfg::NUM_BOOST_PADS>* boost_pads) {
    if (!ready_ || fbo_ == 0) {
        return;
    }

    current_telemetry_ = FrameTelemetry{};
    active_shader_ = 0;

    const float aspect = static_cast<float>(win_w_) / static_cast<float>(std::max(1, win_h_));

    // Bind offscreen FBO at scaled internal resolution
    gl::BindFramebuffer(GL_FRAMEBUFFER, fbo_);
    gl::Disable(GL_SCISSOR_TEST);
    gl::Viewport(0, 0, fbo_w_, fbo_h_);
    DrawScenePass(snap, match, cam, time_sec, aspect, boost_pads);
    BlitFboToScreen();

    current_telemetry_.active_particles = static_cast<uint32_t>(particles_.ActiveCount());
    last_telemetry_ = current_telemetry_;
}

void Renderer::BeginMultiView() {
    if (!ready_ || fbo_ == 0) {
        return;
    }
    current_telemetry_ = FrameTelemetry{};
    active_shader_ = 0;

    gl::BindFramebuffer(GL_FRAMEBUFFER, fbo_);
    gl::Disable(GL_SCISSOR_TEST);
    gl::Viewport(0, 0, fbo_w_, fbo_h_);
    gl::ClearColor(0.02f, 0.03f, 0.05f, 1.0f);
    gl::Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    gl::Enable(GL_SCISSOR_TEST);
}

void Renderer::RenderViewport(const PhysicsSnapshot& snap,
                              const MatchState& match,
                              const Camera& cam,
                              float time_sec,
                              const ViewportRect& vp,
                              const std::array<BoostPadState, cfg::NUM_BOOST_PADS>* boost_pads) {
    if (!ready_ || fbo_ == 0 || vp.w <= 0 || vp.h <= 0) {
        return;
    }

    const int gl_y = win_h_ - (vp.y + vp.h);
    const float sx = static_cast<float>(fbo_w_) / static_cast<float>(std::max(1, win_w_));
    const float sy = static_cast<float>(fbo_h_) / static_cast<float>(std::max(1, win_h_));

    const int fx0 = std::clamp(static_cast<int>(std::round(static_cast<float>(vp.x) * sx)), 0, std::max(0, fbo_w_ - 1));
    const int fx1 = std::clamp(static_cast<int>(std::round(static_cast<float>(vp.x + vp.w) * sx)), fx0 + 1, fbo_w_);
    const int fy0 = std::clamp(static_cast<int>(std::round(static_cast<float>(gl_y) * sy)), 0, std::max(0, fbo_h_ - 1));
    const int fy1 = std::clamp(static_cast<int>(std::round(static_cast<float>(gl_y + vp.h) * sy)), fy0 + 1, fbo_h_);
    const int fw = std::max(1, fx1 - fx0);
    const int fh = std::max(1, fy1 - fy0);

    gl::BindFramebuffer(GL_FRAMEBUFFER, fbo_);
    gl::Enable(GL_SCISSOR_TEST);
    gl::Scissor(fx0, fy0, fw, fh);
    gl::Viewport(fx0, fy0, fw, fh);

    const float aspect = static_cast<float>(vp.w) / static_cast<float>(std::max(1, vp.h));
    DrawScenePass(snap, match, cam, time_sec, aspect, boost_pads);
}

void Renderer::EndMultiView() {
    if (!ready_ || fbo_ == 0) {
        return;
    }
    gl::Disable(GL_SCISSOR_TEST);
    BlitFboToScreen();

    current_telemetry_.active_particles = static_cast<uint32_t>(particles_.ActiveCount());
    last_telemetry_ = current_telemetry_;
}

void Renderer::RenderCarPreviewViewport(const CarLoadout& loadout,
                                        Team team,
                                        const ViewportRect& vp,
                                        float time_sec,
                                        float phase_offset) {
    if (!ready_ || !gl::IsLoaded() || vp.w <= 2 || vp.h <= 2) {
        return;
    }

    const int gl_x = std::clamp(vp.x, 0, std::max(0, win_w_ - 1));
    const int gl_y = std::clamp(win_h_ - (vp.y + vp.h), 0, std::max(0, win_h_ - 1));
    const int gl_w = std::clamp(vp.w, 1, std::max(1, win_w_ - gl_x));
    const int gl_h = std::clamp(vp.h, 1, std::max(1, win_h_ - gl_y));

    gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
    gl::Enable(GL_SCISSOR_TEST);
    gl::Scissor(gl_x, gl_y, gl_w, gl_h);
    gl::Viewport(gl_x, gl_y, gl_w, gl_h);

    const bool is_blue = (team == Team::Blue);
    if (is_blue) {
        gl::ClearColor(0.035f, 0.075f, 0.145f, 1.0f);
    } else {
        gl::ClearColor(0.140f, 0.068f, 0.042f, 1.0f);
    }
    gl::Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    gl::Enable(GL_DEPTH_TEST);
    gl::DepthFunc(GL_LESS);
    gl::DepthMask(GL_TRUE);
    gl::Enable(GL_CULL_FACE);
    gl::CullFace(GL_BACK);
    gl::FrontFace(GL_CCW);
    gl::Disable(GL_BLEND);

    // Studio turntable camera orbiting the car heroically inside the preview box
    const float aspect = static_cast<float>(gl_w) / static_cast<float>(std::max(1, gl_h));
    const float angle = time_sec * 0.65f + phase_offset;
    const float dist = (aspect > 2.2f) ? 205.0f : 230.0f;
    const Vec3 car_pos{0.0f, 0.0f, cfg::CAR_RESTING_Z};
    const Vec3 cam_pos{std::cos(angle) * dist, std::sin(angle) * dist, 74.0f};
    const Vec3 target{0.0f, 0.0f, cfg::CAR_RESTING_Z + 12.0f};
    const Mat4 view = Mat4::LookAt(cam_pos, target, Vec3::UnitZ());
    const Mat4 proj = Mat4::Perspective(46.0f * (3.14159265358979323846f / 180.0f), aspect, 6.0f, 2000.0f);
    const Mat4 view_proj = proj * view;

    const Vec3 team_col = cosmetics::PrimaryColor(loadout, team);
    const Vec3 accent_col = cosmetics::AccentColor(loadout);
    const Vec3 finish_params = cosmetics::FinishShaderParams(loadout.finish);
    const bool is_pearlescent = (loadout.finish == PaintFinish::Pearlescent);

    Vec3 boost_col{1.00f, 0.62f, 0.14f};
    switch (loadout.boost) {
    case BoostStyle::Standard:   boost_col = {1.00f, 0.62f, 0.14f}; break;
    case BoostStyle::PlasmaBlue: boost_col = {0.20f, 0.78f, 1.00f}; break;
    case BoostStyle::Emerald:    boost_col = {0.22f, 0.94f, 0.50f}; break;
    case BoostStyle::Inferno:    boost_col = {1.00f, 0.28f, 0.12f}; break;
    case BoostStyle::Rainbow:    boost_col = {0.96f, 0.44f, 0.86f}; break;
    case BoostStyle::Frost:      boost_col = {0.68f, 0.92f, 1.00f}; break;
    case BoostStyle::DarkMatter: boost_col = {0.68f, 0.22f, 0.98f}; break;
    }

    world_shader_.Use();
    // Explicitly reset arena/pad/pattern/time uniforms so arena shader modes never leak into Car Builder previews
    world_shader_.SetInt("u_surface_mode", 0);
    world_shader_.SetFloat("u_time", 0.0f);
    world_shader_.SetFloat("u_ball_light_strength", 0.0f);
    world_shader_.SetInt("u_is_car_body", 0);
    world_shader_.SetInt("u_has_decal", 0);
    world_shader_.SetInt("u_decal_tint_mode", 0);
    world_shader_.SetVec3("u_cam_pos", cam_pos);
    world_shader_.SetVec3("u_light_dir", Vec3{0.45f, -0.35f, 0.82f}.Normalized());
    world_shader_.SetVec3("u_light_color", Vec3{0.96f, 0.97f, 1.00f});
    world_shader_.SetVec3("u_ambient_low", is_blue ? Vec3{0.10f, 0.16f, 0.26f} : Vec3{0.24f, 0.14f, 0.10f});
    world_shader_.SetVec3("u_ambient_high", Vec3{0.42f, 0.48f, 0.56f});

    // 1. Sleek glowing showroom pedestal ring under the car
    const Mat4 ring_model = Mat4::FromTranslationScale(Vec3{0.0f, 0.0f, 1.0f}, Vec3{82.0f, 82.0f, 1.0f});
    DrawMeshTransform(indicator_ring_, ring_model, view_proj, team_col * 0.85f, team_col * 0.25f, 1.0f);

    // 2. Real 3D car body mesh with live decal, paint finish, primary & accent colors
    const size_t body_idx = static_cast<size_t>(loadout.body) % cosmetics::NUM_CAR_BODIES;
    const size_t wheel_idx = static_cast<size_t>(loadout.wheels) % cosmetics::NUM_WHEEL_STYLES;
    const size_t topper_idx = static_cast<size_t>(loadout.topper) % cosmetics::NUM_TOPPER_STYLES;
    const DecalEntry& decal = decals_.Get(loadout.decal_index);
    const Quat car_orient = Quat::Identity();
    const Mat4 car_model = Mat4::FromTransform(car_pos, car_orient);

    DrawMeshTransform(car_bodies_[body_idx], car_model, view_proj, team_col, Vec3::Zero(), 1.0f,
                      GL_TRIANGLES, decal.tex_id, decal.tint_with_accent,
                      accent_col, finish_params, is_pearlescent, true);

    // 3. All 4 styled 3D wheels (including Octane staggered rear tires)
    static constexpr std::array<Vec3, 4> kPreviewWheelOffsets = {{
        { 38.0f,  30.5f, 10.5f},
        { 38.0f, -30.5f, 10.5f},
        {-34.0f,  30.5f, 10.5f},
        {-34.0f, -30.5f, 10.5f}
    }};
    const bool is_octane = (loadout.body == CarBodyId::Octane);
    const Quat spin_q = Quat::FromAxisAngle(Vec3::UnitY(), time_sec * 1.4f);
    const Vec3 wheel_tint = (loadout.wheels == WheelStyle::NeonRing) ? accent_col : Vec3{1.0f, 1.0f, 1.0f};
    const Vec3 wheel_emissive = (loadout.wheels == WheelStyle::NeonRing) ? (accent_col * 0.45f) : Vec3::Zero();
    for (size_t w = 0; w < 4; ++w) {
        Vec3 local_off = kPreviewWheelOffsets[w];
        Vec3 wheel_scale{1.0f, 1.0f, 1.0f};
        if (is_octane && w >= 2) {
            wheel_scale = {1.16f, 1.18f, 1.16f};
            local_off.z += 2.0f;
            local_off.y = (local_off.y > 0.0f) ? 31.8f : -31.8f;
        }
        const Vec3 world_wheel_pos = car_pos + local_off;
        const Mat4 wheel_model = Mat4::FromTransform(world_wheel_pos, spin_q, wheel_scale);
        DrawMeshTransform(wheels_[wheel_idx], wheel_model, view_proj, wheel_tint, wheel_emissive, 1.0f);
    }

    // 4. Roof topper if equipped
    if (loadout.topper != TopperStyle::None && topper_idx < toppers_.size()) {
        const Vec3 mount_world = car_pos + mesh_gen::TopperMountPos(loadout.body);
        const Mat4 topper_model = Mat4::FromTransform(mount_world, car_orient);
        const bool tinted_topper = (loadout.topper == TopperStyle::Halo ||
                                    loadout.topper == TopperStyle::TopHat ||
                                    loadout.topper == TopperStyle::Mohawk);
        const Vec3 t_tint = tinted_topper ? accent_col : Vec3{1.0f, 1.0f, 1.0f};
        const Vec3 t_emissive = (loadout.topper == TopperStyle::Halo)
                                    ? (accent_col * 0.72f)
                                    : ((loadout.topper == TopperStyle::Crown) ? Vec3{0.25f, 0.18f, 0.02f}
                                                                              : Vec3::Zero());
        DrawMeshTransform(toppers_[topper_idx], topper_model, view_proj, t_tint, t_emissive, 1.0f);
    }

    // 5. Subtle boost exhaust accent behind the car reflecting chosen BoostStyle
    const float flame_pulse = 0.90f + 0.10f * std::sin(time_sec * 14.0f + phase_offset);
    const Mat4 flame_outer = Mat4::FromTranslationScale(
        car_pos + Vec3{-60.0f, 0.0f, 14.0f},
        Vec3{14.0f * flame_pulse, 5.2f, 5.2f});
    const Mat4 flame_core = Mat4::FromTranslationScale(
        car_pos + Vec3{-55.0f, 0.0f, 14.0f},
        Vec3{7.5f * flame_pulse, 2.8f, 2.8f});
    DrawMeshTransform(unit_sphere_, flame_outer, view_proj, boost_col, boost_col * 0.55f, 1.0f);
    DrawMeshTransform(unit_sphere_, flame_core, view_proj, Vec3{0.92f, 0.96f, 1.0f}, boost_col * 0.45f, 1.0f);

    gl::Disable(GL_SCISSOR_TEST);
    gl::Disable(GL_DEPTH_TEST);
    gl::Disable(GL_CULL_FACE);
    gl::Viewport(0, 0, win_w_, win_h_);
}

void Renderer::DrawScenePass(const PhysicsSnapshot& snap,
                             const MatchState& match,
                             const Camera& cam,
                             float time_sec,
                             float aspect,
                             const std::array<BoostPadState, cfg::NUM_BOOST_PADS>* boost_pads) {
    float dt = (last_time_sec_ > 0.0f) ? std::clamp(time_sec - last_time_sec_, 0.0f, 0.05f) : (1.0f / 60.0f);
    last_time_sec_ = time_sec;

    const Mat4 view = cam.ViewMatrix();
    const Mat4 proj = cam.ProjectionMatrix(aspect);
    const Mat4 view_proj = proj * view;

    gl::Enable(GL_DEPTH_TEST);
    gl::DepthFunc(GL_LESS);
    gl::DepthMask(GL_TRUE);
    gl::Enable(GL_CULL_FACE);
    gl::CullFace(GL_BACK);
    gl::FrontFace(GL_CCW);
    gl::Disable(GL_BLEND);

    // Dynamic per-arena sky & lighting palette (zero extra draw calls!)
    const cosmetics::ArenaPalette pal = cosmetics::GetArenaPalette(arena_theme_);
    gl::ClearColor(pal.sky_color.x, pal.sky_color.y, pal.sky_color.z, 1.0f);
    gl::Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    UseShader(world_shader_);
    world_shader_.SetFloat("u_time", time_sec);
    world_shader_.SetVec3("u_cam_pos", cam.Position());
    world_shader_.SetVec3("u_light_dir", pal.light_dir);
    world_shader_.SetVec3("u_light_color", pal.light_color);
    world_shader_.SetVec3("u_ambient_low", pal.ambient_low);
    world_shader_.SetVec3("u_ambient_high", pal.ambient_high);

    const bool hide_ball_now =
        (match.phase == MatchPhase::GoalScored) ||
        (match.phase == MatchPhase::ReplayPlayback && snap.ball.is_exploded);
    if (snap.heatseeker.active && !hide_ball_now) {
        const float k = std::clamp(snap.heatseeker.intensity, 0.0f, 1.0f);
        Vec3 hs_neon{0.96f, 0.98f, 1.00f};
        float hs_light_str = 0.78f;
        if (snap.heatseeker.is_seeking) {
            const Vec3 team_neon = (snap.heatseeker.target_team == Team::Orange)
                                       ? Vec3{0.18f, 0.84f, 1.00f}
                                       : Vec3{1.00f, 0.45f, 0.10f};
            hs_neon = Vec3::Lerp(team_neon, Vec3{1.00f, 0.12f, 0.80f}, k);
            hs_light_str = 1.05f + 0.85f * k;
        }
        world_shader_.SetVec3("u_ball_light_pos", snap.ball.pos);
        world_shader_.SetVec3("u_ball_light_color", hs_neon);
        world_shader_.SetFloat("u_ball_light_strength", hs_light_str);
    } else {
        world_shader_.SetFloat("u_ball_light_strength", 0.0f);
    }

    // 1. Arena Floor, Per-Theme 3D Exterior Backdrop & Walls (opaque; Futura Garden walls drawn as glass after scenery)
    const Mat4 identity = Mat4::Identity();
    const bool glass_walls = (arena_theme_ == ArenaTheme::FuturaGarden);
    const size_t theme_idx = static_cast<size_t>(arena_theme_) % cosmetics::NUM_ARENA_THEMES;
    DrawMeshTransform(arena_floor_, identity, view_proj, pal.floor_tint, {0.0f, 0.0f, 0.0f}, 1.0f,
                      GL_TRIANGLES, 0, false, {1.0f, 1.0f, 1.0f}, {0.35f, 32.0f, 0.22f}, false, false, 1);
    DrawMeshTransform(arena_backdrops_[theme_idx], identity, view_proj, {1.0f, 1.0f, 1.0f},
                      pal.wall_emissive * 1.4f, 1.0f);
    if (!glass_walls) {
        DrawMeshTransform(arena_walls_, identity, view_proj, pal.wall_tint, pal.wall_emissive, 1.0f,
                          GL_TRIANGLES, 0, false, {1.0f, 1.0f, 1.0f}, {0.35f, 32.0f, 0.22f}, false, false, 2);
    }

    // 2. Boost Pads (34) with pulsing ring/core glow
    const auto& pads = boost_pads ? *boost_pads : DefaultBoostPads();
    for (int i = 0; i < cfg::NUM_BOOST_PADS; ++i) {
        const auto& pad = pads[i];
        const bool is_active = (snap.boost_pad_active_mask & (1ULL << i)) != 0;
        const float base_r = pad.is_large ? 96.0f : 64.0f;
        const Vec3 base_pos{pad.pos.x, pad.pos.y, 1.5f};

        if (is_active) {
            Vec3 pad_col = pad.is_large ? Vec3{1.0f, 0.72f, 0.14f} : Vec3{0.96f, 0.80f, 0.28f};
            DrawMeshTransform(boost_base_, Mat4::FromTranslationScale(base_pos, {base_r, base_r, 1.0f}),
                              view_proj, pad_col, pad_col * 0.45f, 1.0f,
                              GL_TRIANGLES, 0, false, {1.0f, 1.0f, 1.0f}, {0.35f, 32.0f, 0.22f}, false, false, 3);

            const float pulse = 0.88f + 0.12f * std::sin(time_sec * 5.2f + static_cast<float>(i) * 0.4f);
            float orb_r = (pad.is_large ? 36.0f : 18.0f) * pulse;
            float bob = 6.0f * std::sin(time_sec * 3.5f + static_cast<float>(i) * 0.7f);
            Vec3 orb_pos{pad.pos.x, pad.pos.y, (pad.is_large ? 44.0f : 26.0f) + bob};
            DrawMeshTransform(unit_sphere_, Mat4::FromTranslationScale(orb_pos, {orb_r, orb_r, orb_r}),
                              view_proj, {1.0f, 0.86f, 0.28f}, {0.85f, 0.55f, 0.08f}, 1.0f);
        } else {
            DrawMeshTransform(boost_base_, Mat4::FromTranslationScale(base_pos, {base_r, base_r, 1.0f}),
                              view_proj, {0.22f, 0.24f, 0.28f}, {0.0f, 0.0f, 0.0f}, 1.0f,
                              GL_TRIANGLES, 0, false, {1.0f, 1.0f, 1.0f}, {0.35f, 32.0f, 0.22f}, false, false, 3);
        }
    }

    // 3. Cars + Wheels + Rumble badges (Rocket League authentic Octane/Takumi wheel stance: R = 12.5 uu)
    static constexpr std::array<Vec3, 4> kWheelOffsets = {{
        { 38.0f,  30.5f, 10.5f},
        { 38.0f, -30.5f, 10.5f},
        {-34.0f,  30.5f, 10.5f},
        {-34.0f, -30.5f, 10.5f}
    }};

    const bool apply_tilt = (match.phase != MatchPhase::MainMenu &&
                             match.phase != MatchPhase::MatchOver &&
                             match.phase != MatchPhase::ReplayPlayback);
    const float steer_alpha = (dt > 0.0f) ? (1.0f - std::exp(-16.0f * dt)) : 1.0f;

    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        const CarState& car = snap.cars[i];
        if (car.is_demolished) {
            continue;
        }

        const CarLoadout& lo = match.car_loadouts[i];
        const size_t body_idx = static_cast<size_t>(lo.body) % cosmetics::NUM_CAR_BODIES;
        const size_t wheel_idx = static_cast<size_t>(lo.wheels) % cosmetics::NUM_WHEEL_STYLES;
        const size_t topper_idx = static_cast<size_t>(lo.topper) % cosmetics::NUM_TOPPER_STYLES;

        Vec3 team_col = cosmetics::PrimaryColor(lo, car.team);
        const Vec3 accent_col = cosmetics::AccentColor(lo);
        const Vec3 finish_params = cosmetics::FinishShaderParams(lo.finish);
        const bool is_pearlescent = (lo.finish == PaintFinish::Pearlescent);
        Vec3 emissive{0.0f, 0.0f, 0.0f};

        if (car.power_hitter_active) {
            float pulse = 0.5f + 0.5f * std::sin(time_sec * 16.0f);
            team_col = Vec3::Lerp(team_col, Vec3{0.35f, 1.0f, 0.92f}, 0.55f);
            emissive = Vec3{0.12f, 0.45f, 0.42f} * (0.6f + 0.4f * pulse);
        } else if (car.disruptor_active) {
            float pulse = 0.5f + 0.5f * std::sin(time_sec * 20.0f);
            team_col = Vec3::Lerp(team_col, Vec3{0.96f, 0.18f, 0.92f}, 0.65f);
            emissive = Vec3{0.45f, 0.05f, 0.42f} * (0.6f + 0.4f * pulse);
        }

        // Visual-only suspension pitch/roll tilt on body, topper, and Rumble spikes (never in MainMenu/Garage)
        Quat body_orient = car.orient;
        if (apply_tilt) {
            const float pitch_rad = std::clamp(car_visual_tilts_[i].x, -0.25f, 0.25f);
            const float roll_rad = std::clamp(car_visual_tilts_[i].y, -0.25f, 0.25f);
            if (std::fabs(pitch_rad) > 1e-5f || std::fabs(roll_rad) > 1e-5f) {
                body_orient = car.orient * Quat::FromEuler(pitch_rad, 0.0f, roll_rad);
            }
        }

        // Resolve decal texture (built-in or custom PNG/BMP)
        const DecalEntry& decal = decals_.Get(lo.decal_index);

        const Mat4 car_model = Mat4::FromTransform(car.pos, body_orient);
        DrawMeshTransform(car_bodies_[body_idx], car_model, view_proj, team_col, emissive, 1.0f,
                          GL_TRIANGLES, decal.tex_id, decal.tint_with_accent,
                          accent_col, finish_params, is_pearlescent, true);

        // Styled wheels grounded on chassis plane (car.orient), with front-wheel steering yaw before spin
        const bool is_octane = (lo.body == CarBodyId::Octane);
        const Mat3 basis = car.orient.ToMat3();
        const float fwd_speed = car.vel.Dot(basis.Forward());
        wheel_spin_angles_[i] += (fwd_speed / 12.5f) * dt;
        const float yaw_rate = car.on_ground ? car.ang_vel.Dot(basis.Up()) : 0.0f;
        const float target_steer = std::clamp(yaw_rate * 0.16f, -0.45f, 0.45f);
        wheel_steer_angles_[i] += (target_steer - wheel_steer_angles_[i]) * steer_alpha;

        const Quat spin_q = Quat::FromAxisAngle(Vec3::UnitY(), wheel_spin_angles_[i]);
        const Quat steer_q = Quat::FromAxisAngle(Vec3::UnitZ(), wheel_steer_angles_[i]);
        const Vec3 wheel_tint = (lo.wheels == WheelStyle::NeonRing) ? accent_col : Vec3{1.0f, 1.0f, 1.0f};
        const Vec3 wheel_emissive = (lo.wheels == WheelStyle::NeonRing) ? (accent_col * 0.45f) : Vec3{0.0f, 0.0f, 0.0f};
        for (size_t w = 0; w < 4; ++w) {
            Vec3 local_off = kWheelOffsets[w];
            Vec3 wheel_scale{1.0f, 1.0f, 1.0f};
            if (is_octane && w >= 2) {
                // Rear wheels: R = 14.5 uu (1.16x), wider 1.18x, raised +2.0 uu so bottom touches ground cleanly
                wheel_scale = {1.16f, 1.18f, 1.16f};
                local_off.z += 2.0f;
                local_off.y = (local_off.y > 0.0f) ? 31.8f : -31.8f;
            }
            const Vec3 world_wheel_pos = car.pos + car.orient.RotateVec(local_off);
            const Quat wheel_orient = (w < 2) ? (car.orient * steer_q * spin_q) : (car.orient * spin_q);
            const Mat4 wheel_model = Mat4::FromTransform(world_wheel_pos, wheel_orient, wheel_scale);
            DrawMeshTransform(wheels_[wheel_idx], wheel_model, view_proj, wheel_tint, wheel_emissive, 1.0f);
        }

        // Roof Topper attachment (tracks tilted body_orient)
        if (lo.topper != TopperStyle::None && topper_idx < toppers_.size()) {
            const Vec3 mount_local = mesh_gen::TopperMountPos(lo.body);
            const Vec3 mount_world = car.pos + body_orient.RotateVec(mount_local);
            const Mat4 topper_model = Mat4::FromTransform(mount_world, body_orient);
            const bool tinted_topper = (lo.topper == TopperStyle::Halo ||
                                        lo.topper == TopperStyle::TopHat ||
                                        lo.topper == TopperStyle::Mohawk);
            const Vec3 t_tint = tinted_topper ? accent_col : Vec3{1.0f, 1.0f, 1.0f};
            const Vec3 t_emissive = (lo.topper == TopperStyle::Halo)
                                        ? (accent_col * 0.72f)
                                        : ((lo.topper == TopperStyle::Crown) ? Vec3{0.25f, 0.18f, 0.02f}
                                                                             : Vec3{0.0f, 0.0f, 0.0f});
            DrawMeshTransform(toppers_[topper_idx], topper_model, view_proj, t_tint, t_emissive, 1.0f);
        }

        // Rumble Spikes attachment (metallic grey/silver)
        if (car.has_spikes) {
            DrawMeshTransform(spikes_, car_model, view_proj, {0.92f, 0.95f, 1.0f}, {0.22f, 0.25f, 0.30f}, 1.0f);
        }

        // Power Hitter (pink/magenta energy aura + emissive ring)
        if (car.power_hitter_active) {
            const float pulse = 1.0f + 0.14f * std::sin(time_sec * 16.0f);
            Mat4 aura = Mat4::FromTranslationScale(car.pos + Vec3{0, 0, 14}, {118.0f * pulse, 118.0f * pulse, 1.0f});
            DrawMeshTransform(indicator_ring_, aura, view_proj, {1.00f, 0.24f, 0.78f}, {0.92f, 0.16f, 0.68f}, 1.0f);
        }

        // Disruptor (orange/red forced-boost warning rings)
        if (car.disruptor_active) {
            const float pulse = 1.0f + 0.18f * std::sin(time_sec * 22.0f);
            Mat4 aura = Mat4::FromTranslationScale(car.pos + Vec3{0, 0, 18}, {110.0f * pulse, 110.0f * pulse, 1.0f});
            DrawMeshTransform(indicator_ring_, aura, view_proj, {1.00f, 0.28f, 0.08f}, {0.95f, 0.22f, 0.05f}, 1.0f);
        }
    }

    // 3b. Rumble 3D Power-Up Tools, Cables, Ice Cage & Burst VFX
    DrawRumbleEffects(snap, match, view_proj, time_sec);

    // 4. Ball (hidden after goal explosion during GoalScored celebration and post-explosion Replay frames)
    const bool hide_exploded_ball =
        (match.phase == MatchPhase::GoalScored) ||
        (match.phase == MatchPhase::ReplayPlayback && snap.ball.is_exploded);
    if (!hide_exploded_ball) {
        Vec3 ball_tint{1.0f, 1.0f, 1.0f};
        Vec3 ball_emissive{0.05f, 0.05f, 0.06f};

        if (snap.ball.is_frozen) {
            ball_tint = Vec3{0.58f, 0.90f, 1.0f};
            ball_emissive = Vec3{0.22f, 0.52f, 0.68f};
        } else if (snap.heatseeker.active) {
            if (!snap.heatseeker.is_seeking) {
                // Pure neon white glow before first player touch
                ball_tint = Vec3{1.00f, 1.00f, 1.00f};
                ball_emissive = Vec3{0.58f, 0.62f, 0.68f};
            } else {
                const Vec3 team_col = (snap.heatseeker.target_team == Team::Orange)
                                          ? Vec3{0.18f, 0.86f, 1.00f}
                                          : Vec3{1.00f, 0.46f, 0.10f};
                const Vec3 hot_col{1.00f, 0.12f, 0.80f};
                const float k = std::clamp(snap.heatseeker.intensity, 0.0f, 1.0f);
                ball_tint = Vec3::Lerp(team_col, hot_col, k);
                ball_emissive = ball_tint * (0.72f + 0.55f * k);
            }
        }

        const Mat4 ball_model = Mat4::FromTransform(snap.ball.pos, snap.ball.orient);
        if (snap.ball.is_beach_ball) {
            DrawMeshTransform(beach_ball_, ball_model, view_proj, ball_tint,
                              snap.ball.is_frozen ? ball_emissive : Vec3{0.08f, 0.08f, 0.06f}, 1.0f);
        } else {
            DrawMeshTransform(ball_, ball_model, view_proj, ball_tint, ball_emissive, 1.0f);
        }

        // Freeze 3D crystalline ice-shard cage around the ball
        if (snap.ball.is_frozen) {
            const Mat4 ice_model = Mat4::FromTransform(
                snap.ball.pos, Quat::FromEuler(0.0f, time_sec * 0.45f, 0.20f));
            DrawMeshTransform(rumble_ice_cage_, ice_model, view_proj,
                              {0.62f, 0.94f, 1.00f}, {0.28f, 0.68f, 0.92f}, 1.0f);
        }
    }

    // 5. Translucent overlays: Ceiling grid, Circular Ball Indicators, Particles
    gl::Enable(GL_BLEND);
    gl::BlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    gl::DepthMask(GL_FALSE);
    gl::Disable(GL_CULL_FACE);

    // Futura Garden translucent frosted-glass walls (lets botanical exterior shine through!)
    if (glass_walls) {
        DrawMeshTransform(arena_walls_, identity, view_proj, Vec3{0.82f, 0.94f, 1.00f},
                          Vec3{0.05f, 0.11f, 0.14f}, 0.24f,
                          GL_TRIANGLES, 0, false, {1.0f, 1.0f, 1.0f}, {0.48f, 48.0f, 0.38f}, false, false, 2);
    }

    // Arena ceiling dome lattice tinted to active theme
    DrawMeshTransform(arena_ceiling_grid_, identity, view_proj, pal.ceiling_color, pal.ceiling_emissive,
                      0.46f, GL_LINES, 0, false, {1.0f, 1.0f, 1.0f}, {0.35f, 32.0f, 0.22f}, false, false, 4);

    // Circular Ball Indicators on floor & nearest wall/ceiling
    if (!hide_exploded_ball) {
        DrawBallIndicators(snap.ball, snap.heatseeker, view_proj);

        // Heatseeker additive neon halo sphere around the glowing ball
        if (snap.heatseeker.active && !snap.ball.is_frozen) {
            const float k = snap.heatseeker.is_seeking ? std::clamp(snap.heatseeker.intensity, 0.0f, 1.0f) : 0.0f;
            Vec3 halo_col{0.92f, 0.96f, 1.00f};
            float halo_alpha = 0.24f;
            if (snap.heatseeker.is_seeking) {
                const Vec3 team_col = (snap.heatseeker.target_team == Team::Orange)
                                          ? Vec3{0.18f, 0.84f, 1.00f}
                                          : Vec3{1.00f, 0.45f, 0.10f};
                halo_col = Vec3::Lerp(team_col, Vec3{1.00f, 0.12f, 0.80f}, k);
                halo_alpha = 0.28f + 0.18f * k;
            }
            const float pulse = 1.0f + 0.05f * std::sin(time_sec * (8.0f + 12.0f * k));
            const float halo_r = cfg::BALL_RADIUS * (1.24f + 0.18f * k) * pulse;
            gl::BlendFunc(GL_SRC_ALPHA, GL_ONE);
            DrawMeshTransform(unit_sphere_, Mat4::FromTranslationScale(snap.ball.pos, {halo_r, halo_r, halo_r}),
                              view_proj, halo_col, halo_col * 0.95f, halo_alpha);
            gl::BlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        }
    }

    // Car Ground Shadows (#2) — projected onto arena floor (Z = 2.0) with altitude fade
    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        const CarState& c = snap.cars[i];
        if (c.is_demolished) {
            continue;
        }
        const float h_frac = std::clamp((c.pos.z - cfg::CAR_RESTING_Z) / 1100.0f, 0.0f, 1.0f);
        const float alpha = 0.50f * (1.0f - h_frac * 0.78f);
        if (alpha <= 0.04f) {
            continue;
        }
        const float sc = 1.0f - h_frac * 0.32f;
        const Vec3 fwd = c.orient.ToMat3().Forward();
        const float yaw = std::atan2(fwd.y, fwd.x);
        const Mat4 sh_m = Mat4::FromTransform(
            {c.pos.x, c.pos.y, 2.0f},
            Quat::FromAxisAngle(Vec3::UnitZ(), yaw),
            {70.0f * sc, 48.0f * sc, 1.0f});
        DrawMeshTransform(car_shadow_disc_, sh_m, view_proj,
                          {0.01f, 0.02f, 0.03f}, {0.0f, 0.0f, 0.0f}, alpha);
    }

    // FreePlay / Training Hitbox 3D Wireframe (#9)
    if (show_hitbox_overlay_) {
        for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
            const CarState& c = snap.cars[i];
            if (c.is_demolished) {
                continue;
            }
            const CarHitboxSpec hb = GetCarHitbox(c.body);
            const Mat3 basis = c.orient.ToMat3();
            const Vec3 center = c.pos + basis.Forward() * hb.offset.x + basis.Up() * hb.offset.z;
            const Mat4 hb_m = Mat4::FromTransform(center, c.orient, hb.size);
            const Vec3 hb_col = (c.team == Team::Blue) ? Vec3{0.25f, 0.88f, 1.0f} : Vec3{1.0f, 0.62f, 0.22f};
            DrawMeshTransform(hitbox_wireframe_, hb_m, view_proj, hb_col, hb_col * 0.85f, 0.85f, GL_LINES);
        }
    }

    // FreePlay / Training Ball Trajectory Preview (#5 Predictdator)
    if (!hide_exploded_ball && traj_count_ >= 2) {
        for (size_t k = 0; k < traj_count_; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(traj_count_ - 1);
            const float r = 11.0f * (1.0f - 0.35f * t);
            const Mat4 pt_m = Mat4::FromTranslationScale(traj_points_[k], {r, r, r});
            const Vec3 col = Vec3::Lerp({0.25f, 0.95f, 1.0f}, {1.0f, 0.72f, 0.22f}, t);
            DrawMeshTransform(unit_sphere_, pt_m, view_proj, col, col * 0.75f, 0.78f * (1.0f - 0.45f * t));
        }
    }

    // Fixed-pool instanced particles
    particles_.Render(cam, view_proj);
    if (particles_.LastDrawCalls() > 0) {
        current_telemetry_.draw_calls += particles_.LastDrawCalls();
        const GLuint ps_pid = particles_.ShaderProgramId();
        if (ps_pid != 0 && active_shader_ != ps_pid) {
            active_shader_ = ps_pid;
            ++current_telemetry_.shader_switches;
        }
    }

    gl::DepthMask(GL_TRUE);
    gl::Enable(GL_CULL_FACE);
    gl::Disable(GL_BLEND);
}

void Renderer::DrawRumbleEffects(const PhysicsSnapshot& snap, const MatchState& match,
                                 const Mat4& view_proj, float time_sec) noexcept {
    if (match.mode != GameMode::Rumble ||
        (match.phase != MatchPhase::ActivePlay && match.phase != MatchPhase::ReplayPlayback)) {
        return;
    }
    const RumbleState& r_state =
        (match.phase == MatchPhase::ReplayPlayback) ? snap.rumble : match.rumble;

    auto orient_along = [](const Vec3& dir) noexcept {
        const Vec3 fwd = dir.NormalizedSafe(Vec3::UnitX());
        const Vec3 ref_up = (std::fabs(fwd.z) < 0.92f) ? Vec3::UnitZ() : Vec3::UnitY();
        const Vec3 left = ref_up.Cross(fwd).NormalizedSafe(Vec3::UnitY());
        const Vec3 up = fwd.Cross(left).NormalizedSafe(Vec3::UnitZ());
        const float yaw = std::atan2(fwd.y, fwd.x);
        const float pitch = std::asin(std::clamp(-fwd.z, -1.0f, 1.0f));
        const Vec3 ideal_left = Quat::FromEuler(0.0f, yaw, pitch).RotateVec(Vec3::UnitY());
        const float roll = std::atan2(left.Dot(up), left.Dot(ideal_left));
        return Quat::FromEuler(roll, yaw, pitch);
    };

    auto draw_cable = [&](const Vec3& a, const Vec3& b, float radius,
                          const Vec3& tint, const Vec3& emissive) noexcept {
        const Vec3 diff = b - a;
        const float len = diff.Length();
        if (len < 12.0f) {
            return;
        }
        const Quat q = orient_along(diff / len);
        const Mat4 m = Mat4::FromTransform(a, q, {len, radius, radius});
        DrawMeshTransform(rumble_cable_, m, view_proj, tint, emissive, 1.0f);
    };

    const uint8_t count = std::min<uint8_t>(snap.num_cars, cfg::MAX_CARS);
    for (uint8_t i = 0; i < count; ++i) {
        const CarState& car = snap.cars[i];
        const RumbleCarSlot& slot = r_state.slots[i];
        const Vec3 car_fwd = car.orient.ToMat3().Forward();
        const Vec3 car_front = car.pos + car_fwd * 60.0f + car.orient.ToMat3().Up() * 14.0f;

        // 1. Continuous active items (Plunger, GrapplingHook, Magnetizer, Disruptor, PowerHitter)
        if (slot.item_active) {
            RumbleItem active = slot.active_item;
            if (active == RumbleItem::None) {
                if (slot.target_car_id == -2) active = RumbleItem::Magnetizer;
                else if (slot.target_car_id >= 0) active = RumbleItem::Disruptor;
            }

            if (active == RumbleItem::Plunger) {
                // Purple/magenta taut rope + bright red & white suction cup latched onto ball
                const Vec3 to_ball = snap.ball.pos - car_front;
                const float dist = to_ball.Length();
                const Vec3 dir = (dist > 1e-3f) ? (to_ball / dist) : car_fwd;
                const Vec3 cup_pos = snap.ball.pos - dir * (cfg::BALL_RADIUS + 10.0f);
                draw_cable(car_front, cup_pos, 4.2f, {0.84f, 0.24f, 0.96f}, {0.52f, 0.12f, 0.72f});
                const Mat4 cup_m = Mat4::FromTransform(cup_pos, orient_along(dir), {1.35f, 1.35f, 1.35f});
                DrawMeshTransform(rumble_plunger_, cup_m, view_proj, {1.0f, 1.0f, 1.0f}, {0.22f, 0.04f, 0.06f}, 1.0f);
            } else if (active == RumbleItem::GrapplingHook) {
                // Blue/silver cable + metallic 3-prong grappling hook latched onto ball
                const Vec3 to_ball = snap.ball.pos - car_front;
                const float dist = to_ball.Length();
                const Vec3 dir = (dist > 1e-3f) ? (to_ball / dist) : car_fwd;
                const Vec3 hook_pos = snap.ball.pos - dir * (cfg::BALL_RADIUS + 12.0f);
                draw_cable(car_front, hook_pos, 3.8f, {0.34f, 0.76f, 1.00f}, {0.14f, 0.42f, 0.78f});
                const Mat4 hook_m = Mat4::FromTransform(hook_pos, orient_along(dir), {1.35f, 1.35f, 1.35f});
                DrawMeshTransform(rumble_hook_, hook_m, view_proj, {1.0f, 1.0f, 1.0f}, {0.12f, 0.34f, 0.56f}, 1.0f);
            } else if (active == RumbleItem::Magnetizer) {
                // Yellow/orange horseshoe magnet hovering over car + pulsing yellow/orange magnetic field
                const Vec3 mag_pos = car.pos + Vec3{0.0f, 0.0f, 68.0f + 6.0f * std::sin(time_sec * 10.0f)};
                const Vec3 to_ball = (snap.ball.pos - mag_pos);
                const Mat4 mag_m = Mat4::FromTransform(mag_pos, orient_along(to_ball), {1.35f, 1.35f, 1.35f});
                DrawMeshTransform(rumble_magnet_, mag_m, view_proj, {1.0f, 1.0f, 1.0f}, {0.42f, 0.24f, 0.04f}, 1.0f);
                const float pulse = 1.0f + 0.16f * std::sin(time_sec * 14.0f);
                const Mat4 aura = Mat4::FromTranslationScale(car.pos + Vec3{0, 0, 14}, {150.0f * pulse, 150.0f * pulse, 1.0f});
                DrawMeshTransform(indicator_ring_, aura, view_proj, {1.00f, 0.74f, 0.14f}, {0.82f, 0.44f, 0.06f}, 1.0f);
                if (to_ball.Length() < 1600.0f && !snap.ball.is_frozen) {
                    draw_cable(mag_pos, snap.ball.pos, 2.8f + 1.2f * std::sin(time_sec * 18.0f),
                               {1.00f, 0.78f, 0.18f}, {0.90f, 0.48f, 0.08f});
                }
            } else if (active == RumbleItem::Disruptor && slot.target_car_id >= 0 &&
                       slot.target_car_id < static_cast<int8_t>(count)) {
                // Brief orange/red tether flash toward disrupted opponent
                const float age = 4.0f - slot.item_active_timer;
                if (age < 0.45f) {
                    draw_cable(car_front, snap.cars[static_cast<size_t>(slot.target_car_id)].pos + Vec3{0, 0, 20},
                               4.5f, {1.00f, 0.30f, 0.08f}, {0.95f, 0.22f, 0.04f});
                }
            }
        }

        // 2. Instant power-up 3D animations (Haymaker glove, Boot kick, Swapper beam, Freeze burst)
        if (slot.fx_timer > 0.0f && slot.fx_item != RumbleItem::None) {
            const float dur = std::max(0.05f, slot.fx_duration);
            const float p = std::clamp(1.0f - (slot.fx_timer / dur), 0.0f, 1.0f); // 0 -> 1
            // Fast shoot-out then retract curve
            const float ext = (p < 0.40f) ? (p / 0.40f) : std::max(0.0f, 1.0f - (p - 0.40f) / 0.60f);

            if (slot.fx_item == RumbleItem::Haymaker) {
                const Vec3 target = slot.fx_target_pos;
                const Vec3 to_tgt = target - car_front;
                const float full_dist = std::min(to_tgt.Length(), 1450.0f);
                const Vec3 dir = to_tgt.NormalizedSafe(car_fwd);
                const Vec3 glove_pos = car_front + dir * (full_dist * ext);
                draw_cable(car_front, glove_pos, 5.5f, {0.72f, 0.76f, 0.84f}, {0.20f, 0.22f, 0.26f});
                const Mat4 glove_m = Mat4::FromTransform(glove_pos, orient_along(dir), {1.85f, 1.85f, 1.85f});
                DrawMeshTransform(rumble_glove_, glove_m, view_proj, {1.0f, 1.0f, 1.0f}, {0.35f, 0.05f, 0.03f}, 1.0f);
            } else if (slot.fx_item == RumbleItem::Boot) {
                Vec3 target = slot.fx_target_pos;
                if (slot.fx_target_car_id >= 0 && slot.fx_target_car_id < static_cast<int8_t>(count)) {
                    target = snap.cars[static_cast<size_t>(slot.fx_target_car_id)].pos + Vec3{0, 0, 20};
                }
                const Vec3 to_tgt = target - car_front;
                const float full_dist = std::min(to_tgt.Length(), 1650.0f);
                const Vec3 dir = to_tgt.NormalizedSafe(car_fwd);
                const Vec3 boot_pos = car_front + dir * (full_dist * ext);
                draw_cable(car_front, boot_pos, 5.0f, {0.68f, 0.70f, 0.76f}, {0.18f, 0.18f, 0.22f});
                const Mat4 boot_m = Mat4::FromTransform(boot_pos, orient_along(dir), {1.85f, 1.85f, 1.85f});
                DrawMeshTransform(rumble_boot_, boot_m, view_proj, {1.0f, 1.0f, 1.0f}, {0.22f, 0.10f, 0.03f}, 1.0f);
            } else if (slot.fx_item == RumbleItem::Swapper) {
                Vec3 other_pos = slot.fx_target_pos;
                if (slot.fx_target_car_id >= 0 && slot.fx_target_car_id < static_cast<int8_t>(count)) {
                    other_pos = snap.cars[static_cast<size_t>(slot.fx_target_car_id)].pos + Vec3{0, 0, 20};
                }
                draw_cable(car.pos + Vec3{0, 0, 20}, other_pos, 6.0f * (1.0f - p),
                           {0.18f, 0.96f, 0.58f}, {0.12f, 0.88f, 0.48f});
                const float ring_r = 90.0f + 160.0f * p;
                const Mat4 r1 = Mat4::FromTranslationScale(car.pos + Vec3{0, 0, 14}, {ring_r, ring_r, 1.0f});
                const Mat4 r2 = Mat4::FromTranslationScale(other_pos, {ring_r, ring_r, 1.0f});
                DrawMeshTransform(indicator_ring_, r1, view_proj, {0.18f, 0.96f, 0.58f}, {0.14f, 0.85f, 0.48f}, 1.0f);
                DrawMeshTransform(indicator_ring_, r2, view_proj, {0.18f, 0.96f, 0.58f}, {0.14f, 0.85f, 0.48f}, 1.0f);
            } else if (slot.fx_item == RumbleItem::Freeze) {
                const float ring_r = 120.0f + 210.0f * p;
                const Mat4 rf = Mat4::FromTranslationScale(slot.fx_target_pos, {ring_r, ring_r, 1.0f});
                DrawMeshTransform(indicator_ring_, rf, view_proj, {0.42f, 0.92f, 1.00f}, {0.32f, 0.82f, 1.00f}, 1.0f);
            }
        }
    }
}

void Renderer::BlitFboToScreen() {
    // Blit scaled offscreen FBO to default framebuffer (native window resolution)
    gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
    gl::Disable(GL_SCISSOR_TEST);
    gl::Viewport(0, 0, win_w_, win_h_);
    gl::Disable(GL_DEPTH_TEST);
    gl::Disable(GL_CULL_FACE);

    UseShader(blit_shader_);
    gl::ActiveTexture(GL_TEXTURE0);
    gl::BindTexture(GL_TEXTURE_2D, fbo_color_tex_);
    blit_shader_.SetInt("u_tex", 0);

    gl::BindVertexArray(quad_vao_);
    gl::DrawArrays(GL_TRIANGLES, 0, 6);
    ++current_telemetry_.draw_calls;
    gl::BindVertexArray(0);
    gl::BindTexture(GL_TEXTURE_2D, 0);
}

} // namespace rl
