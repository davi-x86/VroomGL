#include "core/cosmetics.hpp"
#include "core/types.hpp"
#include "math/quat.hpp"
#include "math/vec3.hpp"
#include "render/camera.hpp"
#include "render/decal_manager.hpp"
#include "render/gl_loader.hpp"
#include "render/mesh_gen.hpp"
#include "render/shader.hpp"
#include "ui/bitmap_font.hpp"

#include <SDL2/SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int kWidth = 1920;
constexpr int kHeight = 1080;
constexpr int kHeaderH = 76;
constexpr int kCols = 2;
constexpr int kRows = 2;
constexpr int kTileW = kWidth / kCols;                // 960
constexpr int kTileH = (kHeight - kHeaderH) / kRows;  // 502
constexpr float kPi = 3.14159265358979323846f;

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

out vec4 frag_color;

void main() {
    vec3 N = normalize(v_world_normal);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(vec3(0.35, 0.25, 0.90));

    bool is_painted_panel = (u_is_car_body == 0) || (v_uv.x >= 0.0) ||
                            (v_color.r > 0.97 && v_color.g > 0.97 && v_color.b > 0.97);
    vec3 base = is_painted_panel ? (v_color * u_tint) : v_color;
    vec3 auto_emissive = vec3(0.0);
    if (u_is_car_body != 0 && !is_painted_panel && max(v_color.r, max(v_color.g, v_color.b)) > 0.80) {
        auto_emissive = v_color * 0.60;
    }

    if (u_has_decal != 0 && v_uv.x >= 0.0 && v_uv.y >= 0.0) {
        vec4 d = texture(u_decal_tex, v_uv);
        vec3 decal_rgb = (u_decal_tint_mode != 0) ? (d.rgb * u_accent_color) : d.rgb;
        base = mix(base, decal_rgb, d.a);
    }

    float hemi = 0.5 + 0.5 * N.z;
    vec3 ambient = mix(vec3(0.18, 0.20, 0.23), vec3(0.46, 0.50, 0.56), hemi);

    float ndotl = max(dot(N, L), 0.0);
    vec3 L_fill = normalize(vec3(-0.55, -0.40, 0.60));
    float fill = max(dot(N, L_fill), 0.0) * 0.28;
    vec3 H = normalize(L + V);
    float spec_mult = is_painted_panel ? u_finish_params.x : 0.24;
    float shininess = is_painted_panel ? max(u_finish_params.y, 1.0) : 28.0;
    float spec = pow(max(dot(N, H), 0.0), shininess) * spec_mult;

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    vec3 rim_col = (u_is_pearlescent != 0 && is_painted_panel) ? u_accent_color : vec3(0.60);
    float rim_str = is_painted_panel ? u_finish_params.z : 0.14;
    vec3 rim = rim_col * (fresnel * rim_str);

    vec3 lit = base * (ambient + ndotl * 0.72 + fill) + vec3(spec) + rim + u_emissive + auto_emissive;
    frag_color = vec4(lit, u_alpha);
}
)GLSL";

struct GpuMesh {
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint ebo = 0;
    GLsizei index_count = 0;

    void Upload(const rl::MeshData& data) {
        Destroy();
        if (data.vertices.empty() || data.indices.empty() || !rl::gl::IsLoaded()) {
            return;
        }
        rl::gl::GenVertexArrays(1, &vao);
        rl::gl::GenBuffers(1, &vbo);
        rl::gl::GenBuffers(1, &ebo);

        rl::gl::BindVertexArray(vao);
        rl::gl::BindBuffer(GL_ARRAY_BUFFER, vbo);
        rl::gl::BufferData(GL_ARRAY_BUFFER,
                           static_cast<GLsizeiptr>(data.vertices.size() * sizeof(rl::MeshVertex)),
                           data.vertices.data(), GL_STATIC_DRAW);

        rl::gl::BindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        rl::gl::BufferData(GL_ELEMENT_ARRAY_BUFFER,
                           static_cast<GLsizeiptr>(data.indices.size() * sizeof(uint32_t)),
                           data.indices.data(), GL_STATIC_DRAW);

        const GLsizei stride = static_cast<GLsizei>(sizeof(rl::MeshVertex));
        rl::gl::EnableVertexAttribArray(0);
        rl::gl::VertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(0));
        rl::gl::EnableVertexAttribArray(1);
        rl::gl::VertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                                    reinterpret_cast<const void*>(sizeof(rl::Vec3)));
        rl::gl::EnableVertexAttribArray(2);
        rl::gl::VertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride,
                                    reinterpret_cast<const void*>(2 * sizeof(rl::Vec3)));
        rl::gl::EnableVertexAttribArray(3);
        rl::gl::VertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, stride,
                                    reinterpret_cast<const void*>(3 * sizeof(rl::Vec3)));

        rl::gl::BindVertexArray(0);
        index_count = static_cast<GLsizei>(data.indices.size());
    }

    void Destroy() noexcept {
        if (rl::gl::IsLoaded()) {
            if (ebo != 0) rl::gl::DeleteBuffers(1, &ebo);
            if (vbo != 0) rl::gl::DeleteBuffers(1, &vbo);
            if (vao != 0) rl::gl::DeleteVertexArrays(1, &vao);
        }
        vao = 0;
        vbo = 0;
        ebo = 0;
        index_count = 0;
    }

    void Draw(GLenum mode = GL_TRIANGLES) const noexcept {
        if (vao == 0 || index_count == 0) {
            return;
        }
        rl::gl::BindVertexArray(vao);
        rl::gl::DrawElements(mode, index_count, GL_UNSIGNED_INT, nullptr);
        rl::gl::BindVertexArray(0);
    }
};

struct CameraViewSpec {
    const char* label;
    int col;
    int row;
    float fov_deg;
    rl::Vec3 eye;
    rl::Vec3 target;
    rl::Vec3 up;
};

rl::MeshData BuildShowroomDiscMesh() {
    rl::MeshData mesh;
    constexpr int kSegs = 64;
    constexpr float kRadius = 112.0f;
    constexpr float kTopZ = -2.0f;
    constexpr float kBotZ = -5.0f;
    const rl::Vec3 top_col{0.105f, 0.138f, 0.205f};
    const rl::Vec3 rim_col{0.155f, 0.205f, 0.305f};
    const rl::Vec3 side_col{0.075f, 0.095f, 0.140f};

    const uint32_t center_top = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({{0.0f, 0.0f, kTopZ}, {0.0f, 0.0f, 1.0f}, top_col, -1.0f, -1.0f});
    const uint32_t center_bot = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({{0.0f, 0.0f, kBotZ}, {0.0f, 0.0f, -1.0f}, side_col, -1.0f, -1.0f});

    for (int i = 0; i < kSegs; ++i) {
        const float a0 = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
        const float a1 = (2.0f * kPi * static_cast<float>(i + 1)) / static_cast<float>(kSegs);
        const float c0 = std::cos(a0), s0 = std::sin(a0);
        const float c1 = std::cos(a1), s1 = std::sin(a1);

        // Top face (CCW looking from +Z)
        const uint32_t t0 = static_cast<uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({{c0 * kRadius, s0 * kRadius, kTopZ}, {0.0f, 0.0f, 1.0f}, rim_col, -1.0f, -1.0f});
        mesh.vertices.push_back({{c1 * kRadius, s1 * kRadius, kTopZ}, {0.0f, 0.0f, 1.0f}, rim_col, -1.0f, -1.0f});
        mesh.indices.push_back(center_top);
        mesh.indices.push_back(t0);
        mesh.indices.push_back(t0 + 1);

        // Bottom face (CCW looking from -Z)
        const uint32_t b0 = static_cast<uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({{c0 * kRadius, s0 * kRadius, kBotZ}, {0.0f, 0.0f, -1.0f}, side_col, -1.0f, -1.0f});
        mesh.vertices.push_back({{c1 * kRadius, s1 * kRadius, kBotZ}, {0.0f, 0.0f, -1.0f}, side_col, -1.0f, -1.0f});
        mesh.indices.push_back(center_bot);
        mesh.indices.push_back(b0 + 1);
        mesh.indices.push_back(b0);

        // Outer cylinder skirt
        const rl::Vec3 n_out = rl::Vec3{(c0 + c1) * 0.5f, (s0 + s1) * 0.5f, 0.0f}.Normalized();
        const uint32_t q0 = static_cast<uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({{c0 * kRadius, s0 * kRadius, kBotZ}, n_out, side_col, -1.0f, -1.0f});
        mesh.vertices.push_back({{c1 * kRadius, s1 * kRadius, kBotZ}, n_out, side_col, -1.0f, -1.0f});
        mesh.vertices.push_back({{c1 * kRadius, s1 * kRadius, kTopZ}, n_out, rim_col, -1.0f, -1.0f});
        mesh.vertices.push_back({{c0 * kRadius, s0 * kRadius, kTopZ}, n_out, rim_col, -1.0f, -1.0f});
        mesh.indices.push_back(q0 + 0);
        mesh.indices.push_back(q0 + 1);
        mesh.indices.push_back(q0 + 2);
        mesh.indices.push_back(q0 + 0);
        mesh.indices.push_back(q0 + 2);
        mesh.indices.push_back(q0 + 3);
    }

    // Subtle dark elliptical contact-shadow plate directly beneath the chassis at Z = -1.97f
    const float sx = 64.0f;
    const float sy = 36.0f;
    const float sz = -1.97f;
    const rl::Vec3 shadow_col{0.032f, 0.042f, 0.064f};
    const uint32_t sc = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({{10.0f, 0.0f, sz}, {0.0f, 0.0f, 1.0f}, shadow_col, -1.0f, -1.0f});
    for (int i = 0; i < 32; ++i) {
        const float a0 = (2.0f * kPi * static_cast<float>(i)) / 32.0f;
        const float a1 = (2.0f * kPi * static_cast<float>(i + 1)) / 32.0f;
        const uint32_t v = static_cast<uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({{10.0f + std::cos(a0) * sx, std::sin(a0) * sy, sz}, {0.0f, 0.0f, 1.0f}, shadow_col, -1.0f, -1.0f});
        mesh.vertices.push_back({{10.0f + std::cos(a1) * sx, std::sin(a1) * sy, sz}, {0.0f, 0.0f, 1.0f}, shadow_col, -1.0f, -1.0f});
        mesh.indices.push_back(sc);
        mesh.indices.push_back(v);
        mesh.indices.push_back(v + 1);
    }

    return mesh;
}

rl::MeshData BuildShowroomGridLines() {
    rl::MeshData mesh;
    constexpr float kGridR = 110.0f;
    constexpr float kZ = -1.93f;
    const rl::Vec3 line_col{0.21f, 0.30f, 0.45f};
    const rl::Vec3 ring_col{0.26f, 0.44f, 0.68f};

    auto push_seg = [&](const rl::Vec3& a, const rl::Vec3& b, const rl::Vec3& col) {
        const uint32_t idx = static_cast<uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({a, {0.0f, 0.0f, 1.0f}, col, -1.0f, -1.0f});
        mesh.vertices.push_back({b, {0.0f, 0.0f, 1.0f}, col, -1.0f, -1.0f});
        mesh.indices.push_back(idx);
        mesh.indices.push_back(idx + 1);
    };

    // Orthogonal grid clipped inside the circular turntable
    for (int step = -100; step <= 100; step += 20) {
        const float v = static_cast<float>(step);
        const float span = std::sqrt(std::max(0.0f, kGridR * kGridR - v * v));
        if (span > 2.0f) {
            push_seg({-span, v, kZ}, {span, v, kZ}, line_col);
            push_seg({v, -span, kZ}, {v, span, kZ}, line_col);
        }
    }

    // Concentric turntable accent rings
    for (float r : {82.0f, 111.0f}) {
        constexpr int kRingSegs = 64;
        for (int i = 0; i < kRingSegs; ++i) {
            const float a0 = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kRingSegs);
            const float a1 = (2.0f * kPi * static_cast<float>(i + 1)) / static_cast<float>(kRingSegs);
            push_seg({std::cos(a0) * r, std::sin(a0) * r, kZ + 0.02f},
                     {std::cos(a1) * r, std::sin(a1) * r, kZ + 0.02f},
                     ring_col);
        }
    }

    return mesh;
}

void DrawMesh(const rl::Shader& shader,
              const GpuMesh& mesh,
              const rl::Mat4& model,
              const rl::Mat4& view_proj,
              const rl::Vec3& tint,
              const rl::Vec3& finish_params,
              GLenum mode = GL_TRIANGLES) {
    shader.SetMat4("u_model", model.Data());
    shader.SetMat4("u_view_proj", view_proj.Data());
    shader.SetVec3("u_tint", tint);
    shader.SetVec3("u_emissive", {0.0f, 0.0f, 0.0f});
    shader.SetFloat("u_alpha", 1.0f);
    shader.SetVec3("u_accent_color", {1.0f, 1.0f, 1.0f});
    shader.SetVec3("u_finish_params", finish_params);
    shader.SetInt("u_is_pearlescent", 0);
    shader.SetInt("u_has_decal", 0);
    shader.SetInt("u_decal_tint_mode", 0);
    mesh.Draw(mode);
}

void BlendPixel(std::vector<uint8_t>& rgba, int x, int y,
                uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    if (x < 0 || y < 0 || x >= kWidth || y >= kHeight || a == 0) {
        return;
    }
    const size_t off = static_cast<size_t>((y * kWidth + x) * 4);
    if (a == 255) {
        rgba[off + 0] = r;
        rgba[off + 1] = g;
        rgba[off + 2] = b;
        rgba[off + 3] = 255;
        return;
    }
    const float fa = static_cast<float>(a) / 255.0f;
    const float inv = 1.0f - fa;
    rgba[off + 0] = static_cast<uint8_t>(std::round(static_cast<float>(r) * fa + static_cast<float>(rgba[off + 0]) * inv));
    rgba[off + 1] = static_cast<uint8_t>(std::round(static_cast<float>(g) * fa + static_cast<float>(rgba[off + 1]) * inv));
    rgba[off + 2] = static_cast<uint8_t>(std::round(static_cast<float>(b) * fa + static_cast<float>(rgba[off + 2]) * inv));
    rgba[off + 3] = 255;
}

void FillRect(std::vector<uint8_t>& rgba, int x0, int y0, int w, int h,
              uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    const int x1 = std::min(kWidth, x0 + w);
    const int y1 = std::min(kHeight, y0 + h);
    x0 = std::max(0, x0);
    y0 = std::max(0, y0);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            BlendPixel(rgba, x, y, r, g, b, a);
        }
    }
}

void DrawRectOutline(std::vector<uint8_t>& rgba, int x0, int y0, int w, int h, int t,
                     uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    FillRect(rgba, x0, y0, w, t, r, g, b, a);
    FillRect(rgba, x0, y0 + h - t, w, t, r, g, b, a);
    FillRect(rgba, x0, y0 + t, t, h - 2 * t, r, g, b, a);
    FillRect(rgba, x0 + w - t, y0 + t, t, h - 2 * t, r, g, b, a);
}

void DrawAtlasText(std::vector<uint8_t>& rgba,
                   const std::array<uint8_t, rl::BitmapFont::ATLAS_W * rl::BitmapFont::ATLAS_H * 4>& atlas,
                   int x, int y, int scale, std::string_view text,
                   uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) noexcept {
    int cur_x = x;
    for (char ch : text) {
        int code = static_cast<unsigned char>(ch);
        if (code < 32 || code > 126) {
            code = '?';
        }
        const int idx = code - 32;
        if (idx > 0) {
            const int cell_x = (idx % 16) * 8;
            const int cell_y = (idx / 16) * 8;
            for (int py = 0; py < 8; ++py) {
                for (int px = 0; px < 8; ++px) {
                    const size_t aoff = static_cast<size_t>(((cell_y + py) * rl::BitmapFont::ATLAS_W + (cell_x + px)) * 4);
                    const uint8_t glyph_a = atlas[aoff + 3];
                    if (glyph_a > 0) {
                        const uint8_t out_a = static_cast<uint8_t>((static_cast<int>(glyph_a) * static_cast<int>(a)) / 255);
                        FillRect(rgba, cur_x + px * scale, y + py * scale, scale, scale, r, g, b, out_a);
                    }
                }
            }
        }
        cur_x += 8 * scale;
    }
}

void DrawAtlasTextWithShadow(std::vector<uint8_t>& rgba,
                             const std::array<uint8_t, rl::BitmapFont::ATLAS_W * rl::BitmapFont::ATLAS_H * 4>& atlas,
                             int x, int y, int scale, std::string_view text,
                             uint8_t r, uint8_t g, uint8_t b, int shadow_px = 2) noexcept {
    DrawAtlasText(rgba, atlas, x + shadow_px, y + shadow_px, scale, text, 6, 9, 14, 235);
    DrawAtlasText(rgba, atlas, x, y, scale, text, r, g, b, 255);
}

struct ScopedSdlGl {
    SDL_Window* window = nullptr;
    SDL_GLContext context = nullptr;
    bool sdl_initialized = false;

    ~ScopedSdlGl() {
        if (context) {
            SDL_GL_DeleteContext(context);
            context = nullptr;
        }
        if (window) {
            SDL_DestroyWindow(window);
            window = nullptr;
        }
        if (sdl_initialized) {
            SDL_Quit();
            sdl_initialized = false;
        }
    }
};

struct ScopedFbo {
    GLuint fbo = 0;
    GLuint color_tex = 0;
    GLuint depth_rbo = 0;

    ~ScopedFbo() {
        if (rl::gl::IsLoaded()) {
            if (depth_rbo != 0) rl::gl::DeleteRenderbuffers(1, &depth_rbo);
            if (color_tex != 0) rl::gl::DeleteTextures(1, &color_tex);
            if (fbo != 0) rl::gl::DeleteFramebuffers(1, &fbo);
        }
    }
};

void PrintUsage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [<output.png>] [--team blue|orange] [--body octane|fennec|takumi_rxt|dominus|breakout|plank] [--export-templates <decals_root>]\n",
                 argv0);
}

} // namespace

int main(int argc, char** argv) {
#if !defined(RL_HAS_LIBPNG) || !RL_HAS_LIBPNG
    std::fprintf(stderr, "[rl_takumi_preview] Error: libpng support (RL_HAS_LIBPNG=1) is required to write PNG output.\n");
    return 1;
#else
    std::string output_path = "takumi_rxt_preview.png";
    bool has_output_arg = false;
    bool export_templates = false;
    bool orange_team = false;
    rl::CarBodyId body_id = rl::CarBodyId::TakumiRXT;
    std::string decals_root;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        }
        if (arg == "--export-templates") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[rl_takumi_preview] Error: --export-templates requires a directory path.\n");
                PrintUsage(argv[0]);
                return 1;
            }
            export_templates = true;
            decals_root = argv[++i];
            continue;
        }
        if (arg == "--team") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[rl_takumi_preview] Error: --team requires 'blue' or 'orange'.\n");
                return 1;
            }
            const std::string_view t = argv[++i];
            orange_team = (t == "orange" || t == "ORANGE");
            continue;
        }
        if (arg == "--body") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[rl_takumi_preview] Error: --body requires a car slug.\n");
                return 1;
            }
            const std::string_view b = argv[++i];
            if (b == "octane") body_id = rl::CarBodyId::Octane;
            else if (b == "fennec") body_id = rl::CarBodyId::Fennec;
            else if (b == "takumi_rxt" || b == "takumi") body_id = rl::CarBodyId::TakumiRXT;
            else if (b == "dominus") body_id = rl::CarBodyId::Dominus;
            else if (b == "breakout") body_id = rl::CarBodyId::Breakout;
            else if (b == "plank") body_id = rl::CarBodyId::Plank;
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            std::fprintf(stderr, "[rl_takumi_preview] Error: unknown option '%s'.\n", argv[i]);
            PrintUsage(argv[0]);
            return 1;
        }
        if (has_output_arg) {
            std::fprintf(stderr, "[rl_takumi_preview] Error: unexpected extra positional argument '%s'.\n", argv[i]);
            PrintUsage(argv[0]);
            return 1;
        }
        output_path = std::string(arg);
        has_output_arg = true;
    }

    ScopedSdlGl sdl_gl;
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::fprintf(stderr, "[rl_takumi_preview] SDL_Init(SDL_INIT_VIDEO) failed: %s\n", SDL_GetError());
        return 1;
    }
    sdl_gl.sdl_initialized = true;

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);

    sdl_gl.window = SDL_CreateWindow("rl_takumi_preview",
                                     SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
                                     64, 64,
                                     SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (!sdl_gl.window) {
        std::fprintf(stderr, "[rl_takumi_preview] SDL_CreateWindow failed: %s\n", SDL_GetError());
        return 1;
    }

    sdl_gl.context = SDL_GL_CreateContext(sdl_gl.window);
    if (!sdl_gl.context) {
        std::fprintf(stderr, "[rl_takumi_preview] SDL_GL_CreateContext(3.3 Core) failed: %s\n", SDL_GetError());
        return 1;
    }

    if (!rl::gl::LoadFunctions()) {
        std::fprintf(stderr, "[rl_takumi_preview] rl::gl::LoadFunctions() failed.\n");
        return 1;
    }

    rl::Shader world_shader;
    std::string shader_err;
    if (!world_shader.CompileFromSource(kWorldVertSrc, kWorldFragSrc, &shader_err)) {
        std::fprintf(stderr, "[rl_takumi_preview] Shader compilation failed: %s\n", shader_err.c_str());
        return 1;
    }

    ScopedFbo fbo;
    rl::gl::GenFramebuffers(1, &fbo.fbo);
    rl::gl::BindFramebuffer(GL_FRAMEBUFFER, fbo.fbo);

    rl::gl::GenTextures(1, &fbo.color_tex);
    rl::gl::BindTexture(GL_TEXTURE_2D, fbo.color_tex);
    rl::gl::TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, kWidth, kHeight, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    rl::gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    rl::gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    rl::gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    rl::gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    rl::gl::FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fbo.color_tex, 0);

    rl::gl::GenRenderbuffers(1, &fbo.depth_rbo);
    rl::gl::BindRenderbuffer(GL_RENDERBUFFER, fbo.depth_rbo);
    rl::gl::RenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, kWidth, kHeight);
    rl::gl::FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, fbo.depth_rbo);

    const GLenum fbo_status = rl::gl::CheckFramebufferStatus(GL_FRAMEBUFFER);
    if (fbo_status != GL_FRAMEBUFFER_COMPLETE) {
        std::fprintf(stderr, "[rl_takumi_preview] Offscreen FBO incomplete: 0x%x\n", fbo_status);
        rl::gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
        return 1;
    }

    // Generate car body and Sport5Spoke wheels directly from engine mesh generators
    const rl::MeshData body_mesh_data = rl::mesh_gen::GenerateCarBody(body_id);
    const rl::MeshData wheel_mesh_data = rl::mesh_gen::GenerateWheelStyled(rl::WheelStyle::Sport5Spoke, 12.5f, 10.5f, 18);
    const rl::MeshData disc_mesh_data = BuildShowroomDiscMesh();
    const rl::MeshData grid_mesh_data = BuildShowroomGridLines();

    const size_t body_tris = body_mesh_data.indices.size() / 3;
    const size_t body_verts = body_mesh_data.vertices.size();

    GpuMesh body_gpu;
    GpuMesh wheel_gpu;
    GpuMesh disc_gpu;
    GpuMesh grid_gpu;
    body_gpu.Upload(body_mesh_data);
    wheel_gpu.Upload(wheel_mesh_data);
    disc_gpu.Upload(disc_mesh_data);
    grid_gpu.Upload(grid_mesh_data);

    // Clear full 1920x1080 offscreen FBO once
    rl::gl::BindFramebuffer(GL_FRAMEBUFFER, fbo.fbo);
    rl::gl::Disable(GL_SCISSOR_TEST);
    rl::gl::Viewport(0, 0, kWidth, kHeight);
    rl::gl::ClearColor(0.071f, 0.094f, 0.141f, 1.0f);
    rl::gl::Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    rl::gl::Enable(GL_DEPTH_TEST);
    rl::gl::DepthFunc(GL_LESS);
    rl::gl::DepthMask(GL_TRUE);
    rl::gl::Enable(GL_CULL_FACE);
    rl::gl::CullFace(GL_BACK);
    rl::gl::FrontFace(GL_CCW);
    rl::gl::Disable(GL_BLEND);

    const std::array<CameraViewSpec, 4> kViews = {{
        {"FRONT-LEFT 3/4",    0, 0, 32.0f, { 160.0f,  130.0f,  60.0f}, {  9.0f, 0.0f, 16.0f}, {0.0f, 0.0f, 1.0f}},
        {"REAR-RIGHT 3/4",    1, 0, 32.0f, {-155.0f, -128.0f,  60.0f}, {  4.0f, 0.0f, 17.0f}, {0.0f, 0.0f, 1.0f}},
        {"LEFT SIDE PROFILE", 0, 1, 22.0f, {  10.0f,  300.0f,  20.0f}, { 10.0f, 0.0f, 16.0f}, {0.0f, 0.0f, 1.0f}},
        {"TOP-DOWN",          1, 1, 30.0f, {  10.0f,    0.0f, 275.0f}, { 10.0f, 0.0f, 14.0f}, {1.0f, 0.0f, 0.0f}},
    }};

    static constexpr std::array<rl::Vec3, 4> kWheelOffsets = {{
        { 38.0f,  30.5f, 10.5f},
        { 38.0f, -30.5f, 10.5f},
        {-34.0f,  30.5f, 10.5f},
        {-34.0f, -30.5f, 10.5f}
    }};

    const rl::Vec3 car_paint = orange_team ? rl::cosmetics::kOrangePalette[0].rgb : rl::cosmetics::kBluePalette[0].rgb;
    const rl::Vec3 glossy_params = rl::cosmetics::FinishShaderParams(rl::PaintFinish::Glossy);
    const rl::Vec3 matte_floor_params{0.04f, 4.0f, 0.02f};
    const rl::Vec3 wheel_params{0.50f, 28.0f, 0.18f};
    const float aspect = static_cast<float>(kTileW) / static_cast<float>(kTileH);
    const rl::Mat4 identity = rl::Mat4::Identity();
    const rl::Quat flip_z_180 = rl::Quat::FromAxisAngle(rl::Vec3::UnitZ(), kPi);

    world_shader.Use();
    rl::gl::Enable(GL_SCISSOR_TEST);

    for (const auto& v : kViews) {
        const int vp_x = v.col * kTileW;
        // OpenGL bottom-up origin: row 0 sits below header (vp_y = 502), row 1 sits at bottom (vp_y = 0)
        const int vp_y = (v.row == 0) ? (kHeight - kHeaderH - kTileH) : 0;

        rl::gl::Viewport(vp_x, vp_y, kTileW, kTileH);
        rl::gl::Scissor(vp_x, vp_y, kTileW, kTileH);
        rl::gl::ClearColor(0.075f, 0.102f, 0.153f, 1.0f);
        rl::gl::Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        const float fov_rad = v.fov_deg * (kPi / 180.0f);
        const rl::Mat4 view = rl::Mat4::LookAt(v.eye, v.target, v.up);
        const rl::Mat4 proj = rl::Mat4::Perspective(fov_rad, aspect, 5.0f, 2000.0f);
        const rl::Mat4 view_proj = proj * view;

        world_shader.SetVec3("u_cam_pos", v.eye);

        // Showroom floor disc & grid at Z = -2.0f
        world_shader.SetInt("u_is_car_body", 0);
        DrawMesh(world_shader, disc_gpu, identity, view_proj, {1.0f, 1.0f, 1.0f}, matte_floor_params, GL_TRIANGLES);
        DrawMesh(world_shader, grid_gpu, identity, view_proj, {1.0f, 1.0f, 1.0f}, matte_floor_params, GL_LINES);

        // Car body in selected team glossy paint (preserves glowing xenon lights & crimson LED bar!)
        world_shader.SetInt("u_is_car_body", 1);
        DrawMesh(world_shader, body_gpu, identity, view_proj, car_paint, glossy_params, GL_TRIANGLES);

        // 4 Sport 5-Spoke wheels at kWheelOffsets (Octane gets authentic larger rear tires: 14.5 uu)
        world_shader.SetInt("u_is_car_body", 0);
        for (size_t wi = 0; wi < 4; ++wi) {
            rl::Vec3 off = kWheelOffsets[wi];
            rl::Vec3 scale{1.0f, 1.0f, 1.0f};
            if (body_id == rl::CarBodyId::Octane && wi >= 2) {
                scale = {1.16f, 1.18f, 1.16f};
                off.z += 2.0f;
                off.y = (off.y > 0.0f) ? 31.8f : -31.8f;
            }
            const rl::Quat q = (off.y < 0.0f) ? flip_z_180 : rl::Quat::Identity();
            const rl::Mat4 wheel_model = rl::Mat4::FromTransform(off, q, scale);
            DrawMesh(world_shader, wheel_gpu, wheel_model, view_proj, {1.0f, 1.0f, 1.0f}, wheel_params, GL_TRIANGLES);
        }
    }

    rl::gl::Disable(GL_SCISSOR_TEST);

    // Readback 1920x1080 RGBA8 from offscreen FBO
    std::vector<uint8_t> pixels(static_cast<size_t>(kWidth) * static_cast<size_t>(kHeight) * 4u, 0);
    rl::gl::PixelStorei(GL_PACK_ALIGNMENT, 1);
    rl::gl::ReadPixels(0, 0, kWidth, kHeight, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    rl::gl::BindFramebuffer(GL_FRAMEBUFFER, 0);

    // Flip vertically from OpenGL bottom-up scanlines to top-down PNG scanlines
    const size_t row_bytes = static_cast<size_t>(kWidth) * 4u;
    std::vector<uint8_t> scratch_row(row_bytes);
    for (int y = 0; y < kHeight / 2; ++y) {
        uint8_t* top = pixels.data() + static_cast<size_t>(y) * row_bytes;
        uint8_t* bot = pixels.data() + static_cast<size_t>(kHeight - 1 - y) * row_bytes;
        std::memcpy(scratch_row.data(), top, row_bytes);
        std::memcpy(top, bot, row_bytes);
        std::memcpy(bot, scratch_row.data(), row_bytes);
    }

    // Free GPU meshes and shader cleanly before saving PNG
    body_gpu.Destroy();
    wheel_gpu.Destroy();
    disc_gpu.Destroy();
    grid_gpu.Destroy();
    world_shader.Destroy();

    // Composite crisp CPU overlays (header bar, live mesh counts, tile borders, angle labels)
    std::array<uint8_t, rl::BitmapFont::ATLAS_W * rl::BitmapFont::ATLAS_H * 4> font_atlas{};
    rl::BitmapFont::BuildAtlasRGBA(font_atlas);

    // Header background gradient (y = 0..76) + crisp bottom accent rule
    for (int y = 0; y < kHeaderH - 2; ++y) {
        const float t = static_cast<float>(y) / static_cast<float>(kHeaderH - 3);
        const uint8_t r = static_cast<uint8_t>(14 + t * 8);
        const uint8_t g = static_cast<uint8_t>(20 + t * 12);
        const uint8_t b = static_cast<uint8_t>(32 + t * 18);
        FillRect(pixels, 0, y, kWidth, 1, r, g, b, 255);
    }
    if (orange_team) {
        FillRect(pixels, 0, kHeaderH - 2, kWidth, 2, 255, 138, 42, 255);
    } else {
        FillRect(pixels, 0, kHeaderH - 2, kWidth, 2, 56, 189, 248, 255);
    }

    // Header title (left) and exact live polygon/vertex counts (right) at scale = 3 (24px tall)
    const std::string title_text = std::string(rl::cosmetics::BodyName(body_id)) +
                                   (orange_team ? " // ORANGE TEAM 3D PREVIEW" : " // LOW-POLY 3D PREVIEW");
    char counts_buf[128]{};
    std::snprintf(counts_buf, sizeof(counts_buf),
                  "POLYGONS: %zu TRIS | VERTICES: %zu",
                  body_tris, body_verts);
    const std::string counts_text(counts_buf);
    const int counts_w = static_cast<int>(counts_text.size()) * 8 * 3;

    DrawAtlasTextWithShadow(pixels, font_atlas, 26, 25, 3, title_text, 244, 248, 255, 2);
    if (orange_team) {
        DrawAtlasTextWithShadow(pixels, font_atlas, kWidth - 26 - counts_w, 25, 3, counts_text, 255, 174, 88, 2);
    } else {
        DrawAtlasTextWithShadow(pixels, font_atlas, kWidth - 26 - counts_w, 25, 3, counts_text, 110, 224, 255, 2);
    }

    // Tile borders (2px) and angle labels (scale = 2, 16px tall)
    for (const auto& v : kViews) {
        const int tx = v.col * kTileW;
        const int ty = kHeaderH + v.row * kTileH;
        DrawRectOutline(pixels, tx, ty, kTileW, kTileH, 2, 43, 59, 88, 255);

        const std::string_view label(v.label);
        const int label_w = static_cast<int>(label.size()) * 8 * 2;
        const int pad_x = 10;
        const int pad_y = 6;
        const int bx = tx + 12;
        const int by = ty + 12;
        const int bw = label_w + pad_x * 2;
        const int bh = 16 + pad_y * 2;

        FillRect(pixels, bx, by, bw, bh, 11, 16, 26, 196);
        DrawRectOutline(pixels, bx, by, bw, bh, 1, 56, 112, 168, 220);
        DrawAtlasTextWithShadow(pixels, font_atlas, bx + pad_x, by + pad_y, 2, label, 232, 241, 255, 2);
    }

    if (!rl::DecalManager::SaveImageRGBA(output_path, pixels.data(), kWidth, kHeight)) {
        std::fprintf(stderr, "[rl_takumi_preview] Failed to save preview image to '%s'.\n", output_path.c_str());
        return 1;
    }

    if (export_templates) {
        const int exported = rl::DecalManager::ExportAllTemplates(decals_root);
        if (exported <= 0) {
            std::fprintf(stderr, "[rl_takumi_preview] Failed to export templates to '%s'.\n", decals_root.c_str());
            return 1;
        }
        std::printf("[rl_takumi_preview] Exported %d decal templates to '%s'.\n", exported, decals_root.c_str());
    }

    std::printf("[rl_takumi_preview] Saved %dx%d preview (%zu tris, %zu verts) to '%s'.\n",
                kWidth, kHeight, body_tris, body_verts, output_path.c_str());
    return 0;
#endif
}
