#include "ui/sdf_ui.hpp"
#include "render/camera.hpp"
#include "ui/bitmap_font.hpp"

#if defined(__ANDROID__)
#include <SDL.h>
#else
#include <SDL2/SDL.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace rl {

namespace {

constexpr float kPi = 3.14159265358979323846f;

constexpr const char* kSdfVertSrc = R"GLSL(
#version 330 core
layout(location = 0) in vec2 a_quad;
layout(location = 1) in vec4 a_rect;
layout(location = 2) in vec4 a_pad_skew;
layout(location = 3) in vec4 a_style;
layout(location = 4) in vec4 a_arc;
layout(location = 5) in vec4 a_col_top;
layout(location = 6) in vec4 a_col_bot;
layout(location = 7) in vec4 a_col_border;

uniform mat4 u_ortho;

out vec2 v_local;
out vec2 v_half;
out vec2 v_skew_r;
out vec4 v_style;
out vec4 v_arc;
out vec4 v_col_top;
out vec4 v_col_bot;
out vec4 v_col_border;

void main() {
    vec2 extent = a_rect.zw + a_pad_skew.xy;
    vec2 local_pos = a_quad * extent;
    vec2 screen_pos = a_rect.xy + local_pos;

    v_local = local_pos;
    v_half = a_rect.zw;
    v_skew_r = a_pad_skew.zw;
    v_style = a_style;
    v_arc = a_arc;
    v_col_top = a_col_top;
    v_col_bot = a_col_bot;
    v_col_border = a_col_border;

    gl_Position = u_ortho * vec4(screen_pos, 0.0, 1.0);
}
)GLSL";

constexpr const char* kSdfFragSrc = R"GLSL(
#version 330 core
in vec2 v_local;
in vec2 v_half;
in vec2 v_skew_r;
in vec4 v_style;
in vec4 v_arc;
in vec4 v_col_top;
in vec4 v_col_bot;
in vec4 v_col_border;

out vec4 frag_color;

float sdRoundedBox(vec2 p, vec2 b, float r) {
    float cr = min(r, min(b.x, b.y));
    vec2 q = abs(p) - b + vec2(cr);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - cr;
}

float sdChamferBox(vec2 p, vec2 b, float ch) {
    float c = min(ch, min(b.x, b.y) * 0.92);
    vec2 q = abs(p) - b;
    float d_box = max(q.x, q.y);
    float d_diag = (q.x + q.y + c) * 0.70710678;
    return max(d_box, d_diag);
}

float sdArc(vec2 p, vec2 sc, float ra, float rb) {
    p.x = abs(p.x);
    float k = (sc.y * p.x > sc.x * p.y) ? dot(p, sc) : length(p);
    return sqrt(max(0.0, dot(p, p) + ra * ra - 2.0 * ra * k)) - rb;
}

void main() {
    int kind = int(v_style.x + 0.5);
    float border_w = v_style.y;
    float glow_w = v_style.z;

    float d = 0.0;
    if (kind == 2) {
        float center_ang = v_arc.x;
        float half_ap = v_arc.y;
        float ra = v_arc.z;
        float rb = v_arc.w;
        vec2 u = vec2(cos(center_ang), sin(center_ang));
        vec2 v = vec2(u.y, -u.x);
        vec2 p_rot = vec2(dot(v_local, v), dot(v_local, u));
        vec2 sc = vec2(sin(half_ap), cos(half_ap));
        d = sdArc(p_rot, sc, ra, rb);
    } else {
        vec2 p = v_local;
        p.x += p.y * v_skew_r.x;
        if (kind == 1) {
            d = sdChamferBox(p, v_half, v_skew_r.y);
        } else {
            d = sdRoundedBox(p, v_half, v_skew_r.y);
        }
    }

    float aa = max(fwidth(d), 0.75);
    float fill_alpha = 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, d);

    float grad_t = clamp((v_local.y + v_half.y) / max(2.0 * v_half.y, 1.0), 0.0, 1.0);
    vec4 fill = mix(v_col_top, v_col_bot, grad_t);

    float border_alpha = 0.0;
    if (border_w > 0.01) {
        float half_bw = border_w * 0.5;
        float d_border = abs(d + half_bw * 0.35) - half_bw;
        border_alpha = 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, d_border);
    }

    float glow_alpha = 0.0;
    if (glow_w > 0.01 && d > -0.5 * aa) {
        float gd = max(d, 0.0);
        glow_alpha = exp(-gd * 2.8 / glow_w) * (1.0 - smoothstep(glow_w * 0.85, glow_w * 1.35, gd));
    }

    float ga = v_col_border.a * glow_alpha * 0.55;
    vec3 pm_rgb = v_col_border.rgb * ga;
    float pm_a = ga;

    float fa = fill.a * fill_alpha;
    pm_rgb = fill.rgb * fa + pm_rgb * (1.0 - fa);
    pm_a = fa + pm_a * (1.0 - fa);

    float ba = v_col_border.a * border_alpha;
    pm_rgb = v_col_border.rgb * ba + pm_rgb * (1.0 - ba);
    pm_a = ba + pm_a * (1.0 - ba);

    if (pm_a < 0.002) {
        discard;
    }

    frag_color = vec4(pm_rgb / pm_a, clamp(pm_a, 0.0, 1.0));
}
)GLSL";

constexpr float kUnitQuad[12] = {
    -1.0f, -1.0f,
     1.0f, -1.0f,
     1.0f,  1.0f,
    -1.0f, -1.0f,
     1.0f,  1.0f,
    -1.0f,  1.0f
};

} // namespace

SdfUiRenderer::~SdfUiRenderer() {
    ShutdownGL();
}

bool SdfUiRenderer::InitializeGL() {
    ShutdownGL();
    if (!gl::IsLoaded() || SDL_GL_GetCurrentContext() == nullptr) {
        return false;
    }

    std::string err;
    if (!shader_.CompileFromSource(kSdfVertSrc, kSdfFragSrc, &err)) {
        std::fprintf(stderr, "[SdfUiRenderer] Shader failed: %s\n", err.c_str());
        return false;
    }

    gl::GenVertexArrays(1, &vao_);
    gl::GenBuffers(1, &quad_vbo_);
    gl::GenBuffers(1, &instance_vbo_);

    gl::BindVertexArray(vao_);

    gl::BindBuffer(GL_ARRAY_BUFFER, quad_vbo_);
    gl::BufferData(GL_ARRAY_BUFFER, sizeof(kUnitQuad), kUnitQuad, GL_STATIC_DRAW);
    gl::EnableVertexAttribArray(0);
    gl::VertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), reinterpret_cast<const void*>(0));

    gl::BindBuffer(GL_ARRAY_BUFFER, instance_vbo_);
    gl::BufferData(GL_ARRAY_BUFFER,
                   static_cast<GLsizeiptr>(instances_.size() * sizeof(SdfInstance)),
                   nullptr, GL_STREAM_DRAW);

    const GLsizei stride = static_cast<GLsizei>(sizeof(SdfInstance));
    auto bind_inst_vec4 = [&](GLuint loc, size_t byte_offset) {
        gl::EnableVertexAttribArray(loc);
        gl::VertexAttribPointer(loc, 4, GL_FLOAT, GL_FALSE, stride,
                                reinterpret_cast<const void*>(byte_offset));
        gl::VertexAttribDivisor(loc, 1);
    };

    bind_inst_vec4(1, offsetof(SdfInstance, rect));
    bind_inst_vec4(2, offsetof(SdfInstance, pad_skew));
    bind_inst_vec4(3, offsetof(SdfInstance, style));
    bind_inst_vec4(4, offsetof(SdfInstance, arc));
    bind_inst_vec4(5, offsetof(SdfInstance, col_top));
    bind_inst_vec4(6, offsetof(SdfInstance, col_bot));
    bind_inst_vec4(7, offsetof(SdfInstance, col_border));

    gl::BindVertexArray(0);
    gl::BindBuffer(GL_ARRAY_BUFFER, 0);

    ready_ = true;
    count_ = 0;
    return true;
}

void SdfUiRenderer::ShutdownGL() noexcept {
    if (SDL_GL_GetCurrentContext() != nullptr && gl::IsLoaded()) {
        if (instance_vbo_ != 0) {
            gl::DeleteBuffers(1, &instance_vbo_);
        }
        if (quad_vbo_ != 0) {
            gl::DeleteBuffers(1, &quad_vbo_);
        }
        if (vao_ != 0) {
            gl::DeleteVertexArrays(1, &vao_);
        }
        shader_.Destroy();
    }
    instance_vbo_ = 0;
    quad_vbo_ = 0;
    vao_ = 0;
    ready_ = false;
    count_ = 0;
}

void SdfUiRenderer::BeginFrame(int win_w, int win_h) noexcept {
    win_w_ = std::max(1, win_w);
    win_h_ = std::max(1, win_h);
    count_ = 0;
}

void SdfUiRenderer::PushInstance(const SdfInstance& inst) noexcept {
    if (count_ >= MAX_PRIMITIVES) {
        return;
    }
    instances_[count_++] = inst;
}

void SdfUiRenderer::DrawRoundedBox(float x, float y, float w, float h,
                                   float radius, float skew_x,
                                   SdfColor col_top, SdfColor col_bot,
                                   SdfColor border_col, float border_w,
                                   float glow_w) noexcept {
    if (w <= 0.0f || h <= 0.0f) {
        return;
    }
    const float hw = w * 0.5f;
    const float hh = h * 0.5f;
    const float g = std::max(0.0f, glow_w);
    const float b = std::max(0.0f, border_w);
    const float pad_x = std::fabs(skew_x) * hh + g * 1.4f + b + 3.0f;
    const float pad_y = g * 1.4f + b + 3.0f;

    SdfInstance inst{};
    inst.rect[0] = x + hw;
    inst.rect[1] = y + hh;
    inst.rect[2] = hw;
    inst.rect[3] = hh;
    inst.pad_skew[0] = pad_x;
    inst.pad_skew[1] = pad_y;
    inst.pad_skew[2] = skew_x;
    inst.pad_skew[3] = std::max(0.0f, radius);
    inst.style[0] = static_cast<float>(ShapeKind::RoundedBox);
    inst.style[1] = b;
    inst.style[2] = g;
    inst.style[3] = 0.0f;
    inst.col_top[0] = col_top.r; inst.col_top[1] = col_top.g; inst.col_top[2] = col_top.b; inst.col_top[3] = col_top.a;
    inst.col_bot[0] = col_bot.r; inst.col_bot[1] = col_bot.g; inst.col_bot[2] = col_bot.b; inst.col_bot[3] = col_bot.a;
    inst.col_border[0] = border_col.r; inst.col_border[1] = border_col.g; inst.col_border[2] = border_col.b; inst.col_border[3] = border_col.a;
    PushInstance(inst);
}

void SdfUiRenderer::DrawChamferBox(float x, float y, float w, float h,
                                   float chamfer, float skew_x,
                                   SdfColor col_top, SdfColor col_bot,
                                   SdfColor border_col, float border_w,
                                   float glow_w) noexcept {
    if (w <= 0.0f || h <= 0.0f) {
        return;
    }
    const float hw = w * 0.5f;
    const float hh = h * 0.5f;
    const float g = std::max(0.0f, glow_w);
    const float b = std::max(0.0f, border_w);
    const float pad_x = std::fabs(skew_x) * hh + g * 1.4f + b + 3.0f;
    const float pad_y = g * 1.4f + b + 3.0f;

    SdfInstance inst{};
    inst.rect[0] = x + hw;
    inst.rect[1] = y + hh;
    inst.rect[2] = hw;
    inst.rect[3] = hh;
    inst.pad_skew[0] = pad_x;
    inst.pad_skew[1] = pad_y;
    inst.pad_skew[2] = skew_x;
    inst.pad_skew[3] = std::max(0.0f, chamfer);
    inst.style[0] = static_cast<float>(ShapeKind::ChamferBox);
    inst.style[1] = b;
    inst.style[2] = g;
    inst.style[3] = 0.0f;
    inst.col_top[0] = col_top.r; inst.col_top[1] = col_top.g; inst.col_top[2] = col_top.b; inst.col_top[3] = col_top.a;
    inst.col_bot[0] = col_bot.r; inst.col_bot[1] = col_bot.g; inst.col_bot[2] = col_bot.b; inst.col_bot[3] = col_bot.a;
    inst.col_border[0] = border_col.r; inst.col_border[1] = border_col.g; inst.col_border[2] = border_col.b; inst.col_border[3] = border_col.a;
    PushInstance(inst);
}

void SdfUiRenderer::DrawArc(float cx, float cy, float radius, float thickness,
                            float start_angle_rad, float sweep_rad,
                            SdfColor col_top, SdfColor col_bot,
                            SdfColor glow_col, float border_w,
                            float glow_w) noexcept {
    if (radius <= 0.5f || thickness <= 0.5f || std::fabs(sweep_rad) <= 0.002f) {
        return;
    }
    const float clamped_sweep = std::clamp(std::fabs(sweep_rad), 0.002f, 2.0f * kPi);
    const float half_ap = clamped_sweep * 0.5f;
    const float center_ang = start_angle_rad + ((sweep_rad >= 0.0f) ? half_ap : -half_ap);
    const float rb = thickness * 0.5f;
    const float g = std::max(0.0f, glow_w);
    const float b = std::max(0.0f, border_w);
    const float extent = radius + rb + g * 1.4f + b + 3.0f;

    SdfInstance inst{};
    inst.rect[0] = cx;
    inst.rect[1] = cy;
    inst.rect[2] = radius + rb;
    inst.rect[3] = radius + rb;
    inst.pad_skew[0] = extent - (radius + rb);
    inst.pad_skew[1] = extent - (radius + rb);
    inst.pad_skew[2] = 0.0f;
    inst.pad_skew[3] = 0.0f;
    inst.style[0] = static_cast<float>(ShapeKind::Arc);
    inst.style[1] = b;
    inst.style[2] = g;
    inst.style[3] = 0.0f;
    inst.arc[0] = center_ang;
    inst.arc[1] = half_ap;
    inst.arc[2] = radius;
    inst.arc[3] = rb;
    inst.col_top[0] = col_top.r; inst.col_top[1] = col_top.g; inst.col_top[2] = col_top.b; inst.col_top[3] = col_top.a;
    inst.col_bot[0] = col_bot.r; inst.col_bot[1] = col_bot.g; inst.col_bot[2] = col_bot.b; inst.col_bot[3] = col_bot.a;
    inst.col_border[0] = glow_col.r; inst.col_border[1] = glow_col.g; inst.col_border[2] = glow_col.b; inst.col_border[3] = glow_col.a;
    PushInstance(inst);
}

void SdfUiRenderer::Flush(BitmapFont* flush_font) {
    if (flush_font != nullptr) {
        flush_font->Flush();
    }
    if (count_ == 0) {
        return;
    }
    if (!ready_) {
        if (!InitializeGL()) {
            count_ = 0;
            return;
        }
    }
    if (!shader_.IsValid() || vao_ == 0) {
        count_ = 0;
        return;
    }

    const Mat4 ortho = Mat4::Ortho(0.0f, static_cast<float>(win_w_),
                                   static_cast<float>(win_h_), 0.0f, -1.0f, 1.0f);

    gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
    gl::Viewport(0, 0, win_w_, win_h_);
    gl::Disable(GL_DEPTH_TEST);
    gl::Disable(GL_CULL_FACE);
    gl::Enable(GL_BLEND);
    gl::BlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    shader_.Use();
    shader_.SetMat4("u_ortho", ortho.Data());

    gl::BindVertexArray(vao_);
    gl::BindBuffer(GL_ARRAY_BUFFER, instance_vbo_);
    gl::BufferSubData(GL_ARRAY_BUFFER, 0,
                      static_cast<GLsizeiptr>(count_ * sizeof(SdfInstance)),
                      instances_.data());
    gl::DrawArraysInstanced(GL_TRIANGLES, 0, 6, static_cast<GLsizei>(count_));
    gl::BindVertexArray(0);
    gl::BindBuffer(GL_ARRAY_BUFFER, 0);
    gl::Disable(GL_BLEND);

    count_ = 0;
}

void SdfUiRenderer::EndFrame(BitmapFont* flush_font) {
    Flush(flush_font);
}

} // namespace rl
