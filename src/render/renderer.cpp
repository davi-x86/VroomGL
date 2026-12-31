#include "render/renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace rl {

namespace {

constexpr const char* kWorldSimpleVertSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision highp float;
precision highp int;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_color;

uniform mat4 u_model;
uniform mat4 u_view_proj;

out highp vec3 v_world_pos;
out mediump vec3 v_world_normal;
out mediump vec3 v_color;

void main() {
    highp vec4 wp = u_model * vec4(a_pos, 1.0);
    v_world_pos = wp.xyz;
    v_world_normal = vec3(normalize(mat3(u_model) * a_normal));
    v_color = a_color;
    gl_Position = u_view_proj * wp;
}
)GLSL";

constexpr const char* kWorldCarVertSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision highp float;
precision highp int;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_color;
layout(location = 3) in vec2 a_uv;

uniform mat4 u_model;
uniform mat4 u_view_proj;

out highp vec3 v_world_pos;
out mediump vec3 v_world_normal;
out mediump vec3 v_color;
out highp vec2 v_uv;

void main() {
    highp vec4 wp = u_model * vec4(a_pos, 1.0);
    v_world_pos = wp.xyz;
    v_world_normal = vec3(normalize(mat3(u_model) * a_normal));
    v_color = a_color;
    v_uv = a_uv;
    gl_Position = u_view_proj * wp;
}
)GLSL";

constexpr const char* kWorldSimpleFragSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision mediump float;
precision highp int;

in highp vec3 v_world_pos;
in mediump vec3 v_world_normal;
in mediump vec3 v_color;

uniform highp vec3 u_cam_pos;
uniform mediump vec3 u_light_dir;
uniform mediump vec3 u_light_color;
uniform mediump vec3 u_ambient_low;
uniform mediump vec3 u_ambient_high;
uniform mediump vec3 u_tint;
uniform mediump vec3 u_emissive;
uniform mediump float u_alpha;

out mediump vec4 frag_color;

void main() {
    mediump vec3 N = normalize(v_world_normal);
    highp vec3 V_raw = u_cam_pos - v_world_pos;
    mediump vec3 V = vec3(normalize(V_raw));
    mediump vec3 L = u_light_dir;

    mediump vec3 base = v_color * u_tint;
    mediump float hemi = 0.5 + 0.5 * N.z;
    mediump vec3 ambient = mix(u_ambient_low, u_ambient_high, hemi);

    mediump float ndotl = max(dot(N, L), 0.0);
    mediump vec3 H = normalize(L + V);
    mediump float ndoth = max(dot(N, H), 0.0);
    mediump float s2 = ndoth * ndoth;
    mediump float s4 = s2 * s2;
    mediump float s8 = s4 * s4;
    mediump float s16 = s8 * s8;
    mediump float spec = (s16 * s16) * 0.35;

    mediump float fres = 1.0 - max(dot(N, V), 0.0);
    mediump float fresnel = fres * fres * fres;
    mediump vec3 rim = vec3(0.132) * fresnel;

    mediump vec3 lit = base * (ambient + u_light_color * ndotl) + vec3(spec) + rim + u_emissive;
    frag_color = vec4(lit, u_alpha);
}
)GLSL";

constexpr const char* kWorldCarFragSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision mediump float;
precision highp int;

in highp vec3 v_world_pos;
in mediump vec3 v_world_normal;
in mediump vec3 v_color;
in highp vec2 v_uv;

uniform highp vec3 u_cam_pos;
uniform mediump vec3 u_light_dir;
uniform mediump vec3 u_light_color;
uniform mediump vec3 u_ambient_low;
uniform mediump vec3 u_ambient_high;
uniform mediump vec3 u_tint;
uniform mediump vec3 u_emissive;
uniform sampler2D u_decal_tex;
uniform int u_has_decal;
uniform int u_decal_tint_mode;
uniform mediump vec3 u_accent_color;
uniform mediump vec3 u_finish_params; // x=spec_strength, y=shininess, z=rim_strength
uniform int u_is_pearlescent;

out mediump vec4 frag_color;

void main() {
    mediump vec3 N = normalize(v_world_normal);
    highp vec3 V_raw = u_cam_pos - v_world_pos;
    mediump vec3 V = vec3(normalize(V_raw));
    mediump vec3 L = u_light_dir;

    bool is_painted_panel = (v_uv.x >= 0.0) ||
                            (v_color.r > 0.97 && v_color.g > 0.97 && v_color.b > 0.97);
    mediump vec3 base = is_painted_panel ? (v_color * u_tint) : v_color;
    mediump vec3 auto_emissive = vec3(0.0);
    if (!is_painted_panel && max(v_color.r, max(v_color.g, v_color.b)) > 0.80) {
        auto_emissive = v_color * 0.55;
    }

    if (u_has_decal != 0 && v_uv.x >= 0.0 && v_uv.y >= 0.0) {
        mediump vec4 d = texture(u_decal_tex, v_uv);
        mediump vec3 decal_rgb = (u_decal_tint_mode != 0) ? (d.rgb * u_accent_color) : d.rgb;
        base = mix(base, decal_rgb, d.a);
    }

    mediump float hemi = 0.5 + 0.5 * N.z;
    mediump vec3 ambient = mix(u_ambient_low, u_ambient_high, hemi);

    mediump float ndotl = max(dot(N, L), 0.0);
    mediump vec3 H = normalize(L + V);
    mediump float spec_mult = is_painted_panel ? u_finish_params.x : 0.22;
    mediump float shininess = is_painted_panel ? max(u_finish_params.y, 1.0) : 24.0;
    mediump float ndoth = max(dot(N, H), 0.0);
    mediump float spec = (ndoth > 0.0) ? (pow(ndoth, shininess) * spec_mult) : 0.0;

    mediump float fres = 1.0 - max(dot(N, V), 0.0);
    mediump float fresnel = fres * fres * fres;
    mediump vec3 rim_col = (u_is_pearlescent != 0 && is_painted_panel) ? u_accent_color : vec3(0.60);
    mediump float rim_str = is_painted_panel ? u_finish_params.z : 0.14;
    mediump vec3 rim = rim_col * (fresnel * rim_str);

    mediump vec3 lit = base * (ambient + u_light_color * ndotl) + vec3(spec) + rim + u_emissive + auto_emissive;
    frag_color = vec4(lit, 1.0);
}
)GLSL";

constexpr const char* kWorldFloorFragSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision mediump float;
precision highp int;

in highp vec3 v_world_pos;
in mediump vec3 v_world_normal;
in mediump vec3 v_color;

uniform highp vec3 u_cam_pos;
uniform mediump vec3 u_light_dir;
uniform mediump vec3 u_light_color;
uniform mediump vec3 u_ambient_low;
uniform mediump vec3 u_ambient_high;
uniform mediump vec3 u_tint;
uniform mediump vec3 u_finish_params;

out mediump vec4 frag_color;

void main() {
    mediump vec3 N = normalize(v_world_normal);
    highp vec3 V_raw = u_cam_pos - v_world_pos;
    mediump vec3 V = vec3(normalize(V_raw));
    mediump vec3 L = u_light_dir;

    mediump vec3 base = v_color * u_tint;
    highp vec2 grid = abs(fract(v_world_pos.xy * (1.0 / 512.0)) - 0.5);
    mediump float line = smoothstep(0.47, 0.495, float(max(grid.x, grid.y)));
    highp vec2 micro = abs(fract(vec2(v_world_pos.x + v_world_pos.y, v_world_pos.x - v_world_pos.y) * (1.0 / 512.0)) - 0.5);
    mediump float diag = smoothstep(0.475, 0.498, float(max(micro.x, micro.y)));
    mediump float pat = clamp(line * 0.22 + diag * 0.10, 0.0, 0.28);
    mediump float is_line = smoothstep(0.55, 0.85, max(v_color.r, max(v_color.g, v_color.b)));
    base *= (1.0 + pat * (1.0 - is_line));

    mediump float hemi = 0.5 + 0.5 * N.z;
    mediump vec3 ambient = mix(u_ambient_low, u_ambient_high, hemi);

    mediump float ndotl = max(dot(N, L), 0.0);
    mediump vec3 H = normalize(L + V);
    mediump float ndoth = max(dot(N, H), 0.0);
    mediump float s2 = ndoth * ndoth;
    mediump float s4 = s2 * s2;
    mediump float s8 = s4 * s4;
    mediump float s16 = s8 * s8;
    mediump float spec = (s16 * s16) * u_finish_params.x;

    mediump float fres = 1.0 - max(dot(N, V), 0.0);
    mediump float fresnel = fres * fres * fres;
    mediump vec3 rim = vec3(0.60) * (fresnel * u_finish_params.z);

    mediump vec3 lit = base * (ambient + u_light_color * ndotl) + vec3(spec) + rim;
    frag_color = vec4(lit, 1.0);
}
)GLSL";

constexpr const char* kWorldGlassFragSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision mediump float;
precision highp int;

in highp vec3 v_world_pos;
in mediump vec3 v_world_normal;
in mediump vec3 v_color;

uniform highp vec3 u_cam_pos;
uniform mediump vec3 u_light_dir;
uniform mediump vec3 u_light_color;
uniform mediump vec3 u_ambient_low;
uniform mediump vec3 u_ambient_high;
uniform mediump vec3 u_emissive;
uniform mediump float u_alpha;
uniform mediump vec3 u_finish_params;

out mediump vec4 frag_color;

void main() {
    mediump vec3 N = normalize(v_world_normal);
    highp vec3 V_raw = u_cam_pos - v_world_pos;
    mediump vec3 V = vec3(normalize(V_raw));
    mediump vec3 L = u_light_dir;

    highp float z_f = abs(fract(v_world_pos.z * (1.0 / 256.0)) - 0.5);
    mediump float z_band = smoothstep(0.46, 0.50, float(z_f));
    highp float pv_f = abs(fract((v_world_pos.x + v_world_pos.y) * (1.0 / 512.0)) - 0.5);
    mediump float pane_v = smoothstep(0.475, 0.50, float(pv_f));
    mediump float frame = clamp(max(z_band * 0.72, pane_v * 0.65), 0.0, 1.0);
    mediump vec3 base = mix(vec3(0.76, 0.92, 0.98), vec3(0.95, 0.98, 1.00), frame);
    mediump vec3 auto_emissive = vec3(0.10, 0.22, 0.26) * frame;

    mediump float hemi = 0.5 + 0.5 * N.z;
    mediump vec3 ambient = mix(u_ambient_low, u_ambient_high, hemi);

    mediump float ndotl = max(dot(N, L), 0.0);
    mediump vec3 H = normalize(L + V);
    mediump float ndoth = max(dot(N, H), 0.0);
    mediump float s2 = ndoth * ndoth;
    mediump float s4 = s2 * s2;
    mediump float s8 = s4 * s4;
    mediump float s16 = s8 * s8;
    mediump float s32 = s16 * s16;
    mediump float spec = (s32 * s16) * u_finish_params.x;

    mediump float fres = 1.0 - max(dot(N, V), 0.0);
    mediump float fresnel = fres * fres * fres;
    mediump vec3 rim = vec3(0.60) * (fresnel * u_finish_params.z);

    mediump vec3 lit = base * (ambient + u_light_color * ndotl) + vec3(spec) + rim + u_emissive + auto_emissive;
    frag_color = vec4(lit, u_alpha);
}
)GLSL";

constexpr const char* kWorldArenaFragSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision mediump float;
precision highp int;

in highp vec3 v_world_pos;
in mediump vec3 v_world_normal;
in mediump vec3 v_color;

uniform highp vec3 u_cam_pos;
uniform mediump vec3 u_light_dir;
uniform mediump vec3 u_light_color;
uniform mediump vec3 u_ambient_low;
uniform mediump vec3 u_ambient_high;
uniform mediump vec3 u_tint;
uniform mediump vec3 u_emissive;
uniform mediump float u_alpha;
uniform mediump vec3 u_finish_params;
uniform int u_surface_mode; // 2=opaque arena_wall, 4=ceiling
uniform highp float u_time;

out mediump vec4 frag_color;

void main() {
    mediump vec3 N = normalize(v_world_normal);
    highp vec3 V_raw = u_cam_pos - v_world_pos;
    mediump vec3 V = vec3(normalize(V_raw));
    mediump vec3 L = u_light_dir;

    mediump vec3 base = v_color * u_tint;
    mediump vec3 auto_emissive = vec3(0.0);

    if (u_surface_mode == 2) {
        highp float z_f = abs(fract(v_world_pos.z * (1.0 / 256.0)) - 0.5);
        mediump float z_band = smoothstep(0.46, 0.50, float(z_f));
        highp float dw_f = abs(fract((v_world_pos.x + v_world_pos.y + v_world_pos.z) * (1.0 / 512.0)) - 0.5);
        mediump float diag_w = smoothstep(0.47, 0.50, float(dw_f));
        base *= (1.0 + z_band * 0.14 + diag_w * 0.10);
    } else if (u_surface_mode == 4) {
        highp float phase = u_time * 2.0 + v_world_pos.y * 0.002;
        mediump float wave = 0.88 + 0.12 * float(sin(phase));
        auto_emissive = u_emissive * (wave - 1.0);
    }

    mediump float hemi = 0.5 + 0.5 * N.z;
    mediump vec3 ambient = mix(u_ambient_low, u_ambient_high, hemi);

    mediump float ndotl = max(dot(N, L), 0.0);
    mediump vec3 H = normalize(L + V);
    mediump float ndoth = max(dot(N, H), 0.0);
    mediump float s2 = ndoth * ndoth;
    mediump float s4 = s2 * s2;
    mediump float s8 = s4 * s4;
    mediump float s16 = s8 * s8;
    mediump float spec = (s16 * s16) * u_finish_params.x;

    mediump float fres = 1.0 - max(dot(N, V), 0.0);
    mediump float fresnel = fres * fres * fres;
    mediump vec3 rim = vec3(0.60) * (fresnel * u_finish_params.z);

    mediump vec3 lit = base * (ambient + u_light_color * ndotl) + vec3(spec) + rim + u_emissive + auto_emissive;
    frag_color = vec4(lit, u_alpha);
}
)GLSL";

constexpr const char* kBoostInstancedVertSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision highp float;
precision highp int;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_color;
layout(location = 4) in vec3 a_inst_pos;
layout(location = 5) in vec3 a_inst_scale;
layout(location = 6) in vec3 a_inst_tint;
layout(location = 7) in vec3 a_inst_emissive;

uniform mat4 u_view_proj;

out highp vec3 v_world_pos;
out mediump vec3 v_world_normal;
out mediump vec3 v_color;
out mediump vec3 v_inst_tint;
out mediump vec3 v_inst_emissive;

void main() {
    highp vec3 wp = a_pos * a_inst_scale + a_inst_pos;
    v_world_pos = wp;
    v_world_normal = vec3(normalize(a_normal * a_inst_scale));
    v_color = a_color;
    v_inst_tint = a_inst_tint;
    v_inst_emissive = a_inst_emissive;
    gl_Position = u_view_proj * vec4(wp, 1.0);
}
)GLSL";

constexpr const char* kBoostInstancedFragSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision mediump float;
precision highp int;

in highp vec3 v_world_pos;
in mediump vec3 v_world_normal;
in mediump vec3 v_color;
in mediump vec3 v_inst_tint;
in mediump vec3 v_inst_emissive;

uniform highp vec3 u_cam_pos;
uniform mediump vec3 u_light_dir;
uniform mediump vec3 u_light_color;
uniform mediump vec3 u_ambient_low;
uniform mediump vec3 u_ambient_high;
uniform highp float u_time;
uniform int u_is_pad_base;

out mediump vec4 frag_color;

void main() {
    mediump vec3 N = normalize(v_world_normal);
    highp vec3 V_raw = u_cam_pos - v_world_pos;
    mediump vec3 V = vec3(normalize(V_raw));
    mediump vec3 L = u_light_dir;

    mediump vec3 base = v_color * v_inst_tint;
    mediump vec3 auto_emissive = vec3(0.0);
    if (u_is_pad_base != 0) {
        mediump float active_glow = step(0.01, dot(v_inst_emissive, vec3(1.0)));
        mediump float pulse = 0.72 + 0.28 * float(sin(u_time * 5.2));
        mediump float ring_mask = smoothstep(0.65, 0.95, max(v_color.r, max(v_color.g, v_color.b)));
        auto_emissive = v_inst_tint * (active_glow * ring_mask * pulse * 0.55);
    }

    mediump float hemi = 0.5 + 0.5 * N.z;
    mediump vec3 ambient = mix(u_ambient_low, u_ambient_high, hemi);

    mediump float ndotl = max(dot(N, L), 0.0);
    mediump vec3 H = normalize(L + V);
    mediump float ndoth = max(dot(N, H), 0.0);
    mediump float s2 = ndoth * ndoth;
    mediump float s4 = s2 * s2;
    mediump float s8 = s4 * s4;
    mediump float s16 = s8 * s8;
    mediump float spec = (s16 * s16) * 0.35;

    mediump float fres = 1.0 - max(dot(N, V), 0.0);
    mediump float fresnel = fres * fres * fres;
    mediump vec3 rim = vec3(0.132) * fresnel;

    mediump vec3 lit = base * (ambient + u_light_color * ndotl) + vec3(spec) + rim + v_inst_emissive + auto_emissive;
    frag_color = vec4(lit, 1.0);
}
)GLSL";

constexpr const char* kBlitVertSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision highp float;

layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;

out highp vec2 v_uv;

void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
)GLSL";

constexpr const char* kBlitFragSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision mediump float;

in highp vec2 v_uv;
uniform sampler2D u_tex;
out mediump vec4 frag_color;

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

template <typename PlaneT>
std::array<PlaneT, 6> ExtractFrustumPlanes(const Mat4& vp) noexcept {
    // Mat4 is column-major: m[col * 4 + row]. Row r is [m[r], m[4+r], m[8+r], m[12+r]].
    auto make_plane = [](float a, float b, float c, float d) noexcept -> PlaneT {
        const float len = std::sqrt(a * a + b * b + c * c);
        if (len > 1e-8f) {
            const float inv = 1.0f / len;
            return {a * inv, b * inv, c * inv, d * inv};
        }
        return {0.0f, 0.0f, 0.0f, 1.0f};
    };

    const auto& m = vp.m;
    return {{
        make_plane(m[3] + m[0], m[7] + m[4], m[11] + m[8],  m[15] + m[12]), // Left
        make_plane(m[3] - m[0], m[7] - m[4], m[11] - m[8],  m[15] - m[12]), // Right
        make_plane(m[3] + m[1], m[7] + m[5], m[11] + m[9],  m[15] + m[13]), // Bottom
        make_plane(m[3] - m[1], m[7] - m[5], m[11] - m[9],  m[15] - m[13]), // Top
        make_plane(m[3] + m[2], m[7] + m[6], m[11] + m[10], m[15] + m[14]), // Near
        make_plane(m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]), // Far
    }};
}

template <typename PlaneT>
bool IsSphereInFrustum(const std::array<PlaneT, 6>& planes, const Vec3& center, float radius) noexcept {
    for (const auto& p : planes) {
        if (p.a * center.x + p.b * center.y + p.c * center.z + p.d < -radius) {
            return false;
        }
    }
    return true;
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
    if (data.vertices.size() <= 65535u) {
        index_type = GL_UNSIGNED_SHORT;
        std::vector<uint16_t> short_indices(data.indices.size());
        for (size_t i = 0; i < data.indices.size(); ++i) {
            short_indices[i] = static_cast<uint16_t>(data.indices[i]);
        }
        gl::BufferData(GL_ELEMENT_ARRAY_BUFFER,
                       static_cast<GLsizeiptr>(short_indices.size() * sizeof(uint16_t)),
                       short_indices.data(), GL_STATIC_DRAW);
    } else {
        index_type = GL_UNSIGNED_INT;
        gl::BufferData(GL_ELEMENT_ARRAY_BUFFER,
                       static_cast<GLsizeiptr>(data.indices.size() * sizeof(uint32_t)),
                       data.indices.data(), GL_STATIC_DRAW);
    }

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
    index_type = GL_UNSIGNED_INT;
}

void Renderer::GpuMesh::Draw(GLenum mode) const noexcept {
    if (vao == 0 || index_count == 0) {
        return;
    }
    gl::BindVertexArray(vao);
    gl::DrawElements(mode, index_count, index_type, nullptr);
}

void Renderer::GpuMesh::DrawInstanced(GLsizei instance_count, GLenum mode) const noexcept {
    if (vao == 0 || index_count == 0 || instance_count <= 0) {
        return;
    }
    gl::BindVertexArray(vao);
    gl::DrawElementsInstanced(mode, index_count, index_type, nullptr, instance_count);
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
    if (!world_simple_shader_.CompileFromSource(kWorldSimpleVertSrc, kWorldSimpleFragSrc, &err)) {
        std::fprintf(stderr, "[Renderer] World simple shader failed: %s\n", err.c_str());
        return false;
    }
    if (!world_car_shader_.CompileFromSource(kWorldCarVertSrc, kWorldCarFragSrc, &err)) {
        std::fprintf(stderr, "[Renderer] World car shader failed: %s\n", err.c_str());
        return false;
    }
    if (!world_floor_shader_.CompileFromSource(kWorldSimpleVertSrc, kWorldFloorFragSrc, &err)) {
        std::fprintf(stderr, "[Renderer] World floor shader failed: %s\n", err.c_str());
        return false;
    }
    if (!world_glass_shader_.CompileFromSource(kWorldSimpleVertSrc, kWorldGlassFragSrc, &err)) {
        std::fprintf(stderr, "[Renderer] World glass shader failed: %s\n", err.c_str());
        return false;
    }
    if (!world_arena_shader_.CompileFromSource(kWorldSimpleVertSrc, kWorldArenaFragSrc, &err)) {
        std::fprintf(stderr, "[Renderer] World arena shader failed: %s\n", err.c_str());
        return false;
    }
    if (!boost_instanced_shader_.CompileFromSource(kBoostInstancedVertSrc, kBoostInstancedFragSrc, &err)) {
        std::fprintf(stderr, "[Renderer] Boost instanced shader failed: %s\n", err.c_str());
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

    // Attach per-instance VBOs for boost pad bases and orbs
    auto setup_boost_inst_vbo = [](GLuint& vbo, GLuint vao) {
        gl::GenBuffers(1, &vbo);
        gl::BindBuffer(GL_ARRAY_BUFFER, vbo);
        gl::BufferData(GL_ARRAY_BUFFER,
                       static_cast<GLsizeiptr>(cfg::NUM_BOOST_PADS * sizeof(BoostInstance)),
                       nullptr, GL_DYNAMIC_DRAW);
        gl::BindVertexArray(vao);
        const GLsizei stride = static_cast<GLsizei>(sizeof(BoostInstance));
        gl::EnableVertexAttribArray(4);
        gl::VertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, stride,
                                reinterpret_cast<const void*>(offsetof(BoostInstance, pos)));
        gl::VertexAttribDivisor(4, 1);
        gl::EnableVertexAttribArray(5);
        gl::VertexAttribPointer(5, 3, GL_FLOAT, GL_FALSE, stride,
                                reinterpret_cast<const void*>(offsetof(BoostInstance, scale)));
        gl::VertexAttribDivisor(5, 1);
        gl::EnableVertexAttribArray(6);
        gl::VertexAttribPointer(6, 3, GL_FLOAT, GL_FALSE, stride,
                                reinterpret_cast<const void*>(offsetof(BoostInstance, tint)));
        gl::VertexAttribDivisor(6, 1);
        gl::EnableVertexAttribArray(7);
        gl::VertexAttribPointer(7, 3, GL_FLOAT, GL_FALSE, stride,
                                reinterpret_cast<const void*>(offsetof(BoostInstance, emissive)));
        gl::VertexAttribDivisor(7, 1);
        gl::BindVertexArray(0);
        gl::BindBuffer(GL_ARRAY_BUFFER, 0);
    };
    setup_boost_inst_vbo(boost_base_inst_vbo_, boost_base_.vao);
    setup_boost_inst_vbo(boost_orb_inst_vbo_, unit_sphere_.vao);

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
    gl::BindBuffer(GL_ARRAY_BUFFER, 0);

    if (!particles_.InitializeGL()) {
        return false;
    }

    Resize(window_w, window_h, resolution_scale);
    ready_ = (res_scale_ >= 0.999f) || (fbo_ != 0);
    return ready_;
}

void Renderer::Shutdown() noexcept {
    decals_.ShutdownGL();
    particles_.ShutdownGL();
    DestroyFBO();

    if (gl::IsLoaded()) {
        if (boost_orb_inst_vbo_ != 0) gl::DeleteBuffers(1, &boost_orb_inst_vbo_);
        if (boost_base_inst_vbo_ != 0) gl::DeleteBuffers(1, &boost_base_inst_vbo_);
        if (quad_vbo_ != 0) gl::DeleteBuffers(1, &quad_vbo_);
        if (quad_vao_ != 0) gl::DeleteVertexArrays(1, &quad_vao_);
    }
    boost_orb_inst_vbo_ = 0;
    boost_base_inst_vbo_ = 0;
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

    world_simple_shader_.Destroy();
    world_car_shader_.Destroy();
    world_floor_shader_.Destroy();
    world_glass_shader_.Destroy();
    world_arena_shader_.Destroy();
    boost_instanced_shader_.Destroy();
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

    if (res_scale_ >= 0.999f) {
        DestroyFBO();
        fbo_w_ = win_w_;
        fbo_h_ = win_h_;
    } else {
        int target_w = std::max(1, static_cast<int>(std::round(static_cast<float>(win_w_) * res_scale_)));
        int target_h = std::max(1, static_cast<int>(std::round(static_cast<float>(win_h_) * res_scale_)));
        if (fbo_ == 0 || target_w != fbo_w_ || target_h != fbo_h_) {
            CreateFBO(target_w, target_h);
        }
    }
}

void Renderer::UseShader(const Shader& s) noexcept {
    const GLuint pid = s.ProgramId();
    if (pid != 0 && active_shader_ != pid) {
        s.Use();
        active_shader_ = pid;
        ++current_telemetry_.shader_switches;
    }
}

void Renderer::UploadPassUniforms(const Shader& s,
                                  const Mat4& view_proj,
                                  const Vec3& cam_pos,
                                  const Vec3& light_dir_norm,
                                  const Vec3& light_color,
                                  const Vec3& ambient_low,
                                  const Vec3& ambient_high) const noexcept {
    s.SetMat4("u_view_proj", view_proj.Data());
    s.SetVec3("u_cam_pos", cam_pos);
    s.SetVec3("u_light_dir", light_dir_norm);
    s.SetVec3("u_light_color", light_color);
    s.SetVec3("u_ambient_low", ambient_low);
    s.SetVec3("u_ambient_high", ambient_high);
}

void Renderer::DrawSimpleMesh(const GpuMesh& mesh, const Mat4& model,
                              const Vec3& tint, const Vec3& emissive,
                              float alpha, GLenum mode) {
    world_simple_shader_.SetMat4("u_model", model.Data());
    world_simple_shader_.SetVec3("u_tint", tint);
    world_simple_shader_.SetVec3("u_emissive", emissive);
    world_simple_shader_.SetFloat("u_alpha", alpha);
    mesh.Draw(mode);
    ++current_telemetry_.draw_calls;
}

void Renderer::DrawCarMesh(const GpuMesh& mesh, const Mat4& model,
                           const Vec3& tint, const Vec3& emissive,
                           GLuint decal_tex, bool decal_tint_accent,
                           const Vec3& accent_color, const Vec3& finish_params,
                           bool is_pearlescent, GLuint& bound_decal_tex) {
    world_car_shader_.SetMat4("u_model", model.Data());
    world_car_shader_.SetVec3("u_tint", tint);
    world_car_shader_.SetVec3("u_emissive", emissive);
    world_car_shader_.SetVec3("u_accent_color", accent_color);
    world_car_shader_.SetVec3("u_finish_params", finish_params);
    world_car_shader_.SetInt("u_is_pearlescent", is_pearlescent ? 1 : 0);

    if (decal_tex != 0) {
        if (bound_decal_tex != decal_tex) {
            gl::ActiveTexture(GL_TEXTURE0);
            gl::BindTexture(GL_TEXTURE_2D, decal_tex);
            bound_decal_tex = decal_tex;
        }
        world_car_shader_.SetInt("u_has_decal", 1);
        world_car_shader_.SetInt("u_decal_tint_mode", decal_tint_accent ? 1 : 0);
    } else {
        world_car_shader_.SetInt("u_has_decal", 0);
        world_car_shader_.SetInt("u_decal_tint_mode", 0);
    }

    mesh.Draw(GL_TRIANGLES);
    ++current_telemetry_.draw_calls;
}

void Renderer::DrawArenaMesh(const GpuMesh& mesh, const Mat4& model,
                             const Vec3& tint, const Vec3& emissive,
                             float alpha, GLenum mode,
                             const Vec3& finish_params, int surface_mode) {
    world_arena_shader_.SetMat4("u_model", model.Data());
    world_arena_shader_.SetVec3("u_tint", tint);
    world_arena_shader_.SetVec3("u_emissive", emissive);
    world_arena_shader_.SetFloat("u_alpha", alpha);
    world_arena_shader_.SetVec3("u_finish_params", finish_params);
    world_arena_shader_.SetInt("u_surface_mode", surface_mode);
    mesh.Draw(mode);
    ++current_telemetry_.draw_calls;
}

void Renderer::DrawBallIndicators(const BallState& ball, const HeatseekerState& hs,
                                  const std::array<FrustumPlane, 6>& frustum) {
    const float ball_r = ball.is_beach_ball ? (cfg::BALL_RADIUS * 1.35f) : cfg::BALL_RADIUS;
    const Vec3 base_col = hs.active
                              ? Vec3::Lerp(Vec3{0.35f, 0.90f, 1.0f}, Vec3{1.0f, 0.25f, 0.72f}, hs.intensity)
                              : (ball.is_beach_ball ? Vec3{1.00f, 0.86f, 0.24f} : Vec3{0.86f, 0.94f, 1.0f});

    // 1. Floor projection circles (Z = 2.5 uu), culled independently by projected world position
    {
        const float height_frac = std::clamp(ball.pos.z / 1600.0f, 0.0f, 1.0f);
        const float outer_scale = ball_r * (1.05f + 0.25f * height_frac);
        const Vec3 outer_pos{ball.pos.x, ball.pos.y, 2.5f};
        if (IsSphereInFrustum(frustum, outer_pos, std::max(160.0f, outer_scale + 4.0f))) {
            const Mat4 m = Mat4::FromTranslationScale(outer_pos, {outer_scale, outer_scale, 1.0f});
            DrawSimpleMesh(indicator_ring_, m, base_col, base_col * 0.45f, 0.85f);
        }

        const float inner_scale = ball_r * std::max(0.18f, 0.85f * (1.0f - height_frac));
        const Vec3 inner_pos{ball.pos.x, ball.pos.y, 2.8f};
        if (IsSphereInFrustum(frustum, inner_pos, std::max(160.0f, inner_scale + 4.0f))) {
            const Mat4 m_in = Mat4::FromTranslationScale(inner_pos, {inner_scale, inner_scale, 1.0f});
            DrawSimpleMesh(indicator_ring_, m_in, base_col, base_col * 0.55f, 0.65f);
        }
    }

    // 2. Nearest wall / ceiling indicator when ball is near a boundary
    const float dx_wall = cfg::ARENA_EXTENT_X - std::fabs(ball.pos.x);
    const float dy_wall = cfg::ARENA_EXTENT_Y - std::fabs(ball.pos.y);
    const float dz_ceil = cfg::ARENA_HEIGHT_Z - ball.pos.z;
    const float min_d = std::min({dx_wall, dy_wall, dz_ceil});

    if (min_d < 1200.0f) {
        const float fade = std::clamp(1.0f - min_d / 1200.0f, 0.15f, 0.85f);
        const float r = ball_r * 0.92f;
        Vec3 proj_pos{};
        Quat proj_orient = Quat::Identity();
        if (dz_ceil <= dx_wall && dz_ceil <= dy_wall) {
            proj_pos = {ball.pos.x, ball.pos.y, cfg::ARENA_HEIGHT_Z - 4.0f};
            proj_orient = Quat::FromAxisAngle(Vec3::UnitX(), 3.14159265f);
        } else if (dx_wall <= dy_wall) {
            const float sign_x = (ball.pos.x >= 0.0f) ? 1.0f : -1.0f;
            proj_pos = {sign_x * (cfg::ARENA_EXTENT_X - 4.0f), ball.pos.y, ball.pos.z};
            proj_orient = Quat::FromAxisAngle(Vec3::UnitY(), sign_x * 1.5707963f);
        } else {
            const float sign_y = (ball.pos.y >= 0.0f) ? 1.0f : -1.0f;
            proj_pos = {ball.pos.x, sign_y * (cfg::ARENA_EXTENT_Y - 4.0f), ball.pos.z};
            proj_orient = Quat::FromAxisAngle(Vec3::UnitX(), -sign_y * 1.5707963f);
        }
        if (IsSphereInFrustum(frustum, proj_pos, 160.0f)) {
            const Mat4 m = Mat4::FromTransform(proj_pos, proj_orient, {r, r, 1.0f});
            DrawSimpleMesh(indicator_ring_, m, base_col, base_col * 0.35f, fade * 0.7f);
        }
    }
}

void Renderer::RenderScene(const PhysicsSnapshot& snap,
                           const MatchState& match,
                           const Camera& cam,
                           float time_sec,
                           const std::array<BoostPadState, cfg::NUM_BOOST_PADS>* boost_pads) {
    const bool direct = (res_scale_ >= 0.999f);
    if (!ready_ || (!direct && fbo_ == 0)) {
        return;
    }

    current_telemetry_ = FrameTelemetry{};
    active_shader_ = 0;

    const float aspect = static_cast<float>(win_w_) / static_cast<float>(std::max(1, win_h_));

    if (direct) {
        gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
        gl::Disable(GL_SCISSOR_TEST);
        gl::Viewport(0, 0, win_w_, win_h_);
        DrawScenePass(snap, match, cam, time_sec, aspect, boost_pads);
        gl::Disable(GL_DEPTH_TEST);
        gl::Disable(GL_CULL_FACE);
        gl::Disable(GL_SCISSOR_TEST);
        gl::Viewport(0, 0, win_w_, win_h_);
    } else {
        gl::BindFramebuffer(GL_FRAMEBUFFER, fbo_);
        gl::Disable(GL_SCISSOR_TEST);
        gl::Viewport(0, 0, fbo_w_, fbo_h_);
        DrawScenePass(snap, match, cam, time_sec, aspect, boost_pads);
#if defined(__ANDROID__)
        {
            const GLenum att = GL_DEPTH_ATTACHMENT;
            ::glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &att);
        }
#endif
        BlitFboToScreen();
    }

    current_telemetry_.active_particles = static_cast<uint32_t>(particles_.ActiveCount());
    last_telemetry_ = current_telemetry_;
}

void Renderer::BeginMultiView() {
    const bool direct = (res_scale_ >= 0.999f);
    if (!ready_ || (!direct && fbo_ == 0)) {
        return;
    }
    current_telemetry_ = FrameTelemetry{};
    active_shader_ = 0;

    if (direct) {
        gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
        gl::Disable(GL_SCISSOR_TEST);
        gl::Viewport(0, 0, win_w_, win_h_);
    } else {
        gl::BindFramebuffer(GL_FRAMEBUFFER, fbo_);
        gl::Disable(GL_SCISSOR_TEST);
        gl::Viewport(0, 0, fbo_w_, fbo_h_);
    }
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
    const bool direct = (res_scale_ >= 0.999f);
    if (!ready_ || (!direct && fbo_ == 0) || vp.w <= 0 || vp.h <= 0) {
        return;
    }

    if (direct) {
        const int gl_x = std::clamp(vp.x, 0, std::max(0, win_w_ - 1));
        const int gl_y = std::clamp(win_h_ - (vp.y + vp.h), 0, std::max(0, win_h_ - 1));
        const int gl_w = std::clamp(vp.w, 1, std::max(1, win_w_ - gl_x));
        const int gl_h = std::clamp(vp.h, 1, std::max(1, win_h_ - gl_y));

        gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
        gl::Enable(GL_SCISSOR_TEST);
        gl::Scissor(gl_x, gl_y, gl_w, gl_h);
        gl::Viewport(gl_x, gl_y, gl_w, gl_h);
    } else {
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
    }

    const float aspect = static_cast<float>(vp.w) / static_cast<float>(std::max(1, vp.h));
    DrawScenePass(snap, match, cam, time_sec, aspect, boost_pads);
}

void Renderer::EndMultiView() {
    const bool direct = (res_scale_ >= 0.999f);
    if (!ready_ || (!direct && fbo_ == 0)) {
        return;
    }

    if (direct) {
        gl::Disable(GL_DEPTH_TEST);
        gl::Disable(GL_CULL_FACE);
        gl::Disable(GL_SCISSOR_TEST);
        gl::Viewport(0, 0, win_w_, win_h_);
    } else {
        gl::Disable(GL_SCISSOR_TEST);
#if defined(__ANDROID__)
        {
            const GLenum att = GL_DEPTH_ATTACHMENT;
            ::glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &att);
        }
#endif
        BlitFboToScreen();
    }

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

    const Vec3 light_dir_norm = Vec3{0.45f, -0.35f, 0.82f}.Normalized();
    const Vec3 light_color{0.96f, 0.97f, 1.00f};
    const Vec3 ambient_low = is_blue ? Vec3{0.10f, 0.16f, 0.26f} : Vec3{0.24f, 0.14f, 0.10f};
    const Vec3 ambient_high{0.42f, 0.48f, 0.56f};

    active_shader_ = 0;
    UseShader(world_simple_shader_);
    UploadPassUniforms(world_simple_shader_, view_proj, cam_pos, light_dir_norm,
                       light_color, ambient_low, ambient_high);

    // 1. Sleek glowing showroom pedestal ring under the car
    const Mat4 ring_model = Mat4::FromTranslationScale(Vec3{0.0f, 0.0f, 1.0f}, Vec3{82.0f, 82.0f, 1.0f});
    DrawSimpleMesh(indicator_ring_, ring_model, team_col * 0.85f, team_col * 0.25f, 1.0f);

    // 2. All 4 styled 3D wheels (including Octane staggered rear tires)
    const size_t body_idx = static_cast<size_t>(loadout.body) % cosmetics::NUM_CAR_BODIES;
    const size_t wheel_idx = static_cast<size_t>(loadout.wheels) % cosmetics::NUM_WHEEL_STYLES;
    const size_t topper_idx = static_cast<size_t>(loadout.topper) % cosmetics::NUM_TOPPER_STYLES;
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
        DrawSimpleMesh(wheels_[wheel_idx], wheel_model, wheel_tint, wheel_emissive, 1.0f);
    }

    // 3. Roof topper if equipped
    const Quat car_orient = Quat::Identity();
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
        DrawSimpleMesh(toppers_[topper_idx], topper_model, t_tint, t_emissive, 1.0f);
    }

    // 4. Subtle boost exhaust accent behind the car reflecting chosen BoostStyle
    const float flame_pulse = 0.90f + 0.10f * std::sin(time_sec * 14.0f + phase_offset);
    const Mat4 flame_outer = Mat4::FromTranslationScale(
        car_pos + Vec3{-60.0f, 0.0f, 14.0f},
        Vec3{14.0f * flame_pulse, 5.2f, 5.2f});
    const Mat4 flame_core = Mat4::FromTranslationScale(
        car_pos + Vec3{-55.0f, 0.0f, 14.0f},
        Vec3{7.5f * flame_pulse, 2.8f, 2.8f});
    DrawSimpleMesh(unit_sphere_, flame_outer, boost_col, boost_col * 0.55f, 1.0f);
    DrawSimpleMesh(unit_sphere_, flame_core, Vec3{0.92f, 0.96f, 1.0f}, boost_col * 0.45f, 1.0f);

    // 5. Real 3D car body mesh with live decal, paint finish, primary & accent colors
    UseShader(world_car_shader_);
    UploadPassUniforms(world_car_shader_, view_proj, cam_pos, light_dir_norm,
                       light_color, ambient_low, ambient_high);
    world_car_shader_.SetInt("u_decal_tex", 0);
    const DecalEntry& decal = decals_.Get(loadout.decal_index);
    const Mat4 car_model = Mat4::FromTransform(car_pos, car_orient);
    GLuint bound_decal = 0;
    DrawCarMesh(car_bodies_[body_idx], car_model, team_col, Vec3::Zero(),
                decal.tex_id, decal.tint_with_accent, accent_col, finish_params,
                is_pearlescent, bound_decal);

    gl::BindVertexArray(0);
    gl::BindTexture(GL_TEXTURE_2D, 0);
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
    const float dt = (last_time_sec_ > 0.0f) ? std::clamp(time_sec - last_time_sec_, 0.0f, 0.05f) : (1.0f / 60.0f);
    last_time_sec_ = time_sec;

    const Mat4 view = cam.ViewMatrix();
    const Mat4 proj = cam.ProjectionMatrix(aspect);
    const Mat4 view_proj = proj * view;
    const auto frustum = ExtractFrustumPlanes<FrustumPlane>(view_proj);
    const Vec3 cam_pos = cam.Position();

    gl::Enable(GL_DEPTH_TEST);
    gl::DepthFunc(GL_LESS);
    gl::DepthMask(GL_TRUE);
    gl::Enable(GL_CULL_FACE);
    gl::CullFace(GL_BACK);
    gl::FrontFace(GL_CCW);
    gl::Disable(GL_BLEND);

    // Dynamic per-arena sky & lighting palette
    const cosmetics::ArenaPalette pal = cosmetics::GetArenaPalette(arena_theme_);
    const Vec3 light_dir_norm = pal.light_dir.NormalizedSafe(Vec3{0.0f, 0.0f, 1.0f});
    gl::ClearColor(pal.sky_color.x, pal.sky_color.y, pal.sky_color.z, 1.0f);
    gl::Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // 1. Arena Floor (zero-branch world_floor_shader_) & Opaque Walls (world_arena_shader_)
    const Mat4 identity = Mat4::Identity();
    const bool glass_walls = (arena_theme_ == ArenaTheme::FuturaGarden);
    const size_t theme_idx = static_cast<size_t>(arena_theme_) % cosmetics::NUM_ARENA_THEMES;

    UseShader(world_floor_shader_);
    UploadPassUniforms(world_floor_shader_, view_proj, cam_pos, light_dir_norm,
                       pal.light_color, pal.ambient_low, pal.ambient_high);
    world_floor_shader_.SetMat4("u_model", identity.Data());
    world_floor_shader_.SetVec3("u_tint", pal.floor_tint);
    world_floor_shader_.SetVec3("u_finish_params", {0.35f, 32.0f, 0.22f});
    arena_floor_.Draw(GL_TRIANGLES);
    ++current_telemetry_.draw_calls;

    if (!glass_walls) {
        UseShader(world_arena_shader_);
        UploadPassUniforms(world_arena_shader_, view_proj, cam_pos, light_dir_norm,
                           pal.light_color, pal.ambient_low, pal.ambient_high);
        world_arena_shader_.SetFloat("u_time", time_sec);
        DrawArenaMesh(arena_walls_, identity, pal.wall_tint, pal.wall_emissive, 1.0f,
                      GL_TRIANGLES, {0.35f, 32.0f, 0.22f}, 2);
    }

    // 2. Car visibility & animation update
    const bool apply_tilt = (match.phase != MatchPhase::MainMenu &&
                             match.phase != MatchPhase::MatchOver &&
                             match.phase != MatchPhase::ReplayPlayback);
    const float steer_alpha = (dt > 0.0f) ? (1.0f - std::exp(-16.0f * dt)) : 1.0f;

    std::array<bool, cfg::MAX_CARS> car_visible{};
    std::array<bool, cfg::MAX_CARS> car_magnetizer{};
    std::array<Quat, cfg::MAX_CARS> car_body_orient{};
    bool any_car_visible = false;

    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        const CarState& car = snap.cars[i];
        if (car.is_demolished) {
            continue;
        }

        const Mat3 basis = car.orient.ToMat3();
        const float fwd_speed = car.vel.Dot(basis.Forward());
        wheel_spin_angles_[i] += (fwd_speed / 12.5f) * dt;
        const float yaw_rate = car.on_ground ? car.ang_vel.Dot(basis.Up()) : 0.0f;
        const float target_steer = std::clamp(yaw_rate * 0.16f, -0.45f, 0.45f);
        wheel_steer_angles_[i] += (target_steer - wheel_steer_angles_[i]) * steer_alpha;

        const bool has_mag = (match.phase == MatchPhase::ActivePlay &&
                              match.rumble.slots[i].item_active &&
                              (match.rumble.slots[i].held_item == RumbleItem::Magnetizer ||
                               match.rumble.slots[i].target_car_id == -2));
        car_magnetizer[i] = has_mag;

        const float cull_radius = has_mag ? 160.0f : 110.0f;
        if (!IsSphereInFrustum(frustum, car.pos, cull_radius)) {
            continue;
        }
        car_visible[i] = true;
        any_car_visible = true;

        Quat body_orient = car.orient;
        if (apply_tilt) {
            const float pitch_rad = std::clamp(car_visual_tilts_[i].x, -0.25f, 0.25f);
            const float roll_rad = std::clamp(car_visual_tilts_[i].y, -0.25f, 0.25f);
            if (std::fabs(pitch_rad) > 1e-5f || std::fabs(roll_rad) > 1e-5f) {
                body_orient = car.orient * Quat::FromEuler(pitch_rad, 0.0f, roll_rad);
            }
        }
        car_body_orient[i] = body_orient;
    }

    // 3. Car Bodies (world_car_shader_)
    if (any_car_visible) {
        UseShader(world_car_shader_);
        UploadPassUniforms(world_car_shader_, view_proj, cam_pos, light_dir_norm,
                           pal.light_color, pal.ambient_low, pal.ambient_high);
        world_car_shader_.SetInt("u_decal_tex", 0);
        GLuint bound_decal = 0;

        for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
            if (!car_visible[i]) {
                continue;
            }
            const CarState& car = snap.cars[i];
            const CarLoadout& lo = match.car_loadouts[i];
            const size_t body_idx = static_cast<size_t>(lo.body) % cosmetics::NUM_CAR_BODIES;

            Vec3 team_col = cosmetics::PrimaryColor(lo, car.team);
            const Vec3 accent_col = cosmetics::AccentColor(lo);
            const Vec3 finish_params = cosmetics::FinishShaderParams(lo.finish);
            const bool is_pearlescent = (lo.finish == PaintFinish::Pearlescent);
            Vec3 emissive{0.0f, 0.0f, 0.0f};

            if (car.power_hitter_active) {
                const float pulse = 0.5f + 0.5f * std::sin(time_sec * 16.0f);
                team_col = Vec3::Lerp(team_col, Vec3{0.35f, 1.0f, 0.92f}, 0.55f);
                emissive = Vec3{0.12f, 0.45f, 0.42f} * (0.6f + 0.4f * pulse);
            } else if (car.disruptor_active) {
                const float pulse = 0.5f + 0.5f * std::sin(time_sec * 20.0f);
                team_col = Vec3::Lerp(team_col, Vec3{0.96f, 0.18f, 0.92f}, 0.65f);
                emissive = Vec3{0.45f, 0.05f, 0.42f} * (0.6f + 0.4f * pulse);
            }

            const DecalEntry& decal = decals_.Get(lo.decal_index);
            const Mat4 car_model = Mat4::FromTransform(car.pos, car_body_orient[i]);
            DrawCarMesh(car_bodies_[body_idx], car_model, team_col, emissive,
                        decal.tex_id, decal.tint_with_accent, accent_col, finish_params,
                        is_pearlescent, bound_decal);
        }
    }

    // 4. Simple Opaque Meshes (world_simple_shader_): Wheels, Toppers, Spikes, Magnetizer Aura, Ball, Backdrop
    UseShader(world_simple_shader_);
    UploadPassUniforms(world_simple_shader_, view_proj, cam_pos, light_dir_norm,
                       pal.light_color, pal.ambient_low, pal.ambient_high);

    static constexpr std::array<Vec3, 4> kWheelOffsets = {{
        { 38.0f,  30.5f, 10.5f},
        { 38.0f, -30.5f, 10.5f},
        {-34.0f,  30.5f, 10.5f},
        {-34.0f, -30.5f, 10.5f}
    }};

    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        if (!car_visible[i]) {
            continue;
        }
        const CarState& car = snap.cars[i];
        const CarLoadout& lo = match.car_loadouts[i];
        const size_t wheel_idx = static_cast<size_t>(lo.wheels) % cosmetics::NUM_WHEEL_STYLES;
        const size_t topper_idx = static_cast<size_t>(lo.topper) % cosmetics::NUM_TOPPER_STYLES;
        const Vec3 accent_col = cosmetics::AccentColor(lo);
        const bool is_octane = (lo.body == CarBodyId::Octane);

        const Quat spin_q = Quat::FromAxisAngle(Vec3::UnitY(), wheel_spin_angles_[i]);
        const Quat steer_q = Quat::FromAxisAngle(Vec3::UnitZ(), wheel_steer_angles_[i]);
        const Vec3 wheel_tint = (lo.wheels == WheelStyle::NeonRing) ? accent_col : Vec3{1.0f, 1.0f, 1.0f};
        const Vec3 wheel_emissive = (lo.wheels == WheelStyle::NeonRing) ? (accent_col * 0.45f) : Vec3{0.0f, 0.0f, 0.0f};
        for (size_t w = 0; w < 4; ++w) {
            Vec3 local_off = kWheelOffsets[w];
            Vec3 wheel_scale{1.0f, 1.0f, 1.0f};
            if (is_octane && w >= 2) {
                wheel_scale = {1.16f, 1.18f, 1.16f};
                local_off.z += 2.0f;
                local_off.y = (local_off.y > 0.0f) ? 31.8f : -31.8f;
            }
            const Vec3 world_wheel_pos = car.pos + car.orient.RotateVec(local_off);
            const Quat wheel_orient = (w < 2) ? (car.orient * steer_q * spin_q) : (car.orient * spin_q);
            const Mat4 wheel_model = Mat4::FromTransform(world_wheel_pos, wheel_orient, wheel_scale);
            DrawSimpleMesh(wheels_[wheel_idx], wheel_model, wheel_tint, wheel_emissive, 1.0f);
        }

        if (lo.topper != TopperStyle::None && topper_idx < toppers_.size()) {
            const Vec3 mount_local = mesh_gen::TopperMountPos(lo.body);
            const Vec3 mount_world = car.pos + car_body_orient[i].RotateVec(mount_local);
            const Mat4 topper_model = Mat4::FromTransform(mount_world, car_body_orient[i]);
            const bool tinted_topper = (lo.topper == TopperStyle::Halo ||
                                        lo.topper == TopperStyle::TopHat ||
                                        lo.topper == TopperStyle::Mohawk);
            const Vec3 t_tint = tinted_topper ? accent_col : Vec3{1.0f, 1.0f, 1.0f};
            const Vec3 t_emissive = (lo.topper == TopperStyle::Halo)
                                        ? (accent_col * 0.72f)
                                        : ((lo.topper == TopperStyle::Crown) ? Vec3{0.25f, 0.18f, 0.02f}
                                                                             : Vec3{0.0f, 0.0f, 0.0f});
            DrawSimpleMesh(toppers_[topper_idx], topper_model, t_tint, t_emissive, 1.0f);
        }

        // Rumble Spikes attachment (metallic grey/silver)
        if (car.has_spikes) {
            const Mat4 car_model = Mat4::FromTransform(car.pos, car_body_orient[i]);
            DrawSimpleMesh(spikes_, car_model, {0.92f, 0.95f, 1.0f}, {0.22f, 0.25f, 0.30f}, 1.0f);
        }

        // Power Hitter (pink/magenta energy aura + emissive ring)
        if (car.power_hitter_active) {
            const float pulse = 1.0f + 0.14f * std::sin(time_sec * 16.0f);
            Mat4 aura = Mat4::FromTranslationScale(car.pos + Vec3{0, 0, 14}, {118.0f * pulse, 118.0f * pulse, 1.0f});
            DrawSimpleMesh(indicator_ring_, aura, {1.00f, 0.24f, 0.78f}, {0.92f, 0.16f, 0.68f}, 1.0f);
        }

        // Disruptor (orange/red forced-boost warning rings)
        if (car.disruptor_active) {
            const float pulse = 1.0f + 0.18f * std::sin(time_sec * 22.0f);
            Mat4 aura = Mat4::FromTranslationScale(car.pos + Vec3{0, 0, 18}, {110.0f * pulse, 110.0f * pulse, 1.0f});
            DrawSimpleMesh(indicator_ring_, aura, {1.00f, 0.28f, 0.08f}, {0.95f, 0.22f, 0.05f}, 1.0f);
        }
    }

    // 3b. Rumble 3D Power-Up Tools, Cables, Ice Cage & Burst VFX
    DrawRumbleEffects(snap, match, view_proj, time_sec);

    // 4. Ball (hidden after goal explosion during GoalScored celebration and post-explosion Replay frames)
    const bool hide_exploded_ball =
        (match.phase == MatchPhase::GoalScored) ||
        (match.phase == MatchPhase::ReplayPlayback && snap.ball.is_exploded);
    if (!hide_exploded_ball && IsSphereInFrustum(frustum, snap.ball.pos, 135.0f)) {
        Vec3 ball_tint{1.0f, 1.0f, 1.0f};
        Vec3 ball_emissive{0.05f, 0.05f, 0.06f};

        if (snap.ball.is_frozen) {
            ball_tint = Vec3{0.58f, 0.90f, 1.0f};
            ball_emissive = Vec3{0.22f, 0.52f, 0.68f};
        } else if (snap.heatseeker.active) {
            const Vec3 cool_col = (snap.heatseeker.target_team == Team::Orange)
                                      ? Vec3{0.35f, 0.88f, 1.0f}
                                      : Vec3{1.0f, 0.55f, 0.18f};
            const Vec3 hot_col{1.0f, 0.20f, 0.72f};
            const float k = std::clamp(snap.heatseeker.intensity, 0.0f, 1.0f);
            ball_tint = Vec3::Lerp(cool_col, hot_col, k);
            ball_emissive = Vec3::Lerp(cool_col * 0.25f, Vec3{0.95f, 0.25f, 0.70f}, k);
        }

        const Mat4 ball_model = Mat4::FromTransform(snap.ball.pos, snap.ball.orient);
        if (snap.ball.is_beach_ball) {
            DrawSimpleMesh(beach_ball_, ball_model, ball_tint,
                           snap.ball.is_frozen ? ball_emissive : Vec3{0.08f, 0.08f, 0.06f}, 1.0f);
        } else {
            DrawSimpleMesh(ball_, ball_model, ball_tint, ball_emissive, 1.0f);
        }

        // Freeze 3D crystalline ice-shard cage around the ball
        if (snap.ball.is_frozen) {
            const Mat4 ice_model = Mat4::FromTransform(
                snap.ball.pos, Quat::FromEuler(0.0f, time_sec * 0.45f, 0.20f));
            DrawSimpleMesh(rumble_ice_cage_, ice_model,
                           {0.62f, 0.94f, 1.00f}, {0.28f, 0.68f, 0.92f}, 1.0f);
        }
    }

    // Per-theme 3D Exterior Backdrop (drawn after interior opaque meshes for early-Z rejection)
    DrawSimpleMesh(arena_backdrops_[theme_idx], identity, {1.0f, 1.0f, 1.0f},
                   pal.wall_emissive * 1.4f, 1.0f);

    // 5. Instanced Boost Pads (<= 2 draw calls total: 1 bases + 1 active orbs)
    int base_count = 0;
    int orb_count = 0;
    const auto& pads = boost_pads ? *boost_pads : DefaultBoostPads();
    for (int i = 0; i < cfg::NUM_BOOST_PADS; ++i) {
        const auto& pad = pads[i];
        const bool is_active = (snap.boost_pad_active_mask & (1ULL << i)) != 0;
        const float base_r = pad.is_large ? 96.0f : 64.0f;
        const Vec3 base_pos{pad.pos.x, pad.pos.y, 1.5f};

        if (IsSphereInFrustum(frustum, base_pos, 105.0f)) {
            const Vec3 pad_col = is_active
                                     ? (pad.is_large ? Vec3{1.0f, 0.72f, 0.14f} : Vec3{0.96f, 0.80f, 0.28f})
                                     : Vec3{0.22f, 0.24f, 0.28f};
            const Vec3 pad_emissive = is_active ? (pad_col * 0.45f) : Vec3{0.0f, 0.0f, 0.0f};
            scratch_boost_bases_[base_count++] = {base_pos, {base_r, base_r, 1.0f}, pad_col, pad_emissive};
        }

        if (is_active) {
            const float pulse = 0.88f + 0.12f * std::sin(time_sec * 5.2f + static_cast<float>(i) * 0.4f);
            const float orb_r = (pad.is_large ? 36.0f : 18.0f) * pulse;
            const float bob = 6.0f * std::sin(time_sec * 3.5f + static_cast<float>(i) * 0.7f);
            const Vec3 orb_pos{pad.pos.x, pad.pos.y, (pad.is_large ? 44.0f : 26.0f) + bob};
            if (IsSphereInFrustum(frustum, orb_pos, 55.0f)) {
                scratch_boost_orbs_[orb_count++] = {
                    orb_pos, {orb_r, orb_r, orb_r}, {1.0f, 0.86f, 0.28f}, {0.85f, 0.55f, 0.08f}};
            }
        }
    }

    if (base_count > 0 || orb_count > 0) {
        UseShader(boost_instanced_shader_);
        UploadPassUniforms(boost_instanced_shader_, view_proj, cam_pos, light_dir_norm,
                           pal.light_color, pal.ambient_low, pal.ambient_high);
        boost_instanced_shader_.SetFloat("u_time", time_sec);

        if (base_count > 0) {
            boost_instanced_shader_.SetInt("u_is_pad_base", 1);
            gl::BindBuffer(GL_ARRAY_BUFFER, boost_base_inst_vbo_);
            gl::BufferData(GL_ARRAY_BUFFER,
                           static_cast<GLsizeiptr>(cfg::NUM_BOOST_PADS * sizeof(BoostInstance)),
                           nullptr, GL_DYNAMIC_DRAW);
            gl::BufferSubData(GL_ARRAY_BUFFER, 0,
                              static_cast<GLsizeiptr>(base_count * static_cast<int>(sizeof(BoostInstance))),
                              scratch_boost_bases_.data());
            gl::BindBuffer(GL_ARRAY_BUFFER, 0);
            boost_base_.DrawInstanced(base_count);
            ++current_telemetry_.draw_calls;
        }

        if (orb_count > 0) {
            boost_instanced_shader_.SetInt("u_is_pad_base", 0);
            gl::BindBuffer(GL_ARRAY_BUFFER, boost_orb_inst_vbo_);
            gl::BufferData(GL_ARRAY_BUFFER,
                           static_cast<GLsizeiptr>(cfg::NUM_BOOST_PADS * sizeof(BoostInstance)),
                           nullptr, GL_DYNAMIC_DRAW);
            gl::BufferSubData(GL_ARRAY_BUFFER, 0,
                              static_cast<GLsizeiptr>(orb_count * static_cast<int>(sizeof(BoostInstance))),
                              scratch_boost_orbs_.data());
            gl::BindBuffer(GL_ARRAY_BUFFER, 0);
            unit_sphere_.DrawInstanced(orb_count);
            ++current_telemetry_.draw_calls;
        }
    }

    // 6. Translucent overlays: Glass Walls (backface-culled!), Ceiling Grid, Ball Indicators, Particles
    gl::Enable(GL_BLEND);
    gl::BlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    gl::DepthMask(GL_FALSE);

    if (glass_walls) {
        UseShader(world_glass_shader_);
        UploadPassUniforms(world_glass_shader_, view_proj, cam_pos, light_dir_norm,
                           pal.light_color, pal.ambient_low, pal.ambient_high);
        world_glass_shader_.SetMat4("u_model", identity.Data());
        world_glass_shader_.SetVec3("u_emissive", Vec3{0.05f, 0.11f, 0.14f});
        world_glass_shader_.SetFloat("u_alpha", 0.24f);
        world_glass_shader_.SetVec3("u_finish_params", {0.48f, 48.0f, 0.38f});
        arena_walls_.Draw(GL_TRIANGLES);
        ++current_telemetry_.draw_calls;

        UseShader(world_arena_shader_);
        UploadPassUniforms(world_arena_shader_, view_proj, cam_pos, light_dir_norm,
                           pal.light_color, pal.ambient_low, pal.ambient_high);
        world_arena_shader_.SetFloat("u_time", time_sec);
    } else {
        UseShader(world_arena_shader_);
    }
    DrawArenaMesh(arena_ceiling_grid_, identity, pal.ceiling_color, pal.ceiling_emissive,
                  0.46f, GL_LINES, {0.35f, 32.0f, 0.22f}, 4);

    gl::Disable(GL_CULL_FACE);

    if (!hide_exploded_ball) {
        UseShader(world_simple_shader_);
        DrawBallIndicators(snap.ball, snap.heatseeker, frustum);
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
        DrawSimpleMesh(car_shadow_disc_, sh_m,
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
            DrawSimpleMesh(hitbox_wireframe_, hb_m, hb_col, hb_col * 0.85f, 0.85f, GL_LINES);
        }
    }

    // FreePlay / Training Ball Trajectory Preview (#5 Predictdator)
    if (!hide_exploded_ball && traj_count_ >= 2) {
        for (size_t k = 0; k < traj_count_; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(traj_count_ - 1);
            const float r = 11.0f * (1.0f - 0.35f * t);
            const Mat4 pt_m = Mat4::FromTranslationScale(traj_points_[k], {r, r, r});
            const Vec3 col = Vec3::Lerp({0.25f, 0.95f, 1.0f}, {1.0f, 0.72f, 0.22f}, t);
            DrawSimpleMesh(unit_sphere_, pt_m, col, col * 0.75f, 0.78f * (1.0f - 0.45f * t));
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

    gl::BindVertexArray(0);
    gl::BindTexture(GL_TEXTURE_2D, 0);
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
        DrawSimpleMesh(rumble_cable_, m, tint, emissive, 1.0f);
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
                DrawSimpleMesh(rumble_plunger_, cup_m, {1.0f, 1.0f, 1.0f}, {0.22f, 0.04f, 0.06f}, 1.0f);
            } else if (active == RumbleItem::GrapplingHook) {
                // Blue/silver cable + metallic 3-prong grappling hook latched onto ball
                const Vec3 to_ball = snap.ball.pos - car_front;
                const float dist = to_ball.Length();
                const Vec3 dir = (dist > 1e-3f) ? (to_ball / dist) : car_fwd;
                const Vec3 hook_pos = snap.ball.pos - dir * (cfg::BALL_RADIUS + 12.0f);
                draw_cable(car_front, hook_pos, 3.8f, {0.34f, 0.76f, 1.00f}, {0.14f, 0.42f, 0.78f});
                const Mat4 hook_m = Mat4::FromTransform(hook_pos, orient_along(dir), {1.35f, 1.35f, 1.35f});
                DrawSimpleMesh(rumble_hook_, hook_m, {1.0f, 1.0f, 1.0f}, {0.12f, 0.34f, 0.56f}, 1.0f);
            } else if (active == RumbleItem::Magnetizer) {
                // Yellow/orange horseshoe magnet hovering over car + pulsing yellow/orange magnetic field
                const Vec3 mag_pos = car.pos + Vec3{0.0f, 0.0f, 68.0f + 6.0f * std::sin(time_sec * 10.0f)};
                const Vec3 to_ball = (snap.ball.pos - mag_pos);
                const Mat4 mag_m = Mat4::FromTransform(mag_pos, orient_along(to_ball), {1.35f, 1.35f, 1.35f});
                DrawSimpleMesh(rumble_magnet_, mag_m, {1.0f, 1.0f, 1.0f}, {0.42f, 0.24f, 0.04f}, 1.0f);
                const float pulse = 1.0f + 0.16f * std::sin(time_sec * 14.0f);
                const Mat4 aura = Mat4::FromTranslationScale(car.pos + Vec3{0, 0, 14}, {150.0f * pulse, 150.0f * pulse, 1.0f});
                DrawSimpleMesh(indicator_ring_, aura, {1.00f, 0.74f, 0.14f}, {0.82f, 0.44f, 0.06f}, 1.0f);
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
                DrawSimpleMesh(rumble_glove_, glove_m, {1.0f, 1.0f, 1.0f}, {0.35f, 0.05f, 0.03f}, 1.0f);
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
                DrawSimpleMesh(rumble_boot_, boot_m, {1.0f, 1.0f, 1.0f}, {0.22f, 0.10f, 0.03f}, 1.0f);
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
                DrawSimpleMesh(indicator_ring_, r1, {0.18f, 0.96f, 0.58f}, {0.14f, 0.85f, 0.48f}, 1.0f);
                DrawSimpleMesh(indicator_ring_, r2, {0.18f, 0.96f, 0.58f}, {0.14f, 0.85f, 0.48f}, 1.0f);
            } else if (slot.fx_item == RumbleItem::Freeze) {
                const float ring_r = 120.0f + 210.0f * p;
                const Mat4 rf = Mat4::FromTranslationScale(slot.fx_target_pos, {ring_r, ring_r, 1.0f});
                DrawSimpleMesh(indicator_ring_, rf, {0.42f, 0.92f, 1.00f}, {0.32f, 0.82f, 1.00f}, 1.0f);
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
