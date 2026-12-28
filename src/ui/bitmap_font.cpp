#include "ui/bitmap_font.hpp"
#include "render/camera.hpp"
#if defined(__ANDROID__)
#include <SDL.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define STB_TRUETYPE_IMPLEMENTATION
#include "stb/stb_truetype.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace rl {

namespace {

constexpr float kTtfBakePx = 52.0f;
// Maps legacy UI scale=1.0 (8px cell) to crisp TrueType cap-height (~8.4px at scale=1.0)
constexpr float kTtfLogicalPxPerUnitScale = 11.4f;

struct BakedGlyph {
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float u0 = 0.0f;
    float v0 = 0.0f;
    float u1 = 0.0f;
    float v1 = 0.0f;
    float xadvance = 0.0f;
    bool valid = false;
};

struct SharedTtfData {
    bool loaded = false;
    float cap_ascent_px = 38.0f;
    float line_height_px = 58.0f;
    std::array<BakedGlyph, 256> glyphs{};
    std::vector<uint8_t> rgba_atlas;
};

SharedTtfData& GetSharedTtf() noexcept {
    static SharedTtfData s;
    return s;
}

inline uint32_t DecodeNextUtf8(std::string_view text, size_t& pos) noexcept {
    const unsigned char c0 = static_cast<unsigned char>(text[pos++]);
    if (c0 < 0x80u) {
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && pos < text.size()) {
        const unsigned char c1 = static_cast<unsigned char>(text[pos]);
        if ((c1 & 0xC0u) == 0x80u) {
            ++pos;
            return (static_cast<uint32_t>(c0 & 0x1Fu) << 6) | static_cast<uint32_t>(c1 & 0x3Fu);
        }
    } else if ((c0 & 0xF0u) == 0xE0u && pos + 1 < text.size()) {
        const unsigned char c1 = static_cast<unsigned char>(text[pos]);
        const unsigned char c2 = static_cast<unsigned char>(text[pos + 1]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            pos += 2;
            return (static_cast<uint32_t>(c0 & 0x0Fu) << 12) |
                   (static_cast<uint32_t>(c1 & 0x3Fu) << 6) |
                   static_cast<uint32_t>(c2 & 0x3Fu);
        }
    }
    return static_cast<uint32_t>('?');
}

bool TryReadFileBytes(const char* path, std::vector<uint8_t>& out) {
    if (!path || path[0] == '\0') {
        return false;
    }
#if defined(__ANDROID__)
    const char* rel = path;
    if (std::strncmp(path, "assets/", 7) == 0) {
        rel = path + 7;
    }
    SDL_RWops* rw = SDL_RWFromFile(rel, "rb");
    if (!rw) {
        rw = SDL_RWFromFile(path, "rb");
    }
    if (rw) {
        const Sint64 sz = SDL_RWsize(rw);
        if (sz > 0 && sz <= 16 * 1024 * 1024) {
            out.resize(static_cast<size_t>(sz));
            const size_t got = SDL_RWread(rw, out.data(), 1, static_cast<size_t>(sz));
            SDL_RWclose(rw);
            if (got == static_cast<size_t>(sz)) {
                return true;
            }
            out.clear();
        } else {
            SDL_RWclose(rw);
        }
    }
    return false;
#else
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > 16 * 1024 * 1024) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
#endif
}

constexpr const char* kUiVertSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision highp float;
layout(location = 0) in highp vec2 a_pos;
layout(location = 1) in highp vec2 a_uv;
layout(location = 2) in mediump vec4 a_col;

uniform highp mat4 u_ortho;

out highp vec2 v_uv;
out mediump vec4 v_col;

void main() {
    v_uv = a_uv;
    v_col = a_col;
    gl_Position = u_ortho * vec4(a_pos, 0.0, 1.0);
}
)GLSL";

constexpr const char* kUiFragSrc = R"GLSL(
#version 330 core
// RL_EXPLICIT_PRECISION
precision mediump float;
in highp vec2 v_uv;
in mediump vec4 v_col;

uniform sampler2D u_atlas;

out mediump vec4 frag_color;

void main() {
    mediump vec4 texel = texture(u_atlas, v_uv);
    frag_color = vec4(v_col.rgb, v_col.a * texel.a);
}
)GLSL";

// Standard public-domain 8x8 ASCII font for characters 32..126 (each row is 8 bits, MSB left)
// 95 characters * 8 bytes.
constexpr std::array<std::array<uint8_t, 8>, 95> kFont8x8 = {{
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00}, // ' ' 32
    {0x18,0x3C,0x3C,0x18,0x18,0x00,0x18,0x00}, // '!' 33
    {0x6C,0x6C,0x48,0x00,0x00,0x00,0x00,0x00}, // '"' 34
    {0x24,0x7E,0x24,0x24,0x7E,0x24,0x00,0x00}, // '#' 35
    {0x18,0x3E,0x60,0x3C,0x06,0x7C,0x18,0x00}, // '$' 36
    {0x62,0x64,0x08,0x10,0x26,0x46,0x00,0x00}, // '%' 37
    {0x38,0x44,0x38,0x54,0x48,0x34,0x00,0x00}, // '&' 38
    {0x18,0x18,0x10,0x00,0x00,0x00,0x00,0x00}, // ''' 39
    {0x0C,0x18,0x30,0x30,0x30,0x18,0x0C,0x00}, // '(' 40
    {0x30,0x18,0x0C,0x0C,0x0C,0x18,0x30,0x00}, // ')' 41
    {0x00,0x66,0x3C,0xFF,0x3C,0x66,0x00,0x00}, // '*' 42
    {0x00,0x18,0x18,0x7E,0x18,0x18,0x00,0x00}, // '+' 43
    {0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x30}, // ',' 44
    {0x00,0x00,0x00,0x7E,0x00,0x00,0x00,0x00}, // '-' 45
    {0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00}, // '.' 46
    {0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x00}, // '/' 47
    {0x3C,0x66,0x6E,0x76,0x66,0x66,0x3C,0x00}, // '0' 48
    {0x18,0x38,0x18,0x18,0x18,0x18,0x7E,0x00}, // '1' 49
    {0x3C,0x66,0x06,0x1C,0x30,0x60,0x7E,0x00}, // '2' 50
    {0x3C,0x66,0x06,0x1C,0x06,0x66,0x3C,0x00}, // '3' 51
    {0x0C,0x1C,0x3C,0x6C,0x7E,0x0C,0x0C,0x00}, // '4' 52
    {0x7E,0x60,0x7C,0x06,0x06,0x66,0x3C,0x00}, // '5' 53
    {0x3C,0x60,0x7C,0x66,0x66,0x66,0x3C,0x00}, // '6' 54
    {0x7E,0x66,0x06,0x0C,0x18,0x18,0x18,0x00}, // '7' 55
    {0x3C,0x66,0x66,0x3C,0x66,0x66,0x3C,0x00}, // '8' 56
    {0x3C,0x66,0x66,0x3E,0x06,0x0C,0x38,0x00}, // '9' 57
    {0x00,0x18,0x18,0x00,0x18,0x18,0x00,0x00}, // ':' 58
    {0x00,0x18,0x18,0x00,0x18,0x18,0x30,0x00}, // ';' 59
    {0x0C,0x18,0x30,0x60,0x30,0x18,0x0C,0x00}, // '<' 60
    {0x00,0x00,0x7E,0x00,0x7E,0x00,0x00,0x00}, // '=' 61
    {0x30,0x18,0x0C,0x06,0x0C,0x18,0x30,0x00}, // '>' 62
    {0x3C,0x66,0x06,0x1C,0x18,0x00,0x18,0x00}, // '?' 63
    {0x3C,0x66,0x6E,0x6A,0x6E,0x60,0x3C,0x00}, // '@' 64
    {0x18,0x3C,0x66,0x66,0x7E,0x66,0x66,0x00}, // 'A' 65
    {0x7C,0x66,0x66,0x7C,0x66,0x66,0x7C,0x00}, // 'B' 66
    {0x3C,0x66,0x60,0x60,0x60,0x66,0x3C,0x00}, // 'C' 67
    {0x78,0x6C,0x66,0x66,0x66,0x6C,0x78,0x00}, // 'D' 68
    {0x7E,0x60,0x60,0x7C,0x60,0x60,0x7E,0x00}, // 'E' 69
    {0x7E,0x60,0x60,0x7C,0x60,0x60,0x60,0x00}, // 'F' 70
    {0x3C,0x66,0x60,0x6E,0x66,0x66,0x3E,0x00}, // 'G' 71
    {0x66,0x66,0x66,0x7E,0x66,0x66,0x66,0x00}, // 'H' 72
    {0x3C,0x18,0x18,0x18,0x18,0x18,0x3C,0x00}, // 'I' 73
    {0x1E,0x0C,0x0C,0x0C,0x6C,0x6C,0x38,0x00}, // 'J' 74
    {0x66,0x6C,0x78,0x70,0x78,0x6C,0x66,0x00}, // 'K' 75
    {0x60,0x60,0x60,0x60,0x60,0x60,0x7E,0x00}, // 'L' 76
    {0x63,0x77,0x7F,0x6B,0x63,0x63,0x63,0x00}, // 'M' 77
    {0x66,0x76,0x7E,0x7E,0x6E,0x66,0x66,0x00}, // 'N' 78
    {0x3C,0x66,0x66,0x66,0x66,0x66,0x3C,0x00}, // 'O' 79
    {0x7C,0x66,0x66,0x7C,0x60,0x60,0x60,0x00}, // 'P' 80
    {0x3C,0x66,0x66,0x66,0x6A,0x6C,0x36,0x00}, // 'Q' 81
    {0x7C,0x66,0x66,0x7C,0x6C,0x66,0x66,0x00}, // 'R' 82
    {0x3C,0x66,0x60,0x3C,0x06,0x66,0x3C,0x00}, // 'S' 83
    {0x7E,0x18,0x18,0x18,0x18,0x18,0x18,0x00}, // 'T' 84
    {0x66,0x66,0x66,0x66,0x66,0x66,0x3C,0x00}, // 'U' 85
    {0x66,0x66,0x66,0x66,0x66,0x3C,0x18,0x00}, // 'V' 86
    {0x63,0x63,0x63,0x6B,0x7F,0x77,0x63,0x00}, // 'W' 87
    {0x66,0x66,0x3C,0x18,0x3C,0x66,0x66,0x00}, // 'X' 88
    {0x66,0x66,0x66,0x3C,0x18,0x18,0x18,0x00}, // 'Y' 89
    {0x7E,0x06,0x0C,0x18,0x30,0x60,0x7E,0x00}, // 'Z' 90
    {0x3C,0x30,0x30,0x30,0x30,0x30,0x3C,0x00}, // '[' 91
    {0x80,0x40,0x20,0x10,0x08,0x04,0x02,0x00}, // '\' 92
    {0x3C,0x0C,0x0C,0x0C,0x0C,0x0C,0x3C,0x00}, // ']' 93
    {0x18,0x3C,0x66,0x00,0x00,0x00,0x00,0x00}, // '^' 94
    {0x00,0x00,0x00,0x00,0x00,0x00,0xFF,0x00}, // '_' 95
    {0x30,0x18,0x0C,0x00,0x00,0x00,0x00,0x00}, // '`' 96
    {0x00,0x00,0x3C,0x06,0x3E,0x66,0x3E,0x00}, // 'a' 97
    {0x60,0x60,0x7C,0x66,0x66,0x66,0x7C,0x00}, // 'b' 98
    {0x00,0x00,0x3C,0x66,0x60,0x66,0x3C,0x00}, // 'c' 99
    {0x06,0x06,0x3E,0x66,0x66,0x66,0x3E,0x00}, // 'd' 100
    {0x00,0x00,0x3C,0x66,0x7E,0x60,0x3C,0x00}, // 'e' 101
    {0x1C,0x30,0x7C,0x30,0x30,0x30,0x30,0x00}, // 'f' 102
    {0x00,0x00,0x3E,0x66,0x66,0x3E,0x06,0x3C}, // 'g' 103
    {0x60,0x60,0x7C,0x66,0x66,0x66,0x66,0x00}, // 'h' 104
    {0x18,0x00,0x38,0x18,0x18,0x18,0x3C,0x00}, // 'i' 105
    {0x0C,0x00,0x1C,0x0C,0x0C,0x6C,0x38,0x00}, // 'j' 106
    {0x60,0x60,0x66,0x6C,0x78,0x6C,0x66,0x00}, // 'k' 107
    {0x38,0x18,0x18,0x18,0x18,0x18,0x3C,0x00}, // 'l' 108
    {0x00,0x00,0x66,0x7F,0x6B,0x63,0x63,0x00}, // 'm' 109
    {0x00,0x00,0x7C,0x66,0x66,0x66,0x66,0x00}, // 'n' 110
    {0x00,0x00,0x3C,0x66,0x66,0x66,0x3C,0x00}, // 'o' 111
    {0x00,0x00,0x7C,0x66,0x66,0x7C,0x60,0x60}, // 'p' 112
    {0x00,0x00,0x3E,0x66,0x66,0x3E,0x06,0x06}, // 'q' 113
    {0x00,0x00,0x6C,0x76,0x60,0x60,0x60,0x00}, // 'r' 114
    {0x00,0x00,0x3E,0x60,0x3C,0x06,0x7C,0x00}, // 's' 115
    {0x30,0x30,0x7C,0x30,0x30,0x30,0x1C,0x00}, // 't' 116
    {0x00,0x00,0x66,0x66,0x66,0x66,0x3E,0x00}, // 'u' 117
    {0x00,0x00,0x66,0x66,0x66,0x3C,0x18,0x00}, // 'v' 118
    {0x00,0x00,0x63,0x63,0x6B,0x7F,0x36,0x00}, // 'w' 119
    {0x00,0x00,0x66,0x3C,0x18,0x3C,0x66,0x00}, // 'x' 120
    {0x00,0x00,0x66,0x66,0x66,0x3E,0x06,0x3C}, // 'y' 121
    {0x00,0x00,0x7E,0x0C,0x18,0x30,0x7E,0x00}, // 'z' 122
    {0x0E,0x18,0x18,0x70,0x18,0x18,0x0E,0x00}, // '{' 123
    {0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x00}, // '|' 124
    {0x70,0x18,0x18,0x0E,0x18,0x18,0x70,0x00}, // '}' 125
    {0x32,0x4C,0x00,0x00,0x00,0x00,0x00,0x00}  // '~' 126
}};

} // namespace

BitmapFont::~BitmapFont() {
    ShutdownGL();
}

void BitmapFont::BuildAtlasRGBA(std::array<uint8_t, ATLAS_W * ATLAS_H * 4>& out_rgba) noexcept {
    out_rgba.fill(0);
    // Cells 0..94 hold ASCII 32..126
    for (int idx = 0; idx < 95; ++idx) {
        const int cell_x = (idx % 16) * 8;
        const int cell_y = (idx / 16) * 8;
        for (int row = 0; row < 8; ++row) {
            const uint8_t bits = kFont8x8[static_cast<size_t>(idx)][static_cast<size_t>(row)];
            for (int col = 0; col < 8; ++col) {
                const bool on = (bits & (0x80u >> col)) != 0;
                const int px = cell_x + col;
                const int py = cell_y + row;
                const size_t off = static_cast<size_t>((py * ATLAS_W + px) * 4);
                out_rgba[off + 0] = 255;
                out_rgba[off + 1] = 255;
                out_rgba[off + 2] = 255;
                out_rgba[off + 3] = on ? 255 : 0;
            }
        }
    }
    // Cell 127 (bottom-right 8x8 block): solid white texel block for untextured UI rects
    const int solid_x = 15 * 8;
    const int solid_y = 7 * 8;
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            const size_t off = static_cast<size_t>(((solid_y + row) * ATLAS_W + (solid_x + col)) * 4);
            out_rgba[off + 0] = 255;
            out_rgba[off + 1] = 255;
            out_rgba[off + 2] = 255;
            out_rgba[off + 3] = 255;
        }
    }
}

bool BitmapFont::LoadTrueTypeAtlasCPU(const char* explicit_path) {
    SharedTtfData& shared = GetSharedTtf();
    if (shared.loaded && explicit_path == nullptr) {
        return true;
    }

    static constexpr std::array<const char*, 6> kDefaultPaths = {{
        "assets/fonts/LiberationSans-Bold.ttf",
        "../assets/fonts/LiberationSans-Bold.ttf",
        "../../assets/fonts/LiberationSans-Bold.ttf",
        "assets/fonts/DejaVuSans-Bold.ttf",
        "../assets/fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
    }};

    std::vector<uint8_t> ttf_bytes;
    bool found = false;
    if (explicit_path != nullptr) {
        found = TryReadFileBytes(explicit_path, ttf_bytes);
    } else {
        for (const char* p : kDefaultPaths) {
            if (TryReadFileBytes(p, ttf_bytes)) {
                found = true;
                break;
            }
        }
    }
    if (!found) {
        return false;
    }

    stbtt_fontinfo finfo{};
    if (!stbtt_InitFont(&finfo, ttf_bytes.data(), stbtt_GetFontOffsetForIndex(ttf_bytes.data(), 0))) {
        return false;
    }

    constexpr int W = TTF_ATLAS_W;
    constexpr int H = TTF_ATLAS_H;
    std::vector<uint8_t> alpha_bmp(static_cast<size_t>(W * H), 0);

    stbtt_pack_context spc{};
    if (!stbtt_PackBegin(&spc, alpha_bmp.data(), W, H - 24, W, 2, nullptr)) {
        return false;
    }
    stbtt_PackSetOversampling(&spc, 2, 2);

    std::array<stbtt_packedchar, 95> ascii_chars{};
    std::array<stbtt_packedchar, 96> latin1_chars{};
    stbtt_pack_range ranges[2]{};
    ranges[0].font_size = kTtfBakePx;
    ranges[0].first_unicode_codepoint_in_range = 32;
    ranges[0].num_chars = 95;
    ranges[0].chardata_for_range = ascii_chars.data();

    ranges[1].font_size = kTtfBakePx;
    ranges[1].first_unicode_codepoint_in_range = 160;
    ranges[1].num_chars = 96;
    ranges[1].chardata_for_range = latin1_chars.data();

    const int packed_ok = stbtt_PackFontRanges(&spc, ttf_bytes.data(), 0, ranges, 2);
    stbtt_PackEnd(&spc);
    if (!packed_ok) {
        return false;
    }

    const float v_scale = stbtt_ScaleForPixelHeight(&finfo, kTtfBakePx);
    int ascent = 0, descent = 0, line_gap = 0;
    stbtt_GetFontVMetrics(&finfo, &ascent, &descent, &line_gap);

    shared.glyphs.fill(BakedGlyph{});
    const float inv_w = 1.0f / static_cast<float>(W);
    const float inv_h = 1.0f / static_cast<float>(H);

    auto store_glyph = [&](int codepoint, const stbtt_packedchar& pc) {
        if (codepoint < 0 || codepoint >= 256) return;
        BakedGlyph& g = shared.glyphs[static_cast<size_t>(codepoint)];
        g.x0 = pc.xoff;
        g.y0 = pc.yoff;
        g.x1 = pc.xoff2;
        g.y1 = pc.yoff2;
        g.u0 = static_cast<float>(pc.x0) * inv_w;
        g.v0 = static_cast<float>(pc.y0) * inv_h;
        g.u1 = static_cast<float>(pc.x1) * inv_w;
        g.v1 = static_cast<float>(pc.y1) * inv_h;
        g.xadvance = pc.xadvance;
        g.valid = true;
    };

    for (int i = 0; i < 95; ++i) {
        store_glyph(32 + i, ascii_chars[static_cast<size_t>(i)]);
    }
    for (int i = 0; i < 96; ++i) {
        store_glyph(160 + i, latin1_chars[static_cast<size_t>(i)]);
    }

    // Align top of uppercase cap height ('H') cleanly to y
    const BakedGlyph& glyph_h = shared.glyphs[static_cast<size_t>('H')];
    shared.cap_ascent_px = glyph_h.valid ? std::max(10.0f, -glyph_h.y0) : (static_cast<float>(ascent) * v_scale);
    shared.line_height_px = static_cast<float>(ascent - descent + line_gap) * v_scale;

    shared.rgba_atlas.assign(static_cast<size_t>(W * H * 4), 255);
    for (int i = 0; i < W * H; ++i) {
        shared.rgba_atlas[static_cast<size_t>(i) * 4 + 3] = alpha_bmp[static_cast<size_t>(i)];
    }

    // Reserve bottom-right 16x16 solid white block (x: W-16..W, y: H-16..H) for DrawRect/DrawTriangle
    for (int y = H - 16; y < H; ++y) {
        for (int x = W - 16; x < W; ++x) {
            const size_t off = static_cast<size_t>((y * W + x) * 4);
            shared.rgba_atlas[off + 0] = 255;
            shared.rgba_atlas[off + 1] = 255;
            shared.rgba_atlas[off + 2] = 255;
            shared.rgba_atlas[off + 3] = 255;
        }
    }

    shared.loaded = true;
    return true;
}

float BitmapFont::MeasureWidth(std::string_view text, float scale) noexcept {
    const SharedTtfData& shared = GetSharedTtf();
    if (!shared.loaded) {
        return static_cast<float>(text.size()) * 8.0f * scale;
    }
    const float px_scale = (kTtfLogicalPxPerUnitScale * scale) / kTtfBakePx;
    float max_w = 0.0f;
    float cur_w = 0.0f;
    size_t pos = 0;
    while (pos < text.size()) {
        const uint32_t cp = DecodeNextUtf8(text, pos);
        if (cp == '\n') {
            max_w = std::max(max_w, cur_w);
            cur_w = 0.0f;
            continue;
        }
        const uint32_t idx = (cp < 256u && shared.glyphs[cp].valid) ? cp : static_cast<uint32_t>('?');
        cur_w += shared.glyphs[idx].xadvance * px_scale;
    }
    return std::max(max_w, cur_w);
}

bool BitmapFont::InitializeGL() {
    ShutdownGL();
    if (!gl::IsLoaded()) {
        return false;
    }

    std::string err;
    if (!shader_.CompileFromSource(kUiVertSrc, kUiFragSrc, &err)) {
        std::fprintf(stderr, "[BitmapFont] Shader failed: %s\n", err.c_str());
        return false;
    }

    gl::GenTextures(1, &tex_);
    gl::BindTexture(GL_TEXTURE_2D, tex_);
    gl::PixelStorei(GL_UNPACK_ALIGNMENT, 1);

    if (LoadTrueTypeAtlasCPU(nullptr)) {
        const SharedTtfData& shared = GetSharedTtf();
        gl::TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, TTF_ATLAS_W, TTF_ATLAS_H, 0,
                       GL_RGBA, GL_UNSIGNED_BYTE, shared.rgba_atlas.data());
        gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        using_ttf_ = true;
        solid_u_ = static_cast<float>(TTF_ATLAS_W - 8) / static_cast<float>(TTF_ATLAS_W);
        solid_v_ = static_cast<float>(TTF_ATLAS_H - 8) / static_cast<float>(TTF_ATLAS_H);
    } else {
        std::array<uint8_t, ATLAS_W * ATLAS_H * 4> atlas{};
        BuildAtlasRGBA(atlas);
        gl::TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, ATLAS_W, ATLAS_H, 0,
                       GL_RGBA, GL_UNSIGNED_BYTE, atlas.data());
        gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        using_ttf_ = false;
        solid_u_ = 124.0f / static_cast<float>(ATLAS_W);
        solid_v_ = 60.0f / static_cast<float>(ATLAS_H);
    }
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    gl::BindTexture(GL_TEXTURE_2D, 0);

    gl::GenVertexArrays(1, &vao_);
    gl::GenBuffers(1, &vbo_);
    gl::BindVertexArray(vao_);
    gl::BindBuffer(GL_ARRAY_BUFFER, vbo_);
    gl::BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(verts_.size() * sizeof(UiVertex)), nullptr, GL_STREAM_DRAW);

    const GLsizei stride = static_cast<GLsizei>(sizeof(UiVertex));
    gl::EnableVertexAttribArray(0);
    gl::VertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(0));
    gl::EnableVertexAttribArray(1);
    gl::VertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(2 * sizeof(float)));
    gl::EnableVertexAttribArray(2);
    gl::VertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(4 * sizeof(float)));
    gl::BindVertexArray(0);

    return true;
}

void BitmapFont::ShutdownGL() noexcept {
    if (gl::IsLoaded()) {
        if (tex_ != 0) gl::DeleteTextures(1, &tex_);
        if (vbo_ != 0) gl::DeleteBuffers(1, &vbo_);
        if (vao_ != 0) gl::DeleteVertexArrays(1, &vao_);
    }
    tex_ = 0;
    vbo_ = 0;
    vao_ = 0;
    using_ttf_ = false;
    shader_.Destroy();
}

void BitmapFont::BeginFrame(int win_w, int win_h) noexcept {
    win_w_ = (win_w > 0) ? win_w : 1;
    win_h_ = (win_h > 0) ? win_h : 1;
    vert_count_ = 0;
}

void BitmapFont::PushQuad(float x0, float y0, float x1, float y1,
                          float u0, float v0, float u1, float v1,
                          float r, float g, float b, float a) noexcept {
    if (vert_count_ + 6 > MAX_VERTS) {
        return;
    }
    verts_[vert_count_++] = {x0, y0, u0, v0, r, g, b, a};
    verts_[vert_count_++] = {x1, y0, u1, v0, r, g, b, a};
    verts_[vert_count_++] = {x1, y1, u1, v1, r, g, b, a};
    verts_[vert_count_++] = {x0, y0, u0, v0, r, g, b, a};
    verts_[vert_count_++] = {x1, y1, u1, v1, r, g, b, a};
    verts_[vert_count_++] = {x0, y1, u0, v1, r, g, b, a};
}

void BitmapFont::DrawRect(float x, float y, float w, float h,
                          float r, float g, float b, float a) noexcept {
    PushQuad(x, y, x + w, y + h, solid_u_, solid_v_, solid_u_, solid_v_, r, g, b, a);
}

void BitmapFont::DrawTriangle(float x0, float y0, float x1, float y1, float x2, float y2,
                              float r, float g, float b, float a) noexcept {
    if (vert_count_ + 3 > MAX_VERTS) {
        return;
    }
    verts_[vert_count_++] = {x0, y0, solid_u_, solid_v_, r, g, b, a};
    verts_[vert_count_++] = {x1, y1, solid_u_, solid_v_, r, g, b, a};
    verts_[vert_count_++] = {x2, y2, solid_u_, solid_v_, r, g, b, a};
}

void BitmapFont::DrawRectOutline(float x, float y, float w, float h, float thickness,
                                 float r, float g, float b, float a) noexcept {
    DrawRect(x, y, w, thickness, r, g, b, a);
    DrawRect(x, y + h - thickness, w, thickness, r, g, b, a);
    DrawRect(x, y + thickness, thickness, h - 2.0f * thickness, r, g, b, a);
    DrawRect(x + w - thickness, y + thickness, thickness, h - 2.0f * thickness, r, g, b, a);
}

void BitmapFont::DrawText(float x, float y, float scale, std::string_view text,
                          float r, float g, float b, float a) noexcept {
    const SharedTtfData& shared = GetSharedTtf();
    if (using_ttf_ && shared.loaded) {
        const float px_scale = (kTtfLogicalPxPerUnitScale * scale) / kTtfBakePx;
        float cur_x = x;
        float baseline_y = y + shared.cap_ascent_px * px_scale;
        const float line_step = shared.line_height_px * px_scale;

        size_t pos = 0;
        while (pos < text.size()) {
            const uint32_t cp = DecodeNextUtf8(text, pos);
            if (cp == '\n') {
                cur_x = x;
                baseline_y += line_step;
                continue;
            }
            const uint32_t idx = (cp < 256u && shared.glyphs[cp].valid) ? cp : static_cast<uint32_t>('?');
            const BakedGlyph& glyph = shared.glyphs[idx];
            if (cp != ' ' && glyph.x1 > glyph.x0 && glyph.y1 > glyph.y0) {
                const float gx0 = cur_x + glyph.x0 * px_scale;
                const float gy0 = baseline_y + glyph.y0 * px_scale;
                const float gx1 = cur_x + glyph.x1 * px_scale;
                const float gy1 = baseline_y + glyph.y1 * px_scale;
                PushQuad(gx0, gy0, gx1, gy1, glyph.u0, glyph.v0, glyph.u1, glyph.v1, r, g, b, a);
            }
            cur_x += glyph.xadvance * px_scale;
        }
        return;
    }

    const float adv = 8.0f * scale;
    const float cell_u = 8.0f / static_cast<float>(ATLAS_W);
    const float cell_v = 8.0f / static_cast<float>(ATLAS_H);
    float cur_x = x;

    for (char ch : text) {
        if (ch == '\n') {
            cur_x = x;
            y += adv * 1.25f;
            continue;
        }
        int code = static_cast<unsigned char>(ch);
        if (code < 32 || code > 126) {
            code = '?';
        }
        const int idx = code - 32;
        if (idx > 0) {
            const float u0 = static_cast<float>(idx % 16) * cell_u;
            const float v0 = static_cast<float>(idx / 16) * cell_v;
            PushQuad(cur_x, y, cur_x + adv, y + adv, u0, v0, u0 + cell_u, v0 + cell_v, r, g, b, a);
        }
        cur_x += adv;
    }
}

void BitmapFont::DrawTextCentered(float cx, float y, float scale, std::string_view text,
                                  float r, float g, float b, float a) noexcept {
    const float w = MeasureWidth(text, scale);
    DrawText(cx - w * 0.5f, y, scale, text, r, g, b, a);
}

void BitmapFont::Flush() {
    if (vert_count_ == 0 || !shader_.IsValid() || vao_ == 0) {
        vert_count_ = 0;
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
    gl::ActiveTexture(GL_TEXTURE0);
    gl::BindTexture(GL_TEXTURE_2D, tex_);
    shader_.SetInt("u_atlas", 0);

    gl::BindVertexArray(vao_);
    gl::BindBuffer(GL_ARRAY_BUFFER, vbo_);
    gl::BufferSubData(GL_ARRAY_BUFFER, 0,
                      static_cast<GLsizeiptr>(vert_count_ * sizeof(UiVertex)),
                      verts_.data());
    gl::DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(vert_count_));
    gl::BindVertexArray(0);
    gl::BindTexture(GL_TEXTURE_2D, 0);
    gl::Disable(GL_BLEND);
    vert_count_ = 0;
}

void BitmapFont::EndFrame() {
    Flush();
}

} // namespace rl
