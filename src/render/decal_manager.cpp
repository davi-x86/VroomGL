#include "render/decal_manager.hpp"

#include "render/mesh_gen.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

#if defined(RL_HAS_LIBPNG) && RL_HAS_LIBPNG
#include <png.h>
#endif

namespace rl {

namespace {

namespace fs = std::filesystem;

constexpr int kTex = DecalManager::TEX_SIZE;

inline void SetPx(std::vector<uint8_t>& img, int x, int y,
                  uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    if (x < 0 || y < 0 || x >= kTex || y >= kTex) {
        return;
    }
    const size_t off = static_cast<size_t>((y * kTex + x) * 4);
    img[off + 0] = r;
    img[off + 1] = g;
    img[off + 2] = b;
    img[off + 3] = a;
}

inline void BlendPx(std::vector<uint8_t>& img, int x, int y,
                    uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    if (x < 0 || y < 0 || x >= kTex || y >= kTex || a == 0) {
        return;
    }
    const size_t off = static_cast<size_t>((y * kTex + x) * 4);
    const float fa = static_cast<float>(a) / 255.0f;
    const float da = static_cast<float>(img[off + 3]) / 255.0f;
    const float out_a = fa + da * (1.0f - fa);
    if (out_a <= 1e-5f) {
        return;
    }
    auto mix_c = [&](uint8_t src, uint8_t dst) noexcept -> uint8_t {
        float v = (static_cast<float>(src) * fa + static_cast<float>(dst) * da * (1.0f - fa)) / out_a;
        return static_cast<uint8_t>(std::clamp(std::round(v), 0.0f, 255.0f));
    };
    img[off + 0] = mix_c(r, img[off + 0]);
    img[off + 1] = mix_c(g, img[off + 1]);
    img[off + 2] = mix_c(b, img[off + 2]);
    img[off + 3] = static_cast<uint8_t>(std::clamp(std::round(out_a * 255.0f), 0.0f, 255.0f));
}

void FillRect(std::vector<uint8_t>& img, int x0, int y0, int w, int h,
              uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    for (int y = y0; y < y0 + h; ++y) {
        for (int x = x0; x < x0 + w; ++x) {
            BlendPx(img, x, y, r, g, b, a);
        }
    }
}

void DrawRectOutlinePx(std::vector<uint8_t>& img, int x0, int y0, int w, int h, int t,
                       uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    FillRect(img, x0, y0, w, t, r, g, b, a);
    FillRect(img, x0, y0 + h - t, w, t, r, g, b, a);
    FillRect(img, x0, y0, t, h, r, g, b, a);
    FillRect(img, x0 + w - t, y0, t, h, r, g, b, a);
}

void DrawLine(std::vector<uint8_t>& img, int x0, int y0, int x1, int y1,
              uint8_t r, uint8_t g, uint8_t b, uint8_t a, int thickness = 1) noexcept {
    int dx = std::abs(x1 - x0);
    int dy = -std::abs(y1 - y0);
    int sx = (x0 < x1) ? 1 : -1;
    int sy = (y0 < y1) ? 1 : -1;
    int err = dx + dy;
    while (true) {
        for (int oy = -thickness / 2; oy <= thickness / 2; ++oy) {
            for (int ox = -thickness / 2; ox <= thickness / 2; ++ox) {
                BlendPx(img, x0 + ox, y0 + oy, r, g, b, a);
            }
        }
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

void FillCircle(std::vector<uint8_t>& img, float cx, float cy, float rad,
                uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    const int x0 = static_cast<int>(std::floor(cx - rad - 1.0f));
    const int x1 = static_cast<int>(std::ceil(cx + rad + 1.0f));
    const int y0 = static_cast<int>(std::floor(cy - rad - 1.0f));
    const int y1 = static_cast<int>(std::ceil(cy + rad + 1.0f));
    const float r2 = rad * rad;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            float dx = static_cast<float>(x) - cx;
            float dy = static_cast<float>(y) - cy;
            if (dx * dx + dy * dy <= r2) {
                BlendPx(img, x, y, r, g, b, a);
            }
        }
    }
}

void FillRoundedRect(std::vector<uint8_t>& img, float cx, float cy, float hw, float hh, float rad,
                     uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    const int x0 = static_cast<int>(std::floor(cx - hw - 1.0f));
    const int x1 = static_cast<int>(std::ceil(cx + hw + 1.0f));
    const int y0 = static_cast<int>(std::floor(cy - hh - 1.0f));
    const int y1 = static_cast<int>(std::ceil(cy + hh + 1.0f));
    const float ix = std::max(0.0f, hw - rad);
    const float iy = std::max(0.0f, hh - rad);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            float dx = std::max(0.0f, std::fabs(static_cast<float>(x) - cx) - ix);
            float dy = std::max(0.0f, std::fabs(static_cast<float>(y) - cy) - iy);
            if (dx * dx + dy * dy <= rad * rad) {
                BlendPx(img, x, y, r, g, b, a);
            }
        }
    }
}

// Draws an iconic Android Bugdroid mascot centered at (cx, cy) with overall height ~ 2 * size
void DrawBugdroid(std::vector<uint8_t>& img, float cx, float cy, float s) noexcept {
    // Crisp dark outline pass first (slightly larger), then Android Green #3DDC84 fill
    const uint8_t or_c = 14, og_c = 22, ob_c = 18;
    const uint8_t gr = 61, gg = 220, gb = 132;

    auto draw_silhouette = [&](float pad, uint8_t r, uint8_t g, uint8_t b) {
        const float head_cy = cy - 0.30f * s;
        const float head_r = 0.42f * s + pad;

        // Antennae
        int ant_t = std::max(2, static_cast<int>(std::round(0.065f * s + pad)));
        DrawLine(img,
                 static_cast<int>(cx - 0.19f * s), static_cast<int>(head_cy - 0.34f * s),
                 static_cast<int>(cx - 0.36f * s), static_cast<int>(head_cy - 0.64f * s),
                 r, g, b, 255, ant_t);
        DrawLine(img,
                 static_cast<int>(cx + 0.19f * s), static_cast<int>(head_cy - 0.34f * s),
                 static_cast<int>(cx + 0.36f * s), static_cast<int>(head_cy - 0.64f * s),
                 r, g, b, 255, ant_t);

        // Semi-circular dome head (y <= head_cy)
        const int hx0 = static_cast<int>(std::floor(cx - head_r - 1));
        const int hx1 = static_cast<int>(std::ceil(cx + head_r + 1));
        const int hy0 = static_cast<int>(std::floor(head_cy - head_r - 1));
        const int hy1 = static_cast<int>(std::ceil(head_cy + pad));
        for (int y = hy0; y <= hy1; ++y) {
            for (int x = hx0; x <= hx1; ++x) {
                float dx = static_cast<float>(x) - cx;
                float dy = static_cast<float>(y) - head_cy;
                if (dy <= pad && (dx * dx + dy * dy <= head_r * head_r)) {
                    BlendPx(img, x, y, r, g, b, 255);
                }
            }
        }

        // Torso (rounded bottom rectangle below a thin neck gap)
        FillRoundedRect(img, cx, cy + 0.22f * s, 0.42f * s + pad, 0.36f * s + pad,
                        0.10f * s + pad * 0.5f, r, g, b, 255);

        // Arms (rounded capsules on both sides)
        FillRoundedRect(img, cx - 0.58f * s, cy + 0.18f * s, 0.10f * s + pad, 0.28f * s + pad,
                        0.10f * s + pad, r, g, b, 255);
        FillRoundedRect(img, cx + 0.58f * s, cy + 0.18f * s, 0.10f * s + pad, 0.28f * s + pad,
                        0.10f * s + pad, r, g, b, 255);

        // Legs
        FillRoundedRect(img, cx - 0.18f * s, cy + 0.68f * s, 0.10f * s + pad, 0.20f * s + pad,
                        0.10f * s + pad, r, g, b, 255);
        FillRoundedRect(img, cx + 0.18f * s, cy + 0.68f * s, 0.10f * s + pad, 0.20f * s + pad,
                        0.10f * s + pad, r, g, b, 255);
    };

    draw_silhouette(std::max(2.0f, 0.055f * s), or_c, og_c, ob_c);
    draw_silhouette(0.0f, gr, gg, gb);

    // Thin dark neck separator line
    FillRect(img,
             static_cast<int>(cx - 0.43f * s),
             static_cast<int>(cy - 0.26f * s),
             static_cast<int>(0.86f * s),
             std::max(2, static_cast<int>(0.05f * s)),
             or_c, og_c, ob_c, 255);

    // Crisp bright white eyes
    const float head_cy = cy - 0.30f * s;
    FillCircle(img, cx - 0.18f * s, head_cy - 0.17f * s, std::max(2.0f, 0.055f * s), 255, 255, 255, 255);
    FillCircle(img, cx + 0.18f * s, head_cy - 0.17f * s, std::max(2.0f, 0.055f * s), 255, 255, 255, 255);
}

// Tiny 5x7 uppercase raster font for writing crisp labels directly onto UV template PNGs
void DrawTinyChar(std::vector<uint8_t>& img, int x, int y, char ch, int scale,
                  uint8_t r, uint8_t g, uint8_t b) noexcept {
    static constexpr struct { char c; uint8_t rows[5]; } kGlyphs[] = {
        {'A', {0x0E, 0x11, 0x1F, 0x11, 0x11}}, {'B', {0x1E, 0x11, 0x1E, 0x11, 0x1E}},
        {'C', {0x0F, 0x10, 0x10, 0x10, 0x0F}}, {'D', {0x1E, 0x11, 0x11, 0x11, 0x1E}},
        {'E', {0x1F, 0x10, 0x1E, 0x10, 0x1F}}, {'F', {0x1F, 0x10, 0x1E, 0x10, 0x10}},
        {'G', {0x0F, 0x10, 0x13, 0x11, 0x0F}}, {'H', {0x11, 0x11, 0x1F, 0x11, 0x11}},
        {'I', {0x0E, 0x04, 0x04, 0x04, 0x0E}}, {'J', {0x07, 0x02, 0x02, 0x12, 0x0C}},
        {'K', {0x11, 0x12, 0x1C, 0x12, 0x11}}, {'L', {0x10, 0x10, 0x10, 0x10, 0x1F}},
        {'M', {0x11, 0x1B, 0x15, 0x11, 0x11}}, {'N', {0x11, 0x19, 0x15, 0x13, 0x11}},
        {'O', {0x0E, 0x11, 0x11, 0x11, 0x0E}}, {'P', {0x1E, 0x11, 0x1E, 0x10, 0x10}},
        {'Q', {0x0E, 0x11, 0x15, 0x12, 0x0D}}, {'R', {0x1E, 0x11, 0x1E, 0x12, 0x11}},
        {'S', {0x0F, 0x10, 0x0E, 0x01, 0x1E}}, {'T', {0x1F, 0x04, 0x04, 0x04, 0x04}},
        {'U', {0x11, 0x11, 0x11, 0x11, 0x0E}}, {'V', {0x11, 0x11, 0x11, 0x0A, 0x04}},
        {'W', {0x11, 0x11, 0x15, 0x1B, 0x11}}, {'X', {0x11, 0x0A, 0x04, 0x0A, 0x11}},
        {'Y', {0x11, 0x0A, 0x04, 0x04, 0x04}}, {'Z', {0x1F, 0x02, 0x04, 0x08, 0x1F}},
        {'0', {0x0E, 0x13, 0x15, 0x19, 0x0E}}, {'1', {0x04, 0x0C, 0x04, 0x04, 0x0E}},
        {'2', {0x0E, 0x01, 0x0E, 0x10, 0x1F}}, {'3', {0x1E, 0x01, 0x0E, 0x01, 0x1E}},
        {'-', {0x00, 0x00, 0x1F, 0x00, 0x00}}, {':', {0x00, 0x04, 0x00, 0x04, 0x00}},
        {'/', {0x01, 0x02, 0x04, 0x08, 0x10}}, {'(', {0x02, 0x04, 0x04, 0x04, 0x02}},
        {')', {0x08, 0x04, 0x04, 0x04, 0x08}}, {'&', {0x0C, 0x12, 0x0C, 0x15, 0x0E}}
    };
    const char up = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    for (const auto& gl : kGlyphs) {
        if (gl.c == up) {
            for (int ry = 0; ry < 5; ++ry) {
                for (int rx = 0; rx < 5; ++rx) {
                    if ((gl.rows[ry] & (1u << (4 - rx))) != 0) {
                        FillRect(img, x + rx * scale, y + ry * scale, scale, scale, r, g, b, 240);
                    }
                }
            }
            return;
        }
    }
}

void DrawTinyText(std::vector<uint8_t>& img, int x, int y, const char* s, int scale,
                  uint8_t r, uint8_t g, uint8_t b) noexcept {
    int cx = x;
    for (; s && *s; ++s) {
        if (*s != ' ') {
            DrawTinyChar(img, cx, y, *s, scale, r, g, b);
        }
        cx += 6 * scale;
    }
}

std::string LowerExt(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return ext;
}

std::string CleanDisplayName(const fs::path& p) {
    std::string stem = p.stem().string();
    std::string out;
    out.reserve(stem.size());
    for (char c : stem) {
        if (c == '_' || c == '-') out.push_back(' ');
        else out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    if (out.size() > 22) {
        out.resize(22);
    }
    return out;
}

bool LoadBMPRGBA(const std::string& path, std::vector<uint8_t>& out, int& w, int& h) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint8_t hdr[54]{};
    ifs.read(reinterpret_cast<char*>(hdr), 54);
    if (ifs.gcount() != 54 || hdr[0] != 'B' || hdr[1] != 'M') return false;

    auto u32 = [&](int off) -> uint32_t {
        return static_cast<uint32_t>(hdr[off]) |
               (static_cast<uint32_t>(hdr[off + 1]) << 8) |
               (static_cast<uint32_t>(hdr[off + 2]) << 16) |
               (static_cast<uint32_t>(hdr[off + 3]) << 24);
    };
    auto i32 = [&](int off) -> int32_t {
        return static_cast<int32_t>(u32(off));
    };

    const uint32_t data_off = u32(10);
    const int32_t bw = i32(18);
    const int32_t bh = i32(22);
    const uint16_t bpp = static_cast<uint16_t>(hdr[28] | (hdr[29] << 8));
    const uint32_t comp = u32(30);
    if (bw <= 0 || bw > 4096 || std::abs(bh) == 0 || std::abs(bh) > 4096) return false;
    if ((bpp != 24 && bpp != 32) || (comp != 0 && comp != 3)) return false;

    const bool top_down = (bh < 0);
    w = bw;
    h = std::abs(bh);
    const int bytes_pp = bpp / 8;
    const size_t row_stride = ((static_cast<size_t>(w) * static_cast<size_t>(bytes_pp) + 3u) & ~3u);

    ifs.seekg(static_cast<std::streamoff>(data_off), std::ios::beg);
    std::vector<uint8_t> row(row_stride);
    out.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 255);

    for (int y = 0; y < h; ++y) {
        ifs.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(row_stride));
        if (!ifs) return false;
        const int dst_y = top_down ? y : (h - 1 - y);
        for (int x = 0; x < w; ++x) {
            const size_t s = static_cast<size_t>(x * bytes_pp);
            const size_t d = static_cast<size_t>((dst_y * w + x) * 4);
            out[d + 0] = row[s + 2];
            out[d + 1] = row[s + 1];
            out[d + 2] = row[s + 0];
            out[d + 3] = (bytes_pp == 4) ? row[s + 3] : 255;
        }
    }
    return true;
}

bool LoadTGARGBA(const std::string& path, std::vector<uint8_t>& out, int& w, int& h) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint8_t hdr[18]{};
    ifs.read(reinterpret_cast<char*>(hdr), 18);
    if (ifs.gcount() != 18 || hdr[2] != 2) return false; // Uncompressed truecolor TGA

    const int id_len = hdr[0];
    w = static_cast<int>(hdr[12] | (hdr[13] << 8));
    h = static_cast<int>(hdr[14] | (hdr[15] << 8));
    const int bpp = hdr[16];
    const bool top_down = (hdr[17] & 0x20) != 0;
    if (w <= 0 || w > 4096 || h <= 0 || h > 4096 || (bpp != 24 && bpp != 32)) return false;

    if (id_len > 0) {
        ifs.seekg(id_len, std::ios::cur);
    }
    const int bytes_pp = bpp / 8;
    std::vector<uint8_t> raw(static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(bytes_pp));
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!ifs) return false;

    out.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 255);
    for (int y = 0; y < h; ++y) {
        const int dst_y = top_down ? y : (h - 1 - y);
        for (int x = 0; x < w; ++x) {
            const size_t s = static_cast<size_t>((y * w + x) * bytes_pp);
            const size_t d = static_cast<size_t>((dst_y * w + x) * 4);
            out[d + 0] = raw[s + 2];
            out[d + 1] = raw[s + 1];
            out[d + 2] = raw[s + 0];
            out[d + 3] = (bytes_pp == 4) ? raw[s + 3] : 255;
        }
    }
    return true;
}

bool SaveBMPRGBA(const std::string& path, const uint8_t* rgba, int w, int h) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    const uint32_t img_bytes = static_cast<uint32_t>(w * h * 4);
    const uint32_t file_size = 54u + img_bytes;
    uint8_t hdr[54]{};
    hdr[0] = 'B'; hdr[1] = 'M';
    auto put32 = [&](int off, uint32_t v) {
        hdr[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        hdr[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        hdr[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        hdr[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    put32(2, file_size);
    put32(10, 54u);
    put32(14, 40u);
    put32(18, static_cast<uint32_t>(w));
    put32(22, static_cast<uint32_t>(-h)); // Top-down
    hdr[26] = 1;
    hdr[28] = 32;
    put32(34, img_bytes);
    ofs.write(reinterpret_cast<const char*>(hdr), 54);

    std::vector<uint8_t> row(static_cast<size_t>(w) * 4u);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t s = static_cast<size_t>((y * w + x) * 4);
            row[static_cast<size_t>(x * 4 + 0)] = rgba[s + 2];
            row[static_cast<size_t>(x * 4 + 1)] = rgba[s + 1];
            row[static_cast<size_t>(x * 4 + 2)] = rgba[s + 0];
            row[static_cast<size_t>(x * 4 + 3)] = rgba[s + 3];
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
    return static_cast<bool>(ofs);
}

#if defined(RL_HAS_LIBPNG) && RL_HAS_LIBPNG
bool LoadPNGRGBA(const std::string& path, std::vector<uint8_t>& out, int& w, int& h) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    uint8_t sig[8]{};
    if (std::fread(sig, 1, 8, fp) != 8 || png_sig_cmp(sig, 0, 8) != 0) {
        std::fclose(fp);
        return false;
    }

    png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png_ptr) { std::fclose(fp); return false; }
    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) {
        png_destroy_read_struct(&png_ptr, nullptr, nullptr);
        std::fclose(fp);
        return false;
    }
    if (setjmp(png_jmpbuf(png_ptr))) {
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        std::fclose(fp);
        return false;
    }

    png_init_io(png_ptr, fp);
    png_set_sig_bytes(png_ptr, 8);
    png_read_info(png_ptr, info_ptr);

    png_uint_32 pw = png_get_image_width(png_ptr, info_ptr);
    png_uint_32 ph = png_get_image_height(png_ptr, info_ptr);
    const int color_type = png_get_color_type(png_ptr, info_ptr);
    const int bit_depth = png_get_bit_depth(png_ptr, info_ptr);
    if (pw == 0 || pw > 4096 || ph == 0 || ph > 4096) {
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        std::fclose(fp);
        return false;
    }

    if (bit_depth == 16) png_set_strip_16(png_ptr);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png_ptr);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png_ptr);
    if (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png_ptr);
    if (color_type == PNG_COLOR_TYPE_RGB ||
        color_type == PNG_COLOR_TYPE_GRAY ||
        color_type == PNG_COLOR_TYPE_PALETTE) {
        png_set_filler(png_ptr, 0xFF, PNG_FILLER_AFTER);
    }
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
        png_set_gray_to_rgb(png_ptr);
    }
    png_read_update_info(png_ptr, info_ptr);

    w = static_cast<int>(pw);
    h = static_cast<int>(ph);
    out.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 255);
    std::vector<png_bytep> rows(static_cast<size_t>(h));
    for (int y = 0; y < h; ++y) {
        rows[static_cast<size_t>(y)] = out.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
    }
    png_read_image(png_ptr, rows.data());
    png_read_end(png_ptr, nullptr);
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    std::fclose(fp);
    return true;
}

bool SavePNGRGBA(const std::string& path, const uint8_t* rgba, int w, int h) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png_ptr) { std::fclose(fp); return false; }
    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) {
        png_destroy_write_struct(&png_ptr, nullptr);
        std::fclose(fp);
        return false;
    }
    if (setjmp(png_jmpbuf(png_ptr))) {
        png_destroy_write_struct(&png_ptr, &info_ptr);
        std::fclose(fp);
        return false;
    }

    png_init_io(png_ptr, fp);
    png_set_IHDR(png_ptr, info_ptr, static_cast<png_uint_32>(w), static_cast<png_uint_32>(h),
                 8, PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png_ptr, info_ptr);

    std::vector<png_const_bytep> rows(static_cast<size_t>(h));
    for (int y = 0; y < h; ++y) {
        rows[static_cast<size_t>(y)] = rgba + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
    }
    png_write_image(png_ptr, const_cast<png_bytepp>(rows.data()));
    png_write_end(png_ptr, nullptr);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    std::fclose(fp);
    return true;
}
#endif

} // namespace

DecalManager::~DecalManager() {
    ShutdownGL();
}

void DecalManager::BuildBuiltinDecalRGBA(int builtin_index, std::vector<uint8_t>& out_rgba) {
    out_rgba.assign(static_cast<size_t>(kTex) * static_cast<size_t>(kTex) * 4u, 0);

    switch (builtin_index) {
    case 1: {
        // RACING STRIPES (monochrome white -> tinted by accent color)
        // Top-Left (Hood & Roof): twin central stripes
        FillRect(out_rgba, 102, 10, 18, 236, 255, 255, 255, 245);
        FillRect(out_rgba, 136, 10, 18, 236, 255, 255, 255, 245);
        FillRect(out_rgba, 94, 10, 4, 236, 255, 255, 255, 200);
        FillRect(out_rgba, 158, 10, 4, 236, 255, 255, 255, 200);
        // Bottom-Left & Bottom-Right (Side rocker stripes)
        FillRect(out_rgba, 12, 392, 232, 16, 255, 255, 255, 235);
        FillRect(out_rgba, 12, 414, 232, 6, 255, 255, 255, 190);
        FillRect(out_rgba, 268, 392, 232, 16, 255, 255, 255, 235);
        FillRect(out_rgba, 268, 414, 232, 6, 255, 255, 255, 190);
        // Front / Rear / Wing matching twin stripes
        FillRect(out_rgba, 362, 14, 18, 230, 255, 255, 255, 240);
        FillRect(out_rgba, 392, 14, 18, 230, 255, 255, 255, 240);
        break;
    }
    case 2: {
        // FLAMES (monochrome white -> tinted by accent color)
        // Sweeping hot-rod flames on Top (Hood) & both Sides
        for (int y = 14; y < 220; ++y) {
            float fy = static_cast<float>(y - 14) / 206.0f;
            float wave = 0.5f + 0.5f * std::sin(fy * 19.0f);
            float half_w = (1.0f - fy * 0.85f) * 95.0f * (0.55f + 0.45f * wave);
            int x0 = static_cast<int>(128.0f - half_w);
            int x1 = static_cast<int>(128.0f + half_w);
            for (int x = x0; x <= x1; ++x) {
                float dx = std::fabs(static_cast<float>(x) - 128.0f) / std::max(1.0f, half_w);
                float tip = std::sin(dx * 12.0f + fy * 6.0f);
                if (fy < 0.35f || tip > (fy - 0.35f) * 1.3f) {
                    SetPx(out_rgba, x, y, 255, 255, 255, 245);
                }
            }
        }
        // Left & Right side flames sweeping from nose backward
        for (int s = 0; s < 2; ++s) {
            const bool is_left = (s == 0);
            for (int i = 0; i < 220; ++i) {
                float fi = static_cast<float>(i) / 220.0f;
                int x = is_left ? (244 - i) : (268 + i);
                for (int dy = -68; dy <= 68; ++dy) {
                    float ny = static_cast<float>(dy) / 68.0f;
                    float licks = std::sin(ny * 9.5f + fi * 4.0f) * 0.35f + 0.5f;
                    if (fi < 0.25f || (1.0f - fi) > std::fabs(ny) * 0.65f + (1.0f - licks) * 0.45f) {
                        SetPx(out_rgba, x, 396 + dy, 255, 255, 255, 240);
                    }
                }
            }
        }
        // Wing accent
        FillRect(out_rgba, 272, 180, 224, 56, 255, 255, 255, 210);
        break;
    }
    case 3: {
        // LIGHTNING (jagged electric bolts on hood, roof, and both sides)
        auto draw_bolt = [&](int x0, int y0, int x1, int y1, int segs, float jitter, int thick) {
            int px = x0, py = y0;
            for (int i = 1; i <= segs; ++i) {
                float t = static_cast<float>(i) / static_cast<float>(segs);
                int nx = static_cast<int>(x0 + (x1 - x0) * t);
                int ny = static_cast<int>(y0 + (y1 - y0) * t);
                if (i < segs) {
                    int off = ((i % 2 == 0) ? 1 : -1) * static_cast<int>(jitter);
                    if (std::abs(x1 - x0) > std::abs(y1 - y0)) ny += off;
                    else nx += off;
                }
                DrawLine(out_rgba, px, py, nx, ny, 255, 255, 255, 255, thick);
                px = nx; py = ny;
            }
        };
        draw_bolt(128, 18, 128, 238, 7, 26.0f, 8);
        draw_bolt(74, 28, 96, 218, 6, 16.0f, 5);
        draw_bolt(182, 28, 160, 218, 6, 16.0f, 5);
        draw_bolt(242, 384, 18, 396, 8, 22.0f, 7);
        draw_bolt(270, 384, 494, 396, 8, 22.0f, 7);
        draw_bolt(274, 212, 494, 212, 6, 12.0f, 6);
        break;
    }
    case 4: {
        // CYBER GRID (futuristic glowing grid lines across all painted zones)
        for (int i = 0; i < kTex; i += 24) {
            FillRect(out_rgba, i, 0, 3, kTex, 255, 255, 255, 225);
            FillRect(out_rgba, 0, i, kTex, 3, 255, 255, 255, 225);
        }
        // Brighter diagonal highlight lines
        DrawLine(out_rgba, 16, 16, 240, 240, 255, 255, 255, 255, 4);
        DrawLine(out_rgba, 240, 16, 16, 240, 255, 255, 255, 255, 4);
        break;
    }
    case 5: {
        // BUGDROID SPECIAL (full-color Android Green Bugdroid + sleek white/green accents!)
        // Sleek dark-charcoal racing band under Bugdroid on Top (Hood & Roof)
        FillRect(out_rgba, 68, 14, 120, 230, 16, 22, 24, 185);
        FillRect(out_rgba, 62, 14, 6, 230, 61, 220, 132, 245);
        FillRect(out_rgba, 188, 14, 6, 230, 61, 220, 132, 245);

        // Big crisp Bugdroid centered cleanly on the Hood + mini badge on the Roof!
        DrawBugdroid(out_rgba, 128.0f, 84.0f, 52.0f);
        DrawBugdroid(out_rgba, 128.0f, 160.0f, 18.0f);

        // Left & Right side sleek green rocker stripes + door-aligned Bugdroid emblems!
        FillRect(out_rgba, 14, 466, 228, 10, 61, 220, 132, 240);
        FillRect(out_rgba, 14, 478, 228, 4, 245, 250, 255, 220);
        DrawBugdroid(out_rgba, 128.0f, 434.0f, 30.0f);

        FillRect(out_rgba, 270, 466, 228, 10, 61, 220, 132, 240);
        FillRect(out_rgba, 270, 478, 228, 4, 245, 250, 255, 220);
        DrawBugdroid(out_rgba, 384.0f, 434.0f, 30.0f);

        // Front / Rear / Wing green accent bars + mini wing Bugdroid
        FillRect(out_rgba, 274, 20, 220, 10, 61, 220, 132, 235);
        FillRect(out_rgba, 274, 116, 220, 10, 61, 220, 132, 235);
        FillRect(out_rgba, 274, 184, 220, 56, 16, 22, 24, 200);
        FillRect(out_rgba, 274, 182, 220, 6, 61, 220, 132, 255);
        FillRect(out_rgba, 274, 238, 220, 6, 61, 220, 132, 255);
        DrawBugdroid(out_rgba, 384.0f, 212.0f, 20.0f);
        break;
    }
    default:
        break;
    }
}

bool DecalManager::LoadImageRGBA(const std::string& path,
                                 std::vector<uint8_t>& out_rgba,
                                 int& out_w,
                                 int& out_h) {
    const std::string ext = LowerExt(fs::path(path));
#if defined(RL_HAS_LIBPNG) && RL_HAS_LIBPNG
    if (ext == ".png") {
        return LoadPNGRGBA(path, out_rgba, out_w, out_h);
    }
#endif
    if (ext == ".bmp") {
        return LoadBMPRGBA(path, out_rgba, out_w, out_h);
    }
    if (ext == ".tga") {
        return LoadTGARGBA(path, out_rgba, out_w, out_h);
    }
    return false;
}

bool DecalManager::SaveImageRGBA(const std::string& path,
                                 const uint8_t* rgba,
                                 int w,
                                 int h) {
    const std::string ext = LowerExt(fs::path(path));
#if defined(RL_HAS_LIBPNG) && RL_HAS_LIBPNG
    if (ext == ".png") {
        return SavePNGRGBA(path, rgba, w, h);
    }
#endif
    return SaveBMPRGBA(path, rgba, w, h);
}

int DecalManager::ExportAllTemplates(const std::string& decals_root) {
    std::error_code ec;
    const fs::path root(decals_root);
    const fs::path tmpl_dir = root / "templates";
    const fs::path custom_dir = root / "custom";
    fs::create_directories(tmpl_dir, ec);
    fs::create_directories(custom_dir, ec);

    int exported = 0;
#if defined(RL_HAS_LIBPNG) && RL_HAS_LIBPNG
    const char* ext = ".png";
#else
    const char* ext = ".bmp";
#endif

    for (size_t b = 0; b < cosmetics::NUM_CAR_BODIES; ++b) {
        const auto body = static_cast<CarBodyId>(b);
        const MeshData mesh = mesh_gen::GenerateCarBody(body);

        std::vector<uint8_t> img(static_cast<size_t>(kTex) * static_cast<size_t>(kTex) * 4u, 0);
        // Dark translucent blueprint background
        FillRect(img, 0, 0, kTex, kTex, 18, 24, 34, 255);

        // Subtle 32px guide grid
        for (int g = 0; g < kTex; g += 32) {
            FillRect(img, g, 0, 1, kTex, 36, 46, 62, 255);
            FillRect(img, 0, g, kTex, 1, 36, 46, 62, 255);
        }

        // 4 crystal-clear labeled quadrant boxes
        DrawRectOutlinePx(img, 14, 14, 228, 228, 2, 56, 198, 255, 255);  // Top-Left: TOP
        DrawRectOutlinePx(img, 14, 270, 228, 228, 2, 72, 232, 138, 255); // Bot-Left: LEFT
        DrawRectOutlinePx(img, 270, 270, 228, 228, 2, 255, 162, 64, 255);// Bot-Right: RIGHT
        DrawRectOutlinePx(img, 270, 14, 228, 70, 2, 255, 232, 86, 255);  // Top-Right: FRONT
        DrawRectOutlinePx(img, 270, 96, 228, 70, 2, 255, 118, 152, 255); // Top-Right: REAR
        DrawRectOutlinePx(img, 270, 178, 228, 64, 2, 196, 132, 255, 255);// Top-Right: WING

        // Rasterize exact UV wireframe of every painted triangle of this car!
        for (size_t idx = 0; idx + 2 < mesh.indices.size(); idx += 3) {
            const MeshVertex& v0 = mesh.vertices[mesh.indices[idx + 0]];
            const MeshVertex& v1 = mesh.vertices[mesh.indices[idx + 1]];
            const MeshVertex& v2 = mesh.vertices[mesh.indices[idx + 2]];
            if (v0.u < 0.0f || v1.u < 0.0f || v2.u < 0.0f) {
                continue;
            }
            auto to_px = [](float uv) noexcept {
                return std::clamp(static_cast<int>(std::round(uv * static_cast<float>(kTex - 1))), 0, kTex - 1);
            };
            const int x0 = to_px(v0.u), y0 = to_px(v0.v);
            const int x1 = to_px(v1.u), y1 = to_px(v1.v);
            const int x2 = to_px(v2.u), y2 = to_px(v2.v);
            DrawLine(img, x0, y0, x1, y1, 220, 240, 255, 235, 1);
            DrawLine(img, x1, y1, x2, y2, 220, 240, 255, 235, 1);
            DrawLine(img, x2, y2, x0, y0, 220, 240, 255, 235, 1);
        }

        // Labels on top of wireframe
        DrawTinyText(img, 20, 20, "TOP: HOOD & ROOF", 2, 90, 220, 255);
        DrawTinyText(img, 20, 34, "(NOSE UP)", 1, 180, 220, 255);
        DrawTinyText(img, 20, 276, "LEFT SIDE", 2, 96, 240, 156);
        DrawTinyText(img, 276, 276, "RIGHT SIDE", 2, 255, 184, 96);
        DrawTinyText(img, 276, 20, "FRONT", 2, 255, 238, 120);
        DrawTinyText(img, 276, 102, "REAR", 2, 255, 148, 176);
        DrawTinyText(img, 276, 184, "WING / SPOILER", 2, 214, 160, 255);
        DrawTinyText(img, 18, 488, cosmetics::BodyName(body), 2, 255, 255, 255);

        const fs::path out_path = tmpl_dir / (std::string("template_") + cosmetics::BodySlug(body) + ext);
        if (SaveImageRGBA(out_path.string(), img.data(), kTex, kTex)) {
            ++exported;
        }
    }

    // Also export a ready-to-edit custom Bugdroid starter PNG in decals/custom/ if not present
    const fs::path starter_path = custom_dir / (std::string("takumi_bugdroid") + ext);
    if (!fs::exists(starter_path, ec)) {
        std::vector<uint8_t> bugdroid_rgba;
        BuildBuiltinDecalRGBA(5, bugdroid_rgba);
        SaveImageRGBA(starter_path.string(), bugdroid_rgba.data(), kTex, kTex);
    }

    // Write a short guide in Portuguese explaining how to paint custom decals
    const fs::path guide_path = root / "README_DECALS.txt";
    if (std::ofstream ofs(guide_path); ofs) {
        ofs << "=== COMO CRIAR ADESIVOS PERSONALIZADOS (CUSTOM DECALS) ===\n\n"
            << "1. Abra o gabarito do seu carro em decals/templates/ (ex: template_takumi_rxt.png)\n"
            << "   no GIMP, Krita, Photopea ou qualquer editor de imagem com suporte a transparencia (RGBA).\n\n"
            << "2. Mapa dos 4 quadrantes (512x512 px):\n"
            << "   - Superior Esquerdo : CAPO & TETO (frente do carro apontando PARA CIMA)\n"
            << "   - Inferior Esquerdo : LATERAL ESQUERDA (frente apontando para a direita)\n"
            << "   - Inferior Direito  : LATERAL DIREITA  (frente apontando para a esquerda)\n"
            << "   - Superior Direito  : FRENTE (topo), TRASEIRA (meio), AEROFOLIO/WING (baixo)\n\n"
            << "3. Crie uma nova camada TRANSPARENTE por cima do gabarito e desenhe seu adesivo!\n"
            << "   - Areas com Alpha = 0 (transparentes) mostram a pintura do carro por baixo.\n"
            << "   - Areas pintadas (Alpha > 0) aparecem com as cores exatas da sua arte!\n\n"
            << "4. Oculte a camada do gabarito e exporte como PNG (ou BMP/TGA 24/32-bit) na pasta:\n"
            << "   decals/custom/   (ex: decals/custom/meu_bugdroid.png)\n\n"
            << "5. Dentro do jogo, abra a GARAGE e clique em 'RELOAD CUSTOM DECALS' — seu adesivo\n"
            << "   aparece na hora no carro 3D girando!\n";
    }

    return exported;
}

GLuint DecalManager::UploadRGBA(const uint8_t* rgba, int w, int h) noexcept {
    if (!gl::IsLoaded() || !rgba || w <= 0 || h <= 0) {
        return 0;
    }
    GLuint tex = 0;
    gl::GenTextures(1, &tex);
    if (tex == 0) {
        return 0;
    }
    gl::BindTexture(GL_TEXTURE_2D, tex);
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    gl::TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    gl::GenerateMipmap(GL_TEXTURE_2D);
    gl::BindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

bool DecalManager::InitializeGL(const std::string& decals_root) {
    ShutdownGL();
    decals_root_ = decals_root;

    // Ensure templates & starter custom decal exist on disk for the user
    ExportAllTemplates(decals_root_);

    // Index 0: NONE
    entries_.push_back({"NONE", "", 0, false, false});

    // Indices 1..5: Built-in procedural decals
    static constexpr std::array<std::pair<const char*, bool>, 5> kBuiltins = {{
        {"RACING STRIPES", true},
        {"FLAMES",         true},
        {"LIGHTNING",      true},
        {"CYBER GRID",     true},
        {"BUGDROID",       false}
    }};

    std::vector<uint8_t> rgba;
    for (int i = 0; i < 5; ++i) {
        BuildBuiltinDecalRGBA(i + 1, rgba);
        GLuint tex = UploadRGBA(rgba.data(), kTex, kTex);
        entries_.push_back({
            kBuiltins[static_cast<size_t>(i)].first,
            "",
            tex,
            kBuiltins[static_cast<size_t>(i)].second,
            false
        });
    }

    ReloadCustomDecals();
    return true;
}

void DecalManager::DestroyCustomTextures() noexcept {
    while (entries_.size() > cosmetics::NUM_BUILTIN_DECALS) {
        if (entries_.back().tex_id != 0 && gl::IsLoaded()) {
            gl::DeleteTextures(1, &entries_.back().tex_id);
        }
        entries_.pop_back();
    }
}

void DecalManager::ShutdownGL() noexcept {
    if (gl::IsLoaded()) {
        for (auto& e : entries_) {
            if (e.tex_id != 0) {
                gl::DeleteTextures(1, &e.tex_id);
                e.tex_id = 0;
            }
        }
    }
    entries_.clear();
}

int DecalManager::ReloadCustomDecals() {
    DestroyCustomTextures();

    std::error_code ec;
    const fs::path custom_dir = fs::path(decals_root_) / "custom";
    if (!fs::exists(custom_dir, ec) || !fs::is_directory(custom_dir, ec)) {
        return 0;
    }

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(custom_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string ext = LowerExt(entry.path());
        if (ext == ".png" || ext == ".bmp" || ext == ".tga") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    int loaded = 0;
    for (const auto& f : files) {
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        if (!LoadImageRGBA(f.string(), rgba, w, h)) {
            std::fprintf(stderr, "[DecalManager] Skipping unreadable decal: %s\n", f.string().c_str());
            continue;
        }
        GLuint tex = UploadRGBA(rgba.data(), w, h);
        if (tex == 0) {
            continue;
        }
        DecalEntry de{};
        de.display_name = "CUSTOM: " + CleanDisplayName(f);
        de.filename = f.filename().string();
        de.tex_id = tex;
        de.tint_with_accent = false;
        de.is_custom = true;
        entries_.push_back(std::move(de));
        ++loaded;
    }
    return loaded;
}

const DecalEntry& DecalManager::Get(int index) const noexcept {
    if (index >= 0 && index < static_cast<int>(entries_.size())) {
        return entries_[static_cast<size_t>(index)];
    }
    return empty_entry_;
}

int DecalManager::FindByFilename(const char* filename) const noexcept {
    if (!filename || filename[0] == '\0') {
        return -1;
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].is_custom && entries_[i].filename == filename) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

int DecalManager::CustomCount() const noexcept {
    return std::max(0, static_cast<int>(entries_.size()) - static_cast<int>(cosmetics::NUM_BUILTIN_DECALS));
}

} // namespace rl
