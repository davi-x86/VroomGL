#include "ui/procedural_art.hpp"
#include "ui/bitmap_font.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace rl::ProceduralArt {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Color4 {
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    float a = 1.0f;
};

struct TriCanvas {
    BitmapFont* font = nullptr;
    std::vector<uint8_t>* rgba = nullptr;
    int img_size = 0;
    float cx = 0.0f;
    float cy = 0.0f;
    float radius = 1.0f;
    float alpha = 1.0f;

    Vec2 Map(float nx, float ny) const noexcept {
        return {cx + nx * radius, cy + ny * radius};
    }

    void Tri(float nx0, float ny0,
             float nx1, float ny1,
             float nx2, float ny2,
             Color4 col) const noexcept {
        const float a = std::clamp(col.a * alpha, 0.0f, 1.0f);
        if (a <= 0.0f) {
            return;
        }
        const Vec2 p0 = Map(nx0, ny0);
        const Vec2 p1 = Map(nx1, ny1);
        const Vec2 p2 = Map(nx2, ny2);
        if (font != nullptr) {
            font->DrawTriangle(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y,
                               col.r, col.g, col.b, a);
        } else if (rgba != nullptr && img_size > 0) {
            RasterizeTri(p0, p1, p2, {col.r, col.g, col.b, a});
        }
    }

    void Quad(Vec2 p0, Vec2 p1, Vec2 p2, Vec2 p3, Color4 col) const noexcept {
        Tri(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, col);
        Tri(p0.x, p0.y, p2.x, p2.y, p3.x, p3.y, col);
    }

    void ThickSegment(Vec2 a, Vec2 b, float half_w, Color4 col) const noexcept {
        const float dx = b.x - a.x;
        const float dy = b.y - a.y;
        const float len = std::sqrt(dx * dx + dy * dy);
        if (len < 1e-5f) {
            return;
        }
        const float nx = (-dy / len) * half_w;
        const float ny = (dx / len) * half_w;
        Quad({a.x + nx, a.y + ny},
             {b.x + nx, b.y + ny},
             {b.x - nx, b.y - ny},
             {a.x - nx, a.y - ny},
             col);
    }

    void Polygon(const Vec2* pts, int count, Color4 col, Vec2 center = {0.0f, 0.0f}) const noexcept {
        if (count < 3) {
            return;
        }
        for (int i = 0; i < count; ++i) {
            const Vec2& p0 = pts[i];
            const Vec2& p1 = pts[(i + 1) % count];
            Tri(center.x, center.y, p0.x, p0.y, p1.x, p1.y, col);
        }
    }

    void RegularPoly(float ncx, float ncy, float r, int sides, float rot_rad, Color4 col) const noexcept {
        if (sides < 3) {
            return;
        }
        const float step = (2.0f * kPi) / static_cast<float>(sides);
        for (int i = 0; i < sides; ++i) {
            const float a0 = rot_rad + step * static_cast<float>(i);
            const float a1 = rot_rad + step * static_cast<float>(i + 1);
            Tri(ncx, ncy,
                ncx + r * std::cos(a0), ncy + r * std::sin(a0),
                ncx + r * std::cos(a1), ncy + r * std::sin(a1),
                col);
        }
    }

    void Ring(float ncx, float ncy, float r_in, float r_out, int sides,
              float start_rad, float sweep_rad, Color4 col) const noexcept {
        if (sides < 1) {
            return;
        }
        const float step = sweep_rad / static_cast<float>(sides);
        for (int i = 0; i < sides; ++i) {
            const float a0 = start_rad + step * static_cast<float>(i);
            const float a1 = start_rad + step * static_cast<float>(i + 1);
            const float c0 = std::cos(a0);
            const float s0 = std::sin(a0);
            const float c1 = std::cos(a1);
            const float s1 = std::sin(a1);
            Quad({ncx + r_in * c0, ncy + r_in * s0},
                 {ncx + r_out * c0, ncy + r_out * s0},
                 {ncx + r_out * c1, ncy + r_out * s1},
                 {ncx + r_in * c1, ncy + r_in * s1},
                 col);
        }
    }

    void Star4(float ncx, float ncy, float r_outer, float r_inner, Color4 col) const noexcept {
        std::array<Vec2, 8> pts{};
        for (int i = 0; i < 8; ++i) {
            const float ang = -kPi * 0.5f + static_cast<float>(i) * (kPi * 0.25f);
            const float rad = (i % 2 == 0) ? r_outer : r_inner;
            pts[static_cast<size_t>(i)] = {ncx + rad * std::cos(ang), ncy + rad * std::sin(ang)};
        }
        Polygon(pts.data(), 8, col, {ncx, ncy});
    }

private:
    void RasterizeTri(Vec2 p0, Vec2 p1, Vec2 p2, Color4 col) const noexcept {
        float area = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
        if (std::fabs(area) < 1e-6f) {
            return;
        }
        if (area < 0.0f) {
            std::swap(p1, p2);
        }

        const int min_x = std::max(0, static_cast<int>(std::floor(std::min({p0.x, p1.x, p2.x}))));
        const int max_x = std::min(img_size - 1, static_cast<int>(std::ceil(std::max({p0.x, p1.x, p2.x}))));
        const int min_y = std::max(0, static_cast<int>(std::floor(std::min({p0.y, p1.y, p2.y}))));
        const int max_y = std::min(img_size - 1, static_cast<int>(std::ceil(std::max({p0.y, p1.y, p2.y}))));

        const float sr = std::clamp(col.r, 0.0f, 1.0f);
        const float sg = std::clamp(col.g, 0.0f, 1.0f);
        const float sb = std::clamp(col.b, 0.0f, 1.0f);
        const float sa = std::clamp(col.a, 0.0f, 1.0f);

        for (int y = min_y; y <= max_y; ++y) {
            const float py = static_cast<float>(y) + 0.5f;
            for (int x = min_x; x <= max_x; ++x) {
                const float px = static_cast<float>(x) + 0.5f;
                const float e0 = (p1.x - p0.x) * (py - p0.y) - (p1.y - p0.y) * (px - p0.x);
                const float e1 = (p2.x - p1.x) * (py - p1.y) - (p2.y - p1.y) * (px - p1.x);
                const float e2 = (p0.x - p2.x) * (py - p2.y) - (p0.y - p2.y) * (px - p2.x);
                if (e0 < -1e-4f || e1 < -1e-4f || e2 < -1e-4f) {
                    continue;
                }
                const size_t off = static_cast<size_t>((y * img_size + x) * 4);
                const float dr = static_cast<float>((*rgba)[off + 0]) / 255.0f;
                const float dg = static_cast<float>((*rgba)[off + 1]) / 255.0f;
                const float db = static_cast<float>((*rgba)[off + 2]) / 255.0f;
                const float da = static_cast<float>((*rgba)[off + 3]) / 255.0f;

                const float inv_sa = 1.0f - sa;
                const float out_a = sa + da * inv_sa;
                if (out_a <= 1e-6f) {
                    continue;
                }
                const float out_r = (sr * sa + dr * da * inv_sa) / out_a;
                const float out_g = (sg * sa + dg * da * inv_sa) / out_a;
                const float out_b = (sb * sa + db * da * inv_sa) / out_a;

                (*rgba)[off + 0] = static_cast<uint8_t>(std::clamp(out_r * 255.0f + 0.5f, 0.0f, 255.0f));
                (*rgba)[off + 1] = static_cast<uint8_t>(std::clamp(out_g * 255.0f + 0.5f, 0.0f, 255.0f));
                (*rgba)[off + 2] = static_cast<uint8_t>(std::clamp(out_b * 255.0f + 0.5f, 0.0f, 255.0f));
                (*rgba)[off + 3] = static_cast<uint8_t>(std::clamp(out_a * 255.0f + 0.5f, 0.0f, 255.0f));
            }
        }
    }
};

void DrawShieldPoly(const TriCanvas& c, float sx, float sy, Color4 col) noexcept {
    const std::array<Vec2, 8> pts{{
        { 0.00f * sx, -0.82f * sy},
        { 0.62f * sx, -0.64f * sy},
        { 0.60f * sx,  0.04f * sy},
        { 0.40f * sx,  0.52f * sy},
        { 0.00f * sx,  0.86f * sy},
        {-0.40f * sx,  0.52f * sy},
        {-0.60f * sx,  0.04f * sy},
        {-0.62f * sx, -0.64f * sy},
    }};
    c.Polygon(pts.data(), static_cast<int>(pts.size()), col, {0.0f, 0.0f});
}

void DrawEpicSaveMedal(const TriCanvas& c) noexcept {
    const Color4 cyan_wing{0.18f, 0.84f, 1.00f, 1.0f};
    const Color4 ice_tip{0.72f, 0.96f, 1.00f, 1.0f};
    const Color4 gold_border{1.00f, 0.82f, 0.22f, 1.0f};
    const Color4 deep_blue{0.08f, 0.30f, 0.68f, 1.0f};
    const Color4 core_cyan{0.16f, 0.74f, 0.96f, 1.0f};
    const Color4 highlight{0.88f, 0.98f, 1.00f, 0.52f};

    // Radial wings (left & right, 3 blades each)
    for (int side = -1; side <= 1; side += 2) {
        const float s = static_cast<float>(side);
        c.Tri(0.35f * s, -0.44f, 0.98f * s, -0.62f, 0.50f * s, -0.18f, cyan_wing);
        c.Tri(0.68f * s, -0.53f, 0.98f * s, -0.62f, 0.82f * s, -0.34f, ice_tip);

        c.Tri(0.38f * s, -0.16f, 0.96f * s, -0.22f, 0.44f * s,  0.12f, cyan_wing);
        c.Tri(0.66f * s, -0.19f, 0.96f * s, -0.22f, 0.78f * s, -0.02f, ice_tip);

        c.Tri(0.32f * s,  0.14f, 0.84f * s,  0.22f, 0.26f * s,  0.42f, cyan_wing);
    }

    // Layered shield polygon
    DrawShieldPoly(c, 1.04f, 1.04f, gold_border);
    DrawShieldPoly(c, 0.86f, 0.86f, deep_blue);
    DrawShieldPoly(c, 0.68f, 0.68f, core_cyan);

    // Inner diagonal specular highlight
    c.Tri(-0.40f, -0.40f, 0.16f, -0.48f, -0.32f, 0.22f, highlight);
    // Central diamond crest
    c.Star4(0.0f, -0.04f, 0.30f, 0.11f, gold_border);
    c.Star4(0.0f, -0.04f, 0.18f, 0.07f, {1.00f, 0.98f, 0.85f, 1.0f});
}

void DrawAerialHitMedal(const TriCanvas& c) noexcept {
    const Color4 outer_blue{0.16f, 0.56f, 0.96f, 1.0f};
    const Color4 sky_cyan{0.34f, 0.88f, 1.00f, 1.0f};
    const Color4 wing_trim{0.78f, 0.96f, 1.00f, 1.0f};
    const Color4 plume_orange{1.00f, 0.44f, 0.10f, 1.0f};
    const Color4 plume_amber{1.00f, 0.80f, 0.18f, 1.0f};
    const Color4 plume_core{1.00f, 0.98f, 0.82f, 1.0f};
    const Color4 star_gold{1.00f, 0.90f, 0.34f, 1.0f};

    // Rocket plume triangles underneath
    c.Tri(-0.26f, 0.18f,  0.26f, 0.18f,  0.00f, 0.96f, plume_orange);
    c.Tri(-0.34f, 0.24f, -0.10f, 0.24f, -0.26f, 0.78f, plume_orange);
    c.Tri( 0.10f, 0.24f,  0.34f, 0.24f,  0.26f, 0.78f, plume_orange);
    c.Tri(-0.16f, 0.20f,  0.16f, 0.20f,  0.00f, 0.78f, plume_amber);
    c.Tri(-0.08f, 0.20f,  0.08f, 0.20f,  0.00f, 0.56f, plume_core);

    // Lower chevron wings
    for (int side = -1; side <= 1; side += 2) {
        const float s = static_cast<float>(side);
        c.Tri(0.00f, 0.26f, 0.84f * s, 0.04f, 0.62f * s, 0.38f, outer_blue);
        c.Tri(0.00f, 0.26f, 0.84f * s, 0.04f, 0.00f, 0.04f, outer_blue);
    }

    // Main upward chevron wings
    for (int side = -1; side <= 1; side += 2) {
        const float s = static_cast<float>(side);
        c.Tri(0.00f, -0.02f, 0.96f * s, -0.34f, 0.76f * s, 0.08f, sky_cyan);
        c.Tri(0.00f, -0.02f, 0.96f * s, -0.34f, 0.00f, -0.34f, sky_cyan);
        c.Tri(0.46f * s, -0.18f, 0.96f * s, -0.34f, 0.82f * s, -0.14f, wing_trim);
    }

    // Central 4-point star
    c.Star4(0.0f, -0.22f, 0.52f, 0.16f, star_gold);
    c.Star4(0.0f, -0.22f, 0.30f, 0.10f, {1.00f, 0.99f, 0.90f, 1.0f});
}

void DrawFirstTouchMedal(const TriCanvas& c) noexcept {
    const Color4 gold_dark{0.92f, 0.62f, 0.08f, 1.0f};
    const Color4 gold_bright{1.00f, 0.86f, 0.24f, 1.0f};
    const Color4 navy_bg{0.10f, 0.14f, 0.24f, 1.0f};
    const Color4 ring_col{0.88f, 0.96f, 1.00f, 1.0f};
    const Color4 bolt_edge{0.28f, 0.86f, 1.00f, 1.0f};
    const Color4 bolt_core{1.00f, 0.98f, 0.68f, 1.0f};

    // Gold starburst hexagon (2 overlapping rotated triangles + hexagon core)
    c.RegularPoly(0.0f, 0.0f, 0.94f, 3, -kPi * 0.5f, gold_dark);
    c.RegularPoly(0.0f, 0.0f, 0.94f, 3,  kPi * 0.5f, gold_dark);
    c.RegularPoly(0.0f, 0.0f, 0.74f, 6,  0.0f,       gold_bright);

    // Inner ball disc + ring
    c.RegularPoly(0.0f, 0.0f, 0.54f, 12, 0.0f, navy_bg);
    c.Ring(0.0f, 0.0f, 0.44f, 0.54f, 14, 0.0f, 2.0f * kPi, ring_col);

    // Lightning bolt shadow/edge
    c.Tri( 0.18f, -0.58f, -0.26f,  0.04f,  0.08f,  0.04f, bolt_edge);
    c.Tri(-0.04f, -0.02f,  0.30f, -0.02f, -0.18f,  0.60f, bolt_edge);

    // Crisp bright lightning bolt polygon
    c.Tri( 0.14f, -0.54f, -0.22f,  0.02f,  0.05f,  0.02f, bolt_core);
    c.Tri(-0.03f, -0.04f,  0.24f, -0.04f, -0.14f,  0.54f, bolt_core);
}

void DrawDemolitionMedal(const TriCanvas& c) noexcept {
    const Color4 red_outer{0.94f, 0.16f, 0.10f, 1.0f};
    const Color4 orange_mid{1.00f, 0.52f, 0.08f, 1.0f};
    const Color4 gold_inner{1.00f, 0.86f, 0.22f, 1.0f};
    const Color4 dark_emblem{0.14f, 0.04f, 0.04f, 1.0f};
    const Color4 bone_white{1.00f, 0.94f, 0.84f, 1.0f};

    // Outer jagged 12-spike explosion starburst
    constexpr int kSpikes = 12;
    std::array<Vec2, kSpikes * 2> burst_outer{};
    std::array<Vec2, kSpikes * 2> burst_mid{};
    for (int i = 0; i < kSpikes * 2; ++i) {
        const float ang = -kPi * 0.5f + static_cast<float>(i) * (kPi / static_cast<float>(kSpikes));
        const float r_out = (i % 2 == 0) ? 0.96f : 0.56f;
        const float r_mid = (i % 2 == 0) ? 0.74f : 0.42f;
        burst_outer[static_cast<size_t>(i)] = {r_out * std::cos(ang), r_out * std::sin(ang)};
        burst_mid[static_cast<size_t>(i)] = {r_mid * std::cos(ang + 0.13f), r_mid * std::sin(ang + 0.13f)};
    }
    c.Polygon(burst_outer.data(), kSpikes * 2, red_outer);
    c.Polygon(burst_mid.data(), kSpikes * 2, orange_mid);
    c.RegularPoly(0.0f, 0.0f, 0.44f, 8, kPi / 8.0f, gold_inner);

    // Bold diagonal cross behind skull
    c.ThickSegment({-0.46f, -0.40f}, { 0.46f,  0.46f}, 0.09f, dark_emblem);
    c.ThickSegment({ 0.46f, -0.40f}, {-0.46f,  0.46f}, 0.09f, dark_emblem);
    c.ThickSegment({-0.42f, -0.36f}, { 0.42f,  0.42f}, 0.055f, bone_white);
    c.ThickSegment({ 0.42f, -0.36f}, {-0.42f,  0.42f}, 0.055f, bone_white);

    // Geometric skull cranium + jaw
    c.RegularPoly(0.0f, -0.08f, 0.30f, 8, kPi / 8.0f, dark_emblem);
    c.Quad({-0.17f, 0.06f}, {0.17f, 0.06f}, {0.15f, 0.31f}, {-0.15f, 0.31f}, dark_emblem);
    c.RegularPoly(0.0f, -0.08f, 0.25f, 8, kPi / 8.0f, bone_white);
    c.Quad({-0.13f, 0.06f}, {0.13f, 0.06f}, {0.11f, 0.26f}, {-0.11f, 0.26f}, bone_white);

    // Eye sockets & jaw teeth notches
    c.Tri(-0.15f, -0.10f, -0.03f, -0.12f, -0.09f,  0.02f, dark_emblem);
    c.Tri( 0.03f, -0.12f,  0.15f, -0.10f,  0.09f,  0.02f, dark_emblem);
    c.Tri(-0.04f,  0.08f,  0.04f,  0.08f,  0.00f,  0.01f, dark_emblem);
    c.ThickSegment({-0.06f, 0.16f}, {-0.06f, 0.27f}, 0.018f, dark_emblem);
    c.ThickSegment({ 0.00f, 0.16f}, { 0.00f, 0.27f}, 0.018f, dark_emblem);
    c.ThickSegment({ 0.06f, 0.16f}, { 0.06f, 0.27f}, 0.018f, dark_emblem);
}

void DrawNeutralBadge(const TriCanvas& c) noexcept {
    c.RegularPoly(0.0f, 0.0f, 0.80f, 6, 0.0f, {0.26f, 0.32f, 0.44f, 1.0f});
    c.RegularPoly(0.0f, 0.0f, 0.62f, 6, 0.0f, {0.42f, 0.50f, 0.66f, 1.0f});
    c.Ring(0.0f, 0.0f, 0.34f, 0.46f, 12, 0.0f, 2.0f * kPi, {0.82f, 0.88f, 0.96f, 1.0f});
}

void DrawSoccerBallOctagon(const TriCanvas& c, float ncx, float ncy, float r) noexcept {
    const Color4 ball_white{0.93f, 0.96f, 0.99f, 1.0f};
    const Color4 ball_shade{0.68f, 0.75f, 0.84f, 1.0f};
    const Color4 ball_seam{0.15f, 0.19f, 0.26f, 1.0f};

    c.RegularPoly(ncx, ncy, r, 8, kPi / 8.0f, ball_shade);
    c.RegularPoly(ncx - r * 0.04f, ncy - r * 0.04f, r * 0.90f, 8, kPi / 8.0f, ball_white);

    // Spokes to perimeter
    for (int i = 0; i < 5; ++i) {
        const float ang = -kPi * 0.5f + static_cast<float>(i) * (2.0f * kPi / 5.0f);
        c.ThickSegment({ncx, ncy},
                       {ncx + r * 0.86f * std::cos(ang), ncy + r * 0.86f * std::sin(ang)},
                       r * 0.06f, ball_seam);
    }
    // Central dark pentagon
    c.RegularPoly(ncx, ncy, r * 0.40f, 5, -kPi * 0.5f, ball_seam);
}

void DrawFreePlayIcon(const TriCanvas& c) noexcept {
    const Color4 mint{0.22f, 0.92f, 0.62f, 1.0f};
    const Color4 mint_hi{0.62f, 1.00f, 0.84f, 1.0f};

    // Two curved orbit arrows around the soccer ball
    c.Ring(0.0f, 0.0f, 0.68f, 0.84f, 10, kPi * 1.08f, kPi * 0.76f, mint);
    c.Tri(0.56f, -0.50f, 0.84f, -0.44f, 0.76f, -0.74f, mint_hi);

    c.Ring(0.0f, 0.0f, 0.68f, 0.84f, 10, kPi * 0.08f, kPi * 0.76f, mint);
    c.Tri(-0.56f, 0.50f, -0.84f, 0.44f, -0.76f, 0.74f, mint_hi);

    DrawSoccerBallOctagon(c, 0.0f, 0.0f, 0.54f);
}

void DrawStrikerIcon(const TriCanvas& c) noexcept {
    const Color4 striker_red{1.00f, 0.40f, 0.20f, 1.0f};
    const Color4 power_gold{1.00f, 0.82f, 0.24f, 1.0f};

    // Crosshair ring + 4 reticle ticks
    c.Ring(0.0f, 0.0f, 0.62f, 0.76f, 16, 0.0f, 2.0f * kPi, striker_red);
    c.ThickSegment({ 0.00f, -0.92f}, { 0.00f, -0.52f}, 0.055f, striker_red);
    c.ThickSegment({ 0.00f,  0.52f}, { 0.00f,  0.92f}, 0.055f, striker_red);
    c.ThickSegment({-0.92f,  0.00f}, {-0.52f,  0.00f}, 0.055f, striker_red);
    c.ThickSegment({ 0.52f,  0.00f}, { 0.92f,  0.00f}, 0.055f, striker_red);

    // Ball positioned lower-left
    DrawSoccerBallOctagon(c, -0.18f, 0.18f, 0.38f);

    // Angled power arrow shooting up-right
    c.ThickSegment({-0.02f, 0.02f}, {0.58f, -0.58f}, 0.075f, power_gold);
    c.Tri(0.78f, -0.78f, 0.36f, -0.68f, 0.68f, -0.36f, power_gold);
    c.Tri(0.74f, -0.74f, 0.48f, -0.66f, 0.66f, -0.48f, {1.00f, 0.97f, 0.80f, 1.0f});
}

void DrawGoalieIcon(const TriCanvas& c) noexcept {
    const Color4 crest_cyan{0.24f, 0.78f, 1.00f, 1.0f};
    const Color4 crest_navy{0.08f, 0.22f, 0.46f, 1.0f};
    const Color4 crest_hi{0.72f, 0.95f, 1.00f, 1.0f};
    const Color4 bar_gold{1.00f, 0.84f, 0.26f, 1.0f};

    // Tall crest shield
    DrawShieldPoly(c, 0.92f, 1.08f, crest_cyan);
    DrawShieldPoly(c, 0.74f, 0.90f, crest_navy);
    c.Tri(-0.38f, -0.52f, 0.38f, -0.52f, 0.00f, -0.18f, crest_hi);

    // Horizontal deflection bars (left & right + center brace)
    for (int side = -1; side <= 1; side += 2) {
        const float s = static_cast<float>(side);
        c.ThickSegment({0.32f * s, -0.22f}, {0.94f * s, -0.22f}, 0.065f, crest_hi);
        c.ThickSegment({0.32f * s,  0.04f}, {0.86f * s,  0.04f}, 0.065f, crest_cyan);
        c.ThickSegment({0.26f * s,  0.30f}, {0.72f * s,  0.30f}, 0.065f, crest_hi);
    }
    c.ThickSegment({-0.34f, 0.04f}, {0.34f, 0.04f}, 0.075f, bar_gold);
}

void DrawAerialIcon(const TriCanvas& c) noexcept {
    const Color4 trail_violet{0.56f, 0.36f, 1.00f, 1.0f};
    const Color4 trail_cyan{0.30f, 0.88f, 1.00f, 1.0f};
    const Color4 wing_purple{0.66f, 0.44f, 1.00f, 1.0f};
    const Color4 wing_cyan{0.36f, 0.90f, 1.00f, 1.0f};
    const Color4 star_gold{1.00f, 0.92f, 0.38f, 1.0f};

    // Upward thrust trail
    c.Tri(-0.24f, 0.14f,  0.24f, 0.14f, 0.00f, 0.94f, trail_violet);
    c.Tri(-0.14f, 0.16f,  0.14f, 0.16f, 0.00f, 0.74f, trail_cyan);
    c.Tri(-0.07f, 0.16f,  0.07f, 0.16f, 0.00f, 0.50f, {1.00f, 0.96f, 0.76f, 1.0f});

    // Swept delta wings
    for (int side = -1; side <= 1; side += 2) {
        const float s = static_cast<float>(side);
        c.Tri(0.00f, -0.34f, 0.96f * s, 0.32f, 0.36f * s, 0.24f, wing_purple);
        c.Tri(0.00f, -0.34f, 0.36f * s, 0.24f, 0.00f, 0.08f, wing_cyan);
        c.Tri(0.32f * s, -0.10f, 0.96f * s, 0.32f, 0.66f * s, 0.28f, wing_cyan);
    }

    // Star apex
    c.Star4(0.0f, -0.52f, 0.36f, 0.12f, star_gold);
    c.Star4(0.0f, -0.52f, 0.20f, 0.07f, {1.00f, 1.00f, 0.92f, 1.0f});
}

void DrawAssistMedal(const TriCanvas& c) noexcept {
    const Color4 mint{0.24f, 0.94f, 0.62f, 1.0f};
    const Color4 mint_hi{0.72f, 1.00f, 0.86f, 1.0f};
    c.Ring(0.0f, 0.0f, 0.74f, 0.88f, 16, 0.0f, 2.0f * kPi, mint);
    // Double forward playmaker chevrons
    c.Tri(-0.46f, -0.44f,  0.04f,  0.00f, -0.46f,  0.44f, mint);
    c.Tri(-0.46f, -0.22f, -0.20f,  0.00f, -0.46f,  0.22f, {0.06f, 0.14f, 0.12f, 1.0f});
    c.Tri(-0.02f, -0.44f,  0.50f,  0.00f, -0.02f,  0.44f, mint_hi);
    c.Tri(-0.02f, -0.22f,  0.24f,  0.00f, -0.02f,  0.22f, {0.06f, 0.14f, 0.12f, 1.0f});
}

void DrawClearBallMedal(const TriCanvas& c) noexcept {
    const Color4 ice{0.46f, 0.88f, 1.00f, 1.0f};
    const Color4 ice_hi{0.82f, 0.97f, 1.00f, 1.0f};
    // Outward clearing arc + upward arrow
    c.Ring(0.0f, 0.14f, 0.52f, 0.68f, 12, kPi * 1.15f, kPi * 0.70f, ice);
    c.ThickSegment({0.0f, 0.74f}, {0.0f, -0.44f}, 0.09f, ice);
    c.Tri(0.0f, -0.82f, -0.38f, -0.32f, 0.38f, -0.32f, ice_hi);
}

void DrawCenterBallMedal(const TriCanvas& c) noexcept {
    const Color4 gold{1.00f, 0.80f, 0.28f, 1.0f};
    const Color4 gold_hi{1.00f, 0.95f, 0.72f, 1.0f};
    // Crosshair center target + ball core
    c.Ring(0.0f, 0.0f, 0.66f, 0.80f, 16, 0.0f, 2.0f * kPi, gold);
    c.ThickSegment({-0.88f, 0.0f}, {-0.38f, 0.0f}, 0.07f, gold_hi);
    c.ThickSegment({ 0.38f, 0.0f}, { 0.88f, 0.0f}, 0.07f, gold_hi);
    DrawSoccerBallOctagon(c, 0.0f, 0.0f, 0.36f);
}

void DrawGoalMedal(const TriCanvas& c) noexcept {
    const Color4 gold{1.00f, 0.86f, 0.20f, 1.0f};
    const Color4 hi{1.00f, 0.98f, 0.76f, 1.0f};
    c.Ring(0.0f, 0.0f, 0.76f, 0.90f, 16, 0.0f, 2.0f * kPi, gold);
    c.Star4(0.0f, 0.0f, 0.74f, 0.26f, gold);
    c.Star4(0.0f, 0.0f, 0.44f, 0.14f, hi);
}

void DrawCalloutToCanvas(const TriCanvas& c, PlayCalloutType type, bool draw_none) noexcept {
    switch (type) {
    case PlayCalloutType::EpicSave:
        DrawEpicSaveMedal(c);
        break;
    case PlayCalloutType::Save:
        DrawGoalieIcon(c);
        break;
    case PlayCalloutType::ShotOnGoal:
        DrawStrikerIcon(c);
        break;
    case PlayCalloutType::Assist:
        DrawAssistMedal(c);
        break;
    case PlayCalloutType::ClearBall:
        DrawClearBallMedal(c);
        break;
    case PlayCalloutType::CenterBall:
        DrawCenterBallMedal(c);
        break;
    case PlayCalloutType::Goal:
        DrawGoalMedal(c);
        break;
    case PlayCalloutType::AerialHit:
        DrawAerialHitMedal(c);
        break;
    case PlayCalloutType::FirstTouch:
        DrawFirstTouchMedal(c);
        break;
    case PlayCalloutType::Demolition:
        DrawDemolitionMedal(c);
        break;
    case PlayCalloutType::None:
        if (draw_none) {
            DrawNeutralBadge(c);
        }
        break;
    }
}

void DrawArrowVector(const TriCanvas& c, Color4 col) noexcept {
    const Color4 hi{std::min(1.0f, col.r * 0.5f + 0.5f),
                    std::min(1.0f, col.g * 0.5f + 0.5f),
                    std::min(1.0f, col.b * 0.5f + 0.5f), col.a};
    // Primary forward chevron + tail shaft
    c.Quad({-0.82f, -0.18f}, {0.18f, -0.18f}, {0.18f, 0.18f}, {-0.82f, 0.18f}, col);
    c.Tri(0.05f, -0.68f, 0.86f, 0.00f, 0.05f, 0.68f, col);
    c.Tri(0.24f, -0.34f, 0.68f, 0.00f, 0.24f, 0.34f, hi);
}

void DrawBoostVector(const TriCanvas& c, Color4 col) noexcept {
    const Color4 core{1.00f, 0.96f, 0.72f, col.a};
    // Swept dual-wing booster bolt / flame
    c.Tri( 0.18f, -0.88f, -0.56f,  0.08f,  0.08f,  0.08f, col);
    c.Tri(-0.08f, -0.06f,  0.56f, -0.06f, -0.22f,  0.88f, col);
    c.Tri( 0.12f, -0.64f, -0.34f,  0.02f,  0.06f,  0.02f, core);
    c.Tri(-0.05f, -0.02f,  0.34f, -0.02f, -0.14f,  0.64f, core);
}

void DrawSoundVector(const TriCanvas& c, Color4 col) noexcept {
    const Color4 wave{std::min(1.0f, col.r * 0.7f + 0.3f),
                      std::min(1.0f, col.g * 0.7f + 0.3f),
                      std::min(1.0f, col.b * 0.7f + 0.3f), col.a};
    // Speaker body + flared cone
    c.Quad({-0.84f, -0.28f}, {-0.44f, -0.28f}, {-0.44f, 0.28f}, {-0.84f, 0.28f}, col);
    c.Quad({-0.46f, -0.28f}, { 0.08f, -0.68f}, { 0.08f, 0.68f}, {-0.46f, 0.28f}, col);
    // Two acoustic wave arcs
    c.Ring(0.06f, 0.0f, 0.28f, 0.41f, 8, -0.88f, 1.76f, wave);
    c.Ring(0.06f, 0.0f, 0.56f, 0.69f, 10, -0.96f, 1.92f, col);
}

void DrawControllerVector(const TriCanvas& c, Color4 col) noexcept {
    const Color4 dark{0.08f, 0.11f, 0.18f, col.a};
    const Color4 accent{std::min(1.0f, col.r * 0.4f + 0.6f),
                        std::min(1.0f, col.g * 0.4f + 0.6f),
                        std::min(1.0f, col.b * 0.4f + 0.6f), col.a};
    // Ergonomic controller silhouette: upper bridge + left/right grips
    c.Quad({-0.56f, -0.42f}, {0.56f, -0.42f}, {0.62f, 0.20f}, {-0.62f, 0.20f}, col);
    c.Tri(-0.62f, 0.16f, -0.22f, 0.16f, -0.78f, 0.66f, col);
    c.Tri(-0.62f, 0.16f, -0.78f, 0.66f, -0.90f, 0.36f, col);
    c.Tri( 0.22f, 0.16f,  0.62f, 0.16f,  0.78f, 0.66f, col);
    c.Tri( 0.62f, 0.16f,  0.90f, 0.36f,  0.78f, 0.66f, col);
    c.RegularPoly(-0.56f, -0.10f, 0.32f, 10, 0.0f, col);
    c.RegularPoly( 0.56f, -0.10f, 0.32f, 10, 0.0f, col);
    // D-pad cross on left
    c.Quad({-0.60f, -0.26f}, {-0.48f, -0.26f}, {-0.48f, 0.06f}, {-0.60f, 0.06f}, dark);
    c.Quad({-0.70f, -0.16f}, {-0.38f, -0.16f}, {-0.38f, -0.04f}, {-0.70f, -0.04f}, dark);
    // Face buttons on right
    c.RegularPoly( 0.54f, -0.22f, 0.08f, 8, 0.0f, accent);
    c.RegularPoly( 0.68f, -0.08f, 0.08f, 8, 0.0f, dark);
    c.RegularPoly( 0.40f, -0.08f, 0.08f, 8, 0.0f, dark);
    c.RegularPoly( 0.54f,  0.06f, 0.08f, 8, 0.0f, accent);
}

void DrawTrophyVector(const TriCanvas& c, Color4 col) noexcept {
    const Color4 hi{1.00f, 0.96f, 0.78f, col.a};
    // Handles
    c.Ring(-0.52f, -0.34f, 0.20f, 0.32f, 8, kPi * 0.55f, kPi * 1.15f, col);
    c.Ring( 0.52f, -0.34f, 0.20f, 0.32f, 8, -kPi * 0.70f, kPi * 1.15f, col);
    // Cup bowl
    c.Quad({-0.54f, -0.74f}, {0.54f, -0.74f}, {0.36f, 0.08f}, {-0.36f, 0.08f}, col);
    c.Tri(-0.36f, 0.08f, 0.36f, 0.08f, 0.0f, 0.28f, col);
    // Specular rim & star
    c.Quad({-0.58f, -0.82f}, {0.58f, -0.82f}, {0.54f, -0.70f}, {-0.54f, -0.70f}, hi);
    c.Star4(0.0f, -0.34f, 0.22f, 0.08f, hi);
    // Stem & pedestal
    c.Quad({-0.11f, 0.22f}, {0.11f, 0.22f}, {0.15f, 0.60f}, {-0.15f, 0.60f}, col);
    c.Quad({-0.46f, 0.60f}, {0.46f, 0.60f}, {0.52f, 0.82f}, {-0.52f, 0.82f}, col);
}

void DrawAlertVector(const TriCanvas& c, Color4 col) noexcept {
    const Color4 dark{0.08f, 0.10f, 0.14f, col.a};
    const Color4 hi{1.00f, 0.96f, 0.84f, col.a};
    // Warning triangle
    c.Tri(0.00f, -0.84f, 0.86f, 0.74f, -0.86f, 0.74f, col);
    c.Tri(0.00f, -0.52f, 0.56f, 0.54f, -0.56f, 0.54f, dark);
    // Exclamation mark
    c.Quad({-0.10f, -0.32f}, {0.10f, -0.32f}, {0.07f, 0.20f}, {-0.07f, 0.20f}, hi);
    c.RegularPoly(0.0f, 0.38f, 0.11f, 8, 0.0f, hi);
}

} // namespace

void DrawVectorIcon(BitmapFont& font,
                    VectorIcon icon,
                    float cx,
                    float cy,
                    float size,
                    float r,
                    float g,
                    float b,
                    float alpha) noexcept {
    if (size <= 0.0f || alpha <= 0.0f) {
        return;
    }
    TriCanvas c{};
    c.font = &font;
    c.cx = cx;
    c.cy = cy;
    c.radius = size * 0.5f;
    c.alpha = std::clamp(alpha, 0.0f, 1.0f);
    const Color4 col{r, g, b, 1.0f};

    switch (icon) {
    case VectorIcon::Arrow:      DrawArrowVector(c, col); break;
    case VectorIcon::Boost:      DrawBoostVector(c, col); break;
    case VectorIcon::Sound:      DrawSoundVector(c, col); break;
    case VectorIcon::Controller: DrawControllerVector(c, col); break;
    case VectorIcon::Trophy:     DrawTrophyVector(c, col); break;
    case VectorIcon::Alert:      DrawAlertVector(c, col); break;
    }
}

void DrawCalloutMedal(BitmapFont& font,
                      PlayCalloutType type,
                      float cx,
                      float cy,
                      float size,
                      float alpha) noexcept {
    if (type == PlayCalloutType::None || size <= 0.0f || alpha <= 0.0f) {
        return;
    }
    TriCanvas c{};
    c.font = &font;
    c.cx = cx;
    c.cy = cy;
    c.radius = size * 0.5f;
    c.alpha = std::clamp(alpha, 0.0f, 1.0f);
    DrawCalloutToCanvas(c, type, false);
}

void DrawTrainingPackIcon(BitmapFont& font,
                          int kind,
                          float cx,
                          float cy,
                          float size,
                          float alpha) noexcept {
    if (size <= 0.0f || alpha <= 0.0f) {
        return;
    }
    TriCanvas c{};
    c.font = &font;
    c.cx = cx;
    c.cy = cy;
    c.radius = size * 0.5f;
    c.alpha = std::clamp(alpha, 0.0f, 1.0f);

    switch (kind) {
    case 0:
        DrawFreePlayIcon(c);
        break;
    case 1:
        DrawStrikerIcon(c);
        break;
    case 2:
        DrawGoalieIcon(c);
        break;
    case 3:
        DrawAerialIcon(c);
        break;
    default:
        DrawFreePlayIcon(c);
        break;
    }
}

void BuildProceduralBadgeRGBA(PlayCalloutType type,
                              int size,
                              std::vector<uint8_t>& out_rgba) {
    if (size <= 0) {
        out_rgba.clear();
        return;
    }
    const size_t total_bytes = static_cast<size_t>(size) * static_cast<size_t>(size) * 4u;
    out_rgba.assign(total_bytes, 0u);

    TriCanvas c{};
    c.rgba = &out_rgba;
    c.img_size = size;
    c.cx = static_cast<float>(size) * 0.5f;
    c.cy = static_cast<float>(size) * 0.5f;
    c.radius = static_cast<float>(size) * 0.5f;
    c.alpha = 1.0f;

    DrawCalloutToCanvas(c, type, true);
}

void DrawControllerGlyph(BitmapFont& font,
                         ControllerType type,
                         GamepadGlyph glyph,
                         float cx,
                         float cy,
                         float size,
                         float alpha) noexcept {
    if (size <= 2.0f || alpha <= 0.0f) {
        return;
    }
    const ControllerType eff_type = (type == ControllerType::None) ? ControllerType::Xbox : type;
    const float r = size * 0.5f;

    TriCanvas c{};
    c.font = &font;
    c.cx = cx;
    c.cy = cy;
    c.radius = r;
    c.alpha = alpha;

    const bool is_face = (glyph == GamepadGlyph::South || glyph == GamepadGlyph::East ||
                          glyph == GamepadGlyph::West || glyph == GamepadGlyph::North);

    if (glyph == GamepadGlyph::DPad) {
        const Color4 body{0.16f, 0.20f, 0.28f, 0.96f};
        const Color4 rim{0.78f, 0.86f, 0.96f, 0.95f};
        c.RegularPoly(0.0f, 0.0f, 1.0f, 16, 0.0f, rim);
        c.RegularPoly(0.0f, 0.0f, 0.86f, 16, 0.0f, body);
        c.Quad({-0.24f, -0.68f}, {0.24f, -0.68f}, {0.24f, 0.68f}, {-0.24f, 0.68f}, rim);
        c.Quad({-0.68f, -0.24f}, {0.68f, -0.24f}, {0.68f, 0.24f}, {-0.68f, 0.24f}, rim);
        return;
    }

    if (!is_face) {
        // Shoulder / Trigger / Start / Select pill button
        const float pw = size * 1.48f;
        const float ph = size * 0.86f;
        const float x = cx - pw * 0.5f;
        const float y = cy - ph * 0.5f;
        const bool is_nintendo = (eff_type == ControllerType::Nintendo);
        font.DrawRect(x, y, pw, ph, 0.12f, 0.16f, 0.23f, 0.96f * alpha);
        font.DrawRectOutline(x, y, pw, ph, 1.4f,
                             is_nintendo ? 0.94f : 0.64f,
                             is_nintendo ? 0.26f : 0.78f,
                             is_nintendo ? 0.30f : 0.94f, 0.95f * alpha);
        const char* lbl = "BTN";
        switch (glyph) {
        case GamepadGlyph::LeftBumper:
            lbl = (eff_type == ControllerType::PlayStation) ? "L1" : (is_nintendo ? "L" : "LB");
            break;
        case GamepadGlyph::RightBumper:
            lbl = (eff_type == ControllerType::PlayStation) ? "R1" : (is_nintendo ? "R" : "RB");
            break;
        case GamepadGlyph::LeftTrigger:
            lbl = (eff_type == ControllerType::PlayStation) ? "L2" : (is_nintendo ? "ZL" : "LT");
            break;
        case GamepadGlyph::RightTrigger:
            lbl = (eff_type == ControllerType::PlayStation) ? "R2" : (is_nintendo ? "ZR" : "RT");
            break;
        case GamepadGlyph::Start:
            lbl = (eff_type == ControllerType::PlayStation) ? "OPT" : (is_nintendo ? "+" : "MENU");
            break;
        case GamepadGlyph::Select:
            lbl = (eff_type == ControllerType::PlayStation) ? "SHR" : (is_nintendo ? "-" : "VIEW");
            break;
        default:
            break;
        }
        const float txt_scale = std::clamp(size / 22.0f, 0.68f, 1.15f);
        font.DrawTextCentered(cx, cy - 3.5f * txt_scale, txt_scale, lbl, 0.98f, 0.99f, 1.0f, alpha);
        return;
    }

    // Face buttons (South / East / West / North)
    if (eff_type == ControllerType::PlayStation) {
        c.RegularPoly(0.0f, 0.0f, 1.00f, 18, 0.0f, {0.62f, 0.68f, 0.78f, 0.95f});
        c.RegularPoly(0.0f, 0.0f, 0.86f, 18, 0.0f, {0.10f, 0.12f, 0.18f, 0.98f});
        switch (glyph) {
        case GamepadGlyph::South: { // Blue Cross
            const Color4 col{0.34f, 0.66f, 1.00f, 1.0f};
            c.ThickSegment({-0.44f, -0.44f}, {0.44f, 0.44f}, 0.13f, col);
            c.ThickSegment({ 0.44f, -0.44f}, {-0.44f, 0.44f}, 0.13f, col);
            break;
        }
        case GamepadGlyph::East: { // Red Circle
            const Color4 col{1.00f, 0.34f, 0.36f, 1.0f};
            constexpr int kSegs = 16;
            for (int i = 0; i < kSegs; ++i) {
                const float a0 = (2.0f * kPi * static_cast<float>(i)) / kSegs;
                const float a1 = (2.0f * kPi * static_cast<float>(i + 1)) / kSegs;
                c.ThickSegment({0.46f * std::cos(a0), 0.46f * std::sin(a0)},
                               {0.46f * std::cos(a1), 0.46f * std::sin(a1)}, 0.11f, col);
            }
            break;
        }
        case GamepadGlyph::West: { // Pink Square
            const Color4 col{0.98f, 0.44f, 0.78f, 1.0f};
            c.ThickSegment({-0.42f, -0.42f}, { 0.42f, -0.42f}, 0.11f, col);
            c.ThickSegment({ 0.42f, -0.42f}, { 0.42f,  0.42f}, 0.11f, col);
            c.ThickSegment({ 0.42f,  0.42f}, {-0.42f,  0.42f}, 0.11f, col);
            c.ThickSegment({-0.42f,  0.42f}, {-0.42f, -0.42f}, 0.11f, col);
            break;
        }
        case GamepadGlyph::North: { // Teal Triangle
            const Color4 col{0.24f, 0.90f, 0.72f, 1.0f};
            c.ThickSegment({ 0.00f, -0.48f}, { 0.46f,  0.38f}, 0.11f, col);
            c.ThickSegment({ 0.46f,  0.38f}, {-0.46f,  0.38f}, 0.11f, col);
            c.ThickSegment({-0.46f,  0.38f}, { 0.00f, -0.48f}, 0.11f, col);
            break;
        }
        default:
            break;
        }
        return;
    }

    if (eff_type == ControllerType::Nintendo) {
        c.RegularPoly(0.0f, 0.0f, 1.00f, 18, 0.0f, {0.92f, 0.16f, 0.22f, 0.96f});
        c.RegularPoly(0.0f, 0.0f, 0.84f, 18, 0.0f, {0.95f, 0.96f, 0.98f, 0.98f});
        const char* lbl = "B";
        if (glyph == GamepadGlyph::East) lbl = "A";
        else if (glyph == GamepadGlyph::West) lbl = "Y";
        else if (glyph == GamepadGlyph::North) lbl = "X";
        const float txt_scale = std::clamp(size / 18.0f, 0.78f, 1.35f);
        font.DrawTextCentered(cx, cy - 3.6f * txt_scale, txt_scale, lbl, 0.10f, 0.12f, 0.16f, alpha);
        return;
    }

    // Xbox colored face buttons: A=Green, B=Red, X=Blue, Y=Yellow
    Color4 fill{0.18f, 0.78f, 0.30f, 0.98f};
    const char* lbl = "A";
    if (glyph == GamepadGlyph::East) {
        fill = {0.92f, 0.22f, 0.24f, 0.98f};
        lbl = "B";
    } else if (glyph == GamepadGlyph::West) {
        fill = {0.18f, 0.56f, 0.98f, 0.98f};
        lbl = "X";
    } else if (glyph == GamepadGlyph::North) {
        fill = {0.96f, 0.78f, 0.14f, 0.98f};
        lbl = "Y";
    }
    c.RegularPoly(0.0f, 0.0f, 1.00f, 18, 0.0f, {0.96f, 0.98f, 1.00f, 0.92f});
    c.RegularPoly(0.0f, 0.0f, 0.86f, 18, 0.0f, fill);
    const float txt_scale = std::clamp(size / 18.0f, 0.78f, 1.35f);
    font.DrawTextCentered(cx, cy - 3.6f * txt_scale, txt_scale, lbl, 0.06f, 0.08f, 0.10f, alpha);
}

} // namespace rl::ProceduralArt
