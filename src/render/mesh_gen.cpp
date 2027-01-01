#include "render/mesh_gen.hpp"
#include "render/obj_loader.hpp"
#include "core/constants.hpp"
#include "core/cosmetics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>

namespace rl::mesh_gen {

namespace {

constexpr float kPi = 3.14159265358979323846f;

// Assigns clean 4-quadrant orthographic UVs to painted triangles (color ~ white)
// so players can paint custom decals on a 512x512 PNG template effortlessly:
//   Top-Left  [0.03..0.47, 0.03..0.47] : TOP VIEW (Hood & Roof, nose UP)
//   Bot-Left  [0.03..0.47, 0.53..0.97] : LEFT SIDE (nose RIGHT, roof UP)
//   Bot-Right [0.53..0.97, 0.53..0.97] : RIGHT SIDE (nose LEFT, roof UP)
//   Top-Right [0.53..0.97, 0.03..0.47] : FRONT (top), REAR (mid), WING (bottom)
void ApplyCarAtlasUVs(MeshData& mesh, size_t start_index, size_t end_index, bool is_wing = false) {
    constexpr float kMinX = -56.0f, kMaxX = 78.0f;
    constexpr float kMinY = -44.0f, kMaxY = 44.0f;
    constexpr float kMinZ = 2.0f,   kMaxZ = 46.0f;

    auto norm01 = [](float val, float lo, float hi) noexcept {
        return std::clamp((val - lo) / (hi - lo), 0.0f, 1.0f);
    };

    for (size_t idx = start_index; idx + 2 < end_index; idx += 3) {
        MeshVertex& v0 = mesh.vertices[mesh.indices[idx + 0]];
        MeshVertex& v1 = mesh.vertices[mesh.indices[idx + 1]];
        MeshVertex& v2 = mesh.vertices[mesh.indices[idx + 2]];

        const bool painted =
            (v0.color.x > 0.97f && v0.color.y > 0.97f && v0.color.z > 0.97f) &&
            (v1.color.x > 0.97f && v1.color.y > 0.97f && v1.color.z > 0.97f) &&
            (v2.color.x > 0.97f && v2.color.y > 0.97f && v2.color.z > 0.97f);
        if (!painted) {
            continue;
        }

        const Vec3 fn = (v0.normal + v1.normal + v2.normal).NormalizedSafe(Vec3::UnitZ());
        const float ax = std::fabs(fn.x);
        const float ay = std::fabs(fn.y);
        const float az = std::fabs(fn.z);

        auto project = [&](MeshVertex& v) noexcept {
            if (is_wing) {
                // Wing strip in Top-Right bottom band
                const float ty = 1.0f - norm01(v.pos.y, kMinY, kMaxY); // left -> right
                const float tx = 1.0f - norm01(v.pos.x, -56.0f, -24.0f);
                v.u = 0.53f + ty * 0.44f;
                v.v = 0.35f + tx * 0.12f;
                return;
            }
            if (az >= ax && az >= ay) {
                if (fn.z < 0.0f) {
                    // Underside stays solid paint
                    v.u = -1.0f;
                    v.v = -1.0f;
                    return;
                }
                // TOP VIEW (Hood & Roof): nose UP (v=0.03), left on LEFT (u=0.03)
                const float ty = 1.0f - norm01(v.pos.y, kMinY, kMaxY);
                const float tx = 1.0f - norm01(v.pos.x, kMinX, kMaxX);
                v.u = 0.03f + ty * 0.44f;
                v.v = 0.03f + tx * 0.44f;
            } else if (ay >= ax) {
                const float tz = 1.0f - norm01(v.pos.z, kMinZ, kMaxZ);
                if (fn.y > 0.0f) {
                    // LEFT SIDE: rear left -> nose right
                    const float tx = norm01(v.pos.x, kMinX, kMaxX);
                    v.u = 0.03f + tx * 0.44f;
                    v.v = 0.53f + tz * 0.44f;
                } else {
                    // RIGHT SIDE: nose left -> rear right
                    const float tx = 1.0f - norm01(v.pos.x, kMinX, kMaxX);
                    v.u = 0.53f + tx * 0.44f;
                    v.v = 0.53f + tz * 0.44f;
                }
            } else {
                const float tz = 1.0f - norm01(v.pos.z, kMinZ, kMaxZ);
                if (fn.x > 0.0f) {
                    // FRONT band
                    const float ty = norm01(v.pos.y, kMinY, kMaxY);
                    v.u = 0.53f + ty * 0.44f;
                    v.v = 0.03f + tz * 0.13f;
                } else {
                    // REAR band
                    const float ty = 1.0f - norm01(v.pos.y, kMinY, kMaxY);
                    v.u = 0.53f + ty * 0.44f;
                    v.v = 0.19f + tz * 0.13f;
                }
            }
        };

        project(v0);
        project(v1);
        project(v2);
    }
}

void AddTriangle(MeshData& mesh, const Vec3& a, const Vec3& b, const Vec3& c,
                 const Vec3& color, const Vec3* forced_normal = nullptr) {
    Vec3 n = forced_normal ? forced_normal->NormalizedSafe(Vec3::UnitZ())
                           : (b - a).Cross(c - a).NormalizedSafe(Vec3::UnitZ());
    uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({a, n, color});
    mesh.vertices.push_back({b, n, color});
    mesh.vertices.push_back({c, n, color});
    mesh.indices.push_back(base + 0);
    mesh.indices.push_back(base + 1);
    mesh.indices.push_back(base + 2);
}

// Quad with vertices ordered CCW when viewed from `normal` side
void AddQuad(MeshData& mesh, const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3,
             const Vec3& color, const Vec3* forced_normal = nullptr) {
    Vec3 n = forced_normal ? forced_normal->NormalizedSafe(Vec3::UnitZ())
                           : (p1 - p0).Cross(p2 - p0).NormalizedSafe(Vec3::UnitZ());
    uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({p0, n, color});
    mesh.vertices.push_back({p1, n, color});
    mesh.vertices.push_back({p2, n, color});
    mesh.vertices.push_back({p3, n, color});
    mesh.indices.push_back(base + 0);
    mesh.indices.push_back(base + 1);
    mesh.indices.push_back(base + 2);
    mesh.indices.push_back(base + 0);
    mesh.indices.push_back(base + 2);
    mesh.indices.push_back(base + 3);
}

void AddLineRect(MeshData& mesh, float x0, float y0, float x1, float y1, float z,
                 float thickness, const Vec3& color) {
    const float hx = (x1 - x0);
    const float hy = (y1 - y0);
    const float len = std::sqrt(hx * hx + hy * hy);
    if (len < 1e-4f) {
        return;
    }
    const float nx = (-hy / len) * (thickness * 0.5f);
    const float ny = (hx / len) * (thickness * 0.5f);
    Vec3 p0{x0 - nx, y0 - ny, z};
    Vec3 p1{x1 - nx, y1 - ny, z};
    Vec3 p2{x1 + nx, y1 + ny, z};
    Vec3 p3{x0 + nx, y0 + ny, z};
    Vec3 up = Vec3::UnitZ();
    AddQuad(mesh, p0, p1, p2, p3, color, &up);
}

void AddBox(MeshData& mesh, const Vec3& center, const Vec3& half_ext, const Vec3& color) {
    const float x0 = center.x - half_ext.x, x1 = center.x + half_ext.x;
    const float y0 = center.y - half_ext.y, y1 = center.y + half_ext.y;
    const float z0 = center.z - half_ext.z, z1 = center.z + half_ext.z;

    Vec3 nx_n{-1, 0, 0}, px_n{1, 0, 0}, ny_n{0, -1, 0}, py_n{0, 1, 0}, nz_n{0, 0, -1}, pz_n{0, 0, 1};
    // +Z
    AddQuad(mesh, {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, color, &pz_n);
    // -Z
    AddQuad(mesh, {x0, y1, z0}, {x1, y1, z0}, {x1, y0, z0}, {x0, y0, z0}, color, &nz_n);
    // +X
    AddQuad(mesh, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, {x1, y0, z1}, color, &px_n);
    // -X
    AddQuad(mesh, {x0, y1, z0}, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, color, &nx_n);
    // +Y
    AddQuad(mesh, {x1, y1, z0}, {x0, y1, z0}, {x0, y1, z1}, {x1, y1, z1}, color, &py_n);
    // -Y
    AddQuad(mesh, {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, color, &ny_n);
}

uint32_t GetMidpoint(MeshData& mesh,
                     std::unordered_map<uint64_t, uint32_t>& cache,
                     uint32_t i0, uint32_t i1, float radius) {
    uint32_t a = std::min(i0, i1);
    uint32_t b = std::max(i0, i1);
    uint64_t key = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    Vec3 mid = (mesh.vertices[i0].pos + mesh.vertices[i1].pos) * 0.5f;
    Vec3 n = mid.NormalizedSafe(Vec3::UnitZ());
    uint32_t idx = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({n * radius, n, {1.0f, 1.0f, 1.0f}});
    cache.emplace(key, idx);
    return idx;
}

MeshData BuildIcosphere(float radius, int subdivisions, bool faceted_colors) {
    MeshData temp;
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    const std::array<Vec3, 12> base_verts = {{
        {-1,  t,  0}, { 1,  t,  0}, {-1, -t,  0}, { 1, -t,  0},
        { 0, -1,  t}, { 0,  1,  t}, { 0, -1, -t}, { 0,  1, -t},
        { t,  0, -1}, { t,  0,  1}, {-t,  0, -1}, {-t,  0,  1}
    }};
    for (const Vec3& v : base_verts) {
        Vec3 n = v.Normalized();
        temp.vertices.push_back({n * radius, n, {1.0f, 1.0f, 1.0f}});
    }

    std::vector<uint32_t> tris = {
        0, 11, 5,  0, 5, 1,   0, 1, 7,   0, 7, 10,  0, 10, 11,
        1, 5, 9,   5, 11, 4,  11, 10, 2, 10, 7, 6,  7, 1, 8,
        3, 9, 4,   3, 4, 2,   3, 2, 6,   3, 6, 8,   3, 8, 9,
        4, 9, 5,   2, 4, 11,  6, 2, 10,  8, 6, 7,   9, 8, 1
    };

    for (int s = 0; s < subdivisions; ++s) {
        std::unordered_map<uint64_t, uint32_t> mid_cache;
        std::vector<uint32_t> next_tris;
        next_tris.reserve(tris.size() * 4);
        for (size_t i = 0; i < tris.size(); i += 3) {
            uint32_t v0 = tris[i];
            uint32_t v1 = tris[i + 1];
            uint32_t v2 = tris[i + 2];
            uint32_t a = GetMidpoint(temp, mid_cache, v0, v1, radius);
            uint32_t b = GetMidpoint(temp, mid_cache, v1, v2, radius);
            uint32_t c = GetMidpoint(temp, mid_cache, v2, v0, radius);
            next_tris.insert(next_tris.end(), {v0, a, c, v1, b, a, v2, c, b, a, b, c});
        }
        tris = std::move(next_tris);
    }

    if (!faceted_colors) {
        temp.indices = std::move(tris);
        return temp;
    }

    MeshData out;
    out.vertices.reserve(tris.size());
    out.indices.reserve(tris.size());
    for (size_t i = 0; i < tris.size(); i += 3) {
        const Vec3& p0 = temp.vertices[tris[i]].pos;
        const Vec3& p1 = temp.vertices[tris[i + 1]].pos;
        const Vec3& p2 = temp.vertices[tris[i + 2]].pos;
        Vec3 center_dir = ((p0 + p1 + p2) * (1.0f / 3.0f)).NormalizedSafe(Vec3::UnitZ());

        // High-contrast metallic silver geodesic panels with dark graphite meridian/equator bands
        // and distinct pole/quadrant accents so ball spin is unmistakably visible in motion.
        const bool eq_z = std::fabs(center_dir.z) < 0.20f;
        const bool eq_x = std::fabs(center_dir.x) < 0.20f;
        const bool eq_y = std::fabs(center_dir.y) < 0.20f;
        const bool seam_band = eq_z || (eq_x && std::fabs(center_dir.z) < 0.72f) ||
                               (eq_y && std::fabs(center_dir.z) < 0.72f);
        const bool polar_cap = std::fabs(center_dir.z) > 0.84f;
        const bool accent_tri = (center_dir.x > 0.55f && std::fabs(center_dir.y) < 0.42f && std::fabs(center_dir.z) < 0.42f) ||
                                (center_dir.x < -0.55f && std::fabs(center_dir.y) < 0.42f && std::fabs(center_dir.z) < 0.42f);
        const bool alt_panel = (((i / 3) % 3) == 0);

        Vec3 col;
        if (polar_cap) {
            col = (center_dir.z > 0.0f) ? Vec3{0.18f, 0.76f, 0.98f} : Vec3{0.98f, 0.56f, 0.16f};
        } else if (accent_tri) {
            col = (center_dir.x > 0.0f) ? Vec3{0.24f, 0.30f, 0.38f} : Vec3{0.82f, 0.86f, 0.92f};
        } else if (seam_band) {
            col = Vec3{0.16f, 0.19f, 0.25f};
        } else if (alt_panel) {
            col = Vec3{0.62f, 0.67f, 0.74f};
        } else {
            col = Vec3{0.93f, 0.95f, 0.98f};
        }

        uint32_t base = static_cast<uint32_t>(out.vertices.size());
        out.vertices.push_back({p0, temp.vertices[tris[i]].normal, col});
        out.vertices.push_back({p1, temp.vertices[tris[i + 1]].normal, col});
        out.vertices.push_back({p2, temp.vertices[tris[i + 2]].normal, col});
        out.indices.push_back(base + 0);
        out.indices.push_back(base + 1);
        out.indices.push_back(base + 2);
    }
    return out;
}

} // namespace

MeshData GenerateArenaFloor() {
    MeshData mesh;
    const float ex = cfg::ARENA_EXTENT_X;
    const float ey = cfg::ARENA_EXTENT_Y;
    const float cs = cfg::CORNER_BEVEL_SUM;
    const float rb = cfg::FLOOR_WALL_RADIUS;   // 256 uu
    const float rc = cfg::CORNER_WALL_RADIUS;  // 512 uu
    const float gw = cfg::GOAL_HALF_WIDTH;
    const float gd = cfg::GOAL_DEPTH;
    const Vec3 up = Vec3::UnitZ();

    // Inner flat floor footprint (inset by floor-wall fillet radius r_bot = 256 uu)
    // Matches Arena::SignedDistance exact rounded-octagon geometry!
    constexpr float kSqrt2 = 1.4142135623730950488f;
    const float flat_ex = ex - rb;                     // 3840
    const float flat_ey = ey - rb;                     // 4864
    const float flat_cs = cs - rb * kSqrt2;            // ~7701.96
    const float inner_r = std::max(1.0f, rc - rb);     // 256 uu corner arc on flat floor
    const float ox = flat_ex - inner_r;                // 3584
    const float oy = flat_ey - inner_r;                // 4608
    const float oc = flat_cs - inner_r * kSqrt2;       // ~7339.92

    // Futura Garden vibrant emerald mowed turf stripes (alternating rich botanical greens)
    constexpr int kTilesX = 12;
    constexpr int kTilesY = 16;
    const float dx = (2.0f * flat_ex) / kTilesX;
    const float dy = (2.0f * flat_ey) / kTilesY;

    auto inside_flat_bowl = [&](float x, float y) noexcept {
        const float ax = std::fabs(x);
        const float ay = std::fabs(y);
        if (ax > flat_ex + 1.0f || ay > flat_ey + 1.0f) return false;
        if (ax + ay > flat_cs + 1.0f) return false;
        return true;
    };

    for (int ix = 0; ix < kTilesX; ++ix) {
        for (int iy = 0; iy < kTilesY; ++iy) {
            const float x0 = -flat_ex + ix * dx;
            const float x1 = x0 + dx;
            const float y0 = -flat_ey + iy * dy;
            const float y1 = y0 + dy;
            const float xm = 0.5f * (x0 + x1);
            const float ym = 0.5f * (y0 + y1);

            if (!inside_flat_bowl(xm, ym)) {
                continue;
            }

            // Crisp graphite / slate-blue arcade-sport pitch bands (neutral so Blue/Orange cars & silver ball pop)
            const bool stripe_y = (iy & 1) == 0;
            const bool checker = ((ix + iy) & 1) == 0;
            const bool blue_half = (ym < 0.0f);
            Vec3 col;
            if (stripe_y) {
                col = checker
                          ? (blue_half ? Vec3{0.14f, 0.18f, 0.24f} : Vec3{0.16f, 0.18f, 0.23f})
                          : (blue_half ? Vec3{0.16f, 0.20f, 0.27f} : Vec3{0.18f, 0.20f, 0.25f});
            } else {
                col = checker
                          ? (blue_half ? Vec3{0.19f, 0.23f, 0.30f} : Vec3{0.21f, 0.23f, 0.29f})
                          : (blue_half ? Vec3{0.21f, 0.25f, 0.33f} : Vec3{0.23f, 0.25f, 0.31f});
            }

            // Clip tile cleanly to flat bowl octagon bevel so it never pokes through the curved ramp
            auto clip_pt = [&](float x, float y) noexcept -> Vec3 {
                const float sx = (x >= 0.0f) ? 1.0f : -1.0f;
                const float sy = (y >= 0.0f) ? 1.0f : -1.0f;
                float ax = std::min(std::fabs(x), flat_ex);
                float ay = std::min(std::fabs(y), flat_ey);
                const float over = (ax + ay) - flat_cs;
                if (over > 0.0f) {
                    ax -= over * 0.5f;
                    ay -= over * 0.5f;
                }
                return {sx * ax, sy * ay, 0.0f};
            };
            const Vec3 p0 = clip_pt(x0, y0);
            const Vec3 p1 = clip_pt(x1, y0);
            const Vec3 p2 = clip_pt(x1, y1);
            const Vec3 p3 = clip_pt(x0, y1);
            if ((p1 - p0).Cross(p2 - p0).z > 1.0f) {
                AddQuad(mesh, p0, p1, p2, p3, col, &up);
            }
        }
    }

    // Fill flat floor corner bevel wedges cleanly up to inner ramp base (Z = -0.5f underlay)
    const Vec3 turf_base{0.17f, 0.20f, 0.26f};
    const float b_cx = flat_cs - flat_ey;
    const float b_cy = flat_cs - flat_ex;
    AddTriangle(mesh, { b_cx,  b_cy, -0.5f}, { flat_ex,  b_cy, -0.5f}, { b_cx,  flat_ey, -0.5f}, turf_base, &up);
    AddTriangle(mesh, {-b_cx,  b_cy, -0.5f}, {-b_cx,  flat_ey, -0.5f}, {-flat_ex,  b_cy, -0.5f}, turf_base, &up);
    AddTriangle(mesh, {-b_cx, -b_cy, -0.5f}, {-flat_ex, -b_cy, -0.5f}, {-b_cx, -flat_ey, -0.5f}, turf_base, &up);
    AddTriangle(mesh, { b_cx, -b_cy, -0.5f}, { b_cx, -flat_ey, -0.5f}, { flat_ex, -b_cy, -0.5f}, turf_base, &up);
    // Goal mouth floor aprons bridging flat_ey..ey cleanly across goal opening (|x| <= gw + rb)
    const Vec3 apron_blue{0.13f, 0.20f, 0.30f};
    const Vec3 apron_orange{0.24f, 0.19f, 0.20f};
    AddQuad(mesh, {-gw - rb, -ey, 0.0f}, {gw + rb, -ey, 0.0f}, {gw + rb, -flat_ey, 0.0f}, {-gw - rb, -flat_ey, 0.0f},
            apron_blue, &up);
    AddQuad(mesh, {-gw - rb, flat_ey, 0.0f}, {gw + rb, flat_ey, 0.0f}, {gw + rb, ey, 0.0f}, {-gw - rb, ey, 0.0f},
            apron_orange, &up);

    // Goal floor extensions (deep high-contrast Blue #00B8FF vs Orange #FF6A00 goal bays)
    AddQuad(mesh, {-gw, -ey - gd, 0.0f}, {gw, -ey - gd, 0.0f}, {gw, -ey, 0.0f}, {-gw, -ey, 0.0f},
            {0.05f, 0.24f, 0.46f}, &up);
    AddQuad(mesh, {-gw, ey, 0.0f}, {gw, ey, 0.0f}, {gw, ey + gd, 0.0f}, {-gw, ey + gd, 0.0f},
            {0.46f, 0.20f, 0.06f}, &up);

    // Field markings at Z = 1.8f (crisp high-contrast white/silver + Blue/Orange team accents)
    const float mz = 1.8f;
    const Vec3 line_ivory{0.94f, 0.96f, 0.99f};
    const Vec3 line_gold{0.58f, 0.72f, 0.92f};
    const Vec3 blue_glow{0.00f, 0.72f, 1.00f};   // #00B8FF
    const Vec3 orange_glow{1.00f, 0.42f, 0.00f}; // #FF6A00

    // Midfield line + crisp center accent
    AddLineRect(mesh, -flat_ex, 0.0f, flat_ex, 0.0f, mz, 44.0f, line_ivory);
    AddLineRect(mesh, -flat_ex, 0.0f, flat_ex, 0.0f, mz + 0.4f, 14.0f, line_gold);

    // Dual concentric center rings (outer crisp white R=820, inner steel-blue ring R=340)
    constexpr int kCircleSegs = 48;
    auto add_ring = [&](float r_in, float r_out, float z_h, const Vec3& col) {
        for (int i = 0; i < kCircleSegs; ++i) {
            const float a0 = (2.0f * kPi * i) / kCircleSegs;
            const float a1 = (2.0f * kPi * (i + 1)) / kCircleSegs;
            AddQuad(mesh,
                    {std::cos(a0) * r_in,  std::sin(a0) * r_in,  z_h},
                    {std::cos(a0) * r_out, std::sin(a0) * r_out, z_h},
                    {std::cos(a1) * r_out, std::sin(a1) * r_out, z_h},
                    {std::cos(a1) * r_in,  std::sin(a1) * r_in,  z_h},
                    col, &up);
        }
    };
    add_ring(792.0f, 836.0f, mz, line_ivory);
    add_ring(318.0f, 346.0f, mz, line_gold);

    // Center kickoff diamond emblem
    AddQuad(mesh, {0.0f, -88.0f, mz + 0.4f}, {88.0f, 0.0f, mz + 0.4f},
            {0.0f, 88.0f, mz + 0.4f}, {-88.0f, 0.0f, mz + 0.4f}, line_ivory, &up);

    // Penalty boxes + team-tinted goal box accent lines (Blue & Orange)
    const float pb_x = 1380.0f;
    const float pb_y = 3820.0f;
    AddLineRect(mesh, -pb_x, -flat_ey, -pb_x, -pb_y, mz, 34.0f, line_ivory);
    AddLineRect(mesh,  pb_x, -flat_ey,  pb_x, -pb_y, mz, 34.0f, line_ivory);
    AddLineRect(mesh, -pb_x, -pb_y,     pb_x, -pb_y, mz, 34.0f, line_ivory);
    AddLineRect(mesh, -pb_x + 120.0f, -pb_y - 24.0f, pb_x - 120.0f, -pb_y - 24.0f, mz + 0.3f, 12.0f, blue_glow);

    AddLineRect(mesh, -pb_x, flat_ey, -pb_x, pb_y, mz, 34.0f, line_ivory);
    AddLineRect(mesh,  pb_x, flat_ey,  pb_x, pb_y, mz, 34.0f, line_ivory);
    AddLineRect(mesh, -pb_x, pb_y,     pb_x, pb_y, mz, 34.0f, line_ivory);
    AddLineRect(mesh, -pb_x + 120.0f, pb_y + 24.0f, pb_x - 120.0f, pb_y + 24.0f, mz + 0.3f, 12.0f, orange_glow);

    // Glowing goal lines + interior goal depth floor grid lines
    AddLineRect(mesh, -gw, -ey, gw, -ey, mz + 0.6f, 52.0f, blue_glow);
    AddLineRect(mesh, -gw,  ey, gw,  ey, mz + 0.6f, 52.0f, orange_glow);
    AddLineRect(mesh, -gw + 30.0f, -ey - gd * 0.5f, gw - 30.0f, -ey - gd * 0.5f, mz + 0.4f, 14.0f, blue_glow);
    AddLineRect(mesh, -gw + 30.0f,  ey + gd * 0.5f, gw - 30.0f,  ey + gd * 0.5f, mz + 0.4f, 14.0f, orange_glow);

    // Touchline ivory-marble border framing the base of the curved ramps
    (void)ox; (void)oy; (void)oc;

    return mesh;
}

MeshData GenerateArenaWalls() {
    MeshData mesh;
    const float ex = cfg::ARENA_EXTENT_X;         // 4096
    const float ey = cfg::ARENA_EXTENT_Y;         // 5120
    const float hz = cfg::ARENA_HEIGHT_Z;         // 2044
    const float cs = cfg::CORNER_BEVEL_SUM;       // 8064
    const float r_bot_max = cfg::FLOOR_WALL_RADIUS;   // 256
    const float r_top = cfg::WALL_CEILING_RADIUS;     // 512
    const float rc = cfg::CORNER_WALL_RADIUS;         // 512
    const float gw = cfg::GOAL_HALF_WIDTH;            // 892.755
    const float gh = cfg::GOAL_HEIGHT;                // 642.775
    const float gd = cfg::GOAL_DEPTH;                 // 880
    const float pr = cfg::GOAL_POST_RADIUS;           // 32

    constexpr float kSqrt2 = 1.4142135623730950488f;

    // =========================================================================
    // 1. EXACT PHYSICS-MATCHED ROUNDED BOWL PERIMETER (CCW viewed from +Z)
    //    Matches BowlHorizontalSDF in src/physics/arena.cpp to the exact unit!
    // =========================================================================
    struct PerimPt {
        float x, y;
        float nx, ny; // Inward unit horizontal normal
        bool goal_opening; // True when on end-wall inside |x| < gw
        float r_bot;       // Exact floor-to-wall fillet radius at this perimeter sample
    };

    const float ox = ex - rc;                  // 3584
    const float oy = ey - rc;                  // 4608
    const float oc = cs - rc * kSqrt2;         // 7339.918
    const float v1y = oc - ox;                 // 3755.918 (arc center 1 Y)
    const float v2x = oc - oy;                 // 2731.918 (arc center 2 X)

    std::vector<PerimPt> perim;
    perim.reserve(160);

    auto push_pt = [&](float x, float y, float nx, float ny, bool is_end_wall = false) {
        const float len = std::hypot(nx, ny);
        if (len > 1e-6f) {
            nx /= len;
            ny /= len;
        }
        const float ax = std::fabs(x);
        const bool in_goal = is_end_wall && (ax < gw - 0.5f);
        float rb = r_bot_max;
        if (is_end_wall && ax < gw + r_bot_max) {
            if (ax <= gw) {
                rb = 0.0f;
            } else {
                rb = r_bot_max * ((ax - gw) / r_bot_max);
            }
        }
        if (!perim.empty()) {
            const auto& prev = perim.back();
            if (std::hypot(x - prev.x, y - prev.y) < 1.0f) {
                return;
            }
        }
        perim.push_back({x, y, nx, ny, in_goal, rb});
    };

    auto push_line = [&](float x0, float y0, float x1, float y1, float nx, float ny, int segs, bool is_end_wall = false) {
        for (int i = 0; i <= segs; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(segs);
            push_pt(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, nx, ny, is_end_wall);
        }
    };

    auto push_arc = [&](float cx, float cy, float a0_deg, float a1_deg, int segs) {
        for (int i = 0; i <= segs; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(segs);
            const float rad = (a0_deg + (a1_deg - a0_deg) * t) * (kPi / 180.0f);
            const float ca = std::cos(rad);
            const float sa = std::sin(rad);
            // Outward radial direction is (ca, sa); inward normal is (-ca, -sa)
            push_pt(cx + rc * ca, cy + rc * sa, -ca, -sa, false);
        }
    };

    // Walk full perimeter CCW starting from Blue Goal right post (+gw, -ey)
    // Bottom end-wall right side (Y = -ey, normal +Y)
    push_line(gw, -ey, gw + r_bot_max, -ey, 0.0f, 1.0f, 3, true);
    push_line(gw + r_bot_max, -ey, v2x, -ey, 0.0f, 1.0f, 3, true);
    // SE Corner: arc2 (-90 -> -45), 45-deg bevel, arc1 (-45 -> 0)
    push_arc( v2x, -oy, -90.0f, -45.0f, 4);
    push_arc(  ox, -v1y, -45.0f,   0.0f, 4);
    // Right side wall (X = +ex, normal -X), split at Y = 0
    push_line(ex, -v1y, ex, 0.0f, -1.0f, 0.0f, 4);
    push_line(ex,  0.0f, ex, v1y, -1.0f, 0.0f, 4);
    // NE Corner: arc1 (0 -> 45), 45-deg bevel, arc2 (45 -> 90)
    push_arc(  ox,  v1y,  0.0f,  45.0f, 4);
    push_arc( v2x,   oy, 45.0f,  90.0f, 4);
    // Orange end-wall (Y = +ey, normal -Y): right -> goal -> left
    push_line(v2x, ey, gw + r_bot_max, ey, 0.0f, -1.0f, 3, true);
    push_line(gw + r_bot_max, ey, gw, ey, 0.0f, -1.0f, 3, true);
    push_line(gw, ey, -gw, ey, 0.0f, -1.0f, 4, true); // Orange goal opening span
    push_line(-gw, ey, -(gw + r_bot_max), ey, 0.0f, -1.0f, 3, true);
    push_line(-(gw + r_bot_max), ey, -v2x, ey, 0.0f, -1.0f, 3, true);
    // NW Corner: arc2 (90 -> 135), 45-deg bevel, arc1 (135 -> 180)
    push_arc(-v2x,   oy,  90.0f, 135.0f, 4);
    push_arc( -ox,  v1y, 135.0f, 180.0f, 4);
    // Left side wall (X = -ex, normal +X), split at Y = 0
    push_line(-ex,  v1y, -ex,  0.0f, 1.0f, 0.0f, 4);
    push_line(-ex, 0.0f, -ex, -v1y,  1.0f, 0.0f, 4);
    // SW Corner: arc1 (180 -> 225), 45-deg bevel, arc2 (225 -> 270)
    push_arc( -ox, -v1y, 180.0f, 225.0f, 4);
    push_arc(-v2x,  -oy, 225.0f, 270.0f, 4);
    // Blue end-wall left side -> goal opening -> back to (+gw, -ey)
    push_line(-v2x, -ey, -(gw + r_bot_max), -ey, 0.0f, 1.0f, 3, true);
    push_line(-(gw + r_bot_max), -ey, -gw, -ey, 0.0f, 1.0f, 3, true);
    push_line(-gw, -ey, gw, -ey, 0.0f, 1.0f, 4, true); // Blue goal opening span

    // Arcade-Sport Slate-Blue / Graphite Wall & Glass Palette
    const Vec3 ivory_stone{0.78f, 0.83f, 0.90f};
    const Vec3 warm_marble{0.20f, 0.24f, 0.31f};
    const Vec3 gold_trim{0.92f, 0.95f, 0.99f};
    const Vec3 ramp_blue{0.00f, 0.72f, 1.00f};   // #00B8FF
    const Vec3 ramp_orange{1.00f, 0.42f, 0.00f}; // #FF6A00
    const Vec3 glass_blue{0.22f, 0.36f, 0.52f};
    const Vec3 glass_orange{0.34f, 0.28f, 0.36f};
    const Vec3 glass_upper{0.24f, 0.31f, 0.42f};
    const Vec3 ceil_glass{0.28f, 0.36f, 0.48f};

    // Helper: push smooth quad as 2 non-degenerate inward-facing triangles
    auto add_smooth_quad = [&](const Vec3& p0, const Vec3& n0,
                               const Vec3& p1, const Vec3& n1,
                               const Vec3& p2, const Vec3& n2,
                               const Vec3& p3, const Vec3& n3,
                               const Vec3& col) {
        auto emit_tri = [&](Vec3 a, Vec3 na, Vec3 b, Vec3 nb, Vec3 c, Vec3 nc) {
            Vec3 g = (b - a).Cross(c - a);
            const float g_len_sq = g.LengthSq();
            if (g_len_sq < 1e-2f) return;
            Vec3 gn = g / std::sqrt(g_len_sq);
            const Vec3 avg_n = (na + nb + nc).NormalizedSafe(gn);
            if (gn.Dot(avg_n) < 0.0f) {
                std::swap(b, c);
                std::swap(nb, nc);
                gn = -gn;
            }
            auto fix_n = [&](const Vec3& n) noexcept -> Vec3 {
                const Vec3 nu = n.NormalizedSafe(gn);
                return (gn.Dot(nu) > 0.15f) ? nu : gn;
            };
            const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
            mesh.vertices.push_back({a, fix_n(na), col});
            mesh.vertices.push_back({b, fix_n(nb), col});
            mesh.vertices.push_back({c, fix_n(nc), col});
            mesh.indices.push_back(base + 0);
            mesh.indices.push_back(base + 1);
            mesh.indices.push_back(base + 2);
        };
        emit_tri(p0, n0, p1, n1, p2, n2);
        emit_tri(p0, n0, p2, n2, p3, n3);
    };

    // Vertical profile along every perimeter edge:
    //   - Bottom curved ramp (r_bot = 256 uu, 5 smooth arc bands) — VISIBLY CURVED!
    //   - Mid lower ivory/team wall + tall Futura Garden greenhouse glass wall
    //   - Top curved wall-to-ceiling transition (r_top = 512 uu, 5 smooth arc bands)
#if defined(GEKKO)
    constexpr int kBotSegs = 3;
    constexpr int kTopSegs = 3;
#else
    constexpr int kBotSegs = 5;
    constexpr int kTopSegs = 5;
#endif

    const size_t Np = perim.size();
    for (size_t i = 0; i < Np; ++i) {
        const PerimPt& A = perim[i];
        const PerimPt& B = perim[(i + 1) % Np];

        const float mid_y = 0.5f * (A.y + B.y);
        const float mid_x = 0.5f * (A.x + B.x);
        const bool is_blue = (mid_y < 0.0f);
        const bool is_mid_stripe = (std::fabs(mid_y) < 120.0f && std::fabs(mid_x) > ex - 600.0f);
        const bool is_goal_span = (A.goal_opening || B.goal_opening) &&
                                  (std::fabs(mid_x) < gw - 1.0f) &&
                                  (std::fabs(mid_y) > ey - 10.0f);

        const Vec3 team_ramp = is_mid_stripe ? gold_trim : (is_blue ? ramp_blue : ramp_orange);
        const Vec3 wall_glass = is_mid_stripe ? ivory_stone : (is_blue ? glass_blue : glass_orange);

        // 1A. Bottom floor-to-wall curved ramp (Z = 0 .. r_bot) — omitted across goal mouth!
        if (!is_goal_span) {
            for (int s = 0; s < kBotSegs; ++s) {
                const float th0 = (0.5f * kPi * s) / kBotSegs;
                const float th1 = (0.5f * kPi * (s + 1)) / kBotSegs;
                const float s0 = std::sin(th0), c0 = std::cos(th0);
                const float s1 = std::sin(th1), c1 = std::cos(th1);

                auto eval_bot = [](const PerimPt& P, float sn, float cs_v, Vec3& pos, Vec3& norm) {
                    const float rb = P.r_bot;
                    const float inset = rb * (1.0f - sn);
                    pos = {P.x + P.nx * inset, P.y + P.ny * inset, rb * (1.0f - cs_v)};
                    norm = (rb > 1.0f) ? Vec3{P.nx * sn, P.ny * sn, cs_v} : Vec3{P.nx, P.ny, 0.0f};
                };

                Vec3 pA0, nA0, pB0, nB0, pB1, nB1, pA1, nA1;
                eval_bot(A, s0, c0, pA0, nA0);
                eval_bot(B, s0, c0, pB0, nB0);
                eval_bot(B, s1, c1, pB1, nB1);
                eval_bot(A, s1, c1, pA1, nA1);

                // Crisp Futura Garden ramp visual cues so the curve reads effortlessly at 100 km/h:
                // band 0 (floor lip): ivory marble, band 1-2: luminous team blue/orange, band 3: gold pinstripe, band 4: warm ivory wall base
                Vec3 band_col = warm_marble;
                if (s == 0) band_col = ivory_stone;
                else if (s == 1 || s == 2) band_col = team_ramp;
                else if (s == 3) band_col = gold_trim;
                else band_col = ivory_stone;

                add_smooth_quad(pA0, nA0, pB0, nB0, pB1, nB1, pA1, nA1, band_col);
            }

            // 1B. Lower vertical wall (Z = r_bot .. gh = 642.775)
            const Vec3 nA{A.nx, A.ny, 0.0f};
            const Vec3 nB{B.nx, B.ny, 0.0f};
            const float zA0 = A.r_bot;
            const float zB0 = B.r_bot;
            const float z_mid = 360.0f;
            add_smooth_quad({A.x, A.y, zA0}, nA, {B.x, B.y, zB0}, nB,
                            {B.x, B.y, z_mid}, nB, {A.x, A.y, z_mid}, nA, warm_marble);
            add_smooth_quad({A.x, A.y, z_mid}, nA, {B.x, B.y, z_mid}, nB,
                            {B.x, B.y, gh}, nB, {A.x, A.y, gh}, nA, wall_glass);
        }

        // 1C. Upper vertical Futura Garden greenhouse glass wall (Z = gh .. hz - r_top = 1532)
        {
            const Vec3 nA{A.nx, A.ny, 0.0f};
            const Vec3 nB{B.nx, B.ny, 0.0f};
            const float z_band1 = 700.0f;  // Architectural ivory cornice band right at crossbar height!
            const float z_band2 = 1480.0f; // Upper gold/ivory frieze before ceiling curve
            const float z_top_start = hz - r_top; // 1532.0f

            add_smooth_quad({A.x, A.y, gh}, nA, {B.x, B.y, gh}, nB,
                            {B.x, B.y, z_band1}, nB, {A.x, A.y, z_band1}, nA, ivory_stone);
            add_smooth_quad({A.x, A.y, z_band1}, nA, {B.x, B.y, z_band1}, nB,
                            {B.x, B.y, z_band2}, nB, {A.x, A.y, z_band2}, nA,
                            ((i & 1) == 0) ? wall_glass : glass_upper);
            add_smooth_quad({A.x, A.y, z_band2}, nA, {B.x, B.y, z_band2}, nB,
                            {B.x, B.y, z_top_start}, nB, {A.x, A.y, z_top_start}, nA, gold_trim);
        }

        // 1D. Top wall-to-ceiling curved transition (Z = 1532 .. 2044, R_top = 512 uu) — VISIBLY CURVED!
        for (int s = 0; s < kTopSegs; ++s) {
            const float th0 = (0.5f * kPi * s) / kTopSegs;
            const float th1 = (0.5f * kPi * (s + 1)) / kTopSegs;
            const float s0 = std::sin(th0), c0 = std::cos(th0);
            const float s1 = std::sin(th1), c1 = std::cos(th1);

            auto eval_top = [&](const PerimPt& P, float sn, float cs_v, Vec3& pos, Vec3& norm) {
                const float inset = r_top * (1.0f - cs_v);
                pos = {P.x + P.nx * inset, P.y + P.ny * inset, hz - r_top * (1.0f - sn)};
                norm = {P.nx * cs_v, P.ny * cs_v, -sn};
            };

            Vec3 pA0, nA0, pB0, nB0, pB1, nB1, pA1, nA1;
            eval_top(A, s0, c0, pA0, nA0);
            eval_top(B, s0, c0, pB0, nB0);
            eval_top(B, s1, c1, pB1, nB1);
            eval_top(A, s1, c1, pA1, nA1);

            const Vec3 col = (s == kTopSegs - 1) ? ivory_stone : (((s & 1) == 0) ? ceil_glass : glass_upper);
            add_smooth_quad(pA0, nA0, pB0, nB0, pB1, nB1, pA1, nA1, col);
        }

        // 1E. Subtle vertical white Futura Garden greenhouse rib mullions every 4 perimeter steps
        if (!is_goal_span && (i % 4 == 0)) {
            const Vec3 n_in{A.nx, A.ny, 0.0f};
            const Vec3 t_dir{-A.ny, A.nx, 0.0f};
            const float hw = 26.0f;
            const Vec3 c0{A.x + A.nx * 3.0f, A.y + A.ny * 3.0f, A.r_bot + 10.0f};
            const Vec3 c1{A.x + A.nx * 3.0f, A.y + A.ny * 3.0f, hz - r_top};
            AddQuad(mesh, c0 - t_dir * hw, c0 + t_dir * hw, c1 + t_dir * hw, c1 - t_dir * hw, ivory_stone, &n_in);
        }
    }

    // =========================================================================
    // 2. DEPTH-CLEAR GOAL CAGES, NETTING RIBS & ILLUMINATED GOALPOST PORTALS
    // =========================================================================
    const Vec3 n_py{0, 1, 0}, n_ny{0, -1, 0}, n_left{1, 0, 0}, n_right{-1, 0, 0}, n_nz{0, 0, -1};
    const Vec3 cage_blue{0.07f, 0.17f, 0.30f};
    const Vec3 cage_blue_back{0.10f, 0.26f, 0.44f};
    const Vec3 net_blue{0.26f, 0.80f, 1.00f};
    AddQuad(mesh, {gw, -ey - gd, 0.0f}, {-gw, -ey - gd, 0.0f}, {-gw, -ey - gd, gh}, {gw, -ey - gd, gh}, cage_blue_back, &n_py);
    AddQuad(mesh, {-gw, -ey - gd, 0.0f}, {-gw, -ey, 0.0f}, {-gw, -ey, gh}, {-gw, -ey - gd, gh}, cage_blue, &n_left);
    AddQuad(mesh, {gw, -ey, 0.0f}, {gw, -ey - gd, 0.0f}, {gw, -ey - gd, gh}, {gw, -ey, gh}, cage_blue, &n_right);
    AddQuad(mesh, {-gw, -ey, gh}, {gw, -ey, gh}, {gw, -ey - gd, gh}, {-gw, -ey - gd, gh}, cage_blue, &n_nz);

    const Vec3 cage_orange{0.28f, 0.13f, 0.06f};
    const Vec3 cage_orange_back{0.42f, 0.20f, 0.08f};
    const Vec3 net_orange{1.00f, 0.56f, 0.16f};
    AddQuad(mesh, {-gw, ey + gd, 0.0f}, {gw, ey + gd, 0.0f}, {gw, ey + gd, gh}, {-gw, ey + gd, gh}, cage_orange_back, &n_ny);
    AddQuad(mesh, {-gw, ey, 0.0f}, {-gw, ey + gd, 0.0f}, {-gw, ey + gd, gh}, {-gw, ey, gh}, cage_orange, &n_left);
    AddQuad(mesh, {gw, ey + gd, 0.0f}, {gw, ey, 0.0f}, {gw, ey, gh}, {gw, ey + gd, gh}, cage_orange, &n_right);
    AddQuad(mesh, {-gw, ey + gd, gh}, {gw, ey + gd, gh}, {gw, ey, gh}, {-gw, ey, gh}, cage_orange, &n_nz);

    // Goal netting & depth-frame ribs inside both cages (inward normals, crisp parallax depth cues)
    for (int side = -1; side <= 1; side += 2) {
        const bool is_blue = (side < 0);
        const float y_front = is_blue ? -ey : ey;
        const float y_back = is_blue ? (-ey - gd) : (ey + gd);
        const float y_mid_dir = is_blue ? -1.0f : 1.0f;
        const Vec3 n_back = is_blue ? n_py : n_ny;
        const Vec3& net_col = is_blue ? net_blue : net_orange;
        const Vec3& frame_col = is_blue ? ramp_blue : ramp_orange;

        // Vertical net ribs along back wall
        for (int gx = -4; gx <= 4; ++gx) {
            const float x = (gw * 0.85f) * (static_cast<float>(gx) / 4.0f);
            const float y_b = y_back - y_mid_dir * 4.0f;
            if (is_blue) {
                AddQuad(mesh, {x + 8.0f, y_b, 8.0f}, {x - 8.0f, y_b, 8.0f},
                        {x - 8.0f, y_b, gh - 8.0f}, {x + 8.0f, y_b, gh - 8.0f}, net_col, &n_back);
            } else {
                AddQuad(mesh, {x - 8.0f, y_b, 8.0f}, {x + 8.0f, y_b, 8.0f},
                        {x + 8.0f, y_b, gh - 8.0f}, {x - 8.0f, y_b, gh - 8.0f}, net_col, &n_back);
            }
        }
        // Horizontal net & depth ribs across back, side walls, and roof
        for (int gz = 1; gz <= 3; ++gz) {
            const float z = gh * (static_cast<float>(gz) / 4.0f);
            const float y_b = y_back - y_mid_dir * 4.0f;
            if (is_blue) {
                AddQuad(mesh, {gw - 8.0f, y_b, z - 7.0f}, {-gw + 8.0f, y_b, z - 7.0f},
                        {-gw + 8.0f, y_b, z + 7.0f}, {gw - 8.0f, y_b, z + 7.0f}, net_col, &n_back);
                AddQuad(mesh, {-gw + 4.0f, y_back, z - 7.0f}, {-gw + 4.0f, y_front, z - 7.0f},
                        {-gw + 4.0f, y_front, z + 7.0f}, {-gw + 4.0f, y_back, z + 7.0f}, net_col, &n_left);
                AddQuad(mesh, {gw - 4.0f, y_front, z - 7.0f}, {gw - 4.0f, y_back, z - 7.0f},
                        {gw - 4.0f, y_back, z + 7.0f}, {gw - 4.0f, y_front, z + 7.0f}, net_col, &n_right);
            } else {
                AddQuad(mesh, {-gw + 8.0f, y_b, z - 7.0f}, {gw - 8.0f, y_b, z - 7.0f},
                        {gw - 8.0f, y_b, z + 7.0f}, {-gw + 8.0f, y_b, z + 7.0f}, net_col, &n_back);
                AddQuad(mesh, {-gw + 4.0f, y_front, z - 7.0f}, {-gw + 4.0f, y_back, z - 7.0f},
                        {-gw + 4.0f, y_back, z + 7.0f}, {-gw + 4.0f, y_front, z + 7.0f}, net_col, &n_left);
                AddQuad(mesh, {gw - 4.0f, y_back, z - 7.0f}, {gw - 4.0f, y_front, z - 7.0f},
                        {gw - 4.0f, y_front, z + 7.0f}, {gw - 4.0f, y_back, z + 7.0f}, net_col, &n_right);
            }
        }
        // Deep rear goal frame pillars & roof depth bars
        AddBox(mesh, {-gw + 14.0f, y_back - y_mid_dir * 14.0f, gh * 0.5f}, {14.0f, 14.0f, gh * 0.5f}, frame_col);
        AddBox(mesh, { gw - 14.0f, y_back - y_mid_dir * 14.0f, gh * 0.5f}, {14.0f, 14.0f, gh * 0.5f}, frame_col);
        AddBox(mesh, {0.0f, y_back - y_mid_dir * 14.0f, gh - 14.0f}, {gw - 14.0f, 14.0f, 14.0f}, frame_col);
        AddBox(mesh, {-gw + 14.0f, 0.5f * (y_front + y_back), gh - 14.0f}, {12.0f, gd * 0.5f, 12.0f}, frame_col);
        AddBox(mesh, { gw - 14.0f, 0.5f * (y_front + y_back), gh - 14.0f}, {12.0f, gd * 0.5f, 12.0f}, frame_col);
    }

    // Goalpost & Crossbar frames (crisp illuminated Blue #00B8FF vs Orange #FF6A00 portals)
    AddBox(mesh, {-gw, -ey, gh * 0.5f}, {pr, pr, gh * 0.5f}, ramp_blue);
    AddBox(mesh, { gw, -ey, gh * 0.5f}, {pr, pr, gh * 0.5f}, ramp_blue);
    AddBox(mesh, {0.0f, -ey, gh}, {gw + pr, pr, pr}, ramp_blue);

    AddBox(mesh, {-gw, ey, gh * 0.5f}, {pr, pr, gh * 0.5f}, ramp_orange);
    AddBox(mesh, { gw, ey, gh * 0.5f}, {pr, pr, gh * 0.5f}, ramp_orange);
    AddBox(mesh, {0.0f, ey, gh}, {gw + pr, pr, pr}, ramp_orange);

    // =========================================================================
    // 3. FUTURA GARDEN SOLARPUNK EXTERIOR LANDMARKS (Overhead arches, trees & skyline!)
    //    Positioned cleanly outside the arena walls/ceiling for stunning views through the open dome!
    // =========================================================================
    // 3A. Overhead sweeping white-and-gold Solarpunk Greenhouse Arches spanning across X above ceiling!
    for (float ay : {-3000.0f, -1500.0f, 0.0f, 1500.0f, 3000.0f}) {
        constexpr int kArchSegs = 12;
        const float span_x = ex + 420.0f;
        const float z_base = hz + 40.0f;
        const float arch_rise = (std::fabs(ay) < 100.0f) ? 880.0f : 680.0f;
        const Vec3 arch_col = (std::fabs(ay) < 100.0f) ? gold_trim : ivory_stone;
        for (int s = 0; s < kArchSegs; ++s) {
            const float t0 = static_cast<float>(s) / kArchSegs;
            const float t1 = static_cast<float>(s + 1) / kArchSegs;
            const float x0 = -span_x + 2.0f * span_x * t0;
            const float x1 = -span_x + 2.0f * span_x * t1;
            const float z0 = z_base + arch_rise * std::sin(t0 * kPi);
            const float z1 = z_base + arch_rise * std::sin(t1 * kPi);
            const float xm = 0.5f * (x0 + x1);
            const float zm = 0.5f * (z0 + z1);
            AddBox(mesh, {xm, ay, zm}, {std::fabs(x1 - x0) * 0.52f, 58.0f, 52.0f}, arch_col);
        }
    }

    // 3B. Stylized Low-Poly Botanical Trees & Solarpunk Towers visible above the stadium horizon!
    const Vec3 trunk_col{0.44f, 0.31f, 0.20f};
    const Vec3 leaf_em{0.18f, 0.62f, 0.34f};
    const Vec3 leaf_mint{0.28f, 0.74f, 0.44f};
    const Vec3 leaf_blossom{0.96f, 0.68f, 0.78f}; // Futura Garden cherry/botanical accent trees!
    const Vec3 tower_white{0.92f, 0.94f, 0.96f};
    const Vec3 tower_glass{0.34f, 0.74f, 0.90f};

    auto add_tree = [&](float tx, float ty, float base_z, float scale, const Vec3& foliage) {
        const float th = 320.0f * scale;
        const float tr = 42.0f * scale;
        AddBox(mesh, {tx, ty, base_z + th * 0.5f}, {tr, tr, th * 0.5f}, trunk_col);
        // Sculpted 2-tier botanical canopy
        const float r1 = 220.0f * scale;
        const float r2 = 150.0f * scale;
        AddBox(mesh, {tx, ty, base_z + th + r1 * 0.55f}, {r1, r1, r1 * 0.62f}, foliage);
        AddBox(mesh, {tx, ty, base_z + th + r1 * 1.15f}, {r2, r2, r2 * 0.60f}, foliage * 1.08f);
    };

    // Botanical garden promenade flanking both sidelines above the arena perimeter
    for (int side = -1; side <= 1; side += 2) {
        const float bx = side * (ex + 540.0f);
        // Elevated white marble garden planter terrace
        AddBox(mesh, {bx, 0.0f, 1600.0f}, {260.0f, 3600.0f, 60.0f}, ivory_stone);
        AddBox(mesh, {bx, 0.0f, 1665.0f}, {220.0f, 3500.0f, 18.0f}, leaf_em);
        for (int ti = -3; ti <= 3; ++ti) {
            const float ty = ti * 980.0f;
            const Vec3& fcol = (ti == 0) ? leaf_blossom : ((ti & 1) ? leaf_mint : leaf_em);
            add_tree(bx, ty, 1675.0f, (ti == 0) ? 1.25f : 0.95f, fcol);
        }
    }

    // Distant futuristic Solarpunk spire towers framing the Blue & Orange sky behind the goals!
    auto add_spire = [&](float sx, float sy, float h, float w) {
        AddBox(mesh, {sx, sy, h * 0.5f}, {w, w, h * 0.5f}, tower_white);
        AddBox(mesh, {sx, sy, h * 0.55f}, {w * 1.04f, w * 0.52f, h * 0.36f}, tower_glass);
        AddBox(mesh, {sx, sy, h + 120.0f}, {w * 0.62f, w * 0.62f, 120.0f}, gold_trim);
    };
    add_spire(-2400.0f, -ey - 2200.0f, 3200.0f, 280.0f);
    add_spire( 2400.0f, -ey - 2200.0f, 3400.0f, 260.0f);
    add_spire(    0.0f, -ey - 2800.0f, 3900.0f, 320.0f);
    add_spire(-2400.0f,  ey + 2200.0f, 3300.0f, 280.0f);
    add_spire( 2400.0f,  ey + 2200.0f, 3100.0f, 260.0f);
    add_spire(    0.0f,  ey + 2800.0f, 3800.0f, 320.0f);

    return mesh;
}

MeshData GenerateArenaCeilingGridLines() {
    MeshData mesh;
    // Inset ceiling lattice by WALL_CEILING_RADIUS = 512 uu so it sits flush inside the curved top rim!
    constexpr float kSqrt2 = 1.4142135623730950488f;
    const float r_top = cfg::WALL_CEILING_RADIUS;
    const float ex = cfg::ARENA_EXTENT_X - r_top;
    const float ey = cfg::ARENA_EXTENT_Y - r_top;
    const float cz = cfg::ARENA_HEIGHT_Z - 2.0f;
    const float cs = cfg::CORNER_BEVEL_SUM - r_top * kSqrt2;
    const Vec3 down{0.0f, 0.0f, -1.0f};
    const Vec3 grid_col{0.92f, 0.94f, 0.96f};
    const Vec3 mid_gold{0.96f, 0.82f, 0.44f};

    auto push_seg = [&](const Vec3& a, const Vec3& b, const Vec3& col) {
        uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({a, down, col});
        mesh.vertices.push_back({b, down, col});
        mesh.indices.push_back(base);
        mesh.indices.push_back(base + 1);
    };

    // Grid lines along Y (constant X)
    for (float x = -3072.0f; x <= 3072.0f; x += 512.0f) {
        float max_y = std::min(ey, cs - std::fabs(x));
        if (max_y > 0.0f) {
            push_seg({x, -max_y, cz}, {x, max_y, cz}, grid_col);
        }
    }
    // Grid lines along X (constant Y)
    for (float y = -4096.0f; y <= 4096.0f; y += 512.0f) {
        float max_x = std::min(ex, cs - std::fabs(y));
        if (max_x > 0.0f) {
            Vec3 col = (std::fabs(y) < 1.0f) ? mid_gold : grid_col;
            push_seg({-max_x, y, cz}, {max_x, y, cz}, col);
        }
    }
    return mesh;
}

namespace {

inline Vec3 MirrorY(const Vec3& p) noexcept {
    return {p.x, -p.y, p.z};
}

void CarTri(MeshData& mesh, const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& color) {
    const Vec3 cross = (b - a).Cross(c - a);
    if (cross.LengthSq() <= 1e-8f) {
        return;
    }
    const Vec3 n = cross.Normalized();
    AddTriangle(mesh, a, b, c, color, &n);
}

void CarQuad(MeshData& mesh, const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3,
             const Vec3& color) {
    CarTri(mesh, p0, p1, p2, color);
    CarTri(mesh, p0, p2, p3, color);
}

void CarSymTri(MeshData& mesh, const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& color) {
    CarTri(mesh, a, b, c, color);
    CarTri(mesh, MirrorY(a), MirrorY(c), MirrorY(b), color);
}

void CarSymQuad(MeshData& mesh, const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3,
                const Vec3& color) {
    CarQuad(mesh, p0, p1, p2, p3, color);
    CarQuad(mesh, MirrorY(p0), MirrorY(p3), MirrorY(p2), MirrorY(p1), color);
}

// Closed watertight 6-face hexahedron using per-triangle normals (safe for non-planar faces).
// `bot` and `top` must be ordered CCW when viewed from +Z.
void CarHexahedron(MeshData& mesh,
                   const std::array<Vec3, 4>& bot,
                   const std::array<Vec3, 4>& top,
                   const Vec3& color_side,
                   const Vec3& color_top,
                   const Vec3& color_bot) {
    CarQuad(mesh, top[0], top[1], top[2], top[3], color_top);
    CarQuad(mesh, bot[3], bot[2], bot[1], bot[0], color_bot);
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) & 3;
        CarQuad(mesh, bot[i], bot[j], top[j], top[i], color_side);
    }
}

void CarSymHexahedron(MeshData& mesh,
                      const std::array<Vec3, 4>& bot,
                      const std::array<Vec3, 4>& top,
                      const Vec3& color_side,
                      const Vec3& color_top,
                      const Vec3& color_bot) {
    CarHexahedron(mesh, bot, top, color_side, color_top, color_bot);
    const std::array<Vec3, 4> m_bot = {{
        MirrorY(bot[3]), MirrorY(bot[2]), MirrorY(bot[1]), MirrorY(bot[0])
    }};
    const std::array<Vec3, 4> m_top = {{
        MirrorY(top[3]), MirrorY(top[2]), MirrorY(top[1]), MirrorY(top[0])
    }};
    CarHexahedron(mesh, m_bot, m_top, color_side, color_top, color_bot);
}

// Closed semicircular wheel-well liner arch spanning |Y| in [y_in, y_out].
void AddWheelWellLiner(MeshData& mesh,
                       float cx, float cz,
                       float a_start_deg, float a_end_deg,
                       float y_in, float y_out,
                       float r_in, float r_out_base,
                       const Vec3& trim) {
    constexpr int kSegs = 10;

    std::array<Vec3, kSegs + 1> in_yi{}, in_yo{}, out_yi{}, out_yo{};
    for (int i = 0; i <= kSegs; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(kSegs);
        const float ang = (a_start_deg + (a_end_deg - a_start_deg) * t) * (kPi / 180.0f);
        const float ca = std::cos(ang);
        const float sa = std::sin(ang);
        float r_out = r_out_base;
        if (cx < 0.0f && ca < 0.0f) {
            const float max_r = (-55.5f - cx) / ca;
            r_out = std::min(r_out, std::max(r_in + 0.10f, max_r));
        }
        in_yi[i]  = {cx + r_in  * ca, y_in,  cz + r_in  * sa};
        in_yo[i]  = {cx + r_in  * ca, y_out, cz + r_in  * sa};
        out_yi[i] = {cx + r_out * ca, y_in,  cz + r_out * sa};
        out_yo[i] = {cx + r_out * ca, y_out, cz + r_out * sa};
    }

    const bool ccw_inc = (a_end_deg > a_start_deg);
    for (int i = 0; i < kSegs; ++i) {
        const int a = ccw_inc ? i : (i + 1);
        const int b = ccw_inc ? (i + 1) : i;
        CarSymQuad(mesh, in_yi[a], in_yi[b], in_yo[b], in_yo[a], trim);
        CarSymQuad(mesh, out_yo[a], out_yo[b], out_yi[b], out_yi[a], trim);
        CarSymQuad(mesh, out_yi[a], out_yi[b], in_yi[b], in_yi[a], trim);
        CarSymQuad(mesh, in_yo[a], in_yo[b], out_yo[b], out_yo[a], trim);
    }

    const int i0 = ccw_inc ? 0 : kSegs;
    const int i1 = ccw_inc ? kSegs : 0;
    CarSymQuad(mesh, out_yi[i0], in_yi[i0], in_yo[i0], out_yo[i0], trim);
    CarSymQuad(mesh, in_yi[i1], out_yi[i1], out_yo[i1], in_yo[i1], trim);
}

// Closed octagonal exhaust nozzle (symmetric pair or single central when symmetric == false).
void AddOctagonalExhaust(MeshData& mesh, const Vec3& base_center,
                         float length, float r_outer, float r_inner,
                         float pitch_up_rad, float yaw_out_rad,
                         const Vec3& nozzle, const Vec3& bore,
                         bool symmetric = true) {
    constexpr int kSides = 8;
    const Vec3 fwd{
        -std::cos(pitch_up_rad) * std::cos(yaw_out_rad),
         std::cos(pitch_up_rad) * std::sin(yaw_out_rad),
         std::sin(pitch_up_rad)
    };
    const Vec3 dir = fwd.Normalized();
    const Vec3 side = dir.Cross(Vec3::UnitZ()).NormalizedSafe(Vec3::UnitY());
    const Vec3 up = side.Cross(dir).Normalized();

    const Vec3 tip_center = base_center + dir * length;
    const Vec3 recess_center = tip_center - dir * std::min(2.0f, length * 0.4f);

    std::array<Vec3, kSides> b_out{}, t_out{}, r_in{};
    for (int i = 0; i < kSides; ++i) {
        const float ang = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSides);
        const Vec3 radial = side * std::cos(ang) + up * std::sin(ang);
        b_out[i] = base_center + radial * r_outer;
        t_out[i] = tip_center + radial * r_outer;
        r_in[i]  = recess_center + radial * r_inner;
    }

    for (int i = 0; i < kSides; ++i) {
        const int j = (i + 1) % kSides;
        if (symmetric) {
            CarSymQuad(mesh, b_out[i], t_out[i], t_out[j], b_out[j], nozzle);
            CarSymQuad(mesh, t_out[i], r_in[i], r_in[j], t_out[j], bore);
        } else {
            CarQuad(mesh, b_out[i], t_out[i], t_out[j], b_out[j], nozzle);
            CarQuad(mesh, t_out[i], r_in[i], r_in[j], t_out[j], bore);
        }
    }
    for (int i = 1; i + 1 < kSides; ++i) {
        if (symmetric) {
            CarSymTri(mesh, b_out[0], b_out[i], b_out[i + 1], nozzle);
            CarSymTri(mesh, r_in[0], r_in[i + 1], r_in[i], bore);
        } else {
            CarTri(mesh, b_out[0], b_out[i], b_out[i + 1], nozzle);
            CarTri(mesh, r_in[0], r_in[i + 1], r_in[i], bore);
        }
    }
}

void CarSymTet(MeshData& mesh,
               const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3,
               const Vec3& col_a, const Vec3& col_b) {
    const bool flip = ((p1 - p0).Cross(p2 - p0).Dot(p3 - p0) > 0.0f);
    if (!flip) {
        CarSymTri(mesh, p0, p1, p2, col_a);
        CarSymTri(mesh, p0, p3, p1, col_b);
        CarSymTri(mesh, p1, p3, p2, col_b);
        CarSymTri(mesh, p2, p3, p0, col_a);
    } else {
        CarSymTri(mesh, p0, p2, p1, col_a);
        CarSymTri(mesh, p0, p1, p3, col_b);
        CarSymTri(mesh, p1, p2, p3, col_b);
        CarSymTri(mesh, p2, p0, p3, col_a);
    }
}

void CarSymWedge(MeshData& mesh,
                 const Vec3& a0, Vec3 a1, Vec3 a2,
                 const Vec3& b0, Vec3 b1, Vec3 b2,
                 const Vec3& col_a, const Vec3& col_b, const Vec3& col_side) {
    if ((a1 - a0).Cross(a2 - a0).Dot(b0 - a0) < 0.0f) {
        std::swap(a1, a2);
        std::swap(b1, b2);
    }
    CarSymTri(mesh, a0, a2, a1, col_a);
    CarSymTri(mesh, b0, b1, b2, col_b);
    CarSymQuad(mesh, a0, a1, b1, b0, col_side);
    CarSymQuad(mesh, a1, a2, b2, b1, col_side);
    CarSymQuad(mesh, a2, a0, b0, b2, col_side);
}

} // namespace

MeshData GenerateOctaneCar() {
    MeshData mesh;
    // Iconic open-wheel dune-buggy silhouette (chamfered nose, side pods, raked glass, twin shocks, high wing)
    const Vec3 paint{1.0f, 1.0f, 1.0f};
    const Vec3 trim{0.12f, 0.13f, 0.16f};
    const Vec3 trim_lt{0.20f, 0.22f, 0.27f};
    const Vec3 glass{0.07f, 0.12f, 0.19f};
    const Vec3 nozzle{0.28f, 0.32f, 0.38f};
    const Vec3 bore{0.05f, 0.06f, 0.08f};
    const Vec3 headlight{0.86f, 0.95f, 1.00f};
    const Vec3 taillight{0.96f, 0.16f, 0.18f};

    // Lower carbon skidplate / chassis spine (chamfered front & rear)
    CarHexahedron(mesh,
        {{{-44.0f, -24.0f, 4.2f}, { 69.0f, -18.0f, 4.6f}, { 69.0f, 18.0f, 4.6f}, {-44.0f, 24.0f, 4.2f}}},
        {{{-45.0f, -26.0f, 9.0f}, { 72.0f, -20.0f, 8.2f}, { 72.0f, 20.0f, 8.2f}, {-45.0f, 26.0f, 9.0f}}},
        trim, trim, trim);

    // Sculpted chamfered nose & sloped hood (X = +18 to +71)
    CarHexahedron(mesh,
        {{{ 18.0f, -24.0f, 8.2f}, { 71.5f, -19.5f, 8.0f}, { 71.5f, 19.5f, 8.0f}, { 18.0f, 24.0f, 8.2f}}},
        {{{ 18.0f, -22.0f, 24.2f}, { 68.0f, -15.5f, 15.2f}, { 68.0f, 15.5f, 15.2f}, { 18.0f, 22.0f, 24.2f}}},
        paint, paint, trim);
    // Raised center hood cowl ridge
    CarSymQuad(mesh, {68.0f, 0.0f, 16.4f}, {68.0f, 11.5f, 15.2f}, {20.0f, 14.0f, 24.2f}, {20.0f, 0.0f, 25.4f}, paint);
    CarSymQuad(mesh, {68.0f, 11.5f, 15.2f}, {68.0f, 15.5f, 15.2f}, {20.0f, 22.0f, 24.2f}, {20.0f, 14.0f, 24.2f}, paint);

    // Front bumper bar & LED headlights
    AddBox(mesh, {72.2f, 0.0f, 8.0f}, {2.4f, 21.0f, 2.2f}, trim_lt);
    CarSymHexahedron(mesh,
        {{{68.5f, 12.0f, 10.6f}, {71.5f, 12.0f, 10.6f}, {70.0f, 19.0f, 10.8f}, {67.5f, 19.0f, 10.8f}}},
        {{{67.5f, 12.0f, 14.2f}, {70.5f, 12.0f, 14.2f}, {69.0f, 18.8f, 14.0f}, {66.5f, 18.8f, 14.0f}}},
        headlight, headlight, trim);

    // Mid-body chamfered side pods & engine deck (X = -44 to +20, clear of wheel wells!)
    CarHexahedron(mesh,
        {{{-44.0f, -26.0f, 8.2f}, { 20.0f, -24.0f, 8.2f}, { 20.0f, 24.0f, 8.2f}, {-44.0f, 26.0f, 8.2f}}},
        {{{-43.0f, -24.0f, 26.2f}, { 20.0f, -22.5f, 24.2f}, { 20.0f, 22.5f, 24.2f}, {-43.0f, 24.0f, 26.2f}}},
        paint, paint, trim);
    // Angled side-pod air intakes (X = -16 to +19, Y = 22..29)
    CarSymWedge(mesh,
        {-16.0f, 22.0f, 7.5f}, {19.0f, 22.0f, 7.5f}, {19.0f, 29.0f, 10.5f},
        {-16.0f, 22.0f, 22.5f}, {19.0f, 22.0f, 21.0f}, {-16.0f, 27.5f, 16.5f},
        trim, paint, paint);

    // Distinct dark tinted cabin greenhouse + A/C pillars + crowned roof (Z = 38.6f)
    CarHexahedron(mesh,
        {{{-28.0f, -22.5f, 25.0f}, { 22.0f, -21.0f, 23.6f}, { 22.0f, 21.0f, 23.6f}, {-28.0f, 22.5f, 25.0f}}},
        {{{-20.0f, -17.5f, 38.0f}, {  3.5f, -17.0f, 37.8f}, {  3.5f, 17.0f, 37.8f}, {-20.0f, 17.5f, 38.0f}}},
        glass, trim, trim);
    // Crowned painted roof cap matching TopperMountPos(Octane) == {-5.5f, 0.0f, 38.6f}
    CarSymQuad(mesh, {-20.0f, 0.0f, 38.6f}, {3.5f, 0.0f, 38.6f}, {3.5f, 17.2f, 37.8f}, {-20.0f, 17.7f, 38.0f}, paint);
    // Painted A-pillars & C-pillars
    CarSymWedge(mesh,
        {19.5f, 19.5f, 23.8f}, {22.0f, 19.5f, 23.8f}, {20.5f, 22.5f, 23.6f},
        { 2.5f, 16.0f, 37.6f}, { 4.2f, 16.0f, 37.8f}, { 3.2f, 18.0f, 37.8f},
        paint, paint, paint);
    CarSymWedge(mesh,
        {-28.5f, 20.0f, 25.0f}, {-25.0f, 20.0f, 25.0f}, {-27.0f, 23.2f, 25.0f},
        {-20.5f, 16.2f, 37.8f}, {-18.0f, 16.2f, 38.0f}, {-19.5f, 18.2f, 38.0f},
        paint, paint, paint);

    // Open-wheel suspension wishbones (front & rear) + shock struts
    for (float sx : {36.0f, -34.0f}) {
        CarSymWedge(mesh,
            {sx - 4.5f, 18.0f, 10.5f}, {sx + 4.5f, 18.0f, 10.5f}, {sx, 28.5f, 10.5f},
            {sx - 3.5f, 18.0f, 12.6f}, {sx + 3.5f, 18.0f, 12.6f}, {sx, 28.5f, 12.0f},
            trim_lt, trim, trim);
    }

    // Rear diffuser, taillight bar, and twin octagonal exhaust nozzles
    CarHexahedron(mesh,
        {{{-46.5f, -20.0f, 9.0f}, {-40.0f, -20.0f, 4.5f}, {-40.0f, 20.0f, 4.5f}, {-46.5f, 20.0f, 9.0f}}},
        {{{-46.5f, -20.0f, 11.0f}, {-40.0f, -20.0f, 7.0f}, {-40.0f, 20.0f, 7.0f}, {-46.5f, 20.0f, 11.0f}}},
        trim, trim, trim);
    AddBox(mesh, {-44.0f, 0.0f, 22.8f}, {0.8f, 20.5f, 1.4f}, taillight);
    AddOctagonalExhaust(mesh, {-41.5f, 12.0f, 15.0f}, 6.0f, 4.2f, 2.8f, 0.12f, 0.05f, nozzle, bore, true);

    ApplyCarAtlasUVs(mesh, 0, mesh.indices.size(), false);

    // High cambered Octane rear wing + stanchions + endplates (mapped to WING band)
    CarSymWedge(mesh,
        {-41.0f, 17.5f, 25.0f}, {-34.5f, 17.5f, 25.0f}, {-37.5f, 19.5f, 25.0f},
        {-42.0f, 18.0f, 36.2f}, {-36.0f, 18.0f, 35.8f}, {-38.5f, 19.5f, 36.0f},
        trim, trim, trim);
    const size_t wing_start = mesh.indices.size();
    CarHexahedron(mesh,
        {{{-49.5f, -33.5f, 36.0f}, {-34.5f, -33.5f, 35.2f}, {-34.5f, 33.5f, 35.2f}, {-49.5f, 33.5f, 36.0f}}},
        {{{-50.0f, -33.5f, 39.2f}, {-35.0f, -33.5f, 37.8f}, {-35.0f, 33.5f, 37.8f}, {-50.0f, 33.5f, 39.2f}}},
        paint, paint, paint);
    CarSymWedge(mesh,
        {-51.0f, 33.5f, 33.5f}, {-34.0f, 33.5f, 33.5f}, {-46.0f, 33.5f, 40.2f},
        {-51.0f, 34.8f, 33.5f}, {-34.0f, 34.8f, 33.5f}, {-46.0f, 34.8f, 40.2f},
        paint, paint, paint);
    ApplyCarAtlasUVs(mesh, wing_start, mesh.indices.size(), true);

    return mesh;
}

MeshData GenerateFennecCar() {
    MeshData mesh;
    // Crisp rally hot-hatchback silhouette (chamfered bumper, wide wheel arches, raked hatch glass, twin exhausts)
    const Vec3 paint{1.0f, 1.0f, 1.0f};
    const Vec3 trim{0.12f, 0.13f, 0.16f};
    const Vec3 trim_lt{0.20f, 0.22f, 0.26f};
    const Vec3 glass{0.07f, 0.12f, 0.18f};
    const Vec3 nozzle{0.26f, 0.30f, 0.36f};
    const Vec3 bore{0.05f, 0.06f, 0.08f};
    const Vec3 headlight{0.88f, 0.96f, 1.00f};
    const Vec3 taillight{0.96f, 0.14f, 0.16f};

    // Underbody chassis spine & floorpan
    AddBox(mesh, {4.0f, 0.0f, 9.0f}, {48.0f, 20.5f, 4.2f}, trim);
    AddBox(mesh, {2.0f, 0.0f, 6.0f}, {19.0f, 34.0f, 1.4f}, trim);
    AddWheelWellLiner(mesh,  38.0f, 10.5f, -10.0f, 190.0f, 20.5f, 35.5f, 16.3f, 16.5f, trim);
    AddWheelWellLiner(mesh, -34.0f, 10.5f, -10.0f, 190.0f, 20.5f, 35.5f, 16.3f, 16.5f, trim);

    // Chamfered front bumper + carbon front splitter + recessed grille + twin headlights
    CarHexahedron(mesh,
        {{{ 55.0f, -35.5f, 5.2f}, { 72.5f, -33.0f, 5.6f}, { 72.5f, 33.0f, 5.6f}, { 55.0f, 35.5f, 5.2f}}},
        {{{ 55.0f, -34.5f, 21.5f}, { 70.5f, -31.5f, 19.5f}, { 70.5f, 31.5f, 19.5f}, { 55.0f, 34.5f, 21.5f}}},
        paint, paint, trim);
    CarHexahedron(mesh,
        {{{ 55.0f, -36.5f, 4.2f}, { 74.0f, -33.5f, 4.4f}, { 74.0f, 33.5f, 4.4f}, { 55.0f, 36.5f, 4.2f}}},
        {{{ 55.0f, -36.5f, 5.6f}, { 74.0f, -33.5f, 5.8f}, { 74.0f, 33.5f, 5.8f}, { 55.0f, 36.5f, 5.6f}}},
        trim, trim, trim);
    AddBox(mesh, {71.5f, 0.0f, 12.2f}, {2.0f, 21.0f, 3.8f}, trim);
    CarSymHexahedron(mesh,
        {{{70.5f, 18.0f, 14.5f}, {72.4f, 18.0f, 14.5f}, {71.6f, 29.0f, 14.5f}, {69.8f, 29.0f, 14.5f}}},
        {{{69.8f, 18.0f, 17.8f}, {71.7f, 18.0f, 17.8f}, {71.0f, 28.5f, 17.6f}, {69.2f, 28.5f, 17.6f}}},
        headlight, headlight, trim);

    // Contoured slightly sloped rally hood (X = 22 to 70.5, |Y| <= 22)
    CarHexahedron(mesh,
        {{{ 22.0f, -23.0f, 15.0f}, { 70.5f, -22.0f, 14.0f}, { 70.5f, 22.0f, 14.0f}, { 22.0f, 23.0f, 15.0f}}},
        {{{ 22.0f, -22.0f, 23.8f}, { 70.5f, -21.0f, 19.6f}, { 70.5f, 21.0f, 19.6f}, { 22.0f, 22.0f, 23.8f}}},
        paint, paint, trim);

    // Boxy flared rally wheel-arch fenders (front +38, rear -34) + doors + aero side skirts
    for (float cx : {38.0f, -34.0f}) {
        constexpr int kSegs = 8;
        const float r_in = 16.5f;
        for (int i = 0; i < kSegs; ++i) {
            const float a0 = (-10.0f + 200.0f * (static_cast<float>(i) / kSegs)) * (kPi / 180.0f);
            const float a1 = (-10.0f + 200.0f * (static_cast<float>(i + 1) / kSegs)) * (kPi / 180.0f);
            const Vec3 p0{cx + r_in * std::cos(a0), 37.5f, 10.5f + r_in * std::sin(a0)};
            const Vec3 p1{cx + r_in * std::cos(a1), 37.5f, 10.5f + r_in * std::sin(a1)};
            const Vec3 o0{cx + 18.8f * std::cos(a0), 39.2f, 10.5f + 18.8f * std::sin(a0)};
            const Vec3 o1{cx + 18.8f * std::cos(a1), 39.2f, 10.5f + 18.8f * std::sin(a1)};
            const Vec3 t0{p0.x, 21.5f, std::max(23.5f, o0.z)};
            const Vec3 t1{p1.x, 21.5f, std::max(23.5f, o1.z)};
            CarSymQuad(mesh, p0, p1, o1, o0, paint);
            CarSymQuad(mesh, o0, o1, t1, t0, paint);
        }
    }
    CarSymHexahedron(mesh,
        {{{-17.0f, 20.5f, 7.0f}, { 21.0f, 20.5f, 7.0f}, { 21.0f, 36.2f, 7.0f}, {-17.0f, 36.2f, 7.0f}}},
        {{{-17.0f, 20.5f, 24.0f}, { 21.0f, 20.5f, 23.5f}, { 21.0f, 35.0f, 23.5f}, {-17.0f, 35.0f, 24.0f}}},
        paint, paint, trim);
    CarSymWedge(mesh,
        {-17.0f, 34.0f, 4.6f}, {-17.0f, 38.6f, 5.0f}, {-17.0f, 36.5f, 7.8f},
        { 21.0f, 34.0f, 4.6f}, { 21.0f, 38.6f, 5.0f}, { 21.0f, 36.5f, 7.8f},
        trim, trim, trim_lt);

    // Tall hatchback greenhouse (glass) + painted A/B/C pillars + crowned roof (Z = 38.7f)
    CarHexahedron(mesh,
        {{{-44.5f, -32.5f, 23.5f}, { 24.0f, -30.5f, 22.8f}, { 24.0f, 30.5f, 22.8f}, {-44.5f, 32.5f, 23.5f}}},
        {{{-38.0f, -24.5f, 38.2f}, {  6.0f, -24.0f, 38.0f}, {  6.0f, 24.0f, 38.0f}, {-38.0f, 24.5f, 38.2f}}},
        glass, trim, trim);
    CarSymQuad(mesh, {-38.0f, 0.0f, 38.7f}, {6.0f, 0.0f, 38.7f}, {6.0f, 24.2f, 38.0f}, {-38.0f, 24.7f, 38.2f}, paint);
    CarSymWedge(mesh,
        {21.5f, 28.5f, 23.0f}, {24.5f, 28.5f, 23.0f}, {23.0f, 31.2f, 23.0f},
        { 4.5f, 22.8f, 37.8f}, { 6.8f, 22.8f, 38.0f}, { 5.5f, 24.8f, 38.0f},
        paint, paint, paint);
    CarSymWedge(mesh,
        {-45.0f, 29.0f, 23.5f}, {-40.0f, 29.0f, 23.5f}, {-42.5f, 33.0f, 23.5f},
        {-38.8f, 22.5f, 38.0f}, {-34.5f, 22.5f, 38.2f}, {-37.2f, 25.0f, 38.2f},
        paint, paint, paint);

    // Rear hatch fascia, taillights, diffuser & twin octagonal exhausts
    CarHexahedron(mesh,
        {{{-50.8f, -34.5f, 6.0f}, {-44.0f, -34.5f, 6.0f}, {-44.0f, 34.5f, 6.0f}, {-50.8f, 34.5f, 6.0f}}},
        {{{-48.5f, -33.5f, 23.5f}, {-44.0f, -33.5f, 23.5f}, {-44.0f, 33.5f, 23.5f}, {-48.5f, 33.5f, 23.5f}}},
        paint, paint, trim);
    AddBox(mesh, {-50.4f, 0.0f, 8.2f}, {1.6f, 28.0f, 2.5f}, trim);
    AddBox(mesh, {-49.6f, 0.0f, 19.6f}, {0.8f, 31.0f, 1.4f}, trim);
    AddBox(mesh, {-49.9f, -23.0f, 19.6f}, {0.9f, 7.5f, 2.2f}, taillight);
    AddBox(mesh, {-49.9f,  23.0f, 19.6f}, {0.9f, 7.5f, 2.2f}, taillight);
    AddOctagonalExhaust(mesh, {-47.5f, 15.0f, 9.2f}, 5.5f, 3.6f, 2.4f, 0.08f, 0.04f, nozzle, bore, true);

    ApplyCarAtlasUVs(mesh, 0, mesh.indices.size(), false);

    // Integrated rally roof-hatch wing (mapped to WING band)
    const size_t wing_start = mesh.indices.size();
    CarHexahedron(mesh,
        {{{-47.0f, -27.5f, 37.8f}, {-37.5f, -27.5f, 38.2f}, {-37.5f, 27.5f, 38.2f}, {-47.0f, 27.5f, 37.8f}}},
        {{{-48.0f, -27.5f, 40.4f}, {-38.0f, -27.5f, 39.6f}, {-38.0f, 27.5f, 39.6f}, {-48.0f, 27.5f, 40.4f}}},
        paint, paint, paint);
    ApplyCarAtlasUVs(mesh, wing_start, mesh.indices.size(), true);

    return mesh;
}

MeshData GenerateTakumiRXTCar() {
    MeshData mesh;
    const Vec3 paint{1.0f, 1.0f, 1.0f};
    const Vec3 trim{0.11f, 0.12f, 0.15f};
    const Vec3 trim_lt{0.17f, 0.19f, 0.23f};
    const Vec3 core{0.34f, 0.37f, 0.42f};
    const Vec3 glass{0.08f, 0.12f, 0.18f};
    const Vec3 nozzle{0.26f, 0.30f, 0.38f};
    const Vec3 bore{0.05f, 0.06f, 0.08f};
    const Vec3 headlight{0.82f, 0.96f, 1.00f};
    const Vec3 taillight{0.98f, 0.16f, 0.22f};

    // =========================================================================
    // 1. UNDERBODY SPINE & 4 SCULPTED 10-SEGMENT WHEEL-WELL LINERS
    //    Centered accurately at front (+38, 10.5) and rear (-34, 10.5)!
    // =========================================================================
    AddBox(mesh, {2.0f, 0.0f, 10.0f}, {51.0f, 20.4f, 4.6f}, trim);
    // Cabin floorpan between axles (X in [-17.0, +19.8], dist to -34 is >= 17.0 >= 13.6)
    AddBox(mesh, {1.4f, 0.0f, 6.2f}, {18.4f, 34.4f, 1.4f}, trim);

    AddWheelWellLiner(mesh,  38.0f, 10.5f, -10.0f, 190.0f, 20.5f, 35.6f, 16.3f, 16.5f, trim);
    AddWheelWellLiner(mesh, -34.0f, 10.5f, -10.0f, 190.0f, 20.5f, 35.6f, 16.3f, 16.5f, trim);

    // =========================================================================
    // 2. CURVED MULTI-STATION FRONT BUMPER, SPLITTER, CANARDS, INTAKE & HEADLIGHTS
    // =========================================================================
    struct FrontStation {
        float y, x_low, x_mid, x_top, z_top;
    };
    const std::array<FrontStation, 3> f_st = {{
        { 0.0f, 73.6f, 74.4f, 72.5f, 16.4f},
        {19.6f, 70.8f, 71.6f, 70.0f, 15.8f},
        {36.2f, 61.5f, 62.6f, 60.5f, 17.6f}
    }};

    for (size_t i = 0; i + 1 < f_st.size(); ++i) {
        const auto& a = f_st[i];
        const auto& b = f_st[i + 1];
        CarSymQuad(mesh, {a.x_low, a.y, 6.4f}, {b.x_low, b.y, 6.4f}, {b.x_mid, b.y, 11.4f}, {a.x_mid, a.y, 11.4f}, paint);
        CarSymQuad(mesh, {a.x_mid, a.y, 11.4f}, {b.x_mid, b.y, 11.4f}, {b.x_top, b.y, b.z_top}, {a.x_top, a.y, a.z_top}, paint);
        CarSymQuad(mesh, {a.x_top, a.y, a.z_top}, {b.x_top, b.y, b.z_top}, {55.5f, b.y, b.z_top + 1.4f}, {55.5f, a.y, a.z_top + 1.4f}, paint);
        CarSymQuad(mesh, {b.x_low, b.y, 6.4f}, {a.x_low, a.y, 6.4f}, {55.5f, a.y, 6.6f}, {55.5f, b.y, 6.6f}, trim);
        if (b.y > 22.0f) {
            CarSymQuad(mesh, {55.5f, b.y, 6.6f}, {55.5f, a.y, 6.6f}, {55.5f, a.y, a.z_top + 1.4f}, {55.5f, b.y, b.z_top + 1.4f}, trim);
        }
    }
    CarSymQuad(mesh, {55.5f, 36.2f, 6.6f}, {55.5f, 36.2f, 11.4f}, {62.6f, 36.2f, 11.4f}, {61.5f, 36.2f, 6.4f}, paint);
    CarSymQuad(mesh, {55.5f, 36.2f, 11.4f}, {55.5f, 36.2f, 19.0f}, {60.5f, 36.2f, 17.6f}, {62.6f, 36.2f, 11.4f}, paint);

    CarHexahedron(mesh,
        {{{55.5f, -19.6f, 4.6f}, {75.5f, -14.0f, 4.6f}, {75.5f, 14.0f, 4.6f}, {55.5f, 19.6f, 4.6f}}},
        {{{55.5f, -19.6f, 6.4f}, {75.5f, -14.0f, 6.4f}, {75.5f, 14.0f, 6.4f}, {55.5f, 19.6f, 6.4f}}},
        trim, trim, trim);
    CarSymHexahedron(mesh,
        {{{55.5f, 19.6f, 4.6f}, {75.5f, 14.0f, 4.6f}, {63.0f, 37.0f, 4.6f}, {55.5f, 37.0f, 4.6f}}},
        {{{55.5f, 19.6f, 6.4f}, {75.5f, 14.0f, 6.4f}, {63.0f, 37.0f, 6.4f}, {55.5f, 37.0f, 6.4f}}},
        trim, trim, trim);

    CarSymTet(mesh,
        {60.8f, 36.0f, 7.6f}, {68.5f, 34.2f, 7.2f}, {60.2f, 39.2f, 11.6f}, {60.8f, 36.0f, 9.4f},
        trim, trim_lt);

    CarHexahedron(mesh,
        {{{71.0f, -14.8f,  6.8f}, {74.0f, -14.8f,  6.8f}, {74.0f, 14.8f,  6.8f}, {71.0f, 14.8f,  6.8f}}},
        {{{70.6f, -12.4f, 12.2f}, {73.6f, -12.4f, 12.2f}, {73.6f, 12.4f, 12.2f}, {70.6f, 12.4f, 12.2f}}},
        trim, trim, trim);
    AddBox(mesh, {72.8f, 0.0f, 9.5f}, {1.6f, 12.0f, 0.70f}, core);
    CarSymTet(mesh,
        {67.0f, 18.0f, 7.0f}, {71.4f, 18.0f, 7.0f}, {65.8f, 27.6f, 9.2f}, {69.2f, 18.0f, 11.2f},
        trim, trim);

    CarSymHexahedron(mesh,
        {{{60.8f, 33.4f, 15.2f}, {67.6f, 20.4f, 14.0f}, {71.6f, 20.4f, 14.2f}, {63.2f, 33.8f, 15.6f}}},
        {{{59.6f, 32.8f, 18.6f}, {65.8f, 20.4f, 17.6f}, {68.8f, 20.4f, 17.2f}, {62.2f, 33.2f, 18.2f}}},
        trim, trim, trim);
    CarSymHexahedron(mesh,
        {{{61.4f, 32.8f, 15.6f}, {67.8f, 21.0f, 14.5f}, {72.0f, 21.0f, 14.7f}, {63.8f, 33.2f, 16.0f}}},
        {{{60.4f, 32.2f, 18.2f}, {66.2f, 21.0f, 17.4f}, {69.4f, 21.0f, 17.0f}, {63.0f, 32.6f, 17.8f}}},
        headlight, headlight, trim);

    // =========================================================================
    // 3. CONTOURED SLOPED HOOD WITH POWER DOME & TWIN HEAT-EXTRACTOR VENTS
    // =========================================================================
    struct HoodRow { float x0, z0, x1, z1, x2, z2; };
    const std::array<HoodRow, 4> hood = {{
        {72.5f, 16.4f, 71.4f, 16.1f, 70.0f, 15.8f},
        {55.0f, 22.0f, 55.0f, 21.3f, 55.0f, 20.2f},
        {38.0f, 25.6f, 38.0f, 24.9f, 38.0f, 24.2f},
        {22.8f, 26.4f, 22.2f, 25.9f, 21.4f, 25.3f}
    }};
    for (size_t r = 0; r + 1 < hood.size(); ++r) {
        const auto& a = hood[r];
        const auto& b = hood[r + 1];
        CarSymQuad(mesh, {a.x0, 0.0f, a.z0}, {a.x1, 9.5f, a.z1}, {b.x1, 9.5f, b.z1}, {b.x0, 0.0f, b.z0}, paint);
        CarSymQuad(mesh, {a.x1, 9.5f, a.z1}, {a.x2, 19.8f, a.z2}, {b.x2, 19.8f, b.z2}, {b.x1, 9.5f, b.z1}, paint);
    }
    CarSymQuad(mesh, {hood[3].x0, 0.0f, 14.0f}, {hood[3].x2, 19.8f, 14.0f},
               {hood[0].x2, 19.8f, 14.0f}, {hood[0].x0, 0.0f, 14.0f}, trim);
    CarSymQuad(mesh, {hood[0].x0, 0.0f, 14.0f}, {hood[0].x2, 19.8f, 14.0f},
               {hood[0].x2, 19.8f, hood[0].z2}, {hood[0].x0, 0.0f, hood[0].z0}, paint);
    CarSymQuad(mesh, {hood[3].x2, 19.8f, 14.0f}, {hood[3].x0, 0.0f, 14.0f},
               {hood[3].x0, 0.0f, hood[3].z0}, {hood[3].x2, 19.8f, hood[3].z2}, trim);

    CarSymTet(mesh,
        {36.0f, 10.2f, 24.4f}, {49.5f, 13.6f, 22.0f}, {36.0f, 17.0f, 23.6f}, {36.0f, 13.6f, 26.0f},
        trim, trim_lt);

    auto sampleHoodEdgeZ = [&](float x) -> float {
        if (x >= 55.0f) {
            const float u = std::clamp((70.0f - x) / (70.0f - 55.0f), 0.0f, 1.0f);
            return 15.8f + u * (20.2f - 15.8f);
        }
        if (x >= 38.0f) {
            const float u = (55.0f - x) / (55.0f - 38.0f);
            return 20.2f + u * (24.2f - 20.2f);
        }
        const float u = std::clamp((38.0f - x) / (38.0f - 21.4f), 0.0f, 1.0f);
        return 24.2f + u * (25.3f - 24.2f);
    };

    // =========================================================================
    // 4. WIDEBODY FRONT (+38, 10.5) & REAR (-34, 10.5) FLARED FENDERS
    // =========================================================================
    {
        constexpr int kSegs = 8;
        const float cx = 38.0f, cz = 10.5f, r_in = 16.65f;
        const float a0_deg = -10.0f, a1_deg = 190.0f;

        std::array<Vec3, kSegs + 1> arch_in{}, arch_out{}, crest{}, top_in{}, top_mid{}, top_hood{};
        for (int i = 0; i <= kSegs; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSegs);
            const float ang = (a0_deg + (a1_deg - a0_deg) * t) * (kPi / 180.0f);
            const float ca = std::cos(ang);
            const float sa = std::sin(ang);
            const float ax = cx + r_in * ca;
            const float az = cz + r_in * sa;
            arch_in[i] = {ax, 36.5f, az};

            const float swell = std::sin(t * kPi);
            const float y_flare = 36.8f + 2.4f * swell;
            const float r_flare = r_in + 0.45f + 1.15f * swell;
            arch_out[i] = {cx + r_flare * ca, y_flare, cz + r_flare * sa};

            const float r_crest = r_in + 0.75f + 1.45f * swell;
            const float hz = sampleHoodEdgeZ(ax);
            crest[i] = {cx + r_crest * ca, 29.2f, std::max(hz + 0.4f, cz + r_crest * sa)};

            const float r_inner = r_in + 0.45f;
            const float z_in = std::max(hz + 0.2f, cz + r_inner * sa);
            top_in[i] = {ax, 21.45f, z_in};
            top_mid[i] = {ax, 20.55f, hz + 0.55f * (z_in - hz)};
            top_hood[i] = {ax, 19.8f, hz};
        }

        for (int i = 0; i < kSegs; ++i) {
            CarSymQuad(mesh, arch_in[i], arch_in[i + 1], arch_out[i + 1], arch_out[i], paint);
            CarSymQuad(mesh, arch_out[i], arch_out[i + 1], crest[i + 1], crest[i], paint);
            CarSymQuad(mesh, crest[i], crest[i + 1], top_in[i + 1], top_in[i], paint);
            CarSymQuad(mesh, top_in[i], top_in[i + 1], top_mid[i + 1], top_mid[i], paint);
            CarSymQuad(mesh, top_mid[i], top_mid[i + 1], top_hood[i + 1], top_hood[i], paint);
        }

        CarSymQuad(mesh, {55.5f, 36.2f, 6.4f}, {55.5f, 36.8f, 6.4f}, arch_out[0], arch_in[0], paint);
        CarSymQuad(mesh, arch_out[0], {60.5f, 36.2f, 17.6f}, {55.5f, 36.2f, 19.0f}, arch_out[1], paint);
        CarSymTri(mesh, arch_out[1], {55.5f, 36.2f, 19.0f}, crest[1], paint);
        CarSymQuad(mesh, top_in[0], top_in[1], {55.5f, 21.45f, 21.2f}, {55.5f, 21.45f, 18.6f}, paint);
        CarSymQuad(mesh, top_hood[0], top_in[0], {55.5f, 21.45f, 18.6f}, {70.0f, 19.8f, 15.8f}, paint);

        CarSymQuad(mesh, {20.0f, 34.8f, 8.2f}, {20.0f, 36.6f, 15.2f}, arch_out[kSegs], arch_in[kSegs], paint);
        CarSymQuad(mesh, {20.0f, 36.6f, 15.2f}, arch_out[kSegs], crest[kSegs], {20.0f, 35.6f, 23.0f}, paint);
        CarSymQuad(mesh, {20.0f, 35.6f, 23.0f}, crest[kSegs], top_in[kSegs], {20.0f, 29.8f, 24.5f}, paint);
        CarSymQuad(mesh, {20.0f, 29.8f, 24.5f}, top_in[kSegs], {20.0f, 21.45f, 25.2f}, {20.0f, 20.55f, 25.2f}, paint);

        CarSymTet(mesh,
            {16.5f, 34.5f, 8.8f}, {20.0f, 37.5f, 9.4f}, {16.8f, 36.8f, 20.2f}, {20.2f, 34.4f, 21.8f},
            trim, trim_lt);
    }

    {
        constexpr int kSegs = 8;
        const float cx = -34.0f, cz = 10.5f, r_in = 16.65f;
        const float a0_deg = -10.0f, a1_deg = 190.0f;

        std::array<Vec3, kSegs + 1> arch_in{}, arch_out{}, haunch_in{}, deck_in{};
        for (int i = 0; i <= kSegs; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSegs);
            const float ang = (a0_deg + (a1_deg - a0_deg) * t) * (kPi / 180.0f);
            const float ca = std::cos(ang);
            const float sa = std::sin(ang);
            const float ax = cx + r_in * ca;
            const float az = cz + r_in * sa;
            arch_in[i] = {ax, 36.5f, az};

            const float swell = std::sin(t * kPi);
            const float y_flare = 36.8f + 3.6f * swell;
            float r_flare = r_in + 0.65f + 2.25f * swell;
            if (ca < 0.0f) {
                const float max_r = (-55.5f - cx) / ca;
                r_flare = std::min(r_flare, std::max(r_in + 0.15f, max_r));
            }
            arch_out[i] = {cx + r_flare * ca, y_flare, cz + r_flare * sa};

            const float z_haunch = std::max(az + 0.45f, 25.4f + 5.6f * swell);
            haunch_in[i] = {ax, 21.3f, z_haunch};

            const float u_rear = std::clamp((-17.0f - ax) / (-17.0f - (-55.0f)), 0.0f, 1.0f);
            deck_in[i] = {ax, 19.8f, 25.4f + u_rear * 0.8f};
        }

        for (int i = 0; i < kSegs; ++i) {
            CarSymQuad(mesh, arch_in[i], arch_in[i + 1], arch_out[i + 1], arch_out[i], paint);
            CarSymQuad(mesh, arch_out[i], arch_out[i + 1], haunch_in[i + 1], haunch_in[i], paint);
            CarSymQuad(mesh, haunch_in[i], haunch_in[i + 1], deck_in[i + 1], deck_in[i], paint);
        }

        CarSymQuad(mesh, {-17.0f, 36.8f, 15.2f}, {-17.0f, 34.8f, 8.2f}, arch_in[0], arch_out[0], paint);
        CarSymQuad(mesh, {-17.0f, 36.0f, 24.0f}, haunch_in[0], arch_out[0], {-17.0f, 36.8f, 15.2f}, paint);
        CarSymQuad(mesh, haunch_in[0], {-17.0f, 36.0f, 24.0f}, {-17.0f, 30.2f, 25.4f}, {-17.0f, 20.4f, 25.8f}, paint);

        CarSymQuad(mesh, arch_in[kSegs], arch_out[kSegs], {-55.5f, 36.2f, 7.2f}, {-55.5f, 35.4f, 7.2f}, paint);
        CarSymQuad(mesh, arch_out[kSegs], arch_out[kSegs - 1], {-55.2f, 35.4f, 22.4f}, {-55.5f, 36.2f, 7.2f}, paint);
        CarSymQuad(mesh, arch_out[kSegs - 1], haunch_in[kSegs - 1], {-54.6f, 21.3f, 25.8f}, {-55.2f, 35.4f, 22.4f}, paint);
    }

    // =========================================================================
    // 5. SCULPTED DOORS, AERO SIDE SKIRTS WITH WINGLETS & SIDE MIRRORS
    // =========================================================================
    {
        const Vec3 i_bot{-17.0f, 20.2f,  8.2f}, i_bot_f{ 20.0f, 20.2f,  8.2f};
        const Vec3 i_top{-17.0f, 20.4f, 25.8f}, i_top_f{ 20.0f, 20.2f, 25.2f};
        const Vec3 o_bot{-17.0f, 34.8f,  8.2f}, o_bot_f{ 20.0f, 34.8f,  8.2f};
        const Vec3 o_mid{-17.0f, 36.8f, 15.2f}, o_mid_f{ 20.0f, 36.6f, 15.2f};
        const Vec3 o_shd{-17.0f, 36.0f, 24.0f}, o_shd_f{ 20.0f, 35.6f, 23.0f};
        const Vec3 o_bel{-17.0f, 30.2f, 25.4f}, o_bel_f{ 20.0f, 29.8f, 24.5f};

        CarSymQuad(mesh, o_bot_f, o_bot, o_mid, o_mid_f, paint);
        CarSymQuad(mesh, o_mid_f, o_mid, o_shd, o_shd_f, paint);
        CarSymQuad(mesh, o_shd_f, o_shd, o_bel, o_bel_f, paint);
        CarSymQuad(mesh, o_bel_f, o_bel, i_top, i_top_f, paint);
        CarSymQuad(mesh, o_bot_f, i_bot_f, i_bot, o_bot, trim);
        CarSymQuad(mesh, i_top_f, i_top, i_bot, i_bot_f, trim);
        CarSymQuad(mesh, i_bot_f, o_bot_f, o_mid_f, o_shd_f, paint);
        CarSymTri(mesh, i_bot_f, o_shd_f, o_bel_f, paint);
        CarSymTri(mesh, i_bot_f, o_bel_f, i_top_f, paint);
        CarSymQuad(mesh, o_bot, i_bot, i_top, o_mid, paint);
        CarSymTri(mesh, o_mid, i_top, o_shd, paint);
        CarSymTri(mesh, o_shd, i_top, o_bel, paint);
    }

    CarSymWedge(mesh,
        {-17.0f, 33.4f, 4.8f}, {-17.0f, 38.4f, 5.2f}, {-17.0f, 36.2f, 8.2f},
        { 20.2f, 33.4f, 4.8f}, { 20.2f, 38.4f, 5.2f}, { 20.2f, 36.2f, 8.2f},
        trim, trim, trim_lt);
    CarSymTet(mesh,
        {-17.2f, 37.4f, 5.2f}, { -9.5f, 38.4f, 5.4f}, {-17.2f, 39.2f, 6.2f}, {-17.2f, 38.6f, 12.4f},
        trim, trim_lt);

    CarSymTet(mesh,
        {15.8f, 30.0f, 24.5f}, {19.2f, 30.0f, 24.5f}, {15.0f, 39.6f, 24.8f}, {16.4f, 39.6f, 27.2f},
        trim, paint);

    // =========================================================================
    // 6. FASTBACK COUPE GREENHOUSE (SEPARATE PILLARS, ROOF & TINTED GLASS)
    //    Roof max Z = 37.85f matching TopperMountPos(TakumiRXT) == {-7.0, 0.0, 37.8}
    // =========================================================================
    {
        const Vec3 f_c{ 22.8f,  0.0f, 26.2f}, f_s{ 21.2f, 23.0f, 25.0f};
        const Vec3 b_s{ -4.5f, 29.0f, 24.2f};
        const Vec3 d_s{-17.0f, 27.4f, 25.4f};
        const Vec3 q_s{-31.5f, 24.8f, 30.8f};
        const Vec3 q_in{-39.5f, 20.6f, 31.2f};
        const Vec3 d_in{-17.0f, 20.4f, 26.8f};
        const Vec3 r_c{-40.5f,  0.0f, 25.8f}, r_s{-39.5f, 17.6f, 26.2f};

        const Vec3 tf_c{  4.8f,  0.0f, 37.0f}, tf_s{  3.6f, 19.2f, 36.6f};
        const Vec3 tb_s{ -4.5f, 19.6f, 36.7f};
        const Vec3 tr_c{-20.5f,  0.0f, 37.0f}, tr_s{-20.5f, 18.2f, 36.5f};

        CarSymQuad(mesh, f_c, f_s, tf_s, tf_c, glass);
        CarSymQuad(mesh, f_s, b_s, tb_s, tf_s, glass);
        CarSymTri(mesh, b_s, d_s, tb_s, glass);
        CarSymTri(mesh, d_s, tr_s, tb_s, glass);
        CarSymTri(mesh, d_s, q_s, tr_s, glass);
        CarSymTri(mesh, q_s, q_in, tr_s, glass);
        CarSymTri(mesh, q_in, r_s, tr_s, glass);
        CarSymQuad(mesh, r_s, r_c, tr_c, tr_s, glass);
        CarSymQuad(mesh, tf_c, tf_s, tr_s, tr_c, glass);
        CarSymQuad(mesh, d_in, r_s, r_c, {d_in.x, 0.0f, 25.0f}, trim);
        CarSymQuad(mesh, {d_in.x, 0.0f, 25.0f}, d_in, f_s, f_c, trim);
        CarSymQuad(mesh, d_in, d_s, b_s, f_s, trim);
        CarSymQuad(mesh, d_in, r_s, q_in, q_s, trim);
        CarSymTri(mesh, d_in, q_s, d_s, trim);
    }

    // Gently crowned roof panel (paint) hitting Z = 37.85f at TopperMountPos (-7.0, 0.0, 37.8)
    struct RoofStation { float x, z0, z1, z2; };
    const std::array<RoofStation, 3> roof_st = {{
        {-20.5f, 37.64f, 37.44f, 37.00f},
        { -7.0f, 37.85f, 37.64f, 37.16f},
        {  5.0f, 37.64f, 37.44f, 37.00f}
    }};
    for (size_t i = 0; i + 1 < roof_st.size(); ++i) {
        const auto& a = roof_st[i];
        const auto& b = roof_st[i + 1];
        CarSymQuad(mesh, {a.x, 0.0f, a.z0}, {b.x, 0.0f, b.z0}, {b.x, 15.5f, b.z1}, {a.x, 15.5f, a.z1}, paint);
        CarSymQuad(mesh, {a.x, 15.5f, a.z1}, {b.x, 15.5f, b.z1}, {b.x, 21.5f, b.z2}, {a.x, 21.5f, a.z2}, paint);
    }
    CarSymQuad(mesh, {roof_st[2].x, 0.0f, roof_st[2].z0 - 0.85f}, {roof_st[0].x, 0.0f, roof_st[0].z0 - 0.85f},
               {roof_st[0].x, 21.5f, roof_st[0].z2 - 0.85f}, {roof_st[2].x, 21.5f, roof_st[2].z2 - 0.85f}, trim);
    CarSymQuad(mesh, {roof_st[2].x, 21.5f, roof_st[2].z2 - 0.85f}, {roof_st[0].x, 21.5f, roof_st[0].z2 - 0.85f},
               {roof_st[0].x, 21.5f, roof_st[0].z2}, {roof_st[2].x, 21.5f, roof_st[2].z2}, paint);
    CarSymQuad(mesh, {roof_st[2].x, 0.0f, roof_st[2].z0 - 0.85f}, {roof_st[2].x, 21.5f, roof_st[2].z2 - 0.85f},
               {roof_st[2].x, 21.5f, roof_st[2].z2}, {roof_st[2].x, 0.0f, roof_st[2].z0}, paint);
    CarSymQuad(mesh, {roof_st[0].x, 21.5f, roof_st[0].z2 - 0.85f}, {roof_st[0].x, 0.0f, roof_st[0].z0 - 0.85f},
               {roof_st[0].x, 0.0f, roof_st[0].z0}, {roof_st[0].x, 21.5f, roof_st[0].z2}, paint);

    CarSymWedge(mesh,
        {20.2f, 22.8f, 25.0f}, {22.2f, 22.8f, 25.0f}, {21.2f, 27.4f, 24.6f},
        { 3.0f, 18.2f, 36.5f}, { 5.2f, 18.2f, 36.7f}, { 3.6f, 21.5f, 37.0f},
        paint, paint, paint);

    CarSymTet(mesh,
        {-5.8f, 27.8f, 24.4f}, {-3.2f, 27.8f, 24.4f}, {-4.5f, 29.8f, 24.8f}, {-4.5f, 20.5f, 37.0f},
        trim, trim);

    CarSymWedge(mesh,
        {-39.5f, 19.5f, 31.2f}, {-32.5f, 19.8f, 31.2f}, {-36.5f, 25.2f, 31.4f},
        {-21.2f, 16.4f, 36.6f}, {-19.5f, 16.4f, 37.0f}, {-20.5f, 21.5f, 37.0f},
        paint, paint, paint);

    // =========================================================================
    // 7. REAR DECK + DUCKTAIL, TAILLIGHT BAR, 6-FIN DIFFUSER & OCTAGONAL EXHAUSTS
    // =========================================================================
    CarHexahedron(mesh,
        {{{-54.4f, -20.5f, 18.5f}, {-40.5f, -20.5f, 18.5f}, {-40.5f, 20.5f, 18.5f}, {-54.4f, 20.5f, 18.5f}}},
        {{{-55.0f, -20.5f, 26.8f}, {-40.5f, -20.5f, 25.8f}, {-40.5f, 20.5f, 25.8f}, {-55.0f, 20.5f, 26.8f}}},
        paint, paint, trim);

    struct RearStation { float y, x_back, x_top, z_bot, z_top; };
    const std::array<RearStation, 3> r_st = {{
        { 0.0f, -55.5f, -55.00f, 11.2f, 26.4f},
        {20.5f, -55.5f, -55.10f, 11.0f, 25.8f},
        {35.4f, -55.5f, -55.30f,  7.2f, 22.4f}
    }};
    for (size_t i = 0; i + 1 < r_st.size(); ++i) {
        const auto& a = r_st[i];
        const auto& b = r_st[i + 1];
        const float x_inner_a = (i == 0) ? -50.0f : -51.50f;
        const float x_inner_b = (i == 0) ? -50.0f : -51.50f;
        CarSymQuad(mesh, {b.x_back, b.y, b.z_bot}, {a.x_back, a.y, a.z_bot},
                   {a.x_top, a.y, a.z_top}, {b.x_top, b.y, b.z_top}, paint);
        CarSymQuad(mesh, {b.x_top, b.y, b.z_top}, {a.x_top, a.y, a.z_top},
                   {x_inner_a, a.y, a.z_top + 0.3f}, {x_inner_b, b.y, b.z_top + 0.3f}, paint);
        CarSymQuad(mesh, {a.x_back, a.y, a.z_bot}, {b.x_back, b.y, b.z_bot},
                   {x_inner_b, b.y, b.z_bot}, {x_inner_a, a.y, b.z_bot}, trim);
    }
    CarSymQuad(mesh, {-55.5f, 35.4f, 7.2f}, {-55.3f, 35.4f, 22.4f},
               {-51.5f, 35.4f, 22.7f}, {-51.5f, 35.4f, 7.2f}, paint);

    AddBox(mesh, {-55.38f, 0.0f, 19.9f}, {0.35f, 32.0f, 2.2f}, trim);
    AddBox(mesh, {-55.68f, 0.0f, 20.0f}, {0.25f, 31.2f, 0.78f}, taillight);
    CarSymHexahedron(mesh,
        {{{-56.0f, 18.0f, 18.3f}, {-55.3f, 18.0f, 18.3f}, {-55.3f, 31.6f, 18.5f}, {-55.9f, 31.6f, 18.5f}}},
        {{{-56.0f, 18.0f, 21.3f}, {-55.3f, 18.0f, 21.3f}, {-55.3f, 31.6f, 21.5f}, {-55.9f, 31.6f, 21.5f}}},
        taillight, taillight, taillight);

    CarHexahedron(mesh,
        {{{-55.2f, -20.5f, 10.6f}, {-46.0f, -20.5f, 4.8f}, {-46.0f, 20.5f, 4.8f}, {-55.2f, 20.5f, 10.6f}}},
        {{{-55.2f, -20.5f, 11.8f}, {-46.0f, -20.5f, 7.0f}, {-46.0f, 20.5f, 7.0f}, {-55.2f, 20.5f, 11.8f}}},
        trim, trim, trim);
    for (float fy : {3.5f, 9.2f, 14.8f}) {
        CarSymTet(mesh,
            {-55.8f, fy - 0.55f, 5.2f}, {-55.8f, fy + 0.55f, 5.2f},
            {-47.5f, fy, 5.0f}, {-55.6f, fy, 11.0f},
            trim, trim_lt);
    }

    AddOctagonalExhaust(mesh, {-49.6f, 16.5f, 9.2f}, 5.6f, 3.7f, 2.5f, 0.10f, 0.06f, nozzle, bore, true);

    ApplyCarAtlasUVs(mesh, 0, mesh.indices.size(), false);

    // =========================================================================
    // 8. TWIN-POST CAMBERED GT WING & TRAPEZOIDAL ENDPLATES (is_wing = true, max Z <= 40.2)
    // =========================================================================
    CarSymTet(mesh,
        {-47.2f, 15.4f, 25.0f}, {-41.2f, 15.4f, 25.0f}, {-42.5f, 16.5f, 35.8f}, {-43.5f, 14.3f, 35.8f},
        trim, trim);

    const size_t wing_start = mesh.indices.size();

    struct WingStation { float y, x_le, x_crest, x_te, z_base; };
    const std::array<WingStation, 3> wing_st = {{
        { 0.0f, -36.5f, -42.0f, -52.5f, 35.2f},
        {20.5f, -37.2f, -42.6f, -52.9f, 35.6f},
        {38.5f, -39.0f, -44.0f, -53.8f, 36.2f}
    }};
    for (size_t i = 0; i + 1 < wing_st.size(); ++i) {
        const auto& a = wing_st[i];
        const auto& b = wing_st[i + 1];
        const Vec3 a_le{a.x_le, a.y, a.z_base + 0.7f}, a_up{a.x_crest, a.y, a.z_base + 2.3f};
        const Vec3 a_te{a.x_te, a.y, a.z_base + 2.0f}, a_lo{a.x_crest, a.y, a.z_base + 0.1f};
        const Vec3 b_le{b.x_le, b.y, b.z_base + 0.7f}, b_up{b.x_crest, b.y, b.z_base + 2.3f};
        const Vec3 b_te{b.x_te, b.y, b.z_base + 2.0f}, b_lo{b.x_crest, b.y, b.z_base + 0.1f};

        CarSymQuad(mesh, a_le, b_le, b_up, a_up, paint);
        CarSymQuad(mesh, a_up, b_up, b_te, a_te, paint);
        CarSymQuad(mesh, a_te, b_te, b_lo, a_lo, paint);
        CarSymQuad(mesh, a_lo, b_lo, b_le, a_le, paint);
    }
    {
        const auto& tip = wing_st[2];
        CarSymQuad(mesh,
            {tip.x_crest, tip.y, tip.z_base + 0.1f}, {tip.x_te, tip.y, tip.z_base + 2.0f},
            {tip.x_crest, tip.y, tip.z_base + 2.3f}, {tip.x_le, tip.y, tip.z_base + 0.7f}, paint);
    }

    CarSymWedge(mesh,
        {-54.2f, 38.5f, 33.2f}, {-38.0f, 38.5f, 32.8f}, {-48.0f, 38.5f, 40.2f},
        {-54.2f, 39.7f, 33.4f}, {-38.0f, 39.7f, 33.1f}, {-48.0f, 39.7f, 40.2f},
        paint, paint, paint);

    ApplyCarAtlasUVs(mesh, wing_start, mesh.indices.size(), true);

    return mesh;
}

MeshData GenerateDominusCar() {
    MeshData mesh;
    // Long low-slung American muscle car Dominus (chamfered nose, supercharger blower, flared fenders, ducktail)
    const Vec3 paint{1.0f, 1.0f, 1.0f};
    const Vec3 trim{0.12f, 0.13f, 0.16f};
    const Vec3 trim_lt{0.20f, 0.22f, 0.26f};
    const Vec3 glass{0.07f, 0.11f, 0.17f};
    const Vec3 chrome{0.78f, 0.82f, 0.88f};
    const Vec3 bore{0.05f, 0.06f, 0.08f};
    const Vec3 headlight{0.96f, 0.94f, 0.82f};
    const Vec3 taillight{0.96f, 0.14f, 0.14f};

    // Underbody chassis + wheel-well liners
    AddBox(mesh, {6.0f, 0.0f, 8.5f}, {51.0f, 20.5f, 4.0f}, trim);
    AddBox(mesh, {2.0f, 0.0f, 5.8f}, {18.5f, 35.0f, 1.3f}, trim);
    AddWheelWellLiner(mesh,  38.0f, 10.5f, -10.0f, 190.0f, 20.5f, 36.2f, 16.3f, 16.5f, trim);
    AddWheelWellLiner(mesh, -34.0f, 10.5f, -10.0f, 190.0f, 20.5f, 36.2f, 16.3f, 16.5f, trim);

    // Chamfered muscle front nose & chrome splitter
    CarHexahedron(mesh,
        {{{ 55.0f, -38.0f, 4.8f}, { 75.8f, -35.5f, 5.2f}, { 75.8f, 35.5f, 5.2f}, { 55.0f, 38.0f, 4.8f}}},
        {{{ 55.0f, -36.5f, 19.8f}, { 74.0f, -34.0f, 17.8f}, { 74.0f, 34.0f, 17.8f}, { 55.0f, 36.5f, 19.8f}}},
        paint, paint, trim);
    CarHexahedron(mesh,
        {{{ 55.0f, -39.0f, 4.0f}, { 77.2f, -36.2f, 4.2f}, { 77.2f, 36.2f, 4.2f}, { 55.0f, 39.0f, 4.0f}}},
        {{{ 55.0f, -39.0f, 5.4f}, { 77.2f, -36.2f, 5.6f}, { 77.2f, 36.2f, 5.6f}, { 55.0f, 39.0f, 5.4f}}},
        chrome, chrome, trim);

    // Long sculpted muscle hood (X = 16 to 74) + front grille & quad headlights
    CarHexahedron(mesh,
        {{{ 16.0f, -23.0f, 14.0f}, { 74.0f, -22.0f, 13.5f}, { 74.0f, 22.0f, 13.5f}, { 16.0f, 23.0f, 14.0f}}},
        {{{ 16.0f, -22.0f, 20.5f}, { 74.0f, -21.0f, 17.8f}, { 74.0f, 21.0f, 17.8f}, { 16.0f, 22.0f, 20.5f}}},
        paint, paint, trim);
    AddBox(mesh, {75.4f, 0.0f, 11.8f}, {1.6f, 22.0f, 3.6f}, trim);
    for (float hy : {22.0f, 29.5f}) {
        CarSymHexahedron(mesh,
            {{{74.0f, hy - 3.0f, 10.5f}, {75.8f, hy - 3.0f, 10.5f}, {75.5f, hy + 3.0f, 10.5f}, {73.8f, hy + 3.0f, 10.5f}}},
            {{{73.5f, hy - 3.0f, 14.5f}, {75.3f, hy - 3.0f, 14.5f}, {75.0f, hy + 3.0f, 14.5f}, {73.3f, hy + 3.0f, 14.5f}}},
            headlight, headlight, trim);
    }

    // Chrome hood blower / supercharger scoop
    CarHexahedron(mesh,
        {{{ 26.0f, -9.5f, 18.8f}, { 56.0f, -8.5f, 18.0f}, { 56.0f, 8.5f, 18.0f}, { 26.0f, 9.5f, 18.8f}}},
        {{{ 28.0f, -8.0f, 23.8f}, { 54.0f, -7.2f, 23.2f}, { 54.0f, 7.2f, 23.2f}, { 28.0f, 8.0f, 23.8f}}},
        chrome, chrome, trim);
    AddBox(mesh, {55.0f, 0.0f, 21.8f}, {2.0f, 6.8f, 2.2f}, trim);

    // Flared muscle wheel arches & chamfered doors + side skirts
    for (float cx : {38.0f, -34.0f}) {
        constexpr int kSegs = 8;
        const float r_in = 16.5f;
        for (int i = 0; i < kSegs; ++i) {
            const float a0 = (-10.0f + 200.0f * (static_cast<float>(i) / kSegs)) * (kPi / 180.0f);
            const float a1 = (-10.0f + 200.0f * (static_cast<float>(i + 1) / kSegs)) * (kPi / 180.0f);
            const Vec3 p0{cx + r_in * std::cos(a0), 37.5f, 10.5f + r_in * std::sin(a0)};
            const Vec3 p1{cx + r_in * std::cos(a1), 37.5f, 10.5f + r_in * std::sin(a1)};
            const Vec3 o0{cx + 18.4f * std::cos(a0), 39.2f, 10.5f + 18.4f * std::sin(a0)};
            const Vec3 o1{cx + 18.4f * std::cos(a1), 39.2f, 10.5f + 18.4f * std::sin(a1)};
            const Vec3 t0{p0.x, 21.5f, std::max(20.5f, o0.z)};
            const Vec3 t1{p1.x, 21.5f, std::max(20.5f, o1.z)};
            CarSymQuad(mesh, p0, p1, o1, o0, paint);
            CarSymQuad(mesh, o0, o1, t1, t0, paint);
        }
    }
    CarSymHexahedron(mesh,
        {{{-17.0f, 20.5f, 6.2f}, { 21.0f, 20.5f, 6.2f}, { 21.0f, 38.0f, 6.2f}, {-17.0f, 38.0f, 6.2f}}},
        {{{-17.0f, 20.5f, 20.8f}, { 21.0f, 20.5f, 20.4f}, { 21.0f, 36.2f, 20.4f}, {-17.0f, 36.2f, 20.8f}}},
        paint, paint, trim);
    CarSymWedge(mesh,
        {-17.0f, 35.5f, 4.4f}, {-17.0f, 39.5f, 4.6f}, {-17.0f, 38.0f, 7.2f},
        { 21.0f, 35.5f, 4.4f}, { 21.0f, 39.5f, 4.6f}, { 21.0f, 38.0f, 7.2f},
        trim, trim, trim_lt);

    // Rear-set fastback muscle cabin (glass) + painted pillars + crowned roof (Z = 34.4f)
    CarHexahedron(mesh,
        {{{-34.0f, -31.0f, 19.5f}, { 18.0f, -29.0f, 18.8f}, { 18.0f, 29.0f, 18.8f}, {-34.0f, 31.0f, 19.5f}}},
        {{{-21.0f, -24.5f, 34.0f}, {  0.5f, -23.5f, 33.8f}, {  0.5f, 23.5f, 33.8f}, {-21.0f, 24.5f, 34.0f}}},
        glass, trim, trim);
    CarSymQuad(mesh, {-21.0f, 0.0f, 34.4f}, {0.5f, 0.0f, 34.4f}, {0.5f, 23.8f, 33.8f}, {-21.0f, 24.7f, 34.0f}, paint);
    CarSymWedge(mesh,
        {16.0f, 27.5f, 19.2f}, {18.5f, 27.5f, 19.2f}, {17.2f, 29.8f, 19.2f},
        {-1.0f, 22.5f, 33.6f}, { 1.2f, 22.5f, 33.8f}, { 0.0f, 24.4f, 33.8f},
        paint, paint, paint);
    CarSymWedge(mesh,
        {-35.0f, 28.0f, 19.8f}, {-31.0f, 28.0f, 19.8f}, {-33.0f, 31.6f, 19.8f},
        {-21.8f, 22.8f, 33.8f}, {-19.0f, 22.8f, 34.0f}, {-20.5f, 25.0f, 34.0f},
        paint, paint, paint);

    // Rear muscle fascia, recessed taillight strip, diffuser & twin/quad chrome octagonal exhausts
    CarHexahedron(mesh,
        {{{-53.5f, -36.5f, 5.5f}, {-49.0f, -36.5f, 5.5f}, {-49.0f, 36.5f, 5.5f}, {-53.5f, 36.5f, 5.5f}}},
        {{{-52.5f, -36.0f, 20.8f}, {-49.0f, -36.0f, 20.8f}, {-49.0f, 36.0f, 20.8f}, {-52.5f, 36.0f, 20.8f}}},
        paint, paint, trim);
    AddBox(mesh, {-53.2f, 0.0f, 15.0f}, {0.6f, 34.0f, 3.0f}, trim);
    AddBox(mesh, {-53.6f, -24.0f, 15.0f}, {0.7f, 9.5f, 2.0f}, taillight);
    AddBox(mesh, {-53.6f,  24.0f, 15.0f}, {0.7f, 9.5f, 2.0f}, taillight);
    AddOctagonalExhaust(mesh, {-50.5f, 18.0f, 8.2f}, 5.5f, 3.2f, 2.2f, 0.06f, 0.03f, chrome, bore, true);

    ApplyCarAtlasUVs(mesh, 0, mesh.indices.size(), false);

    // Wide low muscle ducktail spoiler (mapped to WING band)
    const size_t wing_start = mesh.indices.size();
    CarHexahedron(mesh,
        {{{-54.5f, -36.0f, 20.6f}, {-43.5f, -36.0f, 20.6f}, {-43.5f, 36.0f, 20.6f}, {-54.5f, 36.0f, 20.6f}}},
        {{{-56.2f, -36.0f, 27.2f}, {-48.0f, -36.0f, 26.8f}, {-48.0f, 36.0f, 26.8f}, {-56.2f, 36.0f, 27.2f}}},
        paint, paint, paint);
    ApplyCarAtlasUVs(mesh, wing_start, mesh.indices.size(), true);

    return mesh;
}

MeshData GenerateBreakoutCar() {
    MeshData mesh;
    // Ultra-sleek wedge supercar Breakout (chamfered razor nose, side scoops, teardrop glass, twin center exhausts)
    const Vec3 paint{1.0f, 1.0f, 1.0f};
    const Vec3 trim{0.11f, 0.12f, 0.15f};
    const Vec3 trim_lt{0.20f, 0.22f, 0.26f};
    const Vec3 glass{0.07f, 0.12f, 0.19f};
    const Vec3 nozzle{0.28f, 0.32f, 0.38f};
    const Vec3 bore{0.05f, 0.06f, 0.08f};
    const Vec3 headlight{0.88f, 0.96f, 1.00f};
    const Vec3 taillight{0.96f, 0.14f, 0.16f};

    // Underbody + wheel-well liners
    AddBox(mesh, {6.0f, 0.0f, 8.2f}, {50.0f, 20.4f, 3.6f}, trim);
    AddBox(mesh, {2.0f, 0.0f, 5.6f}, {18.5f, 34.5f, 1.2f}, trim);
    AddWheelWellLiner(mesh,  38.0f, 10.5f, -10.0f, 190.0f, 20.5f, 34.8f, 16.3f, 16.5f, trim);
    AddWheelWellLiner(mesh, -34.0f, 10.5f, -10.0f, 190.0f, 20.5f, 35.8f, 16.3f, 16.5f, trim);

    // Sharp wedge nose & carbon front splitter
    CarHexahedron(mesh,
        {{{ 55.0f, -35.0f, 4.4f}, { 75.8f, -28.0f, 4.6f}, { 75.8f, 28.0f, 4.6f}, { 55.0f, 35.0f, 4.4f}}},
        {{{ 55.0f, -33.0f, 15.6f}, { 74.2f, -24.5f, 10.8f}, { 74.2f, 24.5f, 10.8f}, { 55.0f, 33.0f, 15.6f}}},
        paint, paint, trim);
    CarHexahedron(mesh,
        {{{ 55.0f, -36.0f, 3.8f}, { 77.2f, -29.0f, 3.8f}, { 77.2f, 29.0f, 3.8f}, { 55.0f, 36.0f, 3.8f}}},
        {{{ 55.0f, -36.0f, 4.8f}, { 77.2f, -29.0f, 4.8f}, { 77.2f, 29.0f, 4.8f}, { 55.0f, 36.0f, 4.8f}}},
        trim, trim, trim);
    // Swept LED headlights
    CarSymHexahedron(mesh,
        {{{65.0f, 24.5f, 10.0f}, {73.5f, 16.0f, 9.2f}, {74.8f, 16.0f, 9.4f}, {67.0f, 25.0f, 10.2f}}},
        {{{63.8f, 24.0f, 12.6f}, {72.0f, 16.0f, 11.4f}, {73.4f, 16.0f, 11.2f}, {65.6f, 24.4f, 12.4f}}},
        headlight, headlight, trim);

    // Tapered wedge hood & rear engine bay deck
    CarHexahedron(mesh,
        {{{ 20.0f, -23.0f, 12.0f}, { 74.2f, -20.5f, 8.8f}, { 74.2f, 20.5f, 8.8f}, { 20.0f, 23.0f, 12.0f}}},
        {{{ 20.0f, -22.0f, 18.2f}, { 74.2f, -19.5f, 10.8f}, { 74.2f, 19.5f, 10.8f}, { 20.0f, 22.0f, 18.2f}}},
        paint, paint, trim);
    CarHexahedron(mesh,
        {{{-53.0f, -23.0f, 12.0f}, {-26.0f, -23.0f, 12.0f}, {-26.0f, 23.0f, 12.0f}, {-53.0f, 23.0f, 12.0f}}},
        {{{-52.0f, -22.0f, 22.2f}, {-26.0f, -22.0f, 20.6f}, {-26.0f, 22.0f, 20.6f}, {-52.0f, 22.0f, 22.2f}}},
        paint, trim_lt, trim);

    // Flared supercar fenders + sculpted side intakes
    for (float cx : {38.0f, -34.0f}) {
        constexpr int kSegs = 8;
        const float r_in = 16.5f;
        for (int i = 0; i < kSegs; ++i) {
            const float a0 = (-10.0f + 200.0f * (static_cast<float>(i) / kSegs)) * (kPi / 180.0f);
            const float a1 = (-10.0f + 200.0f * (static_cast<float>(i + 1) / kSegs)) * (kPi / 180.0f);
            const Vec3 p0{cx + r_in * std::cos(a0), 36.2f, 10.5f + r_in * std::sin(a0)};
            const Vec3 p1{cx + r_in * std::cos(a1), 36.2f, 10.5f + r_in * std::sin(a1)};
            const Vec3 o0{cx + 18.2f * std::cos(a0), 38.2f, 10.5f + 18.2f * std::sin(a0)};
            const Vec3 o1{cx + 18.2f * std::cos(a1), 38.2f, 10.5f + 18.2f * std::sin(a1)};
            const Vec3 t0{p0.x, 21.5f, std::max(18.0f, o0.z)};
            const Vec3 t1{p1.x, 21.5f, std::max(18.0f, o1.z)};
            CarSymQuad(mesh, p0, p1, o1, o0, paint);
            CarSymQuad(mesh, o0, o1, t1, t0, paint);
        }
    }
    CarSymHexahedron(mesh,
        {{{-17.0f, 20.5f, 5.8f}, { 21.0f, 20.5f, 5.8f}, { 21.0f, 36.8f, 5.8f}, {-17.0f, 36.8f, 5.8f}}},
        {{{-17.0f, 20.5f, 21.5f}, { 21.0f, 20.5f, 18.4f}, { 21.0f, 35.0f, 18.4f}, {-17.0f, 35.0f, 21.5f}}},
        paint, paint, trim);
    CarSymTet(mesh,
        {-16.5f, 34.5f, 7.5f}, {-16.5f, 38.6f, 8.0f}, {-16.5f, 36.2f, 18.5f}, {4.0f, 35.0f, 13.0f},
        trim, trim_lt);

    // Low teardrop supercar canopy (glass) + painted pillars + crowned roof (Z = 32.4f)
    CarHexahedron(mesh,
        {{{-34.0f, -26.5f, 20.5f}, { 30.0f, -22.5f, 15.2f}, { 30.0f, 22.5f, 15.2f}, {-34.0f, 26.5f, 20.5f}}},
        {{{-19.0f, -18.5f, 32.0f}, {  6.0f, -17.5f, 31.6f}, {  6.0f, 17.5f, 31.6f}, {-19.0f, 18.5f, 32.0f}}},
        glass, trim, trim);
    CarSymQuad(mesh, {-19.0f, 0.0f, 32.4f}, {6.0f, 0.0f, 32.4f}, {6.0f, 17.8f, 31.6f}, {-19.0f, 18.7f, 32.0f}, paint);
    CarSymWedge(mesh,
        {27.0f, 21.0f, 15.6f}, {30.5f, 21.0f, 15.6f}, {28.5f, 23.2f, 15.6f},
        { 4.5f, 16.5f, 31.4f}, { 6.5f, 16.5f, 31.6f}, { 5.5f, 18.2f, 31.6f},
        paint, paint, paint);

    // Rear fascia, full-width taillight bar, diffuser & twin central octagonal exhausts
    CarHexahedron(mesh,
        {{{-54.0f, -35.8f, 6.2f}, {-49.5f, -35.8f, 6.2f}, {-49.5f, 35.8f, 6.2f}, {-54.0f, 35.8f, 6.2f}}},
        {{{-52.5f, -35.0f, 22.2f}, {-49.5f, -35.0f, 22.2f}, {-49.5f, 35.0f, 22.2f}, {-52.5f, 35.0f, 22.2f}}},
        paint, paint, trim);
    AddBox(mesh, {-53.5f, 0.0f, 17.8f}, {0.7f, 32.0f, 1.4f}, trim);
    AddBox(mesh, {-53.8f, 0.0f, 17.8f}, {0.7f, 30.5f, 0.7f}, taillight);
    AddOctagonalExhaust(mesh, {-50.5f, 9.5f, 10.5f}, 5.5f, 3.6f, 2.4f, 0.08f, 0.03f, nozzle, bore, true);

    ApplyCarAtlasUVs(mesh, 0, mesh.indices.size(), false);

    // Low sleek GT rear wing + stanchions + endplates (mapped to WING band)
    CarSymWedge(mesh,
        {-49.0f, 19.0f, 22.0f}, {-43.0f, 19.0f, 22.0f}, {-46.0f, 20.5f, 22.0f},
        {-49.5f, 19.2f, 29.2f}, {-44.0f, 19.2f, 29.0f}, {-46.5f, 20.5f, 29.0f},
        trim, trim, trim);
    const size_t wing_start = mesh.indices.size();
    CarHexahedron(mesh,
        {{{-54.0f, -35.5f, 29.0f}, {-43.0f, -35.5f, 28.6f}, {-43.0f, 35.5f, 28.6f}, {-54.0f, 35.5f, 29.0f}}},
        {{{-54.5f, -35.5f, 30.6f}, {-43.5f, -35.5f, 29.8f}, {-43.5f, 35.5f, 29.8f}, {-54.5f, 35.5f, 30.6f}}},
        paint, paint, paint);
    CarSymWedge(mesh,
        {-55.0f, 35.5f, 27.4f}, {-42.5f, 35.5f, 27.2f}, {-51.0f, 35.5f, 32.2f},
        {-55.0f, 36.6f, 27.4f}, {-42.5f, 36.6f, 27.2f}, {-51.0f, 36.6f, 32.2f},
        paint, paint, paint);
    ApplyCarAtlasUVs(mesh, wing_start, mesh.indices.size(), true);

    return mesh;
}

MeshData GeneratePlankCar() {
    MeshData mesh;
    // Ultra-wide futuristic stealth interceptor (chamfered split nose prongs, faceted canopy, single central jet nozzle)
    const Vec3 paint{1.0f, 1.0f, 1.0f};
    const Vec3 trim{0.10f, 0.11f, 0.14f};
    const Vec3 trim_lt{0.20f, 0.22f, 0.27f};
    const Vec3 glass{0.06f, 0.12f, 0.20f};
    const Vec3 turbine{0.32f, 0.36f, 0.44f};
    const Vec3 bore{0.04f, 0.05f, 0.07f};
    const Vec3 accent_glow{0.18f, 0.86f, 1.00f};

    // Ultra-wide faceted central armored body (chamfered edges)
    CarHexahedron(mesh,
        {{{-52.0f, -40.5f, 4.2f}, { 46.0f, -38.5f, 4.2f}, { 46.0f, 38.5f, 4.2f}, {-52.0f, 40.5f, 4.2f}}},
        {{{-50.0f, -37.0f, 18.0f}, { 44.0f, -33.5f, 13.0f}, { 44.0f, 33.5f, 13.0f}, {-50.0f, 37.0f, 18.0f}}},
        paint, paint, trim);

    // Split twin chamfered stealth nose prongs + central intake splitter
    CarSymHexahedron(mesh,
        {{{ 42.0f, 12.0f, 4.2f}, { 76.2f, 18.5f, 4.4f}, { 76.2f, 33.0f, 4.4f}, { 42.0f, 38.0f, 4.2f}}},
        {{{ 42.0f, 14.5f, 13.2f}, { 74.0f, 20.5f, 9.6f}, { 74.0f, 30.5f, 9.6f}, { 42.0f, 33.5f, 13.2f}}},
        paint, paint, trim);
    AddBox(mesh, {46.0f, 0.0f, 6.2f}, {6.0f, 12.0f, 2.2f}, trim);
    AddBox(mesh, {74.6f, -25.5f, 7.2f}, {1.2f, 5.5f, 1.2f}, accent_glow);
    AddBox(mesh, {74.6f,  25.5f, 7.2f}, {1.2f, 5.5f, 1.2f}, accent_glow);

    // Low faceted stealth cockpit canopy (glass) + armored spine + crowned roof (Z = 29.8f)
    CarHexahedron(mesh,
        {{{-32.0f, -20.5f, 16.2f}, { 32.0f, -16.0f, 13.2f}, { 32.0f, 16.0f, 13.2f}, {-32.0f, 20.5f, 16.2f}}},
        {{{-18.0f, -13.0f, 29.2f}, { 11.0f, -11.0f, 27.6f}, { 11.0f, 11.0f, 27.6f}, {-18.0f, 13.0f, 29.2f}}},
        glass, trim, trim);
    CarSymQuad(mesh, {-18.0f, 0.0f, 29.8f}, {11.0f, 0.0f, 28.4f}, {11.0f, 11.2f, 27.6f}, {-18.0f, 13.2f, 29.2f}, paint);

    // Faceted side armor skirts & rear diffuser fins
    CarSymWedge(mesh,
        {-46.0f, 37.5f, 4.4f}, {-46.0f, 41.2f, 5.0f}, {-46.0f, 39.0f, 10.0f},
        { 40.0f, 37.5f, 4.4f}, { 40.0f, 40.5f, 5.0f}, { 40.0f, 38.5f, 9.0f},
        trim, trim, trim_lt);
    AddBox(mesh, {-51.8f, 0.0f, 7.2f}, {2.2f, 24.0f, 2.6f}, trim);

    // Single massive central octagonal jet afterburner exhaust nozzle!
    AddOctagonalExhaust(mesh, {-49.0f, 0.0f, 13.8f}, 7.0f, 7.6f, 5.4f, 0.05f, 0.0f, turbine, bore, false);

    ApplyCarAtlasUVs(mesh, 0, mesh.indices.size(), false);

    // Twin swept stealth vertical bat-fins at rear (mapped to WING band)
    const size_t wing_start = mesh.indices.size();
    CarSymWedge(mesh,
        {-52.5f, 30.5f, 17.0f}, {-30.0f, 30.5f, 16.0f}, {-49.5f, 33.5f, 32.8f},
        {-52.5f, 32.5f, 17.0f}, {-30.0f, 32.5f, 16.0f}, {-49.5f, 35.0f, 32.8f},
        paint, paint, paint);
    ApplyCarAtlasUVs(mesh, wing_start, mesh.indices.size(), true);

    return mesh;
}

MeshData GenerateCarBody(CarBodyId body) {
    // Prefer real sculpted Wavefront .obj assets in assets/models/<slug>.obj when present
    if (const std::string obj_path = obj_loader::FindCarModelPath(cosmetics::BodySlug(body)); !obj_path.empty()) {
        MeshData loaded;
        if (obj_loader::LoadCarObj(obj_path, loaded)) {
            return loaded;
        }
    }
    switch (body) {
    case CarBodyId::Octane:    return GenerateOctaneCar();
    case CarBodyId::Fennec:    return GenerateFennecCar();
    case CarBodyId::TakumiRXT: return GenerateTakumiRXTCar();
    case CarBodyId::Dominus:   return GenerateDominusCar();
    case CarBodyId::Breakout:  return GenerateBreakoutCar();
    case CarBodyId::Plank:     return GeneratePlankCar();
    }
    return GenerateOctaneCar();
}

Vec3 TopperMountPos(CarBodyId body) noexcept {
    switch (body) {
    case CarBodyId::Octane:    return {-5.5f, 0.0f, 38.6f};
    case CarBodyId::Fennec:    return {-12.5f, 0.0f, 38.7f};
    case CarBodyId::TakumiRXT: return {-7.0f, 0.0f, 37.8f};
    case CarBodyId::Dominus:   return {-12.0f, 0.0f, 34.4f};
    case CarBodyId::Breakout:  return {-7.5f, 0.0f, 32.4f};
    case CarBodyId::Plank:     return {-6.0f, 0.0f, 29.8f};
    }
    return {-5.5f, 0.0f, 38.6f};
}

MeshData GenerateTopper(TopperStyle style) {
    MeshData mesh;
    const Vec3 white{1.0f, 1.0f, 1.0f};

    switch (style) {
    case TopperStyle::Halo: {
        // Floating glowing torus ring above the roof (tinted by accent color)
        constexpr int kSegs = 24;
        const float r_major = 17.5f;
        const float r_tube = 2.6f;
        const float z_off = 12.0f;
        for (int i = 0; i < kSegs; ++i) {
            float a0 = (2.0f * kPi * i) / kSegs;
            float a1 = (2.0f * kPi * (i + 1)) / kSegs;
            Vec3 c0{std::cos(a0) * r_major, std::sin(a0) * r_major, z_off};
            Vec3 c1{std::cos(a1) * r_major, std::sin(a1) * r_major, z_off};
            Vec3 rad0{std::cos(a0), std::sin(a0), 0.0f};
            Vec3 rad1{std::cos(a1), std::sin(a1), 0.0f};
            Vec3 up{0.0f, 0.0f, 1.0f};
            // 4-sided diamond tube around ring
            std::array<Vec3, 4> ring0 = {{c0 + rad0 * r_tube, c0 + up * r_tube, c0 - rad0 * r_tube, c0 - up * r_tube}};
            std::array<Vec3, 4> ring1 = {{c1 + rad1 * r_tube, c1 + up * r_tube, c1 - rad1 * r_tube, c1 - up * r_tube}};
            for (int k = 0; k < 4; ++k) {
                int kn = (k + 1) % 4;
                AddQuad(mesh, ring0[k], ring1[k], ring1[kn], ring0[kn], white);
            }
        }
        break;
    }
    case TopperStyle::Crown: {
        // Royal 5-point golden crown
        const Vec3 gold{1.0f, 0.84f, 0.18f};
        const Vec3 gem{0.96f, 0.16f, 0.24f};
        constexpr int kPts = 5;
        const float r_base = 12.5f;
        const float r_top = 15.0f;
        for (int i = 0; i < kPts; ++i) {
            float a0 = (2.0f * kPi * i) / kPts;
            float am = (2.0f * kPi * (i + 0.5f)) / kPts;
            float a1 = (2.0f * kPi * (i + 1)) / kPts;
            Vec3 b0{std::cos(a0) * r_base, std::sin(a0) * r_base, 0.0f};
            Vec3 b1{std::cos(a1) * r_base, std::sin(a1) * r_base, 0.0f};
            Vec3 t0{std::cos(a0) * r_top, std::sin(a0) * r_top, 9.0f};
            Vec3 t1{std::cos(a1) * r_top, std::sin(a1) * r_top, 9.0f};
            Vec3 peak{std::cos(am) * (r_top + 1.5f), std::sin(am) * (r_top + 1.5f), 19.0f};
            AddQuad(mesh, b0, b1, t1, t0, gold);
            AddQuad(mesh, b1, b0, t0, t1, gold);
            AddTriangle(mesh, t0, t1, peak, gold);
            AddTriangle(mesh, t1, t0, peak, gold);
            AddBox(mesh, peak, {2.0f, 2.0f, 2.0f}, gem);
        }
        break;
    }
    case TopperStyle::DevilHorns: {
        // Twin swept curved devil horns
        const Vec3 horn_col{0.96f, 0.18f, 0.18f};
        for (float side : {-1.0f, 1.0f}) {
            Vec3 p0{0.0f, side * 12.0f, 0.0f};
            Vec3 p1{3.0f, side * 18.0f, 11.0f};
            Vec3 p2{10.0f, side * 15.0f, 22.0f};
            AddBox(mesh, (p0 + p1) * 0.5f, {4.0f, 4.5f, 6.0f}, horn_col);
            AddTriangle(mesh, p1 + Vec3{-3.5f, 0.0f, 0.0f}, p1 + Vec3{3.5f, 0.0f, 0.0f}, p2, horn_col);
            AddTriangle(mesh, p1 + Vec3{3.5f, 0.0f, 0.0f}, p1 + Vec3{0.0f, side * 3.5f, 0.0f}, p2, horn_col);
            AddTriangle(mesh, p1 + Vec3{0.0f, side * 3.5f, 0.0f}, p1 + Vec3{-3.5f, 0.0f, 0.0f}, p2, horn_col);
            AddTriangle(mesh, p1 + Vec3{-3.5f, 0.0f, 0.0f}, p1 + Vec3{0.0f, -side * 3.5f, 0.0f}, p2, horn_col);
            AddTriangle(mesh, p1 + Vec3{0.0f, -side * 3.5f, 0.0f}, p1 + Vec3{3.5f, 0.0f, 0.0f}, p2, horn_col);
        }
        break;
    }
    case TopperStyle::TopHat: {
        const Vec3 black{0.12f, 0.13f, 0.16f};
        AddBox(mesh, {0.0f, 0.0f, 1.5f}, {16.0f, 16.0f, 1.8f}, black);
        AddBox(mesh, {0.0f, 0.0f, 5.5f}, {11.2f, 11.2f, 2.5f}, white); // Colored ribbon band
        AddBox(mesh, {0.0f, 0.0f, 14.5f}, {10.5f, 10.5f, 7.0f}, black);
        break;
    }
    case TopperStyle::Mohawk: {
        // Spiky 4-fin punk mohawk along center X
        for (int i = 0; i < 4; ++i) {
            float x = -12.0f + static_cast<float>(i) * 8.0f;
            float h = 18.0f - std::fabs(x) * 0.25f;
            Vec3 base_b{x - 3.5f, 0.0f, 0.0f};
            Vec3 base_f{x + 3.5f, 0.0f, 0.0f};
            Vec3 base_l{x,  2.2f, 0.0f};
            Vec3 base_r{x, -2.2f, 0.0f};
            Vec3 tip{x + 2.0f, 0.0f, h};
            AddTriangle(mesh, base_b, base_l, tip, white);
            AddTriangle(mesh, base_l, base_f, tip, white);
            AddTriangle(mesh, base_f, base_r, tip, white);
            AddTriangle(mesh, base_r, base_b, tip, white);
        }
        break;
    }
    case TopperStyle::None:
    default:
        break;
    }
    return mesh;
}

MeshData GenerateWheelStyled(WheelStyle style, float radius, float width, int segments) {
    MeshData mesh;
    const float hy = width * 0.5f;
    const Vec3 tire_col{0.09f, 0.10f, 0.12f};
    const Vec3 tire_side{0.13f, 0.14f, 0.17f};

    Vec3 rim_col{0.78f, 0.82f, 0.88f};
    Vec3 hub_col{0.20f, 0.22f, 0.26f};
    Vec3 barrel_col{0.08f, 0.09f, 0.11f};
    float rim_r = radius * 0.68f;
    int spoke_count = 5;
    bool neon_ring = false;

    switch (style) {
    case WheelStyle::Classic:
        rim_col = {0.78f, 0.82f, 0.88f};
        hub_col = {0.32f, 0.35f, 0.40f};
        rim_r = radius * 0.66f;
        spoke_count = 5;
        break;
    case WheelStyle::Sport5Spoke:
        rim_col = {0.88f, 0.91f, 0.96f};
        hub_col = {0.16f, 0.18f, 0.22f};
        rim_r = radius * 0.72f;
        spoke_count = 5;
        break;
    case WheelStyle::NeonRing:
        rim_col = {1.0f, 1.0f, 1.0f}; // Tinted with accent glow in renderer
        hub_col = {0.12f, 0.14f, 0.18f};
        rim_r = radius * 0.74f;
        spoke_count = 6;
        neon_ring = true;
        break;
    case WheelStyle::GoldAlloy:
        rim_col = {1.00f, 0.80f, 0.22f};
        hub_col = {0.32f, 0.24f, 0.08f};
        rim_r = radius * 0.70f;
        spoke_count = 6;
        break;
    case WheelStyle::CyberBlade:
        rim_col = {0.16f, 0.92f, 1.00f};
        hub_col = {0.10f, 0.14f, 0.22f};
        rim_r = radius * 0.73f;
        spoke_count = 6;
        break;
    case WheelStyle::CrimsonRim:
        rim_col = {0.96f, 0.16f, 0.20f};
        hub_col = {0.12f, 0.12f, 0.14f};
        rim_r = radius * 0.70f;
        spoke_count = 5;
        break;
    }

    const Vec3 n_ny{0.0f, -1.0f, 0.0f};
    const Vec3 n_py{0.0f,  1.0f, 0.0f};
    const float rim_lip_in = rim_r * 0.84f;
    const float hub_r = rim_r * 0.30f;

    for (int i = 0; i < segments; ++i) {
        const float a0 = (2.0f * kPi * i) / segments;
        const float a1 = (2.0f * kPi * (i + 1)) / segments;
        const float c0 = std::cos(a0), s0 = std::sin(a0);
        const float c1 = std::cos(a1), s1 = std::sin(a1);

        // Tire tread
        const Vec3 t0{c0 * radius, -hy, s0 * radius};
        const Vec3 t1{c1 * radius, -hy, s1 * radius};
        const Vec3 t2{c1 * radius,  hy, s1 * radius};
        const Vec3 t3{c0 * radius,  hy, s0 * radius};
        const Vec3 n_mid = Vec3{(c0 + c1) * 0.5f, 0.0f, (s0 + s1) * 0.5f}.Normalized();
        AddQuad(mesh, t0, t3, t2, t1, tire_col, &n_mid);

        // Recessed inner barrel backing disc
        const Vec3 b0_ny{c0 * rim_lip_in, -hy + 0.4f, s0 * rim_lip_in};
        const Vec3 b1_ny{c1 * rim_lip_in, -hy + 0.4f, s1 * rim_lip_in};
        const Vec3 b0_py{c0 * rim_lip_in,  hy - 0.4f, s0 * rim_lip_in};
        const Vec3 b1_py{c1 * rim_lip_in,  hy - 0.4f, s1 * rim_lip_in};
        AddTriangle(mesh, {0.0f, -hy + 0.4f, 0.0f}, b0_ny, b1_ny, barrel_col, &n_ny);
        AddTriangle(mesh, {0.0f,  hy - 0.4f, 0.0f}, b1_py, b0_py, barrel_col, &n_py);

        // Outer metallic rim lip ring (contrasts sharply with black tire sidewall)
        const Vec3 i0_ny{c0 * rim_lip_in, -hy - 0.5f, s0 * rim_lip_in};
        const Vec3 i1_ny{c1 * rim_lip_in, -hy - 0.5f, s1 * rim_lip_in};
        const Vec3 i0_py{c0 * rim_lip_in,  hy + 0.5f, s0 * rim_lip_in};
        const Vec3 i1_py{c1 * rim_lip_in,  hy + 0.5f, s1 * rim_lip_in};

        const Vec3 r0_ny{c0 * rim_r, -hy - 0.5f, s0 * rim_r};
        const Vec3 r1_ny{c1 * rim_r, -hy - 0.5f, s1 * rim_r};
        const Vec3 r0_py{c0 * rim_r,  hy + 0.5f, s0 * rim_r};
        const Vec3 r1_py{c1 * rim_r,  hy + 0.5f, s1 * rim_r};

        AddQuad(mesh, i0_ny, r0_ny, r1_ny, i1_ny, rim_col, &n_ny);
        AddQuad(mesh, i0_py, i1_py, r1_py, r0_py, rim_col, &n_py);

        // Tire sidewall from outer rim to tread
        AddQuad(mesh, r0_ny, t0, t1, r1_ny, tire_side, &n_ny);
        AddQuad(mesh, r0_py, r1_py, t2, t3, tire_side, &n_py);

        // Center hub cap
        const Vec3 cap_col = neon_ring ? rim_col : hub_col;
        const Vec3 h0_ny{c0 * hub_r, -hy - 0.9f, s0 * hub_r};
        const Vec3 h1_ny{c1 * hub_r, -hy - 0.9f, s1 * hub_r};
        const Vec3 h0_py{c0 * hub_r,  hy + 0.9f, s0 * hub_r};
        const Vec3 h1_py{c1 * hub_r,  hy + 0.9f, s1 * hub_r};
        AddTriangle(mesh, {0.0f, -hy - 0.95f, 0.0f}, h0_ny, h1_ny, cap_col, &n_ny);
        AddTriangle(mesh, {0.0f,  hy + 0.95f, 0.0f}, h1_py, h0_py, cap_col, &n_py);
    }

    // Crisp protruding radial spokes so wheel spin & steering read unmistakably
    const float spoke_half_ang = 0.14f;
    const Vec3 spoke_col = neon_ring ? Vec3{0.82f, 0.86f, 0.92f} : rim_col;
    for (int s = 0; s < spoke_count; ++s) {
        const float a_mid = (2.0f * kPi * s) / static_cast<float>(spoke_count);
        const float a_lo = a_mid - spoke_half_ang;
        const float a_hi = a_mid + spoke_half_ang;
        const float clo = std::cos(a_lo), slo = std::sin(a_lo);
        const float chi = std::cos(a_hi), shi = std::sin(a_hi);

        const float y_sp = hy + 0.7f;
        const float r_in_s = hub_r * 0.85f;
        const float r_out_s = rim_lip_in * 1.02f;

        AddQuad(mesh,
                {clo * r_in_s,  -y_sp, slo * r_in_s},
                {clo * r_out_s, -y_sp, slo * r_out_s},
                {chi * r_out_s, -y_sp, shi * r_out_s},
                {chi * r_in_s,  -y_sp, shi * r_in_s},
                spoke_col, &n_ny);
        AddQuad(mesh,
                {clo * r_in_s,   y_sp, slo * r_in_s},
                {chi * r_in_s,   y_sp, shi * r_in_s},
                {chi * r_out_s,  y_sp, shi * r_out_s},
                {clo * r_out_s,  y_sp, slo * r_out_s},
                spoke_col, &n_py);
    }

    return mesh;
}

MeshData GenerateWheel(float radius, float width, int segments) {
    return GenerateWheelStyled(WheelStyle::Sport5Spoke, radius, width, segments);
}

MeshData GenerateBall(float radius, int subdivisions) {
    return BuildIcosphere(radius, subdivisions, true);
}

MeshData GenerateBeachBall(float radius, int stacks, int slices) {
    MeshData mesh;
    stacks = std::max(8, stacks);
    // Force slices to be a multiple of 6 so each of the 6 classic beach ball panels aligns cleanly
    slices = std::max(12, ((slices + 5) / 6) * 6);

    static constexpr std::array<Vec3, 6> kPanelColors = {{
        {0.96f, 0.22f, 0.20f}, // Coral Red
        {0.97f, 0.98f, 0.99f}, // Crisp White
        {0.10f, 0.66f, 0.96f}, // Ocean Blue
        {0.97f, 0.98f, 0.99f}, // Crisp White
        {1.00f, 0.84f, 0.14f}, // Sunny Yellow
        {0.97f, 0.98f, 0.99f}, // Crisp White
    }};
    const Vec3 cap_white{0.99f, 0.99f, 0.98f};
    const Vec3 cap_rim{0.96f, 0.24f, 0.22f};

    auto sphere_dir = [&](int st, int sl) noexcept -> Vec3 {
        const float phi = kPi * static_cast<float>(st) / static_cast<float>(stacks); // 0 (+Z) .. pi (-Z)
        const float theta = 2.0f * kPi * static_cast<float>(sl) / static_cast<float>(slices);
        const float sp = std::sin(phi);
        return {sp * std::cos(theta), sp * std::sin(theta), std::cos(phi)};
    };

    auto emit_sphere_tri = [&](const Vec3& d0, const Vec3& d1, const Vec3& d2, const Vec3& col) {
        const Vec3 p0 = d0 * radius;
        const Vec3 p1 = d1 * radius;
        const Vec3 p2 = d2 * radius;
        Vec3 g = (p1 - p0).Cross(p2 - p0);
        if (g.LengthSq() < 1e-4f) return;
        const Vec3 avg = (d0 + d1 + d2).NormalizedSafe(Vec3::UnitZ());
        const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
        if (g.Dot(avg) >= 0.0f) {
            mesh.vertices.push_back({p0, d0, col});
            mesh.vertices.push_back({p1, d1, col});
            mesh.vertices.push_back({p2, d2, col});
        } else {
            mesh.vertices.push_back({p0, d0, col});
            mesh.vertices.push_back({p2, d2, col});
            mesh.vertices.push_back({p1, d1, col});
        }
        mesh.indices.push_back(base + 0);
        mesh.indices.push_back(base + 1);
        mesh.indices.push_back(base + 2);
    };

    const int slices_per_panel = slices / 6;
    for (int st = 0; st < stacks; ++st) {
        const bool is_polar_cap = (st <= 1 || st >= stacks - 2);
        const bool is_cap_ring = (st == 2 || st == stacks - 3);
        for (int sl = 0; sl < slices; ++sl) {
            const int panel_idx = (sl / slices_per_panel) % 6;
            Vec3 col = kPanelColors[static_cast<size_t>(panel_idx)];
            if (is_polar_cap) {
                col = cap_white;
            } else if (is_cap_ring) {
                col = Vec3::Lerp(col, cap_rim, 0.35f);
            }

            const Vec3 d00 = sphere_dir(st, sl);
            const Vec3 d10 = sphere_dir(st + 1, sl);
            const Vec3 d11 = sphere_dir(st + 1, sl + 1);
            const Vec3 d01 = sphere_dir(st, sl + 1);

            if (st > 0) {
                emit_sphere_tri(d00, d10, d01, col);
            }
            if (st < stacks - 1) {
                emit_sphere_tri(d01, d10, d11, col);
            }
        }
    }

    return mesh;
}

MeshData GenerateUnitSphere(int subdivisions) {
    return BuildIcosphere(1.0f, subdivisions, false);
}

MeshData GenerateFlatRing(float inner_r, float outer_r, int segments) {
    MeshData mesh;
    const Vec3 up = Vec3::UnitZ();
    const Vec3 col{1.0f, 1.0f, 1.0f};
    for (int i = 0; i < segments; ++i) {
        float a0 = (2.0f * kPi * i) / segments;
        float a1 = (2.0f * kPi * (i + 1)) / segments;
        Vec3 p0{std::cos(a0) * inner_r, std::sin(a0) * inner_r, 0.0f};
        Vec3 p1{std::cos(a0) * outer_r, std::sin(a0) * outer_r, 0.0f};
        Vec3 p2{std::cos(a1) * outer_r, std::sin(a1) * outer_r, 0.0f};
        Vec3 p3{std::cos(a1) * inner_r, std::sin(a1) * inner_r, 0.0f};
        AddQuad(mesh, p0, p1, p2, p3, col, &up);
    }
    return mesh;
}

MeshData GenerateBoostPadBase(int segments) {
    MeshData mesh;
    const Vec3 up = Vec3::UnitZ();
    const Vec3 base_col{0.18f, 0.21f, 0.26f};
    const Vec3 well_col{0.10f, 0.12f, 0.16f};
    const Vec3 ring_col{1.0f, 1.0f, 1.0f};
    const Vec3 core_col{0.82f, 0.90f, 1.00f};
    const Vec3 center_pt{0.0f, 0.0f, 4.8f};

    for (int i = 0; i < segments; ++i) {
        const float a0 = (2.0f * kPi * i) / segments;
        const float a1 = (2.0f * kPi * (i + 1)) / segments;
        const float c0 = std::cos(a0), s0 = std::sin(a0);
        const float c1 = std::cos(a1), s1 = std::sin(a1);

        // Outer beveled metallic housing
        const Vec3 b0{c0 * 1.0f, s0 * 1.0f, 0.0f};
        const Vec3 b1{c1 * 1.0f, s1 * 1.0f, 0.0f};
        const Vec3 t1{c1 * 0.80f, s1 * 0.80f, 6.0f};
        const Vec3 t0{c0 * 0.80f, s0 * 0.80f, 6.0f};
        AddQuad(mesh, b0, b1, t1, t0, base_col);

        // Glowing outer energy ring
        const Vec3 i0{c0 * 0.56f, s0 * 0.56f, 6.5f};
        const Vec3 i1{c1 * 0.56f, s1 * 0.56f, 6.5f};
        AddQuad(mesh, i0, t0, t1, i1, ring_col, &up);

        // Dark recessed well + luminous inner core disc
        const Vec3 w0{c0 * 0.40f, s0 * 0.40f, 4.6f};
        const Vec3 w1{c1 * 0.40f, s1 * 0.40f, 4.6f};
        AddQuad(mesh, w0, i0, i1, w1, well_col, &up);
        AddTriangle(mesh, center_pt, w0, w1, core_col, &up);
    }
    return mesh;
}

MeshData GenerateRumbleSpikes() {
    MeshData mesh;
    const Vec3 spike_col{0.85f, 0.90f, 0.98f};
    const std::array<Vec3, 8> bases = {{
        { 48.0f,  0.0f, 22.0f},
        { 22.0f, -24.0f, 32.0f},
        { 22.0f,  24.0f, 32.0f},
        {-12.0f, -22.0f, 41.0f},
        {-12.0f,  22.0f, 41.0f},
        { -2.0f,   0.0f, 42.0f},
        {-36.0f, -18.0f, 36.0f},
        {-36.0f,  18.0f, 36.0f}
    }};
    for (const Vec3& b : bases) {
        Vec3 dir = (b + Vec3{10.0f, 0.0f, 30.0f}).Normalized();
        Vec3 tip = b + dir * 24.0f;
        Vec3 side1 = dir.Cross(Vec3::UnitY()).NormalizedSafe(Vec3::UnitX()) * 5.0f;
        Vec3 side2 = dir.Cross(side1).NormalizedSafe(Vec3::UnitY()) * 5.0f;
        AddTriangle(mesh, b + side1, b + side2, tip, spike_col);
        AddTriangle(mesh, b + side2, b - side1, tip, spike_col);
        AddTriangle(mesh, b - side1, b - side2, tip, spike_col);
        AddTriangle(mesh, b - side2, b + side1, tip, spike_col);
    }
    return mesh;
}

MeshData GenerateRumbleBoxingGlove() {
    MeshData mesh;
    const Vec3 glove_red{0.94f, 0.14f, 0.10f};
    const Vec3 glove_dark{0.68f, 0.08f, 0.06f};
    const Vec3 cuff_white{0.95f, 0.95f, 0.98f};
    const Vec3 metal_grey{0.58f, 0.62f, 0.68f};

    // Metallic spring collar mount at rear (-X)
    AddBox(mesh, {-24.0f, 0.0f, 0.0f}, {5.0f, 11.0f, 11.0f}, metal_grey);
    // White padded wrist cuff
    AddBox(mesh, {-12.0f, 0.0f, 0.0f}, {8.0f, 14.0f, 14.0f}, cuff_white);
    // Main bulbous padded red fist (+X forward)
    AddBox(mesh, {10.0f, 0.0f, 1.0f}, {18.0f, 19.0f, 17.0f}, glove_red);
    AddBox(mesh, {26.0f, 0.0f, 1.0f}, {6.0f, 15.0f, 13.0f}, glove_red);
    AddBox(mesh, {10.0f, 0.0f, -15.0f}, {14.0f, 14.0f, 3.0f}, glove_dark);
    // Tucked thumb on +Y side
    AddBox(mesh, {8.0f, 19.0f, -4.0f}, {11.0f, 6.0f, 8.0f}, glove_dark);
    return mesh;
}

MeshData GenerateRumbleBoot() {
    MeshData mesh;
    const Vec3 leather{0.58f, 0.30f, 0.12f};
    const Vec3 leather_hi{0.72f, 0.40f, 0.18f};
    const Vec3 sole{0.14f, 0.12f, 0.10f};
    const Vec3 metal{0.62f, 0.66f, 0.72f};

    // Spring mount at heel (-X)
    AddBox(mesh, {-22.0f, 0.0f, 4.0f}, {4.0f, 9.0f, 9.0f}, metal);
    // Heavy rubber tread sole (bottom -Z)
    AddBox(mesh, {2.0f, 0.0f, -14.0f}, {22.0f, 13.0f, 4.0f}, sole);
    // Tall ankle shaft
    AddBox(mesh, {-10.0f, 0.0f, 6.0f}, {11.0f, 12.0f, 17.0f}, leather);
    // Vamp & reinforced toe cap (+X forward)
    AddBox(mesh, {11.0f, 0.0f, -3.0f}, {14.0f, 12.5f, 8.5f}, leather_hi);
    AddBox(mesh, {22.0f, 0.0f, -4.0f}, {5.0f, 11.0f, 7.0f}, leather);
    return mesh;
}

MeshData GenerateRumblePlunger() {
    MeshData mesh;
    const Vec3 cup_red{0.94f, 0.16f, 0.16f};
    const Vec3 rim_white{0.95f, 0.95f, 0.98f};
    const Vec3 handle_mag{0.74f, 0.22f, 0.78f};

    // Handle shaft behind cup (-X)
    AddBox(mesh, {-18.0f, 0.0f, 0.0f}, {14.0f, 4.0f, 4.0f}, handle_mag);
    // White collar
    AddBox(mesh, {-3.0f, 0.0f, 0.0f}, {4.0f, 11.0f, 11.0f}, rim_white);
    // Red suction cup dome (+X toward ball)
    constexpr int kSeg = 14;
    constexpr float kTwoPi = 6.28318530718f;
    const Vec3 apex{-1.0f, 0.0f, 0.0f};
    const float r_mid = 16.0f;
    const float r_lip = 22.0f;
    for (int i = 0; i < kSeg; ++i) {
        const float a0 = kTwoPi * static_cast<float>(i) / static_cast<float>(kSeg);
        const float a1 = kTwoPi * static_cast<float>(i + 1) / static_cast<float>(kSeg);
        const Vec3 m0{8.0f, std::cos(a0) * r_mid, std::sin(a0) * r_mid};
        const Vec3 m1{8.0f, std::cos(a1) * r_mid, std::sin(a1) * r_mid};
        const Vec3 l0{16.0f, std::cos(a0) * r_lip, std::sin(a0) * r_lip};
        const Vec3 l1{16.0f, std::cos(a1) * r_lip, std::sin(a1) * r_lip};
        AddTriangle(mesh, apex, m0, m1, cup_red);
        AddQuad(mesh, m0, l0, l1, m1, cup_red);
        AddQuad(mesh, l0, m0, m1, l1, rim_white); // inner rim
    }
    return mesh;
}

MeshData GenerateRumbleGrappleHook() {
    MeshData mesh;
    const Vec3 steel{0.70f, 0.80f, 0.94f};
    const Vec3 cyan_tip{0.20f, 0.76f, 1.00f};

    // Central metallic shank along +X
    AddBox(mesh, {-6.0f, 0.0f, 0.0f}, {16.0f, 4.5f, 4.5f}, steel);
    AddBox(mesh, {12.0f, 0.0f, 0.0f}, {5.0f, 6.5f, 6.5f}, cyan_tip);

    // 3 barbed anchor prongs flaring backward-outward from tip
    constexpr float kTwoPi = 6.28318530718f;
    for (int i = 0; i < 3; ++i) {
        const float ang = kTwoPi * static_cast<float>(i) / 3.0f;
        const Vec3 rad{0.0f, std::cos(ang), std::sin(ang)};
        const Vec3 tang{0.0f, -std::sin(ang), std::cos(ang)};
        const Vec3 base{10.0f, rad.y * 5.0f, rad.z * 5.0f};
        const Vec3 elbow{-2.0f, rad.y * 20.0f, rad.z * 20.0f};
        const Vec3 tip{-10.0f, rad.y * 16.0f, rad.z * 16.0f};
        AddBox(mesh, (base + elbow) * 0.5f, {7.0f, 3.0f, 3.0f}, steel);
        AddTriangle(mesh, elbow + tang * 3.5f, elbow - tang * 3.5f, tip, cyan_tip);
        AddTriangle(mesh, base + tang * 3.0f, elbow + tang * 3.5f, elbow - tang * 3.5f, steel);
    }
    return mesh;
}

MeshData GenerateRumbleMagnet() {
    MeshData mesh;
    const Vec3 mag_orange{0.98f, 0.48f, 0.10f};
    const Vec3 pole_gold{1.00f, 0.86f, 0.22f};

    // Horseshoe U-shape open toward +X
    AddBox(mesh, {-14.0f,  0.0f, 0.0f}, {5.0f, 18.0f, 5.0f}, mag_orange);
    AddBox(mesh, { -1.0f,  13.0f, 0.0f}, {12.0f, 5.0f, 5.0f}, mag_orange);
    AddBox(mesh, { -1.0f, -13.0f, 0.0f}, {12.0f, 5.0f, 5.0f}, mag_orange);
    // Yellow/gold pole tips (+X)
    AddBox(mesh, { 13.0f,  13.0f, 0.0f}, {4.5f, 5.2f, 5.2f}, pole_gold);
    AddBox(mesh, { 13.0f, -13.0f, 0.0f}, {4.5f, 5.2f, 5.2f}, pole_gold);
    return mesh;
}

MeshData GenerateRumbleIceCage() {
    MeshData mesh;
    const Vec3 ice_cyan{0.52f, 0.90f, 1.00f};
    const Vec3 ice_white{0.88f, 0.98f, 1.00f};
    constexpr float kBaseR = cfg::BALL_RADIUS * 0.96f;
    constexpr float kTipR = cfg::BALL_RADIUS * 1.38f;

    // 12 outward crystal spires in 3 rings
    constexpr float kTwoPi = 6.28318530718f;
    for (int ring = 0; ring < 3; ++ring) {
        const float lat = (ring == 0) ? -0.58f : ((ring == 1) ? 0.0f : 0.58f);
        const int count = (ring == 1) ? 6 : 4;
        for (int i = 0; i < count; ++i) {
            const float lon = kTwoPi * static_cast<float>(i) / static_cast<float>(count) +
                              static_cast<float>(ring) * 0.55f;
            const Vec3 dir{
                std::cos(lat) * std::cos(lon),
                std::cos(lat) * std::sin(lon),
                std::sin(lat)
            };
            const Vec3 b = dir * kBaseR;
            const Vec3 tip = dir * kTipR;
            const Vec3 s1 = dir.Cross(std::fabs(dir.z) < 0.85f ? Vec3::UnitZ() : Vec3::UnitX())
                                .NormalizedSafe(Vec3::UnitX()) * 22.0f;
            const Vec3 s2 = dir.Cross(s1).NormalizedSafe(Vec3::UnitY()) * 22.0f;
            const Vec3& col = ((i + ring) % 2 == 0) ? ice_cyan : ice_white;
            AddTriangle(mesh, b + s1, b + s2, tip, col);
            AddTriangle(mesh, b + s2, b - s1, tip, col);
            AddTriangle(mesh, b - s1, b - s2, tip, col);
            AddTriangle(mesh, b - s2, b + s1, tip, col);
        }
    }
    return mesh;
}

MeshData GenerateRumbleCable(int segments) {
    MeshData mesh;
    const int segs = std::max(6, segments);
    constexpr float kTwoPi = 6.28318530718f;
    const Vec3 white{1.0f, 1.0f, 1.0f};
    for (int i = 0; i < segs; ++i) {
        const float a0 = kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
        const float a1 = kTwoPi * static_cast<float>(i + 1) / static_cast<float>(segs);
        const Vec3 p00{0.0f, std::cos(a0), std::sin(a0)};
        const Vec3 p01{0.0f, std::cos(a1), std::sin(a1)};
        const Vec3 p10{1.0f, std::cos(a0), std::sin(a0)};
        const Vec3 p11{1.0f, std::cos(a1), std::sin(a1)};
        AddQuad(mesh, p00, p10, p11, p01, white);
    }
    return mesh;
}

MeshData GenerateUnitCube() {
    MeshData mesh;
    AddBox(mesh, Vec3::Zero(), Vec3{0.5f, 0.5f, 0.5f}, {1.0f, 1.0f, 1.0f});
    return mesh;
}

MeshData GenerateArenaBackdrop(ArenaTheme theme) {
    MeshData mesh;
    const float ex = cfg::ARENA_EXTENT_X; // 4096
    const float ey = cfg::ARENA_EXTENT_Y; // 5120

    auto add_pillar = [&](float x, float y, float z0, float z1, float rx, float ry, const Vec3& col) {
        AddBox(mesh, {x, y, 0.5f * (z0 + z1)}, {rx, ry, 0.5f * (z1 - z0)}, col);
    };

    switch (theme) {
    case ArenaTheme::FuturaGarden: {
        // Lush sunlit botanical glasshouse eco-park: cream stone tiers, reflecting water pools,
        // golden garden lanterns, multi-tone geometric trees, sweeping conservatory arches, distant ridges
        const Vec3 stone_light{0.93f, 0.91f, 0.85f};
        const Vec3 stone_mid{0.78f, 0.76f, 0.68f};
        const Vec3 stone_trim{0.88f, 0.78f, 0.44f};
        const Vec3 hill_near{0.24f, 0.56f, 0.27f};
        const Vec3 hill_far{0.18f, 0.42f, 0.28f};
        const Vec3 ridge_col{0.34f, 0.50f, 0.54f};
        const Vec3 tree_deep{0.11f, 0.36f, 0.17f};
        const Vec3 tree_mid{0.18f, 0.52f, 0.23f};
        const Vec3 tree_sun{0.32f, 0.68f, 0.30f};
        const Vec3 shrub_col{0.42f, 0.74f, 0.34f};
        const Vec3 flower_col{0.98f, 0.94f, 0.78f};
        const Vec3 trunk_col{0.42f, 0.28f, 0.16f};
        const Vec3 pool_col{0.18f, 0.72f, 0.84f};
        const Vec3 lantern_glow{1.00f, 0.86f, 0.46f};
        const Vec3 sun_col{1.00f, 0.96f, 0.78f};

        // Side stone terraces, reflecting pools, lantern walkways & lush multi-tier hills
        for (float sx : {-1.0f, 1.0f}) {
            // Lower promenade terrace right outside the glass walls
            AddBox(mesh, {sx * (ex + 430.0f), 0.0f, 180.0f}, {330.0f, ey + 650.0f, 180.0f}, stone_light);
            // Reflecting cyan water pools inlaid along the promenade with gold trim curbs
            AddBox(mesh, {sx * (ex + 420.0f), 0.0f, 366.0f}, {160.0f, ey - 500.0f, 8.0f}, pool_col);
            AddBox(mesh, {sx * (ex + 250.0f), 0.0f, 372.0f}, {18.0f, ey - 460.0f, 14.0f}, stone_trim);
            AddBox(mesh, {sx * (ex + 590.0f), 0.0f, 372.0f}, {18.0f, ey - 460.0f, 14.0f}, stone_trim);

            // Second elevated botanical terrace + outer rolling hills
            AddBox(mesh, {sx * (ex + 1020.0f), 0.0f, 460.0f}, {340.0f, ey + 950.0f, 460.0f}, stone_mid);
            AddBox(mesh, {sx * (ex + 1680.0f), 0.0f, 820.0f}, {480.0f, ey + 1500.0f, 820.0f}, hill_near);
            AddBox(mesh, {sx * (ex + 2600.0f), 0.0f, 1180.0f}, {620.0f, ey + 2400.0f, 1180.0f}, hill_far);

            // Warm golden garden lantern pillars lining the glass walkway
            for (int i = -4; i <= 4; ++i) {
                const float ly = static_cast<float>(i) * 1080.0f;
                const float lx = sx * (ex + 190.0f);
                add_pillar(lx, ly, 360.0f, 640.0f, 18.0f, 18.0f, stone_mid);
                AddBox(mesh, {lx, ly, 675.0f}, {34.0f, 34.0f, 42.0f}, lantern_glow);
                AddBox(mesh, {lx, ly, 725.0f}, {46.0f, 46.0f, 12.0f}, stone_trim);
            }

            // Varied multi-tier geometric cypress & canopy trees along both terraces
            for (int i = -5; i <= 5; ++i) {
                const float ty = static_cast<float>(i) * 960.0f;
                const float tx = sx * (ex + 980.0f + ((i & 1) ? 160.0f : -60.0f));
                const float h_var = 280.0f + static_cast<float>((std::abs(i) * 97) % 210);
                add_pillar(tx, ty, 920.0f, 1180.0f, 42.0f, 42.0f, trunk_col);
                AddBox(mesh, {tx, ty, 1180.0f + h_var * 0.45f}, {190.0f, 190.0f, h_var * 0.45f},
                       (i & 1) ? tree_mid : tree_deep);
                AddBox(mesh, {tx, ty, 1180.0f + h_var * 0.90f + 120.0f}, {130.0f, 130.0f, 140.0f},
                       (i % 3 == 0) ? tree_sun : tree_mid);
                AddBox(mesh, {tx, ty, 1180.0f + h_var * 0.90f + 310.0f}, {72.0f, 72.0f, 95.0f}, tree_sun);

                // Shrub & cream flower beds at tree bases
                AddBox(mesh, {tx - sx * 165.0f, ty + 240.0f, 975.0f}, {110.0f, 135.0f, 55.0f}, shrub_col);
                if ((i & 1) == 0) {
                    AddBox(mesh, {tx - sx * 155.0f, ty + 240.0f, 1038.0f}, {62.0f, 78.0f, 16.0f}, flower_col);
                }
            }
        }

        // End-zone sunlit conservatory pavilions + raised palm/cypress clusters behind both goals
        for (float sy : {-1.0f, 1.0f}) {
            AddBox(mesh, {0.0f, sy * (ey + 1120.0f), 280.0f}, {ex + 900.0f, 380.0f, 280.0f}, stone_light);
            AddBox(mesh, {0.0f, sy * (ey + 1120.0f), 585.0f}, {ex + 650.0f, 220.0f, 35.0f}, stone_trim);
            AddBox(mesh, {0.0f, sy * (ey + 1850.0f), 740.0f}, {ex + 1600.0f, 460.0f, 740.0f}, hill_near);
            // Reflecting pool right behind each goal pavilion
            AddBox(mesh, {0.0f, sy * (ey + 810.0f), 140.0f}, {1600.0f, 190.0f, 10.0f}, pool_col);
            for (int i = -3; i <= 3; ++i) {
                const float tx = static_cast<float>(i) * 980.0f;
                const float ty = sy * (ey + 1580.0f);
                add_pillar(tx, ty, 560.0f, 880.0f, 44.0f, 44.0f, trunk_col);
                AddBox(mesh, {tx, ty, 1090.0f}, {180.0f, 180.0f, 210.0f}, (i & 1) ? tree_sun : tree_mid);
                AddBox(mesh, {tx, ty, 1380.0f}, {100.0f, 100.0f, 130.0f}, tree_sun);
            }
        }

        // Distant sunlit mountain ridges framing the 360-degree horizon
        for (int k = 0; k < 12; ++k) {
            const float ang = static_cast<float>(k) * (6.2831853f / 12.0f);
            const float rx = std::cos(ang) * 9200.0f;
            const float ry = std::sin(ang) * 9800.0f;
            const float rh = 1900.0f + static_cast<float>((k * 431) % 1400);
            AddBox(mesh, {rx, ry, rh * 0.5f}, {1800.0f, 1200.0f, rh * 0.5f}, ridge_col);
        }

        // 5 sweeping white/gold conservatory eco-dome arches + longitudinal spine beam
        for (float y : {-4200.0f, -2100.0f, 0.0f, 2100.0f, 4200.0f}) {
            AddBox(mesh, {-ex - 150.0f, y, 1380.0f}, {82.0f, 96.0f, 1380.0f}, stone_light);
            AddBox(mesh, { ex + 150.0f, y, 1380.0f}, {82.0f, 96.0f, 1380.0f}, stone_light);
            AddBox(mesh, {0.0f, y, 2660.0f}, {ex + 240.0f, 96.0f, 88.0f}, stone_trim);
        }
        AddBox(mesh, {0.0f, 0.0f, 2740.0f}, {110.0f, ey + 200.0f, 64.0f}, stone_light);

        // Bright afternoon sun disc high above
        AddBox(mesh, {3600.0f, 4200.0f, 5200.0f}, {440.0f, 440.0f, 440.0f}, sun_col);
        break;
    }

    case ArenaTheme::DFHStadium: {
        // Nighttime Pro Floodlight Arena: dark steel grandstands, blue/orange crowd bands, 4 giant floodlight towers, jumbotrons
        const Vec3 steel_dark{0.14f, 0.16f, 0.21f};
        const Vec3 steel_mid{0.24f, 0.28f, 0.35f};
        const Vec3 blue_band{0.16f, 0.56f, 1.00f};
        const Vec3 orange_band{1.00f, 0.50f, 0.12f};
        const Vec3 flood_white{1.00f, 0.99f, 0.96f};

        // Tiered grandstands on left/right sides with glowing team ribbon bands
        for (float sx : {-1.0f, 1.0f}) {
            AddBox(mesh, {sx * (ex + 560.0f), 0.0f, 560.0f}, {380.0f, ey + 500.0f, 560.0f}, steel_dark);
            AddBox(mesh, {sx * (ex + 1150.0f), 0.0f, 1120.0f}, {380.0f, ey + 600.0f, 1120.0f}, steel_mid);
            // Glowing LED ribbon boards (Blue half vs Orange half)
            AddBox(mesh, {sx * (ex + 160.0f), -2400.0f, 1220.0f}, {40.0f, 2200.0f, 75.0f}, blue_band);
            AddBox(mesh, {sx * (ex + 160.0f),  2400.0f, 1220.0f}, {40.0f, 2200.0f, 75.0f}, orange_band);
            // Stadium roof cantilever beams
            AddBox(mesh, {sx * (ex + 700.0f), 0.0f, 2320.0f}, {780.0f, ey + 500.0f, 90.0f}, steel_dark);
        }
        // End-zone towering jumbotrons above each goal
        for (float sy : {-1.0f, 1.0f}) {
            const Vec3 team_led = (sy < 0.0f) ? blue_band : orange_band;
            AddBox(mesh, {0.0f, sy * (ey + 1320.0f), 900.0f}, {ex + 700.0f, 340.0f, 900.0f}, steel_dark);
            // Jumbotron frame + bright LED screen
            AddBox(mesh, {0.0f, sy * (ey + 980.0f), 1920.0f}, {1320.0f, 120.0f, 440.0f}, steel_mid);
            AddBox(mesh, {0.0f, sy * (ey + 850.0f), 1920.0f}, {1160.0f, 35.0f, 320.0f}, team_led);
        }
        // 4 massive corner floodlight pylons with blazing white floodlight arrays
        for (float sx : {-1.0f, 1.0f}) {
            for (float sy : {-1.0f, 1.0f}) {
                const float px = sx * (ex + 450.0f);
                const float py = sy * (ey + 450.0f);
                add_pillar(px, py, 0.0f, 3150.0f, 130.0f, 130.0f, steel_mid);
                AddBox(mesh, {px - sx * 120.0f, py - sy * 120.0f, 3180.0f}, {320.0f, 320.0f, 210.0f}, steel_dark);
                AddBox(mesh, {px - sx * 220.0f, py - sy * 220.0f, 3140.0f}, {220.0f, 220.0f, 150.0f}, flood_white);
            }
        }
        break;
    }

    case ArenaTheme::NeoTokyo: {
        // Midnight Cyberpunk Metropolis: towering neon-lit skyscrapers, hot-pink/cyan billboards, overhead cyber torii arches
        const Vec3 tower_dark{0.08f, 0.07f, 0.16f};
        const Vec3 tower_mid{0.13f, 0.10f, 0.24f};
        const Vec3 neon_cyan{0.12f, 0.96f, 1.00f};
        const Vec3 neon_pink{1.00f, 0.18f, 0.72f};
        const Vec3 neon_gold{1.00f, 0.80f, 0.16f};
        const Vec3 torii_red{0.92f, 0.14f, 0.24f};

        // Dense skyscraper skyline on both sides
        for (float sx : {-1.0f, 1.0f}) {
            for (int i = -4; i <= 4; ++i) {
                const float y = static_cast<float>(i) * 1240.0f;
                const float x = sx * (ex + 920.0f + ((i & 1) ? 420.0f : 0.0f));
                const float h = 2100.0f + static_cast<float>(((i + 7) * 521) % 1900);
                const float w = 360.0f + static_cast<float>(((i + 5) * 97) % 220);
                add_pillar(x, y, 0.0f, h, w, 440.0f, (i & 1) ? tower_dark : tower_mid);
                // Vertical + rooftop neon strips facing the arena
                const Vec3& ncol = (i % 3 == 0) ? neon_cyan : ((i % 3 == 1 || i % 3 == -2) ? neon_pink : neon_gold);
                AddBox(mesh, {x - sx * (w + 18.0f), y, h * 0.56f}, {22.0f, 300.0f, 110.0f}, ncol);
                AddBox(mesh, {x - sx * (w + 18.0f), y, h - 120.0f}, {24.0f, 380.0f, 55.0f}, ncol);
            }
        }
        // End-zone cyberpunk skyscrapers + iconic giant glowing Torii gates above each goal
        for (float sy : {-1.0f, 1.0f}) {
            // Giant Torii Gate framing the end zone
            add_pillar(-1850.0f, sy * (ey + 980.0f), 0.0f, 2550.0f, 130.0f, 130.0f, torii_red);
            add_pillar( 1850.0f, sy * (ey + 980.0f), 0.0f, 2550.0f, 130.0f, 130.0f, torii_red);
            AddBox(mesh, {0.0f, sy * (ey + 980.0f), 2550.0f}, {2450.0f, 170.0f, 140.0f}, torii_red);
            AddBox(mesh, {0.0f, sy * (ey + 980.0f), 2150.0f}, {2050.0f, 110.0f, 95.0f}, neon_pink);
            // Distant end-zone neon megatowers
            for (int k = -2; k <= 2; ++k) {
                const float tx = static_cast<float>(k) * 1650.0f;
                const float th = 2600.0f + static_cast<float>(((k + 4) * 613) % 1600);
                add_pillar(tx, sy * (ey + 2150.0f), 0.0f, th, 480.0f, 420.0f, tower_dark);
                AddBox(mesh, {tx, sy * (ey + 1700.0f), th * 0.65f}, {320.0f, 25.0f, 140.0f},
                       (k & 1) ? neon_cyan : neon_pink);
            }
        }
        // Neon overhead cyber beams
        for (float y : {-2400.0f, 0.0f, 2400.0f}) {
            AddBox(mesh, {0.0f, y, 2420.0f}, {ex + 180.0f, 65.0f, 45.0f}, neon_cyan);
        }
        break;
    }

    case ArenaTheme::UtopiaColiseum: {
        // Golden-Hour Classical Marble Coliseum: warm ivory colonnades, sandstone arches, 4 corner fire braziers, sunset sun
        const Vec3 marble_ivory{0.96f, 0.90f, 0.78f};
        const Vec3 sandstone{0.84f, 0.70f, 0.52f};
        const Vec3 terracotta{0.76f, 0.40f, 0.24f};
        const Vec3 gold_trim{0.98f, 0.78f, 0.28f};
        const Vec3 flame_col{1.00f, 0.56f, 0.14f};
        const Vec3 sunset_sun{1.00f, 0.74f, 0.34f};

        // Monumental side colonnades (pedestal + tall Roman columns + cornice entablature)
        for (float sx : {-1.0f, 1.0f}) {
            AddBox(mesh, {sx * (ex + 580.0f), 0.0f, 340.0f}, {420.0f, ey + 650.0f, 340.0f}, sandstone);
            AddBox(mesh, {sx * (ex + 580.0f), 0.0f, 1840.0f}, {440.0f, ey + 650.0f, 140.0f}, marble_ivory);
            AddBox(mesh, {sx * (ex + 580.0f), 0.0f, 2040.0f}, {480.0f, ey + 700.0f, 80.0f}, terracotta);
            for (int i = -5; i <= 5; ++i) {
                const float cy = static_cast<float>(i) * 960.0f;
                add_pillar(sx * (ex + 440.0f), cy, 680.0f, 1720.0f, 125.0f, 125.0f, marble_ivory);
                AddBox(mesh, {sx * (ex + 440.0f), cy, 1730.0f}, {175.0f, 175.0f, 55.0f}, gold_trim);
            }
        }
        // End-zone triumphal coliseum facades
        for (float sy : {-1.0f, 1.0f}) {
            AddBox(mesh, {0.0f, sy * (ey + 1350.0f), 420.0f}, {ex + 700.0f, 380.0f, 420.0f}, sandstone);
            AddBox(mesh, {0.0f, sy * (ey + 1350.0f), 1920.0f}, {ex + 700.0f, 400.0f, 160.0f}, marble_ivory);
            AddBox(mesh, {0.0f, sy * (ey + 1350.0f), 2140.0f}, {ex + 760.0f, 440.0f, 90.0f}, terracotta);
            for (int k = -3; k <= 3; ++k) {
                const float cx = static_cast<float>(k) * 1160.0f;
                add_pillar(cx, sy * (ey + 1220.0f), 840.0f, 1780.0f, 130.0f, 130.0f, marble_ivory);
            }
        }
        // 4 Corner Obelisks with glowing golden fire braziers
        for (float sx : {-1.0f, 1.0f}) {
            for (float sy : {-1.0f, 1.0f}) {
                const float px = sx * (ex + 460.0f);
                const float py = sy * (ey + 460.0f);
                add_pillar(px, py, 0.0f, 2450.0f, 190.0f, 190.0f, sandstone);
                AddBox(mesh, {px, py, 2540.0f}, {250.0f, 250.0f, 90.0f}, gold_trim);
                AddBox(mesh, {px, py, 2760.0f}, {160.0f, 160.0f, 160.0f}, flame_col);
            }
        }
        // Low golden sunset disc on the horizon
        AddBox(mesh, {6400.0f, -2600.0f, 2900.0f}, {560.0f, 560.0f, 560.0f}, sunset_sun);
        break;
    }
    }

    return mesh;
}

MeshData GenerateUnitCubeWireframe() {
    MeshData mesh;
    constexpr Vec3 kCorners[8] = {
        {-0.5f, -0.5f, -0.5f}, { 0.5f, -0.5f, -0.5f},
        { 0.5f,  0.5f, -0.5f}, {-0.5f,  0.5f, -0.5f},
        {-0.5f, -0.5f,  0.5f}, { 0.5f, -0.5f,  0.5f},
        { 0.5f,  0.5f,  0.5f}, {-0.5f,  0.5f,  0.5f}
    };
    constexpr uint32_t kEdges[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };
    mesh.vertices.reserve(24);
    mesh.indices.reserve(24);
    for (uint32_t e = 0; e < 12; ++e) {
        const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back(MeshVertex{kCorners[kEdges[e][0]], {0, 0, 1}, {1, 1, 1}, -1.0f, -1.0f});
        mesh.vertices.push_back(MeshVertex{kCorners[kEdges[e][1]], {0, 0, 1}, {1, 1, 1}, -1.0f, -1.0f});
        mesh.indices.push_back(base);
        mesh.indices.push_back(base + 1);
    }
    return mesh;
}

} // namespace rl::mesh_gen
