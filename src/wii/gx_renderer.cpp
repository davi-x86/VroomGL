#include "wii/gx_renderer.hpp"

#include <ogc/lwp_watchdog.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>

namespace rl::wii {

namespace {

constexpr u32 kFifoSize = 256u * 1024u;
constexpr f32 kPi = 3.1415926535f;

// Compact 5x7 uppercase/digit/symbol bitmap font (each byte = 5-bit row, MSB on left)
struct Glyph5x7 {
    char ch;
    u8 rows[7];
};

constexpr Glyph5x7 kFont5x7[] = {
    {'0', {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}},
    {'1', {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}},
    {'2', {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F}},
    {'3', {0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E}},
    {'4', {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}},
    {'5', {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}},
    {'6', {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}},
    {'7', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}},
    {'8', {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}},
    {'9', {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}},
    {'A', {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}},
    {'B', {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}},
    {'C', {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E}},
    {'D', {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C}},
    {'E', {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}},
    {'F', {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}},
    {'G', {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F}},
    {'H', {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}},
    {'I', {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}},
    {'J', {0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C}},
    {'K', {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11}},
    {'L', {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}},
    {'M', {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}},
    {'N', {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11}},
    {'O', {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}},
    {'P', {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10}},
    {'Q', {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D}},
    {'R', {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11}},
    {'S', {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}},
    {'T', {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}},
    {'U', {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}},
    {'V', {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04}},
    {'W', {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11}},
    {'X', {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11}},
    {'Y', {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04}},
    {'Z', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F}},
    {':', {0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00}},
    {'!', {0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04}},
    {'-', {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00}},
    {'+', {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00}},
    {'/', {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10}},
    {'|', {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}},
    {'.', {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C}},
};

const u8* LookupGlyph(char c) noexcept {
    const char uc = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    for (const auto& g : kFont5x7) {
        if (g.ch == uc) {
            return g.rows;
        }
    }
    return nullptr;
}

inline void Mat4ToGxMtx(const Mat4& src, Mtx dst) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            dst[r][c] = src.m[c * 4 + r];
        }
    }
}

inline u8 FloatToU8(float v) noexcept {
    return static_cast<u8>(std::clamp(v * 255.0f, 0.0f, 255.0f));
}

} // namespace

void GxDisplayListMesh::Destroy() noexcept {
    if (list_buf != nullptr) {
        std::free(list_buf);
        list_buf = nullptr;
    }
    list_size = 0;
}

bool GxRenderer::Initialize() noexcept {
    VIDEO_Init();
    rmode_ = VIDEO_GetPreferredMode(nullptr);
    if (!rmode_) {
        return false;
    }

    xfb_[0] = MEM_K0_TO_K1(SYS_AllocateFramebuffer(rmode_));
    xfb_[1] = MEM_K0_TO_K1(SYS_AllocateFramebuffer(rmode_));
    if (!xfb_[0] || !xfb_[1]) {
        return false;
    }

    VIDEO_ClearFrameBuffer(rmode_, xfb_[0], COLOR_BLACK);
    VIDEO_ClearFrameBuffer(rmode_, xfb_[1], COLOR_BLACK);

    VIDEO_Configure(rmode_);
    VIDEO_SetNextFramebuffer(xfb_[fb_idx_]);
    VIDEO_SetBlack(FALSE);
    VIDEO_Flush();
    VIDEO_WaitVSync();
    if (rmode_->viTVMode & VI_NON_INTERLACE) {
        VIDEO_WaitVSync();
    }

    gp_fifo_ = memalign(32, kFifoSize);
    if (!gp_fifo_) {
        return false;
    }
    std::memset(gp_fifo_, 0, kFifoSize);
    GX_Init(gp_fifo_, kFifoSize);

    const GXColor bg{22, 54, 108, 255};
    GX_SetCopyClear(bg, GX_MAX_Z24);

    GX_SetViewport(0, 0, rmode_->fbWidth, rmode_->efbHeight, 0, 1);
    const f32 yscale = GX_GetYScaleFactor(rmode_->efbHeight, rmode_->xfbHeight);
    const u32 xfb_h = GX_SetDispCopyYScale(yscale);
    GX_SetScissor(0, 0, rmode_->fbWidth, rmode_->efbHeight);
    GX_SetDispCopySrc(0, 0, rmode_->fbWidth, rmode_->efbHeight);
    GX_SetDispCopyDst(rmode_->fbWidth, xfb_h);
    GX_SetCopyFilter(rmode_->aa, rmode_->sample_pattern, GX_TRUE, rmode_->vfilter);
    GX_SetFieldMode(rmode_->field_rendering,
                    ((rmode_->viHeight == 2 * rmode_->xfbHeight) ? GX_ENABLE : GX_DISABLE));

    if (rmode_->aa) {
        GX_SetPixelFmt(GX_PF_RGB565_Z16, GX_ZC_LINEAR);
    } else {
        GX_SetPixelFmt(GX_PF_RGB8_Z24, GX_ZC_LINEAR);
    }

    GX_SetCullMode(GX_CULL_FRONT);
    GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_TRUE);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_TRUE);
    GX_CopyDisp(xfb_[fb_idx_], GX_TRUE);
    GX_SetDispCopyGamma(GX_GM_1_0);

    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_NRM, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_POS, GX_POS_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_NRM, GX_NRM_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);

    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_POS, GX_POS_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);

    GX_SetNumChans(1);
    GX_SetNumTexGens(0);
    GX_SetNumTevStages(1);
    GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
    GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
    GX_InvVtxCache();

    const MeshData octane = mesh_gen::GenerateOctaneCar();
    bool ok = true;
    ok = ok && CompileDisplayList(mesh_gen::GenerateArenaFloor(), arena_floor_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateArenaWalls(), arena_walls_dl_, {0.82f, 0.90f, 0.98f}, 255);
    ok = ok && CompileDisplayList(octane, car_blue_dl_, {0.14f, 0.56f, 1.0f}, 255);
    ok = ok && CompileDisplayList(octane, car_orange_dl_, {1.0f, 0.44f, 0.10f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateWheel(15.5f, 12.0f, 8), wheel_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateBall(cfg::BALL_RADIUS, 2), ball_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateBoostPadBase(8), pad_active_dl_, {1.0f, 0.78f, 0.18f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateBoostPadBase(8), pad_cooldown_dl_, {0.22f, 0.25f, 0.30f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateFlatRing(0.0f, 1.0f, 12), shadow_disc_dl_, {0.03f, 0.05f, 0.08f}, 140);
    ok = ok && CompileDisplayList(mesh_gen::GenerateFlatRing(0.84f, 1.0f, 18), ball_ring_dl_, {0.42f, 0.92f, 1.0f}, 220);

    return ok;
}

void GxRenderer::Shutdown() noexcept {
    ClearParticles();
    arena_floor_dl_.Destroy();
    arena_walls_dl_.Destroy();
    car_blue_dl_.Destroy();
    car_orange_dl_.Destroy();
    wheel_dl_.Destroy();
    ball_dl_.Destroy();
    pad_active_dl_.Destroy();
    pad_cooldown_dl_.Destroy();
    shadow_disc_dl_.Destroy();
    ball_ring_dl_.Destroy();
    if (gp_fifo_) {
        std::free(gp_fifo_);
        gp_fifo_ = nullptr;
    }
}

bool GxRenderer::CompileDisplayList(const MeshData& mesh, GxDisplayListMesh& out,
                                    const Vec3& tint, u8 alpha) noexcept {
    out.Destroy();
    if (mesh.indices.empty() || mesh.vertices.empty()) {
        return false;
    }

    const u32 num_idx = static_cast<u32>(mesh.indices.size());
    constexpr u32 kMaxChunkVerts = 30000u;
    const u32 num_chunks = (num_idx + kMaxChunkVerts - 1u) / kMaxChunkVerts;
    const u32 raw_cap = num_idx * 28u + num_chunks * 16u + 4096u;
    const u32 aligned_cap = (raw_cap + 31u) & ~31u;
    void* buf = memalign(32, aligned_cap);
    if (!buf) {
        return false;
    }
    std::memset(buf, 0, aligned_cap);
    DCInvalidateRange(buf, aligned_cap);

    GX_BeginDispList(buf, aligned_cap);
    u32 offset = 0;
    while (offset < num_idx) {
        u32 chunk = std::min(kMaxChunkVerts, num_idx - offset);
        chunk -= (chunk % 3u);
        if (chunk == 0) {
            break;
        }
        GX_Begin(GX_TRIANGLES, GX_VTXFMT0, static_cast<u16>(chunk));
        for (u32 i = 0; i < chunk; ++i) {
            const MeshVertex& v = mesh.vertices[mesh.indices[offset + i]];
            GX_Position3f32(v.pos.x, v.pos.y, v.pos.z);
            GX_Normal3f32(v.normal.x, v.normal.y, v.normal.z);
            GX_Color4u8(FloatToU8(v.color.x * tint.x),
                        FloatToU8(v.color.y * tint.y),
                        FloatToU8(v.color.z * tint.z),
                        alpha);
        }
        GX_End();
        offset += chunk;
    }
    const u32 actual_size = GX_EndDispList();
    if (actual_size == 0) {
        std::free(buf);
        return false;
    }
    DCFlushRange(buf, actual_size);
    out.list_buf = buf;
    out.list_size = actual_size;
    return true;
}

void GxRenderer::SetupLighting(const Mtx view_mtx) noexcept {
    GXLightObj l0;
    guVector ldir0{0.32f, 0.24f, 0.92f};
    guVecNormalize(&ldir0);
    guVector vdir0{};
    guVecMultiplySR(const_cast<f32(*)[4]>(view_mtx), &ldir0, &vdir0);
    GX_InitLightPos(&l0, vdir0.x * 50000.0f, vdir0.y * 50000.0f, vdir0.z * 50000.0f);
    GX_InitLightColor(&l0, GXColor{235, 240, 248, 255});
    GX_InitLightSpot(&l0, 0.0f, GX_SP_OFF);
    GX_InitLightDistAttn(&l0, 0.0f, 1.0f, GX_DA_OFF);
    GX_LoadLightObj(&l0, GX_LIGHT0);

    GXLightObj l1;
    guVector ldir1{-0.55f, -0.40f, 0.45f};
    guVecNormalize(&ldir1);
    guVector vdir1{};
    guVecMultiplySR(const_cast<f32(*)[4]>(view_mtx), &ldir1, &vdir1);
    GX_InitLightPos(&l1, vdir1.x * 50000.0f, vdir1.y * 50000.0f, vdir1.z * 50000.0f);
    GX_InitLightColor(&l1, GXColor{75, 95, 130, 255});
    GX_InitLightSpot(&l1, 0.0f, GX_SP_OFF);
    GX_InitLightDistAttn(&l1, 0.0f, 1.0f, GX_DA_OFF);
    GX_LoadLightObj(&l1, GX_LIGHT1);

    GX_SetChanAmbColor(GX_COLOR0A0, GXColor{115, 124, 142, 255});
    GX_SetChanMatColor(GX_COLOR0A0, GXColor{255, 255, 255, 255});
    GX_SetChanCtrl(GX_COLOR0, GX_ENABLE, GX_SRC_REG, GX_SRC_VTX,
                   GX_LIGHT0 | GX_LIGHT1, GX_DF_CLAMP, GX_AF_NONE);
    GX_SetChanCtrl(GX_ALPHA0, GX_DISABLE, GX_SRC_REG, GX_SRC_VTX,
                   0, GX_DF_NONE, GX_AF_NONE);
}

void GxRenderer::DrawMesh(const GxDisplayListMesh& dl, const Mtx model_view, const Mtx normal_mtx) noexcept {
    if (!dl.list_buf || dl.list_size == 0) {
        return;
    }
    GX_LoadPosMtxImm(const_cast<f32(*)[4]>(model_view), GX_PNMTX0);
    GX_LoadNrmMtxImm(const_cast<f32(*)[4]>(normal_mtx), GX_PNMTX0);
    GX_CallDispList(dl.list_buf, dl.list_size);
}

void GxRenderer::DrawFlatQuad2D(float x, float y, float w, float h, u8 r, u8 g, u8 b, u8 a) noexcept {
    GX_Begin(GX_QUADS, GX_VTXFMT1, 4);
    GX_Position3f32(x,     y,     0.0f); GX_Color4u8(r, g, b, a);
    GX_Position3f32(x + w, y,     0.0f); GX_Color4u8(r, g, b, a);
    GX_Position3f32(x + w, y + h, 0.0f); GX_Color4u8(r, g, b, a);
    GX_Position3f32(x,     y + h, 0.0f); GX_Color4u8(r, g, b, a);
    GX_End();
}

void GxRenderer::DrawText2D(float x, float y, float scale, const char* text, u8 r, u8 g, u8 b, u8 a) noexcept {
    if (!text) return;
    // Count lit pixels so the entire string renders in ONE batched GX_Begin(GX_QUADS) draw call!
    u32 total_quads = 0;
    for (const char* p = text; *p; ++p) {
        if (const u8* rows = LookupGlyph(*p)) {
            for (int ry = 0; ry < 7; ++ry) {
                const u8 bits = rows[ry];
                for (int rx = 0; rx < 5; ++rx) {
                    if (bits & (0x10u >> rx)) {
                        ++total_quads;
                    }
                }
            }
        }
    }
    if (total_quads == 0) return;

    GX_Begin(GX_QUADS, GX_VTXFMT1, static_cast<u16>(total_quads * 4u));
    float cx = x;
    for (const char* p = text; *p; ++p) {
        if (*p == ' ') {
            cx += 6.0f * scale;
            continue;
        }
        if (const u8* rows = LookupGlyph(*p)) {
            for (int ry = 0; ry < 7; ++ry) {
                const u8 bits = rows[ry];
                const float py = y + ry * scale;
                for (int rx = 0; rx < 5; ++rx) {
                    if (bits & (0x10u >> rx)) {
                        const float px = cx + rx * scale;
                        GX_Position3f32(px,         py,         0.0f); GX_Color4u8(r, g, b, a);
                        GX_Position3f32(px + scale, py,         0.0f); GX_Color4u8(r, g, b, a);
                        GX_Position3f32(px + scale, py + scale, 0.0f); GX_Color4u8(r, g, b, a);
                        GX_Position3f32(px,         py + scale, 0.0f); GX_Color4u8(r, g, b, a);
                    }
                }
            }
        }
        cx += 6.0f * scale;
    }
    GX_End();
}

void GxRenderer::DrawTextCentered2D(float cx, float y, float scale, const char* text, u8 r, u8 g, u8 b, u8 a) noexcept {
    if (!text) return;
    const size_t len = std::strlen(text);
    const float w = (len > 0) ? (static_cast<float>(len) * 6.0f - 1.0f) * scale : 0.0f;
    DrawText2D(cx - w * 0.5f, y, scale, text, r, g, b, a);
}

void GxRenderer::ClearParticles() noexcept {
    for (auto& p : particles_) {
        p.active = false;
    }
    particle_cursor_ = 0;
}

float GxRenderer::NextRand01() noexcept {
    particle_rng_ ^= particle_rng_ << 13;
    particle_rng_ ^= particle_rng_ >> 17;
    particle_rng_ ^= particle_rng_ << 5;
    return static_cast<float>(particle_rng_ & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

void GxRenderer::SpawnParticle(const Vec3& pos, const Vec3& vel, float size, float life, u8 r, u8 g, u8 b) noexcept {
    GxParticle& p = particles_[particle_cursor_ % particles_.size()];
    ++particle_cursor_;
    p.pos = pos;
    p.vel = vel;
    p.size = size;
    p.life = life;
    p.max_life = std::max(0.05f, life);
    p.r = r;
    p.g = g;
    p.b = b;
    p.active = true;
}

void GxRenderer::EmitStepEvents(const PhysicsSnapshot& snap, const StepEvents& ev) noexcept {
    // Ball hit sparks
    if (ev.num_ball_touches > 0) {
        const int burst = std::clamp(static_cast<int>(ev.ball_touches[0].impulse_mag / 900.0f), 8, 18);
        for (int k = 0; k < burst; ++k) {
            Vec3 d{NextRand01() * 2.0f - 1.0f, NextRand01() * 2.0f - 1.0f, NextRand01() * 1.4f};
            d = d.NormalizedSafe(Vec3::UnitZ());
            const bool hot = (k % 3 == 0);
            SpawnParticle(snap.ball.pos, d * (450.0f + NextRand01() * 750.0f),
                          18.0f + NextRand01() * 10.0f, 0.28f + NextRand01() * 0.18f,
                          255, hot ? 245 : 165, hot ? 200 : 45);
        }
    }

    // Demo explosion
    for (uint8_t i = 0; i < ev.num_demos; ++i) {
        const uint8_t vid = ev.demos[i].victim_id;
        const Vec3 origin = (vid < snap.num_cars) ? snap.cars[vid].pos : snap.ball.pos;
        for (int k = 0; k < 28; ++k) {
            Vec3 d{NextRand01() * 2.0f - 1.0f, NextRand01() * 2.0f - 1.0f, NextRand01() * 1.5f};
            d = d.NormalizedSafe(Vec3::UnitZ());
            SpawnParticle(origin, d * (500.0f + NextRand01() * 1200.0f),
                          32.0f + NextRand01() * 20.0f, 0.48f + NextRand01() * 0.30f,
                          255, (k % 2 == 0) ? 120 : 220, 35);
        }
    }

    // Goal explosion
    if (ev.goal_scored) {
        const bool blue = (ev.scoring_team == Team::Blue);
        for (int k = 0; k < 72; ++k) {
            Vec3 d{NextRand01() * 2.0f - 1.0f, NextRand01() * 2.0f - 1.0f, NextRand01() * 1.6f - 0.2f};
            d = d.NormalizedSafe(Vec3::UnitZ());
            const bool bright = (k % 3 == 0);
            const u8 pr = bright ? 255 : (blue ? 50 : 255);
            const u8 pg = bright ? 245 : (blue ? 190 : 125);
            const u8 pb = bright ? 220 : (blue ? 255 : 35);
            SpawnParticle(snap.ball.pos, d * (700.0f + NextRand01() * 1900.0f),
                          38.0f + NextRand01() * 34.0f, 0.65f + NextRand01() * 0.55f,
                          pr, pg, pb);
        }
    }
}

void GxRenderer::EmitCarEffects(const PhysicsSnapshot& snap, float dt) noexcept {
    (void)dt;
    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        const CarState& car = snap.cars[i];
        if (car.is_demolished) {
            continue;
        }
        if (car.is_boosting) {
            const Mat3 basis = car.orient.ToMat3();
            const Vec3 back = -basis.Forward();
            const Vec3 up = basis.Up();
            const Vec3 nozzle = car.pos + back * 54.0f + up * 12.0f;
            for (int k = 0; k < 2; ++k) {
                Vec3 jitter{(NextRand01() - 0.5f) * 140.0f, (NextRand01() - 0.5f) * 140.0f, (NextRand01() - 0.5f) * 90.0f};
                SpawnParticle(nozzle, back * (480.0f + NextRand01() * 260.0f) + jitter,
                              18.0f + NextRand01() * 12.0f, 0.16f + NextRand01() * 0.10f,
                              255, (k == 0) ? 165 : 225, (k == 0) ? 35 : 95);
            }
        } else if (car.is_supersonic && NextRand01() < 0.45f) {
            const Mat3 basis = car.orient.ToMat3();
            const Vec3 back = -basis.Forward();
            const bool blue = (car.team == Team::Blue);
            SpawnParticle(car.pos + back * 46.0f + Vec3{0.0f, 0.0f, 10.0f}, back * 180.0f,
                          14.0f, 0.18f, blue ? 75 : 255, blue ? 210 : 155, blue ? 255 : 45);
        }
    }
}

void GxRenderer::UpdateParticles(float dt) noexcept {
    for (auto& p : particles_) {
        if (!p.active) continue;
        p.life -= dt;
        if (p.life <= 0.0f) {
            p.active = false;
            continue;
        }
        p.pos += p.vel * dt;
        p.vel *= std::max(0.0f, 1.0f - 1.8f * dt);
    }
}

void GxRenderer::RenderParticles(const Camera& cam, const Mtx view) noexcept {
    u32 active_n = 0;
    for (const auto& p : particles_) {
        if (p.active) ++active_n;
    }
    if (active_n == 0) return;

    const Vec3 fwd = (cam.Target() - cam.Position()).Normalized();
    const Vec3 right = fwd.Cross(cam.Up()).Normalized();
    const Vec3 up = right.Cross(fwd).Normalized();

    GX_LoadPosMtxImm(const_cast<f32(*)[4]>(view), GX_PNMTX0);
    GX_SetCurrentMtx(GX_PNMTX0);
    GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_FALSE);
    GX_SetCullMode(GX_CULL_NONE);
    GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_ONE, GX_LO_CLEAR);
    GX_SetChanCtrl(GX_COLOR0A0, GX_DISABLE, GX_SRC_VTX, GX_SRC_VTX, 0, GX_DF_NONE, GX_AF_NONE);

    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);

    GX_Begin(GX_QUADS, GX_VTXFMT1, static_cast<u16>(active_n * 4u));
    for (const auto& p : particles_) {
        if (!p.active) continue;
        const float frac = std::clamp(p.life / p.max_life, 0.0f, 1.0f);
        const float hs = p.size * (0.45f + 0.55f * frac);
        const u8 a = static_cast<u8>(std::clamp(frac * 235.0f, 0.0f, 255.0f));
        const Vec3 rx = right * hs;
        const Vec3 uy = up * hs;
        const Vec3 v0 = p.pos - rx - uy;
        const Vec3 v1 = p.pos + rx - uy;
        const Vec3 v2 = p.pos + rx + uy;
        const Vec3 v3 = p.pos - rx + uy;
        GX_Position3f32(v0.x, v0.y, v0.z); GX_Color4u8(p.r, p.g, p.b, a);
        GX_Position3f32(v1.x, v1.y, v1.z); GX_Color4u8(p.r, p.g, p.b, a);
        GX_Position3f32(v2.x, v2.y, v2.z); GX_Color4u8(p.r, p.g, p.b, a);
        GX_Position3f32(v3.x, v3.y, v3.z); GX_Color4u8(p.r, p.g, p.b, a);
    }
    GX_End();
}

void GxRenderer::DrawHud(const PhysicsSnapshot& snap, const MatchState& match,
                         uint8_t human_car_id, bool ball_cam, const char* mode_label) noexcept {
    const f32 w = static_cast<f32>(ScreenWidth());
    const f32 h = static_cast<f32>(ScreenHeight());

    Mtx44 ortho{};
    guOrtho(ortho, 0.0f, h, 0.0f, w, 0.0f, 10.0f);
    GX_LoadProjectionMtx(ortho, GX_ORTHOGRAPHIC);

    Mtx id{};
    guMtxIdentity(id);
    GX_LoadPosMtxImm(id, GX_PNMTX0);
    GX_SetCurrentMtx(GX_PNMTX0);

    GX_SetZMode(GX_FALSE, GX_ALWAYS, GX_FALSE);
    GX_SetCullMode(GX_CULL_NONE);
    GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);
    GX_SetChanCtrl(GX_COLOR0A0, GX_DISABLE, GX_SRC_VTX, GX_SRC_VTX, 0, GX_DF_NONE, GX_AF_NONE);

    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);

    // 1. Top Scoreboard & Clock
    const f32 sb_w = 240.0f;
    const f32 sb_h = 34.0f;
    const f32 sb_x = (w - sb_w) * 0.5f;
    const f32 sb_y = 14.0f;
    DrawFlatQuad2D(sb_x, sb_y, sb_w, sb_h, 10, 16, 28, 215);
    DrawFlatQuad2D(sb_x, sb_y, 68.0f, sb_h, 24, 102, 224, 220);
    DrawFlatQuad2D(sb_x + sb_w - 68.0f, sb_y, 68.0f, sb_h, 232, 102, 24, 220);

    char buf[64]{};
    std::snprintf(buf, sizeof(buf), "%d", match.blue_score);
    DrawTextCentered2D(sb_x + 34.0f, sb_y + 8.0f, 2.5f, buf, 255, 255, 255);
    std::snprintf(buf, sizeof(buf), "%d", match.orange_score);
    DrawTextCentered2D(sb_x + sb_w - 34.0f, sb_y + 8.0f, 2.5f, buf, 255, 255, 255);

    if (match.mode == GameMode::FreePlay) {
        DrawTextCentered2D(w * 0.5f, sb_y + 10.0f, 2.0f, "FREE", 120, 240, 190);
    } else {
        const int sec_tot = std::max(0, static_cast<int>(std::ceil(match.time_remaining)));
        const int mm = sec_tot / 60;
        const int ss = sec_tot % 60;
        if (match.is_overtime) {
            std::snprintf(buf, sizeof(buf), "+%d:%02d", mm, ss);
            DrawTextCentered2D(w * 0.5f, sb_y + 10.0f, 2.1f, buf, 255, 215, 70);
        } else {
            std::snprintf(buf, sizeof(buf), "%d:%02d", mm, ss);
            DrawTextCentered2D(w * 0.5f, sb_y + 10.0f, 2.1f, buf, 240, 245, 255);
        }
    }

    // 2. Top-left Mode & Controls Badge + Top-right live FPS readout
    if (mode_label && mode_label[0] != '\0') {
        DrawFlatQuad2D(18.0f, 14.0f, 178.0f, 34.0f, 10, 16, 28, 195);
        DrawText2D(24.0f, 19.0f, 1.5f, mode_label, 120, 225, 255);
        DrawText2D(24.0f, 33.0f, 1.2f, "DPAD: MODE/BOT", 190, 205, 225);
    }
    {
        static u64 prev_ticks = 0;
        static float smooth_fps = 60.0f;
        const u64 now_ticks = gettime();
        if (prev_ticks != 0 && now_ticks > prev_ticks) {
            const float frame_ms = static_cast<float>(ticks_to_microsecs(now_ticks - prev_ticks)) * 0.001f;
            if (frame_ms > 0.5f && frame_ms < 500.0f) {
                smooth_fps = smooth_fps * 0.88f + (1000.0f / frame_ms) * 0.12f;
            }
        }
        prev_ticks = now_ticks;
        std::snprintf(buf, sizeof(buf), "%d FPS  SIM %.1fMS",
                      static_cast<int>(std::round(smooth_fps)), last_sim_ms_);
        DrawFlatQuad2D(w - 178.0f, 14.0f, 160.0f, 22.0f, 10, 16, 28, 195);
        DrawTextCentered2D(w - 98.0f, 19.0f, 1.45f, buf,
                           (smooth_fps >= 54.0f) ? 90 : 255,
                           (smooth_fps >= 54.0f) ? 245 : 190,
                           (smooth_fps >= 54.0f) ? 130 : 75);
    }

    // 3. Center Phase Banners (Countdown / Goal / Replay / MatchOver)
    if (match.phase == MatchPhase::KickoffCountdown || match.phase == MatchPhase::OvertimeCountdown) {
        const int sec = std::clamp(static_cast<int>(std::ceil(match.phase_timer)), 1, 3);
        std::snprintf(buf, sizeof(buf), "%d", sec);
        DrawTextCentered2D(w * 0.5f, h * 0.36f, 6.0f, buf, 255, 230, 80);
    } else if (match.phase == MatchPhase::GoalScored) {
        const bool blue = (match.last_scoring_team == static_cast<uint8_t>(Team::Blue));
        DrawFlatQuad2D(w * 0.5f - 170.0f, h * 0.30f, 340.0f, 44.0f, 8, 14, 24, 220);
        DrawTextCentered2D(w * 0.5f, h * 0.30f + 10.0f, 3.2f,
                           blue ? "BLUE SCORED!" : "ORANGE SCORED!",
                           blue ? 70 : 255, blue ? 185 : 145, blue ? 255 : 40);
    } else if (match.phase == MatchPhase::ReplayPlayback) {
        DrawFlatQuad2D(w * 0.5f - 120.0f, h - 54.0f, 240.0f, 30.0f, 10, 16, 28, 210);
        DrawTextCentered2D(w * 0.5f, h - 46.0f, 2.0f, "REPLAY  A: SKIP", 255, 95, 95);
    } else if (match.phase == MatchPhase::MatchOver) {
        const bool blue_won = (match.blue_score >= match.orange_score);
        DrawFlatQuad2D(w * 0.5f - 180.0f, h * 0.32f, 360.0f, 64.0f, 8, 14, 24, 230);
        DrawTextCentered2D(w * 0.5f, h * 0.32f + 10.0f, 3.2f,
                           blue_won ? "BLUE WINS!" : "ORANGE WINS!",
                           blue_won ? 70 : 255, blue_won ? 185 : 145, blue_won ? 255 : 40);
        DrawTextCentered2D(w * 0.5f, h * 0.32f + 42.0f, 1.8f, "START/PLUS: REMATCH", 230, 240, 255);
    }

    // 4. Local Car Boost Bar + Ball Cam Badge
    if (match.phase != MatchPhase::ReplayPlayback && human_car_id < snap.num_cars) {
        const CarState& car = snap.cars[human_car_id];
        const f32 bw = 164.0f;
        const f32 bh = 20.0f;
        const f32 bx = w - bw - 24.0f;
        const f32 by = h - bh - 22.0f;
        DrawFlatQuad2D(bx - 4.0f, by - 22.0f, bw + 8.0f, bh + 26.0f, 10, 18, 32, 210);
        const f32 frac = std::clamp(car.boost / cfg::CAR_BOOST_MAX, 0.0f, 1.0f);
        DrawFlatQuad2D(bx, by, bw * frac, bh, 255, car.is_supersonic ? 215 : 148, car.is_supersonic ? 75 : 36, 245);
        std::snprintf(buf, sizeof(buf), "BOOST %d", static_cast<int>(std::round(car.boost)));
        DrawText2D(bx + 2.0f, by - 17.0f, 1.8f, buf, 255, 225, 130);

        const f32 cx = 24.0f;
        const f32 cy = h - 44.0f;
        DrawFlatQuad2D(cx, cy, 114.0f, 22.0f, 10, 18, 32, 215);
        DrawTextCentered2D(cx + 57.0f, cy + 5.0f, 1.7f,
                           ball_cam ? "BALL CAM" : "CAR CAM",
                           ball_cam ? 65 : 210, ball_cam ? 220 : 215, 255);
    }

    // Restore 3D vertex descriptor
    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_NRM, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
}

void GxRenderer::RenderFrame(const PhysicsSnapshot& snap,
                             const MatchState& match,
                             const Camera& cam,
                             const std::array<BoostPadState, cfg::NUM_BOOST_PADS>& pads,
                             uint8_t human_car_id,
                             const char* mode_label,
                             float time_sec) noexcept {
    if (!rmode_) {
        return;
    }

    const float dt = (last_time_ > 0.0f) ? std::clamp(time_sec - last_time_, 0.0f, 0.05f) : (1.0f / 60.0f);
    last_time_ = time_sec;

    const f32 aspect = (CONF_GetAspectRatio() == CONF_ASPECT_16_9) ? (16.0f / 9.0f) : (4.0f / 3.0f);
    const f32 fov_x_rad = cam.EffectiveFovDegrees() * (kPi / 180.0f);
    const f32 fov_y_deg = (2.0f * std::atan(std::tan(fov_x_rad * 0.5f) / aspect)) * (180.0f / kPi);

    Mtx44 proj{};
    guPerspective(proj, fov_y_deg, aspect, 25.0f, 25000.0f);
    GX_LoadProjectionMtx(proj, GX_PERSPECTIVE);

    Mtx view{};
    guVector eye{cam.Position().x, cam.Position().y, cam.Position().z};
    guVector up{cam.Up().x, cam.Up().y, cam.Up().z};
    guVector tgt{cam.Target().x, cam.Target().y, cam.Target().z};
    guLookAt(view, &eye, &up, &tgt);

    GX_SetViewport(0, 0, rmode_->fbWidth, rmode_->efbHeight, 0, 1);
    GX_SetScissor(0, 0, rmode_->fbWidth, rmode_->efbHeight);
    GX_SetNumChans(1);
    GX_SetNumTexGens(0);
    GX_SetNumTevStages(1);
    GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
    GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);

    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_NRM, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);

    GX_SetCurrentMtx(GX_PNMTX0);
    GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_TRUE);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_TRUE);
    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);

    SetupLighting(view);

    // 1. Arena Floor (rigid view matrix is already orthonormal -> no guMtxInvXpose needed!)
    GX_SetCullMode(GX_CULL_NONE);
    DrawMesh(arena_floor_dl_, view, view);

    // 2. Opaque 3D Objects (CCW front -> GX_CULL_FRONT in Wii GX)
    GX_SetCullMode(GX_CULL_FRONT);

    // 2a0. Arena Walls (opaque + culled from outside = zero alpha overdraw when looking up!)
    DrawMesh(arena_walls_dl_, view, view);

    // 2a. Boost Pads (frustum back-plane culled + single normal matrix upload!)
    const Vec3 cam_pos = cam.Position();
    const Vec3 cam_fwd = (cam.Target() - cam_pos).Normalized();
    GX_LoadNrmMtxImm(view, GX_PNMTX0);
    for (const auto& pad : pads) {
        if ((pad.pos - cam_pos).Dot(cam_fwd) < -120.0f) {
            continue;
        }
        const float r = pad.is_large ? 76.0f : 48.0f;
        const Mat4 m4 = Mat4::FromTranslationScale({pad.pos.x, pad.pos.y, 1.5f}, {r, r, 1.0f});
        Mtx model{}, mv{};
        Mat4ToGxMtx(m4, model);
        guMtxConcat(view, model, mv);
        const GxDisplayListMesh& dl = pad.is_active ? pad_active_dl_ : pad_cooldown_dl_;
        if (dl.list_buf && dl.list_size > 0) {
            GX_LoadPosMtxImm(mv, GX_PNMTX0);
            GX_CallDispList(dl.list_buf, dl.list_size);
        }
    }

    // 2b. Ball (orthonormal rigid transform -> mv is its own normal matrix!)
    const bool hide_ball =
        (match.phase == MatchPhase::GoalScored) ||
        (match.phase == MatchPhase::ReplayPlayback && snap.ball.is_exploded);
    if (!hide_ball) {
        const Mat4 bm4 = Mat4::FromTransform(snap.ball.pos, snap.ball.orient);
        Mtx bmodel{}, bmv{};
        Mat4ToGxMtx(bm4, bmodel);
        guMtxConcat(view, bmodel, bmv);
        DrawMesh(ball_dl_, bmv, bmv);
    }

    // 2c. Cars (Blue vs Orange) + Distance-LOD 4 Wheels (culled behind camera!)
    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        const CarState& car = snap.cars[i];
        if (car.is_demolished) {
            continue;
        }
        const Vec3 to_car = car.pos - cam_pos;
        if (to_car.Dot(cam_fwd) < -180.0f) {
            continue;
        }

        const GxDisplayListMesh& body_dl =
            (car.team == Team::Blue) ? car_blue_dl_ : car_orange_dl_;
        {
            const Mat4 cm4 = Mat4::FromTransform(car.pos, car.orient);
            Mtx cmodel{}, cmv{};
            Mat4ToGxMtx(cm4, cmodel);
            guMtxConcat(view, cmodel, cmv);
            DrawMesh(body_dl, cmv, cmv);
        }

        // Distance LOD: skip 4 wheel draw calls for cars > 3600 uu away in 3v3
        if (to_car.LengthSq() > 3600.0f * 3600.0f) {
            continue;
        }

        const Mat3 basis = car.orient.ToMat3();
        const float fwd_speed = car.vel.Dot(basis.Forward());
        wheel_spin_[i] += (fwd_speed / 15.5f) * dt;
        const Quat spin_q = Quat::FromAxisAngle(Vec3::UnitY(), wheel_spin_[i]);
        constexpr Vec3 kWheelOffsets[4] = {
            { 39.5f,  29.5f, -3.5f},
            { 39.5f, -29.5f, -3.5f},
            {-34.5f,  31.5f, -3.5f},
            {-34.5f, -31.5f, -3.5f}
        };
        for (int w = 0; w < 4; ++w) {
            const float side_sign = (w % 2 == 0) ? 1.0f : -1.0f;
            const Quat flip_q = (side_sign < 0.0f)
                                    ? Quat::FromAxisAngle(Vec3::UnitZ(), kPi)
                                    : Quat::Identity();
            const Mat4 wm4 = Mat4::FromTransform(car.pos + car.orient.RotateVec(kWheelOffsets[w]),
                                                 car.orient * spin_q * flip_q);
            Mtx wmodel{}, wmv{};
            Mat4ToGxMtx(wm4, wmodel);
            guMtxConcat(view, wmodel, wmv);
            DrawMesh(wheel_dl_, wmv, wmv);
        }
    }

    // 3. Translucent Overlays (Shadows, Ball Ring)
    GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_FALSE);
    GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);

    GX_SetCullMode(GX_CULL_NONE);
    GX_LoadNrmMtxImm(view, GX_PNMTX0);
    if (!hide_ball) {
        const float h_frac = std::clamp(snap.ball.pos.z / 1600.0f, 0.0f, 1.0f);
        const float ring_s = cfg::BALL_RADIUS * (1.05f + 0.25f * h_frac);
        const Mat4 rm4 = Mat4::FromTranslationScale({snap.ball.pos.x, snap.ball.pos.y, 4.0f}, {ring_s, ring_s, 1.0f});
        Mtx rmodel{}, rmv{};
        Mat4ToGxMtx(rm4, rmodel);
        guMtxConcat(view, rmodel, rmv);
        GX_LoadPosMtxImm(rmv, GX_PNMTX0);
        GX_CallDispList(ball_ring_dl_.list_buf, ball_ring_dl_.list_size);
    }
    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        const CarState& car = snap.cars[i];
        if (car.is_demolished) {
            continue;
        }
        const Vec3 to_car = car.pos - cam_pos;
        if (to_car.Dot(cam_fwd) < -180.0f || to_car.LengthSq() > 4200.0f * 4200.0f) {
            continue;
        }
        const float h_frac = std::clamp((car.pos.z - cfg::CAR_RESTING_Z) / 1100.0f, 0.0f, 1.0f);
        const float sc = 1.0f - h_frac * 0.32f;
        const Vec3 fwd = car.orient.ToMat3().Forward();
        const float yaw = std::atan2(fwd.y, fwd.x);
        const Mat4 sm4 = Mat4::FromTransform({car.pos.x, car.pos.y, 3.0f},
                                             Quat::FromAxisAngle(Vec3::UnitZ(), yaw),
                                             {70.0f * sc, 48.0f * sc, 1.0f});
        Mtx smodel{}, smv{};
        Mat4ToGxMtx(sm4, smodel);
        guMtxConcat(view, smodel, smv);
        GX_LoadPosMtxImm(smv, GX_PNMTX0);
        GX_CallDispList(shadow_disc_dl_.list_buf, shadow_disc_dl_.list_size);
    }

    // 3b. Additive 3D Billboard Particles (boost flames, ball sparks, goal/demo explosions)
    UpdateParticles(dt);
    RenderParticles(cam, view);

    // 4. 2D Orthographic GX HUD (Scoreboard, Clock, Phase Banners, Boost)
    DrawHud(snap, match, human_car_id, cam.IsBallCam(), mode_label);

    // Re-enable Z-write & color-write, copy EFB->XFB, THEN wait for GX_DrawDone before presenting!
    GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_TRUE);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_TRUE);
    GX_CopyDisp(xfb_[fb_idx_], GX_TRUE);
    GX_DrawDone();

    VIDEO_SetNextFramebuffer(xfb_[fb_idx_]);
    VIDEO_Flush();
    VIDEO_WaitVSync();
    fb_idx_ ^= 1u;
}

} // namespace rl::wii
