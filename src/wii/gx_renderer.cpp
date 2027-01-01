#include "wii/gx_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <malloc.h>

namespace rl::wii {

namespace {

constexpr u32 kFifoSize = 256u * 1024u;
constexpr f32 kPi = 3.1415926535f;

inline void Mat4ToGxMtx(const Mat4& src, Mtx dst) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            dst[r][c] = src.m[c * 4 + r];
        }
    }
}

inline void ComputeNormalMtx(const Mtx mv, Mtx nm) noexcept {
    if (!guMtxInvXpose(const_cast<f32(*)[4]>(mv), nm)) {
        guMtxIdentity(nm);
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

    // Rich stadium sky clear color + max 24-bit depth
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

    // GX uses opposite winding to OpenGL: GX_CULL_FRONT keeps CCW triangles (OpenGL GL_BACK)
    GX_SetCullMode(GX_CULL_FRONT);
    GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_TRUE);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_TRUE);
    GX_CopyDisp(xfb_[fb_idx_], GX_TRUE);
    GX_SetDispCopyGamma(GX_GM_1_0);

    // Vertex format 0: 3D Pos (f32) + Normal (f32) + Color (RGBA8)
    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_NRM, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_POS, GX_POS_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_NRM, GX_NRM_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);

    // Vertex format 1: 2D Orthographic HUD (f32 XYZ + RGBA8)
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_POS, GX_POS_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);

    GX_SetNumChans(1);
    GX_SetNumTexGens(0);
    GX_SetNumTevStages(1);
    GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
    GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
    GX_InvVtxCache();

    // Build static GX Display Lists from VroomGL's procedural MeshGen
    bool ok = true;
    ok = ok && CompileDisplayList(mesh_gen::GenerateArenaFloor(), arena_floor_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateArenaWalls(), arena_walls_dl_, {0.88f, 0.94f, 1.0f}, 145);
    ok = ok && CompileDisplayList(mesh_gen::GenerateOctaneCar(), car_body_dl_, {0.16f, 0.56f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateWheel(15.5f, 12.0f, 12), wheel_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateBall(cfg::BALL_RADIUS, 2), ball_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateBoostPadBase(14), pad_active_dl_, {1.0f, 0.78f, 0.18f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateBoostPadBase(14), pad_cooldown_dl_, {0.22f, 0.25f, 0.30f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateFlatRing(0.0f, 1.0f, 18), shadow_disc_dl_, {0.03f, 0.05f, 0.08f}, 140);
    ok = ok && CompileDisplayList(mesh_gen::GenerateFlatRing(0.84f, 1.0f, 24), ball_ring_dl_, {0.42f, 0.92f, 1.0f}, 220);

    return ok;
}

void GxRenderer::Shutdown() noexcept {
    arena_floor_dl_.Destroy();
    arena_walls_dl_.Destroy();
    car_body_dl_.Destroy();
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
    constexpr u32 kMaxChunkVerts = 30000u; // Multiple of 3, safely below u16 limit (65535)
    const u32 num_chunks = (num_idx + kMaxChunkVerts - 1u) / kMaxChunkVerts;
    // 28 bytes per vertex (3*f32 + 3*f32 + 4*u8) + generous padding for GX display list bug avoidance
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
    // Primary stadium sun directional light (above and slightly angled)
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

    // Secondary soft cool fill light from opposite side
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

void GxRenderer::DrawHud(const CarState& car, bool ball_cam) noexcept {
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

    // Boost bar (bottom-right)
    const f32 bw = 180.0f;
    const f32 bh = 20.0f;
    const f32 bx = w - bw - 28.0f;
    const f32 by = h - bh - 26.0f;
    DrawFlatQuad2D(bx - 3.0f, by - 3.0f, bw + 6.0f, bh + 6.0f, 10, 18, 32, 210);
    const f32 frac = std::clamp(car.boost / cfg::CAR_BOOST_MAX, 0.0f, 1.0f);
    const u8 br = 255;
    const u8 bg = car.is_supersonic ? 215 : 148;
    const u8 bb = car.is_supersonic ? 75  : 36;
    DrawFlatQuad2D(bx, by, bw * frac, bh, br, bg, bb, 240);

    // Ball Cam indicator pill (bottom-left)
    const f32 cx = 28.0f;
    const f32 cy = h - 46.0f;
    DrawFlatQuad2D(cx, cy, 96.0f, 20.0f, 10, 18, 32, 210);
    if (ball_cam) {
        DrawFlatQuad2D(cx + 4.0f, cy + 4.0f, 88.0f, 12.0f, 40, 200, 255, 235);
    } else {
        DrawFlatQuad2D(cx + 4.0f, cy + 4.0f, 88.0f, 12.0f, 175, 190, 215, 200);
    }

    // Restore 3D vertex descriptor
    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_NRM, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
}

void GxRenderer::RenderFrame(const PhysicsSnapshot& snap,
                             const Camera& cam,
                             const std::array<BoostPadState, cfg::NUM_BOOST_PADS>& pads,
                             float time_sec) noexcept {
    if (!rmode_) {
        return;
    }

    const float dt = (last_time_ > 0.0f) ? std::clamp(time_sec - last_time_, 0.0f, 0.05f) : (1.0f / 60.0f);
    last_time_ = time_sec;

    // Respect Wii system 16:9 vs 4:3 setting and convert horizontal FOV (110 deg) to vertical FOV!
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

    Mtx normal_id{};
    ComputeNormalMtx(view, normal_id);

    // 1. Arena Floor (flat plane, draw double-sided)
    GX_SetCullMode(GX_CULL_NONE);
    DrawMesh(arena_floor_dl_, view, normal_id);

    // 2. Opaque 3D objects (CCW front -> GX_CULL_FRONT in Wii GX!)
    GX_SetCullMode(GX_CULL_FRONT);

    // 2a. Boost Pads
    for (const auto& pad : pads) {
        const float r = pad.is_large ? 76.0f : 48.0f;
        const Mat4 m4 = Mat4::FromTranslationScale({pad.pos.x, pad.pos.y, 1.5f}, {r, r, 1.0f});
        Mtx model{}, mv{}, nm{};
        Mat4ToGxMtx(m4, model);
        guMtxConcat(view, model, mv);
        ComputeNormalMtx(mv, nm);
        DrawMesh(pad.is_active ? pad_active_dl_ : pad_cooldown_dl_, mv, nm);
    }

    // 2b. Ball
    {
        const Mat4 bm4 = Mat4::FromTransform(snap.ball.pos, snap.ball.orient);
        Mtx bmodel{}, bmv{}, bnm{};
        Mat4ToGxMtx(bm4, bmodel);
        guMtxConcat(view, bmodel, bmv);
        ComputeNormalMtx(bmv, bnm);
        DrawMesh(ball_dl_, bmv, bnm);
    }

    // 2c. Cars + 4 Wheels
    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        const CarState& car = snap.cars[i];
        if (car.is_demolished) {
            continue;
        }

        // Chassis
        {
            const Mat4 cm4 = Mat4::FromTransform(car.pos, car.orient);
            Mtx cmodel{}, cmv{}, cnm{};
            Mat4ToGxMtx(cm4, cmodel);
            guMtxConcat(view, cmodel, cmv);
            ComputeNormalMtx(cmv, cnm);
            DrawMesh(car_body_dl_, cmv, cnm);
        }

        // 4 Wheels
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
            Mtx wmodel{}, wmv{}, wnm{};
            Mat4ToGxMtx(wm4, wmodel);
            guMtxConcat(view, wmodel, wmv);
            ComputeNormalMtx(wmv, wnm);
            DrawMesh(wheel_dl_, wmv, wnm);
        }
    }

    // 3. Translucent Overlays (Shadows, Ball Ring, Frosted Glass Arena Walls)
    GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_FALSE);
    GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);

    // 3a. Floor indicators & Car Shadows (flat, unculled)
    GX_SetCullMode(GX_CULL_NONE);
    {
        const float h_frac = std::clamp(snap.ball.pos.z / 1600.0f, 0.0f, 1.0f);
        const float ring_s = cfg::BALL_RADIUS * (1.05f + 0.25f * h_frac);
        const Mat4 rm4 = Mat4::FromTranslationScale({snap.ball.pos.x, snap.ball.pos.y, 4.0f}, {ring_s, ring_s, 1.0f});
        Mtx rmodel{}, rmv{}, rnm{};
        Mat4ToGxMtx(rm4, rmodel);
        guMtxConcat(view, rmodel, rmv);
        ComputeNormalMtx(rmv, rnm);
        DrawMesh(ball_ring_dl_, rmv, rnm);
    }
    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        const CarState& car = snap.cars[i];
        if (car.is_demolished) {
            continue;
        }
        const float h_frac = std::clamp((car.pos.z - cfg::CAR_RESTING_Z) / 1100.0f, 0.0f, 1.0f);
        const float sc = 1.0f - h_frac * 0.32f;
        const Vec3 fwd = car.orient.ToMat3().Forward();
        const float yaw = std::atan2(fwd.y, fwd.x);
        const Mat4 sm4 = Mat4::FromTransform({car.pos.x, car.pos.y, 3.0f},
                                             Quat::FromAxisAngle(Vec3::UnitZ(), yaw),
                                             {70.0f * sc, 48.0f * sc, 1.0f});
        Mtx smodel{}, smv{}, snm{};
        Mat4ToGxMtx(sm4, smodel);
        guMtxConcat(view, smodel, smv);
        ComputeNormalMtx(smv, snm);
        DrawMesh(shadow_disc_dl_, smv, snm);
    }

    // 3b. Arena Walls (inward-facing CCW -> GX_CULL_FRONT so outer side never blocks camera!)
    GX_SetCullMode(GX_CULL_FRONT);
    DrawMesh(arena_walls_dl_, view, normal_id);

    // 4. 2D Orthographic GX HUD
    if (snap.num_cars > 0) {
        DrawHud(snap.cars[0], cam.IsBallCam());
    }

    // CRITICAL GX RULE: Z-write and Color-write MUST be enabled before GX_CopyDisp(..., GX_TRUE),
    // otherwise the EFB depth buffer is NOT cleared for the next frame!
    GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_TRUE);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_TRUE);
    GX_DrawDone();

    fb_idx_ ^= 1u;
    GX_CopyDisp(xfb_[fb_idx_], GX_TRUE);
    VIDEO_SetNextFramebuffer(xfb_[fb_idx_]);
    VIDEO_Flush();
    VIDEO_WaitVSync();
}

} // namespace rl::wii
