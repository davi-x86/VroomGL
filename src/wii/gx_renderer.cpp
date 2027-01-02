#include "wii/gx_renderer.hpp"

#include "render/obj_loader.hpp"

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
    {'<', {0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02}},
    {'>', {0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08}},
    {'(', {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02}},
    {')', {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08}},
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

inline void MakeRigidNormalMtx(const Mtx view, const Quat& orient, Mtx dst) noexcept {
    const Mat4 rot = Mat4::FromTransform(Vec3::Zero(), orient);
    Mtx rm{};
    Mat4ToGxMtx(rot, rm);
    guMtxConcat(const_cast<f32(*)[4]>(view), rm, dst);
}

inline u8 FloatToU8(float v) noexcept {
    return static_cast<u8>(std::clamp(v * 255.0f, 0.0f, 255.0f));
}

struct RumbleItemVisual {
    const char* name;
    u8 r, g, b;
};

RumbleItemVisual GetRumbleVisual(RumbleItem item) noexcept {
    switch (item) {
    case RumbleItem::Plunger:       return {"PLUNGER",   215,  70, 250};
    case RumbleItem::GrapplingHook: return {"GRAPPLE",    85, 195, 255};
    case RumbleItem::Haymaker:      return {"HAYMAKER",  255,  65,  55};
    case RumbleItem::Spikes:        return {"SPIKES",    220, 232, 248};
    case RumbleItem::Magnetizer:    return {"MAGNET",    255, 190,  40};
    case RumbleItem::Freeze:        return {"FREEZE",    105, 238, 255};
    case RumbleItem::Swapper:       return {"SWAPPER",    55, 245, 145};
    case RumbleItem::Disruptor:     return {"DISRUPTOR", 255,  82,  25};
    case RumbleItem::Boot:          return {"BOOT",      245, 148,  55};
    case RumbleItem::PowerHitter:   return {"POWER HIT", 255,  68, 200};
    default:                        return {"NONE",      160, 175, 195};
    }
}

const char* MenuModeName(GameMode mode) noexcept {
    switch (mode) {
    case GameMode::Soccar:     return "SOCCAR";
    case GameMode::Rumble:     return "RUMBLE";
    case GameMode::Heatseeker: return "HEATSEEKER";
    case GameMode::BeachBall:  return "BEACH BALL";
    case GameMode::FreePlay:   return "FREE PLAY";
    default:                   return "SOCCAR";
    }
}

const char* MenuModeDesc(GameMode mode) noexcept {
    switch (mode) {
    case GameMode::Soccar:     return "CLASSIC 5-MIN ROCKET SOCCAR";
    case GameMode::Rumble:     return "10 POWER-UPS EVERY 10 SECONDS";
    case GameMode::Heatseeker: return "HOMING BALL WITH SPEED ESCALATION";
    case GameMode::BeachBall:  return "BIG CURVING BEACH BALL + LOW GRAV";
    case GameMode::FreePlay:   return "UNLIMITED BOOST OPEN ARENA PRACTICE";
    default:                   return "";
    }
}

const char* MenuBotDiffName(BotDifficulty d) noexcept {
    switch (d) {
    case BotDifficulty::Bronze:        return "BRONZE";
    case BotDifficulty::Silver:        return "SILVER";
    case BotDifficulty::Gold:          return "GOLD";
    case BotDifficulty::Platinum:      return "PLATINUM";
    case BotDifficulty::Diamond:       return "DIAMOND";
    case BotDifficulty::Champion:      return "CHAMPION";
    case BotDifficulty::GrandChampion: return "GRAND CHAMP";
    case BotDifficulty::SSL:           return "SSL";
    default:                           return "GOLD";
    }
}

const char* MenuCarBodyName(CarBodyId b) noexcept {
    switch (b) {
    case CarBodyId::Octane:    return "OCTANE";
    case CarBodyId::Fennec:    return "FENNEC";
    case CarBodyId::TakumiRXT: return "TAKUMI RXT";
    case CarBodyId::Dominus:   return "DOMINUS";
    case CarBodyId::Breakout:  return "BREAKOUT";
    case CarBodyId::Plank:     return "PLANK";
    default:                   return "OCTANE";
    }
}

Vec3 HeatseekerNeonColor(const HeatseekerState& hs) noexcept {
    if (!hs.is_seeking) {
        return Vec3{0.98f, 0.99f, 1.00f}; // Pure neon white before first touch
    }
    const Vec3 team_col = (hs.target_team == Team::Orange)
                              ? Vec3{0.18f, 0.86f, 1.00f}
                              : Vec3{1.00f, 0.46f, 0.10f};
    const float k = std::clamp(hs.intensity, 0.0f, 1.0f);
    return Vec3::Lerp(team_col, Vec3{1.00f, 0.14f, 0.80f}, k);
}

Quat OrientAlong(const Vec3& dir) noexcept {
    const Vec3 fwd = dir.NormalizedSafe(Vec3::UnitX());
    const Vec3 ref_up = (std::fabs(fwd.z) < 0.92f) ? Vec3::UnitZ() : Vec3::UnitY();
    const Vec3 left = ref_up.Cross(fwd).NormalizedSafe(Vec3::UnitY());
    const Vec3 up = fwd.Cross(left).NormalizedSafe(Vec3::UnitZ());
    const float yaw = std::atan2(fwd.y, fwd.x);
    const float pitch = std::asin(std::clamp(-fwd.z, -1.0f, 1.0f));
    const Vec3 ideal_left = Quat::FromEuler(0.0f, yaw, pitch).RotateVec(Vec3::UnitY());
    const float roll = std::atan2(left.Dot(up), left.Dot(ideal_left));
    return Quat::FromEuler(roll, yaw, pitch);
}

} // namespace

void GxDisplayListMesh::Destroy() noexcept {
    if (list_buf != nullptr) {
        std::free(list_buf);
        list_buf = nullptr;
    }
    list_size = 0;
}

bool GxRenderer::Initialize(bool sd_mounted) noexcept {
    sd_mounted_ = sd_mounted;
    sd_models_loaded_ = 0;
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

    bool ok = true;
    ok = ok && CompileDisplayList(mesh_gen::GenerateArenaFloor(), arena_floor_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateArenaWalls(), arena_walls_dl_, {0.82f, 0.90f, 0.98f}, 255);

    // Load all 6 sculpted .obj car bodies from Wii SD Card (sd:/apps/vroomgx/assets/models/<slug>.obj)
    // with automatic procedural fallback if SD is absent or a model is missing.
    for (size_t b = 0; b < cosmetics::NUM_CAR_BODIES; ++b) {
        const CarBodyId body = static_cast<CarBodyId>(b);
        MeshData car_mesh;
        bool from_sd = false;
        if (sd_mounted_) {
            const std::string obj_path = obj_loader::FindCarModelPath(cosmetics::BodySlug(body));
            if (!obj_path.empty() && obj_loader::LoadCarObj(obj_path, car_mesh)) {
                from_sd = true;
                ++sd_models_loaded_;
            }
        }
        if (!from_sd) {
            car_mesh = mesh_gen::GenerateCarBody(body);
        }
        ok = ok && CompileDisplayList(car_mesh, car_blue_dls_[b], {0.14f, 0.56f, 1.0f}, 255, true);
        ok = ok && CompileDisplayList(car_mesh, car_orange_dls_[b], {1.0f, 0.44f, 0.10f}, 255, true);
    }

    ok = ok && CompileDisplayList(mesh_gen::GenerateWheel(12.5f, 11.5f, 8), wheel_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateBall(cfg::BALL_RADIUS, 2), ball_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateBeachBall(cfg::BALL_RADIUS * 1.35f, 10, 14), beach_ball_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateUnitSphere(2), halo_sphere_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateBoostPadBase(8), pad_active_dl_, {1.0f, 0.78f, 0.18f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateBoostPadBase(8), pad_cooldown_dl_, {0.22f, 0.25f, 0.30f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateFlatRing(0.0f, 1.0f, 12), shadow_disc_dl_, {0.03f, 0.05f, 0.08f}, 140);
    // White ring so TEV tint can color it for normal ball, Heatseeker, and Rumble auras!
    ok = ok && CompileDisplayList(mesh_gen::GenerateFlatRing(0.84f, 1.0f, 18), ball_ring_dl_, {1.0f, 1.0f, 1.0f}, 235);

    // Rumble 3D power-up tool Display Lists
    ok = ok && CompileDisplayList(mesh_gen::GenerateRumbleSpikes(), rumble_spikes_dl_, {0.92f, 0.95f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateRumbleBoxingGlove(), rumble_glove_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateRumbleBoot(), rumble_boot_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateRumblePlunger(), rumble_plunger_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateRumbleGrappleHook(), rumble_hook_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateRumbleMagnet(), rumble_magnet_dl_, {1.0f, 1.0f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateRumbleIceCage(), rumble_ice_cage_dl_, {0.65f, 0.95f, 1.0f}, 255);
    ok = ok && CompileDisplayList(mesh_gen::GenerateRumbleCable(6), rumble_cable_dl_, {1.0f, 1.0f, 1.0f}, 255);

    return ok;
}

void GxRenderer::Shutdown() noexcept {
    ClearParticles();
    arena_floor_dl_.Destroy();
    arena_walls_dl_.Destroy();
    for (auto& dl : car_blue_dls_) dl.Destroy();
    for (auto& dl : car_orange_dls_) dl.Destroy();
    wheel_dl_.Destroy();
    ball_dl_.Destroy();
    beach_ball_dl_.Destroy();
    halo_sphere_dl_.Destroy();
    pad_active_dl_.Destroy();
    pad_cooldown_dl_.Destroy();
    shadow_disc_dl_.Destroy();
    ball_ring_dl_.Destroy();
    rumble_spikes_dl_.Destroy();
    rumble_glove_dl_.Destroy();
    rumble_boot_dl_.Destroy();
    rumble_plunger_dl_.Destroy();
    rumble_hook_dl_.Destroy();
    rumble_magnet_dl_.Destroy();
    rumble_ice_cage_dl_.Destroy();
    rumble_cable_dl_.Destroy();
    if (gp_fifo_) {
        std::free(gp_fifo_);
        gp_fifo_ = nullptr;
    }
}

bool GxRenderer::CompileDisplayList(const MeshData& mesh, GxDisplayListMesh& out,
                                    const Vec3& tint, u8 alpha,
                                    bool car_paint_only) noexcept {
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
            const bool apply_tint = !car_paint_only ||
                                    (v.u >= 0.0f) ||
                                    (v.color.x > 0.97f && v.color.y > 0.97f && v.color.z > 0.97f);
            const float cr = apply_tint ? (v.color.x * tint.x) : v.color.x;
            const float cg = apply_tint ? (v.color.y * tint.y) : v.color.y;
            const float cb = apply_tint ? (v.color.z * tint.z) : v.color.z;
            GX_Position3f32(v.pos.x, v.pos.y, v.pos.z);
            GX_Normal3f32(v.normal.x, v.normal.y, v.normal.z);
            GX_Color4u8(FloatToU8(cr), FloatToU8(cg), FloatToU8(cb), alpha);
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

void GxRenderer::SetupLighting(const Mtx view_mtx, const PhysicsSnapshot& snap, bool hide_ball) noexcept {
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

    u8 light_mask = GX_LIGHT0 | GX_LIGHT1;
    if (snap.heatseeker.active && !hide_ball) {
        // Real Wii GX hardware point light emitted by the Heatseeker neon ball!
        GXLightObj l2;
        guVector bpos{snap.ball.pos.x, snap.ball.pos.y, snap.ball.pos.z};
        guVector vpos{};
        guVecMultiply(const_cast<f32(*)[4]>(view_mtx), &bpos, &vpos);
        const Vec3 nc = HeatseekerNeonColor(snap.heatseeker);
        const float k = snap.heatseeker.is_seeking ? std::clamp(snap.heatseeker.intensity, 0.0f, 1.0f) : 0.0f;
        const float str = snap.heatseeker.is_seeking ? 1.0f : 0.85f;
        GX_InitLightPos(&l2, vpos.x, vpos.y, vpos.z);
        GX_InitLightColor(&l2, GXColor{FloatToU8(nc.x * str), FloatToU8(nc.y * str), FloatToU8(nc.z * str), 255});
        GX_InitLightSpot(&l2, 0.0f, GX_SP_OFF);
        GX_InitLightDistAttn(&l2, 1350.0f + 500.0f * k, 0.48f, GX_DA_MEDIUM);
        GX_LoadLightObj(&l2, GX_LIGHT2);
        light_mask |= GX_LIGHT2;
    }

    GX_SetChanAmbColor(GX_COLOR0A0, GXColor{115, 124, 142, 255});
    GX_SetChanMatColor(GX_COLOR0A0, GXColor{255, 255, 255, 255});
    GX_SetChanCtrl(GX_COLOR0, GX_ENABLE, GX_SRC_REG, GX_SRC_VTX,
                   light_mask, GX_DF_CLAMP, GX_AF_NONE);
    GX_SetChanCtrl(GX_ALPHA0, GX_DISABLE, GX_SRC_REG, GX_SRC_VTX,
                   0, GX_DF_NONE, GX_AF_NONE);
}

void GxRenderer::SetTevTint(u8 r, u8 g, u8 b, u8 a) noexcept {
    GX_SetTevColor(GX_TEVREG0, GXColor{r, g, b, a});
    GX_SetTevColorIn(GX_TEVSTAGE0, GX_CC_ZERO, GX_CC_RASC, GX_CC_C0, GX_CC_ZERO);
    GX_SetTevColorOp(GX_TEVSTAGE0, GX_TEV_ADD, GX_TB_ZERO, GX_CS_SCALE_1, GX_TRUE, GX_TEVPREV);
    GX_SetTevAlphaIn(GX_TEVSTAGE0, GX_CA_ZERO, GX_CA_RASA, GX_CA_A0, GX_CA_ZERO);
    GX_SetTevAlphaOp(GX_TEVSTAGE0, GX_TEV_ADD, GX_TB_ZERO, GX_CS_SCALE_1, GX_TRUE, GX_TEVPREV);
}

void GxRenderer::ResetTevTint() noexcept {
    GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
}

void GxRenderer::DrawMesh(const GxDisplayListMesh& dl, const Mtx model_view, const Mtx normal_mtx) noexcept {
    if (!dl.list_buf || dl.list_size == 0) {
        return;
    }
    GX_LoadPosMtxImm(const_cast<f32(*)[4]>(model_view), GX_PNMTX0);
    GX_LoadNrmMtxImm(const_cast<f32(*)[4]>(normal_mtx), GX_PNMTX0);
    GX_CallDispList(dl.list_buf, dl.list_size);
}

void GxRenderer::DrawRumbleEffects(const PhysicsSnapshot& snap, const MatchState& match,
                                   const Mtx view, float time_sec) noexcept {
    if (match.mode != GameMode::Rumble ||
        (match.phase != MatchPhase::ActivePlay && match.phase != MatchPhase::ReplayPlayback)) {
        return;
    }
    const RumbleState& r_state =
        (match.phase == MatchPhase::ReplayPlayback) ? snap.rumble : match.rumble;

    auto draw_cable = [&](const Vec3& a, const Vec3& b, float radius, u8 r, u8 g, u8 b_col) noexcept {
        const Vec3 diff = b - a;
        const float len = diff.Length();
        if (len < 12.0f || !rumble_cable_dl_.list_buf) return;
        const Quat q = OrientAlong(diff / len);
        const Mat4 m = Mat4::FromTransform(a, q, {len, radius, radius});
        Mtx model{}, mv{};
        Mat4ToGxMtx(m, model);
        guMtxConcat(const_cast<f32(*)[4]>(view), model, mv);
        GX_SetChanCtrl(GX_COLOR0, GX_DISABLE, GX_SRC_REG, GX_SRC_VTX, 0, GX_DF_NONE, GX_AF_NONE);
        SetTevTint(r, g, b_col, 255);
        GX_LoadPosMtxImm(mv, GX_PNMTX0);
        GX_CallDispList(rumble_cable_dl_.list_buf, rumble_cable_dl_.list_size);
        ResetTevTint();
        GX_SetChanCtrl(GX_COLOR0, GX_ENABLE, GX_SRC_REG, GX_SRC_VTX,
                       GX_LIGHT0 | GX_LIGHT1, GX_DF_CLAMP, GX_AF_NONE);
    };

    auto draw_aura_ring = [&](const Vec3& pos, float radius, u8 r, u8 g, u8 b_col) noexcept {
        if (!ball_ring_dl_.list_buf) return;
        const Mat4 m = Mat4::FromTranslationScale(pos, {radius, radius, 1.0f});
        Mtx model{}, mv{};
        Mat4ToGxMtx(m, model);
        guMtxConcat(const_cast<f32(*)[4]>(view), model, mv);
        GX_SetCullMode(GX_CULL_NONE);
        GX_SetChanCtrl(GX_COLOR0, GX_DISABLE, GX_SRC_REG, GX_SRC_VTX, 0, GX_DF_NONE, GX_AF_NONE);
        SetTevTint(r, g, b_col, 255);
        GX_LoadPosMtxImm(mv, GX_PNMTX0);
        GX_CallDispList(ball_ring_dl_.list_buf, ball_ring_dl_.list_size);
        ResetTevTint();
        GX_SetChanCtrl(GX_COLOR0, GX_ENABLE, GX_SRC_REG, GX_SRC_VTX,
                       GX_LIGHT0 | GX_LIGHT1, GX_DF_CLAMP, GX_AF_NONE);
        GX_SetCullMode(GX_CULL_FRONT);
    };

    auto draw_tool = [&](const GxDisplayListMesh& dl, const Vec3& pos, const Quat& q, float scale) noexcept {
        if (!dl.list_buf) return;
        const Mat4 m = Mat4::FromTransform(pos, q, {scale, scale, scale});
        Mtx model{}, mv{}, nrm{};
        Mat4ToGxMtx(m, model);
        guMtxConcat(const_cast<f32(*)[4]>(view), model, mv);
        MakeRigidNormalMtx(view, q, nrm);
        DrawMesh(dl, mv, nrm);
    };

    const uint8_t count = std::min<uint8_t>(snap.num_cars, cfg::MAX_CARS);
    for (uint8_t i = 0; i < count; ++i) {
        const CarState& car = snap.cars[i];
        const RumbleCarSlot& slot = r_state.slots[i];
        const Mat3 basis = car.orient.ToMat3();
        const Vec3 car_fwd = basis.Forward();
        const Vec3 car_front = car.pos + car_fwd * 60.0f + basis.Up() * 14.0f;

        if (!car.is_demolished) {
            if (car.power_hitter_active) {
                const float pulse = 1.0f + 0.14f * std::sin(time_sec * 16.0f);
                draw_aura_ring(car.pos + Vec3{0.0f, 0.0f, 14.0f}, 118.0f * pulse, 255, 62, 200);
            }
            if (car.disruptor_active) {
                const float pulse = 1.0f + 0.18f * std::sin(time_sec * 22.0f);
                draw_aura_ring(car.pos + Vec3{0.0f, 0.0f, 18.0f}, 110.0f * pulse, 255, 72, 20);
            }
        }

        // 1. Continuous active items
        if (slot.item_active) {
            RumbleItem active = slot.active_item;
            if (active == RumbleItem::None) {
                if (slot.target_car_id == -2) active = RumbleItem::Magnetizer;
                else if (slot.target_car_id >= 0) active = RumbleItem::Disruptor;
            }

            if (active == RumbleItem::Plunger) {
                const Vec3 to_ball = snap.ball.pos - car_front;
                const float dist = to_ball.Length();
                const Vec3 dir = (dist > 1e-3f) ? (to_ball / dist) : car_fwd;
                const Vec3 cup_pos = snap.ball.pos - dir * (cfg::BALL_RADIUS + 10.0f);
                draw_cable(car_front, cup_pos, 4.2f, 215, 64, 245);
                draw_tool(rumble_plunger_dl_, cup_pos, OrientAlong(dir), 1.35f);
            } else if (active == RumbleItem::GrapplingHook) {
                const Vec3 to_ball = snap.ball.pos - car_front;
                const float dist = to_ball.Length();
                const Vec3 dir = (dist > 1e-3f) ? (to_ball / dist) : car_fwd;
                const Vec3 hook_pos = snap.ball.pos - dir * (cfg::BALL_RADIUS + 12.0f);
                draw_cable(car_front, hook_pos, 3.8f, 88, 195, 255);
                draw_tool(rumble_hook_dl_, hook_pos, OrientAlong(dir), 1.35f);
            } else if (active == RumbleItem::Magnetizer) {
                const Vec3 mag_pos = car.pos + Vec3{0.0f, 0.0f, 68.0f + 6.0f * std::sin(time_sec * 10.0f)};
                const Vec3 to_ball = snap.ball.pos - mag_pos;
                draw_tool(rumble_magnet_dl_, mag_pos, OrientAlong(to_ball), 1.35f);
                const float pulse = 1.0f + 0.16f * std::sin(time_sec * 14.0f);
                draw_aura_ring(car.pos + Vec3{0.0f, 0.0f, 14.0f}, 150.0f * pulse, 255, 190, 38);
                if (to_ball.Length() < 1600.0f && !snap.ball.is_frozen) {
                    draw_cable(mag_pos, snap.ball.pos, 2.8f + 1.2f * std::sin(time_sec * 18.0f), 255, 198, 48);
                }
            } else if (active == RumbleItem::Disruptor && slot.target_car_id >= 0 &&
                       slot.target_car_id < static_cast<int8_t>(count)) {
                const float age = 5.0f - slot.item_active_timer;
                if (age < 0.45f) {
                    draw_cable(car_front, snap.cars[static_cast<size_t>(slot.target_car_id)].pos + Vec3{0, 0, 20},
                               4.5f, 255, 76, 20);
                }
            }
        }

        // 2. Instant power-up 3D animations (Haymaker glove, Boot kick, Swapper beam, Freeze burst)
        if (slot.fx_timer > 0.0f && slot.fx_item != RumbleItem::None) {
            const float dur = std::max(0.05f, slot.fx_duration);
            const float p = std::clamp(1.0f - (slot.fx_timer / dur), 0.0f, 1.0f);
            const float ext = (p < 0.40f) ? (p / 0.40f) : std::max(0.0f, 1.0f - (p - 0.40f) / 0.60f);

            if (slot.fx_item == RumbleItem::Haymaker) {
                const Vec3 to_tgt = slot.fx_target_pos - car_front;
                const float full_dist = std::min(to_tgt.Length(), 1450.0f);
                const Vec3 dir = to_tgt.NormalizedSafe(car_fwd);
                const Vec3 glove_pos = car_front + dir * (full_dist * ext);
                draw_cable(car_front, glove_pos, 5.5f, 190, 200, 218);
                draw_tool(rumble_glove_dl_, glove_pos, OrientAlong(dir), 1.85f);
            } else if (slot.fx_item == RumbleItem::Boot) {
                Vec3 target = slot.fx_target_pos;
                if (slot.fx_target_car_id >= 0 && slot.fx_target_car_id < static_cast<int8_t>(count)) {
                    target = snap.cars[static_cast<size_t>(slot.fx_target_car_id)].pos + Vec3{0, 0, 20};
                }
                const Vec3 to_tgt = target - car_front;
                const float full_dist = std::min(to_tgt.Length(), 1650.0f);
                const Vec3 dir = to_tgt.NormalizedSafe(car_fwd);
                const Vec3 boot_pos = car_front + dir * (full_dist * ext);
                draw_cable(car_front, boot_pos, 5.0f, 180, 185, 198);
                draw_tool(rumble_boot_dl_, boot_pos, OrientAlong(dir), 1.85f);
            } else if (slot.fx_item == RumbleItem::Swapper) {
                Vec3 other_pos = slot.fx_target_pos;
                if (slot.fx_target_car_id >= 0 && slot.fx_target_car_id < static_cast<int8_t>(count)) {
                    other_pos = snap.cars[static_cast<size_t>(slot.fx_target_car_id)].pos + Vec3{0, 0, 20};
                }
                draw_cable(car.pos + Vec3{0, 0, 20}, other_pos, 6.0f * (1.0f - p), 48, 245, 148);
                const float ring_r = 90.0f + 160.0f * p;
                draw_aura_ring(car.pos + Vec3{0, 0, 14}, ring_r, 48, 245, 148);
                draw_aura_ring(other_pos, ring_r, 48, 245, 148);
            } else if (slot.fx_item == RumbleItem::Freeze) {
                const float ring_r = 120.0f + 210.0f * p;
                draw_aura_ring(slot.fx_target_pos, ring_r, 108, 235, 255);
            }
        }
    }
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

void GxRenderer::EmitCarEffects(const PhysicsSnapshot& snap, const MatchState& match, float dt) noexcept {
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
                const bool disrupt = car.disruptor_active;
                SpawnParticle(nozzle, back * (480.0f + NextRand01() * 260.0f) + jitter,
                              18.0f + NextRand01() * 12.0f, 0.16f + NextRand01() * 0.10f,
                              255, disrupt ? 70 : ((k == 0) ? 165 : 225), disrupt ? 20 : ((k == 0) ? 35 : 95));
            }
        } else if (car.is_supersonic && NextRand01() < 0.45f) {
            const Mat3 basis = car.orient.ToMat3();
            const Vec3 back = -basis.Forward();
            const bool blue = (car.team == Team::Blue);
            SpawnParticle(car.pos + back * 46.0f + Vec3{0.0f, 0.0f, 10.0f}, back * 180.0f,
                          14.0f, 0.18f, blue ? 75 : 255, blue ? 210 : 155, blue ? 255 : 45);
        }
    }

    // Heatseeker homing ball trail (only after first touch when seeking is engaged!)
    const bool hide_ball =
        (match.phase == MatchPhase::GoalScored) ||
        (match.phase == MatchPhase::ReplayPlayback && snap.ball.is_exploded);
    if (!hide_ball && snap.heatseeker.active && snap.heatseeker.is_seeking &&
        snap.ball.vel.LengthSq() > 400.0f * 400.0f) {
        const float k = std::clamp(snap.heatseeker.intensity, 0.0f, 1.0f);
        const Vec3 col = HeatseekerNeonColor(snap.heatseeker);
        const Vec3 dir = snap.ball.vel.NormalizedSafe(Vec3::UnitY());
        const int count = (k > 0.45f) ? 2 : 1;
        for (int c = 0; c < count; ++c) {
            Vec3 jitter{(NextRand01() - 0.5f) * 50.0f, (NextRand01() - 0.5f) * 50.0f, (NextRand01() - 0.5f) * 50.0f};
            SpawnParticle(snap.ball.pos - dir * (cfg::BALL_RADIUS * 0.75f) + jitter,
                          -dir * (180.0f + 220.0f * k),
                          26.0f + 22.0f * k, 0.22f + 0.18f * k,
                          FloatToU8(col.x), FloatToU8(col.y), FloatToU8(col.z));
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

void GxRenderer::RenderParticles(const Camera& cam, const Mtx view,
                                 const PhysicsSnapshot& snap, bool hide_ball, float time_sec) noexcept {
    (void)snap;
    (void)hide_ball;
    (void)time_sec;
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
    ResetTevTint();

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
    ResetTevTint();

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

    // 1b. Heatseeker Intensity & Speed Bar beneath Scoreboard
    if (match.mode == GameMode::Heatseeker && match.phase == MatchPhase::ActivePlay) {
        const f32 hs_w = 184.0f;
        const f32 hs_x = (w - hs_w) * 0.5f;
        const f32 hs_y = sb_y + sb_h + 4.0f;
        DrawFlatQuad2D(hs_x, hs_y, hs_w, 20.0f, 10, 16, 28, 205);
        if (snap.heatseeker.active && snap.heatseeker.is_seeking) {
            const float k = std::clamp(snap.heatseeker.intensity, 0.0f, 1.0f);
            const Vec3 col = HeatseekerNeonColor(snap.heatseeker);
            DrawFlatQuad2D(hs_x + 4.0f, hs_y + 14.0f, (hs_w - 8.0f) * std::max(0.12f, k), 4.0f,
                           FloatToU8(col.x), FloatToU8(col.y), FloatToU8(col.z), 240);
            const int kmh = static_cast<int>(std::round(snap.ball.vel.Length() * 0.036f));
            std::snprintf(buf, sizeof(buf), "SEEK %d KMH", kmh);
            DrawTextCentered2D(w * 0.5f, hs_y + 3.0f, 1.35f, buf,
                               FloatToU8(col.x), FloatToU8(col.y), FloatToU8(col.z));
        } else {
            DrawTextCentered2D(w * 0.5f, hs_y + 5.0f, 1.35f, "TOUCH TO SEEK", 240, 248, 255);
        }
    }

    // 2. Top-left Mode & Controls Badge + Top-right live FPS readout
    if (mode_label && mode_label[0] != '\0') {
        DrawFlatQuad2D(18.0f, 14.0f, 182.0f, 34.0f, 10, 16, 28, 195);
        DrawText2D(24.0f, 19.0f, 1.45f, mode_label, 120, 225, 255);
        DrawText2D(24.0f, 33.0f, 1.15f,
                   (match.mode == GameMode::FreePlay) ? "DPAD: BALL  +: MENU" : "START/+: PAUSE",
                   190, 205, 225);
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
        DrawFlatQuad2D(w * 0.5f - 190.0f, h * 0.31f, 380.0f, 80.0f, 8, 14, 24, 232);
        DrawTextCentered2D(w * 0.5f, h * 0.31f + 10.0f, 3.2f,
                           blue_won ? "BLUE WINS!" : "ORANGE WINS!",
                           blue_won ? 70 : 255, blue_won ? 185 : 145, blue_won ? 255 : 40);
        DrawTextCentered2D(w * 0.5f, h * 0.31f + 44.0f, 1.65f, "A/START: REMATCH", 120, 240, 175);
        DrawTextCentered2D(w * 0.5f, h * 0.31f + 62.0f, 1.45f, "B: MAIN MENU", 205, 220, 240);
    }

    // 4. Local Car Boost Bar, Ball Cam Badge & Rumble Power-Up Widget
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

        // Rumble Power-Up HUD Card (above Ball Cam badge)
        if (match.mode == GameMode::Rumble && human_car_id < cfg::MAX_CARS) {
            const RumbleCarSlot& slot = match.rumble.slots[human_car_id];
            const f32 rw = 166.0f;
            const f32 rh = 44.0f;
            const f32 rx = 24.0f;
            const f32 ry = cy - rh - 8.0f;
            DrawFlatQuad2D(rx, ry, rw, rh, 10, 18, 32, 225);

            if (slot.item_active && slot.active_item != RumbleItem::None) {
                const RumbleItemVisual vis = GetRumbleVisual(slot.active_item);
                DrawFlatQuad2D(rx, ry, 5.0f, rh, vis.r, vis.g, vis.b, 255);
                DrawText2D(rx + 10.0f, ry + 6.0f, 1.75f, vis.name, vis.r, vis.g, vis.b);
                std::snprintf(buf, sizeof(buf), "ACTIVE %.1fS", std::max(0.0f, slot.item_active_timer));
                DrawText2D(rx + 10.0f, ry + 25.0f, 1.3f, buf, 235, 245, 255);
            } else if (slot.held_item != RumbleItem::None) {
                const RumbleItemVisual vis = GetRumbleVisual(slot.held_item);
                DrawFlatQuad2D(rx, ry, 5.0f, rh, vis.r, vis.g, vis.b, 255);
                DrawText2D(rx + 10.0f, ry + 6.0f, 1.85f, vis.name, vis.r, vis.g, vis.b);
                DrawText2D(rx + 10.0f, ry + 26.0f, 1.25f, "UP/C-STICK/ZR: USE", 225, 235, 245);
            } else {
                const float pct = std::clamp(1.0f - (slot.recharge_timer / cfg::RUMBLE_RECHARGE_SECONDS), 0.0f, 1.0f);
                DrawFlatQuad2D(rx + 8.0f, ry + 30.0f, (rw - 16.0f), 8.0f, 28, 38, 56, 220);
                DrawFlatQuad2D(rx + 8.0f, ry + 30.0f, (rw - 16.0f) * pct, 8.0f, 95, 195, 255, 245);
                const int sec = std::max(1, static_cast<int>(std::ceil(slot.recharge_timer)));
                std::snprintf(buf, sizeof(buf), "POWER-UP %dS", sec);
                DrawText2D(rx + 10.0f, ry + 9.0f, 1.55f, buf, 180, 210, 235);
            }
        }
    }

    // Restore 3D vertex descriptor
    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_NRM, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
}

void GxRenderer::DrawMenuOverlay(const WiiMenuState& menu, const MatchState& match, float time_sec) noexcept {
    if (menu.screen == WiiMenuScreen::None) {
        return;
    }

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
    ResetTevTint();

    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);

    const float pulse = 0.5f + 0.5f * std::sin(time_sec * 6.0f);
    char buf[64]{};

    if (menu.screen == WiiMenuScreen::MainMenu) {
        // Subtle vignette so the live 3D arena stays crisp behind the menu
        DrawFlatQuad2D(0.0f, 0.0f, w, h, 4, 10, 22, 105);

        // Top Title Header Banner
        const f32 hdr_w = 408.0f;
        const f32 hdr_x = (w - hdr_w) * 0.5f;
        DrawFlatQuad2D(hdr_x, 18.0f, hdr_w, 60.0f, 8, 16, 32, 228);
        DrawFlatQuad2D(hdr_x, 18.0f, hdr_w * 0.5f, 4.0f, 38, 150, 255, 255);
        DrawFlatQuad2D(hdr_x + hdr_w * 0.5f, 18.0f, hdr_w * 0.5f, 4.0f, 255, 130, 32, 255);
        DrawTextCentered2D(w * 0.5f, 27.0f, 3.9f, "VROOMGX", 240, 248, 255);
        if (sd_models_loaded_ > 0) {
            std::snprintf(buf, sizeof(buf), "SD CARD: %d/%d 3D CAR MODELS LOADED",
                          sd_models_loaded_, static_cast<int>(cosmetics::NUM_CAR_BODIES));
            DrawTextCentered2D(w * 0.5f, 61.0f, 1.32f, buf, 95, 245, 150);
        } else {
            DrawTextCentered2D(w * 0.5f, 61.0f, 1.25f,
                               sd_mounted_ ? "SD: NO OBJ IN /APPS/VROOMGX/ASSETS/MODELS"
                                           : "NO SD CARD: PROCEDURAL CAR MODELS",
                               255, 210, 95);
        }

        // Central Menu Card (6 rows including Car Body selector)
        const f32 cw = 408.0f;
        const f32 ch = 304.0f;
        const f32 cx = (w - cw) * 0.5f;
        const f32 cy = 92.0f;
        DrawFlatQuad2D(cx, cy, cw, ch, 8, 15, 28, 212);
        DrawFlatQuad2D(cx, cy, cw, 3.0f, 60, 175, 255, 240);
        DrawFlatQuad2D(cx, cy + ch - 3.0f, cw, 3.0f, 255, 132, 36, 240);

        const bool is_freeplay = (menu.mode == GameMode::FreePlay);
        for (int row = 0; row < 6; ++row) {
            const f32 ry = cy + 14.0f + static_cast<f32>(row) * 42.0f;
            const bool sel = (menu.cursor == row);
            if (sel) {
                const u8 hi_a = static_cast<u8>(180 + static_cast<int>(55.0f * pulse));
                if (row == 0) {
                    DrawFlatQuad2D(cx + 18.0f, ry, cw - 36.0f, 34.0f, 26, 130, 235, hi_a);
                } else if (row == 5) {
                    DrawFlatQuad2D(cx + 18.0f, ry, cw - 36.0f, 34.0f, 175, 45, 45, hi_a);
                } else {
                    DrawFlatQuad2D(cx + 18.0f, ry, cw - 36.0f, 34.0f, 26, 72, 136, hi_a);
                }
                DrawFlatQuad2D(cx + 18.0f, ry, 5.0f, 34.0f, 255, 215, 70, 255);
            } else {
                DrawFlatQuad2D(cx + 18.0f, ry, cw - 36.0f, 34.0f, 16, 26, 46, 165);
            }

            const u8 tr = sel ? 255 : 195;
            const u8 tg = sel ? 255 : 210;
            const u8 tb = sel ? 255 : 230;

            if (row == 0) {
                DrawTextCentered2D(w * 0.5f, ry + 9.0f, 2.25f,
                                   sel ? "> PLAY MATCH <" : "PLAY MATCH",
                                   sel ? 255 : 120, sel ? 245 : 230, sel ? 130 : 255);
            } else if (row == 1) {
                DrawText2D(cx + 32.0f, ry + 10.0f, 1.85f, "MODE", tr, tg, tb);
                std::snprintf(buf, sizeof(buf), "< %s >", MenuModeName(menu.mode));
                DrawText2D(cx + 182.0f, ry + 10.0f, 1.85f, buf,
                           sel ? 255 : 115, sel ? 225 : 220, sel ? 95 : 255);
            } else if (row == 2) {
                DrawText2D(cx + 32.0f, ry + 10.0f, 1.85f, "CAR", tr, tg, tb);
                std::snprintf(buf, sizeof(buf), "< %s >", MenuCarBodyName(menu.car_body));
                DrawText2D(cx + 182.0f, ry + 10.0f, 1.80f, buf,
                           sel ? 255 : 125, sel ? 235 : 245, sel ? 110 : 185);
            } else if (row == 3) {
                DrawText2D(cx + 32.0f, ry + 10.0f, 1.85f, "TEAMS", tr, tg, tb);
                if (is_freeplay) {
                    DrawText2D(cx + 182.0f, ry + 10.0f, 1.85f, "SOLO", 130, 145, 165);
                } else {
                    std::snprintf(buf, sizeof(buf), "< %dV%d >", menu.team_size, menu.team_size);
                    DrawText2D(cx + 182.0f, ry + 10.0f, 1.85f, buf,
                               sel ? 255 : 115, sel ? 225 : 220, sel ? 95 : 255);
                }
            } else if (row == 4) {
                DrawText2D(cx + 32.0f, ry + 10.0f, 1.85f, "BOT SKILL", tr, tg, tb);
                if (is_freeplay) {
                    DrawText2D(cx + 182.0f, ry + 10.0f, 1.85f, "NONE", 130, 145, 165);
                } else {
                    std::snprintf(buf, sizeof(buf), "< %s >", MenuBotDiffName(menu.bot_diff));
                    DrawText2D(cx + 182.0f, ry + 10.0f, 1.70f, buf,
                               sel ? 255 : 255, sel ? 225 : 175, sel ? 95 : 85);
                }
            } else {
                DrawTextCentered2D(w * 0.5f, ry + 10.0f, 1.85f, "QUIT TO LOADER",
                                   sel ? 255 : 225, sel ? 235 : 120, sel ? 235 : 120);
            }
        }

        // Mode description inside card footer
        DrawTextCentered2D(w * 0.5f, cy + ch - 24.0f, 1.40f, MenuModeDesc(menu.mode), 145, 225, 255);

        // Controls Help Strip at bottom
        DrawFlatQuad2D(40.0f, h - 46.0f, w - 80.0f, 28.0f, 8, 15, 28, 215);
        DrawTextCentered2D(w * 0.5f, h - 38.0f, 1.45f,
                           "UP/DOWN: MOVE   LEFT/RIGHT: CHANGE   A/START: GO",
                           215, 230, 245);
    } else if (menu.screen == WiiMenuScreen::PauseMenu) {
        DrawFlatQuad2D(0.0f, 0.0f, w, h, 4, 8, 18, 155);

        const f32 pw = 320.0f;
        const f32 ph = 216.0f;
        const f32 px = (w - pw) * 0.5f;
        const f32 py = (h - ph) * 0.5f;
        DrawFlatQuad2D(px, py, pw, ph, 10, 18, 34, 238);
        DrawFlatQuad2D(px, py, pw, 4.0f, 65, 195, 255, 255);
        DrawTextCentered2D(w * 0.5f, py + 16.0f, 3.0f, "PAUSED", 245, 250, 255);

        const char* labels[3] = {
            "RESUME",
            (match.mode == GameMode::FreePlay) ? "RESET BALL" : "RESTART MATCH",
            "MAIN MENU"
        };
        for (int row = 0; row < 3; ++row) {
            const f32 ry = py + 62.0f + static_cast<f32>(row) * 42.0f;
            const bool sel = (menu.cursor == row);
            if (sel) {
                DrawFlatQuad2D(px + 20.0f, ry, pw - 40.0f, 34.0f, 30, 115, 220, 230);
                DrawFlatQuad2D(px + 20.0f, ry, 5.0f, 34.0f, 255, 215, 70, 255);
            } else {
                DrawFlatQuad2D(px + 20.0f, ry, pw - 40.0f, 34.0f, 18, 30, 52, 180);
            }
            DrawTextCentered2D(w * 0.5f, ry + 10.0f, 1.95f, labels[row],
                               sel ? 255 : 200, sel ? 255 : 215, sel ? 255 : 235);
        }

        DrawTextCentered2D(w * 0.5f, py + ph - 22.0f, 1.35f, "A: SELECT   B/START: RESUME", 165, 210, 240);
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
                             float time_sec,
                             const WiiMenuState& menu) noexcept {
    if (!rmode_) {
        return;
    }

    const bool paused = (menu.screen == WiiMenuScreen::PauseMenu);
    const float dt = paused ? 0.0f
                            : ((last_time_ > 0.0f) ? std::clamp(time_sec - last_time_, 0.0f, 0.05f) : (1.0f / 60.0f));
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
    ResetTevTint();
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

    const bool hide_ball =
        (match.phase == MatchPhase::GoalScored) ||
        (match.phase == MatchPhase::ReplayPlayback && snap.ball.is_exploded);

    SetupLighting(view, snap, hide_ball);

    // 1. Arena Floor
    GX_SetCullMode(GX_CULL_NONE);
    DrawMesh(arena_floor_dl_, view, view);

    // 2. Opaque 3D Objects (CCW front -> GX_CULL_FRONT in Wii GX)
    GX_SetCullMode(GX_CULL_FRONT);

    // 2a0. Arena Walls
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

    // 2b. Ball (normal / Beach Ball + TEV hardware neon tint for Freeze / Heatseeker!)
    if (!hide_ball) {
        const Mat4 bm4 = Mat4::FromTransform(snap.ball.pos, snap.ball.orient);
        Mtx bmodel{}, bmv{};
        Mat4ToGxMtx(bm4, bmodel);
        guMtxConcat(view, bmodel, bmv);

        bool tinted = false;
        bool neon_lit = false;
        if (snap.ball.is_frozen) {
            SetTevTint(145, 232, 255, 255);
            tinted = true;
        } else if (snap.heatseeker.active) {
            const Vec3 col = HeatseekerNeonColor(snap.heatseeker);
            // Boost ambient to glowing neon so ball radiates brightly on all sides!
            GX_SetChanAmbColor(GX_COLOR0A0, GXColor{235, 240, 250, 255});
            SetTevTint(FloatToU8(col.x), FloatToU8(col.y), FloatToU8(col.z), 255);
            tinted = true;
            neon_lit = true;
        }

        DrawMesh(snap.ball.is_beach_ball ? beach_ball_dl_ : ball_dl_, bmv, bmv);
        if (tinted) {
            ResetTevTint();
        }
        if (neon_lit) {
            GX_SetChanAmbColor(GX_COLOR0A0, GXColor{115, 124, 142, 255});
        }

        // Freeze 3D crystalline ice-shard cage around the ball
        if (snap.ball.is_frozen && rumble_ice_cage_dl_.list_buf) {
            const Quat ice_q = Quat::FromEuler(0.0f, time_sec * 0.45f, 0.20f);
            const Mat4 ice_m4 = Mat4::FromTransform(snap.ball.pos, ice_q);
            Mtx imodel{}, imv{};
            Mat4ToGxMtx(ice_m4, imodel);
            guMtxConcat(view, imodel, imv);
            DrawMesh(rumble_ice_cage_dl_, imv, imv);
        }
    }

    // 2c. Cars (Blue vs Orange) + Rumble Spikes + Distance-LOD 4 Wheels
    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        const CarState& car = snap.cars[i];
        if (car.is_demolished) {
            continue;
        }
        const Vec3 to_car = car.pos - cam_pos;
        if (to_car.Dot(cam_fwd) < -180.0f) {
            continue;
        }

        const size_t body_idx = static_cast<size_t>(car.body) % cosmetics::NUM_CAR_BODIES;
        const GxDisplayListMesh& body_dl =
            (car.team == Team::Blue) ? car_blue_dls_[body_idx] : car_orange_dls_[body_idx];
        const Mat4 cm4 = Mat4::FromTransform(car.pos, car.orient);
        Mtx cmodel{}, cmv{};
        Mat4ToGxMtx(cm4, cmodel);
        guMtxConcat(view, cmodel, cmv);

        bool car_tinted = false;
        if (car.power_hitter_active) {
            const float pulse = 0.72f + 0.28f * std::sin(time_sec * 16.0f);
            SetTevTint(255, FloatToU8(0.42f * pulse), FloatToU8(0.88f * pulse), 255);
            car_tinted = true;
        } else if (car.disruptor_active) {
            const float pulse = 0.72f + 0.28f * std::sin(time_sec * 20.0f);
            SetTevTint(255, FloatToU8(0.38f * pulse), FloatToU8(0.20f * pulse), 255);
            car_tinted = true;
        }

        DrawMesh(body_dl, cmv, cmv);
        if (car_tinted) {
            ResetTevTint();
        }

        if (car.has_spikes && rumble_spikes_dl_.list_buf) {
            DrawMesh(rumble_spikes_dl_, cmv, cmv);
        }

        // Distance LOD: skip 4 wheel draw calls for cars > 3600 uu away in 3v3
        if (to_car.LengthSq() > 3600.0f * 3600.0f) {
            continue;
        }

        const bool is_octane = (car.body == CarBodyId::Octane);
        const Mat3 basis = car.orient.ToMat3();
        const float fwd_speed = car.vel.Dot(basis.Forward());
        wheel_spin_[i] += (fwd_speed / 12.5f) * dt;
        const Quat spin_q = Quat::FromAxisAngle(Vec3::UnitY(), wheel_spin_[i]);
        constexpr Vec3 kWheelOffsets[4] = {
            { 38.0f,  30.5f, 10.5f},
            { 38.0f, -30.5f, 10.5f},
            {-34.0f,  30.5f, 10.5f},
            {-34.0f, -30.5f, 10.5f}
        };
        for (int w = 0; w < 4; ++w) {
            Vec3 local_off = kWheelOffsets[w];
            Vec3 wheel_scale{1.0f, 1.0f, 1.0f};
            if (is_octane && w >= 2) {
                wheel_scale = {1.16f, 1.18f, 1.16f};
                local_off.z += 2.0f;
                local_off.y = (local_off.y > 0.0f) ? 31.8f : -31.8f;
            }
            const float side_sign = (w % 2 == 0) ? 1.0f : -1.0f;
            const Quat flip_q = (side_sign < 0.0f)
                                    ? Quat::FromAxisAngle(Vec3::UnitZ(), kPi)
                                    : Quat::Identity();
            const Quat wq = car.orient * spin_q * flip_q;
            const Mat4 wm4 = Mat4::FromTransform(car.pos + car.orient.RotateVec(local_off), wq, wheel_scale);
            Mtx wmodel{}, wmv{}, wnrm{};
            Mat4ToGxMtx(wm4, wmodel);
            guMtxConcat(view, wmodel, wmv);
            if (is_octane && w >= 2) {
                MakeRigidNormalMtx(view, wq, wnrm);
                DrawMesh(wheel_dl_, wmv, wnrm);
            } else {
                DrawMesh(wheel_dl_, wmv, wmv);
            }
        }
    }

    // 2d. Rumble 3D Power-Up Tools, Cables, Auras & Instant Animations
    DrawRumbleEffects(snap, match, view, time_sec);

    // 3. Translucent Overlays (Shadows, Ball Ring)
    GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_FALSE);
    GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);

    GX_SetCullMode(GX_CULL_NONE);
    GX_LoadNrmMtxImm(view, GX_PNMTX0);
    if (!hide_ball) {
        const float ball_r = snap.ball.is_beach_ball ? (cfg::BALL_RADIUS * 1.35f) : cfg::BALL_RADIUS;
        const float h_frac = std::clamp(snap.ball.pos.z / 1600.0f, 0.0f, 1.0f);
        const float ring_s = ball_r * (1.05f + 0.25f * h_frac);
        const Mat4 rm4 = Mat4::FromTranslationScale({snap.ball.pos.x, snap.ball.pos.y, 4.0f}, {ring_s, ring_s, 1.0f});
        Mtx rmodel{}, rmv{};
        Mat4ToGxMtx(rm4, rmodel);
        guMtxConcat(view, rmodel, rmv);

        if (snap.heatseeker.active) {
            const Vec3 col = HeatseekerNeonColor(snap.heatseeker);
            SetTevTint(FloatToU8(col.x), FloatToU8(col.y), FloatToU8(col.z), 235);
        } else if (snap.ball.is_beach_ball) {
            SetTevTint(255, 220, 64, 235);
        } else {
            SetTevTint(108, 235, 255, 225);
        }
        GX_LoadPosMtxImm(rmv, GX_PNMTX0);
        GX_CallDispList(ball_ring_dl_.list_buf, ball_ring_dl_.list_size);
        ResetTevTint();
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

    // 3a. Heatseeker Smooth Spherical Additive Neon Glow (2 concentric shells -> zero square edges!)
    if (!hide_ball && snap.heatseeker.active && !snap.ball.is_frozen && halo_sphere_dl_.list_buf) {
        const float k = snap.heatseeker.is_seeking ? std::clamp(snap.heatseeker.intensity, 0.0f, 1.0f) : 0.0f;
        const Vec3 nc = HeatseekerNeonColor(snap.heatseeker);
        const float pulse = 1.0f + 0.05f * std::sin(time_sec * (8.0f + 12.0f * k));
        const u8 hr = FloatToU8(nc.x);
        const u8 hg = FloatToU8(nc.y);
        const u8 hb = FloatToU8(nc.z);
        const u8 inner_a = static_cast<u8>(snap.heatseeker.is_seeking ? (72 + static_cast<int>(48.0f * k)) : 56);
        const u8 outer_a = static_cast<u8>(snap.heatseeker.is_seeking ? (34 + static_cast<int>(30.0f * k)) : 26);

        GX_SetCullMode(GX_CULL_FRONT);
        GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_ONE, GX_LO_CLEAR);
        GX_SetChanCtrl(GX_COLOR0, GX_DISABLE, GX_SRC_REG, GX_SRC_VTX, 0, GX_DF_NONE, GX_AF_NONE);
        GX_SetChanCtrl(GX_ALPHA0, GX_DISABLE, GX_SRC_REG, GX_SRC_VTX, 0, GX_DF_NONE, GX_AF_NONE);

        const float r_inner = cfg::BALL_RADIUS * (1.16f + 0.12f * k) * pulse;
        const float r_outer = cfg::BALL_RADIUS * (1.36f + 0.22f * k) * pulse;
        const float radii[2] = {r_inner, r_outer};
        const u8 alphas[2] = {inner_a, outer_a};
        for (int layer = 0; layer < 2; ++layer) {
            const Mat4 hm4 = Mat4::FromTranslationScale(snap.ball.pos, {radii[layer], radii[layer], radii[layer]});
            Mtx hmodel{}, hmv{};
            Mat4ToGxMtx(hm4, hmodel);
            guMtxConcat(view, hmodel, hmv);
            SetTevTint(hr, hg, hb, alphas[layer]);
            GX_LoadPosMtxImm(hmv, GX_PNMTX0);
            GX_CallDispList(halo_sphere_dl_.list_buf, halo_sphere_dl_.list_size);
        }
        ResetTevTint();
    }

    // 3b. Additive 3D Billboard Particles + Heatseeker Neon Ball Halo
    if (!paused) {
        UpdateParticles(dt);
    }
    RenderParticles(cam, view, snap, hide_ball, time_sec);

    // 4. 2D Orthographic GX HUD & Menu Overlays
    if (menu.screen != WiiMenuScreen::MainMenu) {
        DrawHud(snap, match, human_car_id, cam.IsBallCam(), mode_label);
    }
    if (menu.screen != WiiMenuScreen::None) {
        DrawMenuOverlay(menu, match, time_sec);
    }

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
