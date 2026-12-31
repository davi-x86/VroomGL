#include "ui/menu_hud.hpp"
#include "audio/synth_audio.hpp"
#include "core/constants.hpp"
#include "game/training_packs.hpp"
#include "ui/procedural_art.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace rl {

const char* MenuHud::ModeName(GameMode m) noexcept {
    switch (m) {
    case GameMode::Soccar: return "SOCCAR";
    case GameMode::Heatseeker: return "HEATSEEKER";
    case GameMode::Rumble: return "RUMBLE";
    case GameMode::BeachBall: return "BEACH BALL";
    case GameMode::FreePlay: return "FREE PLAY";
    case GameMode::TrainingPack: return "TRAINING PACK";
    }
    return "SOCCAR";
}

const char* MenuHud::SplitLayoutName(uint8_t num_players, SplitScreenLayout layout) noexcept {
    if (num_players <= 1u) return "FULLSCREEN";
    if (num_players == 2u) {
        return (layout == SplitScreenLayout::Vertical) ? "VERTICAL (L/R)" : "HORIZONTAL (T/B)";
    }
    if (num_players == 3u) {
        return (layout == SplitScreenLayout::Vertical) ? "2 TOP + 1 BOT" : "1 TOP + 2 BOT";
    }
    return "2x2 GRID";
}

const char* MenuHud::LocalTeamSplitName(LocalTeamSplit split) noexcept {
    return (split == LocalTeamSplit::Coop) ? "CO-OP (SAME TEAM)" : "VERSUS (BLUE VS ORG)";
}

const char* MenuHud::TrainingBoostModeName(TrainingBoostMode m) noexcept {
    switch (m) {
    case TrainingBoostMode::Unlimited:  return "UNLIMITED";
    case TrainingBoostMode::Standard:   return "STANDARD (PADS)";
    case TrainingBoostMode::AutoRefill: return "AUTO-REFILL";
    }
    return "UNLIMITED";
}

const char* MenuHud::DifficultyName(BotDifficulty d) noexcept {
    switch (d) {
    case BotDifficulty::Bronze: return "BRONZE";
    case BotDifficulty::Silver: return "SILVER";
    case BotDifficulty::Gold: return "GOLD";
    case BotDifficulty::Platinum: return "PLATINUM";
    case BotDifficulty::Diamond: return "DIAMOND";
    case BotDifficulty::Champion: return "CHAMPION";
    case BotDifficulty::GrandChampion: return "GRAND CHAMP";
    case BotDifficulty::SSL: return "SSL";
    case BotDifficulty::NeuralPro: return "NEURAL PRO";
    case BotDifficulty::Neural: return "NEURAL SSL";
    }
    return "GOLD";
}

const char* MenuHud::RumbleItemName(RumbleItem item) noexcept {
    switch (item) {
    case RumbleItem::None: return "RECHARGING";
    case RumbleItem::Plunger: return "PLUNGER";
    case RumbleItem::GrapplingHook: return "GRAPPLING HOOK";
    case RumbleItem::Haymaker: return "HAYMAKER";
    case RumbleItem::Spikes: return "SPIKES";
    case RumbleItem::Magnetizer: return "MAGNETIZER";
    case RumbleItem::Freeze: return "FREEZE";
    case RumbleItem::Swapper: return "SWAPPER";
    case RumbleItem::Disruptor: return "DISRUPTOR";
    case RumbleItem::Boot: return "BOOT";
    case RumbleItem::PowerHitter: return "POWER HITTER";
    }
    return "NONE";
}

const char* MenuHud::RumbleItemShort(RumbleItem item) noexcept {
    switch (item) {
    case RumbleItem::None: return "--";
    case RumbleItem::Plunger: return "PLG";
    case RumbleItem::GrapplingHook: return "HK";
    case RumbleItem::Haymaker: return "HAY";
    case RumbleItem::Spikes: return "SPK";
    case RumbleItem::Magnetizer: return "MAG";
    case RumbleItem::Freeze: return "FRZ";
    case RumbleItem::Swapper: return "SWP";
    case RumbleItem::Disruptor: return "DIS";
    case RumbleItem::Boot: return "BOT";
    case RumbleItem::PowerHitter: return "PWR";
    }
    return "--";
}

namespace {

Vec3 RumbleItemAccentColor(RumbleItem item) noexcept {
    switch (item) {
    case RumbleItem::Haymaker:      return {0.96f, 0.22f, 0.14f}; // Red / Dark Orange
    case RumbleItem::Boot:          return {0.82f, 0.44f, 0.16f}; // Brown / Dark Orange
    case RumbleItem::Plunger:       return {0.82f, 0.26f, 0.96f}; // Purple / Magenta
    case RumbleItem::GrapplingHook: return {0.28f, 0.72f, 1.00f}; // Blue / Silver
    case RumbleItem::Magnetizer:    return {1.00f, 0.74f, 0.16f}; // Yellow / Orange
    case RumbleItem::Freeze:        return {0.42f, 0.92f, 1.00f}; // Light Blue / Cyan
    case RumbleItem::Swapper:       return {0.20f, 0.94f, 0.56f}; // Green / Teal
    case RumbleItem::Disruptor:     return {1.00f, 0.34f, 0.12f}; // Orange / Red
    case RumbleItem::PowerHitter:   return {1.00f, 0.26f, 0.78f}; // Pink / Magenta
    case RumbleItem::Spikes:        return {0.78f, 0.84f, 0.94f}; // Silver / Grey
    case RumbleItem::None:          return {0.44f, 0.52f, 0.64f};
    }
    return {0.44f, 0.52f, 0.64f};
}

} // namespace

const char* MenuHud::CarDisplayName(const MatchState& match, int8_t car_id) noexcept {
    if (car_id >= 0 && car_id < static_cast<int8_t>(cfg::MAX_CARS)) {
        const char* s = match.car_names[static_cast<size_t>(car_id)].data();
        if (s && s[0] != '\0') {
            return s;
        }
    }
    return "BOT";
}

std::vector<ScoreboardRow> MenuHud::BuildScoreboardRows(const PhysicsSnapshot& snap,
                                                        const MatchState& match) {
    std::vector<ScoreboardRow> rows;
    const uint8_t count = std::min<uint8_t>(snap.num_cars, cfg::MAX_CARS);
    rows.reserve(count);
    for (uint8_t i = 0; i < count; ++i) {
        const CarState& car = snap.cars[i];
        ScoreboardRow row{};
        row.car_id = car.id;
        row.team = car.team;
        row.is_bot = !car.is_human;
        row.name = match.car_names[i];
        row.goals = car.goals;
        row.shots = car.shots;
        row.saves = car.saves;
        row.demos = car.demos;
        rows.push_back(row);
    }
    std::stable_sort(rows.begin(), rows.end(), [](const ScoreboardRow& a, const ScoreboardRow& b) {
        if (a.team != b.team) {
            return a.team == Team::Blue;
        }
        if (a.goals != b.goals) {
            return a.goals > b.goals;
        }
        const int32_t a_contrib = a.shots + a.saves;
        const int32_t b_contrib = b.shots + b.saves;
        if (a_contrib != b_contrib) {
            return a_contrib > b_contrib;
        }
        return a.car_id < b.car_id;
    });
    return rows;
}

namespace {

Vec3 DifficultyColor(BotDifficulty d) noexcept {
    switch (d) {
    case BotDifficulty::Bronze:        return {0.82f, 0.50f, 0.24f};
    case BotDifficulty::Silver:        return {0.80f, 0.84f, 0.90f};
    case BotDifficulty::Gold:          return {1.00f, 0.82f, 0.24f};
    case BotDifficulty::Platinum:      return {0.32f, 0.88f, 0.96f};
    case BotDifficulty::Diamond:       return {0.26f, 0.62f, 1.00f};
    case BotDifficulty::Champion:      return {0.78f, 0.36f, 1.00f};
    case BotDifficulty::GrandChampion: return {1.00f, 0.28f, 0.32f};
    case BotDifficulty::SSL:           return {1.00f, 0.96f, 0.78f};
    case BotDifficulty::NeuralPro:     return {0.10f, 0.98f, 0.88f};
    case BotDifficulty::Neural:        return {0.96f, 0.42f, 1.00f};
    }
    return {1.00f, 0.82f, 0.24f};
}

Vec3 ModeColor(GameMode m) noexcept {
    switch (m) {
    case GameMode::Soccar:       return {0.24f, 0.78f, 1.00f};
    case GameMode::Heatseeker:   return {1.00f, 0.38f, 0.72f};
    case GameMode::Rumble:       return {1.00f, 0.72f, 0.20f};
    case GameMode::BeachBall:    return {1.00f, 0.86f, 0.22f};
    case GameMode::FreePlay:     return {0.22f, 0.92f, 0.62f};
    case GameMode::TrainingPack: return {0.96f, 0.72f, 0.24f};
    }
    return {0.24f, 0.78f, 1.00f};
}

const char* CalloutTitle(PlayCalloutType type) noexcept {
    switch (type) {
    case PlayCalloutType::EpicSave:   return "EPIC SAVE!";
    case PlayCalloutType::Save:       return "SAVE!";
    case PlayCalloutType::ShotOnGoal: return "SHOT ON GOAL!";
    case PlayCalloutType::Assist:     return "ASSIST!";
    case PlayCalloutType::Goal:       return "GOAL!";
    case PlayCalloutType::ClearBall:  return "CLEAR BALL!";
    case PlayCalloutType::CenterBall: return "CENTER BALL!";
    case PlayCalloutType::AerialHit:  return "AERIAL HIT!";
    case PlayCalloutType::FirstTouch: return "FIRST TOUCH!";
    case PlayCalloutType::Demolition: return "DEMOLITION!";
    case PlayCalloutType::None:       return "";
    }
    return "";
}

Vec3 CalloutAccentColor(PlayCalloutType type) noexcept {
    switch (type) {
    case PlayCalloutType::EpicSave:   return {0.22f, 0.94f, 1.00f};
    case PlayCalloutType::Save:       return {0.34f, 0.78f, 1.00f};
    case PlayCalloutType::ShotOnGoal: return {1.00f, 0.62f, 0.18f};
    case PlayCalloutType::Assist:     return {0.28f, 0.96f, 0.64f};
    case PlayCalloutType::Goal:       return {1.00f, 0.90f, 0.24f};
    case PlayCalloutType::ClearBall:  return {0.56f, 0.88f, 1.00f};
    case PlayCalloutType::CenterBall: return {1.00f, 0.82f, 0.34f};
    case PlayCalloutType::AerialHit:  return {0.58f, 0.78f, 1.00f};
    case PlayCalloutType::FirstTouch: return {1.00f, 0.84f, 0.26f};
    case PlayCalloutType::Demolition: return {1.00f, 0.42f, 0.16f};
    case PlayCalloutType::None:       return {0.80f, 0.86f, 0.94f};
    }
    return {0.80f, 0.86f, 0.94f};
}

constexpr float kFooterHeight = 34.0f;
constexpr float kSkewPanel = 0.165f; // ~9.4 deg arcade/sports slant
constexpr float kSkewCard  = 0.155f; // ~8.8 deg card slant
constexpr float kSkewRow   = 0.175f; // ~9.9 deg row/button slant
constexpr float kSkewPill  = 0.190f; // ~10.8 deg pill/badge slant

inline float EaseOutCubic(float t) noexcept {
    const float u = 1.0f - std::clamp(t, 0.0f, 1.0f);
    return 1.0f - u * u * u;
}

inline float SmoothStep(float t) noexcept {
    const float c = std::clamp(t, 0.0f, 1.0f);
    return c * c * (3.0f - 2.0f * c);
}

inline float SafeMarginX(float w) noexcept {
    return std::clamp(w * 0.032f, 24.0f, 44.0f);
}

inline float FitTextScale(const char* text, float max_w, float desired_scale, float min_scale = 0.72f) noexcept {
    if (!text || text[0] == '\0' || max_w <= 8.0f) {
        return desired_scale;
    }
    const float w_des = BitmapFont::MeasureWidth(text, desired_scale);
    if (w_des <= max_w || w_des <= 1e-4f) {
        return desired_scale;
    }
    return std::max(min_scale, desired_scale * (max_w / w_des));
}

inline void DrawScreenScrim(BitmapFont& font, float w, float h, float alpha = 0.62f) {
    font.DrawRect(0.0f, 0.0f, w, h, 0.015f, 0.030f, 0.065f, alpha);
    font.Flush();
}

inline void DrawGlassPanel(SdfUiRenderer& sdf, float x, float y, float pw, float ph,
                           float ar, float ag, float ab, float bg_alpha = 0.93f,
                           float skew_x = 0.0f, float chamfer = 12.0f) noexcept {
    sdf.DrawChamferBox(x, y, pw, ph, chamfer, skew_x,
                       {0.055f, 0.095f, 0.175f, bg_alpha},
                       {0.024f, 0.045f, 0.092f, bg_alpha},
                       {ar, ag, ab, 0.84f}, 1.6f, 6.0f);
    sdf.DrawChamferBox(x + 6.0f, y, std::max(12.0f, pw - 12.0f), 4.0f, 2.0f, skew_x,
                       {ar, ag, ab, 0.98f}, {ar * 0.85f, ag * 0.85f, ab * 0.85f, 0.98f},
                       {ar, ag, ab, 0.0f}, 0.0f, 3.0f);
}

inline void DrawUnifiedHeaderBar(SdfUiRenderer& sdf, BitmapFont& font, float x, float y, float w,
                                 const char* title, const char* subtitle,
                                 float ar, float ag, float ab,
                                 const char* right_badge = nullptr,
                                 ProceduralArt::VectorIcon icon = ProceduralArt::VectorIcon::Arrow) {
    const float hh = 58.0f;
    sdf.DrawChamferBox(x, y, w, hh, 10.0f, kSkewCard,
                       {0.060f, 0.105f, 0.190f, 0.94f},
                       {0.028f, 0.052f, 0.102f, 0.94f},
                       {ar, ag, ab, 0.72f}, 1.5f, 5.0f);
    sdf.DrawChamferBox(x + 2.0f, y + 6.0f, 6.0f, hh - 12.0f, 2.0f, kSkewCard,
                       {ar, ag, ab, 1.0f}, {ar * 0.8f, ag * 0.8f, ab * 0.8f, 1.0f},
                       {ar, ag, ab, 0.0f}, 0.0f, 4.0f);

    float badge_w = 0.0f;
    float badge_x = x + w - 16.0f;
    float badge_y = y + 16.0f;
    float badge_sc = 1.05f;
    if (right_badge && right_badge[0] != '\0') {
        badge_sc = FitTextScale(right_badge, w * 0.36f, 1.05f, 0.80f);
        badge_w = BitmapFont::MeasureWidth(right_badge, badge_sc) + 26.0f;
        badge_x = x + w - badge_w - 16.0f;
        sdf.DrawChamferBox(badge_x, badge_y, badge_w, 26.0f, 6.0f, kSkewPill,
                           {0.08f, 0.14f, 0.24f, 0.96f},
                           {0.04f, 0.08f, 0.15f, 0.96f},
                           {ar, ag, ab, 0.85f}, 1.2f, 3.0f);
    }
    sdf.Flush(&font);

    ProceduralArt::DrawVectorIcon(font, icon, x + 28.0f, y + hh * 0.5f, 22.0f, ar, ag, ab, 0.98f);
    font.DrawText(x + 48.0f, y + 10.0f, 2.05f, title, 0.98f, 0.99f, 1.0f, 1.0f);
    if (subtitle && subtitle[0] != '\0') {
        const float max_sub_w = w - 290.0f;
        const float sc = FitTextScale(subtitle, std::max(140.0f, max_sub_w), 1.04f, 0.78f);
        font.DrawText(x + 48.0f, y + 36.0f, sc, subtitle,
                      ar * 0.65f + 0.35f, ag * 0.65f + 0.35f, ab * 0.65f + 0.35f, 0.94f);
    }
    if (right_badge && right_badge[0] != '\0') {
        font.DrawTextCentered(badge_x + badge_w * 0.5f, badge_y + 8.0f, badge_sc,
                              right_badge, 0.90f, 0.96f, 1.0f, 0.98f);
    }
    font.Flush();
}

inline void DrawRadialBoostGauge(SdfUiRenderer& sdf, BitmapFont& font,
                                 float cx, float cy, float radius,
                                 float boost_val, bool is_supersonic,
                                 bool unlimited, float time_sec, float scale) noexcept {
    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kStartAng = 2.6179939f;  // 150 deg (bottom-left)
    constexpr float kTotalSweep = 4.1887902f; // 240 deg clockwise to 30 deg (bottom-right)

    const float clamped = std::clamp(boost_val, 0.0f, cfg::CAR_BOOST_MAX);
    const float fill = unlimited ? 1.0f : (clamped / cfg::CAR_BOOST_MAX);
    const float pulse = 0.5f + 0.5f * std::sin(time_sec * 9.5f);
    const bool near_zero = (!unlimited && clamped <= 15.0f);
    const bool near_full = (!unlimited && clamped >= 92.0f);

    // Dynamic color shift & pulse near 0 and 100 boost
    SdfColor arc_top{0.18f, 0.86f, 1.00f, 1.0f};
    SdfColor arc_bot{1.00f, 0.66f, 0.14f, 1.0f};
    SdfColor arc_glow{0.24f, 0.86f, 1.00f, 0.90f};
    float glow_w = 4.0f * scale;

    if (near_zero) {
        const float p = 0.65f + 0.35f * pulse;
        arc_top = {1.00f, 0.28f * p, 0.20f, 1.0f};
        arc_bot = {0.86f, 0.10f, 0.14f, 1.0f};
        arc_glow = {1.00f, 0.24f, 0.18f, 0.70f + 0.30f * pulse};
        glow_w = (5.0f + 5.0f * pulse) * scale;
    } else if (is_supersonic || unlimited) {
        arc_top = {0.26f, 0.98f, 1.00f, 1.0f};
        arc_bot = {0.14f, 0.68f, 1.00f, 1.0f};
        arc_glow = {0.28f, 0.96f, 1.00f, 0.85f + 0.15f * pulse};
        glow_w = (6.0f + 4.0f * pulse) * scale;
    } else if (near_full) {
        arc_top = {1.00f, 0.94f, 0.36f, 1.0f};
        arc_bot = {1.00f, 0.62f, 0.12f, 1.0f};
        arc_glow = {1.00f, 0.84f, 0.24f, 0.78f + 0.22f * pulse};
        glow_w = (6.0f + 5.0f * pulse) * scale;
    } else {
        // Smooth cyan -> gold shift with boost level
        arc_top = {0.16f + 0.68f * fill, 0.82f + 0.10f * fill, 1.00f - 0.62f * fill, 1.0f};
        arc_bot = {0.14f + 0.84f * fill, 0.56f + 0.10f * fill, 0.92f - 0.76f * fill, 1.0f};
        arc_glow = arc_top;
        arc_glow.a = 0.72f;
    }

    const float disc_r = radius + 12.0f * scale;
    const float track_thick = 11.5f * scale;

    // Circular backing disc (via full 2*pi thick arc or rounded box)
    sdf.DrawRoundedBox(cx - disc_r, cy - disc_r, disc_r * 2.0f, disc_r * 2.0f,
                       disc_r, 0.0f,
                       {0.055f, 0.090f, 0.155f, 0.88f},
                       {0.022f, 0.040f, 0.078f, 0.92f},
                       arc_glow, 1.5f, near_zero || near_full || is_supersonic ? glow_w : 3.5f * scale);

    // Background arc track (240 deg)
    sdf.DrawArc(cx, cy, radius, track_thick, kStartAng, kTotalSweep,
                {0.12f, 0.16f, 0.24f, 0.94f},
                {0.08f, 0.11f, 0.18f, 0.94f},
                {0.28f, 0.42f, 0.62f, 0.35f}, 0.8f, 0.0f);

    // Active boost fill arc
    if (fill > 0.005f) {
        const float active_sweep = std::max(0.04f, kTotalSweep * fill);
        sdf.DrawArc(cx, cy, radius, track_thick, kStartAng, active_sweep,
                    arc_top, arc_bot, arc_glow, 0.6f, glow_w);
    } else if (near_zero) {
        // Subtle pulsing empty warning arc
        sdf.DrawArc(cx, cy, radius, track_thick * 0.55f, kStartAng, kTotalSweep,
                    {0.65f, 0.14f, 0.14f, 0.28f + 0.24f * pulse},
                    {0.45f, 0.08f, 0.10f, 0.28f + 0.24f * pulse},
                    arc_glow, 0.0f, glow_w * 0.6f);
    }

    // Vector Boost / Alert icon & crisp readout inside gauge
    if (near_zero) {
        ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Alert,
                                      cx, cy - 21.0f * scale, 15.0f * scale,
                                      1.00f, 0.36f, 0.28f, 0.65f + 0.35f * pulse);
    } else {
        ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Boost,
                                      cx, cy - 21.0f * scale, 15.0f * scale,
                                      arc_top.r, arc_top.g, arc_top.b, 0.98f);
    }

    char num_buf[16]{};
    if (unlimited) {
        std::snprintf(num_buf, sizeof(num_buf), "INF");
    } else {
        std::snprintf(num_buf, sizeof(num_buf), "%.0f", clamped);
    }
    const float num_sc = 2.65f * scale;
    font.DrawTextCentered(cx, cy - 9.0f * scale, num_sc, num_buf,
                          near_zero ? 1.00f : (is_supersonic ? 0.48f : 1.00f),
                          near_zero ? (0.42f + 0.25f * pulse) : (is_supersonic ? 0.98f : 0.94f),
                          near_zero ? 0.34f : (is_supersonic ? 1.00f : 0.72f), 1.0f);

    const char* sub = is_supersonic ? "SUPER" : (unlimited ? "UNLIM" : (near_zero ? "LOW" : "BOOST"));
    font.DrawTextCentered(cx, cy + 20.0f * scale, 0.98f * scale, sub,
                          arc_top.r * 0.85f + 0.15f,
                          arc_top.g * 0.85f + 0.15f,
                          arc_top.b * 0.85f + 0.15f, 0.96f);
    (void)kPi;
}

Vec3 WheelPreviewColor(WheelStyle style) noexcept {
    switch (style) {
    case WheelStyle::Classic:     return {0.72f, 0.76f, 0.82f};
    case WheelStyle::Sport5Spoke: return {0.90f, 0.92f, 0.96f};
    case WheelStyle::NeonRing:    return {0.18f, 0.94f, 1.00f};
    case WheelStyle::GoldAlloy:   return {1.00f, 0.80f, 0.22f};
    case WheelStyle::CyberBlade:  return {0.78f, 0.34f, 1.00f};
    case WheelStyle::CrimsonRim:  return {0.98f, 0.22f, 0.26f};
    }
    return {0.72f, 0.76f, 0.82f};
}

Vec3 BoostPreviewColor(BoostStyle style) noexcept {
    switch (style) {
    case BoostStyle::Standard:   return {1.00f, 0.62f, 0.14f};
    case BoostStyle::PlasmaBlue: return {0.20f, 0.78f, 1.00f};
    case BoostStyle::Emerald:    return {0.22f, 0.94f, 0.50f};
    case BoostStyle::Inferno:    return {1.00f, 0.28f, 0.12f};
    case BoostStyle::Rainbow:    return {0.96f, 0.44f, 0.86f};
    case BoostStyle::Frost:      return {0.68f, 0.92f, 1.00f};
    case BoostStyle::DarkMatter: return {0.68f, 0.22f, 0.98f};
    }
    return {1.00f, 0.62f, 0.14f};
}

} // namespace

MenuHud::~MenuHud() {
    ShutdownGL();
}

void MenuHud::ShutdownGL() noexcept {
    sdf_ui_.ShutdownGL();
}

void MenuHud::OpenMainMenu() noexcept {
    screen_ = MenuScreen::MainHome;
    selected_row_ = 0;
}

void MenuHud::OpenPauseMenu() noexcept {
    screen_ = MenuScreen::PauseMenu;
    selected_row_ = 0;
}

void MenuHud::OpenGarage(MenuScreen return_to) noexcept {
    garage_return_screen_ = return_to;
    screen_ = MenuScreen::Garage;
    selected_row_ = 0;
}

void MenuHud::OpenPlayHub() noexcept {
    screen_ = MenuScreen::PlayHub;
    selected_row_ = 0;
}

void MenuHud::OpenSeasonHub() noexcept {
    screen_ = MenuScreen::SeasonHub;
    season_creating_new_ = false;
    selected_row_ = 0;
}

void MenuHud::OpenLanLobby() noexcept {
    screen_ = MenuScreen::LanLobby;
    selected_row_ = 0;
}

void MenuHud::OpenPreMatchCarBuilder(uint8_t num_players,
                                     LocalTeamSplit split,
                                     uint8_t team_size,
                                     bool is_season,
                                     MenuScreen return_to) noexcept {
    builder_num_players_ = std::clamp<uint8_t>(num_players, 2u, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
    builder_team_split_ = is_season ? LocalTeamSplit::Coop : split;
    builder_team_size_ = std::clamp<uint8_t>(team_size, 1u, 3u);
    if (builder_team_split_ == LocalTeamSplit::Coop) {
        const uint8_t min_ts = (builder_num_players_ <= 3u) ? builder_num_players_ : 2u;
        builder_team_size_ = std::max(builder_team_size_, min_ts);
    } else {
        const uint8_t min_ts = static_cast<uint8_t>((builder_num_players_ + 1u) / 2u);
        builder_team_size_ = std::max(builder_team_size_, min_ts);
    }
    builder_is_season_ = is_season;
    builder_return_screen_ = return_to;
    builder_timer_ = kPreMatchBuilderDurationSec;
    builder_selected_row_.fill(0);
    builder_ready_.fill(false);

    uint8_t blue_used = 0;
    for (uint8_t p = 0; p < cfg::MAX_LOCAL_PLAYERS; ++p) {
        const bool is_blue = (builder_team_split_ == LocalTeamSplit::Coop)
                                 ? (blue_used < builder_team_size_)
                                 : ((p % 2u) == 0u);
        if (is_blue) ++blue_used;
        builder_teams_[p] = is_blue ? Team::Blue : Team::Orange;
    }

    screen_ = MenuScreen::PreMatchCarBuilder;
    selected_row_ = 0;
}

std::array<MenuHud::UiRect, 6> MenuHud::ComputePlayHubCardRects(int win_w, int win_h) noexcept {
    const float w = static_cast<float>(std::max(640, win_w));
    const float h = static_cast<float>(std::max(480, win_h));
    const float margin_x = SafeMarginX(w);
    const float gw = std::clamp(w - margin_x * 2.0f, 580.0f, 1140.0f);
    const float gx = (w - gw) * 0.5f;

    const float header_bottom = 86.0f;
    const float back_h = 38.0f;
    const float footer_top = h - kFooterHeight;
    const float avail_top = header_bottom + 14.0f;
    const float avail_bot = footer_top - back_h - 26.0f;
    const float avail_h = std::max(240.0f, avail_bot - avail_top);

    const float gap_x = (gw < 760.0f) ? 16.0f : 26.0f;
    const float gap_y = (avail_h < 300.0f) ? 14.0f : 22.0f;
    const float card_w = (gw - gap_x * 2.0f) / 3.0f;
    const float card_h = std::clamp((avail_h - gap_y) * 0.5f, 114.0f, 168.0f);
    const float total_grid_h = card_h * 2.0f + gap_y;
    const float grid_y0 = avail_top + std::max(0.0f, (avail_h - total_grid_h) * 0.42f);

    std::array<UiRect, 6> rects{};
    for (int i = 0; i < 6; ++i) {
        const int col = i % 3;
        const int row = i / 3;
        rects[static_cast<size_t>(i)] = UiRect{
            gx + static_cast<float>(col) * (card_w + gap_x),
            grid_y0 + static_cast<float>(row) * (card_h + gap_y),
            card_w,
            card_h
        };
    }
    return rects;
}

std::array<MenuHud::UiRect, cfg::MAX_LOCAL_PLAYERS> MenuHud::ComputeBuilderPanelRects(
    int win_w, int win_h, uint8_t num_players) noexcept {
    const float w = static_cast<float>(std::max(640, win_w));
    const float h = static_cast<float>(std::max(480, win_h));
    const uint8_t np = std::clamp<uint8_t>(num_players, 2u, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
    const float margin_x = SafeMarginX(w);
    const float max_w = (np == 2u) ? 1240.0f : 1360.0f;
    const float total_w = std::clamp(w - margin_x * 2.0f, 590.0f, max_w);
    const float x0 = (w - total_w) * 0.5f;
    const float y0 = 104.0f;
    const float avail_h = std::max(300.0f, (h - kFooterHeight - 12.0f) - y0);

    std::array<UiRect, cfg::MAX_LOCAL_PLAYERS> rects{};
    if (np == 2u) {
        const float gap = 18.0f;
        const float pw = (total_w - gap) * 0.5f;
        rects[0] = UiRect{x0, y0, pw, avail_h};
        rects[1] = UiRect{x0 + pw + gap, y0, pw, avail_h};
    } else if (np == 3u) {
        const float gap = 14.0f;
        const float pw = (total_w - gap * 2.0f) / 3.0f;
        for (uint8_t p = 0; p < 3u; ++p) {
            rects[p] = UiRect{x0 + static_cast<float>(p) * (pw + gap), y0, pw, avail_h};
        }
    } else {
        const float gx = 16.0f;
        const float gy = 12.0f;
        const float pw = (total_w - gx) * 0.5f;
        const float ph = (avail_h - gy) * 0.5f;
        rects[0] = UiRect{x0, y0, pw, ph};
        rects[1] = UiRect{x0 + pw + gx, y0, pw, ph};
        rects[2] = UiRect{x0, y0 + ph + gy, pw, ph};
        rects[3] = UiRect{x0 + pw + gx, y0 + ph + gy, pw, ph};
    }
    return rects;
}

std::array<ViewportRect, cfg::MAX_LOCAL_PLAYERS> MenuHud::ComputeBuilderPreviewViewports(
    int win_w, int win_h, uint8_t num_players) noexcept {
    const uint8_t np = std::clamp<uint8_t>(num_players, 2u, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
    const auto panels = ComputeBuilderPanelRects(win_w, win_h, np);
    std::array<ViewportRect, cfg::MAX_LOCAL_PLAYERS> vps{};
    for (uint8_t p = 0; p < np; ++p) {
        const UiRect& pr = panels[p];
        const bool compact = (pr.h < 330.0f);
        const float pad_x = compact ? 10.0f : 14.0f;
        const float hdr_h = compact ? 28.0f : 34.0f;
        const float prev_x = pr.x + pad_x + 2.0f;
        const float prev_y = pr.y + hdr_h + (compact ? 7.0f : 11.0f) + 2.0f;
        const float prev_w = std::max(40.0f, pr.w - pad_x * 2.0f - 4.0f);
        const float prev_h = compact
                                 ? std::clamp(pr.h * 0.25f, 56.0f, 84.0f)
                                 : std::clamp(pr.h * 0.27f, 114.0f, 166.0f);
        vps[p] = ViewportRect{
            static_cast<int>(std::round(prev_x)),
            static_cast<int>(std::round(prev_y)),
            static_cast<int>(std::round(prev_w)),
            static_cast<int>(std::round(prev_h))
        };
    }
    return vps;
}

bool MenuHud::AllBuilderPlayersReady() const noexcept {
    const uint8_t np = std::clamp<uint8_t>(builder_num_players_, 2u, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
    for (uint8_t p = 0; p < np; ++p) {
        if (!builder_ready_[p]) {
            return false;
        }
    }
    return true;
}

void MenuHud::ApplyBuilderRowDelta(uint8_t player_idx, int row, int delta,
                                   UserSettings& settings, const DecalManager* decals,
                                   int decal_count) noexcept {
    if (player_idx >= cfg::MAX_LOCAL_PLAYERS || delta == 0) {
        return;
    }
    CarLoadout& lo = settings.player_loadouts[player_idx];
    const Team team = builder_teams_[player_idx];
    switch (row) {
    case 0: {
        const int n = static_cast<int>(cosmetics::NUM_CAR_BODIES);
        lo.body = static_cast<CarBodyId>((static_cast<int>(lo.body) + n + delta) % n);
        break;
    }
    case 1: {
        if (team == Team::Blue) {
            const int n = static_cast<int>(cosmetics::NUM_BLUE_COLORS);
            lo.blue_primary_idx = static_cast<uint8_t>((lo.blue_primary_idx + n + delta) % n);
        } else {
            const int n = static_cast<int>(cosmetics::NUM_ORANGE_COLORS);
            lo.orange_primary_idx = static_cast<uint8_t>((lo.orange_primary_idx + n + delta) % n);
        }
        break;
    }
    case 2: {
        const int n = static_cast<int>(cosmetics::NUM_ACCENT_COLORS);
        lo.accent_idx = static_cast<uint8_t>((lo.accent_idx + n + delta) % n);
        break;
    }
    case 3: {
        const int n = static_cast<int>(cosmetics::NUM_WHEEL_STYLES);
        lo.wheels = static_cast<WheelStyle>((static_cast<int>(lo.wheels) + n + delta) % n);
        break;
    }
    case 4: {
        const int n = static_cast<int>(cosmetics::NUM_BOOST_STYLES);
        lo.boost = static_cast<BoostStyle>((static_cast<int>(lo.boost) + n + delta) % n);
        break;
    }
    case 5: {
        const int total_decals = std::max(1, (decals && decals->Count() > 0) ? decals->Count() : decal_count);
        lo.decal_index = static_cast<int16_t>((lo.decal_index + total_decals + delta) % total_decals);
        lo.custom_decal_name.fill('\0');
        if (decals && lo.decal_index >= 0 && lo.decal_index < decals->Count()) {
            const DecalEntry& de = decals->Get(lo.decal_index);
            if (de.is_custom && !de.filename.empty()) {
                const size_t n = std::min(lo.custom_decal_name.size() - 1, de.filename.size());
                std::memcpy(lo.custom_decal_name.data(), de.filename.data(), n);
            }
        }
        break;
    }
    default:
        break;
    }
    if (player_idx == 0u) {
        settings.loadout = lo;
    }
}

MenuAction MenuHud::StepPreMatchBuilderHeadless(
    float dt,
    const std::array<InputManager::PlayerMenuInput, cfg::MAX_LOCAL_PLAYERS>& inputs,
    UserSettings& settings,
    int decal_count) noexcept {
    if (screen_ != MenuScreen::PreMatchCarBuilder) {
        return MenuAction::None;
    }
    // Keep P1 synced with Garage loadout on entry/step
    settings.player_loadouts[0] = settings.loadout;

    const uint8_t np = std::clamp<uint8_t>(builder_num_players_, 2u, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
    for (uint8_t p = 0; p < np; ++p) {
        const auto& in = inputs[p];
        if (in.back && builder_ready_[p]) {
            builder_ready_[p] = false;
            continue;
        }
        if (builder_ready_[p]) {
            if (in.confirm) {
                builder_ready_[p] = false;
            }
            continue;
        }
        if (in.up) {
            builder_selected_row_[p] = (builder_selected_row_[p] + kBuilderNumRows - 1) % kBuilderNumRows;
        }
        if (in.down) {
            builder_selected_row_[p] = (builder_selected_row_[p] + 1) % kBuilderNumRows;
        }
        int delta = 0;
        if (in.right) delta = 1;
        else if (in.left) delta = -1;
        if (delta != 0 && builder_selected_row_[p] < 6) {
            ApplyBuilderRowDelta(p, builder_selected_row_[p], delta, settings, nullptr, decal_count);
        }
        if (in.confirm) {
            if (builder_selected_row_[p] == 6) {
                builder_ready_[p] = true;
            } else {
                ApplyBuilderRowDelta(p, builder_selected_row_[p], 1, settings, nullptr, decal_count);
            }
        }
    }

    builder_timer_ = std::max(0.0f, builder_timer_ - std::max(0.0f, dt));
    settings.loadout = settings.player_loadouts[0];

    if (builder_timer_ <= 0.0f || AllBuilderPlayersReady()) {
        return builder_is_season_ ? MenuAction::StartSeasonMatch : MenuAction::StartMatch;
    }
    return MenuAction::None;
}

void MenuHud::HandleBackPressed(bool in_active_match) noexcept {
    switch (screen_) {
    case MenuScreen::None:
        if (in_active_match) {
            OpenPauseMenu();
        }
        break;
    case MenuScreen::MainHome:
        break;
    case MenuScreen::PlayHub:
    case MenuScreen::Credits:
        screen_ = MenuScreen::MainHome;
        selected_row_ = 0;
        break;
    case MenuScreen::PlaySetup:
    case MenuScreen::LocalPartySetup:
    case MenuScreen::ArcadeHub:
    case MenuScreen::LanLobby:
        screen_ = MenuScreen::PlayHub;
        selected_row_ = 0;
        break;
    case MenuScreen::SeasonHub:
        if (season_creating_new_) {
            season_creating_new_ = false;
            selected_row_ = 0;
        } else {
            screen_ = MenuScreen::PlayHub;
            selected_row_ = 3;
        }
        break;
    case MenuScreen::TrainingHub:
        screen_ = training_return_screen_;
        selected_row_ = (training_return_screen_ == MenuScreen::PlayHub) ? 5 : 2;
        break;
    case MenuScreen::FreePlaySetup:
        screen_ = freeplay_return_screen_;
        selected_row_ = (freeplay_return_screen_ == MenuScreen::PlayHub) ? 4 : 0;
        break;
    case MenuScreen::Options:
        screen_ = options_return_screen_;
        selected_row_ = 0;
        break;
    case MenuScreen::Controls:
        screen_ = controls_return_screen_;
        selected_row_ = 0;
        break;
    case MenuScreen::Garage:
        screen_ = garage_return_screen_;
        selected_row_ = 0;
        break;
    case MenuScreen::PreMatchCarBuilder:
        screen_ = builder_return_screen_;
        selected_row_ = 0;
        break;
    case MenuScreen::PauseMenu:
        if (in_active_match) {
            CloseMenu();
        } else {
            OpenMainMenu();
        }
        break;
    }
}

void MenuHud::CloseMenu() noexcept {
    screen_ = MenuScreen::None;
}

void MenuHud::SetGarageToast(const std::string& msg, float duration_sec) {
    garage_toast_ = msg;
    garage_toast_timer_ = duration_sec;
}

void MenuHud::PlayUiSfx(UiSound sound) const noexcept {
    if (ui_audio_ != nullptr) {
        ui_audio_->TriggerUi(sound);
    }
}

MenuAction MenuHud::UpdateAndDrawMenu(BitmapFont& font,
                                      int win_w, int win_h,
                                      InputManager& input,
                                      UserSettings& settings,
                                      const MatchConfig& current_match_cfg,
                                      const MatchState& current_match_state,
                                      const DecalManager* decals,
                                      float dt,
                                      SynthAudio* audio,
                                      SeasonState* season,
                                      LanSession* lan) {
    ui_audio_ = audio;
    active_controller_type_ = input.ActiveControllerType();
    const float clamped_dt = std::clamp(dt, 0.0f, 0.1f);
    last_dt_ = clamped_dt;
    anim_time_ += clamped_dt;
    screen_fade_ = std::min(1.0f, screen_fade_ + clamped_dt / 0.20f);
    if (screen_ == MenuScreen::None) {
        return MenuAction::None;
    }
    font.Flush();
    sdf_ui_.BeginFrame(win_w, win_h);
    const MenuScreen prev_screen = screen_;
    const int prev_row = selected_row_;
    MenuAction act = MenuAction::None;
    switch (screen_) {
    case MenuScreen::MainHome:
        act = HandleMainHomeMenu(font, win_w, win_h, input, settings, decals);
        break;
    case MenuScreen::PlayHub:
        act = HandlePlayHubMenu(font, win_w, win_h, input, settings, decals, season);
        break;
    case MenuScreen::LocalPartySetup:
        act = HandleLocalPartyMenu(font, win_w, win_h, input, settings);
        break;
    case MenuScreen::ArcadeHub:
        act = HandleArcadeHubMenu(font, win_w, win_h, input, settings);
        break;
    case MenuScreen::SeasonHub:
        act = HandleSeasonHubMenu(font, win_w, win_h, input, settings, season);
        break;
    case MenuScreen::LanLobby:
        act = HandleLanLobbyMenu(font, win_w, win_h, input, settings, lan);
        break;
    case MenuScreen::TrainingHub:
        act = HandleTrainingHubMenu(font, win_w, win_h, input, settings, decals);
        break;
    case MenuScreen::FreePlaySetup:
        act = HandleFreePlaySetupMenu(font, win_w, win_h, input, settings, decals);
        break;
    case MenuScreen::PlaySetup:
        act = HandlePlaySetupMenu(font, win_w, win_h, input, settings);
        break;
    case MenuScreen::Options:
        act = HandleOptionsMenu(font, win_w, win_h, input, settings);
        break;
    case MenuScreen::PauseMenu:
        act = HandlePauseMenu(font, win_w, win_h, input, settings, current_match_cfg, current_match_state);
        break;
    case MenuScreen::Controls:
        act = HandleControlsMenu(font, win_w, win_h, input, settings);
        break;
    case MenuScreen::Garage:
        act = HandleGarageMenu(font, win_w, win_h, input, settings, decals, dt);
        break;
    case MenuScreen::Credits:
        act = HandleCreditsMenu(font, win_w, win_h, input, settings, decals);
        break;
    case MenuScreen::PreMatchCarBuilder:
        act = HandlePreMatchCarBuilderMenu(font, win_w, win_h, input, settings, decals, dt);
        break;
    case MenuScreen::None:
        break;
    }
    last_mx_ = static_cast<float>(input.MouseX());
    last_my_ = static_cast<float>(input.MouseY());
    if (screen_ != prev_screen) {
        show_more_options_ = false;
        screen_fade_ = 0.0f;
    } else if (selected_row_ != prev_row) {
        PlayUiSfx(UiSound::Hover);
    }

    // Smooth console-style screen fade-in transition (~0.20s easeOutCubic)
    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (screen_fade_ < 1.0f) {
        const float ease = EaseOutCubic(screen_fade_);
        const float fade_alpha = (1.0f - ease) * 0.55f;
        font.DrawRect(0.0f, 0.0f, static_cast<float>(win_w), static_cast<float>(win_h),
                      0.01f, 0.02f, 0.05f, fade_alpha);
        font.Flush();
    }
    sdf_ui_.EndFrame(&font);
    return act;
}

void MenuHud::StartLoadingScreen(ArenaTheme theme, GameMode mode, uint8_t team_size,
                                 uint8_t local_players, bool is_season,
                                 uint8_t season_round) noexcept {
    loading_active_ = true;
    loading_timer_ = 0.0f;
    loading_theme_ = theme;
    loading_mode_ = mode;
    loading_team_size_ = std::max<uint8_t>(1u, team_size);
    loading_local_players_ = std::max<uint8_t>(1u, local_players);
    loading_is_season_ = is_season;
    loading_season_round_ = season_round;
    loading_tip_idx_ = static_cast<uint8_t>((loading_tip_idx_ + 1u) % 6u);
}

void MenuHud::DrawLoadingScreen(BitmapFont& font, int win_w, int win_h, float dt) noexcept {
    if (!loading_active_) {
        return;
    }
    constexpr float kLoadDuration = 1.05f;
    constexpr float kFadeOutStart = 0.80f;
    loading_timer_ += std::clamp(dt, 0.0f, 0.05f);
    if (loading_timer_ >= kLoadDuration) {
        loading_active_ = false;
        loading_timer_ = 0.0f;
        return;
    }

    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);
    const float progress = std::clamp(loading_timer_ / kFadeOutStart, 0.0f, 1.0f);
    float alpha = 1.0f;
    if (loading_timer_ > kFadeOutStart) {
        const float f = (loading_timer_ - kFadeOutStart) / (kLoadDuration - kFadeOutStart);
        alpha = std::clamp(1.0f - SmoothStep(f), 0.0f, 1.0f);
    }

    font.Flush();
    sdf_ui_.BeginFrame(win_w, win_h);

    // Full dark console backdrop with diagonal Blue / Orange team accents
    font.DrawRect(0.0f, 0.0f, w, h, 0.02f, 0.04f, 0.08f, 0.96f * alpha);
    const float stripe_w = w * 0.24f;
    font.DrawTriangle(0.0f, 0.0f, stripe_w, 0.0f, 0.0f, h, 0.08f, 0.48f, 0.92f, 0.22f * alpha);
    font.DrawTriangle(w, 0.0f, w - stripe_w, h, w, h, 0.98f, 0.48f, 0.12f, 0.22f * alpha);
    font.Flush();

    const cosmetics::ArenaPalette apal = cosmetics::GetArenaPalette(loading_theme_);
    const float arena_y = h * 0.34f;
    const float vs_y = arena_y + 84.0f;

    // Skewed chamfered VS card & progress bar in SDF
    const float card_w = std::clamp(w * 0.44f, 340.0f, 540.0f);
    sdf_ui_.DrawChamferBox(w * 0.5f - card_w * 0.5f, arena_y - 22.0f, card_w, 138.0f, 14.0f, kSkewPanel,
                           {0.055f, 0.095f, 0.175f, 0.88f * alpha},
                           {0.025f, 0.045f, 0.090f, 0.92f * alpha},
                           {apal.ui_accent.x, apal.ui_accent.y, apal.ui_accent.z, 0.78f * alpha}, 1.8f, 8.0f * alpha);

    // Skewed BLUE vs ORANGE team pills
    sdf_ui_.DrawChamferBox(w * 0.5f - 142.0f, vs_y - 7.0f, 114.0f, 28.0f, 7.0f, kSkewPill,
                           {0.10f, 0.42f, 0.88f, 0.86f * alpha}, {0.06f, 0.24f, 0.56f, 0.86f * alpha},
                           {0.34f, 0.82f, 1.00f, 0.90f * alpha}, 1.3f, 4.0f * alpha);
    sdf_ui_.DrawChamferBox(w * 0.5f + 28.0f, vs_y - 7.0f, 114.0f, 28.0f, 7.0f, kSkewPill,
                           {0.92f, 0.42f, 0.10f, 0.86f * alpha}, {0.62f, 0.24f, 0.06f, 0.86f * alpha},
                           {1.00f, 0.72f, 0.28f, 0.90f * alpha}, 1.3f, 4.0f * alpha);

    // Progress bar + animated eased sheen
    const float bar_w = std::clamp(w * 0.36f, 260.0f, 460.0f);
    const float bar_h = 11.0f;
    const float bar_x = (w - bar_w) * 0.5f;
    const float bar_y = h * 0.66f;
    const float eased = EaseOutCubic(progress);
    const float fill_w = std::max(8.0f, bar_w * eased);
    sdf_ui_.DrawChamferBox(bar_x, bar_y, bar_w, bar_h, 4.0f, kSkewRow,
                           {0.08f, 0.12f, 0.20f, 0.92f * alpha},
                           {0.05f, 0.08f, 0.14f, 0.92f * alpha},
                           {0.36f, 0.62f, 0.90f, 0.65f * alpha}, 1.2f, 2.0f * alpha);
    sdf_ui_.DrawChamferBox(bar_x, bar_y, fill_w, bar_h, 4.0f, kSkewRow,
                           {0.22f, 0.90f, 1.00f, alpha},
                           {0.10f, 0.58f, 0.94f, alpha},
                           {0.68f, 0.96f, 1.00f, 0.90f * alpha}, 1.0f, 6.0f * alpha);

    // Tip pill
    static constexpr const char* kTips[6] = {
        "TIP: HOLD POWERSLIDE ON LANDINGS TO KEEP MOMENTUM",
        "TIP: DOUBLE JUMP + BOOST FOR FASTER AERIALS",
        "TIP: PRESS C TO TOGGLE BALL CAM ANYTIME",
        "TIP: FRONT-FLIP AT SUPERSONIC TO SAVE BOOST",
        "TIP: ROTATE BACK POST ON DEFENSE TO COVER THE NET",
        "TIP: TRY 2P-4P LOCAL PARTY FOR THE 60S CAR BUILDER"
    };
    const char* tip = kTips[loading_tip_idx_ % 6u];
    const float tsc = FitTextScale(tip, w * 0.80f, 1.05f, 0.80f);
    const float tip_w = BitmapFont::MeasureWidth(tip, tsc) + 52.0f;
    sdf_ui_.DrawChamferBox(w * 0.5f - tip_w * 0.5f, h - 64.0f, tip_w, 30.0f, 8.0f, kSkewRow,
                           {0.05f, 0.09f, 0.16f, 0.90f * alpha},
                           {0.03f, 0.05f, 0.10f, 0.90f * alpha},
                           {0.30f, 0.60f, 0.88f, 0.55f * alpha}, 1.1f, 2.0f * alpha);
    sdf_ui_.Flush(nullptr);

    // Arena title & mode subtitle
    const char* arena_name = cosmetics::ArenaThemeName(loading_theme_);
    const float arena_sc = FitTextScale(arena_name, w * 0.78f, 3.45f, 2.10f);
    font.DrawTextCentered(w * 0.5f, arena_y + 3.0f, arena_sc, arena_name, 0.0f, 0.0f, 0.0f, 0.70f * alpha);
    font.DrawTextCentered(w * 0.5f, arena_y, arena_sc, arena_name, 0.98f, 0.99f, 1.00f, alpha);

    char mode_line[96]{};
    if (loading_is_season_) {
        std::snprintf(mode_line, sizeof(mode_line), "SEASON LEAGUE  //  ROUND %u  //  %uv%u",
                      static_cast<unsigned>(loading_season_round_),
                      static_cast<unsigned>(loading_team_size_),
                      static_cast<unsigned>(loading_team_size_));
    } else if (loading_local_players_ > 1u) {
        std::snprintf(mode_line, sizeof(mode_line), "%s  //  %uv%u  //  %uP SPLITSCREEN",
                      ModeName(loading_mode_),
                      static_cast<unsigned>(loading_team_size_),
                      static_cast<unsigned>(loading_team_size_),
                      static_cast<unsigned>(loading_local_players_));
    } else {
        std::snprintf(mode_line, sizeof(mode_line), "%s  //  %uv%u",
                      ModeName(loading_mode_),
                      static_cast<unsigned>(loading_team_size_),
                      static_cast<unsigned>(loading_team_size_));
    }
    const float msc = FitTextScale(mode_line, w * 0.74f, 1.40f, 1.00f);
    font.DrawTextCentered(w * 0.5f, arena_y + 44.0f, msc, mode_line,
                          apal.ui_accent.x, apal.ui_accent.y, apal.ui_accent.z, 0.98f * alpha);

    // Matchup badge text
    font.DrawTextCentered(w * 0.5f - 85.0f, vs_y + 1.0f, 1.48f, "BLUE", 0.96f, 0.99f, 1.00f, alpha);
    font.DrawTextCentered(w * 0.5f, vs_y + 2.0f, 1.25f, "VS", 0.84f, 0.90f, 0.98f, 0.92f * alpha);
    font.DrawTextCentered(w * 0.5f + 85.0f, vs_y + 1.0f, 1.48f, "ORANGE", 1.00f, 0.97f, 0.92f, alpha);

    // Spinning vector boost indicator next to "LOADING..."
    const float spin_cx = w * 0.5f - 54.0f;
    const float spin_cy = bar_y - 22.0f;
    ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Boost, spin_cx, spin_cy,
                                  16.0f + 2.0f * std::sin(loading_timer_ * 10.0f),
                                  0.26f, 0.90f, 1.00f, alpha);
    font.DrawText(w * 0.5f - 34.0f, spin_cy - 6.0f, 1.15f, "LOADING...", 0.86f, 0.94f, 1.00f, 0.96f * alpha);

    ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Arrow,
                                  w * 0.5f - tip_w * 0.5f + 18.0f, h - 49.0f, 13.0f,
                                  0.26f, 0.86f, 1.00f, alpha);
    font.DrawTextCentered(w * 0.5f + 8.0f, h - 54.0f, tsc, tip, 0.72f, 0.86f, 0.96f, 0.94f * alpha);
    font.Flush();
    sdf_ui_.EndFrame(&font);
}

void MenuHud::DrawMainTitleAndCarBadge(BitmapFont& font, float w, float h,
                                       const UserSettings& settings, const DecalManager* decals,
                                       bool show_team_toggle, int click_x, int click_y,
                                       bool clicked, float mx, float my) {
    // Subtle left gradient vignette so menu text pops without hiding the sunlit 3D car & stadium
    font.DrawRect(0.0f, 0.0f, std::min(480.0f, w * 0.42f), h, 0.02f, 0.04f, 0.09f, 0.48f);
    font.DrawRect(0.0f, 0.0f, std::min(360.0f, w * 0.30f), h, 0.015f, 0.03f, 0.07f, 0.34f);

    // Top-left hero title emblem
    const float lx = 34.0f;
    const float ly = 34.0f;
    // Angled dual team accent bars (Blue & Gold/Orange)
    font.DrawTriangle(lx + 4.0f, ly, lx + 11.0f, ly, lx + 7.0f, ly + 64.0f, 0.16f, 0.72f, 1.00f, 0.98f);
    font.DrawTriangle(lx + 4.0f, ly, lx + 7.0f, ly + 64.0f, lx, ly + 64.0f, 0.16f, 0.72f, 1.00f, 0.98f);
    font.DrawTriangle(lx + 14.0f, ly + 6.0f, lx + 18.0f, ly + 6.0f, lx + 14.0f, ly + 64.0f, 0.98f, 0.72f, 0.22f, 0.95f);
    font.DrawTriangle(lx + 14.0f, ly + 6.0f, lx + 14.0f, ly + 64.0f, lx + 10.0f, ly + 64.0f, 0.98f, 0.72f, 0.22f, 0.95f);
    font.Flush();

    const cosmetics::ArenaPalette apal = cosmetics::GetArenaPalette(settings.arena_theme);
    char badge_txt[64]{};
    std::snprintf(badge_txt, sizeof(badge_txt), "%s  //  C++20", cosmetics::ArenaThemeName(settings.arena_theme));
    const float badge_w = std::max(250.0f, BitmapFont::MeasureWidth(badge_txt, 1.35f) + 28.0f);
    sdf_ui_.DrawChamferBox(lx + 21.0f, ly + 36.0f, badge_w, 24.0f, 6.0f, kSkewPill,
                           {0.07f, 0.13f, 0.22f, 0.88f}, {0.03f, 0.06f, 0.12f, 0.88f},
                           {apal.ui_accent.x, apal.ui_accent.y, apal.ui_accent.z, 0.86f}, 1.3f, 3.0f);

    // Bottom-right Car Showcase Card (skewed chamfered plate)
    const float card_w = 316.0f;
    const float card_h = show_team_toggle ? 96.0f : 70.0f;
    const float cx = w - card_w - 24.0f;
    const float cy = h - card_h - 48.0f;
    const bool is_blue = (garage_preview_team_ == Team::Blue);
    const float tr = is_blue ? 0.18f : 1.00f;
    const float tg = is_blue ? 0.68f : 0.54f;
    const float tb = is_blue ? 1.00f : 0.14f;

    DrawGlassPanel(sdf_ui_, cx, cy, card_w, card_h, tr, tg, tb, 0.84f, kSkewCard, 10.0f);
    Rect team_btn{cx + 14.0f, cy + 60.0f, card_w - 28.0f, 24.0f};
    const bool hov = show_team_toggle && team_btn.Contains(mx, my);
    if (show_team_toggle) {
        sdf_ui_.DrawChamferBox(team_btn.x, team_btn.y, team_btn.w, team_btn.h, 6.0f, kSkewRow,
                               {hov ? tr : tr * 0.45f, hov ? tg : tg * 0.45f, hov ? tb : tb * 0.45f, hov ? 0.94f : 0.68f},
                               {hov ? tr * 0.7f : tr * 0.28f, hov ? tg * 0.7f : tg * 0.28f, hov ? tb * 0.7f : tb * 0.28f, hov ? 0.94f : 0.68f},
                               {tr, tg, tb, 0.95f}, 1.3f, hov ? 6.0f : 0.0f);
    }
    sdf_ui_.Flush(nullptr);

    font.DrawText(lx + 24.0f, ly + 4.0f, 3.3f, "vroomGL", 0.02f, 0.04f, 0.08f, 0.75f);
    font.DrawText(lx + 21.0f, ly + 1.0f, 3.3f, "vroomGL", 0.96f, 0.98f, 1.00f, 1.00f);
    font.DrawText(lx + 32.0f, ly + 42.0f, 1.35f, badge_txt, apal.ui_accent.x, apal.ui_accent.y, apal.ui_accent.z, 1.00f);

    const CarLoadout& lo = settings.loadout;
    font.DrawText(cx + 18.0f, cy + 12.0f, 1.95f, cosmetics::BodyName(lo.body), 0.98f, 0.99f, 1.0f, 1.0f);
    const char* dname = (decals && lo.decal_index >= 0 && lo.decal_index < decals->Count())
                            ? decals->Get(lo.decal_index).display_name.c_str()
                            : "NONE";
    char sub[96]{};
    std::snprintf(sub, sizeof(sub), "%s  //  %s", cosmetics::FinishName(lo.finish), dname);
    font.DrawText(cx + 18.0f, cy + 38.0f, 1.15f, sub, 0.72f, 0.86f, 0.98f, 0.95f);

    if (show_team_toggle) {
        font.DrawTextCentered(team_btn.x + team_btn.w * 0.5f, team_btn.y + 6.0f, 1.15f,
                              is_blue ? "SHOWCASE: BLUE TEAM  (CLICK TO SWAP)"
                                      : "SHOWCASE: ORANGE TEAM  (CLICK TO SWAP)",
                              1.0f, 1.0f, 1.0f, 1.0f);
        if (clicked && team_btn.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
            garage_preview_team_ = is_blue ? Team::Orange : Team::Blue;
            PlayUiSfx(UiSound::Toggle);
        }
    }
    font.Flush();
}

void MenuHud::DrawFooterBar(BitmapFont& font, float w, float h, const char* hint_left) {
    const float bar_h = kFooterHeight;
    const float by = h - bar_h;
    const float cy = by + bar_h * 0.5f;
    font.Flush();
    sdf_ui_.DrawChamferBox(0.0f, by, w, bar_h, 0.0f, 0.0f,
                           {0.032f, 0.056f, 0.105f, 0.94f},
                           {0.018f, 0.032f, 0.062f, 0.96f},
                           {0.24f, 0.62f, 0.96f, 0.52f}, 1.2f, 0.0f);
    sdf_ui_.DrawChamferBox(0.0f, by, w, 2.0f, 0.0f, 0.0f,
                           {0.24f, 0.64f, 0.98f, 0.80f}, {0.24f, 0.64f, 0.98f, 0.80f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f);
    sdf_ui_.Flush(nullptr);

    if (active_controller_type_ != ControllerType::None) {
        const bool is_nintendo = (active_controller_type_ == ControllerType::Nintendo);
        const GamepadGlyph g_confirm = is_nintendo ? GamepadGlyph::East : GamepadGlyph::South;
        const GamepadGlyph g_back = is_nintendo ? GamepadGlyph::South : GamepadGlyph::East;

        float x = 22.0f;
        ProceduralArt::DrawControllerGlyph(font, active_controller_type_, GamepadGlyph::DPad, x, cy, 18.0f, 1.0f);
        x += 16.0f;
        font.DrawText(x, by + 11.0f, 1.08f, "NAVIGATE", 0.80f, 0.89f, 0.98f, 0.95f);
        x += BitmapFont::MeasureWidth("NAVIGATE", 1.08f) + 20.0f;

        ProceduralArt::DrawControllerGlyph(font, active_controller_type_, g_confirm, x, cy, 18.0f, 1.0f);
        x += 16.0f;
        font.DrawText(x, by + 11.0f, 1.08f, "SELECT", 0.80f, 0.89f, 0.98f, 0.95f);
        x += BitmapFont::MeasureWidth("SELECT", 1.08f) + 20.0f;

        ProceduralArt::DrawControllerGlyph(font, active_controller_type_, g_back, x, cy, 18.0f, 1.0f);
        x += 16.0f;
        font.DrawText(x, by + 11.0f, 1.08f, "BACK", 0.80f, 0.89f, 0.98f, 0.95f);
        x += BitmapFont::MeasureWidth("BACK", 1.08f) + 22.0f;

        if (x < w - 340.0f) {
            font.DrawText(x, by + 11.0f, 1.00f, "|  MOUSE / CLICK ALSO ACTIVE", 0.56f, 0.72f, 0.86f, 0.88f);
        }

        char pad_badge[64]{};
        std::snprintf(pad_badge, sizeof(pad_badge), "PAD: %s  //  120 HZ",
                      InputManager::ControllerTypeName(active_controller_type_));
        const float rw = BitmapFont::MeasureWidth(pad_badge, 1.05f);
        ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Controller,
                                      w - rw - 36.0f, cy, 15.0f, 0.42f, 0.92f, 0.76f, 0.95f);
        font.DrawText(w - rw - 20.0f, by + 11.0f, 1.05f, pad_badge, 0.42f, 0.92f, 0.76f, 0.95f);
    } else {
        const char* right_txt = "MOUSE + KB  //  GAMEPAD READY";
        const float rw = BitmapFont::MeasureWidth(right_txt, 1.02f);
        const float max_left_w = std::max(240.0f, w - rw - 64.0f);
        const float lsc = FitTextScale(hint_left, max_left_w, 1.08f, 0.78f);
        font.DrawText(20.0f, by + 11.0f, lsc, hint_left, 0.74f, 0.84f, 0.94f, 0.92f);
        ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Controller,
                                      w - rw - 36.0f, cy, 14.0f, 0.52f, 0.78f, 0.96f, 0.90f);
        font.DrawText(w - rw - 20.0f, by + 11.0f, 1.02f, right_txt, 0.52f, 0.74f, 0.90f, 0.90f);
    }
    font.Flush();
}

MenuAction MenuHud::HandleMainHomeMenu(BitmapFont& font, int win_w, int win_h,
                                       InputManager& input, UserSettings& settings,
                                       const DecalManager* /*decals*/) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);

    constexpr int kNumItems = 6; // 0=PLAY, 1=GARAGE, 2=TRAINING, 3=OPTIONS, 4=CREDITS, 5=QUIT
    selected_row_ = std::clamp(selected_row_, 0, kNumItems - 1);
    if (input.ConsumeMenuUp()) {
        selected_row_ = (selected_row_ + kNumItems - 1) % kNumItems;
    }
    if (input.ConsumeMenuDown()) {
        selected_row_ = (selected_row_ + 1) % kNumItems;
    }

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const bool confirm_edge = input.ConsumeMenuConfirm();
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);

    const float margin_x = SafeMarginX(w);
    const float bw = std::clamp(w * 0.27f, 290.0f, 366.0f);
    const float enter_shift = (1.0f - EaseOutCubic(screen_fade_)) * -22.0f;

    // 1. Sleek single angled left vignette leaving the right ~64% wide open for the live 3D car & stadium
    const float scrim_w = margin_x + bw + 44.0f;
    const float slant = 58.0f;
    font.DrawRect(0.0f, 0.0f, scrim_w, h, 0.02f, 0.04f, 0.09f, 0.62f);
    font.DrawTriangle(scrim_w, 0.0f, scrim_w + slant, 0.0f, scrim_w, h, 0.02f, 0.04f, 0.09f, 0.62f);
    font.DrawTriangle(scrim_w + slant, 0.0f, scrim_w + slant + 2.5f, 0.0f, scrim_w, h, 0.16f, 0.76f, 1.00f, 0.45f);
    font.DrawTriangle(scrim_w + slant + 2.5f, 0.0f, scrim_w + 2.5f, h, scrim_w, h, 0.16f, 0.76f, 1.00f, 0.45f);

    // 2. Bold Console Title Emblem (top-left)
    const float lx = margin_x + enter_shift;
    const float ly = std::clamp(h * 0.055f, 26.0f, 48.0f);
    const float emblem_h = 62.0f;

    font.DrawTriangle(lx + 4.0f, ly, lx + 11.0f, ly, lx + 7.0f, ly + emblem_h, 0.16f, 0.76f, 1.00f, 0.98f);
    font.DrawTriangle(lx + 4.0f, ly, lx + 7.0f, ly + emblem_h, lx, ly + emblem_h, 0.16f, 0.76f, 1.00f, 0.98f);
    font.DrawTriangle(lx + 14.0f, ly + 8.0f, lx + 18.0f, ly + 8.0f, lx + 14.0f, ly + emblem_h, 1.00f, 0.68f, 0.18f, 0.95f);
    font.DrawTriangle(lx + 14.0f, ly + 8.0f, lx + 14.0f, ly + emblem_h, lx + 10.0f, ly + emblem_h, 1.00f, 0.68f, 0.18f, 0.95f);
    font.Flush();

    const cosmetics::ArenaPalette apal = cosmetics::GetArenaPalette(settings.arena_theme);
    char edition_txt[64]{};
    std::snprintf(edition_txt, sizeof(edition_txt), "ARENA EDITION  //  %s",
                  cosmetics::ArenaThemeName(settings.arena_theme));

    // 3. Top-Right Skewed Status Pill (car + clickable Blue/Orange swap + connected pads)
    const bool is_blue = (garage_preview_team_ == Team::Blue);
    const float tr = is_blue ? 0.18f : 1.00f;
    const float tg = is_blue ? 0.72f : 0.56f;
    const float tb = is_blue ? 1.00f : 0.16f;
    char pill_txt[96]{};
    const int n_pads = input.ConnectedControllerCount();
    if (n_pads > 0) {
        std::snprintf(pill_txt, sizeof(pill_txt), "%s  |  %s  |  %d PAD%s",
                      cosmetics::BodyName(settings.loadout.body),
                      is_blue ? "BLUE" : "ORANGE",
                      n_pads, (n_pads == 1) ? "" : "S");
    } else {
        std::snprintf(pill_txt, sizeof(pill_txt), "%s  |  %s  |  %s",
                      cosmetics::BodyName(settings.loadout.body),
                      is_blue ? "BLUE" : "ORANGE",
                      ModeName(settings.last_mode));
    }
    const float psc = FitTextScale(pill_txt, w * 0.40f, 1.04f, 0.80f);
    const float pill_w = BitmapFont::MeasureWidth(pill_txt, psc) + 52.0f;
    const float pill_h = 32.0f;
    const float pill_x = w - margin_x - pill_w;
    const float pill_y = ly + 4.0f;
    Rect pill_r{pill_x, pill_y, pill_w, pill_h};
    const bool pill_hov = pill_r.Contains(mx, my);

    sdf_ui_.DrawChamferBox(pill_x, pill_y, pill_w, pill_h, 7.0f, kSkewPill,
                           {pill_hov ? 0.09f : 0.05f, pill_hov ? 0.15f : 0.09f, pill_hov ? 0.25f : 0.16f, 0.90f},
                           {0.03f, 0.05f, 0.10f, 0.90f},
                           {pill_hov ? tr : 0.36f, pill_hov ? tg : 0.56f, pill_hov ? tb : 0.80f, pill_hov ? 0.96f : 0.56f},
                           1.3f, pill_hov ? 6.0f : 2.0f);
    sdf_ui_.DrawChamferBox(pill_x + 3.0f, pill_y + 4.0f, 5.0f, pill_h - 8.0f, 2.0f, kSkewPill,
                           {tr, tg, tb, 1.0f}, {tr * 0.8f, tg * 0.8f, tb * 0.8f, 1.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f);

    if (clicked && pill_r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
        garage_preview_team_ = is_blue ? Team::Orange : Team::Blue;
        PlayUiSfx(UiSound::Toggle);
    }

    // 4. Vertical Hero Menu Column: Skewed PLAY CTA + clean Secondary Stack
    const float menu_top = ly + emblem_h + std::clamp(h * 0.055f, 24.0f, 52.0f);
    const float menu_bot = h - kFooterHeight - std::clamp(h * 0.045f, 20.0f, 44.0f);
    const float avail_h = std::max(270.0f, menu_bot - menu_top);

    const float hero_h = std::clamp(avail_h * 0.21f, 58.0f, 76.0f);
    const float hero_gap = std::clamp(avail_h * 0.045f, 12.0f, 20.0f);
    const float sec_gap = std::clamp(avail_h * 0.022f, 6.0f, 11.0f);
    const float sec_h = std::clamp((avail_h - hero_h - hero_gap - sec_gap * 4.0f) / 5.0f, 36.0f, 48.0f);
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.2f);

    char play_sub[64]{};
    if (settings.local_players > 1u) {
        std::snprintf(play_sub, sizeof(play_sub), "%s %uv%u  //  %uP SPLITSCREEN",
                      ModeName(settings.last_mode),
                      settings.last_team_size, settings.last_team_size,
                      static_cast<unsigned>(settings.local_players));
    } else {
        std::snprintf(play_sub, sizeof(play_sub), "%s %uv%u  //  %s",
                      ModeName(settings.last_mode),
                      settings.last_team_size, settings.last_team_size,
                      DifficultyName(settings.last_difficulty));
    }

    struct HomeItem {
        const char* title;
        float ar, ag, ab;
        ProceduralArt::VectorIcon icon;
    };
    static constexpr std::array<HomeItem, kNumItems> kItems = {{
        {"PLAY",     0.14f, 0.78f, 1.00f, ProceduralArt::VectorIcon::Boost},
        {"GARAGE",   1.00f, 0.62f, 0.18f, ProceduralArt::VectorIcon::Arrow},
        {"TRAINING", 0.20f, 0.90f, 0.62f, ProceduralArt::VectorIcon::Trophy},
        {"OPTIONS",  0.56f, 0.68f, 1.00f, ProceduralArt::VectorIcon::Sound},
        {"CREDITS",  0.96f, 0.80f, 0.28f, ProceduralArt::VectorIcon::Controller},
        {"QUIT",     0.92f, 0.30f, 0.32f, ProceduralArt::VectorIcon::Alert},
    }};

    // Queue title & status pill text first
    const float title_sc = FitTextScale("vroomGL", bw + 40.0f, 3.65f, 2.55f);
    font.DrawText(lx + 29.0f, ly + 4.0f, title_sc, "vroomGL", 0.01f, 0.02f, 0.05f, 0.72f);
    font.DrawText(lx + 26.0f, ly + 1.0f, title_sc, "vroomGL", 0.98f, 0.99f, 1.00f, 1.00f);
    const float sub_sc = FitTextScale(edition_txt, bw + 12.0f, 1.12f, 0.84f);
    font.DrawText(lx + 27.0f, ly + 40.0f, sub_sc, edition_txt,
                  apal.ui_accent.x, apal.ui_accent.y, apal.ui_accent.z, 0.96f);
    sdf_ui_.DrawChamferBox(lx + 27.0f, ly + 58.0f, std::min(bw - 24.0f, 230.0f), 2.5f, 1.0f, kSkewRow,
                           {0.16f, 0.76f, 1.00f, 0.80f}, {0.16f, 0.76f, 1.00f, 0.80f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f);

    ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Controller,
                                  pill_x + 22.0f, pill_y + pill_h * 0.5f, 14.0f, tr, tg, tb, 0.95f);
    font.DrawText(pill_x + 36.0f, pill_y + 10.0f, psc, pill_txt, 0.92f, 0.96f, 1.00f, 0.98f);

    float cur_y = menu_top;
    MenuAction ret_act = MenuAction::None;
    bool leave_screen = false;
    for (int i = 0; i < kNumItems; ++i) {
        const bool is_play = (i == 0);
        const bool is_quit = (i == 5);
        const float ih = is_play ? hero_h : sec_h;
        Rect hit{lx, cur_y, bw + 14.0f, ih};
        if (mouse_moved && hit.Contains(mx, my)) {
            selected_row_ = i;
        }
        const bool active = (selected_row_ == i);
        const float target_t = active ? 1.0f : 0.0f;
        const float lerp_k = 1.0f - std::exp(-18.0f * std::max(0.001f, last_dt_));
        home_slide_t_[static_cast<size_t>(i)] += (target_t - home_slide_t_[static_cast<size_t>(i)]) * lerp_k;
        const float slide = EaseOutCubic(home_slide_t_[static_cast<size_t>(i)]) * 12.0f;
        const float rx = lx + slide;
        const float ry = cur_y;
        const auto& it = kItems[static_cast<size_t>(i)];

        if (is_play) {
            sdf_ui_.DrawChamferBox(rx, ry, bw, ih, 11.0f, kSkewRow,
                                   {active ? 0.14f : 0.08f, active ? 0.44f : 0.27f, active ? 0.68f : 0.46f, active ? 0.97f : 0.92f},
                                   {active ? 0.06f : 0.04f, active ? 0.22f : 0.14f, active ? 0.38f : 0.26f, active ? 0.97f : 0.92f},
                                   {active ? 0.68f : it.ar, active ? 0.95f : it.ag, 1.0f, active ? 0.98f : 0.78f},
                                   active ? 2.2f : 1.4f, active ? (10.0f + 4.0f * pulse) : 3.0f);
            sdf_ui_.DrawChamferBox(rx + 2.0f, ry + 6.0f, 6.0f, ih - 12.0f, 2.0f, kSkewRow,
                                   {it.ar, it.ag, it.ab, 1.0f}, {0.10f, 0.56f, 0.92f, 1.0f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 3.0f);

            const float ty = ry + std::max(8.0f, (ih - 38.0f) * 0.42f);
            font.DrawText(rx + 24.0f, ty, active ? 2.55f : 2.35f, it.title, 1.0f, 1.0f, 1.0f, 1.0f);
            const float psub_sc = FitTextScale(play_sub, bw - 74.0f, 1.00f, 0.78f);
            font.DrawText(rx + 24.0f, ty + 27.0f, psub_sc, play_sub,
                          active ? 0.86f : 0.72f, active ? 0.96f : 0.85f, 1.00f, 0.96f);
            ProceduralArt::DrawVectorIcon(font, it.icon, rx + bw - 26.0f, ry + ih * 0.5f,
                                          22.0f, active ? 1.0f : it.ar, active ? 0.98f : it.ag, active ? 0.92f : it.ab, 0.96f);
        } else {
            const float top_r = active ? (0.09f + it.ar * 0.18f) : (is_quit ? 0.05f : 0.06f);
            const float top_g = active ? (0.12f + it.ag * 0.18f) : (is_quit ? 0.07f : 0.09f);
            const float top_b = active ? (0.18f + it.ab * 0.20f) : (is_quit ? 0.11f : 0.16f);
            sdf_ui_.DrawChamferBox(rx, ry, bw, ih, 8.0f, kSkewRow,
                                   {top_r, top_g, top_b, active ? 0.95f : (is_quit ? 0.74f : 0.84f)},
                                   {top_r * 0.58f, top_g * 0.58f, top_b * 0.58f, active ? 0.95f : (is_quit ? 0.74f : 0.84f)},
                                   {active ? it.ar : 0.34f, active ? it.ag : 0.48f, active ? it.ab : 0.66f, active ? 0.92f : 0.34f},
                                   active ? 1.6f : 1.0f, active ? (8.0f + 3.0f * pulse) : 0.0f);
            sdf_ui_.DrawChamferBox(rx + 2.0f, ry + 5.0f, active ? 5.5f : 3.5f, ih - 10.0f, 1.5f, kSkewRow,
                                   {is_quit && !active ? 0.54f : it.ar, is_quit && !active ? 0.34f : it.ag, is_quit && !active ? 0.38f : it.ab, active ? 0.98f : 0.56f},
                                   {it.ar * 0.7f, it.ag * 0.7f, it.ab * 0.7f, active ? 0.98f : 0.46f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

            const float tsc = active ? 1.72f : 1.54f;
            const float ty = ry + (ih - 8.4f * tsc) * 0.5f;
            font.DrawText(rx + 22.0f, ty, tsc, it.title,
                          active ? 1.0f : (is_quit ? 0.74f : 0.88f),
                          active ? 1.0f : (is_quit ? 0.78f : 0.92f),
                          active ? 1.0f : (is_quit ? 0.84f : 0.97f), 1.0f);
            if (active) {
                ProceduralArt::DrawVectorIcon(font, it.icon, rx + bw - 24.0f, ry + ih * 0.5f,
                                              16.0f, it.ar, it.ag, it.ab, 1.0f);
            }
        }

        const bool triggered = !leave_screen &&
                               ((clicked && hit.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                                (active && confirm_edge));
        if (triggered) {
            if (i == 0) {
                PlayUiSfx(UiSound::Select);
                screen_ = MenuScreen::PlayHub;
                selected_row_ = 0;
                leave_screen = true;
            } else if (i == 1) {
                PlayUiSfx(UiSound::Select);
                OpenGarage(MenuScreen::MainHome);
                leave_screen = true;
            } else if (i == 2) {
                PlayUiSfx(UiSound::Select);
                training_return_screen_ = MenuScreen::MainHome;
                screen_ = MenuScreen::TrainingHub;
                selected_row_ = 0;
                leave_screen = true;
            } else if (i == 3) {
                PlayUiSfx(UiSound::Select);
                options_return_screen_ = MenuScreen::MainHome;
                screen_ = MenuScreen::Options;
                selected_row_ = 0;
                leave_screen = true;
            } else if (i == 4) {
                PlayUiSfx(UiSound::Select);
                screen_ = MenuScreen::Credits;
                selected_row_ = 0;
                leave_screen = true;
            } else if (i == 5) {
                PlayUiSfx(UiSound::Back);
                ret_act = MenuAction::QuitApp;
                leave_screen = true;
            }
        }

        cur_y += ih + (is_play ? hero_gap : sec_gap);
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    DrawFooterBar(font, w, h, "[UP/DOWN / MOUSE] NAVIGATE   [ENTER / CLICK] SELECT");
    return ret_act;
}

MenuAction MenuHud::HandleCreditsMenu(BitmapFont& font, int win_w, int win_h,
                                      InputManager& input, UserSettings& settings,
                                      const DecalManager* /*decals*/) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const bool confirm_edge = input.ConsumeMenuConfirm();
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());

    DrawScreenScrim(font, w, h, 0.64f);
    (void)settings;

    const float margin_x = SafeMarginX(w);
    const float pw = std::clamp(w - margin_x * 2.0f, 560.0f, 840.0f);
    const float px = (w - pw) * 0.5f;
    const float hdr_y = 22.0f;
    DrawUnifiedHeaderBar(sdf_ui_, font, px, hdr_y, pw, "CREDITS & LICENSES",
                         "OPEN-SOURCE ACKNOWLEDGEMENTS (SEE THIRD_PARTY_LICENSES.MD)",
                         0.96f, 0.80f, 0.26f, "C++20 // OPENGL 3.3",
                         ProceduralArt::VectorIcon::Trophy);

    const float py = hdr_y + 68.0f + (1.0f - EaseOutCubic(screen_fade_)) * 14.0f;
    const float ph = std::max(320.0f, (h - kFooterHeight - 16.0f) - (hdr_y + 68.0f));
    DrawGlassPanel(sdf_ui_, px, py, pw, ph, 0.96f, 0.80f, 0.26f, 0.94f, 0.0f, 14.0f);

    struct CreditEntry {
        const char* title;
        const char* license;
        const char* desc;
    };
    static constexpr std::array<CreditEntry, 4> kCredits = {{
        {"ROCKETSIM (ZEALANL)", "MIT LICENSE",
         "VEHICLE PHYSICS CONSTANTS, FLIP TORQUE, Z-DAMPING, CAR-BALL EXTRA IMPULSE & POWERSLIDE CURVES"},
        {"SDL2 (SIMPLE DIRECTMEDIA LAYER)", "ZLIB LICENSE",
         "CROSS-PLATFORM WINDOWING, AUDIO DEVICE, AND XBOX / PLAYSTATION / NINTENDO GAMECONTROLLER API"},
        {"OPENGL 3.3 CORE & MESA", "OPEN STANDARD / MIT",
         "LIGHTWEIGHT FORWARD 3D RENDERING PIPELINE TARGETING INTEGRATED GRAPHICS"},
        {"vroomGL (C++20)", "CUSTOM ENGINE",
         "DETERMINISTIC 120 HZ ZERO-ALLOC PHYSICS, PROCEDURAL ARENAS, DECALS & SYNTH AUDIO"},
    }};

    const float back_h = 38.0f;
    const float back_y = py + ph - back_h - 14.0f;
    const float list_y0 = py + 18.0f;
    const float gap = 10.0f;
    const float entry_h = std::clamp(((back_y - 12.0f) - list_y0 - gap * 3.0f) / 4.0f, 64.0f, 92.0f);

    float y = list_y0;
    for (const auto& entry : kCredits) {
        sdf_ui_.DrawChamferBox(px + 18.0f, y, pw - 36.0f, entry_h, 9.0f, kSkewCard * 0.55f,
                               {0.07f, 0.12f, 0.20f, 0.92f},
                               {0.04f, 0.07f, 0.13f, 0.92f},
                               {0.44f, 0.56f, 0.74f, 0.48f}, 1.1f, 0.0f);
        sdf_ui_.DrawChamferBox(px + 18.0f, y + 5.0f, 4.5f, entry_h - 10.0f, 1.5f, kSkewCard * 0.55f,
                               {0.96f, 0.80f, 0.26f, 0.98f}, {0.82f, 0.60f, 0.14f, 0.98f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

        const float lw = BitmapFont::MeasureWidth(entry.license, 0.98f) + 20.0f;
        const float title_max_w = pw - 80.0f - lw;
        const float tsc = FitTextScale(entry.title, title_max_w, 1.45f, 1.05f);
        font.DrawText(px + 34.0f, y + 10.0f, tsc, entry.title, 0.98f, 0.99f, 1.0f, 1.0f);

        sdf_ui_.DrawChamferBox(px + pw - 30.0f - lw, y + 8.0f, lw, 20.0f, 5.0f, kSkewPill,
                               {0.10f, 0.15f, 0.25f, 0.95f}, {0.06f, 0.09f, 0.16f, 0.95f},
                               {0.96f, 0.80f, 0.26f, 0.84f}, 1.1f, 2.0f);
        font.DrawTextCentered(px + pw - 30.0f - lw * 0.5f, y + 13.0f, 0.98f, entry.license,
                              0.96f, 0.82f, 0.32f, 1.0f);

        const float desc_max_w = pw - 72.0f;
        std::string d(entry.desc);
        if (BitmapFont::MeasureWidth(d.c_str(), 0.95f) > desc_max_w && d.size() > 54) {
            size_t cut = d.rfind(' ', std::min<size_t>(d.size() - 1, 68));
            if (cut == std::string::npos) cut = 60;
            const std::string l1 = d.substr(0, cut);
            const std::string l2 = d.substr(cut + 1);
            font.DrawText(px + 34.0f, y + 34.0f, FitTextScale(l1.c_str(), desc_max_w, 0.95f, 0.78f),
                          l1, 0.78f, 0.86f, 0.95f, 0.95f);
            font.DrawText(px + 34.0f, y + 50.0f, FitTextScale(l2.c_str(), desc_max_w, 0.95f, 0.78f),
                          l2, 0.78f, 0.86f, 0.95f, 0.95f);
        } else {
            font.DrawText(px + 34.0f, y + 38.0f, FitTextScale(d.c_str(), desc_max_w, 0.98f, 0.80f),
                          d, 0.78f, 0.86f, 0.95f, 0.95f);
        }
        y += entry_h + gap;
    }

    Rect back_btn{px + 20.0f, back_y, 212.0f, back_h};
    const bool hov = back_btn.Contains(mx, my);
    sdf_ui_.DrawChamferBox(back_btn.x, back_btn.y, back_btn.w, back_btn.h, 8.0f, kSkewRow,
                           {hov ? 0.22f : 0.12f, hov ? 0.34f : 0.18f, hov ? 0.52f : 0.28f, 0.95f},
                           {0.07f, 0.11f, 0.18f, 0.95f},
                           {0.96f, 0.80f, 0.26f, 0.95f}, 1.5f, hov ? 8.0f : 3.0f);
    font.DrawTextCentered(back_btn.x + back_btn.w * 0.5f, back_btn.y + 12.0f, 1.38f, "< BACK TO MAIN MENU", 1.0f, 1.0f, 1.0f, 1.0f);

    sdf_ui_.Flush(nullptr);
    font.Flush();

    if ((clicked && back_btn.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) || confirm_edge) {
        PlayUiSfx(UiSound::Back);
        screen_ = MenuScreen::MainHome;
        selected_row_ = 4;
    }

    DrawFooterBar(font, w, h, "[ENTER / ESC / CLICK] RETURN TO MAIN MENU");
    return MenuAction::None;
}

MenuAction MenuHud::HandleTrainingHubMenu(BitmapFont& font, int win_w, int win_h,
                                          InputManager& input, UserSettings& settings,
                                          const DecalManager* /*decals*/) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const bool confirm_edge = input.ConsumeMenuConfirm();
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);

    const float px = 34.0f;
    const float pw = std::clamp(w * 0.42f, 430.0f, 540.0f);
    DrawUnifiedHeaderBar(sdf_ui_, font, px, 22.0f, pw, "TRAINING",
                         "SELECT A TRAINING PACK OR OPEN SANDBOX",
                         0.18f, 0.90f, 0.60f, "4 DRILLS",
                         ProceduralArt::VectorIcon::Trophy);

    constexpr int kNumRows = 5; // 0=FREE PLAY, 1=STRIKER, 2=GOALIE, 3=AERIAL, 4=BACK
    if (input.ConsumeMenuUp()) {
        selected_row_ = (selected_row_ + kNumRows - 1) % kNumRows;
    }
    if (input.ConsumeMenuDown()) {
        selected_row_ = (selected_row_ + 1) % kNumRows;
    }

    const float py = 92.0f + (1.0f - EaseOutCubic(screen_fade_)) * 12.0f;
    const float ph = std::min(532.0f, h - kFooterHeight - 92.0f - 14.0f);

    DrawGlassPanel(sdf_ui_, px, py, pw, ph, 0.18f, 0.90f, 0.60f, 0.93f, 0.0f, 14.0f);

    struct PackCardInfo {
        const char* title;
        const char* badge;
        const char* desc;
        float ar, ag, ab;
    };

    char fp_badge[48]{};
    std::snprintf(fp_badge, sizeof(fp_badge), "%s BOOST", TrainingBoostModeName(settings.freeplay.boost_mode));
    char striker_badge[32]{};
    std::snprintf(striker_badge, sizeof(striker_badge), "%u SHOTS",
                  static_cast<unsigned>(GetTrainingShotCount(TrainingPackCategory::Striker)));
    char goalie_badge[32]{};
    std::snprintf(goalie_badge, sizeof(goalie_badge), "%u SHOTS",
                  static_cast<unsigned>(GetTrainingShotCount(TrainingPackCategory::Goalie)));
    char aerial_badge[32]{};
    std::snprintf(aerial_badge, sizeof(aerial_badge), "%u SHOTS",
                  static_cast<unsigned>(GetTrainingShotCount(TrainingPackCategory::Aerial)));
    char ad_badge[32]{};
    std::snprintf(ad_badge, sizeof(ad_badge), "%u SHOTS",
                  static_cast<unsigned>(GetTrainingShotCount(TrainingPackCategory::AirDribble)));

    const std::array<PackCardInfo, 5> cards = {{
        {"FREE PLAY",   fp_badge,      "OPEN PITCH SANDBOX WITH BALL HOTKEYS",            0.18f, 0.92f, 0.60f},
        {"STRIKER",     striker_badge, "POWER SHOTS, BREAKAWAYS & BACKBOARD REBOUNDS",    1.00f, 0.44f, 0.20f},
        {"GOALIE",      goalie_badge,  "GOAL-LINE SAVES, TOP CORNERS & FAST COUNTERS",    0.24f, 0.78f, 1.00f},
        {"AERIAL",      aerial_badge,  "POP-UPS, WING PASSES, REDIRECTS & DOUBLE TOUCH",  0.66f, 0.44f, 1.00f},
        {"AIR DRIBBLE", ad_badge,      "WALL-TO-AIR DRIBBLE, CEILING DROP & REDIRECTS",   0.25f, 0.95f, 0.85f},
    }};

    const float list_y0 = py + 18.0f;
    const float back_h = 34.0f;
    const float back_y = py + ph - back_h - 12.0f;
    const float card_gap = (ph < 520.0f) ? 5.0f : 7.0f;
    const float avail_cards_h = std::max(220.0f, (back_y - 10.0f) - list_y0);
    const float card_h = std::clamp((avail_cards_h - card_gap * 4.0f) / 5.0f, 46.0f, 78.0f);
    const float icon_sz = std::clamp(card_h * 0.54f, 26.0f, 36.0f);
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);

    MenuAction ret_act = MenuAction::None;
    bool leave = false;

    for (int i = 0; i < 5; ++i) {
        const auto& card = cards[static_cast<size_t>(i)];
        Rect r{px + 18.0f, list_y0 + static_cast<float>(i) * (card_h + card_gap), pw - 36.0f, card_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = i;
        const bool active = (selected_row_ == i);

        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 9.0f, kSkewCard * 0.65f,
                               {active ? (0.08f + card.ar * 0.16f) : 0.06f,
                                active ? (0.11f + card.ag * 0.16f) : 0.10f,
                                active ? (0.16f + card.ab * 0.18f) : 0.17f, active ? 0.96f : 0.90f},
                               {0.03f, 0.06f, 0.11f, active ? 0.96f : 0.90f},
                               {card.ar, card.ag, card.ab, active ? 0.98f : 0.44f},
                               active ? 1.8f : 1.1f, active ? (8.0f + 3.0f * pulse) : 0.0f);
        sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 5.0f, active ? 6.0f : 4.0f, r.h - 10.0f, 1.5f, kSkewCard * 0.65f,
                               {card.ar, card.ag, card.ab, active ? 1.0f : 0.68f},
                               {card.ar * 0.7f, card.ag * 0.7f, card.ab * 0.7f, active ? 1.0f : 0.58f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

        const float icon_cx = r.x + 18.0f + icon_sz * 0.5f + 4.0f;
        const float icon_cy = r.y + r.h * 0.5f;
        ProceduralArt::DrawTrainingPackIcon(font, i, icon_cx, icon_cy, icon_sz, 1.0f);

        const float tx = r.x + 30.0f + icon_sz;
        const float title_y = r.y + std::max(8.0f, (r.h - 36.0f) * 0.42f);
        font.DrawText(tx, title_y, 1.72f, card.title, 1.0f, 1.0f, 1.0f, 1.0f);

        const float bw = BitmapFont::MeasureWidth(card.badge, 1.00f) + 18.0f;
        const float bx = r.x + r.w - bw - 14.0f;
        const float by = title_y - 2.0f;
        sdf_ui_.DrawChamferBox(bx, by, bw, 19.0f, 5.0f, kSkewPill,
                               {0.05f, 0.09f, 0.16f, 0.92f}, {0.03f, 0.05f, 0.10f, 0.92f},
                               {card.ar, card.ag, card.ab, 0.84f}, 1.1f, 2.0f);
        font.DrawTextCentered(bx + bw * 0.5f, by + 5.0f, 1.00f, card.badge, card.ar, card.ag, card.ab, 1.0f);

        const float desc_sc = FitTextScale(card.desc, (r.x + r.w - 16.0f) - tx, 0.96f, 0.76f);
        font.DrawText(tx, title_y + 22.0f, desc_sc, card.desc,
                      active ? 0.86f : 0.66f, active ? 0.92f : 0.76f, active ? 0.98f : 0.86f, 0.95f);

        const bool trig = !leave &&
                          ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                           (active && confirm_edge));
        if (trig) {
            PlayUiSfx(UiSound::Select);
            leave = true;
            if (i == 0) {
                freeplay_return_screen_ = MenuScreen::TrainingHub;
                screen_ = MenuScreen::FreePlaySetup;
                selected_row_ = 0;
            } else if (i == 1) {
                ret_act = MenuAction::StartStrikerPack;
            } else if (i == 2) {
                ret_act = MenuAction::StartGoaliePack;
            } else if (i == 3) {
                ret_act = MenuAction::StartAerialPack;
            } else {
                ret_act = MenuAction::StartAirDribblePack;
            }
        }
    }

    // 5: BACK
    {
        Rect r{px + 18.0f, back_y, pw - 36.0f, back_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = 5;
        const bool active = (selected_row_ == 5);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 8.0f, kSkewRow,
                               {active ? 0.22f : 0.10f, active ? 0.34f : 0.15f, active ? 0.50f : 0.24f, 0.94f},
                               {0.06f, 0.09f, 0.16f, 0.94f},
                               {0.50f, 0.72f, 0.96f, active ? 0.96f : 0.52f}, 1.5f, active ? 7.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (r.h - 12.0f) * 0.5f, 1.45f,
                              (training_return_screen_ == MenuScreen::PlayHub) ? "< BACK TO PLAY HUB" : "< BACK TO MAIN MENU",
                              0.95f, 0.97f, 1.0f, 1.0f);
        if (!leave &&
            ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
             (active && confirm_edge))) {
            PlayUiSfx(UiSound::Back);
            screen_ = training_return_screen_;
            selected_row_ = (training_return_screen_ == MenuScreen::PlayHub) ? 5 : 1;
            leave = true;
        }
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    DrawFooterBar(font, w, h, "[UP/DOWN / MOUSE] SELECT PACK   [ENTER / CLICK] LAUNCH   [ESC] BACK");
    return ret_act;
}

MenuAction MenuHud::HandleFreePlaySetupMenu(BitmapFont& font, int win_w, int win_h,
                                            InputManager& input, UserSettings& settings,
                                            const DecalManager* /*decals*/) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);
    const bool left_edge = input.ConsumeMenuLeft();
    const bool right_edge = input.ConsumeMenuRight();
    const bool confirm_edge = input.ConsumeMenuConfirm();

    garage_preview_team_ = settings.freeplay.player_team;
    DrawScreenScrim(font, w, h, 0.58f);

    // Core (4): 0=Arena, 1=Boost, 2=Speed, 3=Bot Auto-Pilot | Toggle: 4=More Options | Extra (4): 4..7 | CTA + Back
    const int num_opts = show_more_options_ ? 8 : 4;
    const int more_row = num_opts;
    const int start_row = num_opts + 1;
    const int back_row = num_opts + 2;
    const int total_rows = num_opts + 3;

    selected_row_ = std::clamp(selected_row_, 0, total_rows - 1);
    if (input.ConsumeMenuUp()) selected_row_ = (selected_row_ + total_rows - 1) % total_rows;
    if (input.ConsumeMenuDown()) selected_row_ = (selected_row_ + 1) % total_rows;

    const float pw = std::clamp(w * 0.44f, 440.0f, 560.0f);
    const float px = (w - pw) * 0.5f;
    DrawUnifiedHeaderBar(sdf_ui_, font, px, 22.0f, pw, "FREE PLAY", "OPEN ARENA PRACTICE  //  [R] RESET  [1-6] TOOLS",
                         0.18f, 0.92f, 0.60f, TrainingBoostModeName(settings.freeplay.boost_mode),
                         ProceduralArt::VectorIcon::Boost);

    const float py = 92.0f + (1.0f - EaseOutCubic(screen_fade_)) * 12.0f;
    const float ph = std::min(show_more_options_ ? 586.0f : 436.0f, h - kFooterHeight - 92.0f - 16.0f);
    DrawGlassPanel(sdf_ui_, px, py, pw, ph, 0.18f, 0.92f, 0.60f, 0.93f, 0.0f, 14.0f);

    MenuAction action = MenuAction::None;
    FreePlaySettings& fp = settings.freeplay;

    const float list_y0 = py + 20.0f;
    const float back_h = 34.0f;
    const float cta_h = 46.0f;
    const float more_h = 32.0f;
    const float back_y = py + ph - back_h - 14.0f;
    const float cta_y = back_y - cta_h - 10.0f;
    const float more_y = cta_y - more_h - 12.0f;
    const float row_gap = show_more_options_ ? 6.0f : 12.0f;
    const float avail_rows_h = std::max(120.0f, (more_y - 12.0f) - list_y0);
    const float row_h = std::clamp((avail_rows_h - row_gap * static_cast<float>(num_opts - 1)) / static_cast<float>(num_opts),
                                   30.0f, 52.0f);
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);

    auto draw_fp_row = [&](int idx, const char* label, const char* value, const Vec3& col, bool dimmed = false) {
        Rect r{px + 22.0f, list_y0 + static_cast<float>(idx) * (row_h + row_gap), pw - 44.0f, row_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = idx;
        const bool active = (selected_row_ == idx);
        const float dim = dimmed ? 0.50f : 1.0f;

        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.11f : 0.06f, active ? 0.22f : 0.10f, active ? 0.28f : 0.17f, 0.93f},
                               {0.03f, 0.06f, 0.11f, 0.93f},
                               {col.x * dim, col.y * dim, col.z * dim, active ? 0.95f : 0.34f},
                               active ? 1.5f : 1.0f, active ? (7.0f + 2.5f * pulse) : 0.0f);
        sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 5.0f : 3.0f, r.h - 8.0f, 1.5f, kSkewRow,
                               {col.x * dim, col.y * dim, col.z * dim, active ? 1.0f : 0.52f},
                               {col.x * dim * 0.7f, col.y * dim * 0.7f, col.z * dim * 0.7f, active ? 1.0f : 0.42f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

        const float sc = (row_h < 38.0f) ? 1.24f : 1.42f;
        const float ty = r.y + (r.h - 8.0f * sc) * 0.5f;
        font.DrawText(r.x + 18.0f, ty, sc, label, 0.86f * dim, 0.92f * dim, 0.98f * dim, 1.0f);
        const float vw = BitmapFont::MeasureWidth(value, sc);
        font.DrawText(r.x + r.w - vw - 18.0f, ty, sc, value, col.x * dim, col.y * dim, col.z * dim, 1.0f);

        int delta = 0;
        if (active && right_edge) delta = 1;
        if (active && left_edge) delta = -1;
        if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
            delta = (static_cast<float>(click_x) < r.x + r.w * 0.5f) ? -1 : 1;
        } else if (active && confirm_edge) {
            delta = 1;
        }
        return delta;
    };

    char buf[64]{};

    // 0: Arena
    {
        const cosmetics::ArenaPalette apal = cosmetics::GetArenaPalette(settings.arena_theme);
        std::snprintf(buf, sizeof(buf), "< %s >", cosmetics::ArenaThemeName(settings.arena_theme));
        const int d = draw_fp_row(0, "ARENA", buf, apal.ui_accent);
        if (d != 0) {
            const int n = static_cast<int>(cosmetics::NUM_ARENA_THEMES);
            settings.arena_theme = static_cast<ArenaTheme>((static_cast<int>(settings.arena_theme) + n + d) % n);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 1: Boost
    {
        std::snprintf(buf, sizeof(buf), "< %s >", TrainingBoostModeName(fp.boost_mode));
        const Vec3 col = (fp.boost_mode == TrainingBoostMode::Unlimited)
                             ? Vec3{1.00f, 0.82f, 0.24f}
                             : ((fp.boost_mode == TrainingBoostMode::Standard)
                                    ? Vec3{0.34f, 0.84f, 1.00f}
                                    : Vec3{0.32f, 0.95f, 0.62f});
        const int d = draw_fp_row(1, "BOOST", buf, col);
        if (d != 0) {
            fp.boost_mode = static_cast<TrainingBoostMode>((static_cast<int>(fp.boost_mode) + 3 + d) % 3);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 2: Game Speed
    {
        const int pct = static_cast<int>(std::round(fp.game_speed * 100.0f));
        std::snprintf(buf, sizeof(buf), "< %d%% >", pct);
        const int d = draw_fp_row(2, "SPEED", buf, {0.42f, 0.84f, 1.00f});
        if (d != 0) {
            int next = pct + d * 10;
            if (next < 50) next = 100;
            if (next > 100) next = 50;
            fp.game_speed = static_cast<float>(next) / 100.0f;
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    // 3: Bot Auto-Pilot (Neural V6)
    {
        std::snprintf(buf, sizeof(buf), "< %s >", fp.bot_autopilot ? "ON (NEURAL)" : "OFF");
        const int d = draw_fp_row(3, "BOT AUTO-PILOT", buf,
                                  fp.bot_autopilot ? Vec3{0.96f, 0.42f, 1.00f} : Vec3{0.62f, 0.72f, 0.84f});
        if (d != 0) {
            fp.bot_autopilot = !fp.bot_autopilot;
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    if (show_more_options_) {
        // 4: Recharge Delay
        {
            const bool is_auto = (fp.boost_mode == TrainingBoostMode::AutoRefill);
            std::snprintf(buf, sizeof(buf), is_auto ? "< %.1fs >" : "AUTO-REFILL ONLY", fp.boost_recharge_delay);
            const int d = draw_fp_row(4, "RECHARGE DELAY", buf, {0.36f, 0.92f, 0.72f}, !is_auto);
            if (d != 0 && is_auto) {
                fp.boost_recharge_delay = std::clamp(
                    std::round((fp.boost_recharge_delay + static_cast<float>(d) * 0.5f) * 2.0f) * 0.5f,
                    0.5f, 3.0f);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
        // 5: Goal Reset
        {
            std::snprintf(buf, sizeof(buf), "< %s >", fp.disable_goal_reset ? "OFF" : "ON");
            const int d = draw_fp_row(5, "GOAL RESET", buf,
                                      fp.disable_goal_reset ? Vec3{0.96f, 0.76f, 0.34f} : Vec3{0.34f, 0.94f, 0.58f});
            if (d != 0) {
                fp.disable_goal_reset = !fp.disable_goal_reset;
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
        // 6: Hotkeys HUD
        {
            std::snprintf(buf, sizeof(buf), "< %s >", fp.show_controls_hud ? "ON" : "OFF");
            const int d = draw_fp_row(6, "HOTKEYS HUD", buf, {0.76f, 0.86f, 1.00f});
            if (d != 0) {
                fp.show_controls_hud = !fp.show_controls_hud;
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
        // 7: Car Team Color
        {
            const bool is_blue = (fp.player_team == Team::Blue);
            std::snprintf(buf, sizeof(buf), is_blue ? "< BLUE >" : "< ORANGE >");
            const int d = draw_fp_row(7, "CAR TEAM", buf,
                                      is_blue ? Vec3{0.26f, 0.74f, 1.00f} : Vec3{1.00f, 0.58f, 0.18f});
            if (d != 0) {
                fp.player_team = is_blue ? Team::Orange : Team::Blue;
                garage_preview_team_ = fp.player_team;
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
    }

    // Collapsible MORE OPTIONS toggle
    {
        Rect r{px + 22.0f, more_y, pw - 44.0f, more_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = more_row;
        const bool active = (selected_row_ == more_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.12f : 0.06f, active ? 0.20f : 0.10f, active ? 0.30f : 0.17f, 0.92f},
                               {0.03f, 0.06f, 0.11f, 0.92f},
                               {0.42f, 0.72f, 0.86f, active ? 0.94f : 0.44f}, 1.3f, active ? 6.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 10.0f, 1.18f,
                              show_more_options_ ? "- LESS OPTIONS" : "+ MORE OPTIONS",
                              0.76f, 0.90f, 0.98f, 0.96f);
        if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
            (active && confirm_edge)) {
            show_more_options_ = !show_more_options_;
            selected_row_ = 4;
            PlayUiSfx(UiSound::Toggle);
        }
    }

    bool start_fp = false;
    bool go_back = false;

    // ENTER FREE PLAY primary CTA
    {
        Rect r{px + 22.0f, cta_y, pw - 44.0f, cta_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = start_row;
        const bool active = (selected_row_ == start_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 9.0f, kSkewRow,
                               {active ? 0.16f : 0.10f, active ? 0.74f : 0.50f, active ? 0.46f : 0.32f, 0.96f},
                               {0.06f, 0.34f, 0.20f, 0.96f},
                               {active ? 0.72f : 0.30f, 1.0f, active ? 0.82f : 0.62f, 0.96f},
                               2.0f, active ? (10.0f + 4.0f * pulse) : 3.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (r.h - 17.0f) * 0.5f, 2.05f, "ENTER FREE PLAY", 1.0f, 1.0f, 1.0f, 1.0f);
        if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
            (active && confirm_edge)) {
            PlayUiSfx(UiSound::Select);
            start_fp = true;
        }
    }

    // BACK
    {
        Rect r{px + 22.0f, back_y, pw - 44.0f, back_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = back_row;
        const bool active = (selected_row_ == back_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.22f : 0.10f, active ? 0.34f : 0.15f, active ? 0.50f : 0.24f, 0.94f},
                               {0.05f, 0.09f, 0.15f, 0.94f},
                               {0.50f, 0.72f, 0.96f, active ? 0.95f : 0.50f}, 1.4f, active ? 6.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (r.h - 11.0f) * 0.5f, 1.38f,
                              (freeplay_return_screen_ == MenuScreen::PlayHub) ? "< BACK TO PLAY HUB" : "< BACK TO TRAINING",
                              0.95f, 0.97f, 1.0f, 1.0f);
        if (!start_fp &&
            ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
             (active && confirm_edge))) {
            PlayUiSfx(UiSound::Back);
            go_back = true;
        }
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (start_fp) {
        return MenuAction::StartFreePlay;
    }
    if (go_back) {
        screen_ = freeplay_return_screen_;
        selected_row_ = (freeplay_return_screen_ == MenuScreen::PlayHub) ? 4 : 0;
        return action;
    }

    DrawFooterBar(font, w, h, "[LEFT/RIGHT / CLICK] ADJUST   [ENTER / A] START   [ESC / B] BACK");
    return action;
}

MenuAction MenuHud::HandlePlayHubMenu(BitmapFont& font, int win_w, int win_h,
                                      InputManager& input, UserSettings& settings,
                                      const DecalManager* /*decals*/, const SeasonState* season) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);
    const bool up_edge = input.ConsumeMenuUp();
    const bool down_edge = input.ConsumeMenuDown();
    const bool left_edge = input.ConsumeMenuLeft();
    const bool right_edge = input.ConsumeMenuRight();
    const bool confirm_edge = input.ConsumeMenuConfirm();

    DrawScreenScrim(font, w, h, 0.58f);

    // 2x3 arcade tile grid: 0..5 = cards, 6 = BACK TO MAIN MENU, 7 = LAN CO-OP (WI-FI)
    selected_row_ = std::clamp(selected_row_, 0, 7);
    if (selected_row_ < 6) {
        int col = selected_row_ % 3;
        int row = selected_row_ / 3;
        if (left_edge) col = (col + 2) % 3;
        if (right_edge) col = (col + 1) % 3;
        if (up_edge) {
            if (row == 0) selected_row_ = (col == 2) ? 7 : 6;
            else selected_row_ = col;
        } else if (down_edge) {
            if (row == 1) selected_row_ = (col == 2) ? 7 : 6;
            else selected_row_ = 3 + col;
        } else if (left_edge || right_edge) {
            selected_row_ = row * 3 + col;
        }
    } else {
        if (left_edge || right_edge) selected_row_ = (selected_row_ == 6) ? 7 : 6;
        if (up_edge) selected_row_ = (selected_row_ == 7) ? 5 : 3;
        if (down_edge) selected_row_ = (selected_row_ == 7) ? 2 : 0;
    }

    const auto card_rects = ComputePlayHubCardRects(win_w, win_h);
    const float gx = card_rects[0].x;
    const float gw = (card_rects[2].x + card_rects[2].w) - gx;

    char pad_hdr[80]{};
    std::snprintf(pad_hdr, sizeof(pad_hdr), "%s  //  %d PAD(S) CONNECTED",
                  cosmetics::BodyName(settings.loadout.body),
                  input.ConnectedControllerCount());
    DrawUnifiedHeaderBar(sdf_ui_, font, gx, 22.0f, gw, "PLAY", "CHOOSE A GAME MODE  //  1P-4P LOCAL READY",
                         0.16f, 0.74f, 1.00f, pad_hdr, ProceduralArt::VectorIcon::Boost);

    struct PlayCard {
        const char* title;
        const char* badge;
        const char* desc;
        float r, g, b;
    };

    char quick_badge[40]{};
    std::snprintf(quick_badge, sizeof(quick_badge), "SOCCAR %uv%u",
                  settings.last_team_size, settings.last_team_size);

    char party_badge[40]{};
    std::snprintf(party_badge, sizeof(party_badge), "%uP SPLIT",
                  static_cast<unsigned>(std::max<uint8_t>(2u, settings.local_players)));

    char season_badge[40]{};
    if (season && season->active) {
        if (season->completed) {
            std::snprintf(season_badge, sizeof(season_badge), "COMPLETE #%u",
                          static_cast<unsigned>(SeasonManager::PlayerRank(*season)));
        } else {
            std::snprintf(season_badge, sizeof(season_badge), "RD %u/%u  #%u",
                          static_cast<unsigned>(season->current_round) + 1u,
                          static_cast<unsigned>(season->total_rounds),
                          static_cast<unsigned>(SeasonManager::PlayerRank(*season)));
        }
    } else {
        std::snprintf(season_badge, sizeof(season_badge), "NEW LEAGUE");
    }

    const std::array<PlayCard, 6> cards = {{
        {"QUICK MATCH",    quick_badge,  "1v1 / 2v2 / 3v3 SOCCAR VS BOTS",      0.16f, 0.74f, 1.00f},
        {"LOCAL PARTY",    party_badge,  "2P-4P SPLITSCREEN + 60s CAR BUILDER", 1.00f, 0.76f, 0.18f},
        {"ARCADE",         "3 MODES",    "RUMBLE, HEATSEEKER & BEACH BALL",     0.96f, 0.34f, 0.70f},
        {"SEASON LEAGUE",  season_badge, "OFFLINE ROUND-ROBIN CHAMPIONSHIP",    0.26f, 0.88f, 0.56f},
        {"FREE PLAY",      "SANDBOX",    "OPEN PITCH WITH BALL HOTKEYS",        0.22f, 0.90f, 0.76f},
        {"TRAINING PACKS", "3 PACKS",    "STRIKER, GOALIE & AERIAL DRILLS",     0.98f, 0.58f, 0.22f},
    }};

    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);
    const float slide_y = (1.0f - EaseOutCubic(screen_fade_)) * 14.0f;
    MenuAction ret_act = MenuAction::None;
    bool leave = false;

    for (int i = 0; i < 6; ++i) {
        const auto& c = cards[static_cast<size_t>(i)];
        const Rect& r = card_rects[static_cast<size_t>(i)];
        if (mouse_moved && r.Contains(mx, my)) {
            selected_row_ = i;
        }
        const bool active = (selected_row_ == i);
        const float lift = (active ? -2.0f : 0.0f) + slide_y;
        const float ry = r.y + lift;
        const float card_skew = 0.08f; // subtle ~4.6 deg slant so adjacent grid cards never overlap
        const float card_cy = ry + r.h * 0.5f;
        // Exact horizontal center shift of a horizontal slice at y=slice_cy inside the skewed card:
        // SDF evaluates p.x += p.y * skew_x, so slice center sits at -dy * card_skew from card center.
        auto skew_shift_x = [&](float slice_cy) -> float {
            return -(slice_cy - card_cy) * card_skew;
        };

        // Skewed chamfered SDF card plate
        sdf_ui_.DrawChamferBox(r.x, ry, r.w, r.h, 12.0f, card_skew,
                               {active ? (0.07f + c.r * 0.20f) : 0.055f,
                                active ? (0.10f + c.g * 0.20f) : 0.085f,
                                active ? (0.16f + c.b * 0.22f) : 0.150f,
                                active ? 0.97f : 0.91f},
                               {0.025f, 0.045f, 0.088f, active ? 0.97f : 0.91f},
                               {c.r, c.g, c.b, active ? 0.98f : 0.42f},
                               active ? 2.0f : 1.2f, active ? (8.0f + 2.5f * pulse) : 0.0f);
        // Top accent stripe aligned inside the skewed card top edge
        const float stripe_h = active ? 4.5f : 3.5f;
        const float stripe_shift = skew_shift_x(ry + stripe_h * 0.5f);
        sdf_ui_.DrawChamferBox(r.x + 14.0f + stripe_shift, ry, std::max(12.0f, r.w - 28.0f), stripe_h, 2.0f, card_skew,
                               {c.r, c.g, c.b, active ? 1.0f : 0.72f},
                               {c.r * 0.8f, c.g * 0.8f, c.b * 0.8f, active ? 1.0f : 0.65f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, active ? 2.5f : 0.0f);

        // Top-left icon housing
        const float ey = ry + 34.0f;
        const float ex = r.x + 34.0f + skew_shift_x(ey);
        sdf_ui_.DrawChamferBox(ex - 16.0f, ey - 16.0f, 32.0f, 32.0f, 6.0f, card_skew,
                               {0.04f, 0.08f, 0.15f, 0.94f}, {0.02f, 0.04f, 0.08f, 0.94f},
                               {c.r, c.g, c.b, 0.90f}, 1.3f, 2.0f);
        if (i == 0) {
            ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Arrow, ex, ey, 20.0f, c.r, c.g, c.b, 0.98f);
        } else if (i == 1) {
            ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Controller, ex, ey, 22.0f, c.r, c.g, c.b, 0.98f);
        } else if (i == 2) {
            ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Boost, ex, ey, 22.0f, c.r, c.g, c.b, 0.98f);
        } else if (i == 3) {
            ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Trophy, ex, ey, 22.0f, 1.00f, 0.84f, 0.26f, 0.98f);
        } else if (i == 4) {
            ProceduralArt::DrawTrainingPackIcon(font, 0, ex, ey, 24.0f, 1.0f);
        } else {
            ProceduralArt::DrawTrainingPackIcon(font, 1, ex, ey, 24.0f, 1.0f);
        }

        // Top-right dynamic badge pill
        const float bsc = FitTextScale(c.badge, r.w - 92.0f, 0.96f, 0.76f);
        const float bw = BitmapFont::MeasureWidth(c.badge, bsc) + 20.0f;
        const float by = ry + 22.0f;
        const float bx = r.x + r.w - bw - 14.0f + skew_shift_x(by + 11.0f);
        sdf_ui_.DrawChamferBox(bx, by, bw, 22.0f, 6.0f, card_skew,
                               {0.05f, 0.09f, 0.16f, 0.94f}, {0.03f, 0.05f, 0.10f, 0.94f},
                               {c.r, c.g, c.b, 0.86f}, 1.1f, 2.0f);
        font.DrawTextCentered(bx + bw * 0.5f, by + 6.5f, bsc, c.badge, c.r, c.g, c.b, 1.0f);

        // Bold title + concise 1-line description
        const float title_y = ry + std::clamp(r.h * 0.44f, 56.0f, 78.0f);
        const float title_x = r.x + 18.0f + skew_shift_x(title_y + 10.0f);
        const float title_sc = FitTextScale(c.title, r.w - 38.0f, active ? 1.85f : 1.72f, 1.25f);
        font.DrawText(title_x, title_y, title_sc, c.title, 1.0f, 1.0f, 1.0f, 1.0f);

        const float desc_y = title_y + 26.0f;
        const float desc_x = r.x + 18.0f + skew_shift_x(desc_y + 6.0f);
        const float desc_sc = FitTextScale(c.desc, r.w - 38.0f, 0.98f, 0.76f);
        font.DrawText(desc_x, desc_y, desc_sc, c.desc,
                      active ? 0.92f : 0.70f, active ? 0.95f : 0.78f, active ? 1.0f : 0.88f, 0.95f);

        if (active && r.h >= 124.0f) {
            const float strip_h = 22.0f;
            const float strip_y = ry + r.h - strip_h - 6.0f;
            const float strip_cx = r.x + r.w * 0.5f + skew_shift_x(strip_y + strip_h * 0.5f);
            const float strip_w = r.w - 32.0f;
            sdf_ui_.DrawChamferBox(strip_cx - strip_w * 0.5f, strip_y, strip_w, strip_h, 5.0f, card_skew,
                                   {c.r * 0.25f, c.g * 0.25f, c.b * 0.25f, 0.92f},
                                   {c.r * 0.14f, c.g * 0.14f, c.b * 0.14f, 0.92f},
                                   {c.r, c.g, c.b, 0.45f}, 0.8f, 0.0f);
            font.DrawTextCentered(strip_cx, strip_y + 6.5f, 0.96f, "SELECT  >", c.r, c.g, c.b, 1.0f);
        }

        const bool trig = !leave &&
                          ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                           (active && confirm_edge));
        if (trig) {
            PlayUiSfx(UiSound::Select);
            leave = true;
            if (i == 0) {
                settings.last_mode = GameMode::Soccar;
                screen_ = MenuScreen::PlaySetup;
                selected_row_ = 0;
                ret_act = MenuAction::SettingsChanged;
            } else if (i == 1) {
                settings.spectator_mode = false;
                if (settings.local_players < 2u) {
                    settings.local_players = 2u;
                }
                screen_ = MenuScreen::LocalPartySetup;
                selected_row_ = 0;
                ret_act = MenuAction::SettingsChanged;
            } else if (i == 2) {
                settings.spectator_mode = false;
                if (settings.last_mode == GameMode::Soccar) {
                    settings.last_mode = GameMode::Rumble;
                }
                screen_ = MenuScreen::ArcadeHub;
                selected_row_ = 0;
                ret_act = MenuAction::SettingsChanged;
            } else if (i == 3) {
                season_creating_new_ = !(season && season->active);
                screen_ = MenuScreen::SeasonHub;
                selected_row_ = 0;
            } else if (i == 4) {
                freeplay_return_screen_ = MenuScreen::PlayHub;
                screen_ = MenuScreen::FreePlaySetup;
                selected_row_ = 0;
            } else {
                training_return_screen_ = MenuScreen::PlayHub;
                screen_ = MenuScreen::TrainingHub;
                selected_row_ = 0;
            }
        }
    }

    // 6: BACK TO MAIN MENU  &  7: LAN CO-OP (WI-FI)
    {
        const float grid_bot = card_rects[5].y + card_rects[5].h;
        const float back_y = std::min(h - kFooterHeight - 48.0f, grid_bot + 16.0f);
        Rect r{gx, back_y, 248.0f, 38.0f};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = 6;
        const bool active = (selected_row_ == 6);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 8.0f, kSkewRow,
                               {active ? 0.22f : 0.09f, active ? 0.34f : 0.14f, active ? 0.50f : 0.24f, 0.94f},
                               {0.05f, 0.08f, 0.14f, 0.94f},
                               {0.50f, 0.72f, 0.96f, active ? 0.98f : 0.52f}, 1.5f, active ? 7.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 12.0f, 1.42f, "< BACK TO MAIN MENU", 0.96f, 0.98f, 1.0f, 1.0f);
        if (!leave &&
            ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
             (active && confirm_edge))) {
            PlayUiSfx(UiSound::Back);
            screen_ = MenuScreen::MainHome;
            selected_row_ = 0;
            leave = true;
        }

        const float lan_w = std::min(320.0f, gw - 268.0f);
        Rect rl{gx + gw - lan_w, back_y, lan_w, 38.0f};
        if (mouse_moved && rl.Contains(mx, my)) selected_row_ = 7;
        const bool lan_active = (selected_row_ == 7);
        const float lan_pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.2f);
        sdf_ui_.DrawChamferBox(rl.x, rl.y, rl.w, rl.h, 8.0f, kSkewRow,
                               {lan_active ? 0.12f : 0.06f, lan_active ? 0.44f : 0.22f, lan_active ? 0.56f : 0.32f, 0.96f},
                               {0.04f, 0.14f, 0.22f, 0.96f},
                               {0.20f, 0.94f, 0.76f, lan_active ? 1.0f : 0.74f},
                               lan_active ? 2.0f : 1.4f, lan_active ? (8.0f + 3.0f * lan_pulse) : 2.5f);
        font.DrawTextCentered(rl.x + rl.w * 0.5f, rl.y + 12.0f, 1.42f, "LAN CO-OP  //  WI-FI", 0.94f, 1.0f, 0.98f, 1.0f);
        if (!leave &&
            ((clicked && rl.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
             (lan_active && confirm_edge))) {
            PlayUiSfx(UiSound::Select);
            settings.local_team_split = LocalTeamSplit::Coop;
            if (settings.last_team_size < 2u) settings.last_team_size = 2u;
            OpenLanLobby();
            ret_act = MenuAction::SettingsChanged;
            leave = true;
        }
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    DrawFooterBar(font, w, h, "[D-PAD / ARROWS / MOUSE] SELECT MODE   [ENTER / A / CLICK] OPEN   [ESC / B] BACK");
    return ret_act;
}

MenuAction MenuHud::HandleLocalPartyMenu(BitmapFont& font, int win_w, int win_h,
                                         InputManager& input, UserSettings& settings) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);
    const bool left_edge = input.ConsumeMenuLeft();
    const bool right_edge = input.ConsumeMenuRight();
    const bool confirm_edge = input.ConsumeMenuConfirm();

    DrawScreenScrim(font, w, h, 0.58f);

    if (settings.local_players < 2u) {
        settings.local_players = 2u;
    }
    settings.local_players = std::clamp<uint8_t>(settings.local_players, 2u, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));

    auto enforce_min_ts = [&]() {
        uint8_t min_ts = (settings.local_team_split == LocalTeamSplit::Coop)
                             ? ((settings.local_players <= 3u) ? settings.local_players : 2u)
                             : static_cast<uint8_t>((settings.local_players + 1u) / 2u);
        if (settings.last_team_size < min_ts) {
            settings.last_team_size = min_ts;
        }
    };
    enforce_min_ts();

    // Core (4): Players, Teams, Mode, Team Size | Toggle: More Options | Extra (3): Layout, Arena, Bots | CTA + Back
    const int num_opts = show_more_options_ ? 7 : 4;
    const int more_row = num_opts;
    const int cta_row = num_opts + 1;
    const int back_row = num_opts + 2;
    const int total_rows = num_opts + 3;

    selected_row_ = std::clamp(selected_row_, 0, total_rows - 1);
    if (input.ConsumeMenuUp()) selected_row_ = (selected_row_ + total_rows - 1) % total_rows;
    if (input.ConsumeMenuDown()) selected_row_ = (selected_row_ + 1) % total_rows;

    const float margin_x = SafeMarginX(w);
    const float total_w = std::clamp(w - margin_x * 2.0f, 600.0f, 1000.0f);
    const float gx = (w - total_w) * 0.5f;
    char pad_badge[48]{};
    std::snprintf(pad_badge, sizeof(pad_badge), "%uP SPLIT  //  %d PAD(S)",
                  static_cast<unsigned>(settings.local_players), input.ConnectedControllerCount());
    DrawUnifiedHeaderBar(sdf_ui_, font, gx, 22.0f, total_w, "LOCAL PARTY", "SPLITSCREEN MULTIPLAYER + 60s CAR BUILDER",
                         1.00f, 0.76f, 0.18f, pad_badge, ProceduralArt::VectorIcon::Controller);

    const bool show_preview = (total_w >= 720.0f);
    const float col_gap = 20.0f;
    const float pw = show_preview ? (total_w * 0.54f) : total_w;
    const float py = 92.0f + (1.0f - EaseOutCubic(screen_fade_)) * 12.0f;
    const float ph = std::min(show_more_options_ ? 504.0f : 436.0f, h - kFooterHeight - 92.0f - 14.0f);
    DrawGlassPanel(sdf_ui_, gx, py, pw, ph, 1.00f, 0.76f, 0.18f, 0.93f, 0.0f, 14.0f);

    MenuAction action = MenuAction::None;
    const float row_y0 = py + (show_more_options_ ? 14.0f : 20.0f);
    const float back_h = show_more_options_ ? 30.0f : 34.0f;
    const float cta_h = show_more_options_ ? 40.0f : 46.0f;
    const float more_h = show_more_options_ ? 28.0f : 32.0f;
    const float back_y = py + ph - back_h - 12.0f;
    const float cta_y = back_y - cta_h - (show_more_options_ ? 8.0f : 10.0f);
    const float more_y = cta_y - more_h - (show_more_options_ ? 8.0f : 12.0f);
    const float row_gap = show_more_options_ ? 5.0f : 12.0f;
    const float avail_h = std::max(140.0f, (more_y - 10.0f) - row_y0);
    const float row_h = std::clamp((avail_h - static_cast<float>(num_opts - 1) * row_gap) / static_cast<float>(num_opts),
                                   28.0f, 50.0f);
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);

    auto draw_sel = [&](int idx, const char* label, const char* value, const Vec3& col) {
        Rect r{gx + 20.0f, row_y0 + static_cast<float>(idx) * (row_h + row_gap), pw - 40.0f, row_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = idx;
        const bool active = (selected_row_ == idx);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.12f : 0.06f, active ? 0.21f : 0.10f, active ? 0.34f : 0.17f, 0.93f},
                               {0.03f, 0.06f, 0.11f, 0.93f},
                               {col.x, col.y, col.z, active ? 0.96f : 0.34f},
                               active ? 1.5f : 1.0f, active ? (7.0f + 2.5f * pulse) : 0.0f);
        sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 5.0f : 3.0f, r.h - 8.0f, 1.5f, kSkewRow,
                               {col.x, col.y, col.z, active ? 1.0f : 0.52f},
                               {col.x * 0.7f, col.y * 0.7f, col.z * 0.7f, active ? 1.0f : 0.42f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

        const float sc = (row_h < 38.0f) ? 1.20f : 1.38f;
        const float ty = r.y + (r.h - 8.0f * sc) * 0.5f;
        font.DrawText(r.x + 16.0f, ty, sc, label, 0.84f, 0.90f, 0.96f, 0.96f);
        char vbuf[64]{};
        std::snprintf(vbuf, sizeof(vbuf), "< %s >", value);
        const float vsc = FitTextScale(vbuf, r.w * 0.58f, sc, 0.85f);
        const float vw = BitmapFont::MeasureWidth(vbuf, vsc);
        font.DrawText(r.x + r.w - vw - 16.0f, ty, vsc, vbuf, col.x, col.y, col.z, 1.0f);

        int delta = 0;
        if (active && right_edge) delta = 1;
        if (active && left_edge) delta = -1;
        if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
            delta = (static_cast<float>(click_x) < r.x + r.w * 0.5f) ? -1 : 1;
        } else if (active && confirm_edge) {
            delta = 1;
        }
        return delta;
    };

    char buf[64]{};
    // 0: Players (2P..4P)
    {
        std::snprintf(buf, sizeof(buf), "%u PLAYERS", static_cast<unsigned>(settings.local_players));
        const int d = draw_sel(0, "PLAYERS", buf, {1.00f, 0.80f, 0.22f});
        if (d != 0) {
            int np = static_cast<int>(settings.local_players) + d;
            if (np < 2) np = cfg::MAX_LOCAL_PLAYERS;
            if (np > cfg::MAX_LOCAL_PLAYERS) np = 2;
            settings.local_players = static_cast<uint8_t>(np);
            enforce_min_ts();
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 1: Teams (Versus / Co-op)
    {
        const int d = draw_sel(1, "TEAMS",
                               (settings.local_team_split == LocalTeamSplit::Coop) ? "CO-OP" : "VERSUS",
                               {1.00f, 0.56f, 0.22f});
        if (d != 0) {
            settings.local_team_split = (settings.local_team_split == LocalTeamSplit::Versus)
                                            ? LocalTeamSplit::Coop
                                            : LocalTeamSplit::Versus;
            enforce_min_ts();
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 2: Mode
    {
        const int d = draw_sel(2, "MODE", ModeName(settings.last_mode), ModeColor(settings.last_mode));
        if (d != 0) {
            int cur = std::clamp(static_cast<int>(settings.last_mode), 0, 3);
            settings.last_mode = static_cast<GameMode>((cur + 4 + d) % 4);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 3: Team Size
    {
        std::snprintf(buf, sizeof(buf), "%uv%u", settings.last_team_size, settings.last_team_size);
        const int d = draw_sel(3, "TEAM SIZE", buf, {0.30f, 0.90f, 0.64f});
        if (d != 0) {
            uint8_t min_ts = (settings.local_team_split == LocalTeamSplit::Coop)
                                 ? ((settings.local_players <= 3u) ? settings.local_players : 2u)
                                 : static_cast<uint8_t>((settings.local_players + 1u) / 2u);
            int ts = static_cast<int>(settings.last_team_size) + d;
            if (ts < static_cast<int>(min_ts)) ts = 3;
            if (ts > 3) ts = static_cast<int>(min_ts);
            settings.last_team_size = static_cast<uint8_t>(ts);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    if (show_more_options_) {
        // 4: Layout
        {
            const int d = draw_sel(4, "LAYOUT",
                                   SplitLayoutName(settings.local_players, settings.split_layout),
                                   {0.34f, 0.84f, 1.00f});
            if (d != 0 && settings.local_players < 4u) {
                settings.split_layout = (settings.split_layout == SplitScreenLayout::Horizontal)
                                            ? SplitScreenLayout::Vertical
                                            : SplitScreenLayout::Horizontal;
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
        // 5: Arena
        {
            const cosmetics::ArenaPalette ap = cosmetics::GetArenaPalette(settings.arena_theme);
            const int d = draw_sel(5, "ARENA", cosmetics::ArenaThemeName(settings.arena_theme), ap.ui_accent);
            if (d != 0) {
                int n = static_cast<int>(cosmetics::NUM_ARENA_THEMES);
                settings.arena_theme = static_cast<ArenaTheme>((static_cast<int>(settings.arena_theme) + n + d) % n);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
        // 6: Bots
        {
            const int d = draw_sel(6, "BOTS", DifficultyName(settings.last_difficulty),
                                   DifficultyColor(settings.last_difficulty));
            if (d != 0) {
                constexpr int kNumDiff = 10;
                settings.last_difficulty = static_cast<BotDifficulty>((static_cast<int>(settings.last_difficulty) + kNumDiff + d) % kNumDiff);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
    }

    // MORE OPTIONS toggle
    {
        Rect r{gx + 20.0f, more_y, pw - 40.0f, more_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = more_row;
        const bool active = (selected_row_ == more_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.12f : 0.06f, active ? 0.19f : 0.10f, active ? 0.28f : 0.16f, 0.92f},
                               {0.03f, 0.06f, 0.11f, 0.92f},
                               {0.56f, 0.72f, 0.88f, active ? 0.92f : 0.44f}, 1.2f, active ? 5.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (more_h - 10.0f) * 0.5f, 1.18f,
                              show_more_options_ ? "- LESS OPTIONS" : "+ MORE OPTIONS (LAYOUT, ARENA, BOTS)",
                              0.78f, 0.90f, 0.98f, 0.96f);
        if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
            (active && confirm_edge)) {
            show_more_options_ = !show_more_options_;
            selected_row_ = 4;
            PlayUiSfx(UiSound::Toggle);
        }
    }

    bool go_builder = false;
    bool go_back = false;

    // Primary CTA
    {
        Rect r{gx + 20.0f, cta_y, pw - 40.0f, cta_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = cta_row;
        const bool active = (selected_row_ == cta_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 9.0f, kSkewRow,
                               {active ? 0.16f : 0.10f, active ? 0.72f : 0.48f, active ? 0.42f : 0.28f, 0.96f},
                               {0.06f, 0.34f, 0.18f, 0.96f},
                               {active ? 0.72f : 0.32f, 1.0f, active ? 0.78f : 0.56f, 0.96f},
                               2.0f, active ? (10.0f + 4.0f * pulse) : 3.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (cta_h - 16.0f) * 0.5f, 1.92f, "BUILD CARS & PLAY", 1.0f, 1.0f, 1.0f, 1.0f);
        if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
            (active && confirm_edge)) {
            PlayUiSfx(UiSound::Select);
            go_builder = true;
        }
    }

    // BACK
    {
        Rect r{gx + 20.0f, back_y, pw - 40.0f, back_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = back_row;
        const bool active = (selected_row_ == back_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.22f : 0.10f, active ? 0.34f : 0.15f, active ? 0.50f : 0.24f, 0.94f},
                               {0.05f, 0.08f, 0.14f, 0.94f},
                               {0.50f, 0.72f, 0.96f, active ? 0.95f : 0.50f}, 1.4f, active ? 6.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (back_h - 11.0f) * 0.5f, 1.38f, "< BACK TO PLAY HUB", 0.95f, 0.97f, 1.0f, 1.0f);
        if (!go_builder &&
            ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
             (active && confirm_edge))) {
            PlayUiSfx(UiSound::Back);
            go_back = true;
        }
    }

    // Clean right panel: Live Splitscreen Layout Preview
    if (show_preview) {
        const float rx = gx + pw + col_gap;
        const float rw = total_w - pw - col_gap;
        const float rh = std::min(320.0f, ph);
        DrawGlassPanel(sdf_ui_, rx, py, rw, rh, 0.34f, 0.84f, 1.00f, 0.91f, 0.0f, 14.0f);

        font.DrawText(rx + 18.0f, py + 16.0f, 1.40f, "SCREEN PREVIEW", 0.96f, 0.98f, 1.0f, 1.0f);
        font.DrawText(rx + 18.0f, py + 36.0f, 0.96f,
                      SplitLayoutName(settings.local_players, settings.split_layout),
                      0.42f, 0.86f, 1.00f, 0.95f);

        const int prev_w = static_cast<int>(rw - 36.0f);
        const int prev_h = std::min(196, static_cast<int>(prev_w * 9 / 16));
        const float box_x = rx + 18.0f;
        const float box_y = py + 60.0f;
        const auto vps = ComputeSplitScreenViewports(prev_w, prev_h, settings.local_players, settings.split_layout);

        uint8_t blue_used = 0;
        for (uint8_t p = 0; p < settings.local_players; ++p) {
            const bool is_blue = (settings.local_team_split == LocalTeamSplit::Coop)
                                     ? (blue_used < settings.last_team_size)
                                     : ((p % 2u) == 0u);
            if (is_blue) ++blue_used;
            const float tr = is_blue ? 0.18f : 0.96f;
            const float tg = is_blue ? 0.64f : 0.50f;
            const float tb = is_blue ? 1.00f : 0.14f;

            const float vx = box_x + static_cast<float>(vps[p].x) + 2.0f;
            const float vy = box_y + static_cast<float>(vps[p].y) + 2.0f;
            const float vw = std::max(10.0f, static_cast<float>(vps[p].w) - 4.0f);
            const float vh = std::max(10.0f, static_cast<float>(vps[p].h) - 4.0f);
            sdf_ui_.DrawChamferBox(vx, vy, vw, vh, 6.0f, 0.0f,
                                   {tr * 0.28f, tg * 0.28f, tb * 0.28f, 0.92f},
                                   {tr * 0.14f, tg * 0.14f, tb * 0.14f, 0.92f},
                                   {tr, tg, tb, 0.96f}, 1.6f, 3.0f);

            char p_lbl[32]{};
            std::snprintf(p_lbl, sizeof(p_lbl), "P%u (%s)", static_cast<unsigned>(p) + 1u,
                          is_blue ? "BLUE" : "ORG");
            font.DrawTextCentered(vx + vw * 0.5f, vy + vh * 0.5f - 10.0f, 1.18f, p_lbl, 1.0f, 1.0f, 1.0f, 1.0f);
            font.DrawTextCentered(vx + vw * 0.5f, vy + vh * 0.5f + 6.0f, 0.92f,
                                  input.InputSourceLabel(p, settings.local_players),
                                  tr * 0.6f + 0.4f, tg * 0.6f + 0.4f, tb * 0.6f + 0.4f, 0.96f);
        }
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (go_builder) {
        settings.player_loadouts[0] = settings.loadout;
        OpenPreMatchCarBuilder(settings.local_players, settings.local_team_split,
                               settings.last_team_size, false, MenuScreen::LocalPartySetup);
        return MenuAction::SettingsChanged;
    }
    if (go_back) {
        screen_ = MenuScreen::PlayHub;
        selected_row_ = 1;
        return action;
    }

    DrawFooterBar(font, w, h, "[LEFT/RIGHT] CHANGE   [ENTER / A] BUILD CARS & PLAY   [ESC / B] BACK");
    return action;
}

MenuAction MenuHud::HandleArcadeHubMenu(BitmapFont& font, int win_w, int win_h,
                                        InputManager& input, UserSettings& settings) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);
    const bool left_edge = input.ConsumeMenuLeft();
    const bool right_edge = input.ConsumeMenuRight();
    const bool confirm_edge = input.ConsumeMenuConfirm();

    DrawScreenScrim(font, w, h, 0.58f);

    if (settings.last_mode != GameMode::Rumble &&
        settings.last_mode != GameMode::Heatseeker &&
        settings.last_mode != GameMode::BeachBall) {
        settings.last_mode = GameMode::Rumble;
    }

    // 0=Mode tiles, 1=Players, 2=TeamSize, 3=Difficulty, [4=Arena if expanded], More, PLAY, BACK
    const int opt_count = show_more_options_ ? 4 : 3;
    const int more_row = 1 + opt_count;
    const int cta_row = more_row + 1;
    const int back_row = cta_row + 1;
    const int total_rows = back_row + 1;

    selected_row_ = std::clamp(selected_row_, 0, total_rows - 1);
    if (input.ConsumeMenuUp()) selected_row_ = (selected_row_ + total_rows - 1) % total_rows;
    if (input.ConsumeMenuDown()) selected_row_ = (selected_row_ + 1) % total_rows;

    const float pw = std::clamp(w * 0.54f, 520.0f, 700.0f);
    const float px = (w - pw) * 0.5f;
    DrawUnifiedHeaderBar(sdf_ui_, font, px, 22.0f, pw, "ARCADE", "EXTRA MODES  //  1P-4P READY",
                         0.96f, 0.34f, 0.70f, ModeName(settings.last_mode), ProceduralArt::VectorIcon::Boost);

    const float py = 92.0f + (1.0f - EaseOutCubic(screen_fade_)) * 12.0f;
    const float ph = std::min(show_more_options_ ? 524.0f : 472.0f, h - kFooterHeight - 92.0f - 16.0f);
    DrawGlassPanel(sdf_ui_, px, py, pw, ph, 0.96f, 0.34f, 0.70f, 0.93f, 0.0f, 14.0f);

    MenuAction action = MenuAction::None;

    static constexpr std::array<GameMode, 3> kArcadeModes = {{
        GameMode::Rumble, GameMode::Heatseeker, GameMode::BeachBall
    }};
    static constexpr std::array<const char*, 3> kArcadeDesc = {{
        "10 POWER-UPS",
        "HOMING BALL",
        "CURVE BALL"
    }};
    int cur_arc_idx = 0;
    for (int i = 0; i < 3; ++i) {
        if (settings.last_mode == kArcadeModes[static_cast<size_t>(i)]) cur_arc_idx = i;
    }
    if (selected_row_ == 0 && (left_edge || right_edge)) {
        cur_arc_idx = (cur_arc_idx + 3 + (right_edge ? 1 : -1)) % 3;
        settings.last_mode = kArcadeModes[static_cast<size_t>(cur_arc_idx)];
        PlayUiSfx(UiSound::Toggle);
        action = MenuAction::SettingsChanged;
    }

    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);
    const float tile_y = py + 20.0f;
    const float tile_h = 78.0f;
    const float tile_gap = 12.0f;
    const float tile_w = (pw - 44.0f - tile_gap * 2.0f) / 3.0f;
    for (int i = 0; i < 3; ++i) {
        const GameMode gm = kArcadeModes[static_cast<size_t>(i)];
        const Vec3 mc = ModeColor(gm);
        Rect r{px + 22.0f + static_cast<float>(i) * (tile_w + tile_gap), tile_y, tile_w, tile_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = 0;
        const bool is_sel = (cur_arc_idx == i);
        const bool row_focus = (selected_row_ == 0);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 10.0f, kSkewCard,
                               {is_sel ? (0.09f + mc.x * 0.20f) : 0.06f,
                                is_sel ? (0.11f + mc.y * 0.20f) : 0.09f,
                                is_sel ? (0.16f + mc.z * 0.20f) : 0.16f, 0.95f},
                               {0.03f, 0.05f, 0.10f, 0.95f},
                               {mc.x, mc.y, mc.z, is_sel ? 0.98f : 0.36f},
                               (is_sel && row_focus) ? 2.1f : 1.2f,
                               (is_sel && row_focus) ? (9.0f + 3.5f * pulse) : (is_sel ? 4.0f : 0.0f));
        sdf_ui_.DrawChamferBox(r.x + 6.0f, r.y, std::max(10.0f, r.w - 12.0f), is_sel ? 4.5f : 3.0f, 1.5f, kSkewCard,
                               {mc.x, mc.y, mc.z, is_sel ? 1.0f : 0.48f},
                               {mc.x * 0.8f, mc.y * 0.8f, mc.z * 0.8f, is_sel ? 1.0f : 0.40f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 20.0f, FitTextScale(ModeName(gm), r.w - 16.0f, 1.52f, 1.05f),
                              ModeName(gm), 1.0f, 1.0f, 1.0f, 1.0f);
        const char* adesc = kArcadeDesc[static_cast<size_t>(i)];
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 48.0f, FitTextScale(adesc, r.w - 16.0f, 0.96f, 0.76f),
                              adesc, mc.x * 0.7f + 0.3f, mc.y * 0.7f + 0.3f, mc.z * 0.7f + 0.3f, 0.96f);
        if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
            settings.last_mode = gm;
            selected_row_ = 0;
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    const float list_y0 = tile_y + tile_h + 18.0f;
    const float back_h = 34.0f;
    const float cta_h = 46.0f;
    const float more_h = 32.0f;
    const float back_y = py + ph - back_h - 14.0f;
    const float cta_y = back_y - cta_h - 10.0f;
    const float more_y = cta_y - more_h - 12.0f;
    const float row_gap = 10.0f;
    const float avail_h = std::max(120.0f, (more_y - 12.0f) - list_y0);
    const float row_h = std::clamp((avail_h - row_gap * static_cast<float>(opt_count - 1)) / static_cast<float>(opt_count),
                                   34.0f, 48.0f);

    auto draw_opt = [&](int idx, const char* label, const char* value, const Vec3& col) {
        Rect r{px + 22.0f, list_y0 + static_cast<float>(idx - 1) * (row_h + row_gap), pw - 44.0f, row_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = idx;
        const bool active = (selected_row_ == idx);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.12f : 0.06f, active ? 0.21f : 0.10f, active ? 0.34f : 0.17f, 0.93f},
                               {0.03f, 0.06f, 0.11f, 0.93f},
                               {col.x, col.y, col.z, active ? 0.96f : 0.34f},
                               active ? 1.5f : 1.0f, active ? (7.0f + 2.5f * pulse) : 0.0f);
        sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 5.0f : 3.0f, r.h - 8.0f, 1.5f, kSkewRow,
                               {col.x, col.y, col.z, active ? 1.0f : 0.52f},
                               {col.x * 0.7f, col.y * 0.7f, col.z * 0.7f, active ? 1.0f : 0.42f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
        const float sc = 1.35f;
        const float ty = r.y + (r.h - 8.0f * sc) * 0.5f;
        font.DrawText(r.x + 18.0f, ty, sc, label, 0.84f, 0.90f, 0.96f, 0.96f);
        char vbuf[64]{};
        std::snprintf(vbuf, sizeof(vbuf), "< %s >", value);
        const float vw = BitmapFont::MeasureWidth(vbuf, sc);
        font.DrawText(r.x + r.w - vw - 18.0f, ty, sc, vbuf, col.x, col.y, col.z, 1.0f);
        int delta = 0;
        if (active && right_edge) delta = 1;
        if (active && left_edge) delta = -1;
        if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
            delta = (static_cast<float>(click_x) < r.x + r.w * 0.5f) ? -1 : 1;
        } else if (active && confirm_edge) {
            delta = 1;
        }
        return delta;
    };

    char buf[64]{};
    // 1: Players (1P..4P)
    {
        if (settings.local_players == 1u) std::snprintf(buf, sizeof(buf), "1P SOLO");
        else std::snprintf(buf, sizeof(buf), "%uP SPLIT", static_cast<unsigned>(settings.local_players));
        const int d = draw_opt(1, "PLAYERS", buf, {1.00f, 0.80f, 0.22f});
        if (d != 0) {
            int np = static_cast<int>(settings.local_players) + d;
            if (np < 1) np = cfg::MAX_LOCAL_PLAYERS;
            if (np > cfg::MAX_LOCAL_PLAYERS) np = 1;
            settings.local_players = static_cast<uint8_t>(np);
            if (settings.local_players >= 3u && settings.last_team_size < 2u) settings.last_team_size = 2u;
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 2: Team Size
    {
        std::snprintf(buf, sizeof(buf), "%uv%u", settings.last_team_size, settings.last_team_size);
        const int d = draw_opt(2, "TEAM SIZE", buf, {0.32f, 0.88f, 0.64f});
        if (d != 0) {
            uint8_t min_ts = (settings.local_players >= 3u) ? 2u : 1u;
            int ts = static_cast<int>(settings.last_team_size) + d;
            if (ts < static_cast<int>(min_ts)) ts = 3;
            if (ts > 3) ts = static_cast<int>(min_ts);
            settings.last_team_size = static_cast<uint8_t>(ts);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 3: Difficulty
    {
        const int d = draw_opt(3, "DIFFICULTY", DifficultyName(settings.last_difficulty),
                               DifficultyColor(settings.last_difficulty));
        if (d != 0) {
            constexpr int kNumDiff = 10;
            settings.last_difficulty = static_cast<BotDifficulty>((static_cast<int>(settings.last_difficulty) + kNumDiff + d) % kNumDiff);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 4: Arena (under More Options)
    if (show_more_options_) {
        const cosmetics::ArenaPalette ap = cosmetics::GetArenaPalette(settings.arena_theme);
        const int d = draw_opt(4, "ARENA", cosmetics::ArenaThemeName(settings.arena_theme), ap.ui_accent);
        if (d != 0) {
            int n = static_cast<int>(cosmetics::NUM_ARENA_THEMES);
            settings.arena_theme = static_cast<ArenaTheme>((static_cast<int>(settings.arena_theme) + n + d) % n);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    // MORE OPTIONS toggle
    {
        Rect r{px + 22.0f, more_y, pw - 44.0f, more_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = more_row;
        const bool active = (selected_row_ == more_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.14f : 0.06f, active ? 0.18f : 0.10f, active ? 0.28f : 0.16f, 0.92f},
                               {0.03f, 0.05f, 0.10f, 0.92f},
                               {0.86f, 0.44f, 0.72f, active ? 0.92f : 0.44f}, 1.2f, active ? 5.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 10.0f, 1.18f,
                              show_more_options_ ? "- LESS OPTIONS" : "+ MORE OPTIONS (ARENA)",
                              0.88f, 0.82f, 0.96f, 0.96f);
        if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
            (active && confirm_edge)) {
            show_more_options_ = !show_more_options_;
            selected_row_ = 4;
            PlayUiSfx(UiSound::Toggle);
        }
    }

    bool start_arc = false;
    bool go_back = false;

    // PLAY CTA
    {
        Rect r{px + 22.0f, cta_y, pw - 44.0f, cta_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = cta_row;
        const bool active = (selected_row_ == cta_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 9.0f, kSkewRow,
                               {active ? 0.58f : 0.36f, active ? 0.18f : 0.11f, active ? 0.44f : 0.28f, 0.96f},
                               {0.26f, 0.07f, 0.20f, 0.96f},
                               {1.00f, 0.46f, 0.78f, active ? 1.0f : 0.72f},
                               2.0f, active ? (10.0f + 4.0f * pulse) : 3.0f);
        std::snprintf(buf, sizeof(buf), "PLAY %s", ModeName(settings.last_mode));
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 14.0f, 2.05f, buf, 1.0f, 1.0f, 1.0f, 1.0f);
        if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
            (active && confirm_edge)) {
            PlayUiSfx(UiSound::Select);
            start_arc = true;
        }
    }
    // BACK
    {
        Rect r{px + 22.0f, back_y, pw - 44.0f, back_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = back_row;
        const bool active = (selected_row_ == back_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.22f : 0.10f, active ? 0.34f : 0.15f, active ? 0.50f : 0.24f, 0.94f},
                               {0.05f, 0.08f, 0.14f, 0.94f},
                               {0.50f, 0.72f, 0.96f, active ? 0.95f : 0.50f}, 1.4f, active ? 6.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 11.0f, 1.38f, "< BACK TO PLAY HUB", 0.95f, 0.97f, 1.0f, 1.0f);
        if (!start_arc &&
            ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
             (active && confirm_edge))) {
            PlayUiSfx(UiSound::Back);
            go_back = true;
        }
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (start_arc) {
        if (settings.local_players >= 2u) {
            settings.player_loadouts[0] = settings.loadout;
            OpenPreMatchCarBuilder(settings.local_players, settings.local_team_split,
                                   settings.last_team_size, false, MenuScreen::ArcadeHub);
            return MenuAction::SettingsChanged;
        }
        return MenuAction::StartMatch;
    }
    if (go_back) {
        screen_ = MenuScreen::PlayHub;
        selected_row_ = 2;
        return action;
    }

    DrawFooterBar(font, w, h, "[LEFT/RIGHT] SWITCH MODE / OPTIONS   [ENTER / A] PLAY   [ESC / B] BACK");
    return action;
}

MenuAction MenuHud::HandleSeasonHubMenu(BitmapFont& font, int win_w, int win_h,
                                        InputManager& input, UserSettings& settings,
                                        SeasonState* season) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);
    const bool left_edge = input.ConsumeMenuLeft();
    const bool right_edge = input.ConsumeMenuRight();
    const bool confirm_edge = input.ConsumeMenuConfirm();

    DrawScreenScrim(font, w, h, 0.58f);

    const bool has_active = (season != nullptr && season->active);
    const bool show_create = season_creating_new_ || !has_active;

    const float pw = std::clamp(w * (show_create ? 0.46f : 0.62f), show_create ? 460.0f : 560.0f, show_create ? 600.0f : 820.0f);
    const float px = (w - pw) * 0.5f;
    DrawUnifiedHeaderBar(sdf_ui_, font, px, 22.0f, pw, "SEASON LEAGUE",
                         show_create ? "OFFLINE ROUND-ROBIN CHAMPIONSHIP" : "STANDINGS & NEXT FIXTURE",
                         0.26f, 0.88f, 0.56f,
                         show_create ? "NEW SEASON" : "ACTIVE LEAGUE",
                         ProceduralArt::VectorIcon::Trophy);

    const float py = 92.0f + (1.0f - EaseOutCubic(screen_fade_)) * 12.0f;
    const float ph = std::min(show_create ? (show_more_options_ ? 500.0f : 408.0f) : 558.0f, h - kFooterHeight - 92.0f - 16.0f);
    DrawGlassPanel(sdf_ui_, px, py, pw, ph, 0.26f, 0.88f, 0.56f, 0.94f, 0.0f, 14.0f);
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);

    char buf[96]{};

    if (show_create) {
        const int num_opts = show_more_options_ ? 5 : 3;
        const int more_row = num_opts;
        const int cta_row = num_opts + 1;
        const int back_row = num_opts + 2;
        const int total_rows = num_opts + 3;

        selected_row_ = std::clamp(selected_row_, 0, total_rows - 1);
        if (input.ConsumeMenuUp()) selected_row_ = (selected_row_ + total_rows - 1) % total_rows;
        if (input.ConsumeMenuDown()) selected_row_ = (selected_row_ + 1) % total_rows;

        const float y0 = py + 20.0f;
        const float back_h = 34.0f;
        const float cta_h = 46.0f;
        const float more_h = 32.0f;
        const float back_y = py + ph - back_h - 14.0f;
        const float cta_y = back_y - cta_h - 10.0f;
        const float more_y = cta_y - more_h - 12.0f;
        const float rg = show_more_options_ ? 8.0f : 12.0f;
        const float avail_h = std::max(120.0f, (more_y - 12.0f) - y0);
        const float rh = std::clamp((avail_h - rg * static_cast<float>(num_opts - 1)) / static_cast<float>(num_opts),
                                    34.0f, 52.0f);

        auto draw_row = [&](int idx, const char* label, const char* value, const Vec3& col) {
            Rect r{px + 22.0f, y0 + static_cast<float>(idx) * (rh + rg), pw - 44.0f, rh};
            if (mouse_moved && r.Contains(mx, my)) selected_row_ = idx;
            const bool active = (selected_row_ == idx);
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                                   {active ? 0.12f : 0.06f, active ? 0.21f : 0.10f, active ? 0.34f : 0.17f, 0.93f},
                                   {0.03f, 0.06f, 0.11f, 0.93f},
                                   {col.x, col.y, col.z, active ? 0.96f : 0.34f},
                                   active ? 1.5f : 1.0f, active ? (7.0f + 2.5f * pulse) : 0.0f);
            sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 5.0f : 3.0f, r.h - 8.0f, 1.5f, kSkewRow,
                                   {col.x, col.y, col.z, active ? 1.0f : 0.52f},
                                   {col.x * 0.7f, col.y * 0.7f, col.z * 0.7f, active ? 1.0f : 0.42f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
            const float sc = 1.34f;
            const float ty = r.y + (r.h - 8.0f * sc) * 0.5f;
            font.DrawText(r.x + 18.0f, ty, sc, label, 0.84f, 0.90f, 0.96f, 0.96f);
            char vbuf[64]{};
            std::snprintf(vbuf, sizeof(vbuf), "< %s >", value);
            const float vw = BitmapFont::MeasureWidth(vbuf, sc);
            font.DrawText(r.x + r.w - vw - 18.0f, ty, sc, vbuf, col.x, col.y, col.z, 1.0f);
            int d = 0;
            if (active && right_edge) d = 1;
            if (active && left_edge) d = -1;
            if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
                d = (static_cast<float>(click_x) < r.x + r.w * 0.5f) ? -1 : 1;
            } else if (active && confirm_edge) {
                d = 1;
            }
            return d;
        };

        {
            std::snprintf(buf, sizeof(buf), "%u TEAMS", static_cast<unsigned>(season_draft_teams_));
            const int d = draw_row(0, "LEAGUE", buf, {0.26f, 0.90f, 0.58f});
            if (d != 0) {
                if (season_draft_teams_ == 4u) season_draft_teams_ = (d > 0) ? 6u : 8u;
                else if (season_draft_teams_ == 6u) season_draft_teams_ = (d > 0) ? 8u : 4u;
                else season_draft_teams_ = (d > 0) ? 4u : 6u;
                PlayUiSfx(UiSound::Toggle);
            }
        }
        {
            std::snprintf(buf, sizeof(buf), "%uv%u",
                          static_cast<unsigned>(season_draft_team_size_),
                          static_cast<unsigned>(season_draft_team_size_));
            const int d = draw_row(1, "TEAM SIZE", buf, {0.26f, 0.78f, 1.00f});
            if (d != 0) {
                uint8_t min_ts = (season_draft_players_ >= 2u)
                                     ? ((season_draft_players_ <= 3u) ? season_draft_players_ : 2u)
                                     : 1u;
                int ts = static_cast<int>(season_draft_team_size_) + d;
                if (ts < static_cast<int>(min_ts)) ts = 3;
                if (ts > 3) ts = static_cast<int>(min_ts);
                season_draft_team_size_ = static_cast<uint8_t>(ts);
                PlayUiSfx(UiSound::Toggle);
            }
        }
        {
            const int d = draw_row(2, "DIFFICULTY", DifficultyName(settings.last_difficulty),
                                   DifficultyColor(settings.last_difficulty));
            if (d != 0) {
                constexpr int kNumDiff = 10;
                settings.last_difficulty = static_cast<BotDifficulty>((static_cast<int>(settings.last_difficulty) + kNumDiff + d) % kNumDiff);
                PlayUiSfx(UiSound::Toggle);
            }
        }
        if (show_more_options_) {
            {
                if (season_draft_players_ == 1u) std::snprintf(buf, sizeof(buf), "1P SOLO");
                else std::snprintf(buf, sizeof(buf), "%uP CO-OP", static_cast<unsigned>(season_draft_players_));
                const int d = draw_row(3, "PLAYERS", buf, {1.00f, 0.80f, 0.22f});
                if (d != 0) {
                    int np = static_cast<int>(season_draft_players_) + d;
                    if (np < 1) np = cfg::MAX_LOCAL_PLAYERS;
                    if (np > cfg::MAX_LOCAL_PLAYERS) np = 1;
                    season_draft_players_ = static_cast<uint8_t>(np);
                    const uint8_t min_ts = (season_draft_players_ >= 2u)
                                               ? ((season_draft_players_ <= 3u) ? season_draft_players_ : 2u)
                                               : 1u;
                    if (season_draft_team_size_ < min_ts) season_draft_team_size_ = min_ts;
                    PlayUiSfx(UiSound::Toggle);
                }
            }
            {
                const cosmetics::ArenaPalette ap = cosmetics::GetArenaPalette(settings.arena_theme);
                const int d = draw_row(4, "ARENA", cosmetics::ArenaThemeName(settings.arena_theme), ap.ui_accent);
                if (d != 0) {
                    int n = static_cast<int>(cosmetics::NUM_ARENA_THEMES);
                    settings.arena_theme = static_cast<ArenaTheme>((static_cast<int>(settings.arena_theme) + n + d) % n);
                    PlayUiSfx(UiSound::Toggle);
                }
            }
        }

        // MORE OPTIONS toggle
        {
            Rect r{px + 22.0f, more_y, pw - 44.0f, more_h};
            if (mouse_moved && r.Contains(mx, my)) selected_row_ = more_row;
            const bool active = (selected_row_ == more_row);
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                                   {active ? 0.12f : 0.06f, active ? 0.20f : 0.10f, active ? 0.26f : 0.16f, 0.92f},
                                   {0.03f, 0.06f, 0.11f, 0.92f},
                                   {0.36f, 0.86f, 0.62f, active ? 0.92f : 0.44f}, 1.2f, active ? 5.0f : 0.0f);
            font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 10.0f, 1.18f,
                                  show_more_options_ ? "- LESS OPTIONS" : "+ MORE OPTIONS (CO-OP, ARENA)",
                                  0.78f, 0.94f, 0.86f, 0.96f);
            if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                (active && confirm_edge)) {
                show_more_options_ = !show_more_options_;
                selected_row_ = 3;
                PlayUiSfx(UiSound::Toggle);
            }
        }

        bool start_season = false;
        bool go_back = false;

        {
            Rect r{px + 22.0f, cta_y, pw - 44.0f, cta_h};
            if (mouse_moved && r.Contains(mx, my)) selected_row_ = cta_row;
            const bool active = (selected_row_ == cta_row);
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 9.0f, kSkewRow,
                                   {active ? 0.16f : 0.10f, active ? 0.72f : 0.48f, active ? 0.42f : 0.28f, 0.96f},
                                   {0.06f, 0.34f, 0.18f, 0.96f},
                                   {0.46f, 1.00f, 0.72f, active ? 1.0f : 0.72f},
                                   2.0f, active ? (10.0f + 4.0f * pulse) : 3.0f);
            font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 14.0f, 2.05f, "START NEW SEASON", 1.0f, 1.0f, 1.0f, 1.0f);
            if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                (active && confirm_edge)) {
                PlayUiSfx(UiSound::Select);
                start_season = true;
            }
        }
        {
            Rect r{px + 22.0f, back_y, pw - 44.0f, back_h};
            if (mouse_moved && r.Contains(mx, my)) selected_row_ = back_row;
            const bool active = (selected_row_ == back_row);
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                                   {active ? 0.22f : 0.10f, active ? 0.34f : 0.15f, active ? 0.50f : 0.24f, 0.94f},
                                   {0.05f, 0.08f, 0.14f, 0.94f},
                                   {0.50f, 0.72f, 0.96f, active ? 0.95f : 0.50f}, 1.4f, active ? 6.0f : 0.0f);
            font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 11.0f, 1.38f,
                                  has_active ? "< CANCEL" : "< BACK TO PLAY HUB", 0.95f, 0.97f, 1.0f, 1.0f);
            if (!start_season &&
                ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                 (active && confirm_edge))) {
                PlayUiSfx(UiSound::Back);
                go_back = true;
            }
        }

        sdf_ui_.Flush(nullptr);
        font.Flush();
        if (start_season && season) {
            const uint32_t seed = static_cast<uint32_t>(anim_time_ * 10000.0f) ^ 0x5EA50426u;
            *season = SeasonManager::CreateSeason(
                season_draft_teams_, season_draft_team_size_, season_draft_players_,
                settings.last_difficulty, settings.arena_theme, seed);
            season_creating_new_ = false;
            show_more_options_ = false;
            selected_row_ = 0;
            return MenuAction::SeasonChanged;
        }
        if (go_back) {
            if (has_active) {
                season_creating_new_ = false;
                selected_row_ = 0;
            } else {
                screen_ = MenuScreen::PlayHub;
                selected_row_ = 3;
            }
            return MenuAction::None;
        }

        DrawFooterBar(font, w, h, "[LEFT/RIGHT] CONFIGURE   [ENTER / A] START SEASON   [ESC / B] BACK");
        return MenuAction::None;
    }

    // Active Season Standings + Next Fixture View
    const int kBtns = season->completed ? 2 : 3;
    selected_row_ = std::clamp(selected_row_, 0, kBtns - 1);
    if (input.ConsumeMenuUp() || left_edge) selected_row_ = (selected_row_ + kBtns - 1) % kBtns;
    if (input.ConsumeMenuDown() || right_edge) selected_row_ = (selected_row_ + 1) % kBtns;

    std::snprintf(buf, sizeof(buf), "SEASON LEAGUE  //  %uv%u  //  %s",
                  static_cast<unsigned>(season->team_size), static_cast<unsigned>(season->team_size),
                  DifficultyName(season->difficulty));
    font.DrawText(px + 20.0f, py + 14.0f, 1.85f, buf, 0.98f, 0.99f, 1.0f, 1.0f);

    if (season->completed) {
        const uint8_t rank = SeasonManager::PlayerRank(*season);
        std::snprintf(buf, sizeof(buf), "SEASON COMPLETE!  FINAL POSITION: #%u OF %u%s",
                      static_cast<unsigned>(rank), static_cast<unsigned>(season->num_teams),
                      (rank == 1u) ? "  //  CHAMPIONS!" : "");
        font.DrawText(px + 20.0f, py + 38.0f, 1.08f, buf,
                      (rank == 1u) ? 1.00f : 0.45f, (rank == 1u) ? 0.86f : 0.92f, (rank == 1u) ? 0.24f : 0.76f, 1.0f);
    } else {
        std::snprintf(buf, sizeof(buf), "ROUND %u OF %u  //  %uP CO-OP  //  ARENA: %s",
                      static_cast<unsigned>(season->current_round) + 1u,
                      static_cast<unsigned>(season->total_rounds),
                      static_cast<unsigned>(season->local_players),
                      cosmetics::ArenaThemeName(season->arena_theme));
        font.DrawText(px + 20.0f, py + 38.0f, 1.02f, buf, 0.45f, 0.94f, 0.72f, 0.96f);
    }

    const float tbl_x = px + 18.0f;
    const float tbl_y = py + 62.0f;
    const float tbl_w = pw - 36.0f;
    const float col_rk = tbl_x + 14.0f;
    const float col_tm = tbl_x + 48.0f;
    const float col_w = tbl_x + tbl_w - 230.0f;
    const float col_l = tbl_x + tbl_w - 184.0f;
    const float col_gf = tbl_x + tbl_w - 134.0f;
    const float col_ga = tbl_x + tbl_w - 86.0f;
    const float col_pts = tbl_x + tbl_w - 34.0f;

    sdf_ui_.DrawChamferBox(tbl_x, tbl_y, tbl_w, 24.0f, 5.0f, kSkewRow * 0.5f,
                           {0.10f, 0.16f, 0.26f, 0.94f}, {0.06f, 0.10f, 0.18f, 0.94f},
                           {0.34f, 0.62f, 0.88f, 0.50f}, 1.0f, 0.0f);
    font.DrawText(col_rk, tbl_y + 7.0f, 1.05f, "#", 0.70f, 0.84f, 0.96f, 0.95f);
    font.DrawText(col_tm, tbl_y + 7.0f, 1.05f, "CLUB", 0.70f, 0.84f, 0.96f, 0.95f);
    font.DrawTextCentered(col_w, tbl_y + 7.0f, 1.05f, "W", 0.70f, 0.84f, 0.96f, 0.95f);
    font.DrawTextCentered(col_l, tbl_y + 7.0f, 1.05f, "L", 0.70f, 0.84f, 0.96f, 0.95f);
    font.DrawTextCentered(col_gf, tbl_y + 7.0f, 1.05f, "GF", 0.70f, 0.84f, 0.96f, 0.95f);
    font.DrawTextCentered(col_ga, tbl_y + 7.0f, 1.05f, "GA", 0.70f, 0.84f, 0.96f, 0.95f);
    font.DrawTextCentered(col_pts, tbl_y + 7.0f, 1.05f, "PTS", 1.00f, 0.86f, 0.34f, 0.98f);

    const auto order = SeasonManager::SortedStandingsOrder(*season);
    const uint8_t n_teams = std::min<uint8_t>(season->num_teams, SeasonState::MAX_TEAMS);
    const float st_row_h = (n_teams > 6u) ? 28.0f : 34.0f;
    float cur_y = tbl_y + 28.0f;
    for (uint8_t pos = 0; pos < n_teams; ++pos) {
        const SeasonTeam& tm = season->teams[order[pos]];
        const bool is_p = tm.is_player;
        sdf_ui_.DrawChamferBox(tbl_x, cur_y, tbl_w, st_row_h, 5.0f, kSkewRow * 0.45f,
                               {is_p ? 0.12f : 0.06f, is_p ? 0.27f : 0.10f, is_p ? 0.42f : 0.17f, 0.93f},
                               {is_p ? 0.06f : 0.03f, is_p ? 0.15f : 0.06f, is_p ? 0.26f : 0.11f, 0.93f},
                               {is_p ? 0.32f : 0.26f, is_p ? 0.84f : 0.36f, is_p ? 1.00f : 0.50f, is_p ? 0.92f : 0.28f},
                               is_p ? 1.4f : 0.8f, is_p ? 4.0f : 0.0f);
        if (is_p) {
            sdf_ui_.DrawChamferBox(tbl_x + 2.0f, cur_y + 3.0f, 4.5f, st_row_h - 6.0f, 1.5f, kSkewRow * 0.45f,
                                   {0.22f, 0.78f, 1.00f, 1.0f}, {0.14f, 0.56f, 0.96f, 1.0f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
        }
        const float ty = cur_y + (st_row_h - 10.0f) * 0.5f;
        std::snprintf(buf, sizeof(buf), "%u", static_cast<unsigned>(pos) + 1u);
        font.DrawText(col_rk, ty, 1.20f, buf, (pos == 0u) ? 1.00f : 0.82f, (pos == 0u) ? 0.86f : 0.88f, (pos == 0u) ? 0.28f : 0.96f, 1.0f);
        font.DrawText(col_tm, ty, 1.25f, tm.name.data(), is_p ? 1.00f : 0.90f, is_p ? 0.95f : 0.93f, is_p ? 0.55f : 0.98f, 1.0f);
        std::snprintf(buf, sizeof(buf), "%d", tm.wins);
        font.DrawTextCentered(col_w, ty, 1.20f, buf, 0.45f, 0.96f, 0.66f, 1.0f);
        std::snprintf(buf, sizeof(buf), "%d", tm.losses);
        font.DrawTextCentered(col_l, ty, 1.20f, buf, 0.96f, 0.52f, 0.46f, 1.0f);
        std::snprintf(buf, sizeof(buf), "%d", tm.goals_for);
        font.DrawTextCentered(col_gf, ty, 1.20f, buf, 0.86f, 0.92f, 0.98f, 1.0f);
        std::snprintf(buf, sizeof(buf), "%d", tm.goals_against);
        font.DrawTextCentered(col_ga, ty, 1.20f, buf, 0.80f, 0.86f, 0.94f, 1.0f);
        std::snprintf(buf, sizeof(buf), "%d", tm.points);
        font.DrawTextCentered(col_pts, ty, 1.30f, buf, 1.00f, 0.86f, 0.34f, 1.0f);
        cur_y += st_row_h + 3.0f;
    }

    const float fx_y = cur_y + 8.0f;
    const SeasonFixture* next_fx = SeasonManager::NextPlayerFixture(*season);
    sdf_ui_.DrawChamferBox(tbl_x, fx_y, tbl_w, 48.0f, 8.0f, kSkewRow * 0.6f,
                           {0.07f, 0.13f, 0.22f, 0.95f}, {0.04f, 0.07f, 0.14f, 0.95f},
                           {0.26f, 0.88f, 0.56f, 0.86f}, 1.4f, 4.0f);
    if (next_fx != nullptr) {
        const uint8_t opp_idx = (next_fx->home_team == 0u) ? next_fx->away_team : next_fx->home_team;
        std::snprintf(buf, sizeof(buf), "NEXT MATCH (RD %u):  %s   VS   %s",
                      static_cast<unsigned>(next_fx->round) + 1u,
                      season->teams[0].name.data(),
                      season->teams[opp_idx].name.data());
        font.DrawTextCentered(tbl_x + tbl_w * 0.5f, fx_y + 17.0f, 1.50f, buf, 1.0f, 1.0f, 1.0f, 1.0f);
    } else {
        const uint8_t champ = order[0];
        std::snprintf(buf, sizeof(buf), "LEAGUE CHAMPION:  %s  (%d PTS)",
                      season->teams[champ].name.data(), season->teams[champ].points);
        font.DrawTextCentered(tbl_x + tbl_w * 0.5f, fx_y + 17.0f, 1.55f, buf, 1.00f, 0.88f, 0.28f, 1.0f);
    }

    bool act_play = false;
    bool act_builder = false;
    bool act_new = false;
    bool act_back = false;

    const float btn_y = fx_y + 58.0f;
    int btn_idx = 0;
    if (!season->completed) {
        Rect r{tbl_x, btn_y, tbl_w * 0.48f, 44.0f};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = btn_idx;
        const bool active = (selected_row_ == btn_idx);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 8.0f, kSkewRow,
                               {active ? 0.16f : 0.10f, active ? 0.72f : 0.48f, active ? 0.42f : 0.28f, 0.96f},
                               {0.06f, 0.34f, 0.18f, 0.96f},
                               {0.56f, 1.00f, 0.74f, active ? 1.0f : 0.72f},
                               2.0f, active ? (9.0f + 4.0f * pulse) : 2.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 14.0f, 1.80f, "PLAY NEXT MATCH", 1.0f, 1.0f, 1.0f, 1.0f);
        if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
            (active && confirm_edge)) {
            PlayUiSfx(UiSound::Select);
            if (season->local_players >= 2u) {
                act_builder = true;
            } else {
                act_play = true;
            }
        }
        ++btn_idx;
    }

    {
        const float nx = season->completed ? tbl_x : (tbl_x + tbl_w * 0.50f);
        const float nw = season->completed ? (tbl_w * 0.48f) : (tbl_w * 0.24f);
        Rect r{nx, btn_y, nw, 44.0f};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = btn_idx;
        const bool active = (selected_row_ == btn_idx);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 8.0f, kSkewRow,
                               {active ? 0.44f : 0.18f, active ? 0.30f : 0.14f, active ? 0.12f : 0.08f, 0.94f},
                               {0.18f, 0.11f, 0.05f, 0.94f},
                               {1.00f, 0.72f, 0.24f, active ? 0.98f : 0.58f}, 1.5f, active ? 7.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 15.0f, 1.35f, "NEW SEASON", 1.0f, 0.94f, 0.72f, 1.0f);
        if (!act_play && !act_builder &&
            ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
             (active && confirm_edge))) {
            PlayUiSfx(UiSound::Toggle);
            act_new = true;
        }
        ++btn_idx;
    }

    {
        const float bx = season->completed ? (tbl_x + tbl_w * 0.50f) : (tbl_x + tbl_w * 0.76f);
        const float bw = season->completed ? (tbl_w * 0.50f) : (tbl_w * 0.24f);
        Rect r{bx, btn_y, bw, 44.0f};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = btn_idx;
        const bool active = (selected_row_ == btn_idx);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 8.0f, kSkewRow,
                               {active ? 0.22f : 0.10f, active ? 0.34f : 0.15f, active ? 0.50f : 0.24f, 0.94f},
                               {0.05f, 0.08f, 0.14f, 0.94f},
                               {0.50f, 0.72f, 0.96f, active ? 0.98f : 0.52f}, 1.5f, active ? 7.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 15.0f, 1.35f, "< BACK", 0.96f, 0.98f, 1.0f, 1.0f);
        if (!act_play && !act_builder && !act_new &&
            ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
             (active && confirm_edge))) {
            PlayUiSfx(UiSound::Back);
            act_back = true;
        }
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (act_builder) {
        settings.player_loadouts[0] = settings.loadout;
        OpenPreMatchCarBuilder(season->local_players, LocalTeamSplit::Coop,
                               season->team_size, true, MenuScreen::SeasonHub);
        return MenuAction::None;
    }
    if (act_play) {
        return MenuAction::StartSeasonMatch;
    }
    if (act_new) {
        season_creating_new_ = true;
        selected_row_ = 0;
        return MenuAction::None;
    }
    if (act_back) {
        screen_ = MenuScreen::PlayHub;
        selected_row_ = 3;
        return MenuAction::None;
    }

    DrawFooterBar(font, w, h, "[D-PAD / MOUSE] SELECT   [ENTER / A] PLAY NEXT MATCH   [ESC / B] BACK TO PLAY HUB");
    return MenuAction::None;
}

MenuAction MenuHud::HandlePlaySetupMenu(BitmapFont& font, int win_w, int win_h,
                                        InputManager& input, UserSettings& settings) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);
    const bool left_edge = input.ConsumeMenuLeft();
    const bool right_edge = input.ConsumeMenuRight();
    const bool confirm_edge = input.ConsumeMenuConfirm();

    DrawScreenScrim(font, w, h, 0.58f);

    const bool is_spec = settings.spectator_mode;
    if (!is_spec) {
        settings.local_players = std::clamp<uint8_t>(settings.local_players, 1u, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
    }
    const bool is_split = !is_spec && (settings.local_players >= 2u);

    auto enforce_min_team_size = [&]() {
        if (is_split) {
            uint8_t min_ts = 1u;
            if (settings.local_team_split == LocalTeamSplit::Coop) {
                min_ts = (settings.local_players <= 3u) ? settings.local_players : 2u;
            } else {
                min_ts = static_cast<uint8_t>((settings.local_players + 1u) / 2u);
            }
            if (settings.last_team_size < min_ts) {
                settings.last_team_size = min_ts;
            }
        }
    };
    enforce_min_team_size();

    // Core (4): Mode, Team Size, Difficulty/Blue Bots, Players | More Options: Arena + Mutators (+ Orange Bots or Split Layout/Split)
    const int extra_opts = show_more_options_ ? ((is_spec ? 2 : (is_split ? 3 : 1)) + 4) : 0;
    const int num_selectors = 4 + extra_opts;
    const int more_row = num_selectors;
    const int cta_row = more_row + 1;
    const int back_row = cta_row + 1;
    const int total_rows = back_row + 1;

    selected_row_ = std::clamp(selected_row_, 0, total_rows - 1);
    if (input.ConsumeMenuUp()) selected_row_ = (selected_row_ + total_rows - 1) % total_rows;
    if (input.ConsumeMenuDown()) selected_row_ = (selected_row_ + 1) % total_rows;

    const float pw = std::clamp(w * 0.45f, 450.0f, 580.0f);
    const float px = (w - pw) * 0.5f;
    char hdr_badge[64]{};
    std::snprintf(hdr_badge, sizeof(hdr_badge), "%s %uv%u%s",
                  ModeName(settings.last_mode), settings.last_team_size, settings.last_team_size,
                  is_spec ? " [SPEC]" : "");
    DrawUnifiedHeaderBar(sdf_ui_, font, px, 22.0f, pw, is_spec ? "SPECTATOR MATCH" : "QUICK MATCH",
                         is_spec ? "WATCH BOT VS BOT WITH DIRECTOR & PLAYER CAMS"
                                 : (is_split ? "SPLITSCREEN EXHIBITION + 60s CAR BUILDER" : "EXHIBITION MATCH VS BOTS"),
                         is_spec ? 0.88f : 0.16f, is_spec ? 0.44f : 0.74f, 1.00f,
                         hdr_badge, ProceduralArt::VectorIcon::Arrow);

    const float py = 92.0f + (1.0f - EaseOutCubic(screen_fade_)) * 12.0f;
    const float ph = std::min(show_more_options_ ? (is_split ? 640.0f : 580.0f) : 444.0f, h - kFooterHeight - 92.0f - 16.0f);
    DrawGlassPanel(sdf_ui_, px, py, pw, ph, 0.16f, 0.74f, 1.00f, 0.93f, 0.0f, 14.0f);

    MenuAction action = MenuAction::None;
    const float row_y0 = py + 20.0f;
    const float back_h = 34.0f;
    const float cta_h = 48.0f;
    const float more_h = 32.0f;
    const float back_y = py + ph - back_h - 14.0f;
    const float cta_y = back_y - cta_h - 10.0f;
    const float more_y = cta_y - more_h - 12.0f;
    const float row_gap = show_more_options_ ? 7.0f : 12.0f;
    const float avail_sel_h = std::max(140.0f, (more_y - 12.0f) - row_y0);
    const float row_h = std::clamp((avail_sel_h - static_cast<float>(num_selectors - 1) * row_gap) / static_cast<float>(num_selectors),
                                   30.0f, 52.0f);
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);

    auto draw_selector = [&](int idx, const char* label, const char* value, const Vec3& val_col) {
        Rect r{px + 22.0f, row_y0 + static_cast<float>(idx) * (row_h + row_gap), pw - 44.0f, row_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = idx;
        const bool active = (selected_row_ == idx);

        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.12f : 0.06f, active ? 0.21f : 0.10f, active ? 0.34f : 0.17f, 0.93f},
                               {0.03f, 0.06f, 0.11f, 0.93f},
                               {val_col.x, val_col.y, val_col.z, active ? 0.96f : 0.34f},
                               active ? 1.5f : 1.0f, active ? (7.0f + 2.5f * pulse) : 0.0f);
        sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 5.0f : 3.0f, r.h - 8.0f, 1.5f, kSkewRow,
                               {val_col.x, val_col.y, val_col.z, active ? 1.0f : 0.52f},
                               {val_col.x * 0.7f, val_col.y * 0.7f, val_col.z * 0.7f, active ? 1.0f : 0.42f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

        const float sc = (row_h < 38.0f) ? 1.22f : 1.38f;
        const float ty = r.y + (r.h - 8.0f * sc) * 0.5f;
        font.DrawText(r.x + 18.0f, ty, sc, label, 0.84f, 0.90f, 0.96f, 0.96f);
        char vbuf[64]{};
        std::snprintf(vbuf, sizeof(vbuf), "< %s >", value);
        const float vsc = FitTextScale(vbuf, r.w * 0.58f, sc, 0.85f);
        const float vw = BitmapFont::MeasureWidth(vbuf, vsc);
        font.DrawText(r.x + r.w - vw - 18.0f, ty, vsc, vbuf, val_col.x, val_col.y, val_col.z, 1.0f);

        int delta = 0;
        if (active && right_edge) delta = 1;
        if (active && left_edge) delta = -1;
        if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
            delta = (static_cast<float>(click_x) < r.x + r.w * 0.5f) ? -1 : 1;
        } else if (active && confirm_edge) {
            delta = 1;
        }
        return delta;
    };

    char buf[64]{};
    int row_idx = 0;

    // 0: Mode
    {
        const int d = draw_selector(row_idx++, "MODE", ModeName(settings.last_mode), ModeColor(settings.last_mode));
        if (d != 0) {
            int cur = std::clamp(static_cast<int>(settings.last_mode), 0, 3);
            settings.last_mode = static_cast<GameMode>((cur + 4 + d) % 4);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 1: Team Size
    {
        std::snprintf(buf, sizeof(buf), "%uv%u", settings.last_team_size, settings.last_team_size);
        const int d = draw_selector(row_idx++, "TEAM SIZE", buf, {0.32f, 0.88f, 0.64f});
        if (d != 0) {
            uint8_t min_ts = 1u;
            if (settings.local_players >= 2u) {
                min_ts = (settings.local_team_split == LocalTeamSplit::Coop)
                             ? ((settings.local_players <= 3u) ? settings.local_players : 2u)
                             : static_cast<uint8_t>((settings.local_players + 1u) / 2u);
            }
            int ts = static_cast<int>(settings.last_team_size) + d;
            if (ts < static_cast<int>(min_ts)) ts = 3;
            if (ts > 3) ts = static_cast<int>(min_ts);
            settings.last_team_size = static_cast<uint8_t>(ts);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 2: Difficulty (or Blue Bots when Spectating)
    {
        const int d = draw_selector(row_idx++, is_spec ? "BLUE BOTS" : "DIFFICULTY",
                                    DifficultyName(settings.last_difficulty),
                                    DifficultyColor(settings.last_difficulty));
        if (d != 0) {
            constexpr int kNumDifficulties = 10;
            int next = (static_cast<int>(settings.last_difficulty) + kNumDifficulties + d) % kNumDifficulties;
            settings.last_difficulty = static_cast<BotDifficulty>(next);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }
    // 3: Players (0 = SPECTATE, 1 = 1P SOLO, 2..4 = SPLIT)
    {
        if (is_spec) std::snprintf(buf, sizeof(buf), "SPECTATE (BOTS)");
        else if (settings.local_players == 1u) std::snprintf(buf, sizeof(buf), "1P SOLO");
        else std::snprintf(buf, sizeof(buf), "%uP SPLIT", static_cast<unsigned>(settings.local_players));
        const int d = draw_selector(row_idx++, "PLAYERS", buf,
                                    is_spec ? Vec3{0.88f, 0.44f, 1.00f} : Vec3{0.98f, 0.78f, 0.24f});
        if (d != 0) {
            int cur = is_spec ? 0 : static_cast<int>(settings.local_players);
            int next = (cur + 5 + d) % 5; // 0..4
            if (next == 0) {
                settings.spectator_mode = true;
            } else {
                settings.spectator_mode = false;
                settings.local_players = static_cast<uint8_t>(next);
            }
            enforce_min_team_size();
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    if (show_more_options_) {
        if (is_spec) {
            const int d_ob = draw_selector(row_idx++, "ORANGE BOTS",
                                           DifficultyName(settings.spectator_orange_difficulty),
                                           DifficultyColor(settings.spectator_orange_difficulty));
            if (d_ob != 0) {
                constexpr int kNumDifficulties = 10;
                int next = (static_cast<int>(settings.spectator_orange_difficulty) + kNumDifficulties + d_ob) % kNumDifficulties;
                settings.spectator_orange_difficulty = static_cast<BotDifficulty>(next);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
        const cosmetics::ArenaPalette play_apal = cosmetics::GetArenaPalette(settings.arena_theme);
        const int d_arena = draw_selector(row_idx++, "ARENA",
                                          cosmetics::ArenaThemeName(settings.arena_theme),
                                          play_apal.ui_accent);
        if (d_arena != 0) {
            int n = static_cast<int>(cosmetics::NUM_ARENA_THEMES);
            settings.arena_theme = static_cast<ArenaTheme>((static_cast<int>(settings.arena_theme) + n + d_arena) % n);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
        if (is_split) {
            const int d_lay = draw_selector(row_idx++, "LAYOUT",
                                            SplitLayoutName(settings.local_players, settings.split_layout),
                                            {0.42f, 0.84f, 1.00f});
            if (d_lay != 0 && settings.local_players < 4u) {
                settings.split_layout = (settings.split_layout == SplitScreenLayout::Horizontal)
                                            ? SplitScreenLayout::Vertical
                                            : SplitScreenLayout::Horizontal;
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
            const int d_ts = draw_selector(row_idx++, "TEAMS",
                                           (settings.local_team_split == LocalTeamSplit::Coop) ? "CO-OP" : "VERSUS",
                                           {1.00f, 0.56f, 0.24f});
            if (d_ts != 0) {
                settings.local_team_split = (settings.local_team_split == LocalTeamSplit::Versus)
                                                ? LocalTeamSplit::Coop
                                                : LocalTeamSplit::Versus;
                enforce_min_team_size();
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
        // Mutators (#4)
        {
            const char* g_lbl = (settings.mutators.gravity == MutatorGravity::Low)   ? "LOW (MOON)"
                              : (settings.mutators.gravity == MutatorGravity::Heavy) ? "HEAVY"
                                                                                     : "NORMAL";
            const int dg = draw_selector(row_idx++, "GRAVITY", g_lbl, {0.42f, 0.88f, 1.0f});
            if (dg != 0) {
                settings.mutators.gravity = static_cast<MutatorGravity>((static_cast<int>(settings.mutators.gravity) + 3 + dg) % 3);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
            const char* b_lbl = (settings.mutators.boost == MutatorBoost::Unlimited)    ? "UNLIMITED"
                              : (settings.mutators.boost == MutatorBoost::AutoRecharge) ? "AUTO-REFILL"
                                                                                        : "STANDARD";
            const int db = draw_selector(row_idx++, "MUTATOR BOOST", b_lbl, {1.0f, 0.68f, 0.22f});
            if (db != 0) {
                settings.mutators.boost = static_cast<MutatorBoost>((static_cast<int>(settings.mutators.boost) + 3 + db) % 3);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
            const char* bl_lbl = (settings.mutators.ball == MutatorBall::SuperBouncy) ? "SUPER BOUNCE"
                               : (settings.mutators.ball == MutatorBall::Heavy)       ? "HEAVY BALL"
                                                                                      : "STANDARD";
            const int dbl = draw_selector(row_idx++, "BALL PHYSICS", bl_lbl, {0.35f, 0.94f, 0.65f});
            if (dbl != 0) {
                settings.mutators.ball = static_cast<MutatorBall>((static_cast<int>(settings.mutators.ball) + 3 + dbl) % 3);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
            const char* sp_lbl = (settings.mutators.speed == MutatorGameSpeed::Turbo)  ? "TURBO 1.25x"
                               : (settings.mutators.speed == MutatorGameSpeed::SlowMo) ? "SLOW-MO 0.75x"
                                                                                       : "NORMAL 1.0x";
            const int dsp = draw_selector(row_idx++, "GAME SPEED", sp_lbl, {0.92f, 0.48f, 1.0f});
            if (dsp != 0) {
                settings.mutators.speed = static_cast<MutatorGameSpeed>((static_cast<int>(settings.mutators.speed) + 3 + dsp) % 3);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
    }

    // MORE OPTIONS toggle
    {
        Rect r{px + 22.0f, more_y, pw - 44.0f, more_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = more_row;
        const bool active = (selected_row_ == more_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.12f : 0.06f, active ? 0.19f : 0.10f, active ? 0.28f : 0.16f, 0.92f},
                               {0.03f, 0.06f, 0.11f, 0.92f},
                               {0.36f, 0.72f, 0.96f, active ? 0.92f : 0.44f}, 1.2f, active ? 5.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 10.0f, 1.18f,
                              show_more_options_ ? "- LESS OPTIONS"
                                                 : (is_spec ? "+ MORE OPTIONS (ORANGE BOTS, ARENA)"
                                                            : (is_split ? "+ MORE OPTIONS (ARENA, LAYOUT, TEAMS)" : "+ MORE OPTIONS (ARENA)")),
                              0.78f, 0.90f, 0.98f, 0.96f);
        if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
            (active && confirm_edge)) {
            show_more_options_ = !show_more_options_;
            selected_row_ = 4;
            PlayUiSfx(UiSound::Toggle);
        }
    }

    bool go_kickoff = false;
    bool go_back = false;

    // KICKOFF primary CTA
    {
        Rect r{px + 22.0f, cta_y, pw - 44.0f, cta_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = cta_row;
        const bool active = (selected_row_ == cta_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 9.0f, kSkewRow,
                               {active ? 0.16f : 0.10f, active ? 0.72f : 0.48f, active ? 0.42f : 0.28f, 0.96f},
                               {0.06f, 0.34f, 0.18f, 0.96f},
                               {active ? 0.72f : 0.32f, 1.0f, active ? 0.78f : 0.56f, 0.96f},
                               2.0f, active ? (10.0f + 4.0f * pulse) : 3.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (cta_h - 17.0f) * 0.5f,
                              (is_split || is_spec) ? 1.92f : 2.15f,
                              is_spec ? "WATCH MATCH" : (is_split ? "BUILD CARS & KICKOFF" : "KICKOFF"),
                              1.0f, 1.0f, 1.0f, 1.0f);
        if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
            (active && confirm_edge)) {
            PlayUiSfx(UiSound::Select);
            go_kickoff = true;
        }
    }

    // BACK button
    {
        Rect r{px + 22.0f, back_y, pw - 44.0f, back_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = back_row;
        const bool active = (selected_row_ == back_row);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {active ? 0.22f : 0.10f, active ? 0.34f : 0.15f, active ? 0.50f : 0.24f, 0.94f},
                               {0.05f, 0.08f, 0.14f, 0.94f},
                               {0.50f, 0.72f, 0.96f, active ? 0.95f : 0.50f}, 1.4f, active ? 6.0f : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (back_h - 11.0f) * 0.5f, 1.38f, "< BACK TO PLAY HUB", 0.95f, 0.97f, 1.0f, 1.0f);
        if (!go_kickoff &&
            ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
             (active && confirm_edge))) {
            PlayUiSfx(UiSound::Back);
            go_back = true;
        }
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (go_kickoff) {
        if (is_split) {
            settings.player_loadouts[0] = settings.loadout;
            OpenPreMatchCarBuilder(settings.local_players, settings.local_team_split,
                                   settings.last_team_size, false, MenuScreen::PlaySetup);
            return MenuAction::SettingsChanged;
        }
        return MenuAction::StartMatch;
    }
    if (go_back) {
        screen_ = MenuScreen::PlayHub;
        selected_row_ = 0;
        return action;
    }

    DrawFooterBar(font, w, h, "[LEFT/RIGHT / CLICK] CHANGE   [ENTER / A] KICKOFF   [ESC / B] BACK");
    return action;
}

MenuAction MenuHud::HandleOptionsMenu(BitmapFont& font, int win_w, int win_h,
                                      InputManager& input, UserSettings& settings) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);
    const bool from_pause = (options_return_screen_ == MenuScreen::PauseMenu);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);
    const bool left_edge = input.ConsumeMenuLeft();
    const bool right_edge = input.ConsumeMenuRight();
    const bool confirm_edge = input.ConsumeMenuConfirm();

    DrawScreenScrim(font, w, h, from_pause ? 0.74f : 0.60f);

    // 0..2: Video/Audio, 3..7: Camera Settings, 8: Reset Camera Defaults, 9: Controls, 10: Back
    constexpr int kNumRows = 11;
    selected_row_ = std::clamp(selected_row_, 0, kNumRows - 1);
    if (input.ConsumeMenuUp()) {
        selected_row_ = (selected_row_ + kNumRows - 1) % kNumRows;
    }
    if (input.ConsumeMenuDown()) {
        selected_row_ = (selected_row_ + 1) % kNumRows;
    }

    const float pw = std::clamp(w * 0.45f, 440.0f, 570.0f);
    const float px = (w - pw) * 0.5f;
    DrawUnifiedHeaderBar(sdf_ui_, font, px, 20.0f, pw, "OPTIONS",
                         "VIDEO, CAMERA, AUDIO & INPUT SETTINGS",
                         0.34f, 0.84f, 0.56f,
                         from_pause ? "IN-MATCH" : "GLOBAL",
                         ProceduralArt::VectorIcon::Sound);

    const float py = 86.0f + (1.0f - EaseOutCubic(screen_fade_)) * 12.0f;
    const float ph = std::min(532.0f, h - kFooterHeight - 86.0f - 12.0f);
    DrawGlassPanel(sdf_ui_, px, py, pw, ph, 0.34f, 0.84f, 0.56f, 0.94f, 0.0f, 14.0f);

    const float top_pad = 14.0f;
    const float sec_h = 18.0f;
    const float sec_gap = 6.0f;
    const float row_gap = (ph < 480.0f) ? 4.0f : 5.0f;
    const float bottom_pad = 12.0f;
    const float non_row_h = top_pad + (sec_h * 2.0f) + (sec_gap * 2.0f) + bottom_pad + row_gap * 10.0f;
    const float row_h = std::clamp((ph - non_row_h) / static_cast<float>(kNumRows), 23.0f, 38.0f);
    const float text_scale = (row_h < 30.0f) ? 1.18f : 1.38f;
    const float text_h = 8.0f * text_scale;
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);

    MenuAction action = MenuAction::None;
    char buf[64]{};

    float cur_y = py + top_pad;

    // Section 1 header: VIDEO & AUDIO
    sdf_ui_.DrawChamferBox(px + 18.0f, cur_y + 2.0f, 4.0f, 12.0f, 1.5f, kSkewPill,
                           {0.48f, 0.88f, 0.66f, 0.96f}, {0.32f, 0.72f, 0.50f, 0.96f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f);
    font.DrawText(px + 28.0f, cur_y + 3.0f, 1.02f, "VIDEO & AUDIO", 0.48f, 0.88f, 0.66f, 0.96f);
    cur_y += sec_h;

    std::array<float, kNumRows> row_ys{};
    for (int i = 0; i < 3; ++i) {
        row_ys[static_cast<size_t>(i)] = cur_y;
        cur_y += row_h + row_gap;
    }

    // Section 2 header: CAMERA SETTINGS
    cur_y += sec_gap - row_gap;
    sdf_ui_.DrawChamferBox(px + 18.0f, cur_y + 2.0f, 4.0f, 12.0f, 1.5f, kSkewPill,
                           {0.34f, 0.80f, 1.00f, 0.96f}, {0.16f, 0.58f, 0.90f, 0.96f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f);
    font.DrawText(px + 28.0f, cur_y + 3.0f, 1.02f, "CAMERA SETTINGS", 0.38f, 0.80f, 1.00f, 0.96f);
    cur_y += sec_h;

    for (int i = 3; i < 8; ++i) {
        row_ys[static_cast<size_t>(i)] = cur_y;
        cur_y += row_h + row_gap;
    }

    cur_y += sec_gap;
    for (int i = 8; i < kNumRows; ++i) {
        row_ys[static_cast<size_t>(i)] = cur_y;
        cur_y += row_h + row_gap;
    }

    auto draw_opt = [&](int idx, const char* label, const char* value, bool is_btn,
                        float br = 0.20f, float bg = 0.48f, float bb = 0.84f,
                        float acc_r = 0.34f, float acc_g = 0.84f, float acc_b = 0.56f,
                        ProceduralArt::VectorIcon btn_icon = ProceduralArt::VectorIcon::Arrow) {
        Rect r{px + 18.0f, row_ys[static_cast<size_t>(idx)], pw - 36.0f, row_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = idx;
        const bool active = (selected_row_ == idx);
        const float ty = r.y + (r.h - text_h) * 0.5f;

        if (is_btn) {
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                                   {active ? br : 0.07f, active ? bg : 0.11f, active ? bb : 0.19f, 0.95f},
                                   {active ? br * 0.55f : 0.04f, active ? bg * 0.55f : 0.06f, active ? bb * 0.55f : 0.12f, 0.95f},
                                   {active ? 0.92f : br, active ? 0.98f : bg, active ? 1.0f : bb, active ? 0.98f : 0.56f},
                                   active ? 1.8f : 1.2f, active ? (8.0f + 3.0f * pulse) : 0.0f);
            sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 5.0f : 3.0f, r.h - 8.0f, 1.5f, kSkewRow,
                                   {br, bg, bb, 1.0f}, {br * 0.7f, bg * 0.7f, bb * 0.7f, 1.0f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
            ProceduralArt::DrawVectorIcon(font, btn_icon, r.x + 26.0f, r.y + r.h * 0.5f,
                                          std::clamp(r.h * 0.48f, 11.0f, 16.0f),
                                          active ? 1.0f : br, active ? 1.0f : bg, active ? 1.0f : bb, 0.96f);
            font.DrawTextCentered(r.x + r.w * 0.5f, ty, text_scale, label, 1.0f, 1.0f, 1.0f, 1.0f);
        } else {
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 6.0f, kSkewRow,
                                   {active ? 0.12f : 0.06f, active ? 0.21f : 0.10f, active ? 0.34f : 0.17f, 0.93f},
                                   {0.03f, 0.06f, 0.11f, 0.93f},
                                   {acc_r, acc_g, acc_b, active ? 0.96f : 0.34f},
                                   active ? 1.5f : 1.0f, active ? (7.0f + 2.5f * pulse) : 0.0f);
            sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 5.0f : 3.0f, r.h - 8.0f, 1.5f, kSkewRow,
                                   {acc_r, acc_g, acc_b, active ? 1.0f : 0.52f},
                                   {acc_r * 0.7f, acc_g * 0.7f, acc_b * 0.7f, active ? 1.0f : 0.42f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
            font.DrawText(r.x + 16.0f, ty, text_scale, label, 0.86f, 0.91f, 0.97f, 1.0f);
            const float vw = BitmapFont::MeasureWidth(value, text_scale);
            font.DrawText(r.x + r.w - vw - 16.0f, ty, text_scale, value, 0.98f, 0.84f, 0.34f, 1.0f);
        }
        bool trig = (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                    (active && confirm_edge);
        int delta = 0;
        if (active && right_edge) delta = 1;
        if (active && left_edge) delta = -1;
        if (!is_btn && trig) {
            if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
                delta = (static_cast<float>(click_x) < r.x + r.w * 0.5f) ? -1 : 1;
            } else {
                delta = 1;
            }
        }
        return std::pair<bool, int>{trig, delta};
    };

    // 0: Resolution Scale
    {
        const int pct = static_cast<int>(std::round(settings.resolution_scale * 100.0f));
        std::snprintf(buf, sizeof(buf), "< %d%% >", pct);
        auto [trig, d] = draw_opt(0, "RESOLUTION SCALE", buf, false);
        (void)trig;
        if (d != 0) {
            static constexpr std::array<float, 3> kScales = {0.50f, 0.75f, 1.00f};
            int cur = 2;
            if (settings.resolution_scale < 0.62f) cur = 0;
            else if (settings.resolution_scale < 0.88f) cur = 1;
            cur = (cur + 3 + d) % 3;
            settings.resolution_scale = kScales[static_cast<size_t>(cur)];
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    // 1: VSync
    {
        std::snprintf(buf, sizeof(buf), "< %s >", settings.vsync ? "ON" : "OFF");
        auto [trig, d] = draw_opt(1, "VSYNC", buf, false);
        (void)trig;
        if (d != 0) {
            settings.vsync = !settings.vsync;
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    // 2: Master Volume
    {
        const int vol_pct = static_cast<int>(std::round(settings.master_volume * 100.0f));
        std::snprintf(buf, sizeof(buf), "< %d%% >", vol_pct);
        auto [trig, d] = draw_opt(2, "MASTER VOLUME", buf, false);
        (void)trig;
        if (d != 0) {
            int next_pct = vol_pct + d * 10;
            if (next_pct > 100) next_pct = 0;
            if (next_pct < 0) next_pct = 100;
            settings.master_volume = static_cast<float>(next_pct) / 100.0f;
            if (ui_audio_ != nullptr) {
                ui_audio_->SetMasterVolume(settings.master_volume);
            }
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    CameraSettings& cam = settings.camera;

    // 3: CAM FOV (60..120, step 5)
    {
        const int fov = static_cast<int>(std::round(cam.fov_deg));
        std::snprintf(buf, sizeof(buf), "< %d >", fov);
        auto [trig, d] = draw_opt(3, "CAM FOV", buf, false, 0.2f, 0.48f, 0.84f, 0.28f, 0.78f, 1.00f);
        (void)trig;
        if (d != 0) {
            cam.fov_deg = std::clamp(std::round(cam.fov_deg) + static_cast<float>(d) * 5.0f, 60.0f, 120.0f);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    // 4: CAM DISTANCE (100..400, step 10)
    {
        const int dist = static_cast<int>(std::round(cam.distance));
        std::snprintf(buf, sizeof(buf), "< %d >", dist);
        auto [trig, d] = draw_opt(4, "CAM DISTANCE", buf, false, 0.2f, 0.48f, 0.84f, 0.28f, 0.78f, 1.00f);
        (void)trig;
        if (d != 0) {
            cam.distance = std::clamp(std::round(cam.distance) + static_cast<float>(d) * 10.0f, 100.0f, 400.0f);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    // 5: CAM HEIGHT (40..200, step 10)
    {
        const int ch = static_cast<int>(std::round(cam.height));
        std::snprintf(buf, sizeof(buf), "< %d >", ch);
        auto [trig, d] = draw_opt(5, "CAM HEIGHT", buf, false, 0.2f, 0.48f, 0.84f, 0.28f, 0.78f, 1.00f);
        (void)trig;
        if (d != 0) {
            cam.height = std::clamp(std::round(cam.height) + static_cast<float>(d) * 10.0f, 40.0f, 200.0f);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    // 6: CAM ANGLE (-15..0, step 1)
    {
        const int ang = static_cast<int>(std::round(cam.angle_deg));
        std::snprintf(buf, sizeof(buf), "< %d >", ang);
        auto [trig, d] = draw_opt(6, "CAM ANGLE", buf, false, 0.2f, 0.48f, 0.84f, 0.28f, 0.78f, 1.00f);
        (void)trig;
        if (d != 0) {
            cam.angle_deg = std::clamp(std::round(cam.angle_deg) + static_cast<float>(d) * 1.0f, -15.0f, 0.0f);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    // 7: CAM STIFFNESS (0.00..1.00, step 0.05)
    {
        std::snprintf(buf, sizeof(buf), "< %.2f >", cam.stiffness);
        auto [trig, d] = draw_opt(7, "CAM STIFFNESS", buf, false, 0.2f, 0.48f, 0.84f, 0.28f, 0.78f, 1.00f);
        (void)trig;
        if (d != 0) {
            const float next = std::round((cam.stiffness + static_cast<float>(d) * 0.05f) * 20.0f) / 20.0f;
            cam.stiffness = std::clamp(next, 0.0f, 1.0f);
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
    }

    // 8: Reset Camera Defaults
    if (draw_opt(8, "RESET CAMERA DEFAULTS", "", true, 0.78f, 0.50f, 0.14f,
                 0.96f, 0.70f, 0.20f, ProceduralArt::VectorIcon::Alert).first) {
        settings.camera = CameraSettings{};
        PlayUiSfx(UiSound::Toggle);
        action = MenuAction::SettingsChanged;
    }

    // 9: Controls Rebinding
    bool go_controls = false;
    if (draw_opt(9, "CONTROLS & KEYBINDS", "", true, 0.18f, 0.54f, 0.94f,
                 0.26f, 0.76f, 1.00f, ProceduralArt::VectorIcon::Controller).first) {
        PlayUiSfx(UiSound::Select);
        go_controls = true;
    }

    // 10: Back
    bool go_back = false;
    if (!go_controls &&
        draw_opt(10, from_pause ? "BACK TO PAUSE MENU" : "BACK TO MAIN MENU", "", true, 0.26f, 0.40f, 0.58f,
                 0.50f, 0.72f, 0.96f, ProceduralArt::VectorIcon::Arrow).first) {
        PlayUiSfx(UiSound::Back);
        go_back = true;
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (go_controls) {
        controls_return_screen_ = MenuScreen::Options;
        screen_ = MenuScreen::Controls;
        selected_row_ = 0;
        return action;
    }
    if (go_back) {
        screen_ = options_return_screen_;
        selected_row_ = 0;
        return action;
    }

    DrawFooterBar(font, w, h, "[LEFT/RIGHT] ADJUST   [ENTER / CLICK] SELECT   [ESC] BACK");
    return action;
}

MenuAction MenuHud::HandlePauseMenu(BitmapFont& font, int win_w, int win_h,
                                    InputManager& input, UserSettings& settings,
                                    const MatchConfig& match_cfg, const MatchState& match_state) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);

    // Cinematic dim overlay over the paused live match / training session
    DrawScreenScrim(font, w, h, 0.72f);

    if (match_cfg.mode == GameMode::TrainingPack) {
        const float pw = std::min(490.0f, w - 40.0f);
        const float ph = std::min(516.0f, h - 28.0f);
        const float px = (w - pw) * 0.5f;
        const float py = (h - ph) * 0.5f;
        const float cx = px + pw * 0.5f;

        DrawGlassPanel(sdf_ui_, px, py, pw, ph, 0.96f, 0.72f, 0.24f, 0.95f, 0.0f, 14.0f);

        char title_buf[64]{};
        std::snprintf(title_buf, sizeof(title_buf), "%s  //  TRAINING",
                      TrainingCategoryName(match_state.training.category));
        font.DrawTextCentered(cx, py + 18.0f, 2.15f, title_buf, 0.98f, 0.99f, 1.0f, 1.0f);

        char meta_buf[80]{};
        const unsigned shot_num = static_cast<unsigned>(match_state.training.shot_index) + 1u;
        const unsigned shot_cnt = std::max(1u, static_cast<unsigned>(match_state.training.shot_count));
        std::snprintf(meta_buf, sizeof(meta_buf), "SHOT %u/%u  |  PASSED: %u/%u",
                      shot_num, shot_cnt,
                      static_cast<unsigned>(match_state.training.shots_completed), shot_cnt);
        const float mw = BitmapFont::MeasureWidth(meta_buf, 1.15f) + 28.0f;
        sdf_ui_.DrawChamferBox(cx - mw * 0.5f, py + 43.0f, mw, 22.0f, 5.0f, kSkewPill,
                               {0.07f, 0.11f, 0.18f, 0.94f}, {0.04f, 0.06f, 0.11f, 0.94f},
                               {0.96f, 0.72f, 0.24f, 0.75f}, 1.1f, 2.0f);
        font.DrawTextCentered(cx, py + 49.0f, 1.15f, meta_buf, 0.98f, 0.84f, 0.36f, 0.96f);

        constexpr int kNumRows = 7;
        selected_row_ = std::clamp(selected_row_, 0, kNumRows - 1);
        if (input.ConsumeMenuUp()) selected_row_ = (selected_row_ + kNumRows - 1) % kNumRows;
        if (input.ConsumeMenuDown()) selected_row_ = (selected_row_ + 1) % kNumRows;

        int click_x = 0, click_y = 0;
        const bool clicked = input.ConsumeLeftClick(click_x, click_y);
        const bool confirm_edge = input.ConsumeMenuConfirm();
        const float mx = static_cast<float>(input.MouseX());
        const float my = static_cast<float>(input.MouseY());
        const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);

        struct PackPauseBtn {
            const char* label;
            float r, g, b;
            ProceduralArt::VectorIcon icon;
        };
        const std::array<PackPauseBtn, kNumRows> btns = {{
            {"RESUME",             0.16f, 0.78f, 0.48f, ProceduralArt::VectorIcon::Boost},
            {"RESET SHOT [R]",     0.20f, 0.64f, 0.98f, ProceduralArt::VectorIcon::Arrow},
            {"NEXT SHOT",          0.96f, 0.68f, 0.20f, ProceduralArt::VectorIcon::Arrow},
            {"PREVIOUS SHOT",      0.56f, 0.52f, 0.96f, ProceduralArt::VectorIcon::Arrow},
            {"RESTART PACK",       0.92f, 0.52f, 0.16f, ProceduralArt::VectorIcon::Trophy},
            {"OPTIONS & CONTROLS", 0.32f, 0.74f, 0.86f, ProceduralArt::VectorIcon::Sound},
            {"EXIT TO MAIN MENU",  0.86f, 0.32f, 0.22f, ProceduralArt::VectorIcon::Alert},
        }};

        const float list_y0 = py + 76.0f;
        const float row_gap = 8.0f;
        const float btn_h = std::clamp((ph - 114.0f - row_gap * (kNumRows - 1)) / static_cast<float>(kNumRows),
                                       34.0f, 46.0f);

        MenuAction ret_act = MenuAction::None;
        bool open_opts = false;

        for (int i = 0; i < kNumRows; ++i) {
            Rect r{px + 26.0f, list_y0 + static_cast<float>(i) * (btn_h + row_gap), pw - 52.0f, btn_h};
            if (mouse_moved && r.Contains(mx, my)) selected_row_ = i;
            const bool active = (selected_row_ == i);
            const auto& b = btns[static_cast<size_t>(i)];

            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 8.0f, kSkewRow,
                                   {active ? (0.10f + b.r * 0.26f) : 0.07f,
                                    active ? (0.12f + b.g * 0.26f) : 0.11f,
                                    active ? (0.16f + b.b * 0.26f) : 0.18f, 0.95f},
                                   {0.03f, 0.06f, 0.11f, 0.95f},
                                   {b.r, b.g, b.b, active ? 0.98f : 0.44f},
                                   active ? 1.8f : 1.1f, active ? (8.0f + 3.0f * pulse) : 0.0f);
            sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 6.0f : 4.0f, r.h - 8.0f, 1.5f, kSkewRow,
                                   {b.r, b.g, b.b, 1.0f}, {b.r * 0.7f, b.g * 0.7f, b.b * 0.7f, 1.0f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
            ProceduralArt::DrawVectorIcon(font, b.icon, r.x + 26.0f, r.y + r.h * 0.5f,
                                          15.0f, active ? 1.0f : b.r, active ? 1.0f : b.g, active ? 1.0f : b.b, 0.96f);
            font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (r.h - 12.0f) * 0.5f, 1.55f,
                                  b.label, 1.0f, 1.0f, 1.0f, 1.0f);

            const bool trig = (ret_act == MenuAction::None && !open_opts) &&
                              ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                               (active && confirm_edge));
            if (trig) {
                if (i == 0) { PlayUiSfx(UiSound::Select); ret_act = MenuAction::ResumeMatch; }
                else if (i == 1) { PlayUiSfx(UiSound::Select); ret_act = MenuAction::TrainingResetShot; }
                else if (i == 2) { PlayUiSfx(UiSound::Select); ret_act = MenuAction::TrainingNextShot; }
                else if (i == 3) { PlayUiSfx(UiSound::Select); ret_act = MenuAction::TrainingPrevShot; }
                else if (i == 4) { PlayUiSfx(UiSound::Select); ret_act = MenuAction::TrainingRestartPack; }
                else if (i == 5) { PlayUiSfx(UiSound::Select); open_opts = true; }
                else if (i == 6) { PlayUiSfx(UiSound::Back); ret_act = MenuAction::ReturnToMainMenu; }
            }
        }

        font.DrawTextCentered(cx, py + ph - 20.0f, 1.05f, "[ESC] RESUME TRAINING", 0.72f, 0.84f, 0.92f, 0.90f);
        sdf_ui_.Flush(nullptr);
        font.Flush();
        if (open_opts) {
            options_return_screen_ = MenuScreen::PauseMenu;
            screen_ = MenuScreen::Options;
            selected_row_ = 0;
            return MenuAction::None;
        }
        return ret_act;
    }

    if (match_cfg.mode == GameMode::FreePlay) {
        // Dedicated Rocket League Free Play Pause Menu with live Training settings!
        const float pw = std::min(520.0f, w - 40.0f);
        const float ph = std::min(564.0f, h - 28.0f);
        const float px = (w - pw) * 0.5f;
        const float py = (h - ph) * 0.5f;
        const float cx = px + pw * 0.5f;

        DrawGlassPanel(sdf_ui_, px, py, pw, ph, 0.18f, 0.92f, 0.60f, 0.95f, 0.0f, 14.0f);

        font.DrawTextCentered(cx, py + 16.0f, 2.2f, "FREE PLAY  //  TRAINING", 0.96f, 0.99f, 1.0f, 1.0f);
        font.DrawTextCentered(cx, py + 44.0f, 1.06f,
                              "ADJUST TRAINING SETTINGS LIVE WITHOUT LEAVING THE PITCH",
                              0.52f, 0.92f, 0.74f, 0.92f);

        constexpr int kNumRows = 10;
        selected_row_ = std::clamp(selected_row_, 0, kNumRows - 1);
        if (input.ConsumeMenuUp()) selected_row_ = (selected_row_ + kNumRows - 1) % kNumRows;
        if (input.ConsumeMenuDown()) selected_row_ = (selected_row_ + 1) % kNumRows;

        int click_x = 0, click_y = 0;
        const bool clicked = input.ConsumeLeftClick(click_x, click_y);
        const bool confirm_edge = input.ConsumeMenuConfirm();
        const bool left_edge = input.ConsumeMenuLeft();
        const bool right_edge = input.ConsumeMenuRight();
        const float mx = static_cast<float>(input.MouseX());
        const float my = static_cast<float>(input.MouseY());
        const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);

        const float list_y0 = py + 70.0f;
        const float row_gap = 7.0f;
        const float row_h = std::clamp((ph - 106.0f - row_gap * (kNumRows - 1)) / static_cast<float>(kNumRows),
                                       34.0f, 44.0f);

        MenuAction action = MenuAction::None;
        bool open_garage = false;
        bool open_opts = false;
        FreePlaySettings& fp = settings.freeplay;
        char buf[64]{};

        auto draw_item = [&](int idx, const char* label, const char* value, bool is_btn,
                             float ar, float ag, float ab) {
            Rect r{px + 24.0f, list_y0 + static_cast<float>(idx) * (row_h + row_gap), pw - 48.0f, row_h};
            if (mouse_moved && r.Contains(mx, my)) selected_row_ = idx;
            const bool active = (selected_row_ == idx);
            const float ty = r.y + (r.h - 11.0f) * 0.5f;

            if (is_btn) {
                sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 8.0f, kSkewRow,
                                       {active ? (0.10f + ar * 0.26f) : 0.07f,
                                        active ? (0.12f + ag * 0.26f) : 0.11f,
                                        active ? (0.16f + ab * 0.26f) : 0.18f, 0.95f},
                                       {0.03f, 0.06f, 0.11f, 0.95f},
                                       {ar, ag, ab, active ? 0.98f : 0.44f},
                                       active ? 1.8f : 1.1f, active ? (8.0f + 3.0f * pulse) : 0.0f);
                sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 6.0f : 4.0f, r.h - 8.0f, 1.5f, kSkewRow,
                                       {ar, ag, ab, 1.0f}, {ar * 0.7f, ag * 0.7f, ab * 0.7f, 1.0f},
                                       {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
                font.DrawTextCentered(r.x + r.w * 0.5f, ty, 1.50f, label, 1.0f, 1.0f, 1.0f, 1.0f);
            } else {
                sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                                       {active ? 0.11f : 0.06f, active ? 0.22f : 0.10f, active ? 0.28f : 0.17f, 0.93f},
                                       {0.03f, 0.06f, 0.11f, 0.93f},
                                       {ar, ag, ab, active ? 0.96f : 0.34f},
                                       active ? 1.5f : 1.0f, active ? (7.0f + 2.5f * pulse) : 0.0f);
                sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 5.0f : 3.0f, r.h - 8.0f, 1.5f, kSkewRow,
                                       {ar, ag, ab, active ? 1.0f : 0.55f},
                                       {ar * 0.7f, ag * 0.7f, ab * 0.7f, active ? 1.0f : 0.45f},
                                       {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
                font.DrawText(r.x + 16.0f, ty, 1.35f, label, 0.86f, 0.93f, 0.98f, 1.0f);
                const float vw = BitmapFont::MeasureWidth(value, 1.36f);
                font.DrawText(r.x + r.w - vw - 16.0f, ty, 1.36f, value, ar, ag, ab, 1.0f);
            }

            const bool trig = (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                              (active && confirm_edge);
            int delta = 0;
            if (active && right_edge) delta = 1;
            if (active && left_edge) delta = -1;
            if (!is_btn && trig) {
                if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
                    delta = (static_cast<float>(click_x) < r.x + r.w * 0.5f) ? -1 : 1;
                } else {
                    delta = 1;
                }
            }
            return std::pair<bool, int>{trig, delta};
        };

        if (draw_item(0, "RESUME FREE PLAY", "", true, 0.14f, 0.74f, 0.44f).first) {
            PlayUiSfx(UiSound::Select);
            action = MenuAction::ResumeMatch;
        } else if (draw_item(1, "RESET BALL & CAR  [R]", "", true, 0.18f, 0.62f, 0.96f).first) {
            PlayUiSfx(UiSound::Select);
            action = MenuAction::ResetFreePlayShot;
        }
        {
            std::snprintf(buf, sizeof(buf), "< %s >", TrainingBoostModeName(fp.boost_mode));
            const int d = draw_item(2, "BOOST MODE", buf, false, 1.00f, 0.82f, 0.24f).second;
            if (d != 0) {
                fp.boost_mode = static_cast<TrainingBoostMode>((static_cast<int>(fp.boost_mode) + 3 + d) % 3);
                PlayUiSfx(UiSound::Toggle);
                if (action == MenuAction::None) action = MenuAction::SettingsChanged;
            }
        }
        {
            const int pct = static_cast<int>(std::round(fp.game_speed * 100.0f));
            std::snprintf(buf, sizeof(buf), "< %d%% >", pct);
            const int d = draw_item(3, "GAME SPEED", buf, false, 0.42f, 0.84f, 1.00f).second;
            if (d != 0) {
                int next = pct + d * 10;
                if (next < 50) next = 100;
                if (next > 100) next = 50;
                fp.game_speed = static_cast<float>(next) / 100.0f;
                PlayUiSfx(UiSound::Toggle);
                if (action == MenuAction::None) action = MenuAction::SettingsChanged;
            }
        }
        {
            std::snprintf(buf, sizeof(buf), "< %s >", fp.disable_goal_reset ? "ON (NO RESET)" : "OFF (RESET)");
            if (draw_item(4, "DISABLE GOAL RESET", buf, false, 0.34f, 0.94f, 0.58f).second != 0) {
                fp.disable_goal_reset = !fp.disable_goal_reset;
                PlayUiSfx(UiSound::Toggle);
                if (action == MenuAction::None) action = MenuAction::SettingsChanged;
            }
        }
        {
            std::snprintf(buf, sizeof(buf), "< %s >", fp.show_controls_hud ? "VISIBLE" : "HIDDEN");
            if (draw_item(5, "BALL HOTKEYS HUD", buf, false, 0.76f, 0.86f, 1.00f).second != 0) {
                fp.show_controls_hud = !fp.show_controls_hud;
                PlayUiSfx(UiSound::Toggle);
                if (action == MenuAction::None) action = MenuAction::SettingsChanged;
            }
        }
        {
            std::snprintf(buf, sizeof(buf), "< %s >", fp.bot_autopilot ? "ON (NEURAL)" : "OFF");
            if (draw_item(6, "BOT AUTO-PILOT  [6]", buf, false,
                          fp.bot_autopilot ? 0.96f : 0.62f,
                          fp.bot_autopilot ? 0.42f : 0.72f,
                          fp.bot_autopilot ? 1.00f : 0.84f).second != 0) {
                fp.bot_autopilot = !fp.bot_autopilot;
                PlayUiSfx(UiSound::Toggle);
                if (action == MenuAction::None) action = MenuAction::SettingsChanged;
            }
        }
        {
            char garage_lbl[72]{};
            std::snprintf(garage_lbl, sizeof(garage_lbl), "GARAGE  (%s)", cosmetics::BodyName(settings.loadout.body));
            if (draw_item(7, garage_lbl, "", true, 0.94f, 0.56f, 0.14f).first && action == MenuAction::None) {
                PlayUiSfx(UiSound::Select);
                open_garage = true;
            }
        }
        if (draw_item(8, "OPTIONS & CONTROLS", "", true, 0.32f, 0.68f, 0.78f).first &&
            action == MenuAction::None && !open_garage) {
            PlayUiSfx(UiSound::Select);
            open_opts = true;
        }
        if (draw_item(9, "EXIT TO MAIN MENU", "", true, 0.84f, 0.32f, 0.20f).first &&
            action == MenuAction::None && !open_garage && !open_opts) {
            PlayUiSfx(UiSound::Back);
            action = MenuAction::ReturnToMainMenu;
        }

        font.DrawTextCentered(cx, py + ph - 20.0f, 1.05f, "[LEFT/RIGHT] ADJUST   [ESC] RESUME FREE PLAY",
                              0.68f, 0.84f, 0.86f, 0.90f);
        sdf_ui_.Flush(nullptr);
        font.Flush();
        if (open_garage) {
            OpenGarage(MenuScreen::PauseMenu);
            return action;
        }
        if (open_opts) {
            options_return_screen_ = MenuScreen::PauseMenu;
            screen_ = MenuScreen::Options;
            selected_row_ = 0;
            return action;
        }
        return action;
    }

    const float pw = std::min(470.0f, w - 40.0f);
    const float ph = std::min(484.0f, h - kFooterHeight - 32.0f);
    const float px = (w - pw) * 0.5f;
    const float py = (h - kFooterHeight - ph) * 0.5f;
    const float cx = px + pw * 0.5f;

    DrawGlassPanel(sdf_ui_, px, py, pw, ph, 0.24f, 0.72f, 1.00f, 0.95f, 0.0f, 14.0f);
    // Split Blue / Orange top team accent bar
    sdf_ui_.DrawChamferBox(px + 8.0f, py, pw * 0.5f - 10.0f, 4.0f, 2.0f, kSkewRow,
                           {0.00f, 0.72f, 1.00f, 0.98f}, {0.12f, 0.42f, 1.00f, 0.98f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 3.0f);
    sdf_ui_.DrawChamferBox(px + pw * 0.5f + 2.0f, py, pw * 0.5f - 10.0f, 4.0f, 2.0f, kSkewRow,
                           {1.00f, 0.42f, 0.00f, 0.98f}, {1.00f, 0.62f, 0.00f, 0.98f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 3.0f);

    font.DrawTextCentered(cx, py + 18.0f, 2.45f, "PAUSED", 0.98f, 0.99f, 1.0f, 1.0f);

    // Compact live match scoreboard strip inside the Pause header
    const float sb_y = py + 56.0f;
    sdf_ui_.DrawChamferBox(px + 24.0f, sb_y, pw - 48.0f, 44.0f, 7.0f, kSkewCard,
                           {0.08f, 0.13f, 0.22f, 0.94f}, {0.04f, 0.07f, 0.13f, 0.94f},
                           {0.34f, 0.60f, 0.88f, 0.65f}, 1.2f, 2.0f);
    sdf_ui_.DrawChamferBox(px + 24.0f, sb_y + 3.0f, 6.0f, 38.0f, 2.0f, kSkewCard,
                           {0.00f, 0.72f, 1.00f, 0.98f}, {0.12f, 0.42f, 1.00f, 0.98f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
    sdf_ui_.DrawChamferBox(px + pw - 30.0f, sb_y + 3.0f, 6.0f, 38.0f, 2.0f, kSkewCard,
                           {1.00f, 0.42f, 0.00f, 0.98f}, {1.00f, 0.62f, 0.00f, 0.98f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

    char score_buf[64]{};
    const int sec_total = std::max(0, static_cast<int>(std::ceil(match_state.time_remaining)));
    const int mins = sec_total / 60;
    const int secs = sec_total % 60;
    std::snprintf(score_buf, sizeof(score_buf), "BLUE %d  -  %d ORANGE",
                  match_state.blue_score, match_state.orange_score);
    font.DrawTextCentered(cx, sb_y + 7.0f, 1.62f, score_buf, 0.98f, 0.98f, 1.0f, 1.0f);

    char meta_buf[80]{};
    std::snprintf(meta_buf, sizeof(meta_buf), "%s %uv%u  //  %s%d:%02d",
                  ModeName(match_cfg.mode), match_cfg.team_size, match_cfg.team_size,
                  match_state.is_overtime ? "+" : "", mins, secs);
    font.DrawTextCentered(cx, sb_y + 27.0f, 1.05f, meta_buf, 0.72f, 0.84f, 0.96f, 0.92f);

    constexpr int kNumRows = 6; // 0=Resume, 1=Restart, 2=Garage, 3=Options, 4=MainMenu, 5=Quit
    selected_row_ = std::clamp(selected_row_, 0, kNumRows - 1);
    if (input.ConsumeMenuUp()) {
        selected_row_ = (selected_row_ + kNumRows - 1) % kNumRows;
    }
    if (input.ConsumeMenuDown()) {
        selected_row_ = (selected_row_ + 1) % kNumRows;
    }

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const bool confirm_edge = input.ConsumeMenuConfirm();
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);

    char garage_lbl[72]{};
    std::snprintf(garage_lbl, sizeof(garage_lbl), "GARAGE  (%s)", cosmetics::BodyName(settings.loadout.body));

    struct PauseBtn {
        const char* label;
        float r, g, b;
        ProceduralArt::VectorIcon icon;
    };
    const std::array<PauseBtn, kNumRows> btns = {{
        {"RESUME MATCH",       0.16f, 0.76f, 0.44f, ProceduralArt::VectorIcon::Boost},
        {"RESTART MATCH",      0.18f, 0.60f, 0.98f, ProceduralArt::VectorIcon::Arrow},
        {garage_lbl,           0.98f, 0.58f, 0.16f, ProceduralArt::VectorIcon::Trophy},
        {"OPTIONS & CONTROLS", 0.34f, 0.74f, 0.86f, ProceduralArt::VectorIcon::Sound},
        {"LEAVE TO MAIN MENU", 0.86f, 0.40f, 0.18f, ProceduralArt::VectorIcon::Arrow},
        {"QUIT TO DESKTOP",    0.86f, 0.24f, 0.26f, ProceduralArt::VectorIcon::Alert},
    }};

    const float list_y0 = py + 114.0f;
    const float btn_gap = 8.0f;
    const float btn_h = std::clamp((ph - 146.0f - btn_gap * (kNumRows - 1)) / static_cast<float>(kNumRows), 32.0f, 44.0f);

    MenuAction ret_act = MenuAction::None;
    bool open_garage = false;
    bool open_opts = false;

    for (int i = 0; i < kNumRows; ++i) {
        Rect r{px + 28.0f, list_y0 + static_cast<float>(i) * (btn_h + btn_gap), pw - 56.0f, btn_h};
        if (mouse_moved && r.Contains(mx, my)) selected_row_ = i;
        const bool active = (selected_row_ == i);
        const auto& b = btns[static_cast<size_t>(i)];

        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 8.0f, kSkewRow,
                               {active ? (0.10f + b.r * 0.26f) : 0.07f,
                                active ? (0.12f + b.g * 0.26f) : 0.11f,
                                active ? (0.16f + b.b * 0.26f) : 0.18f, 0.95f},
                               {0.03f, 0.06f, 0.11f, 0.95f},
                               {b.r, b.g, b.b, active ? 0.98f : 0.44f},
                               active ? 1.8f : 1.1f, active ? (8.0f + 3.0f * pulse) : 0.0f);
        sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 4.0f, active ? 6.0f : 4.0f, r.h - 8.0f, 1.5f, kSkewRow,
                               {b.r, b.g, b.b, 1.0f}, {b.r * 0.7f, b.g * 0.7f, b.b * 0.7f, 1.0f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
        ProceduralArt::DrawVectorIcon(font, b.icon, r.x + 26.0f, r.y + r.h * 0.5f,
                                      15.0f, active ? 1.0f : b.r, active ? 1.0f : b.g, active ? 1.0f : b.b, 0.96f);
        const float bsc = FitTextScale(b.label, r.w - 64.0f, 1.65f, 1.10f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (r.h - 8.0f * bsc) * 0.5f, bsc, b.label, 1.0f, 1.0f, 1.0f, 1.0f);

        const bool trig = (ret_act == MenuAction::None && !open_garage && !open_opts) &&
                          ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                           (active && confirm_edge));
        if (trig) {
            if (i == 0) { PlayUiSfx(UiSound::Select); ret_act = MenuAction::ResumeMatch; }
            else if (i == 1) { PlayUiSfx(UiSound::Select); ret_act = MenuAction::RestartMatch; }
            else if (i == 2) { PlayUiSfx(UiSound::Select); open_garage = true; }
            else if (i == 3) { PlayUiSfx(UiSound::Select); open_opts = true; }
            else if (i == 4) { PlayUiSfx(UiSound::Back); ret_act = MenuAction::ReturnToMainMenu; }
            else if (i == 5) { PlayUiSfx(UiSound::Back); ret_act = MenuAction::QuitApp; }
        }
    }

    font.DrawTextCentered(cx, py + ph - 20.0f, 1.05f, "[ESC] RESUME MATCH", 0.70f, 0.80f, 0.92f, 0.90f);
    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (open_garage) {
        OpenGarage(MenuScreen::PauseMenu);
        return MenuAction::None;
    }
    if (open_opts) {
        options_return_screen_ = MenuScreen::PauseMenu;
        screen_ = MenuScreen::Options;
        selected_row_ = 0;
        return MenuAction::None;
    }
    if (ret_act != MenuAction::None) {
        return ret_act;
    }

    DrawFooterBar(font, w, h, "[UP/DOWN / MOUSE] NAVIGATE   [ENTER / CLICK] SELECT   [ESC] RESUME");
    return MenuAction::None;
}

MenuAction MenuHud::HandleControlsMenu(BitmapFont& font, int win_w, int win_h,
                                       InputManager& input, UserSettings& settings) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);

    DrawScreenScrim(font, w, h, 0.80f);

    const float panel_w = std::min(750.0f, w - 40.0f);
    const float panel_h = std::min(596.0f, h - kFooterHeight - 28.0f);
    const float px = (w - panel_w) * 0.5f;
    const float py = std::max(14.0f, (h - kFooterHeight - panel_h) * 0.5f) + (1.0f - EaseOutCubic(screen_fade_)) * 10.0f;

    DrawGlassPanel(sdf_ui_, px, py, panel_w, panel_h, 0.24f, 0.62f, 0.98f, 0.96f, 0.0f, 14.0f);

    const float cx = w * 0.5f;
    ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Controller,
                                  px + 34.0f, py + 23.0f, 20.0f, 0.32f, 0.82f, 1.00f, 0.98f);
    font.DrawTextCentered(cx, py + 13.0f, 1.95f, "CONTROLS & KEYBINDS", 0.95f, 0.97f, 1.0f, 1.0f);

    // Visual Gamepad Button Glyph Legend (centered inside skewed chamfered pills)
    const ControllerType pad_vis = (active_controller_type_ != ControllerType::None)
                                       ? active_controller_type_
                                       : ControllerType::Xbox;
    const float gy = py + 45.0f;
    struct PadHint {
        GamepadGlyph glyph;
        const char* label;
    };
    static constexpr std::array<PadHint, 6> kPadHints = {{
        {GamepadGlyph::RightTrigger, "DRIVE"},
        {GamepadGlyph::South,        "JUMP"},
        {GamepadGlyph::East,         "BOOST"},
        {GamepadGlyph::West,         "DRIFT"},
        {GamepadGlyph::North,        "BALLCAM"},
        {GamepadGlyph::RightBumper,  "ITEM"},
    }};
    const float slot_w = (panel_w - 48.0f) / 6.0f;
    for (size_t idx = 0; idx < kPadHints.size(); ++idx) {
        const auto& ph_item = kPadHints[idx];
        const float cell_x = px + 24.0f + static_cast<float>(idx) * slot_w;
        sdf_ui_.DrawChamferBox(cell_x + 2.0f, gy - 11.0f, slot_w - 6.0f, 22.0f, 5.0f, kSkewPill,
                               {0.07f, 0.12f, 0.21f, 0.90f}, {0.04f, 0.07f, 0.13f, 0.90f},
                               {0.28f, 0.62f, 0.94f, 0.45f}, 1.0f, 0.0f);
        const float sx = cell_x + 15.0f;
        ProceduralArt::DrawControllerGlyph(font, pad_vis, ph_item.glyph, sx, gy, 15.0f, 1.0f);
        const float lsc = FitTextScale(ph_item.label, slot_w - 30.0f, 0.94f, 0.70f);
        font.DrawText(sx + 13.0f, gy - 4.0f, lsc, ph_item.label, 0.68f, 0.86f, 0.98f, 0.96f);
    }

    const int num_actions = static_cast<int>(InputManager::NUM_BINDABLE_ACTIONS);
    const int total_rows = num_actions + 2; // + Reset Defaults, + Back

    selected_row_ = std::clamp(selected_row_, 0, total_rows - 1);
    if (!input.IsCapturingRebind()) {
        if (input.ConsumeMenuUp()) {
            selected_row_ = (selected_row_ + total_rows - 1) % total_rows;
        }
        if (input.ConsumeMenuDown()) {
            selected_row_ = (selected_row_ + 1) % total_rows;
        }
    }

    int click_x = 0, click_y = 0;
    const bool clicked = !input.IsCapturingRebind() && input.ConsumeLeftClick(click_x, click_y);
    const bool confirm_edge = !input.IsCapturingRebind() && input.ConsumeMenuConfirm();
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);

    const float list_y0 = py + 66.0f;
    const float btn_h = 34.0f;
    const float btn_y = py + panel_h - btn_h - 12.0f;
    const float row_gap = 4.0f;
    const float avail_list_h = std::max(240.0f, (btn_y - 10.0f) - list_y0);
    const float row_h = std::clamp((avail_list_h - row_gap * static_cast<float>(num_actions - 1)) / static_cast<float>(num_actions),
                                   20.0f, 28.0f);
    const float row_txt_sc = (row_h < 24.0f) ? 1.15f : 1.34f;

    MenuAction action = MenuAction::None;

    for (int i = 0; i < num_actions; ++i) {
        Rect r{px + 24.0f, list_y0 + static_cast<float>(i) * (row_h + row_gap), panel_w - 48.0f, row_h};
        if (!input.IsCapturingRebind() && mouse_moved && r.Contains(mx, my)) {
            selected_row_ = i;
        }
        const bool is_capturing = input.IsCapturingRebind() && (static_cast<int>(input.RebindActionIndex()) == i);
        const bool active = (selected_row_ == i) || is_capturing;
        const float ar = is_capturing ? 1.00f : 0.24f;
        const float ag = is_capturing ? 0.72f : 0.76f;
        const float ab = is_capturing ? 0.22f : 1.00f;

        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 5.0f, kSkewRow,
                               {is_capturing ? 0.34f : (active ? 0.12f : 0.06f),
                                is_capturing ? 0.20f : (active ? 0.21f : 0.10f),
                                is_capturing ? 0.08f : (active ? 0.34f : 0.17f), 0.93f},
                               {is_capturing ? 0.18f : 0.03f,
                                is_capturing ? 0.10f : 0.06f,
                                is_capturing ? 0.04f : 0.11f, 0.93f},
                               {ar, ag, ab, active ? 0.98f : 0.30f},
                               active ? 1.5f : 0.9f, active ? (6.5f + 2.5f * pulse) : 0.0f);
        sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 3.0f, active ? 5.0f : 3.0f, r.h - 6.0f, 1.5f, kSkewRow,
                               {ar, ag, ab, active ? 1.0f : 0.45f},
                               {ar * 0.7f, ag * 0.7f, ab * 0.7f, active ? 1.0f : 0.35f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

        const float ty = r.y + (r.h - 8.0f * row_txt_sc) * 0.5f;
        font.DrawText(r.x + 14.0f, ty, row_txt_sc,
                      InputManager::GetActionName(static_cast<size_t>(i)),
                      0.88f, 0.92f, 0.98f, 1.0f);

        std::string key_label = is_capturing
                                    ? "[PRESS KEY OR MOUSE - ESC CANCEL]"
                                    : InputManager::FormatControlBind(*InputManager::GetBindSlot(settings.bindings, static_cast<size_t>(i)));
        float kw = BitmapFont::MeasureWidth(key_label, row_txt_sc);
        font.DrawText(r.x + r.w - kw - 14.0f, ty, row_txt_sc, key_label,
                      is_capturing ? 1.0f : 0.98f,
                      is_capturing ? 0.86f : 0.82f,
                      is_capturing ? 0.30f : 0.38f, 1.0f);

        if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
            (selected_row_ == i && confirm_edge)) {
            PlayUiSfx(UiSound::Select);
            input.BeginRebind(static_cast<size_t>(i));
        }
    }

    // Bottom buttons: Reset Defaults (idx = num_actions) & Back (idx = num_actions + 1)
    const float btn_w = (panel_w - 64.0f) * 0.5f;
    Rect reset_rect{px + 24.0f, btn_y, btn_w, btn_h};
    Rect back_rect{px + 40.0f + btn_w, btn_y, btn_w, btn_h};

    if (!input.IsCapturingRebind() && mouse_moved) {
        if (reset_rect.Contains(mx, my)) selected_row_ = num_actions;
        if (back_rect.Contains(mx, my)) selected_row_ = num_actions + 1;
    }

    auto draw_btn = [&](const Rect& r, int idx, const char* txt, float cr, float cg, float cb) {
        bool act = (selected_row_ == idx);
        sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                               {act ? cr : 0.08f, act ? cg : 0.12f, act ? cb : 0.20f, 0.95f},
                               {act ? cr * 0.55f : 0.04f, act ? cg * 0.55f : 0.07f, act ? cb * 0.55f : 0.13f, 0.95f},
                               {act ? 0.95f : cr, act ? 0.98f : cg, act ? 1.0f : cb, act ? 0.98f : 0.58f},
                               act ? 1.7f : 1.2f, act ? (8.0f + 3.0f * pulse) : 0.0f);
        font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (r.h - 12.0f) * 0.5f, 1.45f, txt, 1.0f, 1.0f, 1.0f, 1.0f);
        return (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
               (act && confirm_edge);
    };

    if (draw_btn(reset_rect, num_actions, "RESET DEFAULTS", 0.78f, 0.46f, 0.14f)) {
        PlayUiSfx(UiSound::Toggle);
        settings.bindings = InputBindings{};
        action = MenuAction::SettingsChanged;
    }
    bool go_back = false;
    if (draw_btn(back_rect, num_actions + 1, "< BACK", 0.18f, 0.58f, 0.94f)) {
        PlayUiSfx(UiSound::Back);
        go_back = true;
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (go_back) {
        screen_ = controls_return_screen_;
        selected_row_ = 0;
        return action;
    }

    DrawFooterBar(font, w, h, "[ENTER / CLICK] REBIND ACTION   [ESC] BACK TO OPTIONS");
    return action;
}

MenuAction MenuHud::HandleGarageMenu(BitmapFont& font, int win_w, int win_h,
                                     InputManager& input, UserSettings& settings,
                                     const DecalManager* decals, float dt) {
    if (garage_toast_timer_ > 0.0f) {
        garage_toast_timer_ = std::max(0.0f, garage_toast_timer_ - dt);
    }

    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);
    font.Flush();

    // Sleek left-side Garage panel leaving the right ~62% completely open for 3D turntable car preview!
    const float panel_w = std::clamp(w * 0.37f, 396.0f, 476.0f);
    const float panel_h = std::min(636.0f, h - kFooterHeight - 28.0f);
    const float px = 18.0f;
    const float py = std::max(14.0f, (h - kFooterHeight - panel_h) * 0.5f);

    const bool is_blue = (garage_preview_team_ == Team::Blue);
    const float ar = is_blue ? 0.16f : 1.00f;
    const float ag = is_blue ? 0.70f : 0.48f;
    const float ab = is_blue ? 1.00f : 0.12f;

    DrawGlassPanel(sdf_ui_, px, py, panel_w, panel_h, ar, ag, ab, 0.92f, 0.0f, 14.0f);

    ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Boost,
                                  px + 30.0f, py + 23.0f, 17.0f, ar, ag, ab, 0.98f);
    font.DrawTextCentered(px + panel_w * 0.5f, py + 13.0f, 2.00f, "GARAGE", 0.96f, 0.98f, 1.0f, 1.0f);
    font.DrawTextCentered(px + panel_w * 0.5f, py + 37.0f, 0.98f,
                          "CUSTOM DECALS: decals/custom/*.png", 0.62f, 0.80f, 0.96f, 0.92f);

    constexpr int kNumRows = 15;
    selected_row_ = std::clamp(selected_row_, 0, kNumRows - 1);
    if (input.ConsumeMenuUp()) {
        selected_row_ = (selected_row_ + kNumRows - 1) % kNumRows;
    }
    if (input.ConsumeMenuDown()) {
        selected_row_ = (selected_row_ + 1) % kNumRows;
    }

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);
    const bool left_edge = input.ConsumeMenuLeft();
    const bool right_edge = input.ConsumeMenuRight();
    const bool confirm_edge = input.ConsumeMenuConfirm();

    const float list_y0 = py + 56.0f;
    const float avail_h = panel_h - 68.0f;
    const float row_gap = 4.0f;
    const float row_h = std::clamp((avail_h - row_gap * (kNumRows - 1)) / static_cast<float>(kNumRows),
                                   23.0f, 34.0f);

    auto draw_row = [&](int idx, const char* label, const char* value, bool is_action_btn,
                        const Vec3* swatch = nullptr,
                        float accent_r = 0.18f, float accent_g = 0.56f, float accent_b = 0.96f) {
        Rect r{px + 16.0f, list_y0 + static_cast<float>(idx) * (row_h + row_gap), panel_w - 32.0f, row_h};
        if (mouse_moved && r.Contains(mx, my)) {
            selected_row_ = idx;
        }
        bool active = (selected_row_ == idx);
        const float text_y = r.y + (r.h - 10.0f) * 0.5f;

        if (is_action_btn) {
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 6.0f, kSkewRow,
                                   {active ? accent_r : 0.08f, active ? accent_g : 0.12f, active ? accent_b : 0.20f, 0.94f},
                                   {active ? accent_r * 0.55f : 0.04f, active ? accent_g * 0.55f : 0.07f, active ? accent_b * 0.55f : 0.13f, 0.94f},
                                   {active ? 0.98f : accent_r, active ? 0.98f : accent_g, 1.0f, active ? 0.98f : 0.58f},
                                   active ? 1.6f : 1.1f, active ? (7.0f + 2.5f * pulse) : 0.0f);
            const float bsc = FitTextScale(label, r.w - 24.0f, 1.30f, 0.90f);
            font.DrawTextCentered(r.x + r.w * 0.5f, text_y, bsc, label, 1.0f, 1.0f, 1.0f, 1.0f);
        } else {
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 6.0f, kSkewRow,
                                   {active ? 0.12f : 0.06f, active ? 0.21f : 0.10f, active ? 0.34f : 0.17f, 0.93f},
                                   {0.03f, 0.06f, 0.11f, 0.93f},
                                   {ar, ag, ab, active ? 0.96f : 0.30f},
                                   active ? 1.5f : 0.9f, active ? (6.5f + 2.5f * pulse) : 0.0f);
            sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 3.0f, active ? 5.0f : 3.0f, r.h - 6.0f, 1.5f, kSkewRow,
                                   {ar, ag, ab, active ? 1.0f : 0.48f},
                                   {ar * 0.7f, ag * 0.7f, ab * 0.7f, active ? 1.0f : 0.38f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
            font.DrawText(r.x + 14.0f, text_y, 1.28f, label, 0.84f, 0.90f, 0.97f, 1.0f);

            float right_pad = 12.0f;
            if (swatch != nullptr) {
                const float sw = std::max(11.0f, r.h - 10.0f);
                const float sx = r.x + r.w - sw - 10.0f;
                const float sy = r.y + (r.h - sw) * 0.5f;
                sdf_ui_.DrawChamferBox(sx, sy, sw, sw, 3.0f, kSkewPill,
                                       {swatch->x, swatch->y, swatch->z, 1.0f},
                                       {swatch->x * 0.82f, swatch->y * 0.82f, swatch->z * 0.82f, 1.0f},
                                       {1.0f, 1.0f, 1.0f, 0.92f}, 1.2f, 2.0f);
                right_pad += sw + 10.0f;
            }
            const float val_sc = FitTextScale(value, std::max(80.0f, r.w * 0.52f - right_pad), 1.24f, 0.82f);
            float val_w = BitmapFont::MeasureWidth(value, val_sc);
            font.DrawText(r.x + r.w - val_w - right_pad, text_y, val_sc, value,
                          0.98f, 0.84f, 0.34f, 1.0f);
        }

        bool triggered = (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                         (active && confirm_edge);
        int delta = 0;
        if (active && right_edge) delta = 1;
        if (active && left_edge) delta = -1;
        if (!is_action_btn && triggered) {
            if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
                delta = (static_cast<float>(click_x) < r.x + r.w * 0.5f) ? -1 : 1;
            } else {
                delta = 1;
            }
        }
        return std::pair<bool, int>{triggered, delta};
    };

    CarLoadout& lo = settings.loadout;
    MenuAction action = MenuAction::None;
    char buf[96]{};

    // 0: Preview Team (Blue / Orange)
    {
        auto [trig, delta] = draw_row(0, "PREVIEW TEAM", is_blue ? "< BLUE TEAM >" : "< ORANGE TEAM >", false);
        (void)trig;
        if (delta != 0) {
            garage_preview_team_ = is_blue ? Team::Orange : Team::Blue;
            PlayUiSfx(UiSound::Toggle);
        }
    }

    // 1: Car Body (Octane, Fennec, Takumi RX-T, Dominus, Breakout, Plank)
    {
        std::snprintf(buf, sizeof(buf), "< %s >", cosmetics::BodyName(lo.body));
        auto [trig, delta] = draw_row(1, "CAR BODY", buf, false);
        (void)trig;
        if (delta != 0) {
            int n = static_cast<int>(cosmetics::NUM_CAR_BODIES);
            lo.body = static_cast<CarBodyId>((static_cast<int>(lo.body) + n + delta) % n);
            PlayUiSfx(UiSound::Equip);
            action = MenuAction::SettingsChanged;
        }
    }

    // 2: Decal (Built-in + Custom PNG/BMP/TGA in decals/custom/)
    {
        const int total_decals = (decals && decals->Count() > 0)
                                     ? decals->Count()
                                     : static_cast<int>(cosmetics::NUM_BUILTIN_DECALS);
        if (lo.decal_index < 0 || lo.decal_index >= total_decals) {
            lo.decal_index = 0;
        }
        const char* dname = decals ? decals->Get(lo.decal_index).display_name.c_str() : "NONE";
        std::snprintf(buf, sizeof(buf), "< %s >", dname);
        auto [trig, delta] = draw_row(2, "DECAL", buf, false);
        (void)trig;
        if (delta != 0 && total_decals > 0) {
            lo.decal_index = static_cast<int16_t>((lo.decal_index + total_decals + delta) % total_decals);
            lo.custom_decal_name.fill('\0');
            if (decals) {
                const DecalEntry& de = decals->Get(lo.decal_index);
                if (de.is_custom && !de.filename.empty()) {
                    const size_t n = std::min(lo.custom_decal_name.size() - 1, de.filename.size());
                    std::memcpy(lo.custom_decal_name.data(), de.filename.data(), n);
                }
            }
            PlayUiSfx(UiSound::Equip);
            action = MenuAction::SettingsChanged;
        }
    }

    // 3: Primary Color (Blue or Orange palette depending on Preview Team)
    {
        Vec3 sw = cosmetics::PrimaryColor(lo, garage_preview_team_);
        std::snprintf(buf, sizeof(buf), "< %s >", cosmetics::PrimaryColorName(lo, garage_preview_team_));
        auto [trig, delta] = draw_row(3, is_blue ? "BLUE PRIMARY" : "ORANGE PRIMARY", buf, false, &sw);
        (void)trig;
        if (delta != 0) {
            if (is_blue) {
                int n = static_cast<int>(cosmetics::NUM_BLUE_COLORS);
                lo.blue_primary_idx = static_cast<uint8_t>((lo.blue_primary_idx + n + delta) % n);
            } else {
                int n = static_cast<int>(cosmetics::NUM_ORANGE_COLORS);
                lo.orange_primary_idx = static_cast<uint8_t>((lo.orange_primary_idx + n + delta) % n);
            }
            PlayUiSfx(UiSound::Equip);
            action = MenuAction::SettingsChanged;
        }
    }

    // 4: Accent / Secondary Color
    {
        Vec3 sw = cosmetics::AccentColor(lo);
        std::snprintf(buf, sizeof(buf), "< %s >", cosmetics::AccentColorName(lo));
        auto [trig, delta] = draw_row(4, "ACCENT COLOR", buf, false, &sw);
        (void)trig;
        if (delta != 0) {
            int n = static_cast<int>(cosmetics::NUM_ACCENT_COLORS);
            lo.accent_idx = static_cast<uint8_t>((lo.accent_idx + n + delta) % n);
            PlayUiSfx(UiSound::Equip);
            action = MenuAction::SettingsChanged;
        }
    }

    // 5: Paint Finish
    {
        std::snprintf(buf, sizeof(buf), "< %s >", cosmetics::FinishName(lo.finish));
        auto [trig, delta] = draw_row(5, "PAINT FINISH", buf, false);
        (void)trig;
        if (delta != 0) {
            int n = static_cast<int>(cosmetics::NUM_PAINT_FINISHES);
            lo.finish = static_cast<PaintFinish>((static_cast<int>(lo.finish) + n + delta) % n);
            PlayUiSfx(UiSound::Equip);
            action = MenuAction::SettingsChanged;
        }
    }

    // 6: Wheels
    {
        std::snprintf(buf, sizeof(buf), "< %s >", cosmetics::WheelName(lo.wheels));
        auto [trig, delta] = draw_row(6, "WHEELS", buf, false);
        (void)trig;
        if (delta != 0) {
            int n = static_cast<int>(cosmetics::NUM_WHEEL_STYLES);
            lo.wheels = static_cast<WheelStyle>((static_cast<int>(lo.wheels) + n + delta) % n);
            PlayUiSfx(UiSound::Equip);
            action = MenuAction::SettingsChanged;
        }
    }

    // 7: Topper
    {
        std::snprintf(buf, sizeof(buf), "< %s >", cosmetics::TopperName(lo.topper));
        auto [trig, delta] = draw_row(7, "TOPPER", buf, false);
        (void)trig;
        if (delta != 0) {
            int n = static_cast<int>(cosmetics::NUM_TOPPER_STYLES);
            lo.topper = static_cast<TopperStyle>((static_cast<int>(lo.topper) + n + delta) % n);
            PlayUiSfx(UiSound::Equip);
            action = MenuAction::SettingsChanged;
        }
    }

    // 8: Boost Flame
    {
        std::snprintf(buf, sizeof(buf), "< %s >", cosmetics::BoostName(lo.boost));
        auto [trig, delta] = draw_row(8, "BOOST FLAME", buf, false);
        (void)trig;
        if (delta != 0) {
            int n = static_cast<int>(cosmetics::NUM_BOOST_STYLES);
            lo.boost = static_cast<BoostStyle>((static_cast<int>(lo.boost) + n + delta) % n);
            garage_preview_boost_ = true; // Auto-show boost trail when cycling boost styles!
            PlayUiSfx(UiSound::Equip);
            action = MenuAction::SettingsChanged;
        }
    }

    // 9: Supersonic Trail
    {
        std::snprintf(buf, sizeof(buf), "< %s >", cosmetics::TrailName(lo.trail));
        auto [trig, delta] = draw_row(9, "SUPERSONIC TRAIL", buf, false);
        (void)trig;
        if (delta != 0) {
            int n = static_cast<int>(cosmetics::NUM_TRAIL_STYLES);
            lo.trail = static_cast<TrailStyle>((static_cast<int>(lo.trail) + n + delta) % n);
            garage_preview_boost_ = true; // Preview live trail on turntable!
            PlayUiSfx(UiSound::Equip);
            action = MenuAction::SettingsChanged;
        }
    }

    // 10: Goal Explosion
    {
        std::snprintf(buf, sizeof(buf), "< %s >", cosmetics::GoalExplosionName(lo.goal_explosion));
        auto [trig, delta] = draw_row(10, "GOAL EXPLOSION", buf, false);
        (void)trig;
        if (delta != 0) {
            int n = static_cast<int>(cosmetics::NUM_GOAL_EXPLOSIONS);
            lo.goal_explosion = static_cast<GoalExplosionStyle>(
                (static_cast<int>(lo.goal_explosion) + n + delta) % n);
            PlayUiSfx(UiSound::Equip);
            action = MenuAction::SettingsChanged;
        }
    }

    // 11: Preview Boost Flame toggle
    {
        auto [trig, delta] = draw_row(11, "TEST BOOST & TRAIL", garage_preview_boost_ ? "< ON >" : "< OFF >", false);
        (void)trig;
        if (delta != 0) {
            garage_preview_boost_ = !garage_preview_boost_;
            PlayUiSfx(UiSound::Toggle);
        }
    }

    bool do_export = false;
    bool do_reload = false;
    bool do_back = false;

    // 12: Export UV Templates
    if (draw_row(12, "EXPORT UV TEMPLATES", "", true, nullptr, 0.16f, 0.60f, 0.44f).first) {
        PlayUiSfx(UiSound::Select);
        do_export = true;
    }

    // 13: Reload Custom Decals
    if (!do_export &&
        draw_row(13, "RELOAD CUSTOM DECALS", "", true, nullptr, 0.22f, 0.50f, 0.88f).first) {
        PlayUiSfx(UiSound::Select);
        do_reload = true;
    }

    // 14: Back to Menu
    if (!do_export && !do_reload &&
        draw_row(14, "< BACK", "", true, nullptr, 0.72f, 0.24f, 0.26f).first) {
        PlayUiSfx(UiSound::Back);
        do_back = true;
    }

    // Floating showcase header + toast notification over the right 3D car preview area
    const float right_cx = px + panel_w + (w - (px + panel_w)) * 0.5f;
    const char* body_nm = cosmetics::BodyName(lo.body);
    const float hdr_w = std::max(220.0f, BitmapFont::MeasureWidth(body_nm, 2.25f) + 64.0f);
    sdf_ui_.DrawChamferBox(right_cx - hdr_w * 0.5f, 18.0f, hdr_w, 40.0f, 10.0f, kSkewPill,
                           {0.05f, 0.09f, 0.16f, 0.82f}, {0.02f, 0.04f, 0.09f, 0.86f},
                           {ar, ag, ab, 0.84f}, 1.4f, 5.0f);
    font.DrawTextCentered(right_cx, 28.0f, 2.25f, body_nm, 0.96f, 0.98f, 1.0f, 0.98f);

    if (garage_toast_timer_ > 0.0f && !garage_toast_.empty()) {
        const float tw = BitmapFont::MeasureWidth(garage_toast_.c_str(), 1.25f) + 34.0f;
        sdf_ui_.DrawChamferBox(right_cx - tw * 0.5f, h - kFooterHeight - 48.0f, tw, 36.0f, 8.0f, kSkewPill,
                               {0.08f, 0.36f, 0.22f, 0.94f}, {0.04f, 0.20f, 0.12f, 0.94f},
                               {0.34f, 0.96f, 0.56f, 0.96f}, 1.5f, 6.0f);
        font.DrawTextCentered(right_cx, h - kFooterHeight - 35.0f, 1.25f, garage_toast_.c_str(), 1.0f, 1.0f, 1.0f, 1.0f);
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (do_export) {
        return MenuAction::ExportTemplates;
    }
    if (do_reload) {
        return MenuAction::ReloadDecals;
    }
    if (do_back) {
        screen_ = garage_return_screen_;
        selected_row_ = 0;
        return action;
    }

    DrawFooterBar(font, w, h, "[LEFT/RIGHT / CLICK] CUSTOMIZE   [ESC] BACK   //  DROP PNG IN decals/custom/");
    return action;
}

MenuAction MenuHud::HandlePreMatchCarBuilderMenu(BitmapFont& font, int win_w, int win_h,
                                                 InputManager& input, UserSettings& settings,
                                                 const DecalManager* decals, float dt) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);
    const uint8_t np = std::clamp<uint8_t>(builder_num_players_, 2u, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));

    // Keep P1 synced with Garage loadout
    settings.player_loadouts[0] = settings.loadout;

    DrawScreenScrim(font, w, h, 0.72f);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);

    // Tick 60-second countdown
    builder_timer_ = std::max(0.0f, builder_timer_ - std::clamp(dt, 0.0f, 0.1f));

    const auto panel_rects = ComputeBuilderPanelRects(win_w, win_h, np);
    const auto preview_vps = ComputeBuilderPreviewViewports(win_w, win_h, np);
    const float top_x = panel_rects[0].x;
    const float top_right = (np == 2u)
                                ? (panel_rects[1].x + panel_rects[1].w)
                                : ((np == 3u) ? (panel_rects[2].x + panel_rects[2].w)
                                              : (panel_rects[1].x + panel_rects[1].w));
    const float top_w = top_right - top_x;
    const float top_y = 14.0f;
    const float top_h = 78.0f;

    // Top bar glass plate
    DrawGlassPanel(sdf_ui_, top_x, top_y, top_w, top_h, 0.16f, 0.76f, 1.00f, 0.95f, 0.0f, 12.0f);

    // Top-left title & match summary
    sdf_ui_.DrawChamferBox(top_x + 2.0f, top_y + 6.0f, 6.0f, top_h - 12.0f, 2.0f, kSkewCard,
                           {0.16f, 0.76f, 1.00f, 0.98f}, {0.10f, 0.48f, 0.92f, 0.98f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 3.0f);
    font.DrawText(top_x + 20.0f, top_y + 12.0f, FitTextScale("CAR BUILDER", top_w * 0.32f, 1.95f, 1.25f),
                  "CAR BUILDER", 0.98f, 0.99f, 1.0f, 1.0f);
    char match_sub[96]{};
    std::snprintf(match_sub, sizeof(match_sub), "%s %uv%u  //  %uP %s",
                  builder_is_season_ ? "SEASON" : ModeName(settings.last_mode),
                  static_cast<unsigned>(builder_team_size_), static_cast<unsigned>(builder_team_size_),
                  static_cast<unsigned>(np),
                  (builder_team_split_ == LocalTeamSplit::Coop) ? "CO-OP" : "VERSUS");
    font.DrawText(top_x + 20.0f, top_y + 38.0f, FitTextScale(match_sub, top_w * 0.34f, 1.04f, 0.76f),
                  match_sub, 0.62f, 0.86f, 0.98f, 0.95f);
    font.DrawText(top_x + 20.0f, top_y + 56.0f, 0.90f,
                  "CUSTOMIZE SIMULTANEOUSLY BEFORE KICKOFF!", 0.98f, 0.82f, 0.34f, 0.92f);

    // Center: Big, bold 60-second countdown timer + progress bar
    const float cx = top_x + top_w * 0.5f;
    const int secs_disp = std::max(0, static_cast<int>(std::ceil(builder_timer_)));
    const float frac = std::clamp(builder_timer_ / kPreMatchBuilderDurationSec, 0.0f, 1.0f);
    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 9.0f);

    float tr = 0.24f, tg = 0.84f, tb = 1.00f;
    if (builder_timer_ < 6.0f) {
        tr = 1.00f;
        tg = 0.24f + 0.16f * pulse;
        tb = 0.26f;
    } else if (builder_timer_ < 15.0f) {
        tr = 1.00f;
        tg = 0.74f;
        tb = 0.18f;
    }

    const float timer_box_w = 182.0f;
    const float timer_box_x = cx - timer_box_w * 0.5f;
    sdf_ui_.DrawChamferBox(timer_box_x, top_y + 6.0f, timer_box_w, top_h - 12.0f, 8.0f, kSkewCard,
                           {0.05f, 0.08f, 0.15f, 0.96f}, {0.02f, 0.04f, 0.09f, 0.96f},
                           {tr, tg, tb, 0.95f},
                           (builder_timer_ < 6.0f) ? (1.8f + 1.0f * pulse) : 1.5f,
                           (builder_timer_ < 6.0f) ? (8.0f + 4.0f * pulse) : 4.0f);

    char timer_txt[24]{};
    std::snprintf(timer_txt, sizeof(timer_txt), "%02d", secs_disp);
    font.DrawTextCentered(cx, top_y + 13.0f, 3.05f, timer_txt,
                          (builder_timer_ < 15.0f) ? tr : 0.98f,
                          (builder_timer_ < 15.0f) ? tg : 0.99f,
                          (builder_timer_ < 15.0f) ? tb : 1.00f, 1.0f);
    font.DrawTextCentered(cx, top_y + 44.0f, 0.88f, "SECONDS LEFT", 0.72f, 0.82f, 0.92f, 0.90f);

    // Countdown progress bar
    const float pb_x = timer_box_x + 12.0f;
    const float pb_y = top_y + top_h - 16.0f;
    const float pb_w = timer_box_w - 24.0f;
    sdf_ui_.DrawChamferBox(pb_x, pb_y, pb_w, 6.0f, 2.0f, kSkewRow,
                           {0.10f, 0.14f, 0.22f, 0.95f}, {0.06f, 0.09f, 0.15f, 0.95f},
                           {0.28f, 0.42f, 0.62f, 0.40f}, 0.8f, 0.0f);
    if (frac > 0.005f) {
        sdf_ui_.DrawChamferBox(pb_x, pb_y, std::max(4.0f, pb_w * frac), 6.0f, 2.0f, kSkewRow,
                               {tr, tg, tb, 0.98f}, {tr * 0.75f, tg * 0.75f, tb * 0.75f, 0.98f},
                               {tr, tg, tb, 0.85f}, 0.5f, 3.0f);
    }

    // Top-right: START NOW (Skip Build) & BACK buttons
    const float skip_w = 148.0f;
    const float back_w = 96.0f;
    Rect back_btn{top_x + top_w - back_w - 16.0f, top_y + 19.0f, back_w, 40.0f};
    Rect skip_btn{back_btn.x - skip_w - 12.0f, top_y + 19.0f, skip_w, 40.0f};

    const bool skip_hov = skip_btn.Contains(mx, my);
    sdf_ui_.DrawChamferBox(skip_btn.x, skip_btn.y, skip_btn.w, skip_btn.h, 8.0f, kSkewRow,
                           {skip_hov ? 0.16f : 0.10f, skip_hov ? 0.72f : 0.48f, skip_hov ? 0.44f : 0.28f, 0.96f},
                           {0.06f, 0.32f, 0.18f, 0.96f},
                           {0.44f, 1.00f, 0.72f, skip_hov ? 1.0f : 0.82f},
                           1.6f, skip_hov ? 8.0f : 3.0f);
    font.DrawTextCentered(skip_btn.x + skip_btn.w * 0.5f, skip_btn.y + 13.0f, 1.25f, "START NOW", 1.0f, 1.0f, 1.0f, 1.0f);

    const bool back_hov = back_btn.Contains(mx, my);
    sdf_ui_.DrawChamferBox(back_btn.x, back_btn.y, back_btn.w, back_btn.h, 8.0f, kSkewRow,
                           {back_hov ? 0.24f : 0.11f, back_hov ? 0.36f : 0.16f, back_hov ? 0.52f : 0.24f, 0.94f},
                           {0.05f, 0.08f, 0.14f, 0.94f},
                           {0.52f, 0.74f, 0.96f, back_hov ? 0.98f : 0.68f},
                           1.3f, back_hov ? 6.0f : 0.0f);
    font.DrawTextCentered(back_btn.x + back_btn.w * 0.5f, back_btn.y + 13.0f, 1.25f, "< BACK", 0.96f, 0.98f, 1.0f, 1.0f);

    const bool go_back = (clicked && back_btn.Contains(static_cast<float>(click_x), static_cast<float>(click_y)));
    const bool go_skip = (!go_back && clicked && skip_btn.Contains(static_cast<float>(click_x), static_cast<float>(click_y)));

    const int total_decals = (decals && decals->Count() > 0)
                                 ? decals->Count()
                                 : static_cast<int>(cosmetics::NUM_BUILTIN_DECALS);

    // Draw & update each active local player's builder panel simultaneously!
    for (uint8_t p = 0; p < np; ++p) {
        const Rect& pr = panel_rects[p];
        const Team team = builder_teams_[p];
        const bool is_blue = (team == Team::Blue);
        const bool is_ready = builder_ready_[p];
        const float team_r = is_blue ? 0.18f : 1.00f;
        const float team_g = is_blue ? 0.68f : 0.54f;
        const float team_b = is_blue ? 1.00f : 0.14f;
        const float border_r = is_ready ? 0.22f : team_r;
        const float border_g = is_ready ? 0.94f : team_g;
        const float border_b = is_ready ? 0.54f : team_b;

        // Per-player simultaneous input (WASD / Arrows / Gamepads 1-4)
        const InputManager::PlayerMenuInput pin = input.ConsumePlayerMenuInput(p, np);
        if (pin.back && is_ready) {
            builder_ready_[p] = false;
            PlayUiSfx(UiSound::Back);
        } else if (is_ready) {
            if (pin.confirm) {
                builder_ready_[p] = false;
                PlayUiSfx(UiSound::Toggle);
            }
        } else {
            if (pin.up) {
                builder_selected_row_[p] = (builder_selected_row_[p] + kBuilderNumRows - 1) % kBuilderNumRows;
                PlayUiSfx(UiSound::Hover);
            }
            if (pin.down) {
                builder_selected_row_[p] = (builder_selected_row_[p] + 1) % kBuilderNumRows;
                PlayUiSfx(UiSound::Hover);
            }
            int delta = 0;
            if (pin.right) delta = 1;
            else if (pin.left) delta = -1;
            if (delta != 0 && builder_selected_row_[p] < 6) {
                ApplyBuilderRowDelta(p, builder_selected_row_[p], delta, settings, decals, total_decals);
                PlayUiSfx(UiSound::Equip);
            }
            if (pin.confirm) {
                if (builder_selected_row_[p] == 6) {
                    builder_ready_[p] = true;
                    PlayUiSfx(UiSound::Select);
                } else {
                    ApplyBuilderRowDelta(p, builder_selected_row_[p], 1, settings, decals, total_decals);
                    PlayUiSfx(UiSound::Equip);
                }
            }
        }

        const bool ready_now = builder_ready_[p];
        CarLoadout& lo = settings.player_loadouts[p];
        if (lo.decal_index < 0 || lo.decal_index >= total_decals) {
            lo.decal_index = 0;
        }

        // Panel glass frame (exact ComputeBuilderPanelRects alignment preserved)
        DrawGlassPanel(sdf_ui_, pr.x, pr.y, pr.w, pr.h, border_r, border_g, border_b,
                       ready_now ? 0.94f : 0.93f, 0.0f, 12.0f);

        const bool compact = (pr.h < 330.0f);
        const float pad_x = compact ? 10.0f : 14.0f;
        const float hdr_h = compact ? 28.0f : 34.0f;

        // Player header strip: P1..P4 badge + Team + Input Source + Ready status
        sdf_ui_.DrawChamferBox(pr.x + 2.0f, pr.y + 4.0f, pr.w - 4.0f, hdr_h, 4.0f, 0.0f,
                               {team_r * 0.24f, team_g * 0.24f, team_b * 0.24f, 0.90f},
                               {team_r * 0.12f, team_g * 0.12f, team_b * 0.12f, 0.90f},
                               {team_r, team_g, team_b, 0.35f}, 0.8f, 0.0f);

        char p_badge[32]{};
        std::snprintf(p_badge, sizeof(p_badge), "P%u // %s", static_cast<unsigned>(p) + 1u,
                      is_blue ? "BLUE" : "ORANGE");
        font.DrawText(pr.x + pad_x, pr.y + 4.0f + (hdr_h - 11.0f) * 0.5f,
                      compact ? 1.25f : 1.48f, p_badge, 1.0f, 1.0f, 1.0f, 1.0f);

        const char* src_lbl = input.InputSourceLabel(p, np);
        char status_txt[48]{};
        std::snprintf(status_txt, sizeof(status_txt), "%s  |  %s",
                      src_lbl, ready_now ? "READY" : "EDITING");
        const float st_sc = FitTextScale(status_txt, pr.w * 0.52f, compact ? 0.90f : 1.02f, 0.72f);
        const float st_w = BitmapFont::MeasureWidth(status_txt, st_sc) + 18.0f;
        const float st_x = pr.x + pr.w - st_w - pad_x;
        const float st_y = pr.y + 4.0f + (hdr_h - 18.0f) * 0.5f;
        sdf_ui_.DrawChamferBox(st_x, st_y, st_w, 18.0f, 5.0f, kSkewPill,
                               {ready_now ? 0.10f : 0.05f, ready_now ? 0.38f : 0.09f, ready_now ? 0.22f : 0.16f, 0.95f},
                               {ready_now ? 0.05f : 0.03f, ready_now ? 0.22f : 0.05f, ready_now ? 0.12f : 0.10f, 0.95f},
                               {border_r, border_g, border_b, 0.92f}, 1.1f, ready_now ? 4.0f : 0.0f);
        font.DrawTextCentered(st_x + st_w * 0.5f, st_y + 5.0f, st_sc, status_txt,
                              ready_now ? 0.44f : 0.86f, ready_now ? 1.00f : 0.92f, ready_now ? 0.68f : 0.98f, 1.0f);

        // Real 3D Car Preview Frame (transparent interior — NO opaque fill over 3D viewport!)
        const ViewportRect& pvp = preview_vps[p];
        const float prev_x = static_cast<float>(pvp.x) - 2.0f;
        const float prev_y = static_cast<float>(pvp.y) - 2.0f;
        const float prev_w = static_cast<float>(pvp.w) + 4.0f;
        const float prev_h = static_cast<float>(pvp.h) + 4.0f;
        const Vec3 prim_col = cosmetics::PrimaryColor(lo, team);
        const Vec3 acc_col = cosmetics::AccentColor(lo);
        const Vec3 whl_col = WheelPreviewColor(lo.wheels);
        const Vec3 bst_col = BoostPreviewColor(lo.boost);

        sdf_ui_.DrawChamferBox(prev_x, prev_y, prev_w, prev_h, 4.0f, 0.0f,
                               {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                               {prim_col.x, prim_col.y, prim_col.z, 0.94f}, 1.8f, 5.0f);

        const char* decal_nm = (decals && lo.decal_index >= 0 && lo.decal_index < decals->Count())
                                   ? decals->Get(lo.decal_index).display_name.c_str()
                                   : "NONE";

        // 7 Customization Rows (0..5 options + 6 READY toggle)
        const float rows_y0 = prev_y + prev_h + (compact ? 6.0f : 10.0f);
        const float rows_bot = pr.y + pr.h - (compact ? 6.0f : 10.0f);
        const float row_gap = compact ? 3.0f : 6.0f;
        const float avail_rows_h = std::max(130.0f, rows_bot - rows_y0);
        const float ready_h = compact ? 24.0f : 38.0f;
        const float opt_h = std::clamp((avail_rows_h - ready_h - row_gap * 6.0f) / 6.0f, 16.0f, 38.0f);
        const float txt_sc = compact ? 0.92f : (opt_h < 28.0f ? 1.08f : 1.24f);

        auto draw_builder_row = [&](int r_idx, const char* label, const char* val, const Vec3* swatch) {
            Rect r{pr.x + pad_x, rows_y0 + static_cast<float>(r_idx) * (opt_h + row_gap),
                   pr.w - pad_x * 2.0f, opt_h};
            if (!ready_now && mouse_moved && r.Contains(mx, my)) {
                builder_selected_row_[p] = r_idx;
            }
            const bool active = (!ready_now && builder_selected_row_[p] == r_idx);
            const float dim = ready_now ? 0.55f : 1.0f;

            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 5.0f, kSkewRow,
                                   {active ? 0.12f : 0.06f, active ? 0.21f : 0.10f, active ? 0.34f : 0.17f, 0.92f},
                                   {0.03f, 0.06f, 0.11f, 0.92f},
                                   {team_r * dim, team_g * dim, team_b * dim, active ? 0.96f : 0.28f},
                                   active ? 1.4f : 0.8f, active ? 6.0f : 0.0f);
            sdf_ui_.DrawChamferBox(r.x + 2.0f, r.y + 3.0f, active ? 5.0f : 3.0f, r.h - 6.0f, 1.5f, kSkewRow,
                                   {team_r * dim, team_g * dim, team_b * dim, active ? 1.0f : 0.50f},
                                   {team_r * dim * 0.7f, team_g * dim * 0.7f, team_b * dim * 0.7f, active ? 1.0f : 0.40f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

            const float ty = r.y + (r.h - 8.0f * txt_sc) * 0.5f;
            font.DrawText(r.x + 12.0f, ty, txt_sc, label, 0.80f * dim, 0.88f * dim, 0.96f * dim, 1.0f);

            float right_pad = 10.0f;
            if (swatch != nullptr) {
                const float sw = std::max(10.0f, r.h - 8.0f);
                const float sx = r.x + r.w - sw - 8.0f;
                const float sy = r.y + (r.h - sw) * 0.5f;
                sdf_ui_.DrawChamferBox(sx, sy, sw, sw, 3.0f, kSkewPill,
                                       {swatch->x * dim, swatch->y * dim, swatch->z * dim, 1.0f},
                                       {swatch->x * dim * 0.82f, swatch->y * dim * 0.82f, swatch->z * dim * 0.82f, 1.0f},
                                       {1.0f, 1.0f, 1.0f, 0.85f * dim}, 1.1f, 0.0f);
                right_pad += sw + 8.0f;
            }

            char vbuf[72]{};
            std::snprintf(vbuf, sizeof(vbuf), "< %s >", val);
            const float v_max_w = std::max(60.0f, r.w * 0.58f - right_pad);
            const float vsc = FitTextScale(vbuf, v_max_w, txt_sc, 0.72f);
            const float vw = BitmapFont::MeasureWidth(vbuf, vsc);
            font.DrawText(r.x + r.w - vw - right_pad, ty, vsc, vbuf,
                          0.98f * dim, 0.86f * dim, 0.36f * dim, 1.0f);

            if (!ready_now && clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
                builder_selected_row_[p] = r_idx;
                const int d = (static_cast<float>(click_x) < r.x + r.w * 0.5f) ? -1 : 1;
                ApplyBuilderRowDelta(p, r_idx, d, settings, decals, total_decals);
                PlayUiSfx(UiSound::Equip);
            }
        };

        draw_builder_row(0, "BODY", cosmetics::BodyName(lo.body), nullptr);
        draw_builder_row(1, "PRIMARY", cosmetics::PrimaryColorName(lo, team), &prim_col);
        draw_builder_row(2, "ACCENT", cosmetics::AccentColorName(lo), &acc_col);
        draw_builder_row(3, "WHEELS", cosmetics::WheelName(lo.wheels), &whl_col);
        draw_builder_row(4, "BOOST", cosmetics::BoostName(lo.boost), &bst_col);
        draw_builder_row(5, "DECAL", decal_nm, nullptr);

        // Row 6: READY / UNREADY CTA
        {
            const float ry = rows_y0 + 6.0f * (opt_h + row_gap) + 2.0f;
            Rect r{pr.x + pad_x, ry, pr.w - pad_x * 2.0f, ready_h};
            if (!ready_now && mouse_moved && r.Contains(mx, my)) {
                builder_selected_row_[p] = 6;
            }
            const bool active = (!ready_now && builder_selected_row_[p] == 6);
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                                   {ready_now ? 0.14f : (active ? 0.16f : 0.08f),
                                    ready_now ? 0.70f : (active ? 0.58f : 0.24f),
                                    ready_now ? 0.40f : (active ? 0.36f : 0.18f), 0.96f},
                                   {ready_now ? 0.07f : 0.04f, ready_now ? 0.36f : 0.14f, ready_now ? 0.20f : 0.10f, 0.96f},
                                   {ready_now ? 0.46f : (active ? 0.62f : 0.34f),
                                    1.00f,
                                    ready_now ? 0.72f : (active ? 0.78f : 0.56f), 0.96f},
                                   (active || ready_now) ? 1.8f : 1.2f,
                                   (active || ready_now) ? 7.0f : 0.0f);
            const char* r_lbl = ready_now ? "READY!  (PRESS TO EDIT)" : "MARK READY";
            const float rsc = FitTextScale(r_lbl, r.w - 16.0f, compact ? 1.15f : 1.60f, 0.85f);
            font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (r.h - 8.0f * rsc) * 0.5f, rsc, r_lbl, 1.0f, 1.0f, 1.0f, 1.0f);

            if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
                builder_ready_[p] = !builder_ready_[p];
                PlayUiSfx(builder_ready_[p] ? UiSound::Select : UiSound::Toggle);
            }
        }
    }

    // Sync P1 loadout back to settings.loadout
    settings.loadout = settings.player_loadouts[0];

    sdf_ui_.Flush(nullptr);
    font.Flush();
    if (go_back) {
        PlayUiSfx(UiSound::Back);
        screen_ = builder_return_screen_;
        selected_row_ = 0;
        return MenuAction::None;
    }
    if (go_skip) {
        PlayUiSfx(UiSound::Select);
        return builder_is_season_ ? MenuAction::StartSeasonMatch : MenuAction::StartMatch;
    }

    DrawFooterBar(font, w, h,
                  "P1: WASD+SPC / MOUSE   P2: ARROWS+RSHIFT / PAD   P3-P4: PADS   [ESC] BACK");

    if (builder_timer_ <= 0.0f || AllBuilderPlayersReady()) {
        PlayUiSfx(UiSound::Select);
        return builder_is_season_ ? MenuAction::StartSeasonMatch : MenuAction::StartMatch;
    }
    return MenuAction::None;
}

void MenuHud::DrawNameplates(BitmapFont& font,
                             int win_w, int win_h,
                             const PhysicsSnapshot& snap,
                             const MatchState& match,
                             const Camera& cam,
                             uint8_t human_car_id,
                             const ViewportRect* viewport) {
    if (match.phase == MatchPhase::MainMenu || win_w <= 0 || win_h <= 0) {
        return;
    }

    const ViewportRect vp = viewport ? *viewport : ViewportRect{0, 0, win_w, win_h};
    if (vp.w <= 0 || vp.h <= 0) {
        return;
    }

    font.Flush();
    sdf_ui_.BeginFrame(win_w, win_h);

    const float aspect = static_cast<float>(vp.w) / static_cast<float>(std::max(1, vp.h));
    const Mat4 vp_mat = cam.ProjectionMatrix(aspect) * cam.ViewMatrix();
    const bool is_replay = (match.phase == MatchPhase::ReplayPlayback);
    const float vp_scale = std::clamp(static_cast<float>(vp.h) / 720.0f, 0.65f, 1.0f);

    struct NameplateItem {
        float sx;
        float py;
        float scale;
        const char* name;
    };
    std::array<NameplateItem, cfg::MAX_CARS> visible{};
    size_t visible_count = 0;

    for (uint8_t i = 0; i < snap.num_cars && i < cfg::MAX_CARS; ++i) {
        const CarState& car = snap.cars[i];
        if (car.is_demolished) {
            continue;
        }
        // Hide the local player's own nameplate during live play (like RL),
        // but show all nameplates during Goal Replay so the scorer is clearly tagged.
        if (!is_replay && i == human_car_id && car.is_human) {
            continue;
        }

        const Vec3 wp = car.pos + Vec3{0.0f, 0.0f, 92.0f};
        const float cx = vp_mat.m[0] * wp.x + vp_mat.m[4] * wp.y + vp_mat.m[8] * wp.z + vp_mat.m[12];
        const float cy = vp_mat.m[1] * wp.x + vp_mat.m[5] * wp.y + vp_mat.m[9] * wp.z + vp_mat.m[13];
        const float cz = vp_mat.m[2] * wp.x + vp_mat.m[6] * wp.y + vp_mat.m[10] * wp.z + vp_mat.m[14];
        const float cw = vp_mat.m[3] * wp.x + vp_mat.m[7] * wp.y + vp_mat.m[11] * wp.z + vp_mat.m[15];

        if (cw <= 1.0f) {
            continue;
        }
        const float ndc_x = cx / cw;
        const float ndc_y = cy / cw;
        const float ndc_z = cz / cw;
        if (ndc_x < -1.0f || ndc_x > 1.0f || ndc_y < -1.0f || ndc_y > 1.0f ||
            ndc_z < -1.0f || ndc_z > 1.0f) {
            continue;
        }

        const float sx = static_cast<float>(vp.x) + (ndc_x * 0.5f + 0.5f) * static_cast<float>(vp.w);
        const float sy = static_cast<float>(vp.y) + (1.0f - (ndc_y * 0.5f + 0.5f)) * static_cast<float>(vp.h);

        // Keep nameplates out of replay letterbox bars
        if (is_replay && (sy < 78.0f || sy > static_cast<float>(win_h) - 88.0f)) {
            continue;
        }

        const char* name = CarDisplayName(match, static_cast<int8_t>(i));
        const float dist = Vec3::Distance(cam.Position(), wp);
        const float scale = std::clamp(1.38f - dist * 0.000045f, 0.95f, 1.35f) * vp_scale;
        const float text_w = BitmapFont::MeasureWidth(name, scale);
        const float pill_w = text_w + 18.0f * vp_scale;
        const float pill_h = 8.0f * scale + 8.0f * vp_scale;
        const float px = sx - pill_w * 0.5f;
        const float py = sy - pill_h - 6.0f * vp_scale;

        // Clip nameplate pill cleanly to viewport bounds
        if (px < static_cast<float>(vp.x) + 2.0f ||
            px + pill_w > static_cast<float>(vp.x + vp.w) - 2.0f ||
            py < static_cast<float>(vp.y) + 2.0f ||
            py + pill_h > static_cast<float>(vp.y + vp.h) - 2.0f) {
            continue;
        }

        const bool is_blue = (car.team == Team::Blue);
        const bool is_scorer = is_replay && (static_cast<int8_t>(i) == match.last_scorer_car_id);
        const float r = is_blue ? 0.06f : 1.00f;
        const float g = is_blue ? 0.68f : 0.48f;
        const float b = is_blue ? 1.00f : 0.08f;

        sdf_ui_.DrawChamferBox(px, py, pill_w, pill_h, 5.0f * vp_scale, kSkewPill,
                               {r * 0.36f, g * 0.36f, b * 0.36f, 0.88f},
                               {r * 0.16f, g * 0.16f, b * 0.16f, 0.90f},
                               {is_scorer ? 1.0f : r, is_scorer ? 0.88f : g, is_scorer ? 0.28f : b, 0.96f},
                               is_scorer ? 1.8f : 1.25f, is_scorer ? 5.0f : 2.0f);
        sdf_ui_.DrawChamferBox(sx - 3.0f * vp_scale, py + pill_h + 1.5f, 6.0f * vp_scale, 4.0f * vp_scale,
                               1.5f, 0.0f,
                               {r, g, b, 0.96f}, {r * 0.8f, g * 0.8f, b * 0.8f, 0.96f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

        visible[visible_count++] = NameplateItem{sx, py + 4.0f * vp_scale, scale, name};
    }

    sdf_ui_.Flush(&font);
    for (size_t idx = 0; idx < visible_count; ++idx) {
        const auto& item = visible[idx];
        font.DrawTextCentered(item.sx, item.py, item.scale, item.name, 0.98f, 0.99f, 1.0f, 0.98f);
    }

    // Off-screen Ball Indicator Arrow when in Car Cam (works in 1P & Split-Screen)
    if (!cam.IsBallCam() && !is_replay && !snap.ball.is_exploded &&
        (match.phase == MatchPhase::ActivePlay ||
         match.phase == MatchPhase::KickoffCountdown ||
         match.phase == MatchPhase::OvertimeCountdown)) {
        const Vec3 bp = snap.ball.pos;
        const float bcx = vp_mat.m[0] * bp.x + vp_mat.m[4] * bp.y + vp_mat.m[8] * bp.z + vp_mat.m[12];
        const float bcy = vp_mat.m[1] * bp.x + vp_mat.m[5] * bp.y + vp_mat.m[9] * bp.z + vp_mat.m[13];
        const float bcw = vp_mat.m[3] * bp.x + vp_mat.m[7] * bp.y + vp_mat.m[11] * bp.z + vp_mat.m[15];
        const bool behind = (bcw <= 1.0f);
        const float bndc_x = behind ? -bcx : (bcx / bcw);
        const float bndc_y = behind ? -bcy : (bcy / bcw);
        if (behind || std::fabs(bndc_x) > 0.94f || std::fabs(bndc_y) > 0.90f) {
            const Vec3 fwd = (cam.Target() - cam.Position()).Normalized();
            const Vec3 right = fwd.Cross(cam.Up()).Normalized();
            const Vec3 up = right.Cross(fwd).Normalized();
            const Vec3 to_ball = (bp - cam.Position()).Normalized();
            float dx = to_ball.Dot(right);
            float dy = -to_ball.Dot(up);
            const float len = std::sqrt(dx * dx + dy * dy);
            if (len > 1e-4f) {
                dx /= len;
                dy /= len;
            } else {
                dx = 0.0f;
                dy = 1.0f;
            }
            const float hw = static_cast<float>(vp.w) * 0.5f;
            const float hh = static_cast<float>(vp.h) * 0.5f;
            const float margin = 48.0f * vp_scale;
            const float rx = std::max(40.0f, hw - margin);
            const float ry = std::max(40.0f, hh - margin);
            const float tx = (std::fabs(dx) > 1e-4f) ? (rx / std::fabs(dx)) : 1e9f;
            const float ty = (std::fabs(dy) > 1e-4f) ? (ry / std::fabs(dy)) : 1e9f;
            const float t_edge = std::min(tx, ty);
            const float ax = static_cast<float>(vp.x) + hw + dx * t_edge;
            const float ay = static_cast<float>(vp.y) + hh + dy * t_edge;
            const float r_badge = 15.0f * vp_scale;

            sdf_ui_.DrawRoundedBox(ax - r_badge, ay - r_badge, r_badge * 2.0f, r_badge * 2.0f, r_badge, 0.0f,
                                   {0.08f, 0.11f, 0.18f, 0.90f}, {0.04f, 0.06f, 0.12f, 0.92f},
                                   {1.0f, 0.78f, 0.22f, 0.96f}, 2.4f * vp_scale, 3.0f * vp_scale);
            sdf_ui_.Flush(&font);
            const float tip_x = ax + dx * (r_badge + 10.0f * vp_scale);
            const float tip_y = ay + dy * (r_badge + 10.0f * vp_scale);
            const float px = -dy * 6.0f * vp_scale;
            const float py = dx * 6.0f * vp_scale;
            const float bx = ax + dx * (r_badge - 2.0f * vp_scale);
            const float by = ay + dy * (r_badge - 2.0f * vp_scale);
            font.DrawRect(std::min(tip_x, bx) - 2.0f, std::min(tip_y, by) - 2.0f,
                          std::fabs(tip_x - bx) + 4.0f, std::fabs(tip_y - by) + 4.0f,
                          1.0f, 0.82f, 0.25f, 0.95f);
            (void)px;
            (void)py;
            font.DrawTextCentered(ax, ay - 4.0f * vp_scale, 0.92f * vp_scale,
                                  "BALL", 1.0f, 0.96f, 0.85f, 0.98f);
        }
    }

    font.Flush();
    sdf_ui_.EndFrame(&font);
}

void MenuHud::DrawSplitScreenDividers(BitmapFont& font,
                                      int win_w, int win_h,
                                      uint8_t num_players,
                                      SplitScreenLayout layout) {
    if (num_players <= 1u || win_w <= 0 || win_h <= 0) {
        return;
    }
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);
    const float hw = static_cast<float>(win_w / 2);
    const float hh = static_cast<float>(win_h / 2);
    constexpr float kDiv = 4.0f;

    auto draw_h_bar = [&](float x0, float y_center, float len) {
        font.DrawRect(x0, y_center - kDiv * 0.5f, len, kDiv, 0.02f, 0.04f, 0.08f, 0.96f);
        font.DrawRect(x0, y_center - 0.5f, len, 1.0f, 0.28f, 0.56f, 0.84f, 0.55f);
    };
    auto draw_v_bar = [&](float x_center, float y0, float len) {
        font.DrawRect(x_center - kDiv * 0.5f, y0, kDiv, len, 0.02f, 0.04f, 0.08f, 0.96f);
        font.DrawRect(x_center - 0.5f, y0, 1.0f, len, 0.28f, 0.56f, 0.84f, 0.55f);
    };

    if (num_players == 2u) {
        if (layout == SplitScreenLayout::Vertical) {
            draw_v_bar(hw, 0.0f, h);
        } else {
            draw_h_bar(0.0f, hh, w);
        }
    } else if (num_players == 3u) {
        draw_h_bar(0.0f, hh, w);
        if (layout == SplitScreenLayout::Vertical) {
            draw_v_bar(hw, 0.0f, hh);
        } else {
            draw_v_bar(hw, hh, h - hh);
        }
    } else {
        draw_h_bar(0.0f, hh, w);
        draw_v_bar(hw, 0.0f, h);
    }
}

void MenuHud::DrawSplitScreenPlayerHud(BitmapFont& font,
                                       const ViewportRect& vp,
                                       const PhysicsSnapshot& snap,
                                       const MatchState& match,
                                       const MatchConfig& cfg,
                                       bool ball_cam,
                                       uint8_t player_idx,
                                       uint8_t car_id,
                                       uint8_t num_local_players,
                                       InputManager* input) {
    if (match.phase == MatchPhase::MainMenu ||
        match.phase == MatchPhase::ReplayPlayback ||
        vp.w <= 0 || vp.h <= 0 ||
        car_id >= snap.num_cars) {
        return;
    }

    font.Flush();
    sdf_ui_.BeginFrame(font.WinW(), font.WinH());

    const CarState& car = snap.cars[car_id];
    const float vx = static_cast<float>(vp.x);
    const float vy = static_cast<float>(vp.y);
    const float vw = static_cast<float>(vp.w);
    const float vh = static_cast<float>(vp.h);
    const float s = std::clamp(std::min(vw / 640.0f, vh / 360.0f), 0.58f, 1.0f);
    const float pad = 12.0f * s;
    const float gauge_time = (hud_last_time_sec_ >= 0.0f) ? hud_last_time_sec_ : anim_time_;
    char buf[64]{};

    const bool is_blue = (car.team == Team::Blue);
    const float tr = is_blue ? 0.00f : 1.00f;
    const float tg = is_blue ? 0.72f : 0.48f;
    const float tb = is_blue ? 1.00f : 0.06f;

    // 1. Top-left viewport player badge (P1..P4 + input device)
    const char* src_lbl = input ? input->InputSourceLabel(player_idx, num_local_players) : "";
    if (src_lbl && src_lbl[0] != '\0') {
        std::snprintf(buf, sizeof(buf), "P%u // %s", static_cast<unsigned>(player_idx) + 1u, src_lbl);
    } else {
        std::snprintf(buf, sizeof(buf), "P%u", static_cast<unsigned>(player_idx) + 1u);
    }
    const float tag_scale = 1.10f * s;
    const float tag_w = BitmapFont::MeasureWidth(buf, tag_scale) + 22.0f * s;
    const float tag_h = 22.0f * s;
    const float tag_x = vx + pad;
    const float tag_y = vy + ((vp.y == 0 && vp.x == 0) ? 44.0f : pad);
    sdf_ui_.DrawChamferBox(tag_x, tag_y, tag_w, tag_h, 5.0f * s, kSkewPill,
                           {0.06f, 0.10f, 0.17f, 0.88f}, {0.03f, 0.05f, 0.10f, 0.90f},
                           {tr, tg, tb, 0.86f}, 1.2f, 3.0f * s);
    sdf_ui_.DrawChamferBox(tag_x + 2.0f * s, tag_y + 3.0f * s, 4.0f * s, tag_h - 6.0f * s, 1.5f, kSkewPill,
                           {tr, tg, tb, 1.0f}, {tr * 0.7f, tg * 0.7f, tb * 0.7f, 1.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
    font.DrawText(tag_x + 11.0f * s, tag_y + 6.0f * s, tag_scale, buf, 0.96f, 0.98f, 1.0f, 0.98f);

    // 2. Bottom-right scaled Radial Boost Gauge
    const bool unlimited_boost =
        (cfg.mode == GameMode::TrainingPack) ||
        (cfg.mode == GameMode::FreePlay && (cfg.freeplay.boost_mode == TrainingBoostMode::Unlimited));
    const float radius = 38.0f * s;
    const float disc_r = radius + 12.0f * s;
    const float cx_g = vx + vw - disc_r - pad;
    const float cy_g = vy + vh - disc_r - pad;
    DrawRadialBoostGauge(sdf_ui_, font, cx_g, cy_g, radius,
                         car.boost, car.is_supersonic, unlimited_boost, gauge_time, s);

    // 3. Bottom-left scaled skewed chamfered Ball Cam badge
    const ControllerType p_pad = input ? input->ControllerTypeForPlayer(player_idx, num_local_players) : ControllerType::None;
    const float lx = vx + pad;
    const float bc_h = 25.0f * s;
    const float ly = vy + vh - bc_h - pad;
    const float bc_w = (p_pad != ControllerType::None ? 146.0f : 118.0f) * s;
    const float bcr = ball_cam ? 0.16f : 0.64f;
    const float bcg = ball_cam ? 0.80f : 0.72f;
    const float bcb = ball_cam ? 1.00f : 0.84f;
    sdf_ui_.DrawChamferBox(lx, ly, bc_w, bc_h, 6.0f * s, kSkewPill,
                           {ball_cam ? 0.06f : 0.05f, ball_cam ? 0.15f : 0.08f, ball_cam ? 0.25f : 0.14f, 0.88f},
                           {0.03f, 0.05f, 0.10f, 0.90f},
                           {bcr, bcg, bcb, 0.90f}, 1.3f, ball_cam ? 4.0f * s : 0.0f);
    if (p_pad != ControllerType::None) {
        ProceduralArt::DrawControllerGlyph(font, p_pad, GamepadGlyph::North, lx + 16.0f * s, ly + bc_h * 0.5f, 14.0f * s, 1.0f);
        font.DrawText(lx + 30.0f * s, ly + 7.5f * s, 1.22f * s,
                      ball_cam ? "BALL CAM" : "CAR CAM",
                      ball_cam ? 0.42f : 0.88f, ball_cam ? 0.90f : 0.90f, 1.0f, 1.0f);
    } else {
        font.DrawTextCentered(lx + bc_w * 0.5f, ly + 7.5f * s, 1.22f * s,
                              ball_cam ? "BALL CAM" : "CAR CAM",
                              ball_cam ? 0.42f : 0.88f, ball_cam ? 0.90f : 0.90f, 1.0f, 1.0f);
    }

    // 4. Rumble item slot above Ball Cam badge (if Rumble mode)
    if (cfg.mode == GameMode::Rumble) {
        const RumbleCarSlot& slot = match.rumble.slots[car_id];
        const RumbleItem show_item = (slot.active_item != RumbleItem::None) ? slot.active_item : slot.held_item;
        const float rw = 188.0f * s;
        const float rh = 44.0f * s;
        const float rx = lx;
        const float ry = ly - rh - 7.0f * s;
        const bool ready = (slot.held_item != RumbleItem::None || slot.item_active);
        const Vec3 icol = RumbleItemAccentColor(show_item);
        const float rr = icol.x;
        const float rg = icol.y;
        const float rb = icol.z;
        sdf_ui_.DrawChamferBox(rx, ry, rw, rh, 7.0f * s, kSkewCard,
                               {0.06f, 0.10f, 0.17f, 0.90f}, {0.03f, 0.05f, 0.10f, 0.92f},
                               {rr, rg, rb, 0.92f}, 1.4f, ready ? 4.5f * s : 0.0f);
        sdf_ui_.DrawChamferBox(rx + 6.0f * s, ry + 6.0f * s, 34.0f * s, 32.0f * s, 4.0f * s, kSkewPill,
                               {ready ? rr * 0.34f : 0.10f, ready ? rg * 0.34f : 0.15f, ready ? rb * 0.34f : 0.22f, 0.95f},
                               {ready ? rr * 0.18f : 0.06f, ready ? rg * 0.18f : 0.09f, ready ? rb * 0.18f : 0.14f, 0.95f},
                               {rr, rg, rb, 0.80f}, 1.0f, 0.0f);
        font.DrawTextCentered(rx + 23.0f * s, ry + 16.0f * s, 1.25f * s,
                              RumbleItemShort(show_item), 1.0f, 0.96f, 0.88f, 1.0f);
        font.DrawText(rx + 46.0f * s, ry + 9.0f * s, 1.15f * s, RumbleItemName(show_item),
                      ready ? 0.96f : 0.68f, ready ? 0.98f : 0.74f, 1.0f, 1.0f);
        const float bar_frac = slot.item_active
                                   ? std::clamp(slot.item_active_timer / 4.0f, 0.0f, 1.0f)
                                   : (ready ? 1.0f
                                            : (1.0f - std::clamp(slot.recharge_timer / cfg::RUMBLE_RECHARGE_SECONDS, 0.0f, 1.0f)));
        sdf_ui_.DrawChamferBox(rx + 46.0f * s, ry + 30.0f * s, rw - 54.0f * s, 5.5f * s, 2.0f * s, kSkewRow,
                               {0.14f, 0.18f, 0.26f, 0.95f}, {0.09f, 0.12f, 0.18f, 0.95f},
                               {0.30f, 0.42f, 0.60f, 0.40f}, 0.6f, 0.0f);
        if (bar_frac > 0.01f) {
            sdf_ui_.DrawChamferBox(rx + 46.0f * s, ry + 30.0f * s, std::max(4.0f * s, (rw - 54.0f * s) * bar_frac),
                                   5.5f * s, 2.0f * s, kSkewRow,
                                   {ready ? 0.28f : 0.96f, ready ? 0.92f : 0.66f, ready ? 0.58f : 0.20f, 1.0f},
                                   {ready ? 0.16f : 0.78f, ready ? 0.70f : 0.46f, ready ? 0.42f : 0.12f, 1.0f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f * s);
        }
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    sdf_ui_.EndFrame(&font);
}

bool MenuHud::DrawHud(BitmapFont& font,
                      int win_w, int win_h,
                      const PhysicsSnapshot& snap,
                      const MatchState& match,
                      const MatchConfig& cfg,
                      bool ball_cam,
                      float fps,
                      float frame_ms,
                      uint8_t human_car_id,
                      InputManager* input,
                      float time_sec,
                      bool draw_local_car_hud) {
    if (match.phase == MatchPhase::MainMenu || win_w <= 0 || win_h <= 0) {
        return false;
    }

    font.Flush();
    sdf_ui_.BeginFrame(win_w, win_h);

    float hud_dt = 1.0f / 60.0f;
    if (hud_last_time_sec_ >= 0.0f && time_sec >= hud_last_time_sec_) {
        hud_dt = std::clamp(time_sec - hud_last_time_sec_, 0.0f, 0.1f);
    }
    hud_last_time_sec_ = time_sec;

    const bool is_freeplay = (cfg.mode == GameMode::FreePlay);
    const bool is_training_pack = (cfg.mode == GameMode::TrainingPack);

    // Update eased HUD animation timers (150-250ms transitions + 0.55s GO! banner)
    if (match.phase == MatchPhase::KickoffCountdown || match.phase == MatchPhase::OvertimeCountdown) {
        const int sec = std::max(1, static_cast<int>(std::ceil(std::max(0.0f, match.phase_timer))));
        if (match.phase != hud_prev_phase_ || sec != hud_prev_countdown_) {
            countdown_anim_t_ = 0.0f;
            hud_prev_countdown_ = sec;
        }
        countdown_anim_t_ = std::min(1.0f, countdown_anim_t_ + hud_dt / 0.22f);
        go_banner_timer_ = 0.0f;
    } else if (match.phase == MatchPhase::ActivePlay) {
        if (hud_prev_phase_ == MatchPhase::KickoffCountdown ||
            hud_prev_phase_ == MatchPhase::OvertimeCountdown) {
            go_banner_timer_ = 0.55f;
            hud_prev_countdown_ = -1;
        } else if (go_banner_timer_ > 0.0f) {
            go_banner_timer_ = std::max(0.0f, go_banner_timer_ - hud_dt);
        }
    } else {
        go_banner_timer_ = 0.0f;
        hud_prev_countdown_ = -1;
    }

    if (match.phase == MatchPhase::GoalScored) {
        if (hud_prev_phase_ != MatchPhase::GoalScored) {
            goal_banner_t_ = 0.0f;
        }
        goal_banner_t_ = std::min(1.0f, goal_banner_t_ + hud_dt / 0.24f);
    } else {
        goal_banner_t_ = 1.0f;
    }

    const bool last10_active = (!match.is_overtime && !is_freeplay && !is_training_pack &&
                                match.phase == MatchPhase::ActivePlay &&
                                match.time_remaining <= 10.0f && match.time_remaining > 0.0f);
    if (last10_active) {
        last10_anim_t_ = std::min(1.0f, last10_anim_t_ + hud_dt / 0.20f);
    } else {
        last10_anim_t_ = std::max(0.0f, last10_anim_t_ - hud_dt / 0.16f);
    }
    hud_prev_phase_ = match.phase;

    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);
    const float cx = w * 0.5f;
    char buf[128]{};
    bool skip_replay_clicked = false;
    const bool is_replay = (match.phase == MatchPhase::ReplayPlayback);

    // Layer 1: Cinematic letterbox bars behind replay HUD elements
    if (is_replay) {
        const bool blue = (match.last_scoring_team == static_cast<uint8_t>(Team::Blue));
        const float ar = blue ? 0.00f : 1.00f;
        const float ag = blue ? 0.72f : 0.48f;
        const float ab = blue ? 1.00f : 0.06f;

        sdf_ui_.DrawChamferBox(0.0f, 0.0f, w, 72.0f, 0.0f, 0.0f,
                               {0.02f, 0.04f, 0.08f, 0.88f}, {0.03f, 0.05f, 0.09f, 0.84f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
        sdf_ui_.DrawChamferBox(0.0f, 70.0f, w, 2.5f, 0.0f, 0.0f,
                               {ar, ag, ab, 0.94f}, {ar, ag, ab, 0.94f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 4.0f);

        sdf_ui_.DrawChamferBox(0.0f, h - 84.0f, w, 84.0f, 0.0f, 0.0f,
                               {0.03f, 0.05f, 0.09f, 0.86f}, {0.015f, 0.03f, 0.06f, 0.92f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
        sdf_ui_.DrawChamferBox(0.0f, h - 84.0f, w, 2.5f, 0.0f, 0.0f,
                               {ar, ag, ab, 0.94f}, {ar, ag, ab, 0.94f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 4.0f);
        sdf_ui_.Flush(&font);
    }

    // 1. Top-center Scoreboard & Clock (or Free Play / Training Pack Banner)
    if (is_training_pack) {
        const TrainingPackState& ts = match.training;
        const TrainingShotSpec& spec = GetTrainingShot(ts.category, ts.shot_index);
        std::snprintf(buf, sizeof(buf), "%s // SHOT %u/%u (%s)",
                      TrainingCategoryName(ts.category),
                      static_cast<unsigned>(ts.shot_index) + 1u,
                      std::max(1u, static_cast<unsigned>(ts.shot_count)),
                      spec.name);
        const float banner_w = std::max(430.0f, BitmapFont::MeasureWidth(buf, 1.45f) + 54.0f);
        const float banner_h = 50.0f;
        const float bx = cx - banner_w * 0.5f;
        const float by = 14.0f;

        sdf_ui_.DrawChamferBox(bx, by, banner_w, banner_h, 9.0f, kSkewCard,
                               {0.06f, 0.10f, 0.17f, 0.92f}, {0.03f, 0.05f, 0.10f, 0.94f},
                               {0.96f, 0.72f, 0.24f, 0.88f}, 1.5f, 4.0f);
        sdf_ui_.DrawChamferBox(bx + 8.0f, by, std::max(12.0f, banner_w - 16.0f), 3.5f, 1.5f, kSkewCard,
                               {0.98f, 0.76f, 0.26f, 0.98f}, {0.90f, 0.60f, 0.16f, 0.98f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f);
        font.DrawTextCentered(cx, by + 10.0f, 1.45f, buf, 0.98f, 0.99f, 1.0f, 1.0f);

        char sub_buf[96]{};
        std::snprintf(sub_buf, sizeof(sub_buf), "TIME: %.1fs  |  PASSED: %u/%u",
                      std::max(0.0f, ts.shot_timer),
                      static_cast<unsigned>(ts.shots_completed),
                      std::max(1u, static_cast<unsigned>(ts.shot_count)));
        font.DrawTextCentered(cx, by + 30.0f, 1.15f, sub_buf, 0.98f, 0.86f, 0.36f, 0.96f);
    } else if (is_freeplay) {
        const float fp_w = 356.0f;
        const float fp_h = 46.0f;
        const float fp_x = cx - fp_w * 0.5f;
        const float fp_y = 14.0f;

        const bool bot_ap = cfg.freeplay.bot_autopilot;
        const float ac_r = bot_ap ? 0.92f : 0.20f;
        const float ac_g = bot_ap ? 0.38f : 0.92f;
        const float ac_b = bot_ap ? 1.00f : 0.60f;
        sdf_ui_.DrawChamferBox(fp_x, fp_y, fp_w, fp_h, 9.0f, kSkewCard,
                               {0.05f, 0.11f, 0.16f, 0.92f}, {0.03f, 0.06f, 0.10f, 0.94f},
                               {ac_r, ac_g, ac_b, 0.86f}, 1.5f, 4.0f);
        sdf_ui_.DrawChamferBox(fp_x + 8.0f, fp_y, fp_w - 16.0f, 3.5f, 1.5f, kSkewCard,
                               {ac_r, ac_g, ac_b, 0.98f}, {ac_r * 0.75f, ac_g * 0.75f, ac_b * 0.75f, 0.98f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f);

        const int spd_pct = static_cast<int>(std::round(cfg.freeplay.game_speed * 100.0f));
        if (bot_ap && spd_pct < 100) {
            std::snprintf(buf, sizeof(buf), "AI AUTO-PILOT  //  %d%%", spd_pct);
        } else if (bot_ap) {
            std::snprintf(buf, sizeof(buf), "FREE PLAY  //  AI AUTO-PILOT");
        } else if (spd_pct < 100) {
            std::snprintf(buf, sizeof(buf), "FREE PLAY  //  %d%% SPEED", spd_pct);
        } else {
            std::snprintf(buf, sizeof(buf), "FREE PLAY  //  TRAINING");
        }
        font.DrawTextCentered(cx, fp_y + 10.0f, 1.62f, buf, 0.96f, 0.99f, 1.0f, 1.0f);

        const int goals_scored = (human_car_id < snap.num_cars) ? snap.cars[human_car_id].goals : 0;
        std::snprintf(buf, sizeof(buf), "BOOST: %s  |  GOALS: %d",
                      TrainingBoostModeName(cfg.freeplay.boost_mode), goals_scored);
        font.DrawTextCentered(cx, fp_y + 29.0f, 1.05f, buf,
                              bot_ap ? 0.94f : 0.62f, bot_ap ? 0.68f : 0.94f, bot_ap ? 1.00f : 0.78f, 0.95f);
    } else {
        // Skewed chamfered Blue | Timer | Orange Scoreboard (#00B8FF/#1E6BFF & #FF6A00/#FF9E00)
        const float sb_w = 356.0f;
        const float sb_h = 48.0f;
        const float sb_x = cx - sb_w * 0.5f;
        const float sb_y = 14.0f;
        const float wing_w = 90.0f;
        const float mid_w = sb_w - wing_w * 2.0f;

        // Center Clock Backing Plate
        sdf_ui_.DrawChamferBox(sb_x + wing_w - 6.0f, sb_y, mid_w + 12.0f, sb_h, 8.0f, kSkewCard,
                               {0.065f, 0.098f, 0.165f, 0.94f}, {0.030f, 0.048f, 0.092f, 0.96f},
                               {last10_active ? 1.00f : 0.42f, last10_active ? 0.34f : 0.64f, last10_active ? 0.22f : 0.88f, 0.82f},
                               1.5f, last10_active ? (5.0f + 4.0f * (0.5f + 0.5f * std::sin(time_sec * 10.0f))) : 3.0f);
        // Blue Wing (#00B8FF -> #1E6BFF)
        sdf_ui_.DrawChamferBox(sb_x, sb_y + 1.0f, wing_w, sb_h - 2.0f, 8.0f, kSkewCard,
                               {0.00f, 0.72f, 1.00f, 0.95f}, {0.12f, 0.42f, 1.00f, 0.96f},
                               {0.48f, 0.88f, 1.00f, 0.92f}, 1.4f, 4.0f);
        // Orange Wing (#FF6A00 -> #FF9E00)
        sdf_ui_.DrawChamferBox(sb_x + sb_w - wing_w, sb_y + 1.0f, wing_w, sb_h - 2.0f, 8.0f, kSkewCard,
                               {1.00f, 0.62f, 0.00f, 0.95f}, {1.00f, 0.42f, 0.00f, 0.96f},
                               {1.00f, 0.82f, 0.44f, 0.92f}, 1.4f, 4.0f);

        std::snprintf(buf, sizeof(buf), "%d", match.blue_score);
        font.DrawTextCentered(sb_x + wing_w * 0.5f, sb_y + 12.0f, 3.0f, buf, 1.0f, 1.0f, 1.0f, 1.0f);

        std::snprintf(buf, sizeof(buf), "%d", match.orange_score);
        font.DrawTextCentered(sb_x + sb_w - wing_w * 0.5f, sb_y + 12.0f, 3.0f, buf, 1.0f, 1.0f, 1.0f, 1.0f);

        const int total_sec = static_cast<int>(std::ceil(std::max(0.0f, match.time_remaining)));
        const int mins = total_sec / 60;
        const int secs = total_sec % 60;
        const float l10_pulse = 0.5f + 0.5f * std::sin(time_sec * 10.0f);

        if (match.is_overtime) {
            std::snprintf(buf, sizeof(buf), "+%d:%02d", mins, secs);
            font.DrawTextCentered(cx, sb_y + 8.0f, 2.2f, buf, 1.0f, 0.85f, 0.25f, 1.0f);
            font.DrawTextCentered(cx, sb_y + 30.0f, 1.1f, "OVERTIME", 1.0f, 0.45f, 0.25f, 1.0f);
        } else {
            std::snprintf(buf, sizeof(buf), "%d:%02d", mins, secs);
            font.DrawTextCentered(cx, sb_y + 13.0f, 2.6f, buf,
                                  last10_active ? 1.00f : 0.96f,
                                  last10_active ? (0.38f + 0.30f * l10_pulse) : 0.98f,
                                  last10_active ? 0.28f : 1.00f, 1.0f);
        }

        // Last-10-Seconds eased pulsing alert badge below the scoreboard
        if (last10_anim_t_ > 0.01f) {
            const float ease = EaseOutCubic(last10_anim_t_);
            const float alert_w = (196.0f + 12.0f * l10_pulse) * (0.85f + 0.15f * ease);
            const float alert_h = 24.0f;
            const float ay = sb_y + sb_h + 6.0f + (1.0f - ease) * -8.0f;
            const float aa = ease;
            sdf_ui_.DrawChamferBox(cx - alert_w * 0.5f, ay, alert_w, alert_h, 6.0f, kSkewPill,
                                   {0.42f, 0.08f, 0.08f, 0.92f * aa},
                                   {0.24f, 0.04f, 0.05f, 0.94f * aa},
                                   {1.00f, 0.32f + 0.24f * l10_pulse, 0.20f, 0.96f * aa},
                                   1.5f, (6.0f + 4.0f * l10_pulse) * aa);
            ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Alert,
                                          cx - alert_w * 0.5f + 18.0f, ay + alert_h * 0.5f,
                                          13.0f, 1.00f, 0.42f + 0.25f * l10_pulse, 0.24f, aa);
            std::snprintf(buf, sizeof(buf), "FINAL %d SECONDS", std::max(1, total_sec));
            font.DrawTextCentered(cx + 8.0f, ay + 7.5f, 1.05f, buf,
                                  1.00f, 0.88f, 0.72f, aa);
        }
    }

    // 2. Top-left: Pulsing REPLAY indicator during replay, or FPS & Mode badge during live play
    if (is_replay) {
        const float pulse = 0.55f + 0.45f * std::sin(time_sec * 7.0f);
        sdf_ui_.DrawChamferBox(18.0f, 16.0f, 154.0f, 38.0f, 8.0f, kSkewPill,
                               {0.54f, 0.08f, 0.12f, 0.92f}, {0.32f, 0.04f, 0.07f, 0.94f},
                               {1.0f, 0.35f, 0.35f, 0.95f}, 1.6f, 5.0f + 3.0f * pulse);
        sdf_ui_.DrawRoundedBox(30.0f, 29.0f, 12.0f, 12.0f, 6.0f, 0.0f,
                               {1.0f, 0.28f, 0.28f, pulse}, {0.90f, 0.16f, 0.16f, pulse},
                               {1.0f, 0.6f, 0.6f, pulse * 0.8f}, 0.8f, 3.0f * pulse);
        font.DrawText(52.0f, 27.0f, 1.85f, "REPLAY", 1.0f, 1.0f, 1.0f, 1.0f);
    } else {
        std::snprintf(buf, sizeof(buf), "FPS %3.0f (%.1f ms) | %s %uv%u",
                      fps, frame_ms, ModeName(cfg.mode), cfg.team_size, cfg.team_size);
        const float fw = BitmapFont::MeasureWidth(buf, 1.22f) + 22.0f;
        sdf_ui_.DrawChamferBox(14.0f, 14.0f, fw, 25.0f, 5.0f, kSkewPill,
                               {0.05f, 0.09f, 0.15f, 0.82f}, {0.03f, 0.05f, 0.09f, 0.86f},
                               {0.28f, 0.56f, 0.86f, 0.52f}, 1.0f, 0.0f);
        font.DrawText(25.0f, 21.0f, 1.22f, buf, 0.80f, 0.90f, 0.98f, 0.96f);
    }

    // 3. Top-right Heatseeker Telemetry & Play Callout Notification Feed (if not in replay)
    if (!is_replay && cfg.mode == GameMode::Heatseeker) {
        const float ball_kmh = snap.ball.vel.Length() * 0.036f;
        std::snprintf(buf, sizeof(buf), "BALL %.0f KM/H | TOUCH %d | SAVES %d",
                      ball_kmh, match.heatseeker.touch_count, match.heatseeker.backboard_saves);
        const float bw = BitmapFont::MeasureWidth(buf, 1.32f) + 26.0f;
        const float bx = w - bw - 14.0f;
        sdf_ui_.DrawChamferBox(bx, 14.0f, bw, 36.0f, 7.0f, kSkewCard,
                               {0.06f, 0.10f, 0.17f, 0.88f}, {0.03f, 0.05f, 0.10f, 0.90f},
                               {0.96f, 0.42f, 0.78f, 0.80f}, 1.2f, 3.0f);
        font.DrawText(bx + 13.0f, 20.0f, 1.32f, buf, 0.96f, 0.94f, 1.0f, 1.0f);

        const float bar_w = bw - 26.0f;
        const float k = std::clamp(match.heatseeker.intensity, 0.0f, 1.0f);
        sdf_ui_.DrawChamferBox(bx + 13.0f, 39.0f, bar_w, 5.5f, 2.0f, kSkewRow,
                               {0.16f, 0.20f, 0.28f, 0.92f}, {0.10f, 0.13f, 0.19f, 0.92f},
                               {0.34f, 0.46f, 0.64f, 0.4f}, 0.6f, 0.0f);
        if (k > 0.01f) {
            sdf_ui_.DrawChamferBox(bx + 13.0f, 39.0f, std::max(4.0f, bar_w * k), 5.5f, 2.0f, kSkewRow,
                                   {0.3f + 0.7f * k, 0.9f - 0.55f * k, 0.88f, 1.0f},
                                   {0.2f + 0.6f * k, 0.6f - 0.40f * k, 0.72f, 1.0f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f);
        }
    }

    if (!is_replay && match.num_active_callouts > 0) {
        const uint8_t n_callouts = std::min<uint8_t>(
            match.num_active_callouts, static_cast<uint8_t>(match.active_callouts.size()));
        const float card_w = 268.0f;
        const float card_h = (n_callouts >= 4) ? 46.0f : 54.0f;
        const float card_gap = (n_callouts >= 4) ? 6.0f : 8.0f;
        const float card_x = w - card_w - 16.0f;
        float cur_cy = (cfg.mode == GameMode::Heatseeker) ? 58.0f : 74.0f;

        for (uint8_t ci = 0; ci < n_callouts; ++ci) {
            const PlayCalloutEvent& ce = match.active_callouts[ci];
            if (ce.type == PlayCalloutType::None || ce.ttl_sec <= 0.0f) {
                continue;
            }
            const float fade = std::clamp(ce.ttl_sec / 0.5f, 0.0f, 1.0f);
            const Vec3 acc = CalloutAccentColor(ce.type);
            const bool is_blue = (ce.team == Team::Blue);
            const float tr = is_blue ? 0.00f : 1.00f;
            const float tg = is_blue ? 0.72f : 0.48f;
            const float tb = is_blue ? 1.00f : 0.06f;

            sdf_ui_.DrawChamferBox(card_x, cur_cy, card_w, card_h, 8.0f, kSkewCard,
                                   {0.06f, 0.10f, 0.17f, 0.90f * fade},
                                   {0.03f, 0.05f, 0.10f, 0.92f * fade},
                                   {acc.x, acc.y, acc.z, 0.88f * fade}, 1.4f, 4.0f * fade);
            sdf_ui_.DrawChamferBox(card_x + card_w - 6.0f, cur_cy + 4.0f, 4.0f, card_h - 8.0f, 1.5f, kSkewCard,
                                   {tr, tg, tb, 0.96f * fade}, {tr * 0.7f, tg * 0.7f, tb * 0.7f, 0.96f * fade},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

            const float medal_sz = (n_callouts >= 4) ? 32.0f : 38.0f;
            ProceduralArt::DrawCalloutMedal(font, ce.type, card_x + 26.0f, cur_cy + card_h * 0.5f, medal_sz, fade);

            const float title_sc = (n_callouts >= 4) ? 1.36f : 1.52f;
            const float name_sc  = (n_callouts >= 4) ? 1.04f : 1.15f;
            font.DrawText(card_x + 52.0f, cur_cy + ((n_callouts >= 4) ? 8.0f : 11.0f), title_sc, CalloutTitle(ce.type),
                          acc.x, acc.y, acc.z, fade);
            font.DrawText(card_x + 52.0f, cur_cy + ((n_callouts >= 4) ? 27.0f : 32.0f), name_sc,
                          CarDisplayName(match, static_cast<int8_t>(ce.car_id)),
                          tr * 0.8f + 0.2f, tg * 0.8f + 0.2f, tb * 0.8f + 0.2f, 0.96f * fade);

            cur_cy += card_h + card_gap;
        }
    }

    if (cfg.spectator_mode && !is_replay && match.phase != MatchPhase::MatchOver) {
        const bool is_director = (human_car_id >= snap.num_cars);
        const float sx = 20.0f;
        const float sy = h - 78.0f;
        char spec_title[64]{};
        if (is_director) {
            std::snprintf(spec_title, sizeof(spec_title), "SPECTATOR  //  DIRECTOR CAM");
        } else {
            const CarState& wc = snap.cars[human_car_id];
            std::snprintf(spec_title, sizeof(spec_title), "SPECTATING: %s (%s)  [%s]",
                          CarDisplayName(match, static_cast<int8_t>(human_car_id)),
                          (wc.team == Team::Blue) ? "BLUE" : "ORG",
                          ball_cam ? "BALL CAM" : "CAR CAM");
        }
        const char* spec_hint = "[LEFT/RIGHT] SWITCH CAR   [C] BALL/CAR CAM   [ESC] MENU";
        const float sw = std::max(BitmapFont::MeasureWidth(spec_title, 1.32f),
                                  BitmapFont::MeasureWidth(spec_hint, 1.00f)) + 30.0f;
        const float sh = 46.0f;
        sdf_ui_.DrawChamferBox(sx, sy, sw, sh, 8.0f, kSkewCard * 0.45f,
                               {0.06f, 0.09f, 0.16f, 0.90f}, {0.03f, 0.05f, 0.10f, 0.92f},
                               {0.88f, 0.44f, 1.00f, 0.85f}, 1.4f, 4.0f);
        sdf_ui_.DrawChamferBox(sx + 2.0f, sy + 4.0f, 4.5f, sh - 8.0f, 1.5f, kSkewCard * 0.45f,
                               {0.88f, 0.44f, 1.00f, 0.98f}, {0.62f, 0.28f, 0.84f, 0.98f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
        font.DrawText(sx + 14.0f, sy + 8.0f, 1.32f, spec_title, 0.94f, 0.80f, 1.00f, 1.0f);
        font.DrawText(sx + 14.0f, sy + 28.0f, 1.00f, spec_hint, 0.78f, 0.86f, 0.96f, 0.94f);
    }

    // 4. Bottom-right Radial Boost Gauge, Bottom-left Ball Cam badge & Rumble slot
    if (draw_local_car_hud && !is_replay && human_car_id < snap.num_cars) {
        const CarState& car = snap.cars[human_car_id];
        const bool unlimited_boost =
            is_training_pack || (is_freeplay && (cfg.freeplay.boost_mode == TrainingBoostMode::Unlimited));

        const float g_scale = std::clamp(h / 720.0f, 0.80f, 1.15f);
        const float radius = 48.0f * g_scale;
        const float disc_r = radius + 12.0f * g_scale;
        const float gx_c = w - disc_r - 22.0f;
        const float gy_c = h - disc_r - 20.0f;
        DrawRadialBoostGauge(sdf_ui_, font, gx_c, gy_c, radius,
                             car.boost, car.is_supersonic, unlimited_boost, time_sec, g_scale);

        // #8: Flip Available / Flip Reset Indicator above Boost Gauge
        {
            static float flip_reset_flash_timer = 0.0f;
            static bool prev_wheels_on_ball = false;
            if (!car.on_ground && car.wheels_on_ball && !prev_wheels_on_ball) {
                flip_reset_flash_timer = 1.6f;
            }
            prev_wheels_on_ball = car.wheels_on_ball;
            if (flip_reset_flash_timer > 0.0f) {
                flip_reset_flash_timer = std::max(0.0f, flip_reset_flash_timer - (1.0f / 60.0f));
            }
            const bool flip_ready = !car.on_ground && !car.has_double_jumped && !car.has_flipped &&
                                    (!car.has_jumped || car.flip_timer > 0.0f);
            if (!car.on_ground || flip_reset_flash_timer > 0.0f) {
                const bool reset_flash = (flip_reset_flash_timer > 0.0f);
                const float fw = 128.0f * g_scale;
                const float fh = 22.0f * g_scale;
                const float fx_p = gx_c - fw * 0.5f;
                const float fy_p = gy_c - disc_r - fh - 10.0f * g_scale;
                const float r = reset_flash ? 1.0f : (flip_ready ? 0.18f : 0.45f);
                const float g = reset_flash ? 0.82f : (flip_ready ? 0.94f : 0.48f);
                const float b = reset_flash ? 0.22f : (flip_ready ? 0.65f : 0.54f);
                sdf_ui_.DrawChamferBox(fx_p, fy_p, fw, fh, 5.0f, kSkewPill,
                                       {0.05f, 0.08f, 0.14f, 0.88f}, {0.03f, 0.05f, 0.09f, 0.90f},
                                       {r, g, b, 0.95f}, 1.3f, (reset_flash || flip_ready) ? 4.0f : 0.0f);
                const char* flbl = reset_flash ? "FLIP RESET!" : (flip_ready ? "FLIP READY" : "NO FLIP");
                font.DrawTextCentered(gx_c, fy_p + 6.0f * g_scale, 1.05f * g_scale, flbl, r, g, b, 0.98f);
            }
        }

        // 5. Bottom-left Ball Cam badge (with live controller button glyph!), Training/FreePlay Helpers, & Rumble slot
        const ControllerType hud_pad = (input != nullptr) ? input->ActiveControllerType() : ControllerType::None;
        const float lx = 20.0f;
        const float ly = h - 48.0f;
        const float badge_w = (hud_pad != ControllerType::None) ? 168.0f : 140.0f;
        const float bcr = ball_cam ? 0.16f : 0.68f;
        const float bcg = ball_cam ? 0.80f : 0.74f;
        const float bcb = ball_cam ? 1.00f : 0.84f;
        sdf_ui_.DrawChamferBox(lx, ly, badge_w, 29.0f, 6.0f, kSkewPill,
                               {ball_cam ? 0.06f : 0.05f, ball_cam ? 0.15f : 0.08f, ball_cam ? 0.25f : 0.14f, 0.88f},
                               {0.03f, 0.05f, 0.10f, 0.90f},
                               {bcr, bcg, bcb, 0.92f}, 1.4f, ball_cam ? 4.5f : 0.0f);
        if (hud_pad != ControllerType::None) {
            ProceduralArt::DrawControllerGlyph(font, hud_pad, GamepadGlyph::North, lx + 19.0f, ly + 14.5f, 17.0f, 1.0f);
            font.DrawText(lx + 35.0f, ly + 8.5f, 1.42f,
                          ball_cam ? "BALL CAM" : "CAR CAM",
                          ball_cam ? 0.42f : 0.88f,
                          ball_cam ? 0.90f : 0.90f,
                          1.0f, 1.0f);
        } else {
            font.DrawTextCentered(lx + badge_w * 0.5f, ly + 8.5f, 1.42f,
                                  ball_cam ? "BALL CAM" : "CAR CAM",
                                  ball_cam ? 0.42f : 0.88f,
                                  ball_cam ? 0.90f : 0.90f,
                                  1.0f, 1.0f);
        }

        // #7: Compact Live Controller / Input Overlay right of Ball Cam badge
        if (input != nullptr && cfg.mode != GameMode::FreePlay && cfg.mode != GameMode::Rumble) {
            const CarInput& ci = input->LastPlayer1Input();
            const float ox = lx + badge_w + 12.0f;
            const float oy = ly - 10.0f;
            const float ow = 112.0f;
            const float oh = 40.0f;
            sdf_ui_.DrawChamferBox(ox, oy, ow, oh, 6.0f, kSkewRow,
                                   {0.04f, 0.07f, 0.13f, 0.84f}, {0.02f, 0.04f, 0.08f, 0.88f},
                                   {0.28f, 0.48f, 0.72f, 0.70f}, 1.1f, 0.0f);
            const float sx_c = ox + 22.0f;
            const float sy_c = oy + 20.0f;
            const float sr = 12.0f;
            sdf_ui_.DrawRoundedBox(sx_c - sr, sy_c - sr, sr * 2.0f, sr * 2.0f, sr, 0.0f,
                                   {0.08f, 0.12f, 0.20f, 0.95f}, {0.05f, 0.08f, 0.14f, 0.95f},
                                   {0.42f, 0.68f, 0.92f, 0.80f}, 1.1f, 0.0f);
            const float dot_x = sx_c + std::clamp(ci.steer, -1.0f, 1.0f) * 8.0f;
            const float dot_y = sy_c + std::clamp(ci.pitch, -1.0f, 1.0f) * 8.0f;
            sdf_ui_.DrawRoundedBox(dot_x - 3.5f, dot_y - 3.5f, 7.0f, 7.0f, 3.5f, 0.0f,
                                   {0.32f, 0.92f, 1.0f, 1.0f}, {0.20f, 0.78f, 0.95f, 1.0f},
                                   {1.0f, 1.0f, 1.0f, 0.9f}, 0.8f, 2.0f);
            auto draw_btn = [&](float bx, float by, const char* lbl, bool down, float r, float g, float b) {
                sdf_ui_.DrawChamferBox(bx, by, 28.0f, 14.0f, 3.0f, 0.0f,
                                       {down ? r * 0.45f : 0.08f, down ? g * 0.45f : 0.11f, down ? b * 0.45f : 0.17f, 0.95f},
                                       {0.05f, 0.07f, 0.12f, 0.95f},
                                       {down ? r : 0.35f, down ? g : 0.42f, down ? b : 0.55f, down ? 0.98f : 0.55f},
                                       1.0f, down ? 2.0f : 0.0f);
                font.DrawTextCentered(bx + 14.0f, by + 3.5f, 0.88f, lbl,
                                      down ? 1.0f : 0.65f, down ? 1.0f : 0.72f, down ? 1.0f : 0.80f, 0.95f);
            };
            draw_btn(ox + 44.0f, oy + 5.0f,  "BST", ci.boost, 1.0f, 0.62f, 0.18f);
            draw_btn(ox + 76.0f, oy + 5.0f,  "JMP", ci.jump,  0.24f, 0.90f, 1.0f);
            draw_btn(ox + 44.0f, oy + 22.0f, "DRF", ci.handbrake, 1.0f, 0.86f, 0.25f);
            draw_btn(ox + 76.0f, oy + 22.0f, "ARL", std::fabs(ci.roll) > 0.2f, 0.76f, 0.45f, 1.0f);
        }

        if (is_training_pack) {
            const char* helper = "[R] RESET SHOT  [ [ / ] ] PREV/NEXT SHOT  [ESC] MENU";
            const float hw = BitmapFont::MeasureWidth(helper, 1.08f) + 28.0f;
            const float hx = 20.0f;
            const float hh = 26.0f;
            const float hy = ly - hh - 8.0f;
            sdf_ui_.DrawChamferBox(hx, hy, hw, hh, 6.0f, kSkewRow,
                                   {0.05f, 0.09f, 0.15f, 0.88f}, {0.03f, 0.05f, 0.10f, 0.90f},
                                   {0.96f, 0.72f, 0.24f, 0.72f}, 1.2f, 2.0f);
            sdf_ui_.DrawChamferBox(hx + 2.0f, hy + 3.0f, 4.0f, hh - 6.0f, 1.5f, kSkewRow,
                                   {0.96f, 0.72f, 0.24f, 0.98f}, {0.82f, 0.58f, 0.14f, 0.98f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
            font.DrawText(hx + 14.0f, hy + 8.0f, 1.08f, helper, 0.92f, 0.95f, 0.99f, 0.96f);
        }

        if (is_freeplay && cfg.freeplay.show_controls_hud) {
            const float fx = 20.0f;
            const float fw = 276.0f;
            const float fh = 192.0f;
            const float fy = h - 58.0f - fh;
            sdf_ui_.DrawChamferBox(fx, fy, fw, fh, 9.0f, kSkewCard * 0.45f,
                                   {0.05f, 0.10f, 0.16f, 0.86f}, {0.03f, 0.06f, 0.10f, 0.90f},
                                   {0.20f, 0.86f, 0.58f, 0.76f}, 1.3f, 3.0f);
            sdf_ui_.DrawChamferBox(fx + 2.0f, fy + 5.0f, 4.5f, fh - 10.0f, 1.5f, kSkewCard * 0.45f,
                                   {0.18f, 0.92f, 0.60f, 0.98f}, {0.12f, 0.72f, 0.44f, 0.98f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
            font.DrawText(fx + 14.0f, fy + 8.0f, 1.2f, "FREE PLAY CONTROLS", 0.45f, 0.96f, 0.74f, 1.0f);
            font.DrawText(fx + 14.0f, fy + 26.0f, 1.05f, "[R / BACK]   RESET SHOT", 0.90f, 0.94f, 0.98f, 0.95f);
            font.DrawText(fx + 14.0f, fy + 42.0f, 1.05f, "[1 / UP]     TAKE POSSESSION", 0.90f, 0.94f, 0.98f, 0.95f);
            font.DrawText(fx + 14.0f, fy + 58.0f, 1.05f, "[2 / RIGHT]  PASS BALL", 0.90f, 0.94f, 0.98f, 0.95f);
            font.DrawText(fx + 14.0f, fy + 74.0f, 1.05f, "[3 / DOWN]   LAUNCH BALL", 0.90f, 0.94f, 0.98f, 0.95f);
            font.DrawText(fx + 14.0f, fy + 90.0f, 1.05f, "[4 / LEFT]   DEFEND SHOT", 0.90f, 0.94f, 0.98f, 0.95f);
            font.DrawText(fx + 14.0f, fy + 106.0f, 1.05f, "[5]          ROLL TO WALL", 0.90f, 0.94f, 0.98f, 0.95f);
            font.DrawText(fx + 14.0f, fy + 122.0f, 1.05f,
                          cfg.freeplay.bot_autopilot ? "[6 / F8]     BOT AUTO-PILOT [ON]" : "[6 / F8]     BOT AUTO-PILOT",
                          cfg.freeplay.bot_autopilot ? 0.96f : 0.90f,
                          cfg.freeplay.bot_autopilot ? 0.56f : 0.94f,
                          cfg.freeplay.bot_autopilot ? 1.00f : 0.98f, 0.98f);
            font.DrawText(fx + 14.0f, fy + 138.0f, 1.05f, "[7/F5 | 8/F6] SAVE / LOAD CKPT", 0.90f, 0.94f, 0.98f, 0.95f);
            font.DrawText(fx + 14.0f, fy + 154.0f, 1.05f,
                          cfg.freeplay.show_hitbox ? "[9]          HITBOX WIREFRAME [ON]" : "[9]          HITBOX WIREFRAME",
                          cfg.freeplay.show_hitbox ? 0.35f : 0.90f,
                          cfg.freeplay.show_hitbox ? 0.94f : 0.94f,
                          1.00f, 0.95f);
            font.DrawText(fx + 14.0f, fy + 170.0f, 1.05f,
                          cfg.freeplay.show_ball_trajectory ? "[0]          BALL TRAJECTORY [ON]" : "[0]          BALL TRAJECTORY",
                          cfg.freeplay.show_ball_trajectory ? 1.00f : 0.90f,
                          cfg.freeplay.show_ball_trajectory ? 0.80f : 0.94f,
                          cfg.freeplay.show_ball_trajectory ? 0.25f : 0.98f, 0.95f);
        }

        if (cfg.mode == GameMode::Rumble) {
            const RumbleCarSlot& slot = match.rumble.slots[human_car_id];
            const RumbleItem show_item = (slot.active_item != RumbleItem::None) ? slot.active_item : slot.held_item;
            const float rx = 20.0f;
            const float ry = h - 116.0f;
            const bool ready = (slot.held_item != RumbleItem::None || slot.item_active);
            const Vec3 icol = RumbleItemAccentColor(show_item);
            const float rr = icol.x;
            const float rg = icol.y;
            const float rb = icol.z;

            sdf_ui_.DrawChamferBox(rx, ry, 236.0f, 58.0f, 8.0f, kSkewCard,
                                   {0.06f, 0.10f, 0.17f, 0.90f}, {0.03f, 0.05f, 0.10f, 0.92f},
                                   {rr, rg, rb, 0.95f}, 1.6f, ready ? 5.0f : 0.0f);

            // Mini item badge box
            sdf_ui_.DrawChamferBox(rx + 9.0f, ry + 8.0f, 44.0f, 42.0f, 6.0f, kSkewPill,
                                   {ready ? rr * 0.34f : 0.10f, ready ? rg * 0.34f : 0.15f, ready ? rb * 0.34f : 0.22f, 0.95f},
                                   {ready ? rr * 0.18f : 0.06f, ready ? rg * 0.18f : 0.09f, ready ? rb * 0.18f : 0.14f, 0.95f},
                                   {rr, rg, rb, 0.85f}, 1.1f, 0.0f);
            font.DrawTextCentered(rx + 31.0f, ry + 22.0f, 1.5f,
                                  RumbleItemShort(show_item),
                                  1.0f, 0.96f, 0.88f, 1.0f);

            font.DrawText(rx + 62.0f, ry + 11.0f, 1.42f, RumbleItemName(show_item),
                          ready ? 0.96f : 0.68f, ready ? 0.98f : 0.74f, 1.0f, 1.0f);

            float bar_frac = 0.0f;
            if (slot.item_active) {
                bar_frac = std::clamp(slot.item_active_timer / 4.0f, 0.0f, 1.0f);
                std::snprintf(buf, sizeof(buf), "ACTIVE");
                font.DrawText(rx + 62.0f, ry + 29.0f, 1.15f, buf, 0.78f, 0.88f, 0.96f, 0.95f);
            } else if (ready) {
                bar_frac = 1.0f;
                if (hud_pad != ControllerType::None) {
                    ProceduralArt::DrawControllerGlyph(font, hud_pad, GamepadGlyph::RightBumper,
                                                       rx + 76.0f, ry + 33.0f, 15.0f, 1.0f);
                    font.DrawText(rx + 94.0f, ry + 29.0f, 1.12f, "USE ITEM", 0.78f, 0.95f, 0.88f, 0.98f);
                } else {
                    std::snprintf(buf, sizeof(buf), "PRESS F / RB TO USE");
                    font.DrawText(rx + 62.0f, ry + 29.0f, 1.15f, buf, 0.78f, 0.88f, 0.96f, 0.95f);
                }
            } else {
                bar_frac = 1.0f - std::clamp(slot.recharge_timer / cfg::RUMBLE_RECHARGE_SECONDS, 0.0f, 1.0f);
                std::snprintf(buf, sizeof(buf), "NEXT IN %.1fs", std::max(0.0f, slot.recharge_timer));
                font.DrawText(rx + 62.0f, ry + 29.0f, 1.15f, buf, 0.78f, 0.88f, 0.96f, 0.95f);
            }
            sdf_ui_.DrawChamferBox(rx + 62.0f, ry + 44.0f, 158.0f, 6.0f, 2.0f, kSkewRow,
                                   {0.14f, 0.18f, 0.26f, 0.95f}, {0.09f, 0.12f, 0.18f, 0.95f},
                                   {0.30f, 0.42f, 0.60f, 0.40f}, 0.6f, 0.0f);
            if (bar_frac > 0.01f) {
                sdf_ui_.DrawChamferBox(rx + 62.0f, ry + 44.0f, std::max(4.0f, 158.0f * bar_frac), 6.0f, 2.0f, kSkewRow,
                                       {ready ? 0.28f : 0.96f, ready ? 0.92f : 0.66f, ready ? 0.58f : 0.20f, 1.0f},
                                       {ready ? 0.16f : 0.78f, ready ? 0.70f : 0.46f, ready ? 0.42f : 0.12f, 1.0f},
                                       {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f);
            }
        }
    }

    // 6. Center Match Phase Banners & Replay Broadcast Overlay
    if (is_training_pack && (match.training.pack_finished || match.training.banner_timer > 0.0f)) {
        const TrainingPackState& ts = match.training;
        const char* title = "";
        float ar = 0.22f, ag = 0.92f, ab = 0.62f;
        char sub_line[96]{};

        if (ts.pack_finished) {
            std::snprintf(buf, sizeof(buf), "PACK COMPLETE! %u/%u",
                          static_cast<unsigned>(ts.shots_completed),
                          std::max(1u, static_cast<unsigned>(ts.shot_count)));
            title = buf;
            ar = 1.00f; ag = 0.82f; ab = 0.24f;
            std::snprintf(sub_line, sizeof(sub_line), "[R] RESTART PACK   [ESC] TRAINING MENU");
        } else if (ts.shot_succeeded) {
            title = (ts.category == TrainingPackCategory::Goalie) ? "NICE SAVE!" : "SHOT COMPLETE!";
            ar = 0.22f; ag = 0.92f; ab = 0.62f;
            std::snprintf(sub_line, sizeof(sub_line), "PASSED: %u/%u",
                          static_cast<unsigned>(ts.shots_completed),
                          std::max(1u, static_cast<unsigned>(ts.shot_count)));
        } else if (ts.shot_failed) {
            title = "TRY AGAIN";
            ar = 0.96f; ag = 0.34f; ab = 0.28f;
            std::snprintf(sub_line, sizeof(sub_line), "RESETTING SHOT...");
        }

        if (title[0] != '\0') {
            const float bw = std::max(450.0f, BitmapFont::MeasureWidth(title, 2.7f) + 74.0f);
            const float bh = 92.0f;
            const float bx = cx - bw * 0.5f;
            const float by = h * 0.26f;
            sdf_ui_.DrawChamferBox(bx, by, bw, bh, 12.0f, kSkewPanel,
                                   {0.06f, 0.10f, 0.17f, 0.94f}, {0.03f, 0.05f, 0.10f, 0.96f},
                                   {ar, ag, ab, 0.98f}, 2.0f, 8.0f);
            sdf_ui_.DrawChamferBox(bx + 10.0f, by, bw - 20.0f, 4.0f, 2.0f, kSkewPanel,
                                   {ar, ag, ab, 1.0f}, {ar * 0.8f, ag * 0.8f, ab * 0.8f, 1.0f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 3.0f);
            font.DrawTextCentered(cx, by + 20.0f, 2.7f, title, ar, ag, ab, 1.0f);
            font.DrawTextCentered(cx, by + 61.0f, 1.32f, sub_line, 0.92f, 0.96f, 1.0f, 0.96f);
        }
    }

    if (match.phase == MatchPhase::KickoffCountdown || match.phase == MatchPhase::OvertimeCountdown) {
        const int sec = std::max(1, static_cast<int>(std::ceil(std::max(0.0f, match.phase_timer))));
        const float ease = EaseOutCubic(countdown_anim_t_);
        const float frac = std::clamp(match.phase_timer - std::floor(std::max(0.0f, match.phase_timer - 1e-4f)), 0.0f, 1.0f);
        const float cy_c = h * 0.38f;
        const float ring_r = 56.0f * (0.86f + 0.14f * ease);
        const bool is_ot = (match.phase == MatchPhase::OvertimeCountdown);

        if (is_ot) {
            sdf_ui_.DrawChamferBox(cx - 118.0f, h * 0.22f, 236.0f, 36.0f, 8.0f, kSkewPill,
                                   {0.28f, 0.16f, 0.04f, 0.92f}, {0.16f, 0.08f, 0.02f, 0.94f},
                                   {1.0f, 0.82f, 0.22f, 0.96f}, 1.6f, 6.0f);
            font.DrawTextCentered(cx, h * 0.22f + 10.0f, 2.1f, "OVERTIME!", 1.0f, 0.86f, 0.28f, 1.0f);
        }

        const float disc_r = ring_r + 12.0f;
        sdf_ui_.DrawRoundedBox(cx - disc_r, cy_c - disc_r, disc_r * 2.0f, disc_r * 2.0f,
                               disc_r, 0.0f,
                               {0.05f, 0.09f, 0.16f, 0.84f * ease},
                               {0.02f, 0.04f, 0.09f, 0.88f * ease},
                               {1.00f, 0.86f, 0.24f, 0.72f * ease}, 1.5f, 6.0f * ease);
        constexpr float kTwoPi = 6.28318530718f;
        constexpr float kTopAng = -1.57079632679f;
        sdf_ui_.DrawArc(cx, cy_c, ring_r, 7.0f, kTopAng, std::max(0.12f, kTwoPi * frac),
                        {1.00f, 0.92f, 0.34f, ease}, {1.00f, 0.64f, 0.16f, ease},
                        {1.00f, 0.84f, 0.26f, 0.92f * ease}, 0.8f, 7.0f * ease);

        std::snprintf(buf, sizeof(buf), "%d", sec);
        const float num_sc = 5.4f * (1.28f - 0.28f * ease);
        font.DrawTextCentered(cx, cy_c - 4.0f * num_sc, num_sc, buf, 1.0f, 0.96f, 0.34f, ease);
    } else if (go_banner_timer_ > 0.0f) {
        const float in_t = EaseOutCubic(std::clamp((0.55f - go_banner_timer_) / 0.16f, 0.0f, 1.0f));
        const float out_t = SmoothStep(std::clamp(go_banner_timer_ / 0.20f, 0.0f, 1.0f));
        const float alpha = std::min(in_t, out_t);
        const float bw = 220.0f * (0.88f + 0.12f * in_t);
        const float bh = 68.0f * (0.90f + 0.10f * in_t);
        const float bx = cx - bw * 0.5f;
        const float by = h * 0.30f + (1.0f - in_t) * 14.0f;

        sdf_ui_.DrawChamferBox(bx, by, bw, bh, 12.0f, kSkewPanel,
                               {0.08f, 0.42f, 0.56f, 0.92f * alpha},
                               {0.04f, 0.22f, 0.34f, 0.94f * alpha},
                               {0.34f, 0.98f, 1.00f, 0.98f * alpha}, 2.2f, 12.0f * alpha);
        font.DrawTextCentered(cx, by + 16.0f, 3.6f * (0.92f + 0.08f * in_t), "GO!", 1.0f, 1.0f, 1.0f, alpha);
    } else if (match.phase == MatchPhase::GoalScored) {
        const float ease = EaseOutCubic(goal_banner_t_);
        const bool blue = (match.last_scoring_team == static_cast<uint8_t>(Team::Blue));
        const char* scorer_name = (match.last_scorer_car_id >= 0)
                                      ? CarDisplayName(match, match.last_scorer_car_id)
                                      : (blue ? "BLUE TEAM" : "ORANGE TEAM");
        if (match.last_goal_was_own_goal && match.last_scorer_car_id >= 0) {
            std::snprintf(buf, sizeof(buf), "%s SCORED! (OWN GOAL)", blue ? "BLUE" : "ORANGE");
        } else {
            std::snprintf(buf, sizeof(buf), "%s SCORED!", scorer_name);
        }

        const float banner_w = std::max(510.0f, BitmapFont::MeasureWidth(buf, 2.95f) + 84.0f) * (0.86f + 0.14f * ease);
        const float banner_h = 100.0f;
        const float bx = cx - banner_w * 0.5f;
        const float by = h * 0.26f + (1.0f - ease) * 24.0f;
        const float top_r = blue ? 0.00f : 1.00f;
        const float top_g = blue ? 0.72f : 0.62f;
        const float top_b = blue ? 1.00f : 0.00f;
        const float bot_r = blue ? 0.12f : 1.00f;
        const float bot_g = blue ? 0.42f : 0.42f;
        const float bot_b = blue ? 1.00f : 0.00f;

        sdf_ui_.DrawChamferBox(bx, by, banner_w, banner_h, 14.0f, kSkewPanel,
                               {top_r * 0.55f, top_g * 0.55f, top_b * 0.55f, 0.92f * ease},
                               {bot_r * 0.35f, bot_g * 0.35f, bot_b * 0.35f, 0.95f * ease},
                               {top_r * 0.7f + 0.3f, top_g * 0.7f + 0.3f, top_b * 0.7f + 0.3f, 0.98f * ease},
                               2.4f, 12.0f * ease);
        sdf_ui_.DrawChamferBox(bx + 12.0f, by, std::max(20.0f, banner_w - 24.0f), 4.5f, 2.0f, kSkewPanel,
                               {1.0f, 1.0f, 1.0f, 0.90f * ease}, {top_r, top_g, top_b, 0.90f * ease},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 4.0f * ease);
        ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Trophy,
                                      bx + 36.0f, by + banner_h * 0.5f, 26.0f, 1.0f, 0.90f, 0.30f, ease);
        font.DrawTextCentered(cx + 8.0f, by + 18.0f, 2.95f, buf, 1.0f, 1.0f, 1.0f, ease);

        char sub[96]{};
        if (match.last_goal_was_own_goal && match.last_scorer_car_id >= 0) {
            std::snprintf(sub, sizeof(sub), "DEFLECTED BY %s  |  %.0f KM/H",
                          scorer_name, match.last_goal_speed_kmh);
        } else {
            std::snprintf(sub, sizeof(sub), "%s TEAM  |  SHOT SPEED %.0f KM/H",
                          blue ? "BLUE" : "ORANGE", match.last_goal_speed_kmh);
        }
        font.DrawTextCentered(cx + 8.0f, by + 64.0f, 1.55f, sub, 1.0f, 0.92f, 0.45f, ease);
    } else if (is_replay) {
        const bool blue = (match.last_scoring_team == static_cast<uint8_t>(Team::Blue));
        const float ar = blue ? 0.00f : 1.00f;
        const float ag = blue ? 0.72f : 0.48f;
        const float ab = blue ? 1.00f : 0.06f;

        const char* scorer_name = (match.last_scorer_car_id >= 0)
                                      ? CarDisplayName(match, match.last_scorer_car_id)
                                      : (blue ? "BLUE TEAM" : "ORANGE TEAM");

        // Bottom-left Broadcast Lower-Third Card
        const float card_x = 22.0f;
        const float card_y = h - 72.0f;
        const float card_w = 368.0f;
        const float card_h = 58.0f;
        sdf_ui_.DrawChamferBox(card_x, card_y, card_w, card_h, 9.0f, kSkewCard,
                               {0.07f, 0.11f, 0.19f, 0.94f}, {0.03f, 0.05f, 0.10f, 0.96f},
                               {ar, ag, ab, 0.88f}, 1.4f, 4.0f);
        sdf_ui_.DrawChamferBox(card_x + 2.0f, card_y + 5.0f, 6.0f, card_h - 10.0f, 2.0f, kSkewCard,
                               {ar, ag, ab, 1.0f}, {ar * 0.75f, ag * 0.75f, ab * 0.75f, 1.0f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 2.0f);

        if (match.last_goal_was_own_goal && match.last_scorer_car_id >= 0) {
            std::snprintf(buf, sizeof(buf), "OWN GOAL: %s", scorer_name);
        } else {
            std::snprintf(buf, sizeof(buf), "SCORED BY: %s", scorer_name);
        }
        font.DrawText(card_x + 20.0f, card_y + 11.0f, 1.82f, buf, 1.0f, 1.0f, 1.0f, 1.0f);

        char stats_buf[96]{};
        std::snprintf(stats_buf, sizeof(stats_buf), "%.0f KM/H  |  %s TEAM",
                      match.last_goal_speed_kmh, blue ? "BLUE" : "ORANGE");
        font.DrawText(card_x + 20.0f, card_y + 36.0f, 1.32f, stats_buf,
                      1.0f, 0.86f, 0.32f, 0.98f);

        // Bottom-center Replay Timeline Progress Bar
        const float dur = std::max(0.1f, match.replay_duration_sec);
        const float progress = std::clamp(1.0f - (match.phase_timer / dur), 0.0f, 1.0f);
        const float bar_w = std::clamp(w - 690.0f, 140.0f, 320.0f);
        const float bar_x = cx - bar_w * 0.5f;
        const float bar_y = h - 38.0f;
        std::snprintf(buf, sizeof(buf), "GOAL REPLAY  %.1fs  [SHIFT/LT: SLOW-MO | BALL CAM: CAM]",
                      std::max(0.0f, match.phase_timer));
        font.DrawTextCentered(cx, bar_y - 20.0f, 1.18f, buf, 0.85f, 0.90f, 0.98f, 0.95f);
        sdf_ui_.DrawChamferBox(bar_x, bar_y, bar_w, 10.0f, 3.0f, kSkewRow,
                               {0.12f, 0.16f, 0.24f, 0.95f}, {0.08f, 0.10f, 0.16f, 0.95f},
                               {0.68f, 0.78f, 0.90f, 0.65f}, 1.0f, 0.0f);
        if (progress > 0.005f) {
            sdf_ui_.DrawChamferBox(bar_x, bar_y, std::max(6.0f, bar_w * progress), 10.0f, 3.0f, kSkewRow,
                                   {ar, ag, ab, 1.0f}, {ar * 0.75f, ag * 0.75f, ab * 0.75f, 1.0f},
                                   {ar, ag, ab, 0.85f}, 0.6f, 3.0f);
        }

        // Bottom-right Interactive Skip Replay Button
        const float skip_w = 248.0f;
        const float skip_h = 46.0f;
        const Rect skip_rect{w - skip_w - 20.0f, h - 66.0f, skip_w, skip_h};
        bool hovered = false;
        if (input != nullptr && !IsMenuOpen()) {
            const float mx = static_cast<float>(input->MouseX());
            const float my = static_cast<float>(input->MouseY());
            hovered = skip_rect.Contains(mx, my);
            int click_x = 0, click_y = 0;
            if (input->ConsumeLeftClick(click_x, click_y) &&
                skip_rect.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
                skip_replay_clicked = true;
            }
        }
        const uint8_t needed = std::max<uint8_t>(1u, std::min<uint8_t>(match.replay_skip_votes_needed, cfg::MAX_LOCAL_PLAYERS));
        uint8_t votes = 0;
        for (uint8_t p = 0; p < needed; ++p) {
            if (match.replay_skip_votes_mask & static_cast<uint8_t>(1u << p)) {
                ++votes;
            }
        }
        char skip_lbl[48]{};
        if (needed > 1u) {
            std::snprintf(skip_lbl, sizeof(skip_lbl), "SKIP REPLAY  %u/%u",
                          static_cast<unsigned>(votes), static_cast<unsigned>(needed));
        } else {
            std::snprintf(skip_lbl, sizeof(skip_lbl), "SKIP REPLAY >>");
        }

        sdf_ui_.DrawChamferBox(skip_rect.x, skip_rect.y, skip_rect.w, skip_rect.h, 8.0f, kSkewRow,
                               {hovered ? 0.18f : 0.10f, hovered ? 0.50f : 0.18f, hovered ? 0.86f : 0.32f, 0.95f},
                               {hovered ? 0.10f : 0.05f, hovered ? 0.30f : 0.10f, hovered ? 0.56f : 0.20f, 0.95f},
                               {hovered ? 1.0f : 0.52f, hovered ? 0.96f : 0.80f, 1.0f, 0.96f},
                               1.8f, hovered ? 8.0f : 3.0f);
        font.DrawTextCentered(skip_rect.x + skip_rect.w * 0.5f, skip_rect.y + 8.0f, 1.52f,
                              skip_lbl, 1.0f, 1.0f, 1.0f, 1.0f);
        if (needed > 1u) {
            const float pip_w = 34.0f;
            const float pip_gap = 6.0f;
            const float total_w = static_cast<float>(needed) * pip_w + static_cast<float>(needed - 1u) * pip_gap;
            float px = skip_rect.x + (skip_rect.w - total_w) * 0.5f;
            const float py = skip_rect.y + 29.0f;
            for (uint8_t p = 0; p < needed; ++p) {
                const bool voted = (match.replay_skip_votes_mask & static_cast<uint8_t>(1u << p)) != 0;
                sdf_ui_.DrawChamferBox(px, py, pip_w, 15.0f, 3.0f, kSkewPill,
                                       {voted ? 0.16f : 0.12f, voted ? 0.78f : 0.17f, voted ? 0.42f : 0.25f, 0.96f},
                                       {voted ? 0.08f : 0.07f, voted ? 0.48f : 0.10f, voted ? 0.26f : 0.16f, 0.96f},
                                       {voted ? 0.46f : 0.40f, voted ? 1.0f : 0.55f, voted ? 0.72f : 0.72f, 0.85f},
                                       0.8f, 0.0f);
                char ptxt[8]{};
                std::snprintf(ptxt, sizeof(ptxt), "P%u", static_cast<unsigned>(p + 1u));
                font.DrawTextCentered(px + pip_w * 0.5f, py + 2.5f, 0.90f, ptxt,
                                      voted ? 1.0f : 0.70f, voted ? 1.0f : 0.76f, voted ? 1.0f : 0.84f, 1.0f);
                px += pip_w + pip_gap;
            }
        } else {
            font.DrawTextCentered(skip_rect.x + skip_rect.w * 0.5f, skip_rect.y + 29.0f, 1.05f,
                                  "SPACE / ENTER / A / CLICK", 0.78f, 0.90f, 1.0f, 0.95f);
        }
    } else if (match.phase == MatchPhase::MatchOver && !IsMenuOpen()) {
        const bool is_tie = (match.blue_score == match.orange_score);
        const bool blue_won = (match.blue_score > match.orange_score);
        const float mr = is_tie ? 0.96f : (blue_won ? 0.00f : 1.00f);
        const float mg = is_tie ? 0.80f : (blue_won ? 0.72f : 0.44f);
        const float mb = is_tie ? 0.24f : (blue_won ? 1.00f : 0.08f);
        const float pulse = 0.5f + 0.5f * std::sin(time_sec * 4.5f);

        // Compute MVP from winning team (or overall if tied)
        int mvp_idx = -1;
        int best_pts = -1;
        for (uint8_t c = 0; c < snap.num_cars && c < cfg::MAX_CARS; ++c) {
            const CarState& cs = snap.cars[c];
            if (!is_tie && ((blue_won && cs.team != Team::Blue) || (!blue_won && cs.team != Team::Orange))) {
                continue;
            }
            const int pts = cs.goals * 100 + cs.saves * 50 + cs.shots * 10 + cs.demos * 20;
            if (pts > best_pts) {
                best_pts = pts;
                mvp_idx = static_cast<int>(c);
            }
        }
        if (mvp_idx < 0 && snap.num_cars > 0) {
            mvp_idx = 0;
        }

        // Subtle top & bottom cinematic letterbox vignettes (middle 3D podium stays wide open!)
        font.DrawRect(0.0f, 0.0f, w, 122.0f, 0.01f, 0.03f, 0.07f, 0.62f);
        font.DrawRect(0.0f, h - 178.0f, w, 178.0f, 0.01f, 0.03f, 0.07f, 0.72f);

        // 1. TOP CENTER — Hero Victory Crest Banner
        const float bw = std::clamp(w * 0.44f, 440.0f, 590.0f);
        const float bh = 90.0f;
        const float bx = cx - bw * 0.5f;
        const float by = 18.0f;
        sdf_ui_.DrawChamferBox(bx, by, bw, bh, 14.0f, kSkewPanel,
                               {0.05f, 0.09f, 0.16f, 0.94f}, {0.02f, 0.04f, 0.09f, 0.96f},
                               {mr, mg, mb, 0.85f + 0.15f * pulse}, 2.4f, 14.0f);
        sdf_ui_.DrawChamferBox(bx + 14.0f, by, bw - 28.0f, 4.5f, 2.0f, kSkewPanel,
                               {mr, mg, mb, 1.0f}, {mr * 0.8f, mg * 0.8f, mb * 0.8f, 1.0f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 4.0f);
        ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Trophy,
                                      bx + 42.0f, by + 46.0f, 30.0f, 1.0f, 0.86f, 0.24f, 1.0f);
        ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Trophy,
                                      bx + bw - 42.0f, by + 46.0f, 30.0f, 1.0f, 0.86f, 0.24f, 1.0f);

        const char* win_title = is_tie ? "MATCH TIED" : (blue_won ? "BLUE VICTORY" : "ORANGE VICTORY");
        const float wt_sc = FitTextScale(win_title, bw - 130.0f, 3.05f, 2.0f);
        font.DrawTextCentered(cx + 2.0f, by + 16.0f, wt_sc, win_title, 0.0f, 0.0f, 0.0f, 0.72f);
        font.DrawTextCentered(cx, by + 13.0f, wt_sc, win_title,
                              is_tie ? 1.0f : (blue_won ? 0.36f : 1.0f),
                              is_tie ? 0.88f : (blue_won ? 0.84f : 0.62f),
                              is_tie ? 0.36f : (blue_won ? 1.0f : 0.22f), 1.0f);

        std::snprintf(buf, sizeof(buf), "BLUE  %d  —  %d  ORANGE%s",
                      match.blue_score, match.orange_score,
                      match.is_overtime ? "   [OT]" : "");
        font.DrawTextCentered(cx, by + 56.0f, 1.55f, buf, 0.94f, 0.97f, 1.0f, 0.98f);

        // 2. BOTTOM BAND — MVP Spotlight Card (left) + Team Summary Strip (right)
        const float card_y = h - 166.0f;
        const float card_h = 84.0f;
        const float total_cw = std::min(w - 48.0f, 940.0f);
        const float gap_cw = 18.0f;
        const float mvp_w = total_cw * 0.50f - gap_cw * 0.5f;
        const float sum_w = total_cw - mvp_w - gap_cw;
        const float mvp_x = cx - total_cw * 0.5f;
        const float sum_x = mvp_x + mvp_w + gap_cw;

        if (mvp_idx >= 0) {
            const CarState& mc = snap.cars[mvp_idx];
            const char* mname = CarDisplayName(match, static_cast<int8_t>(mvp_idx));
            sdf_ui_.DrawChamferBox(mvp_x, card_y, mvp_w, card_h, 11.0f, kSkewRow,
                                   {0.10f, 0.08f, 0.04f, 0.92f}, {0.05f, 0.05f, 0.08f, 0.94f},
                                   {1.0f, 0.82f, 0.24f, 0.85f + 0.15f * pulse}, 2.0f, 10.0f);
            sdf_ui_.DrawChamferBox(mvp_x + 12.0f, card_y + 10.0f, 70.0f, 22.0f, 5.0f, kSkewRow,
                                   {1.0f, 0.78f, 0.18f, 1.0f}, {0.92f, 0.56f, 0.08f, 1.0f},
                                   {1.0f, 0.94f, 0.62f, 0.9f}, 1.0f, 4.0f);
            font.DrawTextCentered(mvp_x + 47.0f, card_y + 14.0f, 1.15f, "MVP", 0.06f, 0.05f, 0.02f, 1.0f);
            const float nsc = FitTextScale(mname, mvp_w - 110.0f, 2.05f, 1.35f);
            font.DrawText(mvp_x + 92.0f, card_y + 10.0f, nsc, mname, 1.0f, 0.98f, 0.92f, 1.0f);

            std::snprintf(buf, sizeof(buf), "GOALS %d   |   SAVES %d   |   SHOTS %d   |   DEMOS %d",
                          mc.goals, mc.saves, mc.shots, mc.demos);
            const float ssc = FitTextScale(buf, mvp_w - 30.0f, 1.08f, 0.82f);
            font.DrawText(mvp_x + 16.0f, card_y + 49.0f, ssc, buf, 0.92f, 0.88f, 0.74f, 0.96f);
        }

        // Right compact team summary card (top 3 players total per side summed)
        int b_sh = 0, b_sv = 0, b_dm = 0, o_sh = 0, o_sv = 0, o_dm = 0;
        for (uint8_t c = 0; c < snap.num_cars && c < cfg::MAX_CARS; ++c) {
            const CarState& cs = snap.cars[c];
            if (cs.team == Team::Blue) { b_sh += cs.shots; b_sv += cs.saves; b_dm += cs.demos; }
            else { o_sh += cs.shots; o_sv += cs.saves; o_dm += cs.demos; }
        }
        sdf_ui_.DrawChamferBox(sum_x, card_y, sum_w, card_h, 11.0f, kSkewRow,
                               {0.05f, 0.08f, 0.14f, 0.92f}, {0.03f, 0.05f, 0.09f, 0.94f},
                               {0.34f, 0.56f, 0.82f, 0.65f}, 1.5f, 6.0f);
        font.DrawTextCentered(sum_x + sum_w * 0.5f, card_y + 9.0f, 1.05f, "TEAM STATS", 0.72f, 0.84f, 0.96f, 0.92f);
        std::snprintf(buf, sizeof(buf), "BLUE   G %d  |  SH %d  |  SV %d  |  DM %d",
                      match.blue_score, b_sh, b_sv, b_dm);
        font.DrawText(sum_x + 18.0f, card_y + 32.0f, FitTextScale(buf, sum_w - 36.0f, 1.08f, 0.80f),
                      buf, 0.38f, 0.84f, 1.0f, 0.98f);
        std::snprintf(buf, sizeof(buf), "ORANGE G %d  |  SH %d  |  SV %d  |  DM %d",
                      match.orange_score, o_sh, o_sv, o_dm);
        font.DrawText(sum_x + 18.0f, card_y + 56.0f, FitTextScale(buf, sum_w - 36.0f, 1.08f, 0.80f),
                      buf, 1.0f, 0.64f, 0.24f, 0.98f);

        // 3. ACTION BUTTONS — REMATCH / NEXT MATCH & PLAY HUB / SEASON TABLE
        const float btn_y = h - 66.0f;
        const float btn_h = 46.0f;
        const float btn_w = 216.0f;
        const float btn_gap = 20.0f;
        const UiRect btn_primary{cx - btn_w - btn_gap * 0.5f, btn_y, btn_w, btn_h};
        const UiRect btn_secondary{cx + btn_gap * 0.5f, btn_y, btn_w, btn_h};

        if (input != nullptr && !IsMenuOpen()) {
            const float mx = static_cast<float>(input->MouseX());
            const float my = static_cast<float>(input->MouseY());
            const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);
            if (mouse_moved) {
                if (btn_primary.Contains(mx, my)) matchover_selected_ = 0;
                else if (btn_secondary.Contains(mx, my)) matchover_selected_ = 1;
            }
            if (input->ConsumeMenuLeft() || input->ConsumeMenuRight()) {
                matchover_selected_ = (matchover_selected_ == 0) ? 1 : 0;
                PlayUiSfx(UiSound::Hover);
            }
            int click_x = 0, click_y = 0;
            const bool clicked = input->ConsumeLeftClick(click_x, click_y);
            const bool confirm = input->ConsumeMenuConfirm();
            if ((clicked && btn_primary.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                (confirm && matchover_selected_ == 0)) {
                PlayUiSfx(UiSound::Select);
                pending_matchover_action_ = MatchOverAction::Rematch;
            } else if ((clicked && btn_secondary.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                       (confirm && matchover_selected_ == 1)) {
                PlayUiSfx(UiSound::Select);
                pending_matchover_action_ = matchover_is_season_
                    ? MatchOverAction::SeasonTable : MatchOverAction::PlayHub;
            }
            last_mx_ = mx;
            last_my_ = my;
        }

        const bool sel0 = (matchover_selected_ == 0);
        const bool sel1 = (matchover_selected_ == 1);
        sdf_ui_.DrawChamferBox(btn_primary.x, btn_primary.y, btn_primary.w, btn_primary.h, 10.0f, kSkewRow,
                               {sel0 ? 0.12f : 0.08f, sel0 ? 0.44f : 0.24f, sel0 ? 0.68f : 0.40f, 0.96f},
                               {sel0 ? 0.06f : 0.04f, sel0 ? 0.24f : 0.12f, sel0 ? 0.44f : 0.24f, 0.96f},
                               {mr, mg, mb, sel0 ? 1.0f : 0.72f}, sel0 ? 2.4f : 1.4f, sel0 ? 12.0f : 4.0f);
        font.DrawTextCentered(btn_primary.x + btn_primary.w * 0.5f, btn_primary.y + 13.0f, 1.55f,
                              matchover_is_season_ ? "NEXT MATCH" : "REMATCH", 1.0f, 1.0f, 1.0f, 1.0f);

        sdf_ui_.DrawChamferBox(btn_secondary.x, btn_secondary.y, btn_secondary.w, btn_secondary.h, 10.0f, kSkewRow,
                               {sel1 ? 0.14f : 0.06f, sel1 ? 0.20f : 0.09f, sel1 ? 0.30f : 0.15f, 0.94f},
                               {0.03f, 0.05f, 0.09f, 0.96f},
                               {sel1 ? 0.78f : 0.42f, sel1 ? 0.90f : 0.58f, sel1 ? 1.0f : 0.76f, sel1 ? 0.96f : 0.55f},
                               sel1 ? 2.2f : 1.3f, sel1 ? 10.0f : 2.0f);
        font.DrawTextCentered(btn_secondary.x + btn_secondary.w * 0.5f, btn_secondary.y + 13.0f, 1.50f,
                              matchover_is_season_ ? "SEASON TABLE" : "PLAY HUB",
                              sel1 ? 1.0f : 0.84f, sel1 ? 1.0f : 0.90f, sel1 ? 1.0f : 0.96f, 1.0f);
    }

    // Flush Layer 2 (base HUD, radial gauge, phase banners) before TAB Scoreboard overlay
    sdf_ui_.Flush(nullptr);
    font.Flush();

    // 7. Mid-Match TAB Scoreboard Overlay (Layer 3)
    const bool show_scoreboard = (input != nullptr && input->IsScoreboardHeld() &&
                                  !IsMenuOpen() && match.phase != MatchPhase::MainMenu);
    if (show_scoreboard) {
        DrawScreenScrim(font, w, h, 0.50f);

        const std::vector<ScoreboardRow> rows = BuildScoreboardRows(snap, match);
        const float sw = std::min(690.0f, w - 32.0f);
        const float sh = std::min(368.0f, h - 48.0f);
        const float sx = (w - sw) * 0.5f;
        const float sy = (h - sh) * 0.5f;

        DrawGlassPanel(sdf_ui_, sx, sy, sw, sh, 0.26f, 0.74f, 1.00f, 0.94f, 0.0f, 14.0f);
        // Split Blue (#00B8FF) / Orange (#FF6A00) top team bar
        sdf_ui_.DrawChamferBox(sx + 8.0f, sy, sw * 0.5f - 10.0f, 4.0f, 2.0f, kSkewRow,
                               {0.00f, 0.72f, 1.00f, 0.98f}, {0.12f, 0.42f, 1.00f, 0.98f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 3.0f);
        sdf_ui_.DrawChamferBox(sx + sw * 0.5f + 2.0f, sy, sw * 0.5f - 10.0f, 4.0f, 2.0f, kSkewRow,
                               {1.00f, 0.42f, 0.00f, 0.98f}, {1.00f, 0.62f, 0.00f, 0.98f},
                               {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 3.0f);

        // Live match score header
        if (is_freeplay || is_training_pack) {
            std::snprintf(buf, sizeof(buf), "%s  //  SCOREBOARD", ModeName(cfg.mode));
        } else {
            const int total_sec = std::max(0, static_cast<int>(std::ceil(match.time_remaining)));
            std::snprintf(buf, sizeof(buf), "BLUE %d  -  %d ORANGE   |   %s %uv%u   %s%d:%02d",
                          match.blue_score, match.orange_score,
                          ModeName(cfg.mode), cfg.team_size, cfg.team_size,
                          match.is_overtime ? "+" : "", total_sec / 60, total_sec % 60);
        }
        font.DrawTextCentered(sx + sw * 0.5f, sy + 14.0f, 1.55f, buf, 0.98f, 0.99f, 1.0f, 1.0f);

        // Column positions
        const float col_player = sx + 24.0f;
        const float col_gols = sx + sw - 260.0f;
        const float col_chutes = sx + sw - 195.0f;
        const float col_defesas = sx + sw - 122.0f;
        const float col_demos = sx + sw - 46.0f;

        const float hdr_y = sy + 42.0f;
        sdf_ui_.DrawChamferBox(sx + 14.0f, hdr_y, sw - 28.0f, 22.0f, 5.0f, kSkewRow * 0.5f,
                               {0.09f, 0.14f, 0.24f, 0.94f}, {0.05f, 0.08f, 0.15f, 0.94f},
                               {0.34f, 0.62f, 0.88f, 0.45f}, 1.0f, 0.0f);
        font.DrawText(col_player, hdr_y + 6.0f, 1.10f, "PLAYER", 0.72f, 0.84f, 0.96f, 0.95f);
        font.DrawTextCentered(col_gols, hdr_y + 6.0f, 1.10f, "GOLS", 0.72f, 0.84f, 0.96f, 0.95f);
        font.DrawTextCentered(col_chutes, hdr_y + 6.0f, 1.10f, "CHUTES", 0.72f, 0.84f, 0.96f, 0.95f);
        font.DrawTextCentered(col_defesas, hdr_y + 6.0f, 1.10f, "DEFESAS", 0.72f, 0.84f, 0.96f, 0.95f);
        font.DrawTextCentered(col_demos, hdr_y + 6.0f, 1.10f, "DEMOS", 0.72f, 0.84f, 0.96f, 0.95f);

        int blue_count = 0;
        int orange_count = 0;
        for (const ScoreboardRow& row : rows) {
            if (row.team == Team::Blue) ++blue_count;
            else ++orange_count;
        }

        const float body_y0 = hdr_y + 28.0f;
        const float avail_h = (sy + sh - 12.0f) - body_y0;
        const int total_team_hdrs = (blue_count > 0 ? 1 : 0) + (orange_count > 0 ? 1 : 0);
        const int total_rows = blue_count + orange_count;
        const float sec_h = 20.0f;
        const float row_gap = 3.0f;
        const float row_h = (total_rows > 0)
                                ? std::clamp((avail_h - static_cast<float>(total_team_hdrs) * (sec_h + 4.0f) -
                                              static_cast<float>(std::max(0, total_rows - 1)) * row_gap) /
                                                 static_cast<float>(total_rows),
                                             22.0f, 34.0f)
                                : 28.0f;

        float cur_y = body_y0;

        auto draw_team_section = [&](Team team, const char* sec_title, float tr, float tg, float tb) {
            bool any = false;
            for (const ScoreboardRow& r : rows) {
                if (r.team == team) {
                    any = true;
                    break;
                }
            }
            if (!any) {
                return;
            }
            sdf_ui_.DrawChamferBox(sx + 14.0f, cur_y, sw - 28.0f, sec_h, 4.0f, kSkewRow * 0.45f,
                                   {tr * 0.28f, tg * 0.28f, tb * 0.28f, 0.90f},
                                   {tr * 0.16f, tg * 0.16f, tb * 0.16f, 0.90f},
                                   {tr, tg, tb, 0.50f}, 0.8f, 0.0f);
            sdf_ui_.DrawChamferBox(sx + 16.0f, cur_y + 2.0f, 5.0f, sec_h - 4.0f, 1.5f, kSkewRow * 0.45f,
                                   {tr, tg, tb, 1.0f}, {tr * 0.8f, tg * 0.8f, tb * 0.8f, 1.0f},
                                   {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
            font.DrawText(sx + 28.0f, cur_y + 5.0f, 1.15f, sec_title, tr, tg, tb, 1.0f);
            cur_y += sec_h + 4.0f;

            for (const ScoreboardRow& r : rows) {
                if (r.team != team) {
                    continue;
                }
                const bool is_human = !r.is_bot;
                sdf_ui_.DrawChamferBox(sx + 14.0f, cur_y, sw - 28.0f, row_h, 5.0f, kSkewRow * 0.4f,
                                       {is_human ? (tr * 0.26f + 0.07f) : 0.07f,
                                        is_human ? (tg * 0.26f + 0.09f) : 0.10f,
                                        is_human ? (tb * 0.26f + 0.13f) : 0.17f, 0.92f},
                                       {is_human ? (tr * 0.14f + 0.04f) : 0.04f,
                                        is_human ? (tg * 0.14f + 0.05f) : 0.06f,
                                        is_human ? (tb * 0.14f + 0.08f) : 0.11f, 0.92f},
                                       {is_human ? 0.98f : tr, is_human ? 0.86f : tg, is_human ? 0.32f : tb, is_human ? 0.94f : 0.28f},
                                       is_human ? 1.4f : 0.8f, is_human ? 4.0f : 0.0f);

                const float ty = cur_y + (row_h - 10.0f) * 0.5f;
                const char* pname = (r.name[0] != '\0')
                                        ? r.name.data()
                                        : CarDisplayName(match, static_cast<int8_t>(r.car_id));
                const char* tag = is_human ? (cfg.num_local_players > 1u ? "[HUMAN]" : "[YOU]") : "[BOT]";
                char name_line[40]{};
                std::snprintf(name_line, sizeof(name_line), "%s  %s", pname, tag);
                font.DrawText(col_player, ty, 1.25f, name_line,
                              is_human ? 1.00f : 0.88f,
                              is_human ? 0.94f : 0.92f,
                              is_human ? 0.52f : 0.98f, 1.0f);

                char num_buf[24]{};
                std::snprintf(num_buf, sizeof(num_buf), "%d", r.goals);
                font.DrawTextCentered(col_gols, ty, 1.30f, num_buf, 1.0f, 1.0f, 1.0f, 1.0f);
                std::snprintf(num_buf, sizeof(num_buf), "%d", r.shots);
                font.DrawTextCentered(col_chutes, ty, 1.30f, num_buf, 0.86f, 0.94f, 1.0f, 1.0f);
                std::snprintf(num_buf, sizeof(num_buf), "%d", r.saves);
                font.DrawTextCentered(col_defesas, ty, 1.30f, num_buf, 0.56f, 0.94f, 1.0f, 1.0f);
                std::snprintf(num_buf, sizeof(num_buf), "%d", r.demos);
                font.DrawTextCentered(col_demos, ty, 1.30f, num_buf, 1.0f, 0.72f, 0.42f, 1.0f);

                cur_y += row_h + row_gap;
            }
        };

        draw_team_section(Team::Blue, "BLUE TEAM", 0.00f, 0.72f, 1.00f);
        draw_team_section(Team::Orange, "ORANGE TEAM", 1.00f, 0.52f, 0.06f);

        sdf_ui_.Flush(nullptr);
        font.Flush();
    }

    sdf_ui_.EndFrame(&font);
    return skip_replay_clicked;
}

#if defined(__ANDROID__)
void MenuHud::DrawTouchControls(BitmapFont& font,
                                int win_w, int win_h,
                                const InputManager::TouchOverlayState& ts,
                                bool ball_cam_active) noexcept {
    if (!sdf_ui_.InitializeGL()) {
        return;
    }
    const float wf = static_cast<float>(std::max(1, win_w));
    const float hf = static_cast<float>(std::max(1, win_h));
    const auto lay = InputManager::ComputeTouchLayout(win_w, win_h);
    constexpr float kTwoPi = 6.283185307f;

    sdf_ui_.BeginFrame(win_w, win_h);
    font.Flush();

    // 1. Floating Virtual Thumbstick (matching HUD dark-glass + cyan ring theme)
    {
        const float sox = ts.stick_active ? (ts.stick_origin_x * wf) : lay.stick_cx;
        const float soy = ts.stick_active ? (ts.stick_origin_y * hf) : lay.stick_cy;
        const float srad = lay.stick_r;
        const float base_alpha = ts.stick_active ? 0.56f : 0.34f;

        // Dark-glass backing disc
        sdf_ui_.DrawRoundedBox(sox - srad, soy - srad, srad * 2.0f, srad * 2.0f,
                               srad, 0.0f,
                               {0.05f, 0.09f, 0.16f, base_alpha * 0.72f},
                               {0.02f, 0.04f, 0.09f, base_alpha * 0.85f},
                               {0.18f, 0.74f, 1.00f, ts.stick_active ? 0.85f : 0.42f},
                               ts.stick_active ? 2.2f : 1.5f,
                               ts.stick_active ? 8.0f : 2.0f);

        // Subtle inner guide ring
        sdf_ui_.DrawArc(sox, soy, srad * 0.62f, 1.6f, 0.0f, kTwoPi,
                        {0.34f, 0.82f, 1.00f, ts.stick_active ? 0.42f : 0.18f},
                        {0.16f, 0.52f, 0.90f, ts.stick_active ? 0.32f : 0.12f},
                        {0.20f, 0.78f, 1.00f, 0.0f}, 0.0f, 0.0f);

        // Cardinal directional ticks (N/S/E/W)
        const float t_len = 8.0f;
        const float t_w = 2.5f;
        const float t_off = srad * 0.84f;
        const SdfColor t_col{0.58f, 0.88f, 1.00f, ts.stick_active ? 0.65f : 0.34f};
        sdf_ui_.DrawRoundedBox(sox - t_w * 0.5f, soy - t_off - t_len * 0.5f, t_w, t_len, 1.2f, 0.0f, t_col, t_col, {0,0,0,0}, 0.0f, 0.0f);
        sdf_ui_.DrawRoundedBox(sox - t_w * 0.5f, soy + t_off - t_len * 0.5f, t_w, t_len, 1.2f, 0.0f, t_col, t_col, {0,0,0,0}, 0.0f, 0.0f);
        sdf_ui_.DrawRoundedBox(sox - t_off - t_len * 0.5f, soy - t_w * 0.5f, t_len, t_w, 1.2f, 0.0f, t_col, t_col, {0,0,0,0}, 0.0f, 0.0f);
        sdf_ui_.DrawRoundedBox(sox + t_off - t_len * 0.5f, soy - t_w * 0.5f, t_len, t_w, 1.2f, 0.0f, t_col, t_col, {0,0,0,0}, 0.0f, 0.0f);

        // Thumb knob (anti-aliased glowing disc)
        const float kox = sox + ts.stick_x * srad * 0.68f;
        const float koy = soy + ts.stick_y * srad * 0.68f;
        const float krad = srad * 0.36f;
        sdf_ui_.DrawRoundedBox(kox - krad, koy - krad, krad * 2.0f, krad * 2.0f,
                               krad, 0.0f,
                               {ts.stick_active ? 0.28f : 0.14f, ts.stick_active ? 0.78f : 0.36f, 1.00f, ts.stick_active ? 0.90f : 0.58f},
                               {0.08f, 0.30f, 0.56f, ts.stick_active ? 0.92f : 0.66f},
                               {0.82f, 0.96f, 1.00f, ts.stick_active ? 0.98f : 0.65f},
                               1.8f, ts.stick_active ? 10.0f : 3.0f);
    }

    // Helper for sleek circular dark-glass action buttons (uses exact pixel TouchLayout)
    auto draw_action_circle = [&](float cx, float cy, float rad, const char* lbl,
                                  bool down, float ar, float ag, float ab) {
        const float fill_a = down ? 0.88f : 0.54f;

        sdf_ui_.DrawRoundedBox(cx - rad, cy - rad, rad * 2.0f, rad * 2.0f,
                               rad, 0.0f,
                               {down ? (0.14f + ar * 0.36f) : (0.05f + ar * 0.08f),
                                down ? (0.18f + ag * 0.36f) : (0.09f + ag * 0.08f),
                                down ? (0.24f + ab * 0.36f) : (0.15f + ab * 0.08f), fill_a},
                               {0.02f, 0.04f, 0.09f, down ? 0.92f : 0.66f},
                               {ar, ag, ab, down ? 1.00f : 0.68f},
                               down ? 2.6f : 1.7f, down ? 12.0f : 4.0f);

        sdf_ui_.DrawArc(cx, cy, rad * 0.82f, down ? 2.6f : 1.6f, -2.35f, 4.70f,
                        {ar, ag, ab, down ? 0.95f : 0.45f},
                        {ar * 0.6f, ag * 0.6f, ab * 0.6f, down ? 0.70f : 0.25f},
                        {ar, ag, ab, 0.0f}, 0.0f, 0.0f);

        font.DrawTextCentered(cx, cy + rad * 0.22f, 0.92f, lbl,
                              down ? 1.0f : 0.92f, down ? 1.0f : 0.95f, 1.0f, down ? 1.0f : 0.86f);
    };

    // 2. Right-side Action Cluster (BOOST, JUMP, SLIDE)
    draw_action_circle(lay.boost_cx, lay.boost_cy, lay.boost_r, "BOOST", ts.boost_down, 1.00f, 0.56f, 0.12f);
    draw_action_circle(lay.jump_cx,  lay.jump_cy,  lay.jump_r,  "JUMP",  ts.jump_down,  0.18f, 0.78f, 1.00f);
    draw_action_circle(lay.slide_cx, lay.slide_cy, lay.slide_r, "SLIDE", ts.slide_down, 0.22f, 0.90f, 0.58f);

    // 3. Top Utility Skewed Chamfered Pills (CAM & Pause ||)
    {
        const bool cam_hi = ball_cam_active || ts.cam_down;
        sdf_ui_.DrawChamferBox(lay.cam_cx - lay.cam_w * 0.5f, lay.cam_cy - lay.cam_h * 0.5f,
                               lay.cam_w, lay.cam_h, 8.0f, kSkewPill,
                               {ts.cam_down ? 0.16f : 0.05f, ts.cam_down ? 0.44f : 0.10f, ts.cam_down ? 0.70f : 0.19f, 0.82f},
                               {0.02f, 0.05f, 0.11f, 0.88f},
                               {cam_hi ? 0.24f : 0.52f, cam_hi ? 0.82f : 0.68f, 1.00f, cam_hi ? 0.96f : 0.58f},
                               ts.cam_down ? 2.2f : 1.4f, ts.cam_down ? 8.0f : 2.0f);
        font.DrawTextCentered(lay.cam_cx, lay.cam_cy - 5.5f, 1.05f, "CAM",
                              cam_hi ? 0.45f : 0.88f, cam_hi ? 0.90f : 0.93f, 1.0f, 0.98f);

        sdf_ui_.DrawChamferBox(lay.pause_cx - lay.pause_w * 0.5f, lay.pause_cy - lay.pause_h * 0.5f,
                               lay.pause_w, lay.pause_h, 8.0f, kSkewPill,
                               {ts.pause_down ? 0.20f : 0.05f, ts.pause_down ? 0.34f : 0.10f, ts.pause_down ? 0.52f : 0.19f, 0.82f},
                               {0.02f, 0.05f, 0.11f, 0.88f},
                               {0.62f, 0.80f, 1.00f, ts.pause_down ? 0.98f : 0.56f},
                               ts.pause_down ? 2.2f : 1.4f, ts.pause_down ? 8.0f : 1.5f);
        const float bh = lay.pause_h * 0.42f;
        const float bw = 4.5f;
        const SdfColor bcol{0.94f, 0.97f, 1.00f, ts.pause_down ? 1.0f : 0.90f};
        sdf_ui_.DrawRoundedBox(lay.pause_cx - 7.5f, lay.pause_cy - bh * 0.5f, bw, bh, 1.5f, 0.0f, bcol, bcol, {0,0,0,0}, 0.0f, 0.0f);
        sdf_ui_.DrawRoundedBox(lay.pause_cx + 3.0f, lay.pause_cy - bh * 0.5f, bw, bh, 1.5f, 0.0f, bcol, bcol, {0,0,0,0}, 0.0f, 0.0f);
    }

    // Crisp vector icons centered inside the action circles
    {
        ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Boost,
                                      lay.boost_cx, lay.boost_cy - lay.boost_r * 0.18f, lay.boost_r * 0.62f,
                                      1.00f, 0.82f, 0.30f, ts.boost_down ? 1.0f : 0.92f);
        ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Arrow,
                                      lay.jump_cx, lay.jump_cy - lay.jump_r * 0.18f, lay.jump_r * 0.58f,
                                      0.42f, 0.90f, 1.00f, ts.jump_down ? 1.0f : 0.92f);
        ProceduralArt::DrawVectorIcon(font, ProceduralArt::VectorIcon::Controller,
                                      lay.slide_cx, lay.slide_cy - lay.slide_r * 0.18f, lay.slide_r * 0.62f,
                                      0.40f, 0.98f, 0.68f, ts.slide_down ? 1.0f : 0.92f);
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
}
#endif

MenuAction MenuHud::HandleLanLobbyMenu(BitmapFont& font, int win_w, int win_h,
                                       InputManager& input, UserSettings& settings,
                                       LanSession* lan) {
    const float w = static_cast<float>(win_w);
    const float h = static_cast<float>(win_h);

    int click_x = 0, click_y = 0;
    const bool clicked = input.ConsumeLeftClick(click_x, click_y);
    const float mx = static_cast<float>(input.MouseX());
    const float my = static_cast<float>(input.MouseY());
    const bool mouse_moved = (std::fabs(mx - last_mx_) > 1.0f || std::fabs(my - last_my_) > 1.0f);
    const bool left_edge = input.ConsumeMenuLeft();
    const bool right_edge = input.ConsumeMenuRight();
    const bool confirm_edge = input.ConsumeMenuConfirm();

    DrawScreenScrim(font, w, h, 0.62f);

    // Ensure LAN socket matches active tab (Host vs Join/Discovery)
    if (lan) {
        if (!lan_tab_join_ && !lan->IsHosting()) {
            (void)lan->StartHost(LanSession::kDefaultGamePort);
        } else if (lan_tab_join_ && !lan->IsClient()) {
            (void)lan->StartClientDiscovery();
        }
    }

    const float margin_x = SafeMarginX(w);
    const float total_w = std::clamp(w - margin_x * 2.0f, 600.0f, 1020.0f);
    const float gx = (w - total_w) * 0.5f;

    char ip_badge[64]{};
    if (lan) {
        std::snprintf(ip_badge, sizeof(ip_badge), "IP: %s:%u",
                      lan->LocalIpString(), static_cast<unsigned>(lan->GamePort()));
    } else {
        std::snprintf(ip_badge, sizeof(ip_badge), "WI-FI LAN");
    }
    DrawUnifiedHeaderBar(sdf_ui_, font, gx, 22.0f, total_w, "LAN CO-OP",
                         "PC + ANDROID WI-FI MULTIPLAYER  //  AUTO-DISCOVERY",
                         0.20f, 0.94f, 0.76f, ip_badge, ProceduralArt::VectorIcon::Controller);

    const float pulse = 0.5f + 0.5f * std::sin(anim_time_ * 4.5f);
    const float tab_y = 90.0f;
    const float tab_h = 36.0f;
    const float tab_gap = 14.0f;
    const float tab_w = (total_w - tab_gap) * 0.5f;

    // Top Mode Tabs: [HOST GAME] | [JOIN GAME (WI-FI)]
    Rect host_tab{gx, tab_y, tab_w, tab_h};
    Rect join_tab{gx + tab_w + tab_gap, tab_y, tab_w, tab_h};

    auto draw_tab = [&](const Rect& tr, const char* lbl, bool sel, float ar, float ag, float ab) {
        sdf_ui_.DrawChamferBox(tr.x, tr.y, tr.w, tr.h, 8.0f, kSkewRow,
                               {sel ? (0.08f + ar * 0.24f) : 0.05f,
                                sel ? (0.12f + ag * 0.24f) : 0.09f,
                                sel ? (0.18f + ab * 0.24f) : 0.15f, 0.95f},
                               {0.03f, 0.05f, 0.10f, 0.95f},
                               {ar, ag, ab, sel ? 1.0f : 0.36f},
                               sel ? 1.8f : 1.0f, sel ? 6.0f : 0.0f);
        font.DrawTextCentered(tr.x + tr.w * 0.5f, tr.y + 11.0f, 1.38f, lbl,
                              sel ? 1.0f : 0.72f, sel ? 1.0f : 0.80f, sel ? 1.0f : 0.88f, 1.0f);
    };
    draw_tab(host_tab, "HOST LAN GAME", !lan_tab_join_, 0.20f, 0.94f, 0.76f);
    draw_tab(join_tab, "JOIN LAN GAME",  lan_tab_join_, 0.22f, 0.76f, 1.00f);

    if (clicked && host_tab.Contains(static_cast<float>(click_x), static_cast<float>(click_y)) && lan_tab_join_) {
        PlayUiSfx(UiSound::Toggle);
        lan_tab_join_ = false;
        selected_row_ = 0;
        if (lan) (void)lan->StartHost(LanSession::kDefaultGamePort);
    } else if (clicked && join_tab.Contains(static_cast<float>(click_x), static_cast<float>(click_y)) && !lan_tab_join_) {
        PlayUiSfx(UiSound::Toggle);
        lan_tab_join_ = true;
        selected_row_ = 0;
        if (lan) (void)lan->StartClientDiscovery();
    }

    const float py = tab_y + tab_h + 12.0f;
    const float ph = std::max(300.0f, (h - kFooterHeight - 12.0f) - py);
    MenuAction action = MenuAction::None;

    if (!lan_tab_join_) {
        // ==================== HOST TAB ====================
        const uint8_t total_p = lan ? lan->HostTotalPlayers() : 1u;
        const uint8_t min_ts = (settings.local_team_split == LocalTeamSplit::Coop)
                                   ? std::clamp<uint8_t>(total_p, 1u, 3u)
                                   : std::clamp<uint8_t>(static_cast<uint8_t>((total_p + 1u) / 2u), 1u, 3u);
        if (settings.last_team_size < min_ts) {
            settings.last_team_size = min_ts;
        }

        // Rows: 0=Teams(Co-op/Versus), 1=Mode, 2=TeamSize, 3=Difficulty, 4=Arena, 5=START LAN MATCH, 6=BACK
        constexpr int kHostRows = 7;
        selected_row_ = std::clamp(selected_row_, 0, kHostRows - 1);
        if (input.ConsumeMenuUp()) selected_row_ = (selected_row_ + kHostRows - 1) % kHostRows;
        if (input.ConsumeMenuDown()) selected_row_ = (selected_row_ + 1) % kHostRows;

        const bool split_cols = (total_w >= 700.0f);
        const float col_gap = 18.0f;
        const float lw = split_cols ? (total_w * 0.56f) : total_w;
        DrawGlassPanel(sdf_ui_, gx, py, lw, ph, 0.20f, 0.94f, 0.76f, 0.93f, 0.0f, 14.0f);

        const float back_h = 34.0f;
        const float cta_h = 44.0f;
        const float back_y = py + ph - back_h - 12.0f;
        const float cta_y = back_y - cta_h - 10.0f;
        const float row_y0 = py + 16.0f;
        const float row_gap = 8.0f;
        const float avail_h = std::max(140.0f, (cta_y - 12.0f) - row_y0);
        const float row_h = std::clamp((avail_h - 4.0f * row_gap) / 5.0f, 28.0f, 44.0f);

        auto draw_sel = [&](int idx, const char* label, const char* value, const Vec3& col) -> int {
            Rect r{gx + 18.0f, row_y0 + static_cast<float>(idx) * (row_h + row_gap), lw - 36.0f, row_h};
            if (mouse_moved && r.Contains(mx, my)) selected_row_ = idx;
            const bool active = (selected_row_ == idx);
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                                   {active ? 0.12f : 0.06f, active ? 0.22f : 0.10f, active ? 0.34f : 0.17f, 0.94f},
                                   {0.03f, 0.06f, 0.11f, 0.94f},
                                   {col.x, col.y, col.z, active ? 0.96f : 0.36f},
                                   active ? 1.5f : 1.0f, active ? (7.0f + 2.5f * pulse) : 0.0f);
            const float sc = (row_h < 34.0f) ? 1.15f : 1.32f;
            const float ty = r.y + (r.h - 8.0f * sc) * 0.5f;
            font.DrawText(r.x + 14.0f, ty, sc, label, 0.86f, 0.91f, 0.97f, 1.0f);
            char vbuf[64]{};
            std::snprintf(vbuf, sizeof(vbuf), "< %s >", value);
            const float vsc = FitTextScale(vbuf, r.w * 0.56f, sc, 0.85f);
            const float vw = BitmapFont::MeasureWidth(vbuf, vsc);
            font.DrawText(r.x + r.w - vw - 14.0f, ty, vsc, vbuf, col.x, col.y, col.z, 1.0f);
            int delta = 0;
            if (active && right_edge) delta = 1;
            if (active && left_edge) delta = -1;
            if (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) {
                delta = (static_cast<float>(click_x) < r.x + r.w * 0.5f) ? -1 : 1;
            } else if (active && confirm_edge) {
                delta = 1;
            }
            return delta;
        };

        // 0: Teams (CO-OP / VERSUS)
        if (draw_sel(0, "TEAMS", LocalTeamSplitName(settings.local_team_split), {0.20f, 0.94f, 0.76f}) != 0) {
            settings.local_team_split = (settings.local_team_split == LocalTeamSplit::Coop)
                                            ? LocalTeamSplit::Versus
                                            : LocalTeamSplit::Coop;
            PlayUiSfx(UiSound::Toggle);
            action = MenuAction::SettingsChanged;
        }
        // 1: Mode
        {
            const int d = draw_sel(1, "MODE", ModeName(settings.last_mode), {0.24f, 0.82f, 1.00f});
            if (d != 0) {
                static constexpr std::array<GameMode, 4> kModes = {{
                    GameMode::Soccar, GameMode::Rumble, GameMode::Heatseeker, GameMode::BeachBall
                }};
                int cur = 0;
                for (int i = 0; i < 4; ++i) if (kModes[static_cast<size_t>(i)] == settings.last_mode) cur = i;
                settings.last_mode = kModes[static_cast<size_t>((cur + d + 4) % 4)];
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
        // 2: Team Size
        {
            char ts_buf[16]{};
            std::snprintf(ts_buf, sizeof(ts_buf), "%uv%u",
                          static_cast<unsigned>(settings.last_team_size),
                          static_cast<unsigned>(settings.last_team_size));
            const int d = draw_sel(2, "TEAM SIZE", ts_buf, {0.42f, 0.92f, 0.56f});
            if (d != 0) {
                int ts = static_cast<int>(settings.last_team_size) + d;
                if (ts > 3) ts = static_cast<int>(min_ts);
                if (ts < static_cast<int>(min_ts)) ts = 3;
                settings.last_team_size = static_cast<uint8_t>(ts);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
        // 3: Bot Difficulty
        {
            const int d = draw_sel(3, "BOTS", DifficultyName(settings.last_difficulty), {1.00f, 0.78f, 0.24f});
            if (d != 0) {
                constexpr int kNumDiff = 10;
                int nd = (static_cast<int>(settings.last_difficulty) + d + kNumDiff) % kNumDiff;
                settings.last_difficulty = static_cast<BotDifficulty>(nd);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }
        // 4: Arena
        {
            const int d = draw_sel(4, "ARENA", cosmetics::ArenaThemeName(settings.arena_theme), {0.72f, 0.64f, 1.00f});
            if (d != 0) {
                const int n_themes = static_cast<int>(cosmetics::NUM_ARENA_THEMES);
                int nt = (static_cast<int>(settings.arena_theme) + d + n_themes) % n_themes;
                settings.arena_theme = static_cast<ArenaTheme>(nt);
                PlayUiSfx(UiSound::Toggle);
                action = MenuAction::SettingsChanged;
            }
        }

        // 5: START LAN MATCH CTA
        {
            Rect r{gx + 18.0f, cta_y, lw - 36.0f, cta_h};
            if (mouse_moved && r.Contains(mx, my)) selected_row_ = 5;
            const bool active = (selected_row_ == 5);
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 9.0f, kSkewRow,
                                   {active ? 0.14f : 0.08f, active ? 0.74f : 0.50f, active ? 0.44f : 0.30f, 0.97f},
                                   {0.05f, 0.34f, 0.20f, 0.97f},
                                   {0.46f, 1.00f, 0.78f, active ? 1.0f : 0.80f},
                                   2.0f, active ? (10.0f + 4.0f * pulse) : 3.0f);
            char cta_lbl[48]{};
            std::snprintf(cta_lbl, sizeof(cta_lbl), "START LAN MATCH (%uP)", static_cast<unsigned>(total_p));
            font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (cta_h - 15.0f) * 0.5f, 1.80f, cta_lbl, 1.0f, 1.0f, 1.0f, 1.0f);
            if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                (active && confirm_edge)) {
                PlayUiSfx(UiSound::Select);
                action = MenuAction::StartLanMatch;
            }
        }

        // 6: BACK TO PLAY HUB
        {
            Rect r{gx + 18.0f, back_y, lw - 36.0f, back_h};
            if (mouse_moved && r.Contains(mx, my)) selected_row_ = 6;
            const bool active = (selected_row_ == 6);
            sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                                   {active ? 0.22f : 0.09f, active ? 0.34f : 0.14f, active ? 0.50f : 0.24f, 0.94f},
                                   {0.05f, 0.08f, 0.14f, 0.94f},
                                   {0.50f, 0.72f, 0.96f, active ? 0.96f : 0.50f}, 1.4f, active ? 6.0f : 0.0f);
            font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (back_h - 11.0f) * 0.5f, 1.35f, "< STOP HOSTING & BACK", 0.95f, 0.97f, 1.0f, 1.0f);
            if (action != MenuAction::StartLanMatch &&
                ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                 (active && confirm_edge))) {
                PlayUiSfx(UiSound::Back);
                if (lan) lan->Disconnect();
                screen_ = MenuScreen::PlayHub;
                selected_row_ = 7;
                action = MenuAction::LanDisconnect;
            }
        }

        // Right column: Live Connected Squad Roster
        if (split_cols) {
            const float rx = gx + lw + col_gap;
            const float rw = total_w - lw - col_gap;
            DrawGlassPanel(sdf_ui_, rx, py, rw, ph, 0.24f, 0.80f, 1.00f, 0.92f, 0.0f, 14.0f);

            char hdr[48]{};
            std::snprintf(hdr, sizeof(hdr), "LOBBY PLAYERS (%u / 4)", static_cast<unsigned>(total_p));
            font.DrawText(rx + 18.0f, py + 16.0f, 1.42f, hdr, 0.96f, 0.99f, 1.0f, 1.0f);
            font.DrawText(rx + 18.0f, py + 38.0f, 0.96f,
                          "SHARE YOUR IP OR JOIN AUTOMATICALLY ON WI-FI",
                          0.58f, 0.82f, 0.96f, 0.92f);

            const float sy0 = py + 66.0f;
            const float slot_h = 46.0f;
            const float slot_gap = 10.0f;
            for (int p = 0; p < 4; ++p) {
                const float sy = sy0 + static_cast<float>(p) * (slot_h + slot_gap);
                const bool occupied = (p == 0) || (lan && lan->RemotePeers()[static_cast<size_t>(p - 1)].connected);
                const bool is_blue = (settings.local_team_split == LocalTeamSplit::Coop)
                                         ? (p < static_cast<int>(settings.last_team_size))
                                         : ((p % 2) == 0);
                const float tr = is_blue ? 0.18f : 1.00f;
                const float tg = is_blue ? 0.72f : 0.56f;
                const float tb = is_blue ? 1.00f : 0.14f;
                sdf_ui_.DrawChamferBox(rx + 16.0f, sy, rw - 32.0f, slot_h, 7.0f, kSkewRow,
                                       {occupied ? (0.06f + tr * 0.12f) : 0.04f,
                                        occupied ? (0.09f + tg * 0.12f) : 0.06f,
                                        occupied ? (0.14f + tb * 0.12f) : 0.10f, 0.92f},
                                       {0.02f, 0.04f, 0.08f, 0.92f},
                                       {tr, tg, tb, occupied ? 0.86f : 0.24f}, occupied ? 1.4f : 1.0f, 0.0f);
                char line[64]{};
                if (p == 0) {
                    std::snprintf(line, sizeof(line), "P1  //  HOST (%s)", cosmetics::BodyName(settings.loadout.body));
                } else if (occupied && lan) {
                    const auto& peer = lan->RemotePeers()[static_cast<size_t>(p - 1)];
                    std::snprintf(line, sizeof(line), "P%d  //  %s (%s)",
                                  p + 1, peer.name.data(), cosmetics::BodyName(peer.loadout.body));
                } else {
                    std::snprintf(line, sizeof(line), "P%d  //  OPEN LAN SLOT", p + 1);
                }
                font.DrawText(rx + 28.0f, sy + 16.0f, 1.16f, line,
                              occupied ? 0.98f : 0.48f, occupied ? 0.99f : 0.56f, occupied ? 1.0f : 0.66f, 1.0f);
                if (occupied) {
                    const char* ttag = is_blue ? "BLUE" : "ORANGE";
                    const float tw = BitmapFont::MeasureWidth(ttag, 1.02f);
                    font.DrawText(rx + rw - tw - 28.0f, sy + 17.0f, 1.02f, ttag, tr, tg, tb, 1.0f);
                }
            }

            if (lan) {
                font.DrawText(rx + 18.0f, py + ph - 32.0f, 0.98f, lan->StatusText(), 0.44f, 0.96f, 0.78f, 0.95f);
            }
        }
    } else {
        // ==================== JOIN TAB ====================
        DrawGlassPanel(sdf_ui_, gx, py, total_w, ph, 0.22f, 0.76f, 1.00f, 0.93f, 0.0f, 14.0f);

        const bool connected = (lan && lan->IsClientConnected());
        if (connected) {
            font.DrawTextCentered(gx + total_w * 0.5f, py + ph * 0.30f, 1.95f,
                                  "CONNECTED TO LAN HOST!", 0.24f, 0.96f, 0.72f, 1.0f);
            font.DrawTextCentered(gx + total_w * 0.5f, py + ph * 0.44f, 1.25f,
                                  lan->StatusText(), 0.90f, 0.96f, 1.0f, 0.98f);
            font.DrawTextCentered(gx + total_w * 0.5f, py + ph * 0.55f, 1.08f,
                                  "MATCH WILL LAUNCH AUTOMATICALLY WHEN HOST STARTS",
                                  0.62f, 0.84f, 0.98f, 0.94f);

            Rect disc_r{gx + total_w * 0.5f - 150.0f, py + ph - 60.0f, 300.0f, 40.0f};
            sdf_ui_.DrawChamferBox(disc_r.x, disc_r.y, disc_r.w, disc_r.h, 8.0f, kSkewRow,
                                   {0.44f, 0.14f, 0.18f, 0.95f}, {0.20f, 0.06f, 0.09f, 0.95f},
                                   {1.0f, 0.42f, 0.48f, 0.95f}, 1.6f, 6.0f);
            font.DrawTextCentered(disc_r.x + disc_r.w * 0.5f, disc_r.y + 13.0f, 1.38f, "< DISCONNECT", 1.0f, 1.0f, 1.0f, 1.0f);
            if ((clicked && disc_r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) || confirm_edge) {
                PlayUiSfx(UiSound::Back);
                lan->Disconnect();
                (void)lan->StartClientDiscovery();
            }
        } else {
            const size_t n_hosts = lan ? lan->DiscoveredHostCount() : 0u;
            const int list_slots = static_cast<int>(std::min<size_t>(n_hosts, 4u));
            // Rows: 0..list_slots-1 = discovered hosts, list_slots = Manual IP octet selector, list_slots+1 = Connect IP, list_slots+2 = Back
            const int manual_row = list_slots;
            const int connect_row = list_slots + 1;
            const int back_row = list_slots + 2;
            const int total_rows = back_row + 1;
            selected_row_ = std::clamp(selected_row_, 0, total_rows - 1);
            if (input.ConsumeMenuUp()) selected_row_ = (selected_row_ + total_rows - 1) % total_rows;
            if (input.ConsumeMenuDown()) selected_row_ = (selected_row_ + 1) % total_rows;

            char scan_hdr[80]{};
            std::snprintf(scan_hdr, sizeof(scan_hdr), "DISCOVERED WI-FI GAMES (%zu FOUND)", n_hosts);
            font.DrawText(gx + 22.0f, py + 16.0f, 1.36f, scan_hdr, 0.96f, 0.99f, 1.0f, 1.0f);

            const float list_y0 = py + 46.0f;
            const float host_h = 46.0f;
            const float host_gap = 8.0f;

            if (list_slots == 0) {
                sdf_ui_.DrawChamferBox(gx + 22.0f, list_y0, total_w - 44.0f, 54.0f, 8.0f, kSkewRow,
                                       {0.05f, 0.08f, 0.14f, 0.88f}, {0.03f, 0.05f, 0.10f, 0.88f},
                                       {0.30f, 0.56f, 0.78f, 0.42f}, 1.1f, 0.0f);
                font.DrawTextCentered(gx + total_w * 0.5f, list_y0 + 19.0f, 1.18f,
                                      "SEARCHING LOCAL WI-FI... OPEN 'HOST LAN GAME' ON ANOTHER DEVICE",
                                      0.66f, 0.84f, 0.98f, 0.95f);
            } else {
                const auto& hosts = lan->DiscoveredHosts();
                for (int i = 0; i < list_slots; ++i) {
                    const auto& dh = hosts[static_cast<size_t>(i)];
                    Rect r{gx + 22.0f, list_y0 + static_cast<float>(i) * (host_h + host_gap), total_w - 44.0f, host_h};
                    if (mouse_moved && r.Contains(mx, my)) selected_row_ = i;
                    const bool active = (selected_row_ == i);
                    sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 8.0f, kSkewRow,
                                           {active ? 0.12f : 0.06f, active ? 0.30f : 0.12f, active ? 0.44f : 0.20f, 0.95f},
                                           {0.03f, 0.06f, 0.12f, 0.95f},
                                           {0.22f, 0.88f, 1.00f, active ? 1.0f : 0.52f},
                                           active ? 1.8f : 1.1f, active ? (8.0f + 3.0f * pulse) : 0.0f);
                    char info[128]{};
                    std::snprintf(info, sizeof(info), "%s  (%s:%u)  //  %s %uv%u %s",
                                  dh.host_name.data(), dh.ip.data(), static_cast<unsigned>(dh.port),
                                  ModeName(dh.mode), static_cast<unsigned>(dh.team_size), static_cast<unsigned>(dh.team_size),
                                  LocalTeamSplitName(dh.team_split));
                    font.DrawText(r.x + 16.0f, r.y + 15.0f, FitTextScale(info, r.w - 140.0f, 1.24f, 0.90f),
                                  info, 1.0f, 1.0f, 1.0f, 1.0f);
                    char join_tag[32]{};
                    std::snprintf(join_tag, sizeof(join_tag), "%u/%u  JOIN >",
                                  static_cast<unsigned>(dh.players_connected),
                                  static_cast<unsigned>(dh.max_players));
                    const float jw = BitmapFont::MeasureWidth(join_tag, 1.18f);
                    font.DrawText(r.x + r.w - jw - 16.0f, r.y + 15.0f, 1.18f, join_tag, 0.24f, 0.96f, 0.74f, 1.0f);
                    if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                        (active && confirm_edge)) {
                        PlayUiSfx(UiSound::Select);
                        (void)lan->ConnectToHost(dh.ip.data(), dh.port, settings.loadout);
                    }
                }
            }

            // Manual IP fallback controls (gamepad + touch friendly: select octet & +/-)
            const float back_h = 34.0f;
            const float conn_h = 40.0f;
            const float man_h = 40.0f;
            const float back_y = py + ph - back_h - 12.0f;
            const float conn_y = back_y - conn_h - 10.0f;
            const float man_y = conn_y - man_h - 10.0f;

            {
                Rect r{gx + 22.0f, man_y, total_w - 44.0f, man_h};
                if (mouse_moved && r.Contains(mx, my)) selected_row_ = manual_row;
                const bool active = (selected_row_ == manual_row);
                sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                                       {active ? 0.11f : 0.05f, active ? 0.19f : 0.09f, active ? 0.30f : 0.15f, 0.93f},
                                       {0.03f, 0.05f, 0.10f, 0.93f},
                                       {0.56f, 0.80f, 1.00f, active ? 0.95f : 0.36f}, active ? 1.5f : 1.0f, 0.0f);
                char ip_txt[64]{};
                std::snprintf(ip_txt, sizeof(ip_txt), "DIRECT IP (OCTET %d):  %u.%u.%u.%u",
                              lan_manual_octet_ + 1,
                              static_cast<unsigned>(lan_manual_ip_[0]),
                              static_cast<unsigned>(lan_manual_ip_[1]),
                              static_cast<unsigned>(lan_manual_ip_[2]),
                              static_cast<unsigned>(lan_manual_ip_[3]));
                font.DrawText(r.x + 16.0f, r.y + 13.0f, 1.22f, ip_txt, 0.92f, 0.96f, 1.0f, 1.0f);
                font.DrawText(r.x + r.w - 230.0f, r.y + 14.0f, 0.96f, "[L/R] +/-  [ENTER] NEXT OCTET", 0.60f, 0.82f, 0.96f, 0.92f);

                if (active && left_edge) {
                    lan_manual_ip_[static_cast<size_t>(lan_manual_octet_)] =
                        static_cast<uint8_t>((static_cast<int>(lan_manual_ip_[static_cast<size_t>(lan_manual_octet_)]) + 255) % 256);
                    PlayUiSfx(UiSound::Toggle);
                } else if (active && right_edge) {
                    lan_manual_ip_[static_cast<size_t>(lan_manual_octet_)] =
                        static_cast<uint8_t>((static_cast<int>(lan_manual_ip_[static_cast<size_t>(lan_manual_octet_)]) + 1) % 256);
                    PlayUiSfx(UiSound::Toggle);
                } else if ((active && confirm_edge) ||
                           (clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y)))) {
                    lan_manual_octet_ = (lan_manual_octet_ + 1) % 4;
                    PlayUiSfx(UiSound::Toggle);
                }
            }

            {
                Rect r{gx + 22.0f, conn_y, total_w - 44.0f, conn_h};
                if (mouse_moved && r.Contains(mx, my)) selected_row_ = connect_row;
                const bool active = (selected_row_ == connect_row);
                sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 8.0f, kSkewRow,
                                       {active ? 0.14f : 0.08f, active ? 0.56f : 0.34f, active ? 0.72f : 0.48f, 0.96f},
                                       {0.04f, 0.22f, 0.34f, 0.96f},
                                       {0.34f, 0.90f, 1.00f, active ? 1.0f : 0.72f},
                                       1.8f, active ? (8.0f + 3.0f * pulse) : 2.0f);
                char btn_lbl[64]{};
                std::snprintf(btn_lbl, sizeof(btn_lbl), "CONNECT TO %u.%u.%u.%u",
                              static_cast<unsigned>(lan_manual_ip_[0]),
                              static_cast<unsigned>(lan_manual_ip_[1]),
                              static_cast<unsigned>(lan_manual_ip_[2]),
                              static_cast<unsigned>(lan_manual_ip_[3]));
                font.DrawTextCentered(r.x + r.w * 0.5f, r.y + 12.0f, 1.48f, btn_lbl, 1.0f, 1.0f, 1.0f, 1.0f);
                if (lan && ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                            (active && confirm_edge))) {
                    char ip_str[32]{};
                    std::snprintf(ip_str, sizeof(ip_str), "%u.%u.%u.%u",
                                  static_cast<unsigned>(lan_manual_ip_[0]),
                                  static_cast<unsigned>(lan_manual_ip_[1]),
                                  static_cast<unsigned>(lan_manual_ip_[2]),
                                  static_cast<unsigned>(lan_manual_ip_[3]));
                    PlayUiSfx(UiSound::Select);
                    (void)lan->ConnectToHost(ip_str, LanSession::kDefaultGamePort, settings.loadout);
                }
            }

            {
                Rect r{gx + 22.0f, back_y, total_w - 44.0f, back_h};
                if (mouse_moved && r.Contains(mx, my)) selected_row_ = back_row;
                const bool active = (selected_row_ == back_row);
                sdf_ui_.DrawChamferBox(r.x, r.y, r.w, r.h, 7.0f, kSkewRow,
                                       {active ? 0.22f : 0.09f, active ? 0.34f : 0.14f, active ? 0.50f : 0.24f, 0.94f},
                                       {0.05f, 0.08f, 0.14f, 0.94f},
                                       {0.50f, 0.72f, 0.96f, active ? 0.96f : 0.50f}, 1.4f, active ? 6.0f : 0.0f);
                font.DrawTextCentered(r.x + r.w * 0.5f, r.y + (back_h - 11.0f) * 0.5f, 1.35f, "< BACK TO PLAY HUB", 0.95f, 0.97f, 1.0f, 1.0f);
                if ((clicked && r.Contains(static_cast<float>(click_x), static_cast<float>(click_y))) ||
                    (active && confirm_edge)) {
                    PlayUiSfx(UiSound::Back);
                    if (lan) lan->Disconnect();
                    screen_ = MenuScreen::PlayHub;
                    selected_row_ = 7;
                    action = MenuAction::LanDisconnect;
                }
            }
        }
    }

    sdf_ui_.Flush(nullptr);
    font.Flush();
    DrawFooterBar(font, w, h,
                  lan_tab_join_
                      ? "[TAP / ENTER] JOIN HOST   [LEFT/RIGHT] EDIT DIRECT IP   [ESC / B] BACK"
                      : "[LEFT/RIGHT] CONFIGURE   [ENTER / A] START LAN MATCH   [ESC / B] BACK");
    return action;
}

} // namespace rl
