#pragma once

#include "core/types.hpp"

#include <array>
#include <cstdint>

namespace rl::cosmetics {

inline constexpr size_t NUM_CAR_BODIES = 6;
inline constexpr size_t NUM_PAINT_FINISHES = 5;
inline constexpr size_t NUM_WHEEL_STYLES = 6;
inline constexpr size_t NUM_BOOST_STYLES = 7;
inline constexpr size_t NUM_TRAIL_STYLES = 6;
inline constexpr size_t NUM_ARENA_THEMES = 4;
inline constexpr size_t NUM_TOPPER_STYLES = 6;
inline constexpr size_t NUM_GOAL_EXPLOSIONS = 6;
inline constexpr size_t NUM_BLUE_COLORS = 10;
inline constexpr size_t NUM_ORANGE_COLORS = 10;
inline constexpr size_t NUM_ACCENT_COLORS = 12;
inline constexpr size_t NUM_BUILTIN_DECALS = 6; // None, Stripes, Flames, Lightning, CyberGrid, Bugdroid

struct NamedColor {
    const char* name;
    Vec3 rgb;
};

inline constexpr std::array<NamedColor, NUM_BLUE_COLORS> kBluePalette = {{
    {"COBALT BLUE",  {0.14f, 0.54f, 0.98f}},
    {"SKY BLUE",     {0.24f, 0.78f, 1.00f}},
    {"ROYAL INDIGO", {0.26f, 0.28f, 0.92f}},
    {"DEEP NAVY",    {0.08f, 0.22f, 0.62f}},
    {"ELECTRIC CYAN",{0.06f, 0.86f, 0.90f}},
    {"TEAL",         {0.08f, 0.62f, 0.58f}},
    {"EMERALD",      {0.10f, 0.72f, 0.34f}},
    {"MINT GREEN",   {0.26f, 0.90f, 0.56f}},
    {"VIOLET",       {0.52f, 0.24f, 0.94f}},
    {"ICE BLUE",     {0.56f, 0.84f, 1.00f}}
}};

inline constexpr std::array<NamedColor, NUM_ORANGE_COLORS> kOrangePalette = {{
    {"TANGERINE",    {0.98f, 0.46f, 0.10f}},
    {"CRIMSON RED",  {0.92f, 0.14f, 0.16f}},
    {"SOLAR GOLD",   {0.98f, 0.76f, 0.12f}},
    {"HOT PINK",     {0.98f, 0.24f, 0.62f}},
    {"MAGENTA",      {0.84f, 0.16f, 0.76f}},
    {"CORAL",        {0.98f, 0.40f, 0.34f}},
    {"SUNSET AMBER", {0.96f, 0.58f, 0.08f}},
    {"RUBY",         {0.68f, 0.08f, 0.16f}},
    {"LEMON YELLOW", {0.96f, 0.90f, 0.18f}},
    {"COPPER",       {0.80f, 0.38f, 0.18f}}
}};

inline constexpr std::array<NamedColor, NUM_ACCENT_COLORS> kAccentPalette = {{
    {"TITANIUM WHITE", {0.96f, 0.97f, 0.99f}},
    {"OBSIDIAN BLACK", {0.10f, 0.11f, 0.14f}},
    {"GOLD",           {1.00f, 0.82f, 0.18f}},
    {"NEON CYAN",      {0.18f, 0.94f, 1.00f}},
    {"ANDROID LIME",   {0.24f, 0.86f, 0.38f}},
    {"CRIMSON",        {0.96f, 0.16f, 0.22f}},
    {"HYPER VIOLET",   {0.72f, 0.24f, 1.00f}},
    {"SILVER",         {0.74f, 0.78f, 0.84f}},
    {"SOLAR ORANGE",   {1.00f, 0.52f, 0.10f}},
    {"NEON PINK",      {1.00f, 0.26f, 0.72f}},
    {"MINT",           {0.34f, 0.98f, 0.72f}},
    {"ELECTRIC BLUE",  {0.20f, 0.58f, 1.00f}}
}};

[[nodiscard]] inline const char* BodyName(CarBodyId id) noexcept {
    switch (id) {
    case CarBodyId::Octane:    return "OCTANE";
    case CarBodyId::Fennec:    return "FENNEC";
    case CarBodyId::TakumiRXT: return "TAKUMI RX-T";
    case CarBodyId::Dominus:   return "DOMINUS";
    case CarBodyId::Breakout:  return "BREAKOUT";
    case CarBodyId::Plank:     return "PLANK";
    }
    return "OCTANE";
}

[[nodiscard]] inline const char* BodySlug(CarBodyId id) noexcept {
    switch (id) {
    case CarBodyId::Octane:    return "octane";
    case CarBodyId::Fennec:    return "fennec";
    case CarBodyId::TakumiRXT: return "takumi_rxt";
    case CarBodyId::Dominus:   return "dominus";
    case CarBodyId::Breakout:  return "breakout";
    case CarBodyId::Plank:     return "plank";
    }
    return "octane";
}

[[nodiscard]] inline const char* FinishName(PaintFinish f) noexcept {
    switch (f) {
    case PaintFinish::Glossy:      return "GLOSSY";
    case PaintFinish::Matte:       return "MATTE";
    case PaintFinish::Metallic:    return "METALLIC";
    case PaintFinish::Anodized:    return "ANODIZED";
    case PaintFinish::Pearlescent: return "PEARLESCENT";
    }
    return "GLOSSY";
}

[[nodiscard]] inline const char* WheelName(WheelStyle w) noexcept {
    switch (w) {
    case WheelStyle::Classic:     return "CLASSIC";
    case WheelStyle::Sport5Spoke: return "SPORT 5-SPOKE";
    case WheelStyle::NeonRing:    return "NEON RING";
    case WheelStyle::GoldAlloy:   return "GOLD ALLOY";
    case WheelStyle::CyberBlade:  return "CYBER BLADE";
    case WheelStyle::CrimsonRim:  return "CRIMSON RIM";
    }
    return "CLASSIC";
}

[[nodiscard]] inline const char* BoostName(BoostStyle b) noexcept {
    switch (b) {
    case BoostStyle::Standard:   return "STANDARD";
    case BoostStyle::PlasmaBlue: return "PLASMA BLUE";
    case BoostStyle::Emerald:    return "EMERALD";
    case BoostStyle::Inferno:    return "INFERNO";
    case BoostStyle::Rainbow:    return "RAINBOW";
    case BoostStyle::Frost:      return "FROST";
    case BoostStyle::DarkMatter: return "DARK MATTER";
    }
    return "STANDARD";
}

[[nodiscard]] inline const char* TrailName(TrailStyle t) noexcept {
    switch (t) {
    case TrailStyle::Classic:    return "CLASSIC";
    case TrailStyle::NeonCyan:   return "NEON CYAN";
    case TrailStyle::SolarGold:  return "SOLAR GOLD";
    case TrailStyle::Crimson:    return "CRIMSON";
    case TrailStyle::Rainbow:    return "RAINBOW";
    case TrailStyle::VoidPurple: return "VOID PURPLE";
    }
    return "CLASSIC";
}

[[nodiscard]] inline const char* ArenaThemeName(ArenaTheme t) noexcept {
    switch (t) {
    case ArenaTheme::FuturaGarden:   return "FUTURA GARDEN";
    case ArenaTheme::DFHStadium:     return "DFH STADIUM";
    case ArenaTheme::NeoTokyo:       return "NEO TOKYO";
    case ArenaTheme::UtopiaColiseum: return "UTOPIA COLISEUM";
    }
    return "FUTURA GARDEN";
}

struct ArenaPalette {
    Vec3 sky_color{};
    Vec3 light_dir{};
    Vec3 light_color{};
    Vec3 ambient_low{};
    Vec3 ambient_high{};
    Vec3 floor_tint{};
    Vec3 wall_tint{};
    Vec3 wall_emissive{};
    Vec3 ceiling_color{};
    Vec3 ceiling_emissive{};
    Vec3 ui_accent{};
};

[[nodiscard]] inline ArenaPalette GetArenaPalette(ArenaTheme t) noexcept {
    ArenaPalette p{};
    switch (t) {
    case ArenaTheme::FuturaGarden:
        p.sky_color        = {0.46f, 0.75f, 0.92f};
        p.light_dir        = {0.35f, 0.25f, 0.90f};
        p.light_color      = {1.00f, 0.98f, 0.92f};
        p.light_color      *= 0.72f;
        p.ambient_low      = {0.24f, 0.30f, 0.25f};
        p.ambient_high     = {0.56f, 0.64f, 0.70f};
        p.floor_tint       = {1.00f, 1.00f, 1.00f};
        p.wall_tint        = {1.00f, 1.00f, 1.00f};
        p.wall_emissive    = {0.00f, 0.00f, 0.00f};
        p.ceiling_color    = {0.95f, 0.96f, 0.94f};
        p.ceiling_emissive = {0.16f, 0.20f, 0.18f};
        p.ui_accent        = {0.94f, 0.82f, 0.38f};
        break;
    case ArenaTheme::DFHStadium:
        p.sky_color        = {0.04f, 0.07f, 0.14f};
        p.light_dir        = {0.00f, 0.12f, 0.99f};
        p.light_color      = {0.90f, 0.95f, 1.00f};
        p.light_color      *= 0.92f;
        p.ambient_low      = {0.12f, 0.20f, 0.15f};
        p.ambient_high     = {0.26f, 0.34f, 0.48f};
        p.floor_tint       = {0.76f, 0.88f, 0.80f};
        p.wall_tint        = {0.68f, 0.74f, 0.84f};
        p.wall_emissive    = {0.01f, 0.02f, 0.04f};
        p.ceiling_color    = {0.75f, 0.84f, 1.00f};
        p.ceiling_emissive = {0.14f, 0.22f, 0.34f};
        p.ui_accent        = {0.36f, 0.78f, 1.00f};
        break;
    case ArenaTheme::NeoTokyo:
        p.sky_color        = {0.04f, 0.02f, 0.10f};
        p.light_dir        = {-0.35f, 0.30f, 0.89f};
        p.light_color      = {0.92f, 0.72f, 1.00f};
        p.light_color      *= 0.84f;
        p.ambient_low      = {0.14f, 0.08f, 0.24f};
        p.ambient_high     = {0.20f, 0.32f, 0.48f};
        p.floor_tint       = {0.38f, 0.44f, 0.68f};
        p.wall_tint        = {0.48f, 0.40f, 0.76f};
        p.wall_emissive    = {0.07f, 0.02f, 0.12f};
        p.ceiling_color    = {0.16f, 0.96f, 1.00f};
        p.ceiling_emissive = {0.10f, 0.36f, 0.42f};
        p.ui_accent        = {1.00f, 0.24f, 0.74f};
        break;
    case ArenaTheme::UtopiaColiseum:
        p.sky_color        = {0.88f, 0.52f, 0.28f};
        p.light_dir        = {0.72f, -0.35f, 0.60f};
        p.light_color      = {1.00f, 0.80f, 0.48f};
        p.light_color      *= 0.88f;
        p.ambient_low      = {0.32f, 0.24f, 0.14f};
        p.ambient_high     = {0.78f, 0.54f, 0.36f};
        p.floor_tint       = {1.00f, 0.90f, 0.68f};
        p.wall_tint        = {1.00f, 0.86f, 0.68f};
        p.wall_emissive    = {0.04f, 0.02f, 0.00f};
        p.ceiling_color    = {1.00f, 0.84f, 0.56f};
        p.ceiling_emissive = {0.22f, 0.15f, 0.06f};
        p.ui_accent        = {1.00f, 0.74f, 0.22f};
        break;
    }
    return p;
}

[[nodiscard]] inline const char* TopperName(TopperStyle t) noexcept {
    switch (t) {
    case TopperStyle::None:       return "NONE";
    case TopperStyle::Halo:       return "HALO";
    case TopperStyle::Crown:      return "ROYAL CROWN";
    case TopperStyle::DevilHorns: return "DEVIL HORNS";
    case TopperStyle::TopHat:     return "TOP HAT";
    case TopperStyle::Mohawk:     return "MOHAWK";
    }
    return "NONE";
}

[[nodiscard]] inline const char* GoalExplosionName(GoalExplosionStyle g) noexcept {
    switch (g) {
    case GoalExplosionStyle::Classic:   return "CLASSIC";
    case GoalExplosionStyle::Supernova: return "SUPERNOVA";
    case GoalExplosionStyle::Inferno:   return "INFERNO";
    case GoalExplosionStyle::Frostbite: return "FROSTBITE";
    case GoalExplosionStyle::Rainbow:   return "RAINBOW";
    case GoalExplosionStyle::Shockwave: return "SHOCKWAVE";
    }
    return "CLASSIC";
}

[[nodiscard]] inline Vec3 PrimaryColor(const CarLoadout& loadout, Team team) noexcept {
    if (team == Team::Blue) {
        return kBluePalette[loadout.blue_primary_idx % NUM_BLUE_COLORS].rgb;
    }
    return kOrangePalette[loadout.orange_primary_idx % NUM_ORANGE_COLORS].rgb;
}

[[nodiscard]] inline const char* PrimaryColorName(const CarLoadout& loadout, Team team) noexcept {
    if (team == Team::Blue) {
        return kBluePalette[loadout.blue_primary_idx % NUM_BLUE_COLORS].name;
    }
    return kOrangePalette[loadout.orange_primary_idx % NUM_ORANGE_COLORS].name;
}

[[nodiscard]] inline Vec3 AccentColor(const CarLoadout& loadout) noexcept {
    return kAccentPalette[loadout.accent_idx % NUM_ACCENT_COLORS].rgb;
}

[[nodiscard]] inline const char* AccentColorName(const CarLoadout& loadout) noexcept {
    return kAccentPalette[loadout.accent_idx % NUM_ACCENT_COLORS].name;
}

// Returns Vec3{specular_strength, shininess, rim_strength} for world shader
[[nodiscard]] inline Vec3 FinishShaderParams(PaintFinish f) noexcept {
    switch (f) {
    case PaintFinish::Glossy:      return {0.42f, 36.0f, 0.24f};
    case PaintFinish::Matte:       return {0.06f,  8.0f, 0.10f};
    case PaintFinish::Metallic:    return {0.72f, 22.0f, 0.34f};
    case PaintFinish::Anodized:    return {0.95f, 64.0f, 0.42f};
    case PaintFinish::Pearlescent: return {0.55f, 30.0f, 0.55f};
    }
    return {0.42f, 36.0f, 0.24f};
}

} // namespace rl::cosmetics
