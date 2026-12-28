#pragma once

#include "core/types.hpp"

#include <cstdint>
#include <vector>

namespace rl {

class BitmapFont;

namespace ProceduralArt {

enum class VectorIcon : uint8_t {
    Arrow = 0,
    Boost = 1,
    Sound = 2,
    Controller = 3,
    Trophy = 4,
    Alert = 5
};

void DrawVectorIcon(BitmapFont& font,
                    VectorIcon icon,
                    float cx,
                    float cy,
                    float size,
                    float r,
                    float g,
                    float b,
                    float alpha = 1.0f) noexcept;

void DrawCalloutMedal(BitmapFont& font,
                      PlayCalloutType type,
                      float cx,
                      float cy,
                      float size,
                      float alpha = 1.0f) noexcept;

void DrawTrainingPackIcon(BitmapFont& font,
                          int kind /*0=FreePlay, 1=Striker, 2=Goalie, 3=Aerial*/,
                          float cx,
                          float cy,
                          float size,
                          float alpha = 1.0f) noexcept;

void DrawControllerGlyph(BitmapFont& font,
                         ControllerType type,
                         GamepadGlyph glyph,
                         float cx,
                         float cy,
                         float size,
                         float alpha = 1.0f) noexcept;

void BuildProceduralBadgeRGBA(PlayCalloutType type,
                              int size,
                              std::vector<uint8_t>& out_rgba);

} // namespace ProceduralArt

} // namespace rl
