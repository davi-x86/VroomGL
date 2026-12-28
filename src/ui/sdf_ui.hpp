#pragma once

#include "render/gl_loader.hpp"
#include "render/shader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace rl {

class BitmapFont;

struct SdfColor {
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    float a = 1.0f;
};

class SdfUiRenderer {
public:
    static constexpr size_t MAX_PRIMITIVES = 512;

    enum class ShapeKind : uint8_t {
        RoundedBox = 0,
        ChamferBox = 1,
        Arc = 2
    };

    SdfUiRenderer() noexcept = default;
    ~SdfUiRenderer();

    SdfUiRenderer(const SdfUiRenderer&) = delete;
    SdfUiRenderer& operator=(const SdfUiRenderer&) = delete;

    bool InitializeGL();
    void ShutdownGL() noexcept;

    [[nodiscard]] bool IsReady() const noexcept { return ready_; }
    [[nodiscard]] size_t QueuedCount() const noexcept { return count_; }

    void BeginFrame(int win_w, int win_h) noexcept;
    void SetScreenSize(int win_w, int win_h) noexcept {
        win_w_ = (win_w > 0) ? win_w : 1;
        win_h_ = (win_h > 0) ? win_h : 1;
    }
    void Flush(BitmapFont* flush_font = nullptr);
    void EndFrame(BitmapFont* flush_font = nullptr);

    void DrawRoundedBox(float x, float y, float w, float h,
                        float radius, float skew_x,
                        SdfColor col_top, SdfColor col_bot,
                        SdfColor border_col, float border_w = 1.5f,
                        float glow_w = 0.0f) noexcept;

    void DrawChamferBox(float x, float y, float w, float h,
                        float chamfer, float skew_x,
                        SdfColor col_top, SdfColor col_bot,
                        SdfColor border_col, float border_w = 1.5f,
                        float glow_w = 0.0f) noexcept;

    // Angles in radians in screen coordinates: 0 = +X (right), +pi/2 = +Y (down), -pi/2 = -Y (up)
    void DrawArc(float cx, float cy, float radius, float thickness,
                 float start_angle_rad, float sweep_rad,
                 SdfColor col_top, SdfColor col_bot,
                 SdfColor glow_col, float border_w = 0.0f,
                 float glow_w = 0.0f) noexcept;

private:
    struct SdfInstance {
        float rect[4];       // cx, cy, hw, hh
        float pad_skew[4];   // pad_x, pad_y, skew_x, corner_r
        float style[4];      // kind, border_w, glow_w, reserved
        float arc[4];        // center_angle, half_aperture, radius, half_thickness
        float col_top[4];    // r, g, b, a
        float col_bot[4];    // r, g, b, a
        float col_border[4]; // r, g, b, a
    };

    void PushInstance(const SdfInstance& inst) noexcept;

    GLuint vao_ = 0;
    GLuint quad_vbo_ = 0;
    GLuint instance_vbo_ = 0;
    Shader shader_;
    Shader flat_shader_;
    bool ready_ = false;
    int win_w_ = 1280;
    int win_h_ = 720;
    size_t count_ = 0;
    std::array<SdfInstance, MAX_PRIMITIVES> instances_{};
};

} // namespace rl
