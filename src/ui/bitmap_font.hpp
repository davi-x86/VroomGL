#pragma once

#include "render/gl_loader.hpp"
#include "render/shader.hpp"

#include <array>
#include <cstdint>
#include <string_view>

namespace rl {

class BitmapFont {
public:
    // Legacy procedural 8x8 fallback atlas dimensions (preserved for headless tests & fallback)
    static constexpr int ATLAS_W = 128; // 16 glyphs across * 8 px
    static constexpr int ATLAS_H = 64;  // 8 rows * 8 px (128 cells)

    // High-resolution anti-aliased TrueType atlas dimensions
    static constexpr int TTF_ATLAS_W = 1024;
    static constexpr int TTF_ATLAS_H = 1024;
    static constexpr size_t MAX_VERTS = 16384;

    BitmapFont() noexcept = default;
    ~BitmapFont();

    BitmapFont(const BitmapFont&) = delete;
    BitmapFont& operator=(const BitmapFont&) = delete;

    bool InitializeGL();
    void ShutdownGL() noexcept;

    [[nodiscard]] bool IsTrueTypeActive() const noexcept { return using_ttf_; }
    [[nodiscard]] int WinW() const noexcept { return win_w_; }
    [[nodiscard]] int WinH() const noexcept { return win_h_; }

    void BeginFrame(int win_w, int win_h) noexcept;
    void Flush();
    void EndFrame();

    void DrawRect(float x, float y, float w, float h,
                  float r, float g, float b, float a = 1.0f) noexcept;
    void DrawTriangle(float x0, float y0, float x1, float y1, float x2, float y2,
                      float r, float g, float b, float a = 1.0f) noexcept;
    void DrawRectOutline(float x, float y, float w, float h, float thickness,
                         float r, float g, float b, float a = 1.0f) noexcept;
    void DrawText(float x, float y, float scale, std::string_view text,
                  float r, float g, float b, float a = 1.0f) noexcept;
    void DrawTextCentered(float cx, float y, float scale, std::string_view text,
                          float r, float g, float b, float a = 1.0f) noexcept;

    [[nodiscard]] static float MeasureWidth(std::string_view text, float scale) noexcept;

    // Pure CPU atlas generators (usable in tests without GL)
    static void BuildAtlasRGBA(std::array<uint8_t, ATLAS_W * ATLAS_H * 4>& out_rgba) noexcept;
    static bool LoadTrueTypeAtlasCPU(const char* explicit_path = nullptr);

private:
    struct UiVertex {
        float x, y;
        float u, v;
        float r, g, b, a;
    };

    void PushQuad(float x0, float y0, float x1, float y1,
                  float u0, float v0, float u1, float v1,
                  float r, float g, float b, float a) noexcept;

    GLuint vao_ = 0;
    GLuint vbo_ = 0;
    GLuint tex_ = 0;
    Shader shader_;
    bool using_ttf_ = false;
    float solid_u_ = 124.0f / static_cast<float>(ATLAS_W);
    float solid_v_ = 60.0f / static_cast<float>(ATLAS_H);

    int win_w_ = 1280;
    int win_h_ = 720;
    size_t vert_count_ = 0;
    std::array<UiVertex, MAX_VERTS> verts_{};
};

} // namespace rl
