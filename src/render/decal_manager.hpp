#pragma once

#include "core/cosmetics.hpp"
#include "core/types.hpp"
#include "render/gl_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace rl {

struct DecalEntry {
    std::string display_name;
    std::string filename; // Empty for built-in decals, filename in decals/custom/ for custom
    GLuint tex_id = 0;
    bool tint_with_accent = false; // True for monochrome built-ins (Stripes/Flames/etc.)
    bool is_custom = false;
};

class DecalManager {
public:
    static constexpr int TEX_SIZE = 512;

    DecalManager() noexcept = default;
    ~DecalManager();

    DecalManager(const DecalManager&) = delete;
    DecalManager& operator=(const DecalManager&) = delete;

    // Initializes built-in procedural decals, exports UV templates if missing,
    // and scans decals/custom/ for user PNG/BMP/TGA decals.
    bool InitializeGL(const std::string& decals_root = "decals");
    void ShutdownGL() noexcept;

    // Rescans decals/custom/ and hot-reloads GPU textures while the app is running.
    int ReloadCustomDecals();

    // Writes 512x512 RGBA UV template PNGs for all 6 car bodies into decals/templates/,
    // starter takumi_bugdroid.png into decals/custom/ (if absent), and README_DECALS.txt.
    // Can be called headless (without GL context) as well as from the Garage UI!
    static int ExportAllTemplates(const std::string& decals_root = "decals");

    // Pure CPU image loader (PNG via libpng + 24/32-bit uncompressed BMP & TGA).
    static bool LoadImageRGBA(const std::string& path,
                              std::vector<uint8_t>& out_rgba,
                              int& out_w,
                              int& out_h);

    // Pure CPU PNG/BMP writer (writes PNG when RL_HAS_LIBPNG=1, else 32-bit BMP).
    static bool SaveImageRGBA(const std::string& path,
                              const uint8_t* rgba,
                              int w,
                              int h);

    // Builds procedural 512x512 RGBA image for built-in decal index 1..5 (used for GL & starter PNG).
    static void BuildBuiltinDecalRGBA(int builtin_index, std::vector<uint8_t>& out_rgba);

    [[nodiscard]] int Count() const noexcept { return static_cast<int>(entries_.size()); }
    [[nodiscard]] const DecalEntry& Get(int index) const noexcept;
    [[nodiscard]] int FindByFilename(const char* filename) const noexcept;
    [[nodiscard]] int CustomCount() const noexcept;
    [[nodiscard]] const std::string& DecalsRoot() const noexcept { return decals_root_; }

private:
    GLuint UploadRGBA(const uint8_t* rgba, int w, int h) noexcept;
    void DestroyCustomTextures() noexcept;

    std::string decals_root_ = "decals";
    std::vector<DecalEntry> entries_;
    DecalEntry empty_entry_{"NONE", "", 0, false, false};
};

} // namespace rl
