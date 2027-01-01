#pragma once

#include "render/gl_loader.hpp"
#include "math/vec3.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace rl {

class Shader {
public:
    Shader() noexcept = default;
    ~Shader();

    Shader(const Shader&) = delete;
    Shader& operator=(const Shader&) = delete;

    Shader(Shader&& other) noexcept;
    Shader& operator=(Shader&& other) noexcept;

    bool CompileFromSource(const char* vert_src, const char* frag_src, std::string* out_error = nullptr);
    void Destroy() noexcept;

    void Use() const noexcept;
    [[nodiscard]] GLuint ProgramId() const noexcept { return program_; }
    [[nodiscard]] bool IsValid() const noexcept { return program_ != 0; }

    void SetInt(const char* name, int value) const;
    void SetFloat(const char* name, float value) const;
    void SetVec2(const char* name, float x, float y) const;
    void SetVec3(const char* name, const Vec3& v) const;
    void SetVec3(const char* name, float x, float y, float z) const;
    void SetVec4(const char* name, float x, float y, float z, float w) const;
    void SetMat3(const char* name, const float* col_major_9) const;
    void SetMat4(const char* name, const float* col_major_16) const;

private:
    static constexpr size_t kUniformCacheCapacity = 64;
    struct UniformEntry {
        uint64_t hash = 0;
        GLint loc = -1;
        uint8_t len = 0;
        char name[32]{};
    };

    GLint GetUniformLoc(const char* name) const noexcept;
    void ClearUniformCache() noexcept;

    GLuint program_ = 0;
    mutable std::array<UniformEntry, kUniformCacheCapacity> uniform_cache_{};
};

} // namespace rl
