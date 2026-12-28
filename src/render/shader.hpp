#pragma once

#include "render/gl_loader.hpp"
#include "math/vec3.hpp"

#include <string>
#include <unordered_map>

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
    GLint GetUniformLoc(const char* name) const;

    GLuint program_ = 0;
    mutable std::unordered_map<std::string, GLint> uniform_cache_;
};

} // namespace rl
