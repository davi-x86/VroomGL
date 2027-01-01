#include "render/shader.hpp"

#include <cstdio>
#include <cstring>

namespace rl {

namespace {
#if defined(__ANDROID__)
std::string AdaptGlslForEs3(GLenum /*stage*/, const char* src) {
    std::string s = src ? src : "";
    // Strict GLSL ES 3.0 (Mali / PowerVR / Xclipse) requires #version 300 es on line 1 with no leading newline.
    const size_t first_non_ws = s.find_first_not_of(" \t\r\n");
    if (first_non_ws != std::string::npos && first_non_ws > 0) {
        s.erase(0, first_non_ws);
    }
    const std::string tag = "#version 330 core";
    const size_t pos = s.find(tag);
    if (pos != std::string::npos) {
        const bool explicit_precision = (s.find("// RL_EXPLICIT_PRECISION", pos + tag.size()) != std::string::npos);
        if (explicit_precision) {
            s.replace(pos, tag.size(), "#version 300 es\n");
        } else {
            // Safe fallback: use highp on ES 3.0 because arena world_pos reaches +-10,000 units,
            // which overflows mediump float (max ~16,384) on Adreno 3xx/Mali and turns geometry black.
            s.replace(pos, tag.size(),
                      "#version 300 es\nprecision highp float;\nprecision highp int;\n");
        }
    }
    return s;
}
#endif

GLuint CompileStage(GLenum stage, const char* src, std::string* out_error) {
    GLuint shader = gl::CreateShader(stage);
    if (!shader) {
        if (out_error) {
            *out_error = "glCreateShader returned 0";
        }
        return 0;
    }
#if defined(__ANDROID__)
    const std::string es_src = AdaptGlslForEs3(stage, src);
    const char* ptr = es_src.c_str();
    gl::ShaderSource(shader, 1, &ptr, nullptr);
#else
    gl::ShaderSource(shader, 1, &src, nullptr);
#endif
    gl::CompileShader(shader);

    GLint status = GL_FALSE;
    gl::GetShaderiv(shader, GL_COMPILE_STATUS, &status);
    if (status != GL_TRUE) {
        GLint log_len = 0;
        gl::GetShaderiv(shader, GL_INFO_LOG_LENGTH, &log_len);
        std::string log(static_cast<size_t>(log_len > 1 ? log_len : 1), '\0');
        if (log_len > 1) {
            gl::GetShaderInfoLog(shader, log_len, nullptr, log.data());
        }
        if (out_error) {
            *out_error = std::string(stage == GL_VERTEX_SHADER ? "Vertex" : "Fragment") +
                         " shader compile failed: " + log;
        }
#if defined(__ANDROID__)
        SDL_Log("[Shader] %s compile failed: %s",
                stage == GL_VERTEX_SHADER ? "Vertex" : "Fragment", log.c_str());
#endif
        gl::DeleteShader(shader);
        return 0;
    }
    return shader;
}
} // namespace

Shader::~Shader() {
    Destroy();
}

Shader::Shader(Shader&& other) noexcept
    : program_(other.program_), uniform_cache_(other.uniform_cache_) {
    other.program_ = 0;
    other.ClearUniformCache();
}

Shader& Shader::operator=(Shader&& other) noexcept {
    if (this != &other) {
        Destroy();
        program_ = other.program_;
        uniform_cache_ = other.uniform_cache_;
        other.program_ = 0;
        other.ClearUniformCache();
    }
    return *this;
}

bool Shader::CompileFromSource(const char* vert_src, const char* frag_src, std::string* out_error) {
    Destroy();
    if (!gl::IsLoaded()) {
        if (out_error) {
            *out_error = "OpenGL functions not loaded";
        }
        return false;
    }

    GLuint vs = CompileStage(GL_VERTEX_SHADER, vert_src, out_error);
    if (!vs) {
        return false;
    }
    GLuint fs = CompileStage(GL_FRAGMENT_SHADER, frag_src, out_error);
    if (!fs) {
        gl::DeleteShader(vs);
        return false;
    }

    GLuint prog = gl::CreateProgram();
    if (!prog) {
        gl::DeleteShader(vs);
        gl::DeleteShader(fs);
        if (out_error) {
            *out_error = "glCreateProgram returned 0";
        }
        return false;
    }

    gl::AttachShader(prog, vs);
    gl::AttachShader(prog, fs);
    gl::LinkProgram(prog);

    gl::DeleteShader(vs);
    gl::DeleteShader(fs);

    GLint linked = GL_FALSE;
    gl::GetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (linked != GL_TRUE) {
        GLint log_len = 0;
        gl::GetProgramiv(prog, GL_INFO_LOG_LENGTH, &log_len);
        std::string log(static_cast<size_t>(log_len > 1 ? log_len : 1), '\0');
        if (log_len > 1) {
            gl::GetProgramInfoLog(prog, log_len, nullptr, log.data());
        }
        if (out_error) {
            *out_error = "Program link failed: " + log;
        }
#if defined(__ANDROID__)
        SDL_Log("[Shader] Program link failed: %s", log.c_str());
#endif
        gl::DeleteProgram(prog);
        return false;
    }

    program_ = prog;
    ClearUniformCache();
    return true;
}

void Shader::Destroy() noexcept {
    if (program_ != 0 && gl::IsLoaded() && gl::DeleteProgram) {
        gl::DeleteProgram(program_);
    }
    program_ = 0;
    ClearUniformCache();
}

void Shader::ClearUniformCache() noexcept {
    uniform_cache_.fill(UniformEntry{});
}

void Shader::Use() const noexcept {
    if (program_ != 0) {
        gl::UseProgram(program_);
    }
}

GLint Shader::GetUniformLoc(const char* name) const noexcept {
    if (program_ == 0 || !name || name[0] == '\0') {
        return -1;
    }

    uint64_t hash = 14695981039346656037ULL;
    size_t len = 0;
    while (name[len] != '\0') {
        hash ^= static_cast<unsigned char>(name[len]);
        hash *= 1099511628211ULL;
        ++len;
    }

    if (len > sizeof(UniformEntry::name)) {
        return gl::GetUniformLocation(program_, name);
    }

    const size_t mask = kUniformCacheCapacity - 1;
    size_t idx = static_cast<size_t>(hash) & mask;
    for (size_t probe = 0; probe < kUniformCacheCapacity; ++probe) {
        UniformEntry& entry = uniform_cache_[idx];
        if (entry.len == 0) {
            const GLint loc = gl::GetUniformLocation(program_, name);
            entry.hash = hash;
            entry.loc = loc;
            entry.len = static_cast<uint8_t>(len);
            std::memcpy(entry.name, name, len);
            return loc;
        }
        if (entry.hash == hash && entry.len == len &&
            std::memcmp(entry.name, name, len) == 0) {
            return entry.loc;
        }
        idx = (idx + 1) & mask;
    }

    return gl::GetUniformLocation(program_, name);
}

void Shader::SetInt(const char* name, int value) const {
    GLint loc = GetUniformLoc(name);
    if (loc >= 0) {
        gl::Uniform1i(loc, value);
    }
}

void Shader::SetFloat(const char* name, float value) const {
    GLint loc = GetUniformLoc(name);
    if (loc >= 0) {
        gl::Uniform1f(loc, value);
    }
}

void Shader::SetVec2(const char* name, float x, float y) const {
    GLint loc = GetUniformLoc(name);
    if (loc >= 0) {
        gl::Uniform2f(loc, x, y);
    }
}

void Shader::SetVec3(const char* name, const Vec3& v) const {
    SetVec3(name, v.x, v.y, v.z);
}

void Shader::SetVec3(const char* name, float x, float y, float z) const {
    GLint loc = GetUniformLoc(name);
    if (loc >= 0) {
        gl::Uniform3f(loc, x, y, z);
    }
}

void Shader::SetVec4(const char* name, float x, float y, float z, float w) const {
    GLint loc = GetUniformLoc(name);
    if (loc >= 0) {
        gl::Uniform4f(loc, x, y, z, w);
    }
}

void Shader::SetMat3(const char* name, const float* col_major_9) const {
    GLint loc = GetUniformLoc(name);
    if (loc >= 0 && col_major_9) {
        gl::UniformMatrix3fv(loc, 1, GL_FALSE, col_major_9);
    }
}

void Shader::SetMat4(const char* name, const float* col_major_16) const {
    GLint loc = GetUniformLoc(name);
    if (loc >= 0 && col_major_16) {
        gl::UniformMatrix4fv(loc, 1, GL_FALSE, col_major_16);
    }
}

} // namespace rl
