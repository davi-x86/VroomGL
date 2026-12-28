#include "render/gl_loader.hpp"

#if !defined(__ANDROID__)

#include <cstdio>

namespace rl::gl {

namespace {
bool g_loaded = false;

template <typename FnPtr>
bool LoadProc(FnPtr& fn, const char* name) noexcept {
    void* sym = SDL_GL_GetProcAddress(name);
    fn = reinterpret_cast<FnPtr>(sym);
    if (!fn) {
        std::fprintf(stderr, "[rl::gl] Failed to load OpenGL function: %s\n", name);
        return false;
    }
    return true;
}
} // namespace

// State / Clear / Draw
PFNGLGETERRORPROC GetError = nullptr;
PFNGLGETSTRINGPROC GetString = nullptr;
PFNGLGETINTEGERVPROC GetIntegerv = nullptr;
PFNGLENABLEPROC Enable = nullptr;
PFNGLDISABLEPROC Disable = nullptr;
PFNGLBLENDFUNCPROC BlendFunc = nullptr;
PFNGLBLENDEQUATIONPROC BlendEquation = nullptr;
PFNGLDEPTHFUNCPROC DepthFunc = nullptr;
PFNGLDEPTHMASKPROC DepthMask = nullptr;
PFNGLCULLFACEPROC CullFace = nullptr;
PFNGLFRONTFACEPROC FrontFace = nullptr;
PFNGLPOLYGONMODEPROC PolygonMode = nullptr;
PFNGLLINEWIDTHPROC LineWidth = nullptr;
PFNGLVIEWPORTPROC Viewport = nullptr;
PFNGLSCISSORPROC Scissor = nullptr;
PFNGLCLEARCOLORPROC ClearColor = nullptr;
PFNGLCLEARDEPTHPROC ClearDepth = nullptr;
PFNGLCLEARPROC Clear = nullptr;
PFNGLDRAWARRAYSPROC DrawArrays = nullptr;
PFNGLDRAWELEMENTSPROC DrawElements = nullptr;
PFNGLDRAWARRAYSINSTANCEDPROC DrawArraysInstanced = nullptr;
PFNGLDRAWELEMENTSINSTANCEDPROC DrawElementsInstanced = nullptr;

// Buffers & Vertex Arrays
PFNGLGENBUFFERSPROC GenBuffers = nullptr;
PFNGLDELETEBUFFERSPROC DeleteBuffers = nullptr;
PFNGLBINDBUFFERPROC BindBuffer = nullptr;
PFNGLBUFFERDATAPROC BufferData = nullptr;
PFNGLBUFFERSUBDATAPROC BufferSubData = nullptr;
PFNGLGENVERTEXARRAYSPROC GenVertexArrays = nullptr;
PFNGLDELETEVERTEXARRAYSPROC DeleteVertexArrays = nullptr;
PFNGLBINDVERTEXARRAYPROC BindVertexArray = nullptr;
PFNGLENABLEVERTEXATTRIBARRAYPROC EnableVertexAttribArray = nullptr;
PFNGLDISABLEVERTEXATTRIBARRAYPROC DisableVertexAttribArray = nullptr;
PFNGLVERTEXATTRIBPOINTERPROC VertexAttribPointer = nullptr;
PFNGLVERTEXATTRIBDIVISORPROC VertexAttribDivisor = nullptr;

// Shaders & Programs
PFNGLCREATESHADERPROC CreateShader = nullptr;
PFNGLDELETESHADERPROC DeleteShader = nullptr;
PFNGLSHADERSOURCEPROC ShaderSource = nullptr;
PFNGLCOMPILESHADERPROC CompileShader = nullptr;
PFNGLGETSHADERIVPROC GetShaderiv = nullptr;
PFNGLGETSHADERINFOLOGPROC GetShaderInfoLog = nullptr;
PFNGLCREATEPROGRAMPROC CreateProgram = nullptr;
PFNGLDELETEPROGRAMPROC DeleteProgram = nullptr;
PFNGLATTACHSHADERPROC AttachShader = nullptr;
PFNGLLINKPROGRAMPROC LinkProgram = nullptr;
PFNGLUSEPROGRAMPROC UseProgram = nullptr;
PFNGLGETPROGRAMIVPROC GetProgramiv = nullptr;
PFNGLGETPROGRAMINFOLOGPROC GetProgramInfoLog = nullptr;
PFNGLGETUNIFORMLOCATIONPROC GetUniformLocation = nullptr;
PFNGLUNIFORM1IPROC Uniform1i = nullptr;
PFNGLUNIFORM1FPROC Uniform1f = nullptr;
PFNGLUNIFORM2FPROC Uniform2f = nullptr;
PFNGLUNIFORM3FPROC Uniform3f = nullptr;
PFNGLUNIFORM4FPROC Uniform4f = nullptr;
PFNGLUNIFORMMATRIX3FVPROC UniformMatrix3fv = nullptr;
PFNGLUNIFORMMATRIX4FVPROC UniformMatrix4fv = nullptr;

// Textures & Pixel Readback
PFNGLGENTEXTURESPROC GenTextures = nullptr;
PFNGLDELETETEXTURESPROC DeleteTextures = nullptr;
PFNGLBINDTEXTUREPROC BindTexture = nullptr;
PFNGLACTIVETEXTUREPROC ActiveTexture = nullptr;
PFNGLTEXIMAGE2DPROC TexImage2D = nullptr;
PFNGLTEXSUBIMAGE2DPROC TexSubImage2D = nullptr;
PFNGLTEXPARAMETERIPROC TexParameteri = nullptr;
PFNGLPIXELSTOREIPROC PixelStorei = nullptr;
PFNGLGENERATEMIPMAPPROC GenerateMipmap = nullptr;
PFNGLREADPIXELSPROC ReadPixels = nullptr;

// Framebuffers & Renderbuffers
PFNGLGENFRAMEBUFFERSPROC GenFramebuffers = nullptr;
PFNGLDELETEFRAMEBUFFERSPROC DeleteFramebuffers = nullptr;
PFNGLBINDFRAMEBUFFERPROC BindFramebuffer = nullptr;
PFNGLFRAMEBUFFERTEXTURE2DPROC FramebufferTexture2D = nullptr;
PFNGLGENRENDERBUFFERSPROC GenRenderbuffers = nullptr;
PFNGLDELETERENDERBUFFERSPROC DeleteRenderbuffers = nullptr;
PFNGLBINDRENDERBUFFERPROC BindRenderbuffer = nullptr;
PFNGLRENDERBUFFERSTORAGEPROC RenderbufferStorage = nullptr;
PFNGLFRAMEBUFFERRENDERBUFFERPROC FramebufferRenderbuffer = nullptr;
PFNGLCHECKFRAMEBUFFERSTATUSPROC CheckFramebufferStatus = nullptr;
PFNGLBLITFRAMEBUFFERPROC BlitFramebuffer = nullptr;
PFNGLDRAWBUFFERSPROC DrawBuffers = nullptr;

bool LoadFunctions() noexcept {
    bool ok = true;

    ok &= LoadProc(GetError, "glGetError");
    ok &= LoadProc(GetString, "glGetString");
    ok &= LoadProc(GetIntegerv, "glGetIntegerv");
    ok &= LoadProc(Enable, "glEnable");
    ok &= LoadProc(Disable, "glDisable");
    ok &= LoadProc(BlendFunc, "glBlendFunc");
    ok &= LoadProc(BlendEquation, "glBlendEquation");
    ok &= LoadProc(DepthFunc, "glDepthFunc");
    ok &= LoadProc(DepthMask, "glDepthMask");
    ok &= LoadProc(CullFace, "glCullFace");
    ok &= LoadProc(FrontFace, "glFrontFace");
    ok &= LoadProc(PolygonMode, "glPolygonMode");
    ok &= LoadProc(LineWidth, "glLineWidth");
    ok &= LoadProc(Viewport, "glViewport");
    ok &= LoadProc(Scissor, "glScissor");
    ok &= LoadProc(ClearColor, "glClearColor");
    ok &= LoadProc(ClearDepth, "glClearDepth");
    ok &= LoadProc(Clear, "glClear");
    ok &= LoadProc(DrawArrays, "glDrawArrays");
    ok &= LoadProc(DrawElements, "glDrawElements");
    ok &= LoadProc(DrawArraysInstanced, "glDrawArraysInstanced");
    ok &= LoadProc(DrawElementsInstanced, "glDrawElementsInstanced");

    ok &= LoadProc(GenBuffers, "glGenBuffers");
    ok &= LoadProc(DeleteBuffers, "glDeleteBuffers");
    ok &= LoadProc(BindBuffer, "glBindBuffer");
    ok &= LoadProc(BufferData, "glBufferData");
    ok &= LoadProc(BufferSubData, "glBufferSubData");
    ok &= LoadProc(GenVertexArrays, "glGenVertexArrays");
    ok &= LoadProc(DeleteVertexArrays, "glDeleteVertexArrays");
    ok &= LoadProc(BindVertexArray, "glBindVertexArray");
    ok &= LoadProc(EnableVertexAttribArray, "glEnableVertexAttribArray");
    ok &= LoadProc(DisableVertexAttribArray, "glDisableVertexAttribArray");
    ok &= LoadProc(VertexAttribPointer, "glVertexAttribPointer");
    ok &= LoadProc(VertexAttribDivisor, "glVertexAttribDivisor");

    ok &= LoadProc(CreateShader, "glCreateShader");
    ok &= LoadProc(DeleteShader, "glDeleteShader");
    ok &= LoadProc(ShaderSource, "glShaderSource");
    ok &= LoadProc(CompileShader, "glCompileShader");
    ok &= LoadProc(GetShaderiv, "glGetShaderiv");
    ok &= LoadProc(GetShaderInfoLog, "glGetShaderInfoLog");
    ok &= LoadProc(CreateProgram, "glCreateProgram");
    ok &= LoadProc(DeleteProgram, "glDeleteProgram");
    ok &= LoadProc(AttachShader, "glAttachShader");
    ok &= LoadProc(LinkProgram, "glLinkProgram");
    ok &= LoadProc(UseProgram, "glUseProgram");
    ok &= LoadProc(GetProgramiv, "glGetProgramiv");
    ok &= LoadProc(GetProgramInfoLog, "glGetProgramInfoLog");
    ok &= LoadProc(GetUniformLocation, "glGetUniformLocation");
    ok &= LoadProc(Uniform1i, "glUniform1i");
    ok &= LoadProc(Uniform1f, "glUniform1f");
    ok &= LoadProc(Uniform2f, "glUniform2f");
    ok &= LoadProc(Uniform3f, "glUniform3f");
    ok &= LoadProc(Uniform4f, "glUniform4f");
    ok &= LoadProc(UniformMatrix3fv, "glUniformMatrix3fv");
    ok &= LoadProc(UniformMatrix4fv, "glUniformMatrix4fv");

    ok &= LoadProc(GenTextures, "glGenTextures");
    ok &= LoadProc(DeleteTextures, "glDeleteTextures");
    ok &= LoadProc(BindTexture, "glBindTexture");
    ok &= LoadProc(ActiveTexture, "glActiveTexture");
    ok &= LoadProc(TexImage2D, "glTexImage2D");
    ok &= LoadProc(TexSubImage2D, "glTexSubImage2D");
    ok &= LoadProc(TexParameteri, "glTexParameteri");
    ok &= LoadProc(PixelStorei, "glPixelStorei");
    ok &= LoadProc(GenerateMipmap, "glGenerateMipmap");
    ok &= LoadProc(ReadPixels, "glReadPixels");

    ok &= LoadProc(GenFramebuffers, "glGenFramebuffers");
    ok &= LoadProc(DeleteFramebuffers, "glDeleteFramebuffers");
    ok &= LoadProc(BindFramebuffer, "glBindFramebuffer");
    ok &= LoadProc(FramebufferTexture2D, "glFramebufferTexture2D");
    ok &= LoadProc(GenRenderbuffers, "glGenRenderbuffers");
    ok &= LoadProc(DeleteRenderbuffers, "glDeleteRenderbuffers");
    ok &= LoadProc(BindRenderbuffer, "glBindRenderbuffer");
    ok &= LoadProc(RenderbufferStorage, "glRenderbufferStorage");
    ok &= LoadProc(FramebufferRenderbuffer, "glFramebufferRenderbuffer");
    ok &= LoadProc(CheckFramebufferStatus, "glCheckFramebufferStatus");
    ok &= LoadProc(BlitFramebuffer, "glBlitFramebuffer");
    ok &= LoadProc(DrawBuffers, "glDrawBuffers");

    g_loaded = ok;
    return ok;
}

bool IsLoaded() noexcept {
    return g_loaded;
}

} // namespace rl::gl

#endif // !__ANDROID__
