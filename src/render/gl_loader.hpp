#pragma once

// Strictly include ONLY SDL2 and GL/glcorearb.h (or GLES3/gl3.h on Android).
#if defined(__ANDROID__)
#include <SDL.h>
#include <GLES3/gl3.h>
#else
#include <SDL2/SDL.h>
#include <GL/glcorearb.h>
#endif

namespace rl::gl {

#if defined(__ANDROID__)
// OpenGL ES 3.0 types missing from GLES3/gl3.h
using PFNGLPOLYGONMODEPROC = void (*)(GLenum, GLenum);
using PFNGLCLEARDEPTHPROC = void (*)(double);

inline bool LoadFunctions() noexcept { return true; }
inline bool IsLoaded() noexcept { return true; }

// State / Clear / Draw
inline const auto GetError = ::glGetError;
inline const auto GetString = ::glGetString;
inline const auto GetIntegerv = ::glGetIntegerv;
inline const auto Enable = ::glEnable;
inline const auto Disable = ::glDisable;
inline const auto BlendFunc = ::glBlendFunc;
inline const auto BlendEquation = ::glBlendEquation;
inline const auto DepthFunc = ::glDepthFunc;
inline const auto DepthMask = ::glDepthMask;
inline const auto CullFace = ::glCullFace;
inline const auto FrontFace = ::glFrontFace;
inline void PolygonMode(GLenum /*face*/, GLenum /*mode*/) noexcept {}
inline const auto LineWidth = ::glLineWidth;
inline const auto Viewport = ::glViewport;
inline const auto Scissor = ::glScissor;
inline const auto ClearColor = ::glClearColor;
inline void ClearDepth(double d) noexcept { ::glClearDepthf(static_cast<GLfloat>(d)); }
inline const auto Clear = ::glClear;
inline const auto DrawArrays = ::glDrawArrays;
inline const auto DrawElements = ::glDrawElements;
inline const auto DrawArraysInstanced = ::glDrawArraysInstanced;
inline const auto DrawElementsInstanced = ::glDrawElementsInstanced;

// Buffers & Vertex Arrays
inline const auto GenBuffers = ::glGenBuffers;
inline const auto DeleteBuffers = ::glDeleteBuffers;
inline const auto BindBuffer = ::glBindBuffer;
inline const auto BufferData = ::glBufferData;
inline const auto BufferSubData = ::glBufferSubData;
inline const auto GenVertexArrays = ::glGenVertexArrays;
inline const auto DeleteVertexArrays = ::glDeleteVertexArrays;
inline const auto BindVertexArray = ::glBindVertexArray;
inline const auto EnableVertexAttribArray = ::glEnableVertexAttribArray;
inline const auto DisableVertexAttribArray = ::glDisableVertexAttribArray;
inline const auto VertexAttribPointer = ::glVertexAttribPointer;
inline const auto VertexAttribDivisor = ::glVertexAttribDivisor;

// Shaders & Programs
inline const auto CreateShader = ::glCreateShader;
inline const auto DeleteShader = ::glDeleteShader;
inline const auto ShaderSource = ::glShaderSource;
inline const auto CompileShader = ::glCompileShader;
inline const auto GetShaderiv = ::glGetShaderiv;
inline const auto GetShaderInfoLog = ::glGetShaderInfoLog;
inline const auto CreateProgram = ::glCreateProgram;
inline const auto DeleteProgram = ::glDeleteProgram;
inline const auto AttachShader = ::glAttachShader;
inline const auto LinkProgram = ::glLinkProgram;
inline const auto UseProgram = ::glUseProgram;
inline const auto GetProgramiv = ::glGetProgramiv;
inline const auto GetProgramInfoLog = ::glGetProgramInfoLog;
inline const auto GetUniformLocation = ::glGetUniformLocation;
inline const auto Uniform1i = ::glUniform1i;
inline const auto Uniform1f = ::glUniform1f;
inline const auto Uniform2f = ::glUniform2f;
inline const auto Uniform3f = ::glUniform3f;
inline const auto Uniform4f = ::glUniform4f;
inline const auto UniformMatrix3fv = ::glUniformMatrix3fv;
inline const auto UniformMatrix4fv = ::glUniformMatrix4fv;

// Textures & Pixel Readback
inline const auto GenTextures = ::glGenTextures;
inline const auto DeleteTextures = ::glDeleteTextures;
inline const auto BindTexture = ::glBindTexture;
inline const auto ActiveTexture = ::glActiveTexture;
inline const auto TexImage2D = ::glTexImage2D;
inline const auto TexSubImage2D = ::glTexSubImage2D;
inline const auto TexParameteri = ::glTexParameteri;
inline const auto PixelStorei = ::glPixelStorei;
inline const auto GenerateMipmap = ::glGenerateMipmap;
inline const auto ReadPixels = ::glReadPixels;

// Framebuffers & Renderbuffers
inline const auto GenFramebuffers = ::glGenFramebuffers;
inline const auto DeleteFramebuffers = ::glDeleteFramebuffers;
inline const auto BindFramebuffer = ::glBindFramebuffer;
inline const auto FramebufferTexture2D = ::glFramebufferTexture2D;
inline const auto GenRenderbuffers = ::glGenRenderbuffers;
inline const auto DeleteRenderbuffers = ::glDeleteRenderbuffers;
inline const auto BindRenderbuffer = ::glBindRenderbuffer;
inline const auto RenderbufferStorage = ::glRenderbufferStorage;
inline const auto FramebufferRenderbuffer = ::glFramebufferRenderbuffer;
inline const auto CheckFramebufferStatus = ::glCheckFramebufferStatus;
inline const auto BlitFramebuffer = ::glBlitFramebuffer;
inline const auto DrawBuffers = ::glDrawBuffers;
#else
bool LoadFunctions() noexcept;
bool IsLoaded() noexcept;

// State / Clear / Draw
extern PFNGLGETERRORPROC GetError;
extern PFNGLGETSTRINGPROC GetString;
extern PFNGLGETINTEGERVPROC GetIntegerv;
extern PFNGLENABLEPROC Enable;
extern PFNGLDISABLEPROC Disable;
extern PFNGLBLENDFUNCPROC BlendFunc;
extern PFNGLBLENDEQUATIONPROC BlendEquation;
extern PFNGLDEPTHFUNCPROC DepthFunc;
extern PFNGLDEPTHMASKPROC DepthMask;
extern PFNGLCULLFACEPROC CullFace;
extern PFNGLFRONTFACEPROC FrontFace;
extern PFNGLPOLYGONMODEPROC PolygonMode;
extern PFNGLLINEWIDTHPROC LineWidth;
extern PFNGLVIEWPORTPROC Viewport;
extern PFNGLSCISSORPROC Scissor;
extern PFNGLCLEARCOLORPROC ClearColor;
extern PFNGLCLEARDEPTHPROC ClearDepth;
extern PFNGLCLEARPROC Clear;
extern PFNGLDRAWARRAYSPROC DrawArrays;
extern PFNGLDRAWELEMENTSPROC DrawElements;
extern PFNGLDRAWARRAYSINSTANCEDPROC DrawArraysInstanced;
extern PFNGLDRAWELEMENTSINSTANCEDPROC DrawElementsInstanced;

// Buffers & Vertex Arrays
extern PFNGLGENBUFFERSPROC GenBuffers;
extern PFNGLDELETEBUFFERSPROC DeleteBuffers;
extern PFNGLBINDBUFFERPROC BindBuffer;
extern PFNGLBUFFERDATAPROC BufferData;
extern PFNGLBUFFERSUBDATAPROC BufferSubData;
extern PFNGLGENVERTEXARRAYSPROC GenVertexArrays;
extern PFNGLDELETEVERTEXARRAYSPROC DeleteVertexArrays;
extern PFNGLBINDVERTEXARRAYPROC BindVertexArray;
extern PFNGLENABLEVERTEXATTRIBARRAYPROC EnableVertexAttribArray;
extern PFNGLDISABLEVERTEXATTRIBARRAYPROC DisableVertexAttribArray;
extern PFNGLVERTEXATTRIBPOINTERPROC VertexAttribPointer;
extern PFNGLVERTEXATTRIBDIVISORPROC VertexAttribDivisor;

// Shaders & Programs
extern PFNGLCREATESHADERPROC CreateShader;
extern PFNGLDELETESHADERPROC DeleteShader;
extern PFNGLSHADERSOURCEPROC ShaderSource;
extern PFNGLCOMPILESHADERPROC CompileShader;
extern PFNGLGETSHADERIVPROC GetShaderiv;
extern PFNGLGETSHADERINFOLOGPROC GetShaderInfoLog;
extern PFNGLCREATEPROGRAMPROC CreateProgram;
extern PFNGLDELETEPROGRAMPROC DeleteProgram;
extern PFNGLATTACHSHADERPROC AttachShader;
extern PFNGLLINKPROGRAMPROC LinkProgram;
extern PFNGLUSEPROGRAMPROC UseProgram;
extern PFNGLGETPROGRAMIVPROC GetProgramiv;
extern PFNGLGETPROGRAMINFOLOGPROC GetProgramInfoLog;
extern PFNGLGETUNIFORMLOCATIONPROC GetUniformLocation;
extern PFNGLUNIFORM1IPROC Uniform1i;
extern PFNGLUNIFORM1FPROC Uniform1f;
extern PFNGLUNIFORM2FPROC Uniform2f;
extern PFNGLUNIFORM3FPROC Uniform3f;
extern PFNGLUNIFORM4FPROC Uniform4f;
extern PFNGLUNIFORMMATRIX3FVPROC UniformMatrix3fv;
extern PFNGLUNIFORMMATRIX4FVPROC UniformMatrix4fv;

// Textures & Pixel Readback
extern PFNGLGENTEXTURESPROC GenTextures;
extern PFNGLDELETETEXTURESPROC DeleteTextures;
extern PFNGLBINDTEXTUREPROC BindTexture;
extern PFNGLACTIVETEXTUREPROC ActiveTexture;
extern PFNGLTEXIMAGE2DPROC TexImage2D;
extern PFNGLTEXSUBIMAGE2DPROC TexSubImage2D;
extern PFNGLTEXPARAMETERIPROC TexParameteri;
extern PFNGLPIXELSTOREIPROC PixelStorei;
extern PFNGLGENERATEMIPMAPPROC GenerateMipmap;
extern PFNGLREADPIXELSPROC ReadPixels;

// Framebuffers & Renderbuffers
extern PFNGLGENFRAMEBUFFERSPROC GenFramebuffers;
extern PFNGLDELETEFRAMEBUFFERSPROC DeleteFramebuffers;
extern PFNGLBINDFRAMEBUFFERPROC BindFramebuffer;
extern PFNGLFRAMEBUFFERTEXTURE2DPROC FramebufferTexture2D;
extern PFNGLGENRENDERBUFFERSPROC GenRenderbuffers;
extern PFNGLDELETERENDERBUFFERSPROC DeleteRenderbuffers;
extern PFNGLBINDRENDERBUFFERPROC BindRenderbuffer;
extern PFNGLRENDERBUFFERSTORAGEPROC RenderbufferStorage;
extern PFNGLFRAMEBUFFERRENDERBUFFERPROC FramebufferRenderbuffer;
extern PFNGLCHECKFRAMEBUFFERSTATUSPROC CheckFramebufferStatus;
extern PFNGLBLITFRAMEBUFFERPROC BlitFramebuffer;
extern PFNGLDRAWBUFFERSPROC DrawBuffers;
#endif // __ANDROID__

} // namespace rl::gl
