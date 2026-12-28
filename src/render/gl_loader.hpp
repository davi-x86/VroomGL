#pragma once

// Strictly include ONLY SDL2 and GL/glcorearb.h (never SDL_opengl.h, GL/gl.h, or GL/glext.h).
#include <SDL2/SDL.h>
#include <GL/glcorearb.h>

namespace rl::gl {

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

} // namespace rl::gl
