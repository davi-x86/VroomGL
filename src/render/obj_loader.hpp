#pragma once

#include "render/mesh_gen.hpp"

#include <string>

namespace rl::obj_loader {

// Loads a Wavefront .obj (and optional companion .mtl) into MeshData.
// - Supports v, vt, vn, mtllib, usemtl, and triangulates quads/n-gons.
// - Converts standard OBJ/Blender bottom-up V (vt.y) to top-down decal V (1 - vt.y).
// - Preserves decal UVs on painted materials (Kd ~= white or named paint/wing);
//   non-painted materials (glass, trim, lights, exhaust) receive u=-1, v=-1.
// - Deduplicates identical (pos, uv, normal, material) vertices for GPU cache efficiency.
[[nodiscard]] bool LoadCarObj(const std::string& obj_path, MeshData& out_mesh);

// Resolves `assets/models/<slug>.obj` from current directory or parent directory.
// Returns empty string if not found.
[[nodiscard]] std::string FindCarModelPath(const char* body_slug);

} // namespace rl::obj_loader
