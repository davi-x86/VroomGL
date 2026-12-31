#pragma once

#include "core/types.hpp"
#include "math/vec3.hpp"

#include <cstdint>
#include <vector>

namespace rl {

struct MeshVertex {
    Vec3 pos{};
    Vec3 normal{0.0f, 0.0f, 1.0f};
    Vec3 color{1.0f, 1.0f, 1.0f};
    float u = -1.0f; // >= 0.0 means decal-mapped UV; < 0.0 means solid vertex color/paint only
    float v = -1.0f;
};

struct MeshData {
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> indices;
};

namespace mesh_gen {

// Stadium floor + goal floors + crisp ground markings (midfield, center circle, penalty boxes, goal lines)
[[nodiscard]] MeshData GenerateArenaFloor();

// Arena walls, 45-degree corner bevels, goal cages, and goalposts (normals face inward)
[[nodiscard]] MeshData GenerateArenaWalls();

// Arena ceiling grid (line-list pairs for GL_LINES, 2 vertices per segment)
[[nodiscard]] MeshData GenerateArenaCeilingGridLines();

// Per-theme 3D exterior stadium / cityscape / coliseum backdrop (low-poly static VBO)
[[nodiscard]] MeshData GenerateArenaBackdrop(ArenaTheme theme);

// Car chassis meshes (+X forward, +Y left, +Z up) with clean 4-quadrant decal UVs.
// Painted surfaces use white (1,1,1) so u_tint colors the car cleanly; trim/glass use dark shades.
[[nodiscard]] MeshData GenerateOctaneCar();
[[nodiscard]] MeshData GenerateFennecCar();
[[nodiscard]] MeshData GenerateTakumiRXTCar();
[[nodiscard]] MeshData GenerateDominusCar();
[[nodiscard]] MeshData GenerateBreakoutCar();
[[nodiscard]] MeshData GeneratePlankCar();
[[nodiscard]] MeshData GenerateCarBody(CarBodyId body);

// Roof mount point (local car coordinates) for toppers on each body
[[nodiscard]] Vec3 TopperMountPos(CarBodyId body) noexcept;

// Procedural roof toppers centered at local origin (0,0,0) = roof surface
[[nodiscard]] MeshData GenerateTopper(TopperStyle style);

// Low-poly car wheels centered at origin, rotating around Y axis
[[nodiscard]] MeshData GenerateWheel(float radius = 15.5f, float width = 12.0f, int segments = 14);
[[nodiscard]] MeshData GenerateWheelStyled(WheelStyle style, float radius = 15.5f, float width = 12.0f, int segments = 16);

// Subdivided icosphere ball of radius `radius` with contrasting facets to visualize spin
[[nodiscard]] MeshData GenerateBall(float radius, int subdivisions = 2);

// Classic colorful 6-panel Beach Ball with polar end-caps for Beach Ball mode
[[nodiscard]] MeshData GenerateBeachBall(float radius, int stacks = 18, int slices = 24);

// Unit sphere (radius = 1.0) for boost orbs, particles/indicators
[[nodiscard]] MeshData GenerateUnitSphere(int subdivisions = 1);

// Flat annular ring in XY plane (inner_r..outer_r), normal +Z
[[nodiscard]] MeshData GenerateFlatRing(float inner_r, float outer_r, int segments = 32);

// Boost pad base pedestal (normalized XY radius = 1.0, height in Z)
[[nodiscard]] MeshData GenerateBoostPadBase(int segments = 20);

// Rumble spikes cluster around car roof/front
[[nodiscard]] MeshData GenerateRumbleSpikes();

// Rumble 3D power-up tools & VFX meshes (+X forward)
[[nodiscard]] MeshData GenerateRumbleBoxingGlove();
[[nodiscard]] MeshData GenerateRumbleBoot();
[[nodiscard]] MeshData GenerateRumblePlunger();
[[nodiscard]] MeshData GenerateRumbleGrappleHook();
[[nodiscard]] MeshData GenerateRumbleMagnet();
[[nodiscard]] MeshData GenerateRumbleIceCage();
[[nodiscard]] MeshData GenerateRumbleCable(int segments = 10);

// Unit cube [-0.5, 0.5]^3
[[nodiscard]] MeshData GenerateUnitCube();

// Unit cube wireframe [-0.5, 0.5]^3 (12 edges as GL_LINES pairs)
[[nodiscard]] MeshData GenerateUnitCubeWireframe();

} // namespace mesh_gen

} // namespace rl
