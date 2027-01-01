#include "render/obj_loader.hpp"

#if defined(__ANDROID__)
#include <SDL.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rl::obj_loader {

namespace fs = std::filesystem;

namespace {

struct MaterialInfo {
    Vec3 kd{1.0f, 1.0f, 1.0f};
    bool decal_mapped = true;
};

std::string ToLower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool IsPaintedMaterial(const std::string& name, const Vec3& kd) noexcept {
    const std::string low = ToLower(name);
    if (low == "paint" || low == "body" || low == "wing" || low == "spoiler" ||
        low.rfind("paint", 0) == 0 || low.rfind("wing", 0) == 0) {
        return true;
    }
    if (low == "trim" || low == "carbon" || low == "glass" || low == "window" ||
        low == "headlight" || low == "taillight" || low == "nozzle" ||
        low == "exhaust" || low == "chrome" || low == "grille" || low == "wheelwell") {
        return false;
    }
    return (kd.x > 0.97f && kd.y > 0.97f && kd.z > 0.97f);
}

MaterialInfo DefaultMaterialForName(const std::string& name) {
    const std::string low = ToLower(name);
    if (low == "trim" || low == "carbon" || low == "grille" || low == "wheelwell") {
        return {{0.11f, 0.12f, 0.15f}, false};
    }
    if (low == "glass" || low == "window") {
        return {{0.07f, 0.11f, 0.17f}, false};
    }
    if (low == "headlight") {
        return {{0.86f, 0.96f, 1.00f}, false};
    }
    if (low == "taillight") {
        return {{0.98f, 0.14f, 0.18f}, false};
    }
    if (low == "nozzle" || low == "exhaust") {
        return {{0.52f, 0.58f, 0.66f}, false};
    }
    if (low == "exhaust_inner" || low == "dark") {
        return {{0.04f, 0.04f, 0.05f}, false};
    }
    if (low == "chrome") {
        return {{0.76f, 0.80f, 0.86f}, false};
    }
    return {{1.0f, 1.0f, 1.0f}, true};
}

#if defined(__ANDROID__)
bool ReadAndroidAssetText(const std::string& path, std::string& out_text) {
    const char* rel = path.c_str();
    if (path.rfind("assets/", 0) == 0) {
        rel = path.c_str() + 7;
    }
    SDL_RWops* rw = SDL_RWFromFile(rel, "rb");
    if (!rw) {
        rw = SDL_RWFromFile(path.c_str(), "rb");
    }
    if (!rw) {
        return false;
    }
    const Sint64 sz = SDL_RWsize(rw);
    if (sz <= 0 || sz > 16 * 1024 * 1024) {
        SDL_RWclose(rw);
        return false;
    }
    out_text.resize(static_cast<size_t>(sz));
    const size_t got = SDL_RWread(rw, out_text.data(), 1, static_cast<size_t>(sz));
    SDL_RWclose(rw);
    return got == static_cast<size_t>(sz);
}
#endif

void ParseMtlFile(const fs::path& mtl_path,
                  std::unordered_map<std::string, MaterialInfo>& materials) {
#if defined(__ANDROID__)
    std::string mtl_text;
    if (!ReadAndroidAssetText(mtl_path.string(), mtl_text)) {
        return;
    }
    std::istringstream ifs(mtl_text);
#else
    std::ifstream ifs(mtl_path);
    if (!ifs.is_open()) {
        return;
    }
#endif

    std::string line;
    std::string current_name;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        std::istringstream iss(line);
        std::string token;
        if (!(iss >> token) || token.empty() || token[0] == '#') {
            continue;
        }
        if (token == "newmtl") {
            if (iss >> current_name) {
                materials[current_name] = DefaultMaterialForName(current_name);
            }
        } else if (token == "Kd" && !current_name.empty()) {
            float r = 1.0f, g = 1.0f, b = 1.0f;
            if (iss >> r >> g >> b) {
                Vec3 kd{std::clamp(r, 0.0f, 1.0f),
                        std::clamp(g, 0.0f, 1.0f),
                        std::clamp(b, 0.0f, 1.0f)};
                materials[current_name] = MaterialInfo{kd, IsPaintedMaterial(current_name, kd)};
            }
        }
    }
}

struct FaceCorner {
    int v = 0;
    int vt = 0;
    int vn = 0;
};

int ResolveObjIndex(int idx, size_t count) noexcept {
    if (idx > 0) {
        return idx - 1;
    }
    if (idx < 0) {
        return static_cast<int>(count) + idx;
    }
    return -1;
}

bool ParseFaceCorner(std::string_view tok,
                     size_t num_v, size_t num_vt, size_t num_vn,
                     FaceCorner& out) noexcept {
    out = {-1, -1, -1};
    const size_t s1 = tok.find('/');
    auto parse_int = [](std::string_view sv) noexcept -> int {
        if (sv.empty()) return 0;
        int sign = 1;
        size_t i = 0;
        if (sv[0] == '-') {
            sign = -1;
            i = 1;
        } else if (sv[0] == '+') {
            i = 1;
        }
        int val = 0;
        for (; i < sv.size(); ++i) {
            if (sv[i] < '0' || sv[i] > '9') return 0;
            val = val * 10 + (sv[i] - '0');
        }
        return sign * val;
    };

    if (s1 == std::string_view::npos) {
        out.v = ResolveObjIndex(parse_int(tok), num_v);
    } else {
        out.v = ResolveObjIndex(parse_int(tok.substr(0, s1)), num_v);
        const size_t s2 = tok.find('/', s1 + 1);
        if (s2 == std::string_view::npos) {
            out.vt = ResolveObjIndex(parse_int(tok.substr(s1 + 1)), num_vt);
        } else {
            out.vt = ResolveObjIndex(parse_int(tok.substr(s1 + 1, s2 - s1 - 1)), num_vt);
            out.vn = ResolveObjIndex(parse_int(tok.substr(s2 + 1)), num_vn);
        }
    }
    return out.v >= 0 && static_cast<size_t>(out.v) < num_v;
}

struct VertexKey {
    int v;
    int vt;
    int vn;
    int mtl;
    bool operator==(const VertexKey& o) const noexcept {
        return v == o.v && vt == o.vt && vn == o.vn && mtl == o.mtl;
    }
};

struct VertexKeyHash {
    size_t operator()(const VertexKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.v) * 73856093u;
        h ^= static_cast<size_t>(k.vt + 1) * 19349663u;
        h ^= static_cast<size_t>(k.vn + 1) * 83492791u;
        h ^= static_cast<size_t>(k.mtl + 1) * 2654435761u;
        return h;
    }
};

} // namespace

std::string FindCarModelPath(const char* body_slug) {
    if (!body_slug || body_slug[0] == '\0') {
        return {};
    }
    const std::string rel = std::string("assets/models/") + body_slug + ".obj";
#if defined(__ANDROID__)
    return rel;
#else
    std::error_code ec;
    if (fs::is_regular_file(rel, ec)) {
        return rel;
    }
    const std::string parent_rel = std::string("../") + rel;
    if (fs::is_regular_file(parent_rel, ec)) {
        return parent_rel;
    }
    return {};
#endif
}

bool LoadCarObj(const std::string& obj_path, MeshData& out_mesh) {
#if defined(__ANDROID__)
    std::string obj_text;
    if (!ReadAndroidAssetText(obj_path, obj_text)) {
        return false;
    }
    std::istringstream ifs(obj_text);
#else
    std::ifstream ifs(obj_path);
    if (!ifs.is_open()) {
        return false;
    }
#endif

    const fs::path base_dir = fs::path(obj_path).parent_path();

    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<std::pair<float, float>> texcoords;
    positions.reserve(2048);
    normals.reserve(2048);
    texcoords.reserve(2048);

    std::unordered_map<std::string, MaterialInfo> material_map;
    std::vector<MaterialInfo> material_list;
    std::unordered_map<std::string, int> material_ids;

    auto get_material_id = [&](const std::string& name) -> int {
        auto it = material_ids.find(name);
        if (it != material_ids.end()) {
            return it->second;
        }
        MaterialInfo info = DefaultMaterialForName(name);
        if (auto mit = material_map.find(name); mit != material_map.end()) {
            info = mit->second;
        }
        const int id = static_cast<int>(material_list.size());
        material_list.push_back(info);
        material_ids[name] = id;
        return id;
    };

    int current_mtl = get_material_id("paint");

    MeshData mesh;
    mesh.vertices.reserve(2048);
    mesh.indices.reserve(6144);
    std::unordered_map<VertexKey, uint32_t, VertexKeyHash> vert_cache;
    vert_cache.reserve(2048);

    std::vector<FaceCorner> poly;
    poly.reserve(8);

    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }

        std::istringstream iss(line);
        std::string token;
        if (!(iss >> token)) {
            continue;
        }

        if (token == "v") {
            Vec3 p{};
            if (iss >> p.x >> p.y >> p.z) {
                positions.push_back(p);
            }
        } else if (token == "vn") {
            Vec3 n{};
            if (iss >> n.x >> n.y >> n.z) {
                normals.push_back(n.NormalizedSafe(Vec3::UnitZ()));
            }
        } else if (token == "vt") {
            float u = 0.0f, v = 0.0f;
            if (iss >> u >> v) {
                texcoords.emplace_back(u, v);
            }
        } else if (token == "mtllib") {
            std::string mtl_rel;
            if (std::getline(iss >> std::ws, mtl_rel) && !mtl_rel.empty()) {
                ParseMtlFile(base_dir / mtl_rel, material_map);
            }
        } else if (token == "usemtl") {
            std::string mtl_name;
            if (iss >> mtl_name) {
                current_mtl = get_material_id(mtl_name);
            }
        } else if (token == "f") {
            poly.clear();
            std::string corner_str;
            while (iss >> corner_str) {
                FaceCorner c{};
                if (ParseFaceCorner(corner_str, positions.size(), texcoords.size(), normals.size(), c)) {
                    poly.push_back(c);
                }
            }
            if (poly.size() < 3) {
                continue;
            }

            const MaterialInfo& mat = material_list[static_cast<size_t>(current_mtl)];

            // Fan-triangulate polygon
            for (size_t i = 1; i + 1 < poly.size(); ++i) {
                FaceCorner tri[3] = {poly[0], poly[i], poly[i + 1]};
                const Vec3& p0 = positions[static_cast<size_t>(tri[0].v)];
                const Vec3& p1 = positions[static_cast<size_t>(tri[1].v)];
                const Vec3& p2 = positions[static_cast<size_t>(tri[2].v)];
                const Vec3 geom_n = (p1 - p0).Cross(p2 - p0);
                const float geom_len_sq = geom_n.LengthSq();
                if (geom_len_sq < 1e-10f) {
                    continue; // Skip degenerate zero-area triangle
                }
                const Vec3 face_n = geom_n / std::sqrt(geom_len_sq);

                const bool has_valid_vn =
                    (tri[0].vn >= 0 && static_cast<size_t>(tri[0].vn) < normals.size()) &&
                    (tri[1].vn >= 0 && static_cast<size_t>(tri[1].vn) < normals.size()) &&
                    (tri[2].vn >= 0 && static_cast<size_t>(tri[2].vn) < normals.size());

                // Ensure CCW winding agrees with vertex normal orientation
                if (has_valid_vn) {
                    const Vec3 avg_vn =
                        normals[static_cast<size_t>(tri[0].vn)] +
                        normals[static_cast<size_t>(tri[1].vn)] +
                        normals[static_cast<size_t>(tri[2].vn)];
                    if (geom_n.Dot(avg_vn) < 0.0f) {
                        std::swap(tri[1], tri[2]);
                    }
                }

                uint32_t out_idx[3]{};
                for (int k = 0; k < 3; ++k) {
                    const FaceCorner& c = tri[k];
                    const bool valid_vt = mat.decal_mapped &&
                                          (c.vt >= 0 && static_cast<size_t>(c.vt) < texcoords.size());
                    const float u = valid_vt ? std::clamp(texcoords[static_cast<size_t>(c.vt)].first, 0.0f, 1.0f) : -1.0f;
                    const float v = valid_vt ? std::clamp(1.0f - texcoords[static_cast<size_t>(c.vt)].second, 0.0f, 1.0f) : -1.0f;

                    if (has_valid_vn) {
                        const Vec3& vn = normals[static_cast<size_t>(c.vn)];
                        // Only reuse cached vertex if its normal agrees with this triangle's winding
                        const Vec3 tri_geom_n = (positions[static_cast<size_t>(tri[1].v)] - positions[static_cast<size_t>(tri[0].v)])
                                                    .Cross(positions[static_cast<size_t>(tri[2].v)] - positions[static_cast<size_t>(tri[0].v)]);
                        if (tri_geom_n.Dot(vn) > 0.0f) {
                            const VertexKey key{c.v, valid_vt ? c.vt : -1, c.vn, current_mtl};
                            auto it = vert_cache.find(key);
                            if (it != vert_cache.end()) {
                                out_idx[k] = it->second;
                                continue;
                            }
                            const uint32_t new_id = static_cast<uint32_t>(mesh.vertices.size());
                            mesh.vertices.push_back(MeshVertex{positions[static_cast<size_t>(c.v)], vn, mat.kd, u, v});
                            vert_cache.emplace(key, new_id);
                            out_idx[k] = new_id;
                            continue;
                        }
                    }

                    // Fallback to flat face normal for un-normalled or extreme-crease corner
                    const uint32_t new_id = static_cast<uint32_t>(mesh.vertices.size());
                    const Vec3 tri_geom_n = (positions[static_cast<size_t>(tri[1].v)] - positions[static_cast<size_t>(tri[0].v)])
                                                .Cross(positions[static_cast<size_t>(tri[2].v)] - positions[static_cast<size_t>(tri[0].v)]);
                    const Vec3 safe_n = tri_geom_n.NormalizedSafe(face_n);
                    mesh.vertices.push_back(MeshVertex{positions[static_cast<size_t>(c.v)], safe_n, mat.kd, u, v});
                    out_idx[k] = new_id;
                }

                mesh.indices.push_back(out_idx[0]);
                mesh.indices.push_back(out_idx[1]);
                mesh.indices.push_back(out_idx[2]);
            }
        }
    }

    if (mesh.vertices.empty() || mesh.indices.size() < 3) {
        return false;
    }

    out_mesh = std::move(mesh);
    return true;
}

} // namespace rl::obj_loader
