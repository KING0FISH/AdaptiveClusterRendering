#pragma once

#include "ClusterBuilder.h"
#include "MeshSource.h"

#include <cstddef>
#include <filesystem>
#include <type_traits>

constexpr uint32_t kNoParent = UINT32_MAX;

// Indices and cluster IDs are absolute in [fine data | coarse data].
// These fixed-size ACR records are also uploaded as std430 data.
struct alignas(16) AcrLevelRecord {
    uint32_t firstNode, nodeCount, firstCluster, clusterCount;
    uint32_t firstIndex, indexCount;
    float buildMs;
    uint32_t maxDiameterPixels = 0; // zero for regular levels; whole-object footprint limit for distant proxies
};

struct alignas(16) AcrNodeRecord {
    glm::vec3 boundsMin;
    float error; // conservative, cumulative displacement in model units
    glm::vec3 boundsMax;
    uint32_t parent;
    uint32_t firstCluster, clusterCount, firstChild, childCount;
};
static_assert(sizeof(AcrLevelRecord) == 32 && offsetof(AcrLevelRecord, buildMs) == 24);
static_assert(sizeof(AcrNodeRecord) == 48 && offsetof(AcrNodeRecord, error) == 12 && offsetof(AcrNodeRecord, parent) == 28 &&
              offsetof(AcrNodeRecord, firstCluster) == 32);
static_assert(std::is_trivially_copyable_v<AcrNodeRecord> && std::is_trivially_copyable_v<AcrLevelRecord>);

struct MeshHierarchy {
    ClusterDataset coarse; // indices into the shared resident vertex buffer
    std::vector<AcrLevelRecord> levels;
    std::vector<AcrNodeRecord> nodes;
    std::vector<uint32_t> children; // absolute node IDs
    bool levelVertexAttributes = false; // coarse levels carry their own UVs/normals at child topology positions
};

// Source indices and position IDs preserve OBJ topology. Rendering shares the
// vertex array across the original partition and all precomputed coarse levels.
struct SceneData {
    MeshSource mesh;
    ClusterDataset dataset;
    uint32_t maxTrianglesPerCluster = 64;
    MeshHierarchy hierarchy;
};

// Legacy and hand-authored scenes have an implicit level zero.
AcrLevelRecord sceneLevel(const SceneData& scene, uint32_t level);
const Cluster& sceneCluster(const SceneData& scene, uint32_t id);
void validateMeshHierarchy(const SceneData& scene);

constexpr uint32_t kSceneFileVersion = 2;
inline uint32_t sceneFileVersion(const SceneData& scene) { return scene.hierarchy.levels.empty() ? 1u : kSceneFileVersion; }

SceneData buildScene(MeshSource mesh, uint32_t maxTrianglesPerCluster = 64);
void validateScene(const SceneData& scene);
// OBJ imports the M1 flat partition. ACR restores any geometry levels supplied in the file.
SceneData loadScene(const std::filesystem::path& path);
void saveScene(const std::filesystem::path& path, const SceneData& scene);

struct SceneSaveResult {
    std::filesystem::path path;
    uint64_t fileBytes = 0;
};

bool sameSceneData(const SceneData& a, const SceneData& b);
SceneSaveResult saveSceneVerified(const std::filesystem::path& path, const SceneData& scene);
