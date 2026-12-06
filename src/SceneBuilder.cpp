#include "ClusterBuilder.h"
#include "SceneBuilder.h"
#include "ModelLoader.h"
#include "LodBuilder.h"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
SceneData sceneFromHierarchy(const LodHierarchy& hierarchy)
{
    if (hierarchy.levels.empty() || hierarchy.levels.size() > 8 || hierarchy.nodes.empty()) {
        throw std::invalid_argument("A scene requires one to eight nonempty LOD levels.");
    }
    const auto count = [](size_t n) {
        if (n > UINT32_MAX) throw std::overflow_error("Scene exceeds ACR addressing.");
        return static_cast<uint32_t>(n);
    };
    SceneData scene;
    auto& stored = scene.hierarchy;
    stored.levelVertexAttributes = true;
    scene.mesh.indices = hierarchy.levels.front().mesh.indices;
    size_t firstIndex = 0;
    size_t firstCluster = 0;
    for (const auto& level : hierarchy.levels) {
        const auto vertexOffset = count(scene.mesh.vertices.size());
        count(scene.mesh.vertices.size() + level.mesh.vertices.size());
        count(firstIndex + level.dataset.indices.size());
        count(firstCluster + level.dataset.clusters.size());
        scene.mesh.vertices.insert(scene.mesh.vertices.end(), level.mesh.vertices.begin(), level.mesh.vertices.end());
        scene.mesh.positionIds.insert(scene.mesh.positionIds.end(), level.mesh.positionIds.begin(), level.mesh.positionIds.end());
        auto& dataset = stored.levels.empty() ? scene.dataset : stored.coarse;
        for (uint32_t index : level.dataset.indices) dataset.indices.push_back(vertexOffset + index);
        for (const auto& cluster : level.dataset.clusters) {
            dataset.clusters.push_back({count(firstIndex + cluster.firstIndex), cluster.indexCount,
                                       cluster.boundsMin, cluster.boundsMax});
        }
        stored.levels.push_back({count(stored.nodes.size()), count(level.nodes.size()),
                                count(firstCluster), count(level.dataset.clusters.size()),
                                count(firstIndex), count(level.dataset.indices.size()), 0});
        for (uint32_t id : level.nodes) {
            if (id != stored.nodes.size()) throw std::invalid_argument("LOD nodes must be stored in level order.");
            const auto& node = hierarchy.nodes.at(id);
            stored.nodes.push_back({node.boundsMin, node.error, node.boundsMax, kNoParent,
                                    count(firstCluster + node.firstCluster), node.clusterCount,
                                    count(stored.children.size()), count(node.children.size())});
            stored.children.insert(stored.children.end(), node.children.begin(), node.children.end());
        }
        firstIndex += level.dataset.indices.size();
        firstCluster += level.dataset.clusters.size();
    }
    for (uint32_t parent = 0; parent < hierarchy.nodes.size(); ++parent) {
        for (uint32_t child : hierarchy.nodes[parent].children) {
            auto& node = stored.nodes.at(child);
            if (node.parent != kNoParent) throw std::invalid_argument("A LOD node has multiple parents.");
            node.parent = parent;
        }
    }
    validateScene(scene);
    return scene;
}
}

SceneData buildSceneLods(MeshSource mesh, float keepRatio, uint32_t maxLevels)
{
    const auto hierarchy = buildLodHierarchy(std::move(mesh), keepRatio, maxLevels);
    return sceneFromHierarchy(hierarchy);
}

SceneData openScene(const std::filesystem::path& path, uint32_t importLevels)
{
    auto extension = path.extension().u8string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (extension == ".acr") return loadScene(path);
    return buildSceneLods(loadModel(path), 0.5f, importLevels);
}

namespace {
size_t baseVertexCount(const SceneData& scene)
{
    const auto& h = scene.hierarchy;
    if (!h.levelVertexAttributes || h.coarse.indices.empty()) return scene.mesh.vertices.size();
    // Packed levels append their vertices after the full source array,
    // including unreferenced source vertices. Earlier v2 files can share vertices.
    const auto coarseBegin = *std::min_element(h.coarse.indices.begin(), h.coarse.indices.end());
    const auto lastBase = *std::max_element(scene.mesh.indices.begin(), scene.mesh.indices.end());
    return coarseBegin > lastBase ? size_t(coarseBegin) : size_t(lastBase) + 1;
}
}

MeshSource sourceMesh(const SceneData& scene)
{
    const size_t count = baseVertexCount(scene);
    MeshSource mesh;
    mesh.vertices.assign(scene.mesh.vertices.begin(), scene.mesh.vertices.begin() + count);
    mesh.positionIds.assign(scene.mesh.positionIds.begin(), scene.mesh.positionIds.begin() + count);
    mesh.indices = scene.mesh.indices;
    return mesh;
}

namespace {
// Each non-root node's group is its parent's ordinal in the next level. The roots
// have no stored parents. Recover their debug groups with the builder's original
// adjacency rule on the stored regions; no triangles are repartitioned or simplified.
void restoreRootGroups(const SceneData& scene, PackedLodScene& packed, const AcrLevelRecord& top)
{
    ClusterDataset regions;
    regions.indices.assign(packed.mesh.indices.begin() + top.firstIndex, packed.mesh.indices.end());
    for (size_t i = top.firstNode; i < packed.nodes.size(); ++i) {
        const auto& node = packed.nodes[i];
        const auto& first = packed.clusters[node.links.y].geometry;
        const auto& last = packed.clusters[node.links.y + node.links.z - 1].geometry;
        regions.clusters.push_back({first.x - top.firstIndex, last.x + last.y - first.x,
                                    glm::vec3(node.minimumError), glm::vec3(node.maximum)});
    }
    buildClusterGroups(scene.mesh, regions);
    for (size_t i = 0; i < regions.clusters.size(); ++i) {
        const auto& links = packed.nodes[top.firstNode + i].links;
        for (uint32_t c = links.y; c < links.y + links.z; ++c)
            packed.clusters[c].colors.y = regions.clusters[i].groupId;
    }
}
}

PackedLodScene packScene(const SceneData& scene)
{
    const auto& hierarchy = scene.hierarchy;
    if (hierarchy.levels.size() > 8)
        throw std::runtime_error("This GPU selector supports up to eight stored LOD levels.");
    PackedLodScene packed;
    packed.levelCount = static_cast<uint32_t>(std::max<size_t>(1, hierarchy.levels.size()));
    packed.mesh.vertices = scene.mesh.vertices;
    packed.mesh.indices = scene.dataset.indices;
    packed.mesh.indices.insert(packed.mesh.indices.end(), hierarchy.coarse.indices.begin(), hierarchy.coarse.indices.end());
    packed.nodes.reserve(std::max(hierarchy.nodes.size(), scene.dataset.clusters.size()));
    packed.clusters.reserve(scene.dataset.clusters.size() + hierarchy.coarse.clusters.size());
    for (uint32_t l = 0; l < packed.levelCount; ++l) {
        const auto level = sceneLevel(scene, l);
        const uint32_t count = hierarchy.levels.empty() ? level.clusterCount : level.nodeCount;
        for (uint32_t n = 0; n < count; ++n) {
            const uint32_t id = level.firstNode + n;
            GpuLodNode node{};
            if (hierarchy.levels.empty()) {
                const auto& cluster = scene.dataset.clusters[n]; // v1 has one implicit level
                node = {{cluster.boundsMin, 0}, {cluster.boundsMax, 0}, {kNoParent, n, 1, 0}};
            } else {
                const auto& stored = hierarchy.nodes[id];
                node = {{stored.boundsMin, stored.error}, {stored.boundsMax, 0},
                        {stored.parent, stored.firstCluster, stored.clusterCount, l}};
            }
            packed.nodes.push_back(node);
            uint32_t group = 0;
            if (node.links.x != kNoParent) group = node.links.x - hierarchy.levels[l + 1].firstNode;
            for (uint32_t c = node.links.y; c < node.links.y + node.links.z; ++c) {
                const auto& cluster = sceneCluster(scene, c);
                packed.clusters.push_back({{cluster.firstIndex, cluster.indexCount, id, l},
                    {c - level.firstCluster, group, 0, 0}, {cluster.boundsMin, 0}, {cluster.boundsMax, 0}});
            }
        }
    }
    restoreRootGroups(scene, packed, sceneLevel(scene, packed.levelCount - 1));
    const auto count = baseVertexCount(scene);
    auto lo = scene.mesh.vertices.front().position, hi = lo;
    for (size_t i = 1; i < count; ++i) {
        lo = glm::min(lo, scene.mesh.vertices[i].position);
        hi = glm::max(hi, scene.mesh.vertices[i].position);
    }
    packed.centerRadius = {(lo + hi) * 0.5f, glm::length(hi - lo) * 0.5f};
    return packed;
}

PackedLodScene makeGridScene(PackedLodScene source, const SceneGrid& grid)
{
    if (grid.count < 1 || grid.count > 1000 || grid.columns < 1 || grid.columns > 1000 ||
        !std::isfinite(grid.spacing) || grid.spacing < 0.25f || grid.spacing > 10.0f)
        throw std::invalid_argument("Use 1 to 1000 models, 1 to 1000 columns and spacing from 0.25 to 10.");
    source.modelCenterRadius = source.centerRadius;
    if (grid.count == 1) return source;
    const auto limit = std::numeric_limits<uint32_t>::max();
    uint64_t baseTriangles = 0;
    for (const auto& cluster : source.clusters)
        if (cluster.geometry.w == 0) baseTriangles += cluster.geometry.y / 3;
    if (source.nodes.empty() || source.clusters.empty() ||
        source.nodes.size() > limit / uint32_t(grid.count) || source.clusters.size() > limit / uint32_t(grid.count) ||
        baseTriangles > limit / uint32_t(grid.count))
        throw std::runtime_error("This grid exceeds 32-bit geometry or statistics limits.");

    const auto nodes = std::move(source.nodes);
    const auto clusters = std::move(source.clusters);
    source.nodes.clear();
    source.clusters.clear();
    source.nodes.reserve(nodes.size() * grid.count);
    source.clusters.reserve(clusters.size() * grid.count);
    const int columns = std::min(grid.columns, grid.count);
    const float step = source.modelCenterRadius.w * 2.0f * grid.spacing;
    glm::vec3 minimum(std::numeric_limits<float>::max()), maximum(-std::numeric_limits<float>::max());
    for (int copy = 0; copy < grid.count; ++copy) {
        const glm::vec4 offset{(float(copy % columns) - float(columns - 1) * 0.5f) * step,
                               0, -float(copy / columns) * step, 0};
        const auto nodeOffset = uint32_t(source.nodes.size());
        const auto clusterOffset = uint32_t(source.clusters.size());
        for (auto node : nodes) {
            node.minimumError += offset;
            node.maximum += offset;
            if (node.links.x != UINT32_MAX) node.links.x += nodeOffset;
            node.links.y += clusterOffset;
            source.nodes.push_back(node);
        }
        for (auto cluster : clusters) {
            cluster.geometry.z += nodeOffset;
            cluster.boundsMin += offset;
            cluster.boundsMax += offset;
            cluster.translation = offset;
            if (cluster.geometry.w == 0) {
                minimum = glm::min(minimum, glm::vec3(cluster.boundsMin));
                maximum = glm::max(maximum, glm::vec3(cluster.boundsMax));
            }
            source.clusters.push_back(cluster);
        }
    }
    source.centerRadius = {(minimum + maximum) * 0.5f, glm::length(maximum - minimum) * 0.5f};
    return source;
}
