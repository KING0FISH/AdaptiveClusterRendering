#include "SceneData.h"

#include "ModelLoader.h"
#include <glm/common.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_map>

namespace {

// Reserve a private sibling directory atomically, even across processes.
// Rename the completed file on the same filesystem to publish it.
class PendingSave {
public:
    PendingSave(const std::filesystem::path& target, const char* filename)
    {
        static std::atomic<uint64_t> serial{0};
        do {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            directory = target.parent_path() / (".acr-save-" + std::to_string(stamp) + "-" +
                                                 std::to_string(serial.fetch_add(1)));
        } while (!std::filesystem::create_directory(directory));
        file = directory / filename;
    }
    ~PendingSave()
    {
        std::error_code ignored;
        std::filesystem::remove(file, ignored);
        std::filesystem::remove(directory, ignored);
    }
    PendingSave(const PendingSave&) = delete;
    PendingSave& operator=(const PendingSave&) = delete;
    std::filesystem::path file;

private:
    std::filesystem::path directory;
};

constexpr std::array<char, 8> kMagic{'A', 'C', 'R', 'M', '1', '\r', '\n', '\0'};
constexpr uint32_t kHeaderBytes = 64;
constexpr uint32_t kHierarchyHeaderBytes = 72;
constexpr uint32_t kDistantFootprints = 1u; // ACR v2 flag: the final level word is a projected diameter in pixels
constexpr uint32_t kLevelVertexAttributes = 2u; // per-level vertex copies retain their original topology position IDs
constexpr uint32_t kVertexBytes = 32;
constexpr uint32_t kClusterBytes = 48;
constexpr uint64_t kMaxFileBytes = 512ull * 1024 * 1024;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

bool finite(glm::vec3 value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

void writeU32(std::ostream& out, uint32_t value)
{
    const char bytes[] = {static_cast<char>(value), static_cast<char>(value >> 8),
                          static_cast<char>(value >> 16), static_cast<char>(value >> 24)};
    out.write(bytes, 4);
}

uint32_t readU32(std::istream& in)
{
    unsigned char bytes[4]{};
    in.read(reinterpret_cast<char*>(bytes), 4);
    return uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) | (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24);
}

void writeFloat(std::ostream& out, float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    writeU32(out, bits);
}

float readFloat(std::istream& in)
{
    const uint32_t bits = readU32(in);
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

void writeVec3(std::ostream& out, glm::vec3 value)
{
    writeFloat(out, value.x); writeFloat(out, value.y); writeFloat(out, value.z);
}

glm::vec3 readVec3(std::istream& in)
{
    glm::vec3 value;
    value.x = readFloat(in); value.y = readFloat(in); value.z = readFloat(in);
    return value;
}

uint64_t fileBytes(uint32_t vertices, uint32_t sourceIndices, uint32_t indices, uint32_t clusters)
{
    return kHeaderBytes + uint64_t(vertices) * (kVertexBytes + 4) + uint64_t(sourceIndices) * 4 +
           uint64_t(indices) * 4 + uint64_t(clusters) * kClusterBytes;
}

uint64_t hierarchyFileBytes(uint32_t levels, uint32_t nodes, uint32_t children, uint32_t indices, uint32_t clusters)
{
    return 8 + uint64_t(levels) * 32 + uint64_t(nodes) * 48 + uint64_t(children) * 4 + uint64_t(indices) * 4 +
           uint64_t(clusters) * kClusterBytes;
}

void writeCluster(std::ostream& out, const Cluster& c, uint32_t id)
{
    writeVec3(out, c.boundsMin);
    writeU32(out, 0);
    writeVec3(out, c.boundsMax);
    writeU32(out, 0);
    writeU32(out, c.firstIndex);
    writeU32(out, c.indexCount);
    writeU32(out, id);
    writeU32(out, 0);
}

Cluster readCluster(std::istream& in, uint32_t id)
{
    Cluster c{};
    c.boundsMin = readVec3(in);
    require(readU32(in) == 0, "Invalid ACR bounds padding.");
    c.boundsMax = readVec3(in);
    require(readU32(in) == 0, "Invalid ACR bounds padding.");
    c.firstIndex = readU32(in);
    c.indexCount = readU32(in);
    require(readU32(in) == id && readU32(in) == 0, "Invalid ACR cluster ID or reserved field.");
    return c;
}

using Triangle = std::array<uint32_t, 3>;
std::vector<Triangle> triangles(const std::vector<uint32_t>& indices)
{
    std::vector<Triangle> result;
    result.reserve(indices.size() / 3);
    for (size_t i = 0; i < indices.size(); i += 3) {
        Triangle t{indices[i], indices[i + 1], indices[i + 2]};
        // Canonical cyclic rotation preserves winding and handles duplicate indices.
        const Triangle b{t[1], t[2], t[0]}, c{t[2], t[0], t[1]};
        result.push_back(std::min(t, std::min(b, c)));
    }
    std::sort(result.begin(), result.end());
    return result;
}

SceneData readScene(const std::filesystem::path& path)
{
    const uint64_t size = std::filesystem::file_size(path);
    require(size >= kHeaderBytes && size <= kMaxFileBytes, "Invalid ACR file size (512 MiB limit).");
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "Cannot open ACR file.");
    in.exceptions(std::ios::failbit | std::ios::badbit);
    std::array<char, 8> magic{};
    in.read(magic.data(), magic.size());
    require(magic == kMagic, "Invalid ACR file signature.");
    const auto version = readU32(in);
    require(version == 1 || version == kSceneFileVersion, "Unsupported ACR file version.");
    require(readU32(in) == (version == 1 ? kHeaderBytes : kHierarchyHeaderBytes), "Unsupported ACR header size.");
    const uint32_t vertexCount = readU32(in);
    const uint32_t sourceCount = readU32(in);
    const uint32_t indexCount = readU32(in);
    const uint32_t clusterCount = readU32(in);
    const uint32_t capacity = readU32(in);
    require(readU32(in) == kVertexBytes && readU32(in) == kClusterBytes, "Unsupported ACR record layout.");
    const auto flags = readU32(in);
    require(version == 1 ? flags == 0 : !(flags & ~(kDistantFootprints | kLevelVertexAttributes)), "Unsupported ACR flags.");
    require(readU32(in) == vertexCount, "Invalid ACR position ID count.");
    const uint32_t levels = readU32(in), nodes = readU32(in), children = readU32(in);
    uint32_t coarseIndices = 0, coarseClusters = 0;
    if (version == 1)
        require(levels == 0 && nodes == 0 && children == 0, "Nonzero ACR v1 reserved field.");
    else {
        coarseIndices = readU32(in);
        coarseClusters = readU32(in);
        require(levels > 0 && levels <= nodes && nodes >= clusterCount && children < nodes &&
                    coarseIndices % 3 == 0 && coarseClusters <= coarseIndices / 3,
                "Invalid ACR hierarchy counts.");
    }
    require(vertexCount > 0 && sourceCount > 0 && sourceCount % 3 == 0 && indexCount == sourceCount &&
                clusterCount > 0 && clusterCount <= indexCount / 3,
            "Invalid ACR element counts.");
    require(capacity > 0 && capacity <= std::numeric_limits<uint32_t>::max() / 3, "Invalid cluster capacity.");
    // Check lengths BEFORE allocating anything controlled by the file.
    const auto extraBytes = version == 1 ? 0 : hierarchyFileBytes(levels,nodes,children,coarseIndices,coarseClusters);
    require(fileBytes(vertexCount, sourceCount, indexCount, clusterCount) + extraBytes == size,
            "ACR payload size does not match its header (truncated or trailing data).");
    SceneData scene;
    scene.maxTrianglesPerCluster = capacity;
    scene.mesh.vertices.resize(vertexCount);
    scene.mesh.indices.resize(sourceCount);
    scene.dataset.indices.resize(indexCount);
    scene.mesh.positionIds.resize(vertexCount);
    scene.dataset.clusters.resize(clusterCount);
    for (auto& v : scene.mesh.vertices) {
        v.position = readVec3(in); v.normal = readVec3(in);
        v.texcoord.x = readFloat(in); v.texcoord.y = readFloat(in);
    }
    for (auto& i : scene.mesh.indices) i = readU32(in);
    for (auto& i : scene.dataset.indices) i = readU32(in);
    for (auto& id : scene.mesh.positionIds) id = readU32(in);
    for (uint32_t id = 0; id < clusterCount; ++id)
        scene.dataset.clusters[id] = readCluster(in, id);
    auto& h = scene.hierarchy;
    h.levelVertexAttributes = (flags & kLevelVertexAttributes) != 0;
    h.coarse.indices.resize(coarseIndices);
    for (auto& v : h.coarse.indices)
        v = readU32(in);
    h.coarse.clusters.reserve(coarseClusters);
    for (uint32_t i = 0; i < coarseClusters; ++i)
        h.coarse.clusters.push_back(readCluster(in, clusterCount + i));
    h.levels.reserve(levels);
    for (uint32_t i = 0; i < levels; ++i) {
        h.levels.push_back({readU32(in), readU32(in), readU32(in), readU32(in), readU32(in), readU32(in),
                            readFloat(in), readU32(in)});
    }
    require(bool(flags & kDistantFootprints) == std::any_of(h.levels.begin(), h.levels.end(),
                [](const AcrLevelRecord& l) { return l.maxDiameterPixels != 0; }), "Invalid ACR distant footprint flag.");
    h.nodes.reserve(nodes);
    for (uint32_t i = 0; i < nodes; ++i) {
        h.nodes.push_back({readVec3(in), readFloat(in), readVec3(in), readU32(in), readU32(in), readU32(in),
                           readU32(in), readU32(in)});
    }
    h.children.resize(children);
    for (auto& child : h.children)
        child = readU32(in);
    validateScene(scene);
    return scene;
}
uint32_t count32(size_t count)
{
    if (count > UINT32_MAX) throw std::runtime_error("Hierarchy exceeds 32-bit addressing.");
    return static_cast<uint32_t>(count);
}

uint32_t indexAt(const SceneData& scene, uint32_t i)
{
    return i < scene.dataset.indices.size() ? scene.dataset.indices[i]
                                           : scene.hierarchy.coarse.indices[i - scene.dataset.indices.size()];
}

template <class F>
void visitNodeTriangles(const SceneData& scene, uint32_t id, F visit)
{
    const auto& node = scene.hierarchy.nodes[id];
    for (uint32_t c = 0; c < node.clusterCount; ++c) {
        const auto& cluster = sceneCluster(scene, node.firstCluster + c);
        for (uint32_t i = 0; i < cluster.indexCount; i += 3) {
            const auto first = cluster.firstIndex + i;
            visit(indexAt(scene, first), indexAt(scene, first + 1), indexAt(scene, first + 2));
        }
    }
}
} // namespace

AcrLevelRecord sceneLevel(const SceneData& scene, uint32_t level)
{
    if (!scene.hierarchy.levels.empty()) return scene.hierarchy.levels.at(level);
    if (level) throw std::out_of_range("Scene has only its original level.");
    return {0, 0, 0, count32(scene.dataset.clusters.size()), 0, count32(scene.dataset.indices.size()), 0};
}

const Cluster& sceneCluster(const SceneData& scene, uint32_t id)
{
    return id < scene.dataset.clusters.size()
               ? scene.dataset.clusters[id]
               : scene.hierarchy.coarse.clusters.at(id - scene.dataset.clusters.size());
}

void validateMeshHierarchy(const SceneData& scene)
{
    const auto& hierarchy = scene.hierarchy;
    const auto check = [](bool ok) {
        if (!ok) throw std::runtime_error("Invalid ACR hierarchy geometry, bounds or links.");
    };
    if (hierarchy.levels.empty()) {
        check(hierarchy.nodes.empty() && hierarchy.children.empty() && hierarchy.coarse.indices.empty() &&
              hierarchy.coarse.clusters.empty() && !hierarchy.levelVertexAttributes);
        return;
    }
    const uint64_t clusters = scene.dataset.clusters.size() + hierarchy.coarse.clusters.size();
    const uint64_t indices = scene.dataset.indices.size() + hierarchy.coarse.indices.size();
    check(indices <= UINT32_MAX && clusters <= UINT32_MAX && hierarchy.nodes.size() <= UINT32_MAX &&
          hierarchy.children.size() <= UINT32_MAX);
    check(hierarchy.levels.front().clusterCount == scene.dataset.clusters.size() &&
          hierarchy.levels.front().indexCount == scene.dataset.indices.size());
    for (auto v : hierarchy.coarse.indices)
        check(v < scene.mesh.vertices.size());
    uint64_t nextNode = 0, nextCluster = 0, nextIndex = 0, nextChild = 0;
    std::vector<bool> referenced(hierarchy.nodes.size());
    std::vector<uint32_t> childVertexOwner(scene.mesh.vertices.size(), kNoParent);
    // The endpoint simplifier keeps topology positions and recomputes per-level
    // attributes. Associate those copies by original position ID, never by proximity.
    std::vector<uint32_t> origin;
    if (hierarchy.levelVertexAttributes) {
        std::unordered_map<uint32_t, uint32_t> byPosition;
        origin.reserve(scene.mesh.vertices.size());
        for (size_t i = 0; i < scene.mesh.vertices.size(); ++i) {
            const auto original = byPosition.try_emplace(scene.mesh.positionIds[i], count32(i)).first->second;
            check(scene.mesh.vertices[original].position == scene.mesh.vertices[i].position);
            origin.push_back(original);
        }
    }
    const auto topologyVertex = [&](uint32_t v) { return origin.empty() ? v : origin[v]; };
    for (size_t depth = 0; depth < hierarchy.levels.size(); ++depth) {
        const auto& level = hierarchy.levels[depth];
        check(level.firstNode == nextNode && level.firstCluster == nextCluster && level.firstIndex == nextIndex &&
              level.nodeCount > 0 && nextNode + level.nodeCount <= hierarchy.nodes.size() &&
              nextCluster + level.clusterCount <= clusters && nextIndex + level.indexCount <= indices &&
              std::isfinite(level.buildMs) && level.buildMs >= 0);
        const auto previousLimit = depth ? hierarchy.levels[depth - 1].maxDiameterPixels : 0u;
        check((depth || !level.maxDiameterPixels) &&
              (!previousLimit || (level.maxDiameterPixels && level.maxDiameterPixels < previousLimit)));
        if (depth) check(level.indexCount <= hierarchy.levels[depth - 1].indexCount);
        for (uint32_t n = 0; n < level.nodeCount; ++n, ++nextNode) {
            const auto& node = hierarchy.nodes[nextNode];
            check(node.firstCluster == nextCluster && node.clusterCount && nextCluster + node.clusterCount <= clusters &&
                  node.firstChild == nextChild && nextChild + node.childCount <= hierarchy.children.size() &&
                  std::isfinite(node.error) && node.error >= 0 &&
                  (depth ? node.childCount > 0 : node.childCount == 0 && node.error == 0 && node.clusterCount == 1) &&
                  (!level.maxDiameterPixels || node.childCount == 1));
            check((depth + 1 == hierarchy.levels.size()) == (node.parent == kNoParent));
            for (int axis = 0; axis < 3; ++axis)
                check(std::isfinite(node.boundsMin[axis]) && std::isfinite(node.boundsMax[axis]) &&
                      node.boundsMin[axis] <= node.boundsMax[axis]);
            for (uint32_t k = 0; k < node.childCount; ++k, ++nextChild) {
                uint32_t child = hierarchy.children[nextChild];
                check(child >= hierarchy.levels[depth - 1].firstNode && child < level.firstNode && !referenced[child]);
                referenced[child] = true;
                const auto& childNode = hierarchy.nodes[child];
                check(childNode.parent == nextNode && childNode.error <= node.error);
                visitNodeTriangles(scene, child, [&](auto a, auto b, auto cIndex) {
                    childVertexOwner[topologyVertex(a)] = childVertexOwner[topologyVertex(b)] =
                        childVertexOwner[topologyVertex(cIndex)] = static_cast<uint32_t>(nextNode);
                });
                for (int axis = 0; axis < 3; ++axis)
                    check(node.boundsMin[axis] <= childNode.boundsMin[axis] && node.boundsMax[axis] >= childNode.boundsMax[axis]);
            }
            for (uint32_t k = 0; k < node.clusterCount; ++k, ++nextCluster) {
                const auto& cluster = sceneCluster(scene, static_cast<uint32_t>(nextCluster));
                check(cluster.firstIndex == nextIndex && cluster.indexCount && cluster.indexCount % 3 == 0 &&
                      cluster.indexCount / 3 <= scene.maxTrianglesPerCluster && nextIndex + cluster.indexCount <= indices);
                for (int axis = 0; axis < 3; ++axis)
                    check(cluster.boundsMin[axis] >= node.boundsMin[axis] && cluster.boundsMax[axis] <= node.boundsMax[axis] &&
                          cluster.boundsMin[axis] <= cluster.boundsMax[axis]);
                if (depth)
                    for (uint32_t j = 0; j < cluster.indexCount; ++j) {
                        const auto vertex = indexAt(scene, cluster.firstIndex + j);
                        check(childVertexOwner[topologyVertex(vertex)] == nextNode);
                        const auto& position = scene.mesh.vertices[vertex].position;
                        for (int axis = 0; axis < 3; ++axis)
                            check(position[axis] >= cluster.boundsMin[axis] && position[axis] <= cluster.boundsMax[axis]);
                    }
                nextIndex += cluster.indexCount;
            }
        }
        check(nextCluster == uint64_t(level.firstCluster) + level.clusterCount &&
              nextIndex == uint64_t(level.firstIndex) + level.indexCount);
    }
    check(nextNode == hierarchy.nodes.size() && nextCluster == clusters && nextIndex == indices &&
          nextChild == hierarchy.children.size());
    for (size_t i = 0; i < hierarchy.levels.back().firstNode; ++i)
        check(referenced[i]);
}

void validateScene(const SceneData& scene)
{
    const auto& mesh = scene.mesh;
    const auto& data = scene.dataset;
    const auto max32 = std::numeric_limits<uint32_t>::max();
    require(!mesh.vertices.empty() && mesh.vertices.size() <= max32, "Invalid vertex count.");
    require(mesh.positionIds.size() == mesh.vertices.size(), "A position ID is required for each vertex.");
    require(!mesh.indices.empty() && mesh.indices.size() % 3 == 0 && mesh.indices.size() <= max32 &&
            data.indices.size() == mesh.indices.size(), "Invalid scene triangle counts.");
    require(!data.clusters.empty() && data.clusters.size() <= data.indices.size() / 3, "Invalid cluster count.");
    require(scene.maxTrianglesPerCluster > 0 && scene.maxTrianglesPerCluster <= max32 / 3,
            "Invalid cluster triangle capacity.");
    for (const auto& v : mesh.vertices) {
        require(finite(v.position) && finite(v.normal) && std::isfinite(v.texcoord.x) && std::isfinite(v.texcoord.y),
                "Scene contains a non-finite vertex attribute.");
    }
    for (const auto* list : {&mesh.indices, &data.indices}) {
        for (uint32_t index : *list) require(index < mesh.vertices.size(), "Scene index is out of range.");
    }
    uint64_t next = 0;
    for (const auto& c : data.clusters) {
        require(c.firstIndex == next && c.indexCount > 0 && c.indexCount % 3 == 0 &&
                c.indexCount / 3 <= scene.maxTrianglesPerCluster && next + c.indexCount <= data.indices.size(),
                "Cluster ranges must partition the index buffer and respect triangle capacity.");
        require(finite(c.boundsMin) && finite(c.boundsMax), "Non-finite cluster bounds.");
        for (int axis = 0; axis < 3; ++axis) require(c.boundsMin[axis] <= c.boundsMax[axis], "Inverted cluster bounds.");
        for (uint64_t i = next; i < next + c.indexCount; ++i) {
            const auto p = mesh.vertices[data.indices[static_cast<size_t>(i)]].position;
            for (int axis = 0; axis < 3; ++axis) {
                const float tolerance = 1e-5f * std::max(1.0f, std::abs(p[axis]));
                require(p[axis] >= c.boundsMin[axis] - tolerance && p[axis] <= c.boundsMax[axis] + tolerance,
                        "Cluster bounds do not contain their geometry.");
            }
        }
        next += c.indexCount;
    }
    require(next == data.indices.size(), "Cluster ranges leave indices uncovered.");
    require(triangles(mesh.indices) == triangles(data.indices), "Cluster indices changed source triangles or winding.");
    validateMeshHierarchy(scene);
}

SceneData buildScene(MeshSource mesh, uint32_t maxTrianglesPerCluster)
{
    auto dataset = buildClusters(mesh, maxTrianglesPerCluster);
    SceneData result{std::move(mesh), std::move(dataset), maxTrianglesPerCluster, {}};
    validateScene(result);
    return result;
}

SceneData loadScene(const std::filesystem::path& path)
{
    auto extension = path.extension().u8string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (extension == ".obj") return buildScene(loadModel(path));
    if (extension == ".acr") return readScene(path);
    throw std::runtime_error("Unsupported scene file; choose .obj or .acr.");
}

void saveScene(const std::filesystem::path& path, const SceneData& scene)
{
    validateScene(scene);
    const auto vertices = static_cast<uint32_t>(scene.mesh.vertices.size());
    const auto sourceIndices = static_cast<uint32_t>(scene.mesh.indices.size());
    const auto indices = static_cast<uint32_t>(scene.dataset.indices.size());
    const auto clusters = static_cast<uint32_t>(scene.dataset.clusters.size());
    const auto version = sceneFileVersion(scene);
    const auto& h = scene.hierarchy;
    const uint32_t flags = (!h.levels.empty() && h.levels.back().maxDiameterPixels ? kDistantFootprints : 0u) |
                           (h.levelVertexAttributes ? kLevelVertexAttributes : 0u);
    const auto levels = static_cast<uint32_t>(h.levels.size()), nodes = static_cast<uint32_t>(h.nodes.size());
    const auto children = static_cast<uint32_t>(h.children.size());
    const auto coarseIndices = static_cast<uint32_t>(h.coarse.indices.size());
    const auto coarseClusters = static_cast<uint32_t>(h.coarse.clusters.size());
    const auto extraBytes =
        version == 1 ? 0 : hierarchyFileBytes(levels, nodes, children, coarseIndices, coarseClusters);
    require(fileBytes(vertices, sourceIndices, indices, clusters) + extraBytes <= kMaxFileBytes,
            "ACR exceeds 512 MiB.");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(bool(out), "Cannot create ACR output file.");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(kMagic.data(), kMagic.size());
    for (uint32_t value :
         {version, version == 1 ? kHeaderBytes : kHierarchyHeaderBytes, vertices, sourceIndices, indices, clusters,
          scene.maxTrianglesPerCluster, kVertexBytes, kClusterBytes, flags, vertices, levels, nodes, children}) {
        writeU32(out, value);
    }
    if (version == 2) { writeU32(out,coarseIndices); writeU32(out,coarseClusters); }
    for (const auto& v : scene.mesh.vertices) {
        writeVec3(out, v.position); writeVec3(out, v.normal);
        writeFloat(out, v.texcoord.x); writeFloat(out, v.texcoord.y);
    }
    for (uint32_t i : scene.mesh.indices) writeU32(out, i);
    for (uint32_t i : scene.dataset.indices) writeU32(out, i);
    for (uint32_t id : scene.mesh.positionIds) writeU32(out, id);
    for (uint32_t id = 0; id < clusters; ++id) writeCluster(out,scene.dataset.clusters[id],id);
    for (auto v : h.coarse.indices) writeU32(out,v);
    for (uint32_t id = 0; id < coarseClusters; ++id) writeCluster(out,h.coarse.clusters[id],clusters+id);
    for (const auto& l : h.levels) {
        for (auto v : {l.firstNode,l.nodeCount,l.firstCluster,l.clusterCount,l.firstIndex,l.indexCount}) writeU32(out,v);
        writeFloat(out,l.buildMs); writeU32(out,l.maxDiameterPixels);
    }
    for (const auto& n : h.nodes) {
        writeVec3(out, n.boundsMin);
        writeFloat(out, n.error);
        writeVec3(out, n.boundsMax);
        for (auto v : {n.parent, n.firstCluster, n.clusterCount, n.firstChild, n.childCount})
            writeU32(out, v);
    }
    for (auto child : h.children)
        writeU32(out, child);
    out.close();
}

namespace {
bool sameVec3(glm::vec3 a, glm::vec3 b)
{
    return std::memcmp(&a.x, &b.x, 3 * sizeof(float)) == 0;
}
std::string cacheExtension(const std::filesystem::path& path)
{
    auto extension = path.extension().u8string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return extension;
}

} // namespace

bool sameSceneData(const SceneData& a, const SceneData& b)
{
    const auto sameRecords = [](const auto& x, const auto& y) {
        return x.size() == y.size() && (x.empty() || std::memcmp(x.data(),y.data(),x.size()*sizeof(x[0])) == 0);
    };
    if (a.hierarchy.levelVertexAttributes != b.hierarchy.levelVertexAttributes ||
        !sameRecords(a.hierarchy.levels,b.hierarchy.levels) || !sameRecords(a.hierarchy.nodes,b.hierarchy.nodes) ||
        a.hierarchy.children != b.hierarchy.children || a.hierarchy.coarse.indices != b.hierarchy.coarse.indices ||
        a.hierarchy.coarse.clusters.size() != b.hierarchy.coarse.clusters.size()) return false;
    if (a.maxTrianglesPerCluster != b.maxTrianglesPerCluster ||
        a.mesh.indices != b.mesh.indices || a.mesh.positionIds != b.mesh.positionIds ||
        a.dataset.indices != b.dataset.indices || a.mesh.vertices.size() != b.mesh.vertices.size() ||
        a.dataset.clusters.size() != b.dataset.clusters.size()) return false;
    for (size_t i = 0; i < a.mesh.vertices.size(); ++i) {
        const auto& x = a.mesh.vertices[i];
        const auto& y = b.mesh.vertices[i];
        if (!sameVec3(x.position, y.position) || !sameVec3(x.normal, y.normal) ||
            std::memcmp(&x.texcoord.x, &y.texcoord.x, 2 * sizeof(float)) != 0) return false;
    }
    for (uint32_t i = 0; i < a.dataset.clusters.size() + a.hierarchy.coarse.clusters.size(); ++i) {
        const auto& x = sceneCluster(a,i);
        const auto& y = sceneCluster(b,i);
        if (x.firstIndex != y.firstIndex || x.indexCount != y.indexCount ||
            !sameVec3(x.boundsMin, y.boundsMin) || !sameVec3(x.boundsMax, y.boundsMax)) return false;
    }
    return true;
}

SceneSaveResult saveSceneVerified(const std::filesystem::path& path, const SceneData& scene)
{
    // Check before opening/truncating: verification loads by extension, and an OBJ
    // source must never be overwritten with a binary cache under the wrong name.
    if (cacheExtension(path) != ".acr") throw std::runtime_error("Save the scene with an .acr extension.");
    SceneSaveResult result;
    result.path = std::filesystem::absolute(path).lexically_normal();
    PendingSave pending(result.path, "scene.acr");
    saveScene(pending.file, scene);
    const auto restored = loadScene(pending.file);
    if (!sameSceneData(scene, restored)) {
        throw std::runtime_error("Saved ACR does not match the source geometry, clusters or hierarchy.");
    }
    std::filesystem::rename(pending.file,result.path);
    result.fileBytes = std::filesystem::file_size(result.path);
    return result;
}
