#pragma once

#include "MeshSource.h"
#include "VulkanHelpers.h"
#include "OrbitCamera.h"

#include <vulkan/vulkan.h>
#include <glm/vec4.hpp>

#include <array>

enum class LodMode {
    Manual,
    Distance,
    GpuLocal
};

enum class MeshColorMode {
    Shaded,
    Cluster,
    Group,
    Lod
};

struct LodSettings {
    LodMode mode = LodMode::Manual;
    uint32_t level = 0;
    float pixelError = 8.0f;
    bool frustumCulling = false;
    bool frozen = false;
    bool showBounds = false;
    bool hiZCulling = false;
    bool testWall = false;
    int depthView = 0;
    int depthMip = 0;
    bool hideFrozenWall = false;
    float wallScale = 1.0f;
    float boundsPadding = 0.0f;
    bool hierarchyCulling = false;
};

struct LodStats {
    uint32_t clusters = 0;
    uint32_t triangles = 0;
    std::array<uint32_t, 8> levels{};
    uint32_t occluded = 0;
    uint32_t parentsTested = 0;
    uint32_t parentsRejected = 0;
    uint32_t parentTestsSkipped = 0;
    uint32_t frustumTestsSkipped = 0;
    uint32_t occlusionTestsSkipped = 0;
};

struct HierarchyNodeRange {
    uint32_t first = 0;
    uint32_t count = 0;
};

struct alignas(16) GpuLodNode {
    glm::vec4 minimumError;
    glm::vec4 maximum;
    glm::uvec4 links;
};

struct alignas(16) GpuCluster {
    glm::uvec4 geometry;
    glm::uvec4 colors;
    glm::vec4 boundsMin;
    glm::vec4 boundsMax;
    glm::vec4 translation{0.0f};
};

struct PackedLodScene {
    MeshSource mesh;
    std::vector<GpuLodNode> nodes;
    std::vector<GpuCluster> clusters;
    glm::vec4 centerRadius;
    uint32_t levelCount = 0;
    glm::vec4 modelCenterRadius{0.0f};
};

class GpuLodSelection {
public:
    GpuLodSelection() = default;
    ~GpuLodSelection();
    GpuLodSelection(const GpuLodSelection&) = delete;
    GpuLodSelection& operator=(const GpuLodSelection&) = delete;

    static VkDescriptorSetLayout createDescriptorLayout(VkDevice device);
    void initialize(VkPhysicalDevice gpu, VkDevice device, VkDescriptorSetLayout sharedLayout = VK_NULL_HANDLE);
    void upload(const PackedLodScene& scene);
    void record(VkCommandBuffer commands, const CameraView& camera, const LodSettings& settings);
    void draw(VkCommandBuffer commands, uint32_t maxDrawCount) const;
    // Both visibility shaders end their push constants with the same traversal parameters.
    void dispatchVisibility(VkCommandBuffer commands, VkPipelineLayout layout, uint32_t pushOffset,
                            bool hierarchy, float boundsPadding) const;
    void readStats();
    VkDescriptorSetLayout descriptorLayout() const { return descriptorLayout_; }
    VkDescriptorSet descriptorSet() const { return descriptorSet_; }
    uint32_t commandCount() const { return clusterCount_; }
    uint32_t levelCount() const { return levelCount_; }
    const LodStats& stats() const { return stats_; }
    bool hasResult() const { return hasResult_; }

private:
    VkPhysicalDevice gpu_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    std::array<vkutil::Buffer, 4> buffers_{};
    glm::vec4 centerRadius_{};
    uint32_t clusterCount_ = 0;
    uint32_t levelCount_ = 0;
    uint32_t maxDispatchGroups_ = 1;
    std::array<HierarchyNodeRange, 8> parentRanges_{};
    LodStats stats_;
    bool hasResult_ = false;
    bool ownsDescriptorLayout_ = false;
};
