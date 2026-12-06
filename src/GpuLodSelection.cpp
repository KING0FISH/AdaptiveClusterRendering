#include "VulkanHelpers.h"
#include "GpuLodSelection.h"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using vkutil::check;

constexpr uint32_t kNoParent = std::numeric_limits<uint32_t>::max();
constexpr uint32_t kSelectionShader[] = {
#include "lod_select.comp.inc"
};

struct SelectionParams {
    glm::vec4 eyeNear;
    glm::vec4 forwardScale;
    glm::vec4 centerRadius;
    glm::uvec4 options;
    glm::vec4 thresholds;
    glm::vec4 rightTangent;
    glm::vec4 upTangent;
};

struct VisibilityParams {
    float boundsPadding;
    uint32_t hierarchy;
    HierarchyNodeRange nodeRange;
};

// Slot order groups internal nodes by level. Visibility is addressed by the original node ID.
struct NodeWork {
    uint32_t scheduledId;
    uint32_t rejected;
};

static_assert(sizeof(GpuLodNode) == 48);
static_assert(sizeof(GpuCluster) == 80);
static_assert(sizeof(SelectionParams) == 112 && sizeof(VisibilityParams) == 16);
static_assert(sizeof(LodStats) == 64 && sizeof(NodeWork) == 8);
static_assert(sizeof(VkDrawIndexedIndirectCommand) == 20);

}

GpuLodSelection::~GpuLodSelection()
{
    if (device_ == VK_NULL_HANDLE) return;
    vkDestroyPipeline(device_, pipeline_, nullptr);
    vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
    vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
    if (ownsDescriptorLayout_) vkDestroyDescriptorSetLayout(device_, descriptorLayout_, nullptr);
    for (auto& buffer : buffers_) vkutil::destroyBuffer(device_, buffer);
}

VkDescriptorSetLayout GpuLodSelection::createDescriptorLayout(VkDevice device)
{
    VkDescriptorSetLayoutBinding bindings[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[1].stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
    bindings[2].stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
    VkDescriptorSetLayoutCreateInfo layout{};
    layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout.bindingCount = 4;
    layout.pBindings = bindings;
    VkDescriptorSetLayout result;
    check(vkCreateDescriptorSetLayout(device, &layout, nullptr, &result), "vkCreateDescriptorSetLayout");
    return result;
}

void GpuLodSelection::initialize(VkPhysicalDevice gpu, VkDevice device, VkDescriptorSetLayout sharedLayout)
{
    gpu_ = gpu;
    device_ = device;
    ownsDescriptorLayout_ = sharedLayout == VK_NULL_HANDLE;
    descriptorLayout_ = ownsDescriptorLayout_ ? createDescriptorLayout(device_) : sharedLayout;

    const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool.maxSets = 1;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &poolSize;
    check(vkCreateDescriptorPool(device_, &pool, nullptr, &descriptorPool_), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate.descriptorPool = descriptorPool_;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &descriptorLayout_;
    check(vkAllocateDescriptorSets(device_, &allocate, &descriptorSet_), "vkAllocateDescriptorSets");

    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SelectionParams) + sizeof(VisibilityParams)};
    VkPipelineLayoutCreateInfo pipelineLayout{};
    pipelineLayout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayout.setLayoutCount = 1;
    pipelineLayout.pSetLayouts = &descriptorLayout_;
    pipelineLayout.pushConstantRangeCount = 1;
    pipelineLayout.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(device_, &pipelineLayout, nullptr, &pipelineLayout_), "vkCreatePipelineLayout");
    pipeline_ = vkutil::createComputePipeline(device_, kSelectionShader, sizeof(kSelectionShader), pipelineLayout_);
}

void GpuLodSelection::upload(const PackedLodScene& scene)
{
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(gpu_, &properties);
    if (!scene.levelCount || scene.levelCount > parentRanges_.size())
        throw std::invalid_argument("Invalid GPU hierarchy level count.");
    const bool hasParents = scene.levelCount > 1;
    const VkDeviceSize sizes[] = {scene.nodes.size() * sizeof(GpuLodNode), scene.clusters.size() * sizeof(GpuCluster),
                                 scene.clusters.size() * sizeof(VkDrawIndexedIndirectCommand),
                                 sizeof(LodStats) + (hasParents ? scene.nodes.size() * sizeof(NodeWork) : 0)};
    for (auto size : sizes)
        if (size == 0 || size > properties.limits.maxStorageBufferRange)
            throw std::runtime_error("LOD data exceeds the device's storage buffer range.");
    if ((scene.clusters.size() + 63) / 64 > uint64_t(properties.limits.maxComputeWorkGroupCount[0]) * properties.limits.maxComputeWorkGroupCount[1])
        throw std::runtime_error("LOD dispatch exceeds the device's group-count limit.");
    std::array<HierarchyNodeRange, 8> ranges{};
    for (const auto& node : scene.nodes) {
        const auto level = node.links.w;
        const auto parent = node.links.x;
        if (level >= scene.levelCount || (parent != kNoParent &&
            (parent >= scene.nodes.size() || scene.nodes[parent].links.w != level + 1)))
            throw std::invalid_argument("Invalid parent in the GPU hierarchy.");
        if (level > 0) ++ranges[level].count;
    }
    for (uint32_t level = 1; level < scene.levelCount; ++level) {
        ranges[level].first = ranges[level - 1].first + ranges[level - 1].count;
        if ((ranges[level].count + 63ull) / 64 > uint64_t(properties.limits.maxComputeWorkGroupCount[0]) * properties.limits.maxComputeWorkGroupCount[1])
            throw std::runtime_error("Hierarchy dispatch exceeds the device's group-count limit.");
    }
    std::array<vkutil::Buffer, 4> replacement{};
    try {
        replacement[0] = vkutil::createBuffer(gpu_, device_, sizes[0], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        replacement[1] = vkutil::createBuffer(gpu_, device_, sizes[1], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        replacement[2] = vkutil::createBuffer(gpu_, device_, sizes[2], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        replacement[3] = vkutil::createBuffer(gpu_, device_, sizes[3], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        std::memcpy(replacement[0].mapped, scene.nodes.data(), size_t(sizes[0]));
        std::memcpy(replacement[1].mapped, scene.clusters.data(), size_t(sizes[1]));
        std::memset(replacement[3].mapped, 0, sizeof(LodStats));
        if (hasParents) {
            auto* work = reinterpret_cast<NodeWork*>(static_cast<char*>(replacement[3].mapped) + sizeof(LodStats));
            std::array<uint32_t, 8> written{};
            for (uint32_t id = 0; id < scene.nodes.size(); ++id) {
                const uint32_t level = scene.nodes[id].links.w;
                if (level > 0) work[ranges[level].first + written[level]++].scheduledId = id;
            }
        }
    } catch (...) {
        for (auto& buffer : replacement) vkutil::destroyBuffer(device_, buffer);
        throw;
    }
    VkDescriptorBufferInfo infos[4]{};
    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        infos[i] = {replacement[i].handle, 0, sizes[i]};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descriptorSet_;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, 4, writes, 0, nullptr);
    for (auto& buffer : buffers_) vkutil::destroyBuffer(device_, buffer);
    buffers_ = replacement;
    centerRadius_ = scene.modelCenterRadius.w > 0 ? scene.modelCenterRadius : scene.centerRadius;
    maxDispatchGroups_ = properties.limits.maxComputeWorkGroupCount[0];
    clusterCount_ = uint32_t(scene.clusters.size());
    levelCount_ = scene.levelCount;
    parentRanges_ = ranges;
    stats_ = {};
    hasResult_ = false;
}

void GpuLodSelection::dispatchVisibility(VkCommandBuffer commands, VkPipelineLayout layout, uint32_t pushOffset,
                                         bool hierarchy, float boundsPadding) const
{
    const auto dispatch = [&](uint32_t count) {
        const uint32_t groups = uint32_t((uint64_t(count) + 63) / 64);
        const uint32_t width = std::min(groups, maxDispatchGroups_);
        vkCmdDispatch(commands, width, (groups + width - 1) / width, 1);
    };
    VisibilityParams traversal{boundsPadding, hierarchy && levelCount_ > 1 ? 1u : 0u, {}};
    if (traversal.hierarchy) {
        VkMemoryBarrier betweenLevels{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        betweenLevels.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        betweenLevels.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        for (uint32_t level = levelCount_ - 1; level > 0; --level) {
            traversal.nodeRange = parentRanges_[level];
            if (traversal.nodeRange.count == 0) continue;
            vkCmdPushConstants(commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, pushOffset, sizeof(traversal), &traversal);
            dispatch(traversal.nodeRange.count);
            vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &betweenLevels, 0, nullptr, 0, nullptr);
        }
    }
    traversal.nodeRange = {};
    vkCmdPushConstants(commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, pushOffset, sizeof(traversal), &traversal);
    dispatch(clusterCount_);
}

void GpuLodSelection::record(VkCommandBuffer commands, const CameraView& camera, const LodSettings& settings)
{
    if (settings.frozen && hasResult_) return;
    if (!std::isfinite(settings.pixelError) || settings.pixelError <= 0)
        throw std::invalid_argument("Pixel error must be positive and finite.");
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    vkCmdFillBuffer(commands, buffers_[3].handle, 0, sizeof(LodStats), 0);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);

    SelectionParams params{glm::vec4(camera.eye, camera.nearPlane), glm::vec4(camera.forward, camera.pixelScale),
                           centerRadius_, {uint32_t(settings.mode), std::min(settings.level, levelCount_ - 1),
                                           clusterCount_, levelCount_},
                           glm::vec4(settings.pixelError, settings.frustumCulling || settings.hierarchyCulling ? 1.0f : 0.0f,
                                     0, camera.orthographic ? 1.0f : 0.0f), {}, {}};
    const auto& matrix = camera.viewProjection;
    const glm::vec3 right{matrix[0][0], matrix[1][0], matrix[2][0]};
    const glm::vec3 up{matrix[0][1], matrix[1][1], matrix[2][1]};
    const glm::vec4 farPlane = glm::vec4(matrix[0][3], matrix[1][3], matrix[2][3], matrix[3][3])
                             - glm::vec4(matrix[0][2], matrix[1][2], matrix[2][2], matrix[3][2]);
    params.rightTangent = glm::vec4(right / glm::length(right), 1.0f / glm::length(right));
    params.upTangent = glm::vec4(up / glm::length(up), 1.0f / glm::length(up));
    params.thresholds.z = glm::dot(farPlane, glm::vec4(camera.eye, 1)) / glm::length(glm::vec3(farPlane));
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0, 1, &descriptorSet_, 0, nullptr);
    vkCmdPushConstants(commands, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
    dispatchVisibility(commands, pipelineLayout_, sizeof(params), settings.hierarchyCulling, settings.boundsPadding);

    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    hasResult_ = true;
}

void GpuLodSelection::readStats()
{
    if (buffers_[3].mapped) std::memcpy(&stats_, buffers_[3].mapped, sizeof(stats_));
}

void GpuLodSelection::draw(VkCommandBuffer commands, uint32_t maxDrawCount) const
{
    for (uint32_t first = 0; first < clusterCount_;) {
        const uint32_t count = std::min(maxDrawCount, clusterCount_ - first);
        vkCmdDrawIndexedIndirect(commands, buffers_[2].handle, VkDeviceSize(first) * sizeof(VkDrawIndexedIndirectCommand),
                                 count, sizeof(VkDrawIndexedIndirectCommand));
        first += count;
    }
}
