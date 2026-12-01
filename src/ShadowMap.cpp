#include "ShadowMap.h"

#include <glm/gtc/matrix_transform.hpp>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

constexpr uint32_t kResolution = 2048;

struct ShadowData {
    glm::mat4 lightMatrix;
    glm::vec4 lightDirectionEnabled;
    glm::vec4 sampling;
};

static_assert(sizeof(ShadowData) == 96);

void check(VkResult result, const char* operation)
{
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed (VkResult " + std::to_string(result) + ")");
}

}

ShadowMap::~ShadowMap()
{
    if (!device_) return;
    vkDestroyDescriptorPool(device_, pool_, nullptr);
    vkDestroyDescriptorSetLayout(device_, layout_, nullptr);
    if (mapped_) vkUnmapMemory(device_, memory_);
    vkDestroyBuffer(device_, uniform_, nullptr);
    vkFreeMemory(device_, memory_, nullptr);
}

void ShadowMap::initialize(VkPhysicalDevice gpu, VkDevice device, VkDescriptorSetLayout selectionLayout, bool tessellationSupported, VkDescriptorSetLayout heightLayout)
{
    device_ = device;
    selection_.initialize(gpu, device, selectionLayout);
    depth_.initialize(gpu, device, selectionLayout, tessellationSupported, heightLayout);
    depth_.prepare({kResolution, kResolution});
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout.bindingCount = 2;
    layout.pBindings = bindings;
    check(vkCreateDescriptorSetLayout(device_, &layout, nullptr, &layout_), "vkCreateDescriptorSetLayout(shadow)");
    const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 1;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    check(vkCreateDescriptorPool(device_, &pool, nullptr, &pool_), "vkCreateDescriptorPool(shadow)");
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = pool_;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &layout_;
    check(vkAllocateDescriptorSets(device_, &allocate, &set_), "vkAllocateDescriptorSets(shadow)");
    VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer.size = sizeof(ShadowData);
    buffer.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    check(vkCreateBuffer(device_, &buffer, nullptr, &uniform_), "vkCreateBuffer(shadow)");
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(device_, uniform_, &requirements);
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
    const VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = 0;
    while (type < memory.memoryTypeCount && (!(requirements.memoryTypeBits & (1u << type)) ||
           (memory.memoryTypes[type].propertyFlags & flags) != flags)) ++type;
    if (type == memory.memoryTypeCount) throw std::runtime_error("No coherent memory for shadow parameters.");
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = type;
    check(vkAllocateMemory(device_, &allocation, nullptr, &memory_), "vkAllocateMemory(shadow)");
    check(vkBindBufferMemory(device_, uniform_, memory_, 0), "vkBindBufferMemory(shadow)");
    check(vkMapMemory(device_, memory_, 0, sizeof(ShadowData), 0, &mapped_), "vkMapMemory(shadow)");
    const VkDescriptorBufferInfo bufferInfo{uniform_, 0, sizeof(ShadowData)};
    const VkDescriptorImageInfo image{depth_.sampler(), depth_.depthView(), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set_;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = sizes[i].type;
    }
    writes[0].pBufferInfo = &bufferInfo;
    writes[1].pImageInfo = &image;
    vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);
}

void ShadowMap::setScene(const PackedLodScene& scene, float groundHeight)
{
    selection_.upload(scene);
    centerRadius_ = scene.centerRadius;
    groundHeight_ = groundHeight;
    baseGroundHeight_ = groundHeight;
    modelCenterRadius_ = scene.modelCenterRadius.w > 0 ? scene.modelCenterRadius : scene.centerRadius;
    depth_.setScene(scene.centerRadius, modelCenterRadius_);
}

bool ShadowMap::record(VkCommandBuffer commands, VkBuffer mesh, VkDeviceSize indexOffset,
                        const ShadowSettings& settings, bool wall, float wallScale, uint32_t maxDrawCount,
                        const TessellationSettings& tessellation)
{
    const float azimuth = glm::radians(settings.azimuth);
    const float elevation = glm::radians(settings.elevation);
    const glm::vec3 light{std::cos(elevation) * std::sin(azimuth), std::sin(elevation), std::cos(elevation) * std::cos(azimuth)};
    const float radius = centerRadius_.w;
    const float padding = tessellation.maxDisplacement(modelCenterRadius_.w);
    groundHeight_ = baseGroundHeight_ - padding;
    const glm::vec3 center(centerRadius_);
    const auto eye = center + light * radius * 4.0f;
    const float halfSize = settings.range * radius;
    auto projection = glm::orthoRH_ZO(-halfSize, halfSize, -halfSize, halfSize, 0.1f * radius, 8.0f * radius);
    projection[1][1] *= -1;
    const auto matrix = projection * glm::lookAtRH(eye, center, glm::vec3(0, 1, 0));
    const ShadowData data{matrix, glm::vec4(light, settings.enabled ? 1.0f : 0.0f),
                           {1.0f / kResolution, 0.0015f, 0.004f, 0}};
    std::memcpy(mapped_, &data, sizeof(data));
    if (settings.enabled || settings.showMap || !depth_.hasDepth()) {
        const CameraView view{matrix, eye, radius * 0.1f, -light, kResolution / (2.0f * halfSize), true};
        LodSettings lod;
        lod.mode = settings.lod ? LodMode::GpuLocal : LodMode::Manual;
        lod.pixelError = settings.pixelError;
        lod.frustumCulling = settings.frustumCulling;
        lod.boundsPadding = padding;
        selection_.record(commands, view, lod);
        depth_.setWallScale(wallScale);
        depth_.build(commands, {kResolution, kResolution}, view, mesh, indexOffset, selection_, maxDrawCount,
                      wall, settings.ground, groundHeight_, 0, false, tessellation);
        return true;
    }
    return false;
}
