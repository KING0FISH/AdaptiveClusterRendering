#pragma once

#include "HiZOcclusion.h"

struct ShadowSettings {
    bool enabled = false;
    bool ground = true;
    bool showMap = false;
    float azimuth = 45.0f;
    float elevation = 45.0f;
    bool lod = false;
    bool frustumCulling = false;
    float pixelError = 8.0f;
    float range = 3.5f;
};

class ShadowMap {
public:
    ~ShadowMap();
    void initialize(VkPhysicalDevice gpu, VkDevice device, VkDescriptorSetLayout selectionLayout, bool tessellationSupported = false,
                    VkDescriptorSetLayout heightLayout = VK_NULL_HANDLE);
    void setHeightMap(VkDescriptorSet set) { depth_.setHeightMap(set); }
    void createDisplayPipelines(VkRenderPass pass) { depth_.createDisplayPipelines(pass); }
    void setScene(const PackedLodScene& scene, float groundHeight);
    // Returns true when this frame renders the light's depth map.
    bool record(VkCommandBuffer commands, VkBuffer mesh, VkDeviceSize indexOffset,
                const ShadowSettings& settings, bool wall, float wallScale, uint32_t maxDrawCount = 1,
                const TessellationSettings& tessellation = {});
    void readStats() { selection_.readStats(); }
    const LodStats& stats() const { return selection_.stats(); }
    void drawMap(VkCommandBuffer commands, VkExtent2D extent) { depth_.drawDepth(commands, 0, extent, true); }
    VkDescriptorSetLayout descriptorLayout() const { return layout_; }
    VkDescriptorSet descriptorSet() const { return set_; }
    glm::vec4 centerRadius() const { return centerRadius_; }
    float groundHeight() const { return groundHeight_; }

private:
    HiZOcclusion depth_;
    GpuLodSelection selection_;
    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    VkBuffer uniform_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    void* mapped_ = nullptr;
    glm::vec4 centerRadius_{};
    glm::vec4 modelCenterRadius_{};
    float groundHeight_ = 0.0f;
    float baseGroundHeight_ = 0.0f;
};
