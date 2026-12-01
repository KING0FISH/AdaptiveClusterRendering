#pragma once

#include "GpuLodSelection.h"
#include "Tessellation.h"

class HiZOcclusion {
public:
    ~HiZOcclusion();
    void initialize(VkPhysicalDevice gpu, VkDevice device, VkDescriptorSetLayout selectionLayout, bool tessellationSupported = false,
                    VkDescriptorSetLayout heightLayout = VK_NULL_HANDLE);
    void setHeightMap(VkDescriptorSet set) { heightSet_ = set; }
    void createDisplayPipelines(VkRenderPass renderPass);
    void setScene(glm::vec4 centerRadius, glm::vec4 modelCenterRadius = {});
    void setWallScale(float scale) { wallScale_ = scale; }
    void invalidate() { valid_ = false; }
    bool hasDepth() const { return valid_; }
    uint32_t mipCount() const { return mipCount_; }
    void prepare(VkExtent2D extent) { resize(extent); }
    VkImageView depthView() const { return depth_.view; }
    VkSampler sampler() const { return sampler_; }
    void build(VkCommandBuffer commands, VkExtent2D extent, const CameraView& camera,
               VkBuffer mesh, VkDeviceSize indexOffset, const GpuLodSelection& selection,
               uint32_t maxDrawCount, bool wall, bool ground = false, float groundHeight = 0.0f,
               uint32_t fullIndexCount = 0, bool buildPyramid = true, const TessellationSettings& tessellation = {});
    void cull(VkCommandBuffer commands, const GpuLodSelection& selection, float boundsPadding, bool hierarchy);
    void drawWall(VkCommandBuffer commands, const CameraView& camera);
    void drawDepth(VkCommandBuffer commands, int mip, VkExtent2D displayExtent, bool rawDepth = false);

private:
    struct Image {
        VkImage handle = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };
    Image createImage(VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect, uint32_t levels);
    VkImageView createView(VkImage image, VkFormat format, VkImageAspectFlags aspect, uint32_t first, uint32_t count);
    void destroyImages();
    void resize(VkExtent2D extent);
    VkPipeline createCompute(const uint32_t* code, size_t size, VkPipelineLayout layout);
    VkPipeline createGraphics(const uint32_t* vertexCode, size_t vertexSize,
                              const uint32_t* fragmentCode, size_t fragmentSize,
                              VkPipelineLayout layout, VkRenderPass pass, bool vertexInput, bool color, bool depth, bool tessellation = false);

    VkPhysicalDevice gpu_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkRenderPass depthPass_ = VK_NULL_HANDLE;
    VkFramebuffer framebuffer_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout reduceLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout sampleLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet sampleSet_ = VK_NULL_HANDLE;
    VkDescriptorSet depthSet_ = VK_NULL_HANDLE;
    VkDescriptorSet heightSet_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> reduceSets_;
    VkPipelineLayout geometryLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout reducePipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout cullLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout displayLayout_ = VK_NULL_HANDLE;
    VkPipeline depthPipeline_ = VK_NULL_HANDLE;
    VkPipeline wallDepthPipeline_ = VK_NULL_HANDLE;
    VkPipeline groundDepthPipeline_ = VK_NULL_HANDLE;
    VkPipeline tessellationDepthPipeline_ = VK_NULL_HANDLE;
    VkShaderStageFlags geometryStages_ = VK_SHADER_STAGE_VERTEX_BIT;
    VkPipeline wallPipeline_ = VK_NULL_HANDLE;
    VkPipeline displayPipeline_ = VK_NULL_HANDLE;
    VkPipeline reducePipeline_ = VK_NULL_HANDLE;
    VkPipeline cullPipeline_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    Image depth_;
    Image pyramid_;
    std::vector<VkImageView> mipViews_;
    VkExtent2D extent_{};
    uint32_t mipCount_ = 0;
    glm::vec4 centerRadius_{};
    glm::vec4 modelCenterRadius_{};
    float wallScale_ = 1.0f;
    CameraView camera_{};
    bool valid_ = false;
    bool pyramidInitialized_ = false;
};
