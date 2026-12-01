#pragma once

#include "GpuLodSelection.h"
#include "Tessellation.h"

#include <vulkan/vulkan.h>

#include <array>
#include <memory>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

struct GLFWwindow;
struct ClusterDataset;
struct ImDrawData;
struct MeshSource;
class OrbitCamera;
class HiZOcclusion;
class ShadowMap;
class HeightMap;
struct ShadowSettings;

struct TeamGpuTimings {
    enum Pass : uint32_t { Shadow, Selection, DepthPyramid, Occlusion, Main, PassCount };
    std::optional<double> frameMs;
    std::array<std::optional<double>, PassCount> passMs{};
};

class VulkanRenderer {
public:
    VulkanRenderer();
    ~VulkanRenderer();

    VulkanRenderer(const VulkanRenderer&) = delete;
    VulkanRenderer& operator=(const VulkanRenderer&) = delete;

    void initialize(GLFWwindow* window);
    void uploadScene(const PackedLodScene& scene);
    bool prepareFrame(GLFWwindow* window);
    // A skipped swapchain acquisition produces no new statistics or timestamps.
    bool drawFrame(const OrbitCamera& camera, const LodSettings& lod, MeshColorMode colorMode,
                   bool wireframe, const ShadowSettings& shadow, const TessellationSettings& tessellation, ImDrawData* ui);
    bool supportsWireframe() const { return wireframeSupported_; }
    const LodStats& lodStats() const { return lodSelection_->stats(); }
    const LodStats& shadowStats() const;
    uint32_t depthMipCount() const;
    bool supportsTessellation() const { return tessellationSupported_; }
    uint64_t renderedTriangles() const { return renderedTriangles_; }
    bool supportsGpuTiming() const { return timestampPool_ != VK_NULL_HANDLE; }
    const TeamGpuTimings& gpuTimings() const { return timings_; }
    const std::string& gpuName() const { return gpuName_; }
    VkExtent2D framebufferExtent() const { return extent_; }
    void loadHeightMap(const std::filesystem::path& path);
    const HeightMap& heightMap() const { return *heightMap_; }

private:
    // The GPU regression reads the actual color/depth attachments before presentation.
    friend class TeamFrameProbe;
    std::function<void(VkCommandBuffer, VkImage)> captureFrame_;
    struct Buffer {
        VkBuffer handle = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };

    struct SwapchainImage {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        VkSemaphore renderFinished = VK_NULL_HANDLE;
    };

    void createInstance();
    void createDevice();
    void createFrameResources();
    void markPassEnd(TeamGpuTimings::Pass pass);
    void readGpuTimings();
    Buffer createMeshBuffer(const MeshSource& mesh);
    VkDeviceMemory allocateMemory(const VkMemoryRequirements& requirements, VkMemoryPropertyFlags properties);
    void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties);
    void destroyBuffer(const Buffer& buffer);
    void selectDepthFormat();
    void createDepthResources();
    void recreateSwapchain(int width, int height);
    void createRenderPass();
    void createPipeline();
    void destroySwapchain();
    void initializeUi(uint32_t minImageCount, uint32_t imageCount);
    void shutdownUi();
    void recordDraw(uint32_t imageIndex, const OrbitCamera& camera, const LodSettings& lod,
                    MeshColorMode colorMode, bool wireframe, const ShadowSettings& shadow,
                    const TessellationSettings& tessellation, ImDrawData* ui);

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice gpu_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t graphicsFamily_ = 0;
    uint32_t presentFamily_ = 0;
    VkQueue graphicsQueue_ = VK_NULL_HANDLE;
    VkQueue presentQueue_ = VK_NULL_HANDLE;

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat colorFormat_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{};
    std::vector<SwapchainImage> swapchainImages_;
    VkRenderPass renderPass_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkPipeline wireframePipeline_ = VK_NULL_HANDLE;
    VkPipeline boundsPipeline_ = VK_NULL_HANDLE;
    VkPipeline groundPipeline_ = VK_NULL_HANDLE;
    VkPipeline tessellationPipeline_ = VK_NULL_HANDLE;
    VkPipeline tessellationWireframePipeline_ = VK_NULL_HANDLE;
    bool wireframeSupported_ = false;
    bool tessellationSupported_ = false;
    VkShaderStageFlags drawShaderStages_ = VK_SHADER_STAGE_VERTEX_BIT;
    VkQueryPool triangleQuery_ = VK_NULL_HANDLE;
    uint64_t renderedTriangles_ = 0;
    bool triangleQueryPending_ = false;
    VkQueryPool timestampPool_ = VK_NULL_HANDLE;
    uint32_t timestampValidBits_ = 0;
    double timestampPeriodNs_ = 0;
    uint32_t timestampCount_ = 0;
    std::array<uint32_t, TeamGpuTimings::PassCount> passEndQueries_{};
    TeamGpuTimings timings_;
    std::string gpuName_;
    uint32_t uiImageCount_ = 0;
    uint32_t uiMinImageCount_ = 0;
    int framebufferWidth_ = 0;
    int framebufferHeight_ = 0;
    bool rebuildSwapchain_ = true;

    VkFormat depthFormat_ = VK_FORMAT_UNDEFINED;
    VkImage depthImage_ = VK_NULL_HANDLE;
    VkDeviceMemory depthMemory_ = VK_NULL_HANDLE;
    VkImageView depthView_ = VK_NULL_HANDLE;

    Buffer meshBuffer_;
    std::unique_ptr<GpuLodSelection> lodSelection_;
    VkDescriptorSetLayout selectionLayout_ = VK_NULL_HANDLE;
    std::unique_ptr<HiZOcclusion> hiZ_;
    std::unique_ptr<ShadowMap> shadow_;
    std::unique_ptr<HeightMap> heightMap_;
    CameraView selectionView_{};
    glm::vec4 modelCenterRadius_{};
    uint32_t maxIndirectDrawCount_ = 1;
    VkDeviceSize indexOffset_ = 0;

    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer_ = VK_NULL_HANDLE;
    VkSemaphore imageAvailable_ = VK_NULL_HANDLE;
    VkFence frameFence_ = VK_NULL_HANDLE;
};
