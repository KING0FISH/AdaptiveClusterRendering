#include "VulkanHelpers.h"
#include "VulkanRenderer.h"
#include "HeightMap.h"

#include "ClusterBuilder.h"
#include "HiZOcclusion.h"
#include "ShadowMap.h"
#include "MeshSource.h"
#include "OrbitCamera.h"

#include <GLFW/glfw3.h>
#include <glm/common.hpp>
#include <glm/vec4.hpp>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

using vkutil::check;

constexpr uint32_t kVulkanVersion = VK_API_VERSION_1_2;
constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
constexpr uint32_t kInvalidFamily = std::numeric_limits<uint32_t>::max();
constexpr uint64_t kWaitForever = std::numeric_limits<uint64_t>::max();
constexpr uint64_t kAcquireTimeoutNs = 100'000'000;

static_assert(std::is_standard_layout_v<Vertex> && std::is_trivially_copyable_v<Vertex>);
static_assert(sizeof(glm::mat4) == 16 * sizeof(float));
static_assert(sizeof(glm::vec4) == 4 * sizeof(float));

constexpr uint32_t kVertexShader[] = {
#include "mesh.vert.inc"
};
constexpr uint32_t kFragmentShader[] = {
#include "mesh.frag.inc"
};
constexpr uint32_t kBoundsVertexShader[] = {
#include "bounds.vert.inc"
};
constexpr uint32_t kBoundsFragmentShader[] = {
#include "bounds.frag.inc"
};
constexpr uint32_t kGroundShader[] = {
#include "ground.vert.inc"
};
constexpr uint32_t kTessellationControlShader[] = {
#include "mesh.tesc.inc"
};
constexpr uint32_t kTessellationEvaluationShader[] = {
#include "mesh.tese.inc"
};

VKAPI_ATTR VkBool32 VKAPI_CALL printValidationMessage(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* message, void*)
{
    const char* level = severity == VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? "error" : "warning";
    std::cerr << "Vulkan validation " << level << ": " << message->pMessage << '\n';
    return VK_FALSE;
}

} // namespace

VulkanRenderer::VulkanRenderer() = default;

uint32_t VulkanRenderer::depthMipCount() const
{
    return hiZ_->mipCount();
}

const LodStats& VulkanRenderer::shadowStats() const
{
    return shadow_->stats();
}

VulkanRenderer::~VulkanRenderer()
{
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        hiZ_.reset();
        shutdownUi();
        destroySwapchain();
        destroyPipelines();
        vkDestroyQueryPool(device_, triangleQuery_, nullptr);
        vkDestroyQueryPool(device_, timestampPool_, nullptr);
        vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
        shadow_.reset();
        heightMap_.reset();
        lodSelection_.reset();
        vkDestroyDescriptorSetLayout(device_, selectionLayout_, nullptr);
        vkDestroyRenderPass(device_, renderPass_, nullptr);
        vkDestroyFence(device_, frameFence_, nullptr);
        vkDestroySemaphore(device_, imageAvailable_, nullptr);
        vkDestroyCommandPool(device_, commandPool_, nullptr);
        vkutil::destroyBuffer(device_, meshBuffer_);
        vkDestroyDevice(device_, nullptr);
    }
    if (surface_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
    }
    if (debugMessenger_ != VK_NULL_HANDLE) {
        auto destroyMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        destroyMessenger(instance_, debugMessenger_, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
    }
}

void VulkanRenderer::initialize(GLFWwindow* window)
{
    createInstance();
    check(glfwCreateWindowSurface(instance_, window, nullptr, &surface_), "glfwCreateWindowSurface");
    createDevice();
    selectionLayout_ = GpuLodSelection::createDescriptorLayout(device_);
    lodSelection_ = std::make_unique<GpuLodSelection>();
    lodSelection_->initialize(gpu_, device_, selectionLayout_);
    heightMap_ = std::make_unique<HeightMap>();
    heightMap_->initialize(gpu_, device_, graphicsQueue_, graphicsFamily_);
    selectDepthFormat();
    shadow_ = std::make_unique<ShadowMap>();
    shadow_->initialize(gpu_, device_, selectionLayout_, tessellationSupported_, heightMap_->layout());
    shadow_->setHeightMap(heightMap_->descriptorSet());
    createFrameResources();
    hiZ_ = std::make_unique<HiZOcclusion>();
    hiZ_->initialize(gpu_, device_, selectionLayout_, tessellationSupported_, heightMap_->layout());
    hiZ_->setHeightMap(heightMap_->descriptorSet());
}

void VulkanRenderer::loadHeightMap(const std::filesystem::path& path)
{
    heightMap_->load(path);
    hiZ_->invalidate();
}

bool VulkanRenderer::prepareFrame(GLFWwindow* window)
{
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(window, &width, &height);
    if (width == 0 || height == 0 || glfwGetWindowAttrib(window, GLFW_ICONIFIED)) {
        return false;
    }
    if (rebuildSwapchain_ || width != framebufferWidth_ || height != framebufferHeight_) {
        recreateSwapchain(width, height);
        framebufferWidth_ = width;
        framebufferHeight_ = height;
        rebuildSwapchain_ = false;
    }
    check(vkWaitForFences(device_, 1, &frameFence_, VK_TRUE, kWaitForever), "vkWaitForFences");
    lodSelection_->readStats();
    shadow_->readStats();
    if (triangleQueryPending_) {
        check(vkGetQueryPoolResults(device_, triangleQuery_, 0, 1, sizeof(renderedTriangles_), &renderedTriangles_,
                                    sizeof(renderedTriangles_), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
        triangleQueryPending_ = false;
    }
    readGpuTimings();
    return true;
}

void VulkanRenderer::markPassEnd(GpuTimings::Pass pass)
{
    if (!timestampPool_) return;
    passEndQueries_[pass] = timestampCount_++;
    vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestampPool_, passEndQueries_[pass]);
}

void VulkanRenderer::readGpuTimings()
{
    if (!timestampCount_) return;
    // prepareFrame has already waited for this submission's fence. Only read markers we wrote.
    std::array<uint64_t, GpuTimings::PassCount + 1> ticks{};
    check(vkGetQueryPoolResults(device_, timestampPool_, 0, timestampCount_, sizeof(ticks), ticks.data(),
                                sizeof(uint64_t), VK_QUERY_RESULT_64_BIT), "vkGetQueryPoolResults(timestamps)");
    const uint64_t mask = UINT64_MAX >> (64 - timestampValidBits_);
    const auto elapsed = [&](uint32_t first, uint32_t last) {
        return double((ticks[last] - ticks[first]) & mask) * timestampPeriodNs_ / 1'000'000.0;
    };
    timings_ = {};
    timings_.frameMs = elapsed(0, timestampCount_ - 1);
    uint32_t previous = 0;
    for (size_t pass = 0; pass < passEndQueries_.size(); ++pass) {
        const uint32_t end = passEndQueries_[pass];
        if (end) {
            timings_.passMs[pass] = elapsed(previous, end);
            previous = end;
        }
    }
    timestampCount_ = 0;
}

void VulkanRenderer::createInstance()
{
    uint32_t extensionCount = 0;
    const char** requiredExtensions = glfwGetRequiredInstanceExtensions(&extensionCount);
    if (requiredExtensions == nullptr) {
        throw std::runtime_error("GLFW could not find Vulkan window extensions.");
    }
    std::vector<const char*> extensions(requiredExtensions, requiredExtensions + extensionCount);
    bool enableValidation = false;

#ifndef NDEBUG
    uint32_t layerCount = 0;
    check(vkEnumerateInstanceLayerProperties(&layerCount, nullptr), "vkEnumerateInstanceLayerProperties");
    std::vector<VkLayerProperties> layers(layerCount);
    check(vkEnumerateInstanceLayerProperties(&layerCount, layers.data()), "vkEnumerateInstanceLayerProperties");
    enableValidation = std::any_of(layers.begin(), layers.end(), [](const VkLayerProperties& layer) {
        return std::strcmp(layer.layerName, kValidationLayer) == 0;
    });
    std::cout << "Vulkan validation: " << (enableValidation ? "enabled" : "layer unavailable") << std::endl;
#endif

    VkDebugUtilsMessengerCreateInfoEXT debugInfo{};
    if (enableValidation) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        debugInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        debugInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debugInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debugInfo.pfnUserCallback = printValidationMessage;
    }

    VkApplicationInfo application{};
    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pApplicationName = "Adaptive Cluster Rendering";
    application.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    application.apiVersion = kVulkanVersion;

    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &application;
    info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    if (enableValidation) {
        info.enabledLayerCount = 1;
        info.ppEnabledLayerNames = &kValidationLayer;
        info.pNext = &debugInfo;
    }
    check(vkCreateInstance(&info, nullptr, &instance_), "vkCreateInstance");

    if (enableValidation) {
        auto createMessenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
        if (createMessenger == nullptr) {
            throw std::runtime_error("Could not load vkCreateDebugUtilsMessengerEXT.");
        }
        check(createMessenger(instance_, &debugInfo, nullptr, &debugMessenger_), "vkCreateDebugUtilsMessengerEXT");
    }
}

void VulkanRenderer::createDevice()
{
    uint32_t gpuCount = 0;
    check(vkEnumeratePhysicalDevices(instance_, &gpuCount, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(gpuCount);
    check(vkEnumeratePhysicalDevices(instance_, &gpuCount, devices.data()), "vkEnumeratePhysicalDevices");

    int bestScore = 0;
    VkPhysicalDeviceProperties selectedProperties{};
    for (VkPhysicalDevice candidate : devices) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(candidate, &properties);
        VkPhysicalDeviceFeatures features{};
        vkGetPhysicalDeviceFeatures(candidate, &features);
        if (!features.drawIndirectFirstInstance) continue;
        if (properties.apiVersion < kVulkanVersion) {
            continue;
        }

        uint32_t extensionCount = 0;
        check(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extensionCount, nullptr),
              "vkEnumerateDeviceExtensionProperties");
        std::vector<VkExtensionProperties> extensions(extensionCount);
        check(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extensionCount, extensions.data()),
              "vkEnumerateDeviceExtensionProperties");
        const bool hasSwapchain = std::any_of(extensions.begin(), extensions.end(), [](const auto& extension) {
            return std::strcmp(extension.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0;
        });
        if (!hasSwapchain) {
            continue;
        }

        uint32_t familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, families.data());
        uint32_t graphics = kInvalidFamily;
        uint32_t present = kInvalidFamily;
        for (uint32_t i = 0; i < familyCount; ++i) {
            VkBool32 canPresent = VK_FALSE;
            check(vkGetPhysicalDeviceSurfaceSupportKHR(candidate, i, surface_, &canPresent),
                  "vkGetPhysicalDeviceSurfaceSupportKHR");
            const auto required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
            const bool canDraw = (families[i].queueFlags & required) == required;
            if (canDraw && canPresent) {
                graphics = i;
                present = i;
                break;
            }
            if (canDraw && graphics == kInvalidFamily) {
                graphics = i;
            }
            if (canPresent && present == kInvalidFamily) {
                present = i;
            }
        }
        if (graphics == kInvalidFamily || present == kInvalidFamily) {
            continue;
        }

        uint32_t formatCount = 0;
        uint32_t modeCount = 0;
        check(vkGetPhysicalDeviceSurfaceFormatsKHR(candidate, surface_, &formatCount, nullptr),
              "vkGetPhysicalDeviceSurfaceFormatsKHR");
        check(vkGetPhysicalDeviceSurfacePresentModesKHR(candidate, surface_, &modeCount, nullptr),
              "vkGetPhysicalDeviceSurfacePresentModesKHR");
        if (formatCount == 0 || modeCount == 0) {
            continue;
        }

        const int score = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 1;
        if (score > bestScore) {
            bestScore = score;
            gpu_ = candidate;
            graphicsFamily_ = graphics;
            presentFamily_ = present;
            selectedProperties = properties;
            timestampValidBits_ = families[graphics].timestampValidBits;
            timestampPeriodNs_ = properties.limits.timestampPeriod;
        }
    }
    if (gpu_ == VK_NULL_HANDLE) {
        throw std::runtime_error("No Vulkan 1.2 device can draw to this window.");
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queues[2]{};
    queues[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queues[0].queueFamilyIndex = graphicsFamily_;
    queues[0].queueCount = 1;
    queues[0].pQueuePriorities = &priority;
    queues[1] = queues[0];
    queues[1].queueFamilyIndex = presentFamily_;

    const char* swapchainExtension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    VkPhysicalDeviceFeatures supported{};
    vkGetPhysicalDeviceFeatures(gpu_, &supported);
    VkPhysicalDeviceFeatures enabled{};
    tessellationSupported_ = supported.tessellationShader && supported.pipelineStatisticsQuery;
    enabled.tessellationShader = enabled.pipelineStatisticsQuery = tessellationSupported_;
    if (tessellationSupported_)
        drawShaderStages_ |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    enabled.fillModeNonSolid = supported.fillModeNonSolid;
    enabled.drawIndirectFirstInstance = VK_TRUE;
    enabled.multiDrawIndirect = supported.multiDrawIndirect;
    maxIndirectDrawCount_ = supported.multiDrawIndirect ? selectedProperties.limits.maxDrawIndirectCount : 1;
    wireframeSupported_ = supported.fillModeNonSolid == VK_TRUE;
    VkDeviceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    info.queueCreateInfoCount = graphicsFamily_ == presentFamily_ ? 1u : 2u;
    info.pQueueCreateInfos = queues;
    info.enabledExtensionCount = 1;
    info.ppEnabledExtensionNames = &swapchainExtension;
    info.pEnabledFeatures = &enabled;
    check(vkCreateDevice(gpu_, &info, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, graphicsFamily_, 0, &graphicsQueue_);
    vkGetDeviceQueue(device_, presentFamily_, 0, &presentQueue_);
    gpuName_ = selectedProperties.deviceName;
    std::cout << "Rendering on " << gpuName_ << std::endl;
}

void VulkanRenderer::createFrameResources()
{
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = graphicsFamily_;
    check(vkCreateCommandPool(device_, &poolInfo, nullptr, &commandPool_), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo commandInfo{};
    commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandInfo.commandPool = commandPool_;
    commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(device_, &commandInfo, &commandBuffer_), "vkAllocateCommandBuffers");

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    check(vkCreateFence(device_, &fenceInfo, nullptr, &frameFence_), "vkCreateFence");

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    check(vkCreateSemaphore(device_, &semaphoreInfo, nullptr, &imageAvailable_), "vkCreateSemaphore");

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    const VkPushConstantRange range{drawShaderStages_, 0, 128};
    const VkDescriptorSetLayout descriptorLayouts[] = {selectionLayout_, shadow_->descriptorLayout(), heightMap_->layout()};
    layoutInfo.setLayoutCount = 3;
    layoutInfo.pSetLayouts = descriptorLayouts;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &pipelineLayout_), "vkCreatePipelineLayout");
    if (tessellationSupported_) {
        VkQueryPoolCreateInfo query{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        query.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
        query.queryCount = 1;
        query.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT;
        check(vkCreateQueryPool(device_, &query, nullptr, &triangleQuery_), "vkCreateQueryPool");
    }
    if (timestampValidBits_ && timestampPeriodNs_ > 0) {
        VkQueryPoolCreateInfo query{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        query.queryType = VK_QUERY_TYPE_TIMESTAMP;
        query.queryCount = GpuTimings::PassCount + 1;
        check(vkCreateQueryPool(device_, &query, nullptr, &timestampPool_), "vkCreateQueryPool(timestamps)");
    }
}

void VulkanRenderer::uploadScene(const PackedLodScene& scene)
{
    auto replacement = std::make_unique<GpuLodSelection>();
    replacement->initialize(gpu_, device_, selectionLayout_);
    replacement->upload(scene);
    auto mesh = createMeshBuffer(scene.mesh);
    float groundHeight = scene.clusters.front().boundsMin.y;
    for (const auto& cluster : scene.clusters) {
        if (cluster.geometry.w != 0) break;
        groundHeight = std::min(groundHeight, cluster.boundsMin.y);
    }
    try {
        shadow_->setScene(scene, groundHeight - (scene.modelCenterRadius.w > 0 ? scene.modelCenterRadius.w : scene.centerRadius.w) * 0.05f);
    } catch (...) {
        vkutil::destroyBuffer(device_, mesh);
        throw;
    }
    vkutil::destroyBuffer(device_, meshBuffer_);
    meshBuffer_ = mesh;
    indexOffset_ = scene.mesh.vertices.size() * sizeof(Vertex);
    lodSelection_ = std::move(replacement);
    modelCenterRadius_ = scene.modelCenterRadius.w > 0 ? scene.modelCenterRadius : scene.centerRadius;
    hiZ_->setScene(scene.centerRadius, modelCenterRadius_);
    renderedTriangles_ = 0;
    triangleQueryPending_ = false;
    timestampCount_ = 0;
    timings_ = {};
}

vkutil::Buffer VulkanRenderer::createMeshBuffer(const MeshSource& mesh)
{
    const auto& indices = mesh.indices;
    if (mesh.vertices.empty() || indices.empty() || indices.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Mesh must contain vertices and a drawable index list.");
    }

    // The index list follows the vertices in the same buffer.
    const size_t vertexBytes = mesh.vertices.size() * sizeof(Vertex);
    const size_t indexBytes = indices.size() * sizeof(uint32_t);
    const VkDeviceSize bufferSize = vertexBytes + indexBytes;
    const auto meshUsage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    check(vkWaitForFences(device_, 1, &frameFence_, VK_TRUE, kWaitForever), "vkWaitForFences");
    vkutil::Buffer replacement;
    vkutil::Buffer staging;
    try {
        replacement = vkutil::createBuffer(gpu_, device_, bufferSize, meshUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        const auto stagingMemory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        staging = vkutil::createBuffer(gpu_, device_, bufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stagingMemory, true);
        auto* bytes = static_cast<char*>(staging.mapped);
        std::memcpy(bytes, mesh.vertices.data(), vertexBytes);
        std::memcpy(bytes + vertexBytes, indices.data(), indexBytes);

        check(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");
        const VkBufferCopy copy{0, 0, bufferSize};
        vkCmdCopyBuffer(commandBuffer_, staging.handle, replacement.handle, 1, &copy);

        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = replacement.handle;
        barrier.size = bufferSize;
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                             0, 0, nullptr, 1, &barrier, 0, nullptr);
        check(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");

        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commandBuffer_;
        check(vkQueueSubmit(graphicsQueue_, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit");
        check(vkQueueWaitIdle(graphicsQueue_), "vkQueueWaitIdle");
    } catch (...) {
        vkutil::destroyBuffer(device_, staging);
        vkutil::destroyBuffer(device_, replacement);
        throw;
    }
    vkutil::destroyBuffer(device_, staging);
    return replacement;
}

void VulkanRenderer::selectDepthFormat()
{
    const VkFormat formats[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM};
    for (VkFormat format : formats) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(gpu_, format, &properties);
        const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
        if ((properties.optimalTilingFeatures & required) == required) {
            depthFormat_ = format;
            return;
        }
    }
    throw std::runtime_error("The device has no supported depth format.");
}

void VulkanRenderer::createDepthResources()
{
    VkImageCreateInfo image{};
    image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = depthFormat_;
    image.extent = {extent_.width, extent_.height, 1};
    image.mipLevels = 1;
    image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(vkCreateImage(device_, &image, nullptr, &depthImage_), "vkCreateImage");

    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device_, depthImage_, &requirements);
    depthMemory_ = vkutil::allocateMemory(gpu_, device_, requirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkBindImageMemory(device_, depthImage_, depthMemory_, 0), "vkBindImageMemory");

    VkImageViewCreateInfo view{};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = depthImage_;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = depthFormat_;
    view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    view.subresourceRange.levelCount = 1;
    view.subresourceRange.layerCount = 1;
    check(vkCreateImageView(device_, &view, nullptr, &depthView_), "vkCreateImageView");
}

void VulkanRenderer::recreateSwapchain(int width, int height)
{
    check(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle");
    destroySwapchain();

    VkSurfaceCapabilitiesKHR capabilities{};
    check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu_, surface_, &capabilities),
          "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");

    uint32_t formatCount = 0;
    check(vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_, surface_, &formatCount, nullptr),
          "vkGetPhysicalDeviceSurfaceFormatsKHR");
    if (formatCount == 0) {
        throw std::runtime_error("The window has no Vulkan surface formats.");
    }
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    check(vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_, surface_, &formatCount, formats.data()),
          "vkGetPhysicalDeviceSurfaceFormatsKHR");
    auto preferred = std::find_if(formats.begin(), formats.end(), [](const VkSurfaceFormatKHR& format) {
        return format.format == VK_FORMAT_B8G8R8A8_SRGB &&
               format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    });
    const VkSurfaceFormatKHR format = preferred != formats.end() ? *preferred : formats.front();

    extent_ = capabilities.currentExtent;
    if (extent_.width == std::numeric_limits<uint32_t>::max()) {
        extent_.width = std::clamp(static_cast<uint32_t>(width),
                                   capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
        extent_.height = std::clamp(static_cast<uint32_t>(height),
                                    capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
    }

    uint32_t imageCount = capabilities.minImageCount + 1;
    if (capabilities.maxImageCount != 0) {
        imageCount = std::min(imageCount, capabilities.maxImageCount);
    }

    const VkCompositeAlphaFlagBitsKHR alphaModes[] = {
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR
    };
    const auto compositeAlpha = std::find_if(std::begin(alphaModes), std::end(alphaModes),
        [&](VkCompositeAlphaFlagBitsKHR mode) {
            return (capabilities.supportedCompositeAlpha & mode) != 0;
        });

    const uint32_t queueFamilies[] = {graphicsFamily_, presentFamily_};
    VkSwapchainCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    info.surface = surface_;
    info.minImageCount = imageCount;
    info.imageFormat = format.format;
    info.imageColorSpace = format.colorSpace;
    info.imageExtent = extent_;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if ((capabilities.supportedUsageFlags & info.imageUsage) != info.imageUsage)
        throw std::runtime_error("Surface does not support the requested swapchain image usage.");
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (graphicsFamily_ != presentFamily_) {
        info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = 2;
        info.pQueueFamilyIndices = queueFamilies;
    }
    info.preTransform = capabilities.currentTransform;
    info.compositeAlpha = *compositeAlpha;
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    info.clipped = VK_TRUE;
    check(vkCreateSwapchainKHR(device_, &info, nullptr, &swapchain_), "vkCreateSwapchainKHR");

    if (format.format != colorFormat_) {
        shutdownUi();
        destroyPipelines();
        vkDestroyRenderPass(device_, renderPass_, nullptr);
        renderPass_ = VK_NULL_HANDLE;
        colorFormat_ = format.format;
        createRenderPass();
        createPipeline();
        hiZ_->createDisplayPipelines(renderPass_);
        shadow_->createDisplayPipelines(renderPass_);
    }

    // Only one frame is in flight, so the framebuffers can share a depth image.
    createDepthResources();
    check(vkGetSwapchainImagesKHR(device_, swapchain_, &imageCount, nullptr), "vkGetSwapchainImagesKHR");
    std::vector<VkImage> images(imageCount);
    check(vkGetSwapchainImagesKHR(device_, swapchain_, &imageCount, images.data()), "vkGetSwapchainImagesKHR");
    if (ImGui::GetCurrentContext()) initializeUi(capabilities.minImageCount, imageCount);
    swapchainImages_.resize(imageCount);
    for (uint32_t i = 0; i < imageCount; ++i) {
        auto& image = swapchainImages_[i];
        image.image = images[i];
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = images[i];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = colorFormat_;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.levelCount = 1;
        viewInfo.subresourceRange.layerCount = 1;
        check(vkCreateImageView(device_, &viewInfo, nullptr, &image.view), "vkCreateImageView");

        const VkImageView attachments[] = {image.view, depthView_};
        VkFramebufferCreateInfo framebufferInfo{};
        framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        framebufferInfo.renderPass = renderPass_;
        framebufferInfo.attachmentCount = 2;
        framebufferInfo.pAttachments = attachments;
        framebufferInfo.width = extent_.width;
        framebufferInfo.height = extent_.height;
        framebufferInfo.layers = 1;
        check(vkCreateFramebuffer(device_, &framebufferInfo, nullptr, &image.framebuffer), "vkCreateFramebuffer");

        // Present can still be using the semaphore after the frame fence signals.
        VkSemaphoreCreateInfo semaphoreInfo{};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        check(vkCreateSemaphore(device_, &semaphoreInfo, nullptr, &image.renderFinished), "vkCreateSemaphore");
    }
}

void VulkanRenderer::createRenderPass()
{
    VkAttachmentDescription attachments[2]{};
    auto& color = attachments[0];
    color.format = colorFormat_;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    auto& depth = attachments[1];
    depth.format = depthFormat_;
    depth.samples = VK_SAMPLE_COUNT_1_BIT;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    depth.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    depth.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    const VkAttachmentReference colorAttachment{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference depthAttachment{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorAttachment;
    subpass.pDepthStencilAttachment = &depthAttachment;

    // Wait for the acquired image before the render pass changes its layout.
    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    const auto depthStages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | depthStages;
    dependency.dstStageMask = dependency.srcStageMask;
    dependency.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    info.attachmentCount = 2;
    info.pAttachments = attachments;
    info.subpassCount = 1;
    info.pSubpasses = &subpass;
    info.dependencyCount = 1;
    info.pDependencies = &dependency;
    check(vkCreateRenderPass(device_, &info, nullptr, &renderPass_), "vkCreateRenderPass");
}

void VulkanRenderer::createPipeline()
{
    vkutil::GraphicsPipelineSettings mesh;
    mesh.vertex = {kVertexShader, sizeof(kVertexShader)};
    mesh.fragment = {kFragmentShader, sizeof(kFragmentShader)};
    mesh.layout = pipelineLayout_;
    mesh.renderPass = renderPass_;
    pipeline_ = vkutil::createGraphicsPipeline(device_, mesh);
    if (wireframeSupported_) {
        mesh.polygonMode = VK_POLYGON_MODE_LINE;
        wireframePipeline_ = vkutil::createGraphicsPipeline(device_, mesh);
    }
    if (tessellationSupported_) {
        mesh.control = {kTessellationControlShader, sizeof(kTessellationControlShader)};
        mesh.evaluation = {kTessellationEvaluationShader, sizeof(kTessellationEvaluationShader)};
        mesh.polygonMode = VK_POLYGON_MODE_FILL;
        tessellationPipeline_ = vkutil::createGraphicsPipeline(device_, mesh);
        if (wireframeSupported_) {
            mesh.polygonMode = VK_POLYGON_MODE_LINE;
            tessellationWireframePipeline_ = vkutil::createGraphicsPipeline(device_, mesh);
        }
    }

    vkutil::GraphicsPipelineSettings ground;
    ground.vertex = {kGroundShader, sizeof(kGroundShader)};
    ground.fragment = {kFragmentShader, sizeof(kFragmentShader)};
    ground.layout = pipelineLayout_;
    ground.renderPass = renderPass_;
    ground.vertexAttributes = 0;
    groundPipeline_ = vkutil::createGraphicsPipeline(device_, ground);

    auto bounds = ground;
    bounds.vertex = {kBoundsVertexShader, sizeof(kBoundsVertexShader)};
    bounds.fragment = {kBoundsFragmentShader, sizeof(kBoundsFragmentShader)};
    bounds.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    bounds.depthTest = false;
    boundsPipeline_ = vkutil::createGraphicsPipeline(device_, bounds);
}
void VulkanRenderer::destroyPipelines()
{
    for (auto* pipeline : {&pipeline_, &wireframePipeline_, &boundsPipeline_, &groundPipeline_,
                           &tessellationPipeline_, &tessellationWireframePipeline_}) {
        vkDestroyPipeline(device_, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
    }
}
void VulkanRenderer::destroySwapchain()
{
    for (const auto& image : swapchainImages_) {
        vkDestroyFramebuffer(device_, image.framebuffer, nullptr);
        vkDestroyImageView(device_, image.view, nullptr);
        vkDestroySemaphore(device_, image.renderFinished, nullptr);
    }
    swapchainImages_.clear();
    vkDestroyImageView(device_, depthView_, nullptr);
    vkDestroyImage(device_, depthImage_, nullptr);
    vkFreeMemory(device_, depthMemory_, nullptr);
    depthView_ = VK_NULL_HANDLE;
    depthImage_ = VK_NULL_HANDLE;
    depthMemory_ = VK_NULL_HANDLE;
    vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
}

void VulkanRenderer::initializeUi(uint32_t minImageCount, uint32_t imageCount)
{
    minImageCount = std::max(2u, minImageCount);
    if (imageCount < minImageCount) {
        throw std::runtime_error("ImGui requires at least two swapchain images.");
    }
    if (uiImageCount_ == imageCount && uiMinImageCount_ == minImageCount) {
        return;
    }
    shutdownUi();

    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = kVulkanVersion;
    info.Instance = instance_;
    info.PhysicalDevice = gpu_;
    info.Device = device_;
    info.QueueFamily = graphicsFamily_;
    info.Queue = graphicsQueue_;
    info.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_IMAGE_SAMPLER_POOL_SIZE;
    info.MinImageCount = minImageCount;
    info.ImageCount = imageCount;
    info.PipelineInfoMain.RenderPass = renderPass_;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.CheckVkResultFn = [](VkResult result) { check(result, "ImGui Vulkan backend"); };
    if (!ImGui_ImplVulkan_Init(&info)) {
        throw std::runtime_error("Could not initialize the ImGui Vulkan backend.");
    }
    uiImageCount_ = imageCount;
    uiMinImageCount_ = minImageCount;
}

void VulkanRenderer::shutdownUi()
{
    if (ImGui::GetCurrentContext() && ImGui::GetIO().BackendRendererUserData) {
        ImGui_ImplVulkan_Shutdown();
    }
    uiImageCount_ = 0;
    uiMinImageCount_ = 0;
}

void VulkanRenderer::recordDraw(uint32_t imageIndex, const OrbitCamera& camera, const LodSettings& lod,
                                MeshColorMode colorMode, bool wireframe, const ShadowSettings& shadow,
                                const TessellationSettings& tessellation, ImDrawData* ui)
{
    check(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");

    if (timestampPool_) {
        vkCmdResetQueryPool(commandBuffer_, timestampPool_, 0, GpuTimings::PassCount + 1);
        vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestampPool_, 0);
        timestampCount_ = 1;
        passEndQueries_.fill(0);
    }
    const auto view = camera.view(float(extent_.width) / float(extent_.height), float(extent_.height));
    auto activeTessellation = tessellation;
    if (!tessellationSupported_) activeTessellation.enabled = false;
    if (shadow_->record(commandBuffer_, meshBuffer_.handle, indexOffset_, shadow, lod.testWall,
                        lod.wallScale, maxIndirectDrawCount_, activeTessellation))
        markPassEnd(GpuTimings::Shadow);
    selectGeometry(view, lod, shadow, activeTessellation);
    drawMainPass(imageIndex, view, lod, colorMode, wireframe, shadow, activeTessellation, ui);
    markPassEnd(GpuTimings::Main);
    check(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");
}

void VulkanRenderer::selectGeometry(const CameraView& view, const LodSettings& lod, const ShadowSettings& shadow,
                                    const TessellationSettings& tessellation)
{
    const float padding = tessellation.maxDisplacement(modelCenterRadius_.w);
    const bool updateSelection = !lod.frozen || !lodSelection_->hasResult();
    hiZ_->setWallScale(lod.wallScale);
    auto selectionSettings = lod;
    selectionSettings.boundsPadding = padding;
    lodSelection_->record(commandBuffer_, view, selectionSettings);
    if (updateSelection) {
        markPassEnd(GpuTimings::Selection);
        selectionView_ = view;
        hiZ_->invalidate();
    }
    if ((lod.hiZCulling || lod.depthView != 0) && !hiZ_->hasDepth()) {
        hiZ_->build(commandBuffer_, extent_, selectionView_, meshBuffer_.handle, indexOffset_,
                    *lodSelection_, maxIndirectDrawCount_, lod.testWall, shadow.ground, shadow_->groundHeight(),
                    true, tessellation);
        markPassEnd(GpuTimings::DepthPyramid);
    }
    if (updateSelection && lod.hiZCulling) {
        hiZ_->cull(commandBuffer_, *lodSelection_, padding, lod.hierarchyCulling);
        markPassEnd(GpuTimings::Occlusion);
    }
}

void VulkanRenderer::drawMainPass(uint32_t imageIndex, const CameraView& view, const LodSettings& lod,
                                 MeshColorMode colorMode, bool wireframe, const ShadowSettings& shadow,
                                 const TessellationSettings& tessellation, ImDrawData* ui)
{
    if (tessellationSupported_) vkCmdResetQueryPool(commandBuffer_, triangleQuery_, 0, 1);

    VkClearValue clearValues[2]{};
    clearValues[0].color = {{0.025f, 0.034f, 0.05f, 1.0f}};
    clearValues[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo pass{};
    pass.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    pass.renderPass = renderPass_;
    pass.framebuffer = swapchainImages_[imageIndex].framebuffer;
    pass.renderArea.extent = extent_;
    pass.clearValueCount = 2;
    pass.pClearValues = clearValues;
    vkCmdBeginRenderPass(commandBuffer_, &pass, VK_SUBPASS_CONTENTS_INLINE);

    vkutil::setViewport(commandBuffer_, extent_);
    const bool tessellate = tessellation.enabled && tessellationSupported_;
    const VkPipeline meshPipeline = tessellate
        ? (wireframe && wireframeSupported_ ? tessellationWireframePipeline_ : tessellationPipeline_)
        : (wireframe && wireframeSupported_ ? wireframePipeline_ : pipeline_);
    vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS, meshPipeline);

    MeshDrawConstants constants(view.viewProjection, modelCenterRadius_, tessellation, uint32_t(colorMode));
    constants.options.z = lodSelection_->levelCount() - 1;
    vkCmdPushConstants(commandBuffer_, pipelineLayout_, drawShaderStages_, 0, sizeof(constants), &constants);
    const VkDescriptorSet descriptorSets[] = {lodSelection_->descriptorSet(), shadow_->descriptorSet(), heightMap_->descriptorSet()};
    vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_,
                            0, 3, descriptorSets, 0, nullptr);

    const VkDeviceSize vertexOffset = 0;
    vkCmdBindVertexBuffers(commandBuffer_, 0, 1, &meshBuffer_.handle, &vertexOffset);
    vkCmdBindIndexBuffer(commandBuffer_, meshBuffer_.handle, indexOffset_, VK_INDEX_TYPE_UINT32);
    if (tessellationSupported_) vkCmdBeginQuery(commandBuffer_, triangleQuery_, 0, 0);
    lodSelection_->draw(commandBuffer_, maxIndirectDrawCount_);
    if (tessellationSupported_) {
        vkCmdEndQuery(commandBuffer_, triangleQuery_, 0);
        triangleQueryPending_ = true;
    }

    if (shadow.ground) {
        vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS, groundPipeline_);
        const auto center = shadow_->centerRadius();
        const glm::vec4 settings{0, shadow_->groundHeight(), 0, 0};
        vkCmdPushConstants(commandBuffer_, pipelineLayout_, drawShaderStages_, 64, sizeof(center), &center);
        vkCmdPushConstants(commandBuffer_, pipelineLayout_, drawShaderStages_, 80, sizeof(settings), &settings);
        vkCmdDraw(commandBuffer_, 6, 1, 0, 0);
    }
    if (lod.testWall && !(lod.frozen && lod.hideFrozenWall)) hiZ_->drawWall(commandBuffer_, view);
    if (lod.showBounds) {
        vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS, boundsPipeline_);
        vkCmdPushConstants(commandBuffer_, pipelineLayout_, drawShaderStages_, 0,
                           sizeof(view.viewProjection), &view.viewProjection);
        const glm::vec4 boundsExpansion{tessellation.maxDisplacement(modelCenterRadius_.w), 0, 0, 0};
        vkCmdPushConstants(commandBuffer_, pipelineLayout_, drawShaderStages_, 80, sizeof(boundsExpansion), &boundsExpansion);
        vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_,
                                0, 3, descriptorSets, 0, nullptr);
        vkCmdDraw(commandBuffer_, 24, lodSelection_->commandCount(), 0, 0);
    }
    if (lod.depthView != 0) hiZ_->drawDepth(commandBuffer_, lod.depthView == 1 ? 0 : lod.depthMip, extent_);
    if (shadow.showMap) shadow_->drawMap(commandBuffer_, extent_);

    if (ui) ImGui_ImplVulkan_RenderDrawData(ui, commandBuffer_);
    vkCmdEndRenderPass(commandBuffer_);
}

bool VulkanRenderer::drawFrame(const OrbitCamera& camera, const LodSettings& lod, MeshColorMode colorMode,
                               bool wireframe, const ShadowSettings& shadow, const TessellationSettings& tessellation, ImDrawData* ui)
{
    check(vkWaitForFences(device_, 1, &frameFence_, VK_TRUE, kWaitForever), "vkWaitForFences");

    uint32_t imageIndex = 0;
    const VkResult acquire = vkAcquireNextImageKHR(
        device_, swapchain_, kAcquireTimeoutNs, imageAvailable_, VK_NULL_HANDLE, &imageIndex);
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
        rebuildSwapchain_ = true;
        return false;
    }
    if (acquire == VK_TIMEOUT) {
        return false;
    }
    if (acquire != VK_SUBOPTIMAL_KHR) {
        check(acquire, "vkAcquireNextImageKHR");
    }

    recordDraw(imageIndex, camera, lod, colorMode, wireframe, shadow, tessellation, ui);
    // Reset only when a submission will signal the fence again.
    check(vkResetFences(device_, 1, &frameFence_), "vkResetFences");
    const VkSemaphore renderFinished = swapchainImages_[imageIndex].renderFinished;
    const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &imageAvailable_;
    submit.pWaitDstStageMask = &waitStage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commandBuffer_;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &renderFinished;
    check(vkQueueSubmit(graphicsQueue_, 1, &submit, frameFence_), "vkQueueSubmit");

    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &renderFinished;
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain_;
    present.pImageIndices = &imageIndex;
    const VkResult result = vkQueuePresentKHR(presentQueue_, &present);
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) {
        rebuildSwapchain_ = true;
        return true;
    }
    check(result, "vkQueuePresentKHR");
    rebuildSwapchain_ = acquire == VK_SUBOPTIMAL_KHR;
    return true;
}
