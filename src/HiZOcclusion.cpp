#include "VulkanHelpers.h"
#include "HiZOcclusion.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace {

using vkutil::check;

constexpr uint32_t kDepthVertex[] = {
#include "depth.vert.inc"
};
constexpr uint32_t kMeshVertex[] = {
#include "mesh.vert.inc"
};
constexpr uint32_t kTessellationControl[] = {
#include "mesh.tesc.inc"
};
constexpr uint32_t kTessellationEvaluation[] = {
#include "mesh.tese.inc"
};
constexpr uint32_t kGroundVertex[] = {
#include "ground.vert.inc"
};
constexpr uint32_t kWallVertex[] = {
#include "wall.vert.inc"
};
constexpr uint32_t kWallFragment[] = {
#include "wall.frag.inc"
};
constexpr uint32_t kReduceShader[] = {
#include "hiz_reduce.comp.inc"
};
constexpr uint32_t kCullShader[] = {
#include "hiz_cull.comp.inc"
};
constexpr uint32_t kViewVertex[] = {
#include "depth_view.vert.inc"
};
constexpr uint32_t kViewFragment[] = {
#include "depth_view.frag.inc"
};

using vkutil::setViewport;
}

HiZOcclusion::~HiZOcclusion()
{
    if (!device_) return;
    destroyImages();
    for (auto pipeline : {depthPipeline_, wallDepthPipeline_, groundDepthPipeline_, tessellationDepthPipeline_, wallPipeline_, displayPipeline_, reducePipeline_, cullPipeline_})
        vkDestroyPipeline(device_, pipeline, nullptr);
    for (auto layout : {geometryLayout_, reducePipelineLayout_, cullLayout_, displayLayout_})
        vkDestroyPipelineLayout(device_, layout, nullptr);
    vkDestroyDescriptorSetLayout(device_, reduceLayout_, nullptr);
    vkDestroyDescriptorSetLayout(device_, sampleLayout_, nullptr);
    vkDestroySampler(device_, sampler_, nullptr);
    vkDestroyRenderPass(device_, depthPass_, nullptr);
}

void HiZOcclusion::initialize(VkPhysicalDevice gpu, VkDevice device, VkDescriptorSetLayout selectionLayout, bool tessellationSupported, VkDescriptorSetLayout heightLayout)
{
    gpu_ = gpu;
    device_ = device;
    if (tessellationSupported)
        geometryStages_ |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    for (auto format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32_SFLOAT}) {
        VkFormatProperties properties;
        vkGetPhysicalDeviceFormatProperties(gpu_, format, &properties);
        const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            (format == VK_FORMAT_D32_SFLOAT ? VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
        if ((properties.optimalTilingFeatures & required) != required)
            throw std::runtime_error("Device does not support the Hi-Z image formats.");
    }
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo descriptor{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    descriptor.bindingCount = 2;
    descriptor.pBindings = bindings;
    check(vkCreateDescriptorSetLayout(device_, &descriptor, nullptr, &reduceLayout_), "vkCreateDescriptorSetLayout");
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    descriptor.bindingCount = 1;
    check(vkCreateDescriptorSetLayout(device_, &descriptor, nullptr, &sampleLayout_), "vkCreateDescriptorSetLayout");

    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPushConstantRange range{geometryStages_, 0, 128};
    const VkDescriptorSetLayout geometrySets[] = {selectionLayout, selectionLayout, heightLayout};
    layout.setLayoutCount = heightLayout ? 3u : 1u;
    layout.pSetLayouts = geometrySets;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(device_, &layout, nullptr, &geometryLayout_), "vkCreatePipelineLayout");
    layout.pushConstantRangeCount = 0;
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &reduceLayout_;
    check(vkCreatePipelineLayout(device_, &layout, nullptr, &reducePipelineLayout_), "vkCreatePipelineLayout");
    const VkDescriptorSetLayout cullSets[] = {selectionLayout, sampleLayout_};
    layout.setLayoutCount = 2;
    layout.pSetLayouts = cullSets;
    layout.pushConstantRangeCount = 1;
    range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 96};
    check(vkCreatePipelineLayout(device_, &layout, nullptr, &cullLayout_), "vkCreatePipelineLayout");
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &sampleLayout_;
    range = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    check(vkCreatePipelineLayout(device_, &layout, nullptr, &displayLayout_), "vkCreatePipelineLayout");
    reducePipeline_ = vkutil::createComputePipeline(device_, kReduceShader, sizeof(kReduceShader), reducePipelineLayout_);
    cullPipeline_ = vkutil::createComputePipeline(device_, kCullShader, sizeof(kCullShader), cullLayout_);

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    check(vkCreateSampler(device_, &sampler, nullptr, &sampler_), "vkCreateSampler");

    VkAttachmentDescription attachment{};
    attachment.format = VK_FORMAT_D32_SFLOAT;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const VkAttachmentReference depth{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.pDepthStencilAttachment = &depth;
    VkSubpassDependency dependencies[2]{};
    dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[0].dstSubpass = 0;
    dependencies[0].srcStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dependencies[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    dependencies[0].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependencies[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependencies[1].srcSubpass = 0;
    dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[1].srcStageMask = dependencies[0].dstStageMask;
    dependencies[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependencies[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dependencies[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    pass.attachmentCount = 1;
    pass.pAttachments = &attachment;
    pass.subpassCount = 1;
    pass.pSubpasses = &subpass;
    pass.dependencyCount = 2;
    pass.pDependencies = dependencies;
    check(vkCreateRenderPass(device_, &pass, nullptr, &depthPass_), "vkCreateRenderPass");
    vkutil::GraphicsPipelineSettings depthSettings;
    depthSettings.vertex = {kDepthVertex, sizeof(kDepthVertex)};
    depthSettings.layout = geometryLayout_;
    depthSettings.renderPass = depthPass_;
    depthSettings.vertexAttributes = 1;
    depthPipeline_ = vkutil::createGraphicsPipeline(device_, depthSettings);
    depthSettings.vertexAttributes = 0;
    depthSettings.vertex = {kWallVertex, sizeof(kWallVertex)};
    wallDepthPipeline_ = vkutil::createGraphicsPipeline(device_, depthSettings);
    depthSettings.vertex = {kGroundVertex, sizeof(kGroundVertex)};
    groundDepthPipeline_ = vkutil::createGraphicsPipeline(device_, depthSettings);
    if (tessellationSupported) {
        depthSettings.vertexAttributes = 3;
        depthSettings.vertex = {kMeshVertex, sizeof(kMeshVertex)};
        depthSettings.control = {kTessellationControl, sizeof(kTessellationControl)};
        depthSettings.evaluation = {kTessellationEvaluation, sizeof(kTessellationEvaluation)};
        tessellationDepthPipeline_ = vkutil::createGraphicsPipeline(device_, depthSettings);
    }
}
void HiZOcclusion::createDisplayPipelines(VkRenderPass renderPass)
{
    vkDestroyPipeline(device_, wallPipeline_, nullptr);
    vkDestroyPipeline(device_, displayPipeline_, nullptr);
    wallPipeline_ = displayPipeline_ = VK_NULL_HANDLE;
    vkutil::GraphicsPipelineSettings wall;
    wall.vertex = {kWallVertex, sizeof(kWallVertex)};
    wall.fragment = {kWallFragment, sizeof(kWallFragment)};
    wall.layout = geometryLayout_;
    wall.renderPass = renderPass;
    wall.vertexAttributes = 0;
    wallPipeline_ = vkutil::createGraphicsPipeline(device_, wall);

    auto display = wall;
    display.vertex = {kViewVertex, sizeof(kViewVertex)};
    display.fragment = {kViewFragment, sizeof(kViewFragment)};
    display.layout = displayLayout_;
    display.depthTest = false;
    displayPipeline_ = vkutil::createGraphicsPipeline(device_, display);
}

void HiZOcclusion::setScene(glm::vec4 centerRadius, glm::vec4 modelCenterRadius)
{
    centerRadius_ = centerRadius;
    modelCenterRadius_ = modelCenterRadius.w > 0 ? modelCenterRadius : centerRadius;
    valid_ = false;
}

VkImageView HiZOcclusion::createView(VkImage image, VkFormat format, VkImageAspectFlags aspect, uint32_t first, uint32_t count)
{
    VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    info.image = image;
    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    info.format = format;
    info.subresourceRange = {aspect, first, count, 0, 1};
    VkImageView view;
    check(vkCreateImageView(device_, &info, nullptr, &view), "vkCreateImageView");
    return view;
}

HiZOcclusion::Image HiZOcclusion::createImage(VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect, uint32_t levels)
{
    Image image;
    try {
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = format;
        info.extent = {extent_.width, extent_.height, 1};
        info.mipLevels = levels;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = usage;
        check(vkCreateImage(device_, &info, nullptr, &image.handle), "vkCreateImage");
        VkMemoryRequirements requirements;
        vkGetImageMemoryRequirements(device_, image.handle, &requirements);
        image.memory = vkutil::allocateMemory(gpu_, device_, requirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check(vkBindImageMemory(device_, image.handle, image.memory, 0), "vkBindImageMemory");
        image.view = createView(image.handle, format, aspect, 0, levels);
        return image;
    } catch (...) {
        vkDestroyImageView(device_, image.view, nullptr);
        vkDestroyImage(device_, image.handle, nullptr);
        vkFreeMemory(device_, image.memory, nullptr);
        throw;
    }
}

void HiZOcclusion::destroyImages()
{
    vkDestroyDescriptorPool(device_, pool_, nullptr);
    pool_ = VK_NULL_HANDLE;
    sampleSet_ = VK_NULL_HANDLE;
    depthSet_ = VK_NULL_HANDLE;
    reduceSets_.clear();
    vkDestroyFramebuffer(device_, framebuffer_, nullptr);
    framebuffer_ = VK_NULL_HANDLE;
    for (auto view : mipViews_) vkDestroyImageView(device_, view, nullptr);
    mipViews_.clear();
    for (auto image : {depth_, pyramid_}) {
        vkDestroyImageView(device_, image.view, nullptr);
        vkDestroyImage(device_, image.handle, nullptr);
        vkFreeMemory(device_, image.memory, nullptr);
    }
    depth_ = pyramid_ = {};
    valid_ = pyramidInitialized_ = false;
    extent_ = {};
    mipCount_ = 0;
}

void HiZOcclusion::resize(VkExtent2D extent)
{
    if (extent.width == extent_.width && extent.height == extent_.height && pool_) return;
    destroyImages();
    extent_ = extent;
    for (uint32_t size = std::max(extent.width, extent.height); size; size >>= 1) ++mipCount_;
    depth_ = createImage(VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                         VK_IMAGE_ASPECT_DEPTH_BIT, 1);
    pyramid_ = createImage(VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT, mipCount_);
    for (uint32_t i = 0; i < mipCount_; ++i)
        mipViews_.push_back(createView(pyramid_.handle, VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, i, 1));
    VkFramebufferCreateInfo framebuffer{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    framebuffer.renderPass = depthPass_;
    framebuffer.attachmentCount = 1;
    framebuffer.pAttachments = &depth_.view;
    framebuffer.width = extent.width;
    framebuffer.height = extent.height;
    framebuffer.layers = 1;
    check(vkCreateFramebuffer(device_, &framebuffer, nullptr, &framebuffer_), "vkCreateFramebuffer");
    const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, mipCount_ + 2},
                                         {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, mipCount_}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = mipCount_ + 2;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    check(vkCreateDescriptorPool(device_, &pool, nullptr, &pool_), "vkCreateDescriptorPool");
    std::vector<VkDescriptorSetLayout> layouts(mipCount_, reduceLayout_);
    layouts.push_back(sampleLayout_);
    layouts.push_back(sampleLayout_);
    std::vector<VkDescriptorSet> sets(layouts.size());
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = pool_;
    allocate.descriptorSetCount = uint32_t(layouts.size());
    allocate.pSetLayouts = layouts.data();
    check(vkAllocateDescriptorSets(device_, &allocate, sets.data()), "vkAllocateDescriptorSets");
    depthSet_ = sets.back();
    sets.pop_back();
    sampleSet_ = sets.back();
    sets.pop_back();
    reduceSets_ = std::move(sets);
    for (uint32_t mip = 0; mip < mipCount_; ++mip) {
        const VkDescriptorImageInfo images[] = {
            {sampler_, mip ? mipViews_[mip - 1] : depth_.view,
             mip ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
            {VK_NULL_HANDLE, mipViews_[mip], VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = reduceSets_[mip];
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = sizes[i].type;
            writes[i].pImageInfo = &images[i];
        }
        vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);
    }
    const VkDescriptorImageInfo image{sampler_, pyramid_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = sampleSet_;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &image;
    vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    const VkDescriptorImageInfo depthImage{sampler_, depth_.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    write.dstSet = depthSet_;
    write.pImageInfo = &depthImage;
    vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
}

void HiZOcclusion::build(VkCommandBuffer commands, VkExtent2D extent, const CameraView& camera,
                        VkBuffer mesh, VkDeviceSize indexOffset, const GpuLodSelection& selection,
                        uint32_t maxDrawCount, bool wall, bool ground, float groundHeight,
                        bool buildPyramid, const TessellationSettings& tessellation)
{
    resize(extent);
    camera_ = camera;
    VkClearValue clear{};
    clear.depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = depthPass_;
    pass.framebuffer = framebuffer_;
    pass.renderArea.extent = extent_;
    pass.clearValueCount = 1;
    pass.pClearValues = &clear;
    vkCmdBeginRenderPass(commands, &pass, VK_SUBPASS_CONTENTS_INLINE);
    setViewport(commands, extent_);
    const bool tessellate = tessellation.enabled && tessellationDepthPipeline_;
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, tessellate ? tessellationDepthPipeline_ : depthPipeline_);
    const MeshDrawConstants constants(camera.viewProjection, modelCenterRadius_, tessellation);
    vkCmdPushConstants(commands, geometryLayout_, geometryStages_, 0, sizeof(constants), &constants);
    const auto set = selection.descriptorSet();
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, geometryLayout_, 0, 1, &set, 0, nullptr);
    if (tessellate)
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, geometryLayout_, 2, 1, &heightSet_, 0, nullptr);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(commands, 0, 1, &mesh, &offset);
    vkCmdBindIndexBuffer(commands, mesh, indexOffset, VK_INDEX_TYPE_UINT32);
    selection.draw(commands, maxDrawCount);
    if (wall) {
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, wallDepthPipeline_);
        vkCmdPushConstants(commands, geometryLayout_, geometryStages_, sizeof(glm::mat4), sizeof(centerRadius_), &centerRadius_);
        const glm::vec4 wallSettings{wallScale_, 0, 0, 0};
        vkCmdPushConstants(commands, geometryLayout_, geometryStages_, 80, sizeof(wallSettings), &wallSettings);
        vkCmdDraw(commands, 6, 1, 0, 0);
    }
    if (ground) {
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, groundDepthPipeline_);
        vkCmdPushConstants(commands, geometryLayout_, geometryStages_, 64, sizeof(centerRadius_), &centerRadius_);
        const glm::vec4 settings{0, groundHeight, 0, 0};
        vkCmdPushConstants(commands, geometryLayout_, geometryStages_, 80, sizeof(settings), &settings);
        vkCmdDraw(commands, 6, 1, 0, 0);
    }
    vkCmdEndRenderPass(commands);
    if (!buildPyramid) {
        valid_ = true;
        return;
    }

    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = pyramidInitialized_ ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT : 0;
    barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.oldLayout = pyramidInitialized_ ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = pyramid_.handle;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipCount_, 0, 1};
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, reducePipeline_);
    for (uint32_t mip = 0; mip < mipCount_; ++mip) {
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, reducePipelineLayout_, 0, 1, &reduceSets_[mip], 0, nullptr);
        const uint32_t width = std::max(1u, extent_.width >> mip);
        const uint32_t height = std::max(1u, extent_.height >> mip);
        vkCmdDispatch(commands, (width + 7) / 8, (height + 7) / 8, 1);
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.subresourceRange.baseMipLevel = mip;
        barrier.subresourceRange.levelCount = 1;
        vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
    }
    pyramidInitialized_ = valid_ = true;
}

void HiZOcclusion::cull(VkCommandBuffer commands, const GpuLodSelection& selection, float boundsPadding, bool hierarchy)
{
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, cullPipeline_);
    const VkDescriptorSet sets[] = {selection.descriptorSet(), sampleSet_};
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, cullLayout_, 0, 2, sets, 0, nullptr);
    struct Params { glm::mat4 matrix; glm::uvec4 options; };
    const Params params{camera_.viewProjection, {selection.commandCount(), mipCount_, 0, 0}};
    vkCmdPushConstants(commands, cullLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
    selection.dispatchVisibility(commands, cullLayout_, sizeof(params), hierarchy, boundsPadding);
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void HiZOcclusion::drawWall(VkCommandBuffer commands, const CameraView& camera)
{
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, wallPipeline_);
    vkCmdPushConstants(commands, geometryLayout_, geometryStages_, 0, sizeof(glm::mat4), &camera.viewProjection);
    vkCmdPushConstants(commands, geometryLayout_, geometryStages_, sizeof(glm::mat4), sizeof(centerRadius_), &centerRadius_);
    const glm::vec4 wallSettings{wallScale_, 0, 0, 0};
    vkCmdPushConstants(commands, geometryLayout_, geometryStages_, 80, sizeof(wallSettings), &wallSettings);
    vkCmdDraw(commands, 6, 1, 0, 0);
}

void HiZOcclusion::drawDepth(VkCommandBuffer commands, int mip, VkExtent2D displayExtent, bool rawDepth)
{
    if (!valid_) return;
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, displayPipeline_);
    const auto set = rawDepth ? depthSet_ : sampleSet_;
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, displayLayout_, 0, 1, &set, 0, nullptr);
    const glm::vec4 settings{float(std::clamp(mip, 0, int(mipCount_) - 1)), float(displayExtent.width), float(displayExtent.height), 0};
    vkCmdPushConstants(commands, displayLayout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(settings), &settings);
    vkCmdDraw(commands, 3, 1, 0, 0);
}
