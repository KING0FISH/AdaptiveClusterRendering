#pragma once

#include <vulkan/vulkan.h>
#include <filesystem>
#include <string>

class HeightMap {
public:
    HeightMap() = default;
    HeightMap(const HeightMap&) = delete;
    HeightMap& operator=(const HeightMap&) = delete;
    ~HeightMap();
    void initialize(VkPhysicalDevice gpu, VkDevice device, VkQueue queue, uint32_t family);
    void load(const std::filesystem::path& path);
    VkDescriptorSetLayout layout() const { return layout_; }
    VkDescriptorSet descriptorSet() const { return set_; }
    const std::string& name() const { return name_; }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }

private:
    void upload(const unsigned char* pixels, uint32_t width, uint32_t height);
    VkPhysicalDevice gpu_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool commands_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkImage image_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkImageView view_ = VK_NULL_HANDLE;
    uint32_t width_ = 1;
    uint32_t height_ = 1;
    std::string name_;
};
