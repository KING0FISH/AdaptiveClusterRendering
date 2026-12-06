#pragma once

#include "ShadowMap.h"
#include "SceneData.h"
#include "SceneBuilder.h"

#include <array>
#include <optional>
#include <string>
#include <vector>

class VulkanRenderer;

struct ViewSettings {
    LodSettings lod;
    ShadowSettings shadow;
    TessellationSettings tessellation;
    MeshColorMode colorMode = MeshColorMode::Shaded;
    bool wireframe = false;
    float trianglePercent = 50.0f;
};

enum class DemoView { Armadillo, Sponza, Iceland, ShadowGrid, SuzanneNear, SuzanneFar, MoundSurface, MoundEdge, ShadowWall };

struct DemoAsset {
    DemoView view;
    const char* label;
    const char* model;
    const char* heightMap = nullptr;
    SceneGrid grid;
    uint32_t levels = 8;
};
inline constexpr std::array<DemoAsset, 9> kDemoViews{{
    {DemoView::Armadillo, "Armadillo", "armadillo.acr", nullptr, {384, 16, 0.70f}, 4},
    {DemoView::Sponza, "Sponza - courtyard", "sponza.acr", nullptr, {}, 4},
    {DemoView::Iceland, "Iceland - terrain", "iceland.acr", "iceland_detail.png", {}, 6},
    {DemoView::ShadowGrid, "Armadillo - shadows", "armadillo.acr", nullptr, {81, 9, 0.9f}, 4},
    {DemoView::SuzanneNear, "Suzanne - near LOD", "suzanne.obj"},
    {DemoView::SuzanneFar, "Suzanne - far LOD", "suzanne.obj"},
    {DemoView::MoundSurface, "Mound - wireframe", "displacement_uv_plane.obj", "displacement_height.png"},
    {DemoView::MoundEdge, "Mound - screen edge", "displacement_uv_plane.obj", "displacement_height.png"},
    {DemoView::ShadowWall, "Wall - hidden caster", "suzanne.obj"},
}};

ViewSettings demoSettings(DemoView view);
OrbitCamera demoCamera(DemoView view, const PackedLodScene& mesh, VkExtent2D extent);

struct LevelInfo {
    uint32_t groups = 0;
    float maxError = 0;
};

struct ViewerModel {
    SceneData scene;
    std::vector<LevelInfo> levels;
    OrbitCamera camera;
    OrbitCamera homeCamera;
    std::string name;
    bool hasUv = false;
    SceneGrid grid;
    SceneGrid gridDraft;
    glm::vec4 gridBounds{};
    glm::vec4 modelBounds{};
};

enum class FileAction { None, OpenModel, OpenHeight, SaveAcr };

struct ViewerAction {
    FileAction file = FileAction::None;
    const DemoAsset* demo = nullptr;
    bool buildLod = false;
    bool applyGrid = false;
    bool frameGrid = false;
    bool frontView = false;
};

class ViewerPanel {
public:
    static void configure();
    void selectPreset(const DemoAsset* preset);
    ViewerAction draw(ViewerModel& model, ViewSettings& settings, const VulkanRenderer& renderer,
                      std::string& status);

private:
    enum class Tab { Scene, Lod, Surface, Shadows, Stats };
    const DemoAsset* preset_ = nullptr;
    std::optional<Tab> requestedTab_;
    bool hidden_ = false;
};
