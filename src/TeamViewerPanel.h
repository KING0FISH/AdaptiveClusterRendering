#pragma once

#include "DemoViews.h"
#include "SceneData.h"
#include "TeamScene.h"

#include <optional>
#include <string>
#include <vector>

class VulkanRenderer;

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

class TeamViewerPanel {
public:
    void selectPreset(const DemoAsset* preset);
    ViewerAction draw(ViewerModel& model, TeamViewSettings& settings, const VulkanRenderer& renderer,
                      std::string& status);

private:
    enum class Tab { Scene, Lod, Surface, Shadows, Stats };
    const DemoAsset* preset_ = nullptr;
    std::optional<Tab> requestedTab_;
    bool hidden_ = false;
};
