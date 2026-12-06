#include "Viewer.h"
#include "ViewerPanel.h"
#include "SceneBuilder.h"

#include "MeshSource.h"
#include "OrbitCamera.h"
#include "ShadowMap.h"
#include "VulkanRenderer.h"

#include <GLFW/glfw3.h>
#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <commdlg.h>
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr char kViewerTitle[] = "Adaptive Cluster Rendering";

struct ViewerInput {
    double cursorX = 0.0;
    double cursorY = 0.0;
    float dragX = 0.0f;
    float dragY = 0.0f;
    float scroll = 0.0f;
    bool dragging = false;
    bool panning = false;
    float panX = 0, panY = 0;
};

class ViewerUi {
public:
    explicit ViewerUi(GLFWwindow* window)
    {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        try {
            ViewerPanel::configure();
            if (!ImGui_ImplGlfw_InitForVulkan(window, true))
                throw std::runtime_error("Could not initialize ImGui input.");
        } catch (...) {
            ImGui::DestroyContext();
            throw;
        }
    }

    ~ViewerUi()
    {
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
    }

    ViewerUi(const ViewerUi&) = delete;
    ViewerUi& operator=(const ViewerUi&) = delete;
};

ViewerModel makeModel(SceneData scene, std::string name, VulkanRenderer& renderer, const DemoAsset* demo = nullptr,
                      const SceneGrid& grid = {})
{
    const auto packed = makeGridScene(packScene(scene), grid);
    if (packed.centerRadius.w <= 0.0f || !std::isfinite(packed.centerRadius.w))
        throw std::runtime_error("Cannot frame a mesh with invalid bounds.");
    auto camera = demo ? demoCamera(demo->view, packed, renderer.framebufferExtent()) :
                         OrbitCamera(glm::vec3(packed.centerRadius), packed.centerRadius.w);
    if (grid.count > 1 && !demo) {
        camera = OrbitCamera(glm::vec3(packed.modelCenterRadius), packed.modelCenterRadius.w);
        camera.frameBounds(glm::vec3(packed.centerRadius), packed.centerRadius.w);
    }
    std::vector<LevelInfo> levels(packed.levelCount);
    for (const auto& cluster : packed.clusters) {
        auto& level = levels[cluster.geometry.w];
        level.groups = std::max(level.groups, cluster.colors.y + 1);
    }
    for (const auto& node : packed.nodes) {
        auto& level = levels[node.links.w];
        level.maxError = std::max(level.maxError, node.minimumError.w);
    }
    const auto& mesh = scene.mesh;
    bool hasUv = false;
    for (size_t i = 0; i < mesh.indices.size(); i += 3) {
        const auto uv = mesh.vertices[mesh.indices[i]].texcoord;
        const auto a = mesh.vertices[mesh.indices[i + 1]].texcoord - uv;
        const auto b = mesh.vertices[mesh.indices[i + 2]].texcoord - uv;
        if (std::abs(a.x * b.y - a.y * b.x) > 0.00000001f) {
            hasUv = true;
            break;
        }
    }
    renderer.uploadScene(packed);
    ViewerModel model{std::move(scene), std::move(levels), camera, camera, std::move(name), hasUv};
    model.modelBounds = packed.modelCenterRadius;
    model.gridBounds = packed.centerRadius;
    model.grid = model.gridDraft = grid;
    return model;
}

OrbitCamera sceneCamera(const ViewerModel& model, bool frameAll = true)
{
    OrbitCamera camera(glm::vec3(model.modelBounds), model.modelBounds.w);
    if (model.grid.count > 1) {
        if (frameAll) camera.frameBounds(glm::vec3(model.gridBounds), model.gridBounds.w);
        else camera.setSceneBounds(glm::vec3(model.gridBounds), model.gridBounds.w);
    }
    return camera;
}

void applySceneGrid(ViewerModel& model, VulkanRenderer& renderer, const SceneGrid& grid)
{
    const auto packed = makeGridScene(packScene(model.scene), grid);
    renderer.uploadScene(packed);
    model.grid = model.gridDraft = grid;
    model.gridBounds = packed.centerRadius;
    model.modelBounds = packed.modelCenterRadius;
    model.camera = sceneCamera(model);
    model.homeCamera = model.camera;
}

void handleMouseButton(GLFWwindow* window, int button, int action, int)
{
    if (button != GLFW_MOUSE_BUTTON_LEFT && button != GLFW_MOUSE_BUTTON_RIGHT) {
        return;
    }
    auto& input = *static_cast<ViewerInput*>(glfwGetWindowUserPointer(window));
    if (button == GLFW_MOUSE_BUTTON_LEFT) input.dragging = action == GLFW_PRESS;
    else input.panning = action == GLFW_PRESS;
    if (input.dragging || input.panning) {
        glfwGetCursorPos(window, &input.cursorX, &input.cursorY);
    }
}

void handleCursor(GLFWwindow* window, double x, double y)
{
    auto& input = *static_cast<ViewerInput*>(glfwGetWindowUserPointer(window));
    if (input.dragging) {
        input.dragX += static_cast<float>(x - input.cursorX);
        input.dragY += static_cast<float>(y - input.cursorY);
    }
    if (input.panning) {
        input.panX += static_cast<float>(x - input.cursorX);
        input.panY += static_cast<float>(y - input.cursorY);
    }
    input.cursorX = x;
    input.cursorY = y;
}

void handleScroll(GLFWwindow* window, double, double scrollY)
{
    auto& input = *static_cast<ViewerInput*>(glfwGetWindowUserPointer(window));
    input.scroll += static_cast<float>(scrollY);
}

void handleKey(GLFWwindow* window, int key, int, int action, int)
{
    if (action != GLFW_PRESS) {
        return;
    }
    if (key == GLFW_KEY_ESCAPE) {
        if (!ImGui::GetCurrentContext() || !ImGui::GetIO().WantCaptureKeyboard)
            glfwSetWindowShouldClose(window, GLFW_TRUE);
    }
}

void updateCamera(ViewerInput& input, OrbitCamera& camera)
{
    // Decide who gets the mouse after ImGui has processed this frame's events.
    const ImGuiIO& io = ImGui::GetIO();
    if (io.WantCaptureMouse) {
        input.dragging = input.panning = false;
    } else {
        camera.orbit(input.dragX, input.dragY);
        camera.zoom(input.scroll);
        camera.pan(input.panX, input.panY);
    }
    input.dragX = 0.0f;
    input.dragY = 0.0f;
    input.scroll = 0.0f;
    input.panX = input.panY = 0;
}

void showModelInfo(GLFWwindow* window, const ViewerModel& model)
{
    const std::string title = std::string(kViewerTitle) + " - " + model.name;
    glfwSetWindowTitle(window, title.c_str());
    std::cout << model.name << " | stored vertices: " << model.scene.mesh.vertices.size()
              << " | source triangles: " << model.scene.dataset.indices.size() / 3
              << " | base clusters: " << model.scene.dataset.clusters.size()
              << " | levels: " << model.levels.size() << std::endl;
}

#ifdef _WIN32
std::filesystem::path chooseFile(GLFWwindow* window, const wchar_t* filter, const wchar_t* extension, bool save = false)
{
    wchar_t path[32768]{};
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = glfwGetWin32Window(window);
    dialog.lpstrFilter = filter;
    dialog.lpstrFile = path;
    dialog.nMaxFile = static_cast<DWORD>(sizeof(path) / sizeof(path[0]));
    dialog.lpstrDefExt = extension;
    dialog.Flags = OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER | (save ? OFN_OVERWRITEPROMPT : OFN_FILEMUSTEXIST);
    if (save ? GetSaveFileNameW(&dialog) : GetOpenFileNameW(&dialog)) {
        return path;
    }

    const DWORD error = CommDlgExtendedError();
    if (error != 0) {
        throw std::runtime_error("Could not open the file picker (error " + std::to_string(error) + ").");
    }
    return {};
}

void handleFileAction(FileAction action, GLFWwindow* window, ViewerModel& model,
                      ViewSettings& settings, ViewerPanel& panel, VulkanRenderer& renderer,
                      std::string& status)
{
    if (action == FileAction::SaveAcr) {
        const auto path = chooseFile(window, L"Cluster scene (*.acr)\0*.acr\0", L"acr", true);
        if (!path.empty()) {
            const auto saved = saveSceneVerified(path, model.scene);
            status = "Saved " + path.filename().u8string() + " (" + std::to_string(saved.fileBytes) + " bytes).";
        }
    } else if (action == FileAction::OpenHeight) {
        const auto path = chooseFile(window, L"Height images (*.png;*.jpg;*.jpeg;*.bmp)\0*.png;*.jpg;*.jpeg;*.bmp\0", L"png");
        if (!path.empty()) {
            renderer.loadHeightMap(path);
            settings.tessellation.displacement = model.hasUv;
            settings.lod.frozen = false;
            status.clear();
        }
    } else {
        const auto path = chooseFile(
            window, L"Models and ACR (*.obj;*.gltf;*.glb;*.acr)\0*.obj;*.gltf;*.glb;*.acr\0", L"acr");
        if (!path.empty()) {
            auto loaded = openScene(path);
            const bool sameGeometry = sameSceneData(model.scene, loaded);
            auto replacement = makeModel(std::move(loaded), path.filename().u8string(), renderer, nullptr, model.grid);
            if (sameGeometry) {
                replacement.camera = model.camera;
                replacement.homeCamera = model.homeCamera;
            } else {
                panel.selectPreset(nullptr);
                settings.lod.level = 0;
                settings.tessellation.displacement = false;
            }
            model = std::move(replacement);
            settings.lod.frozen = false;
            showModelInfo(window, model);
            status.clear();
        }
    }
}
#endif

} // namespace

int runViewer(SceneData scene, std::string modelName, const std::filesystem::path& assetDirectory)
{
    ViewerInput input;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    std::unique_ptr<GLFWwindow, decltype(&glfwDestroyWindow)> window(
        glfwCreateWindow(960, 640, kViewerTitle, nullptr, nullptr), glfwDestroyWindow);
    if (!window) {
        return 1;
    }

    glfwSetWindowUserPointer(window.get(), &input);
    glfwSetMouseButtonCallback(window.get(), handleMouseButton);
    glfwSetCursorPosCallback(window.get(), handleCursor);
    glfwSetScrollCallback(window.get(), handleScroll);
    glfwSetKeyCallback(window.get(), handleKey);

    ViewerUi ui(window.get());
    VulkanRenderer renderer;
    renderer.initialize(window.get());
    const DemoAsset* initialDemo = modelName == "armadillo.acr" ? &kDemoViews.front() : nullptr;
    auto model = makeModel(std::move(scene), std::move(modelName), renderer, initialDemo,
                           initialDemo ? initialDemo->grid : SceneGrid{});
    showModelInfo(window.get(), model);

    ViewSettings settings = initialDemo ? demoSettings(initialDemo->view) : ViewSettings{};
    ViewerPanel panel;
    panel.selectPreset(initialDemo);
    std::string status;
    std::optional<SceneGrid> requestedGrid;
    while (!glfwWindowShouldClose(window.get())) {
        glfwPollEvents();
        if (glfwWindowShouldClose(window.get())) {
            break;
        }
        if (!renderer.prepareFrame(window.get())) {
            input = {};
            glfwWaitEvents();
            continue;
        }

        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        updateCamera(input, model.camera);
        const auto previousLevel = settings.lod.level;
        const auto pendingGrid = std::exchange(requestedGrid, std::nullopt);
        const auto action = panel.draw(model, settings, renderer, status);
        if (action.applyGrid) {
            const auto& grid = model.gridDraft;
            if (grid.count < 1 || grid.count > 1000 || grid.columns < 1 || grid.columns > 1000) {
                status = "Use 1 to 1000 models and 1 to 1000 models per row.";
            } else {
                requestedGrid = grid;
                status = "Preparing " + std::to_string(grid.count) + " models. Please wait...";
            }
        }
        ImGui::Render();
        renderer.drawFrame(model.camera, settings.lod, settings.colorMode, settings.wireframe, settings.shadow,
                            settings.tessellation, ImGui::GetDrawData());

        if (const auto* demo = action.demo) {
            try {
                auto source = openScene(assetDirectory / demo->model, demo->levels);
                if (demo->heightMap) renderer.loadHeightMap(assetDirectory / demo->heightMap);
                model = makeModel(std::move(source), std::filesystem::path(demo->model).filename().u8string(), renderer, demo, demo->grid);
                settings = demoSettings(demo->view);
                panel.selectPreset(demo);
                showModelInfo(window.get(), model);
                status.clear();
            } catch (const std::exception& failure) {
                status = failure.what();
            }
            input = {};
            continue;
        }
        if (pendingGrid) {
            try {
                applySceneGrid(model, renderer, *pendingGrid);
                settings.lod.frozen = false;
                panel.selectPreset(nullptr);
                status = "Applied " + std::to_string(model.grid.count) + " models (" +
                         std::to_string(std::min(model.grid.columns, model.grid.count)) + " per row).";
                std::cout << status << std::endl;
            } catch (const std::exception& failure) {
                status = "Grid failed: " + std::string(failure.what());
                std::cerr << status << std::endl;
            }
            input = {};
        }
        if (action.frameGrid) model.camera = sceneCamera(model);
        if (action.frontView) model.camera = sceneCamera(model, false);
        if (action.buildLod) {
            try {
                auto rebuilt = buildSceneLods(sourceMesh(model.scene), settings.trianglePercent * 0.01f);
                auto replacement = makeModel(std::move(rebuilt), model.name, renderer, nullptr, model.grid);
                replacement.camera = model.camera;
                replacement.homeCamera = model.homeCamera;
                model = std::move(replacement);
                settings.lod.level = uint32_t(model.levels.size() - 1);
                settings.lod.frozen = false;
                status.clear();
            } catch (const std::exception& failure) {
                settings.lod.level = previousLevel;
                status = failure.what();
                std::cerr << status << '\n';
            }
        }

#ifdef _WIN32
        if (action.file == FileAction::None) continue;
        input = {};
        try {
            handleFileAction(action.file, window.get(), model, settings, panel, renderer, status);
        } catch (const std::exception& failure) {
            status = failure.what();
            std::cerr << status << '\n';
        }
#else
        (void)action;
#endif
    }
    return 0;
}
