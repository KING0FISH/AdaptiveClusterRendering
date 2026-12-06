#include "ViewerPanel.h"
#include "HeightMap.h"
#include "VulkanRenderer.h"

#include <glm/geometric.hpp>
#include <imgui.h>
#include <algorithm>
#include <iterator>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

ViewSettings demoSettings(DemoView view)
{
    ViewSettings settings;
    switch (view) {
    case DemoView::ShadowGrid:
        settings.lod.hierarchyCulling = settings.lod.hiZCulling = true;
        settings.shadow.enabled = settings.shadow.lod = settings.shadow.frustumCulling = true;
        settings.shadow.azimuth = 60.0f;
        settings.shadow.elevation = 38.0f;
        settings.shadow.range = 0.65f;
        settings.shadow.pixelError = 32.0f;
        break;
    case DemoView::Iceland:
        settings.lod.mode = LodMode::GpuLocal;
        settings.lod.pixelError = 48.0f;
        settings.lod.hierarchyCulling = settings.lod.hiZCulling = true;
        settings.shadow.ground = false;
        settings.shadow.azimuth = 240.0f;
        settings.shadow.elevation = 35.0f;
        settings.tessellation.enabled = settings.tessellation.displacement = true;
        settings.tessellation.level = 4;
        settings.tessellation.source = 1;
        settings.tessellation.amplitude = 0.002f;
        break;
    case DemoView::Sponza:
        settings.lod.hierarchyCulling = settings.lod.hiZCulling = true;
        settings.shadow.ground = false;
        settings.shadow.azimuth = 300.0f;
        settings.shadow.elevation = 35.0f;
        break;
    case DemoView::Armadillo:
        settings.lod.mode = LodMode::GpuLocal;
        settings.lod.pixelError = 32.0f;
        settings.lod.frustumCulling = true;
        settings.trianglePercent = 12.0f;
        break;
    case DemoView::SuzanneNear:
    case DemoView::SuzanneFar:
        settings.lod.mode = LodMode::GpuLocal;
        settings.colorMode = MeshColorMode::Lod;
        settings.shadow.ground = false;
        break;
    case DemoView::MoundSurface:
    case DemoView::MoundEdge: {
        const bool edge = view == DemoView::MoundEdge;
        settings.wireframe = !edge;
        settings.shadow.ground = false;
        settings.tessellation.enabled = true;
        settings.tessellation.level = edge ? 8 : 1;
        settings.tessellation.source = 1;
        settings.tessellation.midlevel = 0;
        settings.tessellation.amplitude = 0.4f;
        settings.tessellation.displacement = edge;
        settings.lod.hierarchyCulling = settings.lod.hiZCulling = edge;
        break;
    }
    case DemoView::ShadowWall:
        settings.lod.mode = LodMode::GpuLocal;
        settings.lod.testWall = settings.lod.hierarchyCulling = settings.lod.hiZCulling = true;
        settings.lod.wallScale = 1.6f;
        settings.shadow.enabled = settings.shadow.ground = settings.shadow.frustumCulling = true;
        settings.shadow.azimuth = 300.0f;
        settings.shadow.elevation = 27.0f;
        break;
    }
    return settings;
}

OrbitCamera demoCamera(DemoView view, const PackedLodScene& mesh, VkExtent2D extent)
{
    if (view == DemoView::ShadowGrid) {
        const float radius = mesh.modelCenterRadius.w;
        OrbitCamera camera({mesh.centerRadius.x, radius * 0.35f, mesh.centerRadius.z}, radius * 1.75f);
        camera.setSceneBounds(glm::vec3(mesh.centerRadius), mesh.centerRadius.w);
        camera.orbit(123.9f, 43.0f);
        return camera;
    }
    if (view == DemoView::Iceland) {
        OrbitCamera camera({-25.0f, 19.45f, 0.0f}, 15.0f);
        camera.setSceneBounds(glm::vec3(mesh.centerRadius), mesh.centerRadius.w);
        camera.orbit(143.7f, -27.9f);
        camera.zoom(-0.09f);
        return camera;
    }
    if (view == DemoView::Sponza) {
        OrbitCamera camera({-2.0f, 2.8f, 0.3f}, 2.5f);
        camera.setSceneBounds(glm::vec3(mesh.centerRadius), mesh.centerRadius.w);
        camera.orbit(358.65f, -91.25f);
        camera.zoom(-0.24f);
        return camera;
    }
    if (view == DemoView::Armadillo) {
        const float radius = mesh.modelCenterRadius.w;
        OrbitCamera camera(glm::vec3(mesh.modelCenterRadius) + glm::vec3(0, 0, -16.8f * radius), radius);
        camera.setSceneBounds(glm::vec3(mesh.centerRadius), mesh.centerRadius.w);
        camera.orbit(107.25f, 69.5f);
        camera.zoom(-8.0f);
        return camera;
    }
    const glm::vec3 center(mesh.centerRadius);
    const float radius = mesh.centerRadius.w;
    OrbitCamera camera(center, radius);
    if (view == DemoView::SuzanneFar) camera.zoom(-12);
    if (view == DemoView::MoundSurface) {
        // The UV plane is in XY. Look across it so its +Z displacement rises on screen,
        // and leave room to the left for the surface controls.
        OrbitCamera surface(center + radius * glm::vec3(-0.60f, 0.0f, 0.22f), radius);
        surface.orbit(155, -223);
        return surface;
    }
    if (view != DemoView::MoundEdge) return camera;

    // Move the flat root boxes just beyond the right plane at the actual window aspect.
    // At this angle displacement along the mesh normal brings the peak back into view.
    camera.orbit(-140, 62);
    const auto reference = camera.view(float(extent.width) / float(extent.height), float(extent.height));
    const glm::vec3 rightRow{reference.viewProjection[0][0], reference.viewProjection[1][0], reference.viewProjection[2][0]};
    const auto right = glm::normalize(rightRow);
    float shift = 0;
    for (const auto& node : mesh.nodes) {
        if (node.links.x != UINT32_MAX) continue;
        for (int i = 0; i < 8; ++i) {
            const glm::vec3 corner{i & 1 ? node.maximum.x : node.minimumError.x,
                                   i & 2 ? node.maximum.y : node.minimumError.y,
                                   i & 4 ? node.maximum.z : node.minimumError.z};
            const auto p = corner - reference.eye;
            shift = std::max(shift, glm::dot(p, reference.forward) / glm::length(rightRow) - glm::dot(p, right));
        }
    }
    OrbitCamera edge(center - right * (shift + 0.02f * radius), radius);
    edge.orbit(-140, 62);
    return edge;
}

void ViewerPanel::configure()
{
    ImGui::GetIO().IniFilename = nullptr;
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
#ifdef _WIN32
    wchar_t windowsDirectory[MAX_PATH]{};
    const UINT length = GetWindowsDirectoryW(windowsDirectory, MAX_PATH);
    if (length > 0 && length < MAX_PATH) {
        const auto fontPath = std::filesystem::path(windowsDirectory) / "Fonts" / "msyh.ttc";
        std::error_code error;
        if (std::filesystem::is_regular_file(fontPath, error)) {
            // Use the scalable system font for both controls and Unicode model names.
            ImGui::GetIO().Fonts->AddFontFromFileTTF(fontPath.u8string().c_str(), 19.0f);
        }
    }
#endif
    ImGui::StyleColorsDark();
    auto& style = ImGui::GetStyle();
    style.FontSizeBase = 19.0f;
    style.WindowPadding = {14, 12};
    style.FramePadding = {8, 4};
    style.ItemSpacing = {8, 6};
    style.WindowRounding = 8;
    style.FrameRounding = 4;
    style.PopupRounding = 4;
    style.GrabRounding = 3;
    style.TabRounding = 4;
    // The preferred Vulkan attachment converts linear UI colors to sRGB at presentation.
    style.Colors[ImGuiCol_WindowBg] = ImColor(3, 5, 8, 252);
    style.Colors[ImGuiCol_PopupBg] = ImColor(6, 9, 13);
    style.Colors[ImGuiCol_Text] = ImColor(238, 244, 245);
    style.Colors[ImGuiCol_TextDisabled] = ImColor(112, 137, 151);
    style.Colors[ImGuiCol_Border] = ImColor(18, 27, 35);
    style.Colors[ImGuiCol_Separator] = style.Colors[ImGuiCol_Border];
    style.Colors[ImGuiCol_FrameBg] = ImColor(13, 20, 28);
    style.Colors[ImGuiCol_Button] = style.Colors[ImGuiCol_FrameBg];
    style.Colors[ImGuiCol_Tab] = style.Colors[ImGuiCol_WindowBg];
    style.Colors[ImGuiCol_Header] = ImColor(13, 31, 35);
    style.Colors[ImGuiCol_TabSelected] = style.Colors[ImGuiCol_Header];
    style.Colors[ImGuiCol_ButtonHovered] = ImColor(21, 43, 49);
    style.Colors[ImGuiCol_FrameBgHovered] = style.Colors[ImGuiCol_ButtonHovered];
    style.Colors[ImGuiCol_HeaderHovered] = style.Colors[ImGuiCol_ButtonHovered];
    style.Colors[ImGuiCol_TabHovered] = style.Colors[ImGuiCol_ButtonHovered];
    style.Colors[ImGuiCol_ButtonActive] = ImColor(19, 61, 54);
    style.Colors[ImGuiCol_FrameBgActive] = style.Colors[ImGuiCol_ButtonActive];
    style.Colors[ImGuiCol_HeaderActive] = style.Colors[ImGuiCol_ButtonActive];
    style.Colors[ImGuiCol_CheckMark] = ImColor(64, 193, 155);
    style.Colors[ImGuiCol_TabSelectedOverline] = style.Colors[ImGuiCol_CheckMark];
    style.Colors[ImGuiCol_NavCursor] = style.Colors[ImGuiCol_CheckMark];
    style.Colors[ImGuiCol_SliderGrab] = ImColor(41, 120, 104);
    style.Colors[ImGuiCol_SliderGrabActive] = style.Colors[ImGuiCol_CheckMark];
}

namespace {
// Keep paired buttons on one row when their labels fit, including in a narrow window.
void sameLineIfFits(const char* nextLabel, float extraWidth = 0.0f)
{
    const auto& style = ImGui::GetStyle();
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const float needed = style.ItemSpacing.x + ImGui::CalcTextSize(nextLabel).x + 2 * style.FramePadding.x + extraWidth;
    if (ImGui::GetItemRectMax().x + needed <= right) ImGui::SameLine();
}

void fieldLabel(const char* text)
{
    ImGui::TextDisabled("%s", text);
    ImGui::SetNextItemWidth(-1);
}

void metric(const char* label, uint64_t value, const char* help)
{
    ImGui::TableNextColumn();
    ImGui::TextDisabled("%s", label);
    ImGui::SetItemTooltip("%s", help);
    ImGui::PushFont(nullptr, 25);
    ImGui::TextColored(ImGui::GetStyleColorVec4(ImGuiCol_CheckMark), "%llu", static_cast<unsigned long long>(value));
    ImGui::PopFont();
}

void drawSummary(const ViewSettings& settings, const VulkanRenderer& renderer, bool edgeDemo)
{
    if (!ImGui::BeginTable("##frameCounts", 2, ImGuiTableFlags_SizingStretchSame)) return;
    const auto& camera = renderer.lodStats();
    const bool tessellated = settings.tessellation.enabled && renderer.supportsTessellation();
    if (tessellated && !edgeDemo)
        metric("Input triangles", camera.triangles, "Selected mesh triangles entering hardware tessellation.");
    else
        metric("Camera clusters", camera.clusters, "Mesh clusters submitted by the camera in the last completed frame.");
    if (tessellated)
        metric("Output triangles", renderer.renderedTriangles(), "Mesh triangles after hardware tessellation.");
    else if (settings.shadow.enabled || settings.shadow.showMap)
        metric("Light clusters", renderer.shadowStats().clusters, "Mesh clusters submitted by the light for the shadow map.");
    else
        metric("Mesh triangles", camera.triangles, "Mesh triangles submitted after camera LOD and visibility selection.");
    ImGui::EndTable();
}

void drawScene(ViewerModel& model, ViewSettings& settings, ViewerAction& action)
{
#ifdef _WIN32
    if (ImGui::Button("Open model / ACR...")) action.file = FileAction::OpenModel;
    sameLineIfFits("Save ACR...");
    if (ImGui::Button("Save ACR...")) action.file = FileAction::SaveAcr;
#endif
    fieldLabel("Colors");
    int color = static_cast<int>(settings.colorMode);
    if (ImGui::Combo("##colors", &color, "Shaded\0Cluster\0Group\0LOD\0"))
        settings.colorMode = static_cast<MeshColorMode>(color);
    ImGui::Text("Stored LOD levels: %zu", model.levels.size());
    ImGui::SeparatorText("Test scene");
    fieldLabel("Model count");
    ImGui::InputInt("##modelCount", &model.gridDraft.count, 1, 100);
    fieldLabel("Models per row");
    ImGui::InputInt("##columns", &model.gridDraft.columns, 1, 10);
    fieldLabel("Spacing (model diameters)");
    ImGui::SliderFloat("##spacing", &model.gridDraft.spacing, 0.25f, 5.0f, "%.2f");
    if (ImGui::Button("Apply grid")) action.applyGrid = true;
    ImGui::SetItemTooltip("Reuse this model and its LOD hierarchy at every grid position. Up to 1000 models.");
    sameLineIfFits("Single model");
    if (ImGui::Button("Single model")) {
        model.gridDraft.count = 1;
        action.applyGrid = true;
    }
    ImGui::Text("Active models: %d", model.grid.count);
    ImGui::Text("Full-detail scene: %llu triangles",
                static_cast<unsigned long long>(model.scene.dataset.indices.size() / 3) * model.grid.count);
    if (ImGui::Button("Frame scene")) action.frameGrid = true;
    sameLineIfFits("Front row");
    if (ImGui::Button("Front row")) action.frontView = true;
    ImGui::TextDisabled("Left drag: orbit. Right drag: pan.");
    ImGui::TextDisabled("ACR saves the source model and LODs.");
    if (ImGui::CollapsingHeader("Mesh details")) {
        ImGui::Text("Stored vertices: %zu", model.scene.mesh.vertices.size());
        ImGui::Text("Per-model source triangles: %zu", model.scene.dataset.indices.size() / 3);
        ImGui::Text("Base clusters: %zu", model.scene.dataset.clusters.size());
        ImGui::Text("Usable UVs: %s", model.hasUv ? "yes" : "no");
    }
}

void hierarchyControl(LodSettings& lod)
{
    ImGui::Checkbox("Hierarchy culling", &lod.hierarchyCulling);
    ImGui::SetItemTooltip("Reject a whole group when its parent bounds are outside the view or occluded.");
}

void drawLod(const ViewerModel& model, ViewSettings& settings, ViewerAction& action)
{
    auto& lod = settings.lod;
    ImGui::BeginDisabled(lod.frozen);
    fieldLabel("LOD mode");
    int mode = static_cast<int>(lod.mode);
    if (ImGui::Combo("##lodMode", &mode, "Manual level\0Distance LOD\0GPU local LOD\0"))
        lod.mode = static_cast<LodMode>(mode);
    if (model.levels.size() == 1) {
        ImGui::TextWrapped("Build LOD to use more than one level.");
    } else if (lod.mode == LodMode::Manual) {
        fieldLabel("LOD level");
        int level = static_cast<int>(lod.level);
        if (ImGui::SliderInt("##level", &level, 0, static_cast<int>(model.levels.size()) - 1))
            lod.level = static_cast<uint32_t>(level);
    } else if (lod.mode == LodMode::GpuLocal) {
        fieldLabel("Screen error");
        ImGui::SliderFloat("##error", &lod.pixelError, 0.1f, 2048.0f, "%.1f px", ImGuiSliderFlags_Logarithmic);
    }
    ImGui::EndDisabled();
    if (ImGui::Button("Build LOD")) action.buildLod = true;
    sameLineIfFits("Settings");
    if (ImGui::Button("Settings")) ImGui::OpenPopup("Build settings");
    if (ImGui::BeginPopup("Build settings")) {
        ImGui::TextUnformatted("Triangles kept per level");
        ImGui::SetNextItemWidth(180.0f);
        ImGui::SliderFloat("##keep", &settings.trianglePercent, 5.0f, 100.0f, "%.0f%%");
        ImGui::EndPopup();
    }

    ImGui::SeparatorText("Camera culling");
    ImGui::BeginDisabled(lod.frozen);
    bool frustum = lod.frustumCulling || lod.hierarchyCulling;
    ImGui::BeginDisabled(lod.hierarchyCulling);
    if (ImGui::Checkbox("Frustum culling", &frustum)) lod.frustumCulling = frustum;
    ImGui::EndDisabled();
    if (lod.hierarchyCulling && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("Hierarchy culling includes frustum tests.");
    hierarchyControl(lod);
    ImGui::Checkbox("Hi-Z culling", &lod.hiZCulling);
    ImGui::EndDisabled();
    if (ImGui::CollapsingHeader("Test wall and bounds")) {
        ImGui::BeginDisabled(lod.frozen);
        ImGui::Checkbox("Test wall", &lod.testWall);
        if (lod.testWall) {
            fieldLabel("Wall size");
            ImGui::SliderFloat("##wall", &lod.wallScale, 0.5f, 3.0f, "%.1f");
        }
        ImGui::EndDisabled();
        ImGui::Checkbox("Cluster bounds", &lod.showBounds);
        if (lod.frozen && lod.testWall) ImGui::Checkbox("Hide wall (frozen)", &lod.hideFrozenWall);
    }
}

void drawTessLevel(int& level)
{
    fieldLabel("Tess level");
    const auto& style = ImGui::GetStyle();
    if (ImGui::GetContentRegionAvail().x < 8 * (ImGui::CalcTextSize("8").x + 2 * style.FramePadding.x + 4)) {
        ImGui::SliderInt("##tessLevel", &level, 1, 8);
        return;
    }
    if (!ImGui::BeginTable("##levels", 8, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoPadOuterX)) return;
    for (int i = 1; i <= 8; ++i) {
        ImGui::TableNextColumn();
        const bool selected = level == i;
        if (selected) {
            ImGui::PushStyleColor(ImGuiCol_Button, style.Colors[ImGuiCol_CheckMark]);
            ImGui::PushStyleColor(ImGuiCol_Text, style.Colors[ImGuiCol_WindowBg]);
        }
        const char label[] = {static_cast<char>('0' + i), '\0'};
        if (ImGui::Button(label, {-1.0f, 0.0f})) level = i;
        if (selected) ImGui::PopStyleColor(2);
    }
    ImGui::EndTable();
}

void drawSurface(const ViewerModel& model, ViewSettings& settings, const VulkanRenderer& renderer,
                 bool edgeDemo, ViewerAction& action)
{
    auto& tess = settings.tessellation;
    ImGui::BeginDisabled(!renderer.supportsWireframe());
    ImGui::Checkbox("Wireframe", &settings.wireframe);
    ImGui::EndDisabled();
    if (!renderer.supportsTessellation()) {
        ImGui::TextWrapped("Hardware tessellation and pipeline statistics are required for surface detail.");
        return;
    }
    sameLineIfFits("Tessellation", ImGui::GetFrameHeight());
    ImGui::BeginDisabled(settings.lod.frozen);
    ImGui::Checkbox("Tessellation", &tess.enabled);
    if (tess.enabled) {
        drawTessLevel(tess.level);
        const auto& height = renderer.heightMap();
        const bool canUseMap = model.hasUv && !height.name().empty();
        ImGui::BeginDisabled(tess.source == 1 && !canUseMap);
        ImGui::Checkbox("Displacement", &tess.displacement);
        ImGui::EndDisabled();
        if (tess.displacement) {
            fieldLabel("Amplitude");
            ImGui::SliderFloat("##amplitude", &tess.amplitude, 0.0f, 0.4f, "%.3f");
        }
        if (tess.source == 1 && !canUseMap)
            ImGui::TextWrapped("%s", model.hasUv ? "Open a height map in Height settings." : "Height maps need a mesh with UVs.");
        if (edgeDemo) {
            ImGui::SeparatorText("Camera culling");
            hierarchyControl(settings.lod);
            ImGui::Checkbox("Hi-Z culling", &settings.lod.hiZCulling);
        }
        if (ImGui::CollapsingHeader("Height settings")) {
            fieldLabel("Height source");
            if (ImGui::Combo("##source", &tess.source, "Waves\0Height map\0") && tess.source == 1 && !canUseMap)
                tess.displacement = false;
            if (tess.source == 1) {
#ifdef _WIN32
                if (ImGui::Button("Open height map...")) action.file = FileAction::OpenHeight;
#endif
                if (!height.name().empty())
                    ImGui::TextWrapped("%s  (%u x %u)", height.name().c_str(), height.width(), height.height());
                fieldLabel("Zero height");
                ImGui::SliderFloat("##zero", &tess.midlevel, 0.0f, 1.0f, "%.2f");
                fieldLabel("UV repeat");
                ImGui::SliderFloat("##uvRepeat", &tess.uvScale, 0.25f, 8.0f, "%.2f");
                ImGui::Checkbox("Flip V", &tess.flipV);
            } else {
                fieldLabel("Frequency");
                ImGui::SliderFloat("##frequency", &tess.frequency, 3.0f, 24.0f, "%.1f");
            }
        }
    }
    ImGui::EndDisabled();
}

void drawShadows(ViewSettings& settings, bool wallDemo)
{
    auto& shadow = settings.shadow;
    auto& lod = settings.lod;
    ImGui::Checkbox("Shadows", &shadow.enabled);
    sameLineIfFits("Shadow map", ImGui::GetFrameHeight());
    if (ImGui::Checkbox("Shadow map", &shadow.showMap) && shadow.showMap) lod.depthView = 0;
    if (wallDemo) {
        ImGui::BeginDisabled(lod.frozen);
        ImGui::Checkbox("Hi-Z culling", &lod.hiZCulling);
        ImGui::EndDisabled();
        ImGui::SetItemTooltip("Remove camera-occluded clusters while the light keeps its own caster list.");
    }
    ImGui::BeginDisabled(lod.frozen);
    ImGui::Checkbox("Ground plane", &shadow.ground);
    ImGui::EndDisabled();
    fieldLabel("Sun angle");
    ImGui::SliderFloat("##sunAngle", &shadow.azimuth, 0.0f, 360.0f, "%.0f deg");
    fieldLabel("Sun height");
    ImGui::SliderFloat("##sunHeight", &shadow.elevation, 10.0f, 85.0f, "%.0f deg");
    if (ImGui::CollapsingHeader("Light settings")) {
        ImGui::BeginDisabled(!shadow.enabled && !shadow.showMap);
        ImGui::Checkbox("Light culling", &shadow.frustumCulling);
        ImGui::Checkbox("Shadow LOD", &shadow.lod);
        if (shadow.lod) {
            fieldLabel("Shadow error");
            ImGui::SliderFloat("##shadowError", &shadow.pixelError, 0.1f, 512.0f, "%.1f px", ImGuiSliderFlags_Logarithmic);
        }
        fieldLabel("Map range");
        ImGui::SliderFloat("##mapRange", &shadow.range, 0.5f, 4.0f, "%.1f");
        ImGui::EndDisabled();
    }
}

void drawStats(const ViewerModel& model, ViewSettings& settings, const VulkanRenderer& renderer)
{
    auto& lod = settings.lod;
    const auto& stats = renderer.lodStats();
    const auto& gpu = renderer.gpuTimings();
    if (ImGui::CollapsingHeader("GPU timing", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (!renderer.supportsGpuTiming()) ImGui::TextDisabled("GPU timestamps unavailable.");
        else if (!gpu.frameMs) ImGui::TextDisabled("Waiting for a frame...");
        else {
            ImGui::Text("GPU frame: %.3f ms", *gpu.frameMs);
            ImGui::SetItemTooltip("Last completed GPU frame, including the viewer UI.");
            if (ImGui::TreeNode("Pass timings")) {
                constexpr const char* labels[] = {"Shadow", "LOD / frustum", "Depth + pyramid", "Hi-Z cull", "Main draw"};
                static_assert(std::size(labels) == GpuTimings::PassCount);
                for (size_t i = 0; i < gpu.passMs.size(); ++i) {
                    if (gpu.passMs[i]) ImGui::Text("%s: %.3f ms", labels[i], *gpu.passMs[i]);
                    else ImGui::TextDisabled("%s: skipped", labels[i]);
                }
                ImGui::TreePop();
            }
        }
    }
    if (ImGui::CollapsingHeader("LOD and draw counts")) {
        ImGui::Text("Selected mesh triangles: %u", stats.triangles);
        if (settings.tessellation.enabled) ImGui::Text("Output triangles: %llu", static_cast<unsigned long long>(renderer.renderedTriangles()));
        if (settings.shadow.enabled || settings.shadow.showMap) {
            ImGui::Text("Light clusters: %u", renderer.shadowStats().clusters);
            ImGui::Text("Shadow triangles: %u", renderer.shadowStats().triangles);
        }
        if (lod.mode == LodMode::Manual) {
            const auto& level = model.levels[lod.level];
            ImGui::Text("Groups: %u   Level error: %.5g", level.groups, level.maxError);
        }
        for (size_t i = 0; i < model.levels.size(); ++i)
            if (stats.levels[i]) ImGui::Text("LOD %zu: %u clusters", i, stats.levels[i]);
    }
    if (ImGui::CollapsingHeader("Culling details")) {
        ImGui::Text("Occluded clusters: %u", stats.occluded);
        if (lod.hierarchyCulling) {
            ImGui::Text("Parent tests: %u  (rejected: %u)", stats.parentsTested, stats.parentsRejected);
            ImGui::Text("Parent tests skipped: %u", stats.parentTestsSkipped);
            ImGui::Text("Cluster tests skipped");
            ImGui::Text("Frustum: %u   Hi-Z: %u", stats.frustumTestsSkipped, stats.occlusionTestsSkipped);
        }
        if (!lod.frozen && ImGui::Button("Freeze results")) lod.frozen = true;
        fieldLabel("Depth view");
        if (ImGui::Combo("##depth", &lod.depthView, "Off\0Depth\0Hi-Z\0") && lod.depthView != 0)
            settings.shadow.showMap = false;
        if (lod.depthView == 2) {
            const int maxMip = std::max(0, static_cast<int>(renderer.depthMipCount()) - 1);
            lod.depthMip = std::clamp(lod.depthMip, 0, maxMip);
            fieldLabel("Hi-Z mip");
            ImGui::SliderInt("##mip", &lod.depthMip, 0, maxMip);
        }
    }
}
} // namespace

void ViewerPanel::selectPreset(const DemoAsset* preset)
{
    preset_ = preset;
    if (!preset) requestedTab_ = Tab::Scene;
    else if (preset->heightMap) requestedTab_ = Tab::Surface;
    else if (preset->view == DemoView::ShadowWall || preset->view == DemoView::ShadowGrid) requestedTab_ = Tab::Shadows;
    else requestedTab_ = Tab::Lod;
}

ViewerAction ViewerPanel::draw(ViewerModel& model, ViewSettings& settings, const VulkanRenderer& renderer,
                                   std::string& status)
{
    ViewerAction action;
    if (ImGui::IsKeyPressed(ImGuiKey_F1, false)) hidden_ = !hidden_;
    if (!ImGui::GetIO().WantTextInput && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) &&
        (ImGui::IsKeyPressed(ImGuiKey_F2, false) || ImGui::IsKeyPressed(ImGuiKey_R, false)))
        model.camera = model.homeCamera;
    const auto display = ImGui::GetIO().DisplaySize;
    const float margin = std::clamp(std::min(display.x, display.y) * 0.018f, 4.0f, 12.0f);
    ImGui::SetNextWindowPos({margin, margin});
    auto flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize |
                 ImGuiWindowFlags_NoSavedSettings;
    if (hidden_) {
        if (ImGui::Begin("##restoreControls", nullptr, flags) && ImGui::Button("Show controls")) hidden_ = false;
        ImGui::End();
        return action;
    }
    const float width = std::min(std::clamp(display.x * 0.36f, 320.0f, 372.0f), std::max(1.0f, display.x - 2 * margin));
    const float height = std::clamp(display.y - 2 * margin, 1.0f, 600.0f);
    const bool scrollBody = height >= 410.0f && width >= 308.0f;
    if (scrollBody) flags |= ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    ImGui::SetNextWindowSize({width, 0});
    ImGui::SetNextWindowSizeConstraints({width, 0}, {width, height});
    if (ImGui::Begin("Viewer controls", nullptr, flags)) {
        ImGui::PushFont(nullptr, 23);
        ImGui::TextWrapped("%s", model.name.c_str());
        ImGui::PopFont();
        fieldLabel("Demo views");
        if (ImGui::BeginCombo("##presets", preset_ ? preset_->label : "Choose a preset...")) {
            for (const auto& entry : kDemoViews) {
                const bool supported = !entry.heightMap || (renderer.supportsTessellation() &&
                                       (entry.view != DemoView::MoundSurface || renderer.supportsWireframe()));
                ImGui::BeginDisabled(!supported);
                if (ImGui::Selectable(entry.label, preset_ == &entry)) action.demo = &entry;
                ImGui::EndDisabled();
                if (!supported && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    ImGui::SetTooltip("This preset requires hardware tessellation%s.", entry.view == DemoView::MoundSurface ? " and wireframe" : "");
            }
            ImGui::EndCombo();
        }
        const bool edgeDemo = preset_ && preset_->view == DemoView::MoundEdge;
        drawSummary(settings, renderer, edgeDemo);
        Tab tab = requestedTab_.value_or(Tab::Scene);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {4.0f, ImGui::GetStyle().FramePadding.y});
        if (ImGui::BeginTabBar("##tabs", ImGuiTabBarFlags_DrawSelectedOverline | ImGuiTabBarFlags_FittingPolicyShrink)) {
            const auto item = [&](Tab value, const char* label) {
                if (ImGui::BeginTabItem(label, nullptr, requestedTab_ == value ? ImGuiTabItemFlags_SetSelected : 0)) {
                    tab = value;
                    ImGui::EndTabItem();
                }
            };
            item(Tab::Scene, "Scene");
            item(Tab::Lod, "LOD");
            item(Tab::Surface, "Surface");
            item(Tab::Shadows, "Shadows");
            item(Tab::Stats, "Stats");
            ImGui::EndTabBar();
        }
        ImGui::PopStyleVar();
        if (!status.empty()) {
            ImGui::TextWrapped("%s", status.c_str());
            if (ImGui::SmallButton("Dismiss")) status.clear();
        }
        ImGui::PushID(static_cast<int>(tab));
        if (scrollBody) {
            const auto& style = ImGui::GetStyle();
            const float footer = ImGui::GetFrameHeightWithSpacing() + 2 * style.ItemSpacing.y + style.WindowPadding.y + 2;
            ImGui::SetNextWindowSizeConstraints({0, 0}, {width, std::max(ImGui::GetFrameHeight(), height - ImGui::GetCursorPosY() - footer)});
            ImGui::BeginChild("##body", {0, 0}, ImGuiChildFlags_AutoResizeY);
        }
        if (requestedTab_ == tab) ImGui::SetScrollY(0);
        requestedTab_.reset();
        if (settings.lod.frozen && ImGui::Button("Resume live")) settings.lod.frozen = false;
        switch (tab) {
        case Tab::Scene: drawScene(model, settings, action); break;
        case Tab::Lod: drawLod(model, settings, action); break;
        case Tab::Surface: drawSurface(model, settings, renderer, edgeDemo, action); break;
        case Tab::Shadows: drawShadows(settings, preset_ && preset_->view == DemoView::ShadowWall); break;
        case Tab::Stats: drawStats(model, settings, renderer); break;
        }
        if (scrollBody) ImGui::EndChild();
        ImGui::PopID();
        ImGui::Separator();
        if (ImGui::Button("Reset camera")) model.camera = model.homeCamera;
        ImGui::SetItemTooltip("F2 or R restores the starting camera of this scene or preset.");
        sameLineIfFits("Hide controls");
        if (ImGui::Button("Hide controls")) hidden_ = true;
        ImGui::SetItemTooltip("F1 toggles the panel.");
    }
    ImGui::End();
    return action;
}
