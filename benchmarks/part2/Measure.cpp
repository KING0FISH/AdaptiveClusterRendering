#include "Measure.h"
#include "ViewerPanel.h"
#include "VulkanRenderer.h"

#include <GLFW/glfw3.h>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr uint32_t icelandLevels = 6;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

std::ofstream resultFile(const fs::path& path)
{
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path);
    file << std::fixed << std::setprecision(6);
    return file;
}

struct Frame {
    LodStats selected;
    uint64_t triangles;
    GpuTimings times;
};

Frame render(GLFWwindow* window, VulkanRenderer& renderer, const OrbitCamera& camera, const ViewSettings& view)
{
    for (int attempt = 0; attempt < 8; ++attempt) {
        glfwPollEvents();
        if (!renderer.prepareFrame(window)) continue;
        if (!renderer.drawFrame(camera, view.lod, view.colorMode, view.wireframe, view.shadow,
                                view.tessellation, nullptr)) continue;
        require(renderer.prepareFrame(window), "Could not read the submitted frame.");
        return {renderer.lodStats(), renderer.renderedTriangles(), renderer.gpuTimings()};
    }
    throw std::runtime_error("Could not submit a frame.");
}

struct SurfaceMode {
    const char* name;
    int level;
    bool displacement;
};
constexpr std::array<SurfaceMode, 3> modes{{{"L1_flat", 1, false}, {"L4_flat", 4, false}, {"L4_raised", 4, true}}};

ViewSettings surfaceSettings(DemoView view, const SurfaceMode& mode)
{
    auto settings = demoSettings(view);
    settings.lod = {}; // Fix the submitted mesh at LOD 0 for all three modes.
    settings.shadow.enabled = settings.shadow.ground = false;
    settings.tessellation.level = mode.level;
    settings.tessellation.displacement = mode.displacement;
    return settings;
}

void verifySurface(const std::array<Frame, 3>& frames)
{
    const auto& low = frames[0];
    const auto& high = frames[1];
    const auto& raised = frames[2];
    require(low.selected.triangles > 0 && low.selected.triangles == high.selected.triangles
            && high.selected.triangles == raised.selected.triangles, "Surface input mesh changed.");
    require(low.triangles > 0 && low.triangles < high.triangles && high.triangles == raised.triangles,
            "Unexpected tessellated or displaced triangle count.");
}

void referenceViews(GLFWwindow* window, VulkanRenderer& renderer, const fs::path& assets, const fs::path& out,
                    const SceneData& obj, const SceneData& acr, const PackedLodScene& mound)
{
    auto csv = resultFile(out / "views.csv");
    csv << "frame,view,clusters,input_triangles,output_triangles\n";
    int index = 0;
    auto record = [&](const char* name, const OrbitCamera& camera, const ViewSettings& settings) {
        auto frame = render(window, renderer, camera, settings);
        csv << index++ << ',' << name << ',' << frame.selected.clusters << ',' << frame.selected.triangles
            << ',' << frame.triangles << '\n';
        return frame;
    };

    renderer.loadHeightMap(assets / "iceland_detail.png");
    const auto packed = packScene(obj);
    renderer.uploadScene(packed);
    const auto camera = demoCamera(DemoView::Iceland, packed, renderer.framebufferExtent());
    const auto terrain = demoSettings(DemoView::Iceland);
    const auto before = record("Iceland_OBJ", camera, terrain);
    renderer.uploadScene(packScene(acr));
    const auto after = record("Iceland_ACR", camera, terrain);
    require(before.selected.levels == after.selected.levels && before.selected.clusters == after.selected.clusters
            && before.selected.triangles == after.selected.triangles && before.triangles == after.triangles
            && after.triangles > 0, "OBJ and ACR rendered different geometry.");

    renderer.loadHeightMap(assets / "displacement_height.png");
    renderer.uploadScene(mound);
    const auto centered = demoCamera(DemoView::MoundSurface, mound, renderer.framebufferExtent());
    std::array<Frame, 3> frames{};
    for (size_t i = 0; i < modes.size(); ++i)
        frames[i] = record(modes[i].name, centered, surfaceSettings(DemoView::MoundSurface, modes[i]));
    verifySurface(frames);

    const auto edge = demoCamera(DemoView::MoundEdge, mound, renderer.framebufferExtent());
    auto raised = demoSettings(DemoView::MoundEdge);
    auto flat = raised;
    flat.tessellation.displacement = false;
    auto uncull = raised;
    uncull.lod = {};
    const auto empty = record("edge_flat_culled", edge, flat);
    const auto reference = record("edge_raised_unculled", edge, uncull);
    const auto culled = record("edge_raised_culled", edge, raised);
    require(empty.selected.clusters == 0 && empty.triangles == 0 && culled.selected.clusters > 0
            && culled.triangles > 0 && culled.triangles <= reference.triangles,
            "Screen-edge displacement did not survive visibility selection.");
    csv.close();
}

double milliseconds(Clock::time_point start, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void measureStorage(VulkanRenderer& renderer, const fs::path& assets, const fs::path& out)
{
    auto csv = resultFile(out / "storage.csv");
    csv << "trial,order,source,file_bytes,lod_levels,source_triangles,open_ms,pack_ms,upload_ms,ready_ms\n";
    for (int trial = 0; trial <= 8; ++trial) {
        for (int order = 0; order < 2; ++order) {
            const bool useAcr = (trial + order) % 2 == 0;
            const auto name = useAcr ? "iceland.acr" : "iceland.obj";
            const auto path = assets / name;
            const auto bytes = fs::file_size(path);
            const auto start = Clock::now();
            const auto scene = openScene(path, icelandLevels);
            const auto opened = Clock::now();
            const auto packed = makeGridScene(packScene(scene), {});
            const auto packedAt = Clock::now();
            renderer.uploadScene(packed);
            const auto ready = Clock::now();
            require(scene.hierarchy.levels.size() == icelandLevels, "Unexpected Iceland LOD count.");
            if (trial > 0)
                csv << trial << ',' << order + 1 << ',' << name << ',' << bytes << ',' << scene.hierarchy.levels.size()
                    << ',' << scene.mesh.indices.size() / 3 << ',' << milliseconds(start, opened)
                    << ',' << milliseconds(opened, packedAt) << ',' << milliseconds(packedAt, ready)
                    << ',' << milliseconds(start, ready) << '\n';
        }
    }
    csv.close();
}

void measureSurface(GLFWwindow* window, VulkanRenderer& renderer, std::ostream& csv, const char* label,
                    DemoView view, const PackedLodScene& packed)
{
    renderer.uploadScene(packed);
    const auto camera = demoCamera(view, packed, renderer.framebufferExtent());
    for (int round = -12; round < 60; ++round) {
        std::array<Frame, 3> frames{};
        for (size_t i = 0; i < modes.size(); ++i) {
            const auto index = (static_cast<size_t>(round + 12) + i) % modes.size();
            const auto& mode = modes[index];
            const auto settings = surfaceSettings(view, mode);
            auto& frame = frames[index];
            frame = render(window, renderer, camera, settings);
            if (round < 0) continue;
            const auto main = frame.times.passMs[GpuTimings::Main];
            require(frame.times.frameMs.has_value() && main.has_value(), "Missing Vulkan timestamps.");
            csv << label << ',' << mode.name << ',' << round + 1 << ',' << settings.wireframe << ','
                << frame.selected.clusters << ',' << frame.selected.triangles << ',' << frame.triangles
                << ',' << *frame.times.frameMs << ',' << *main << '\n';
        }
        verifySurface(frames);
    }
}
} // namespace

void measurePart2Scenes(const fs::path& assets, const fs::path& output, bool framesOnly)
{
    require(fs::create_directories(output), "Choose a new output directory for each measurement.");
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    std::unique_ptr<GLFWwindow, decltype(&glfwDestroyWindow)> window(
        glfwCreateWindow(960, 640, "Part 2 measurements", nullptr, nullptr), &glfwDestroyWindow);
    require(window != nullptr, "Could not open the benchmark surface.");
    VulkanRenderer renderer;
    renderer.initialize(window.get());
    require(renderer.supportsTessellation() && renderer.supportsWireframe(), "Tessellation, pipeline statistics and wireframe are required.");
    require(framesOnly || renderer.supportsGpuTiming(), "Vulkan timestamp queries are required for timed runs.");
    require(renderer.prepareFrame(window.get()), "Could not create the benchmark swapchain.");
    const auto extent = renderer.framebufferExtent();
    require(extent.width == 960 && extent.height == 640, "Benchmark requires a 960 x 640 framebuffer.");

    const auto obj = openScene(assets / "iceland.obj", icelandLevels);
    saveSceneVerified(output / "iceland-roundtrip.acr", obj);
    const auto acr = openScene(assets / "iceland.acr");
    require(sameSceneData(obj, acr), "Shipped ACR does not match the rebuilt OBJ hierarchy.");
    const auto mound = packScene(openScene(assets / "displacement_uv_plane.obj", 8));
    referenceViews(window.get(), renderer, assets, output, obj, acr, mound);
    if (!framesOnly) {
        measureStorage(renderer, assets, output);
        auto csv = resultFile(output / "surface.csv");
        csv << "scene,mode,sample,wireframe,clusters,input_triangles,output_triangles,gpu_frame_ms,gpu_main_ms\n";
        renderer.loadHeightMap(assets / "iceland_detail.png");
        measureSurface(window.get(), renderer, csv, "Iceland", DemoView::Iceland, packScene(acr));
        renderer.loadHeightMap(assets / "displacement_height.png");
        measureSurface(window.get(), renderer, csv, "Mound", DemoView::MoundSurface, mound);
        csv.close();
    }
    auto info = resultFile(output / "run.txt");
    info << "GPU: " << renderer.gpuName() << "\nFramebuffer: " << extent.width << " x " << extent.height
         << "\nPass: six-level Iceland OBJ, verified save and shipped ACR data match"
         << "\nPass: same-view OBJ/ACR counters, fixed-input surface counts and displaced screen-edge visibility\n";
    if (!framesOnly)
        info << "Storage: one warm-up pair, eight measured pairs with alternating order\n"
             << "Surface: 12 warm-up and 60 timed frames per mode, rotating mode order\n";
    info.close();
    std::cout << "Part 2 checks passed. Results: " << fs::absolute(output).u8string() << '\n';
}
