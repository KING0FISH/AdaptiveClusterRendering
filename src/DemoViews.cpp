#include "DemoViews.h"
#include <glm/geometric.hpp>
#include <algorithm>

TeamViewSettings demoSettings(DemoView view)
{
    TeamViewSettings settings;
    switch (view) {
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
