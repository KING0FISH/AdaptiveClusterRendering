#pragma once

#include "ShadowMap.h"
#include <array>

struct TeamViewSettings {
    LodSettings lod;
    ShadowSettings shadow;
    TessellationSettings tessellation;
    MeshColorMode colorMode = MeshColorMode::Shaded;
    bool wireframe = false;
    float trianglePercent = 50.0f;
};

enum class DemoView { SuzanneNear, SuzanneFar, MoundSurface, MoundEdge, ShadowWall };

struct DemoAsset {
    DemoView view;
    const char* label;
    const char* model;
    const char* heightMap = nullptr;
};
inline constexpr std::array<DemoAsset, 5> kDemoViews{{
    {DemoView::SuzanneNear, "Suzanne - near LOD", "suzanne.obj"},
    {DemoView::SuzanneFar, "Suzanne - far LOD", "suzanne.obj"},
    {DemoView::MoundSurface, "Mound - wireframe", "displacement_uv_plane.obj", "displacement_height.png"},
    {DemoView::MoundEdge, "Mound - screen edge", "displacement_uv_plane.obj", "displacement_height.png"},
    {DemoView::ShadowWall, "Wall - hidden caster", "suzanne.obj"},
}};

TeamViewSettings demoSettings(DemoView view);
OrbitCamera demoCamera(DemoView view, const PackedLodScene& mesh, VkExtent2D extent);
