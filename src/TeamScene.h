#pragma once

#include "GpuLodSelection.h"
#include "SceneData.h"

// ACR is the CPU-side source of truth for both imports and cached scenes.
SceneData buildTeamScene(MeshSource mesh, float keepRatio, uint32_t maxLevels = 8);
SceneData openTeamScene(const std::filesystem::path& path, uint32_t importLevels = 1);
// Both views use the validated partition and original indexing returned by these loaders.
MeshSource teamSourceMesh(const SceneData& scene);
PackedLodScene packTeamScene(const SceneData& scene);

struct SceneGrid {
    int count = 1;
    int columns = 10;
    float spacing = 1.25f;
};

PackedLodScene makeGridScene(PackedLodScene source, const SceneGrid& grid);
