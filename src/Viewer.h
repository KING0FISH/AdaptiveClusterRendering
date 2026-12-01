#pragma once

#include <filesystem>
#include <string>

struct SceneData;

int runViewer(SceneData scene, std::string modelName, const std::filesystem::path& assetDirectory);
