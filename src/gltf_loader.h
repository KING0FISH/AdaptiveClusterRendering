#pragma once

#include "MeshSource.h"

#include <filesystem>

MeshSource loadGltf(const std::filesystem::path& path);
