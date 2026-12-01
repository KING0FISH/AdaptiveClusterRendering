#pragma once

#include "MeshSource.h"

#include <filesystem>

MeshSource loadModel(const std::filesystem::path& path);
