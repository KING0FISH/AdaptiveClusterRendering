#include "ModelLoader.h"

#include "ObjLoader.h"
#include "gltf_loader.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

MeshSource loadModel(const std::filesystem::path& path)
{
    std::string extension = path.extension().u8string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    if (extension == ".obj") {
        return loadObj(path);
    }
    if (extension == ".gltf" || extension == ".glb") {
        return loadGltf(path);
    }
    throw std::runtime_error("Unsupported model format: " + extension);
}
