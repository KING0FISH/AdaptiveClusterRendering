#include "ModelLoader.h"
#include "tiny_gltf_v3.h"

#include <tiny_obj_loader.h>
#include <glm/geometric.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {

glm::vec3 readVec3(const std::vector<tinyobj::real_t>& values, int index, const char* attribute)
{
    if (index < 0 || static_cast<size_t>(index) >= values.size() / 3) {
        throw std::runtime_error(std::string("Invalid OBJ ") + attribute + " index.");
    }

    const size_t offset = static_cast<size_t>(index) * 3;
    const glm::vec3 value{values[offset], values[offset + 1], values[offset + 2]};
    if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z)) {
        throw std::runtime_error(std::string("Invalid OBJ ") + attribute + " value.");
    }
    return value;
}

glm::vec2 readTexcoord(const tinyobj::attrib_t& attributes, int index)
{
    if (index < 0) {
        return glm::vec2(0.0f);
    }
    if (static_cast<size_t>(index) >= attributes.texcoords.size() / 2) {
        throw std::runtime_error("Invalid OBJ texture coordinate index.");
    }
    const size_t offset = static_cast<size_t>(index) * 2;
    const glm::vec2 texcoord{attributes.texcoords[offset], attributes.texcoords[offset + 1]};
    if (!std::isfinite(texcoord.x) || !std::isfinite(texcoord.y)) {
        throw std::runtime_error("Invalid OBJ texture coordinate.");
    }
    return texcoord;
}

MeshSource loadObj(const std::filesystem::path& path)
{
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Cannot open OBJ file: " + path.u8string());
    }

    tinyobj::attrib_t attributes;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warning;
    std::string error;
    if (!tinyobj::LoadObj(&attributes, &shapes, &materials, &warning, &error, &file, nullptr)) {
        throw std::runtime_error("Cannot read OBJ file: " + path.u8string() + "\n" + error);
    }
    if (!warning.empty()) {
        std::cerr << warning;
    }

    MeshSource mesh;
    // An OBJ position can be split by a UV seam or a hard normal.
    std::map<std::tuple<int, int, int>, uint32_t> vertexIndices;
    for (const auto& shape : shapes) {
        const auto& corners = shape.mesh.indices;
        if (corners.size() % 3 != 0 ||
            std::any_of(shape.mesh.num_face_vertices.begin(), shape.mesh.num_face_vertices.end(),
                        [](unsigned int count) { return count != 3; })) {
            throw std::runtime_error("OBJ contains a face that could not be triangulated.");
        }
        if (corners.size() > std::numeric_limits<uint32_t>::max() - mesh.indices.size()) {
            throw std::runtime_error("OBJ has too many triangle indices.");
        }

        for (size_t i = 0; i < corners.size(); i += 3) {
            const auto* triangle = &corners[i];
            glm::vec3 positions[3];
            for (size_t j = 0; j < 3; ++j) {
                positions[j] = readVec3(attributes.vertices, triangle[j].vertex_index, "position");
            }
            const glm::vec3 cross = glm::cross(positions[1] - positions[0], positions[2] - positions[0]);
            const float length = glm::length(cross);
            const glm::vec3 faceNormal = length > 0.0f && std::isfinite(length)
                ? cross / length
                : glm::vec3(0.0f, 1.0f, 0.0f);

            for (size_t j = 0; j < 3; ++j) {
                const auto& corner = triangle[j];
                Vertex vertex{positions[j], faceNormal, readTexcoord(attributes, corner.texcoord_index)};
                const auto vertexIndex = static_cast<uint32_t>(mesh.vertices.size());
                if (corner.normal_index >= 0) {
                    const glm::vec3 normal = readVec3(attributes.normals, corner.normal_index, "normal");
                    if (glm::dot(normal, normal) > 0.0f) {
                        const auto key = std::make_tuple(corner.vertex_index, corner.normal_index, corner.texcoord_index);
                        const auto [entry, inserted] = vertexIndices.try_emplace(key, vertexIndex);
                        if (!inserted) {
                            mesh.indices.push_back(entry->second);
                            continue;
                        }
                        vertex.normal = normal;
                    }
                }

                mesh.indices.push_back(vertexIndex);
                mesh.vertices.push_back(vertex);
                mesh.positionIds.push_back(static_cast<uint32_t>(corner.vertex_index));
            }
        }
    }
    if (mesh.indices.empty()) {
        throw std::runtime_error("OBJ has no triangle faces: " + path.u8string());
    }
    return mesh;
}

struct ParsedModel {
    tg3_model model{};
    tg3_error_stack errors{};

    ParsedModel()
    {
        tg3_error_stack_init(&errors);
    }

    ~ParsedModel()
    {
        tg3_model_free(&model);
        tg3_error_stack_free(&errors);
    }

    ParsedModel(const ParsedModel&) = delete;
    ParsedModel& operator=(const ParsedModel&) = delete;
};

int findAttribute(const tg3_primitive& primitive, const char* name)
{
    for (uint32_t i = 0; i < primitive.attributes_count; ++i) {
        if (tg3_str_equals_cstr(primitive.attributes[i].key, name)) {
            return primitive.attributes[i].value;
        }
    }
    return -1;
}

const uint8_t* accessorData(const tg3_model& model, const tg3_accessor& accessor,
                            uint64_t elementCount, uint32_t elementSize, uint32_t& stride)
{
    if (accessor.buffer_view < 0 ||
        static_cast<uint32_t>(accessor.buffer_view) >= model.buffer_views_count) {
        throw std::runtime_error("glTF accessor has no valid buffer view.");
    }
    const tg3_buffer_view& view = model.buffer_views[accessor.buffer_view];
    if (view.buffer < 0 || static_cast<uint32_t>(view.buffer) >= model.buffers_count) {
        throw std::runtime_error("glTF buffer view has no valid buffer.");
    }
    const tg3_buffer& buffer = model.buffers[view.buffer];
    const int32_t accessorStride = tg3_accessor_byte_stride(&accessor, &view);
    if (accessorStride < static_cast<int32_t>(elementSize)) {
        throw std::runtime_error("glTF accessor has an invalid element stride.");
    }
    stride = static_cast<uint32_t>(accessorStride);

    if (elementCount > 0 &&
        elementCount - 1 > (std::numeric_limits<uint64_t>::max() - elementSize) / stride) {
        throw std::runtime_error("glTF accessor byte range overflows.");
    }
    const uint64_t requiredBytes = elementCount == 0 ? 0 : (elementCount - 1) * stride + elementSize;
    if (accessor.byte_offset > view.byte_length ||
        requiredBytes > view.byte_length - accessor.byte_offset ||
        view.byte_offset > buffer.data.count ||
        accessor.byte_offset > buffer.data.count - view.byte_offset ||
        requiredBytes > buffer.data.count - view.byte_offset - accessor.byte_offset) {
        throw std::runtime_error("glTF accessor exceeds its buffer view.");
    }
    return buffer.data.data + view.byte_offset + accessor.byte_offset;
}

glm::vec3 readVec3(const uint8_t* data, uint32_t stride, uint64_t index)
{
    float values[3];
    std::memcpy(values, data + index * stride, sizeof(values));
    const glm::vec3 value(values[0], values[1], values[2]);
    if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z)) {
        throw std::runtime_error("glTF contains a non-finite vertex attribute.");
    }
    return value;
}

glm::vec2 readVec2(const uint8_t* data, uint32_t stride, uint64_t index)
{
    float values[2];
    std::memcpy(values, data + index * stride, sizeof(values));
    const glm::vec2 value(values[0], values[1]);
    if (!std::isfinite(value.x) || !std::isfinite(value.y)) {
        throw std::runtime_error("glTF contains a non-finite texture coordinate.");
    }
    return value;
}

uint32_t readIndex(const uint8_t* data, uint32_t stride, uint64_t index, int32_t componentType)
{
    const uint8_t* element = data + index * stride;
    switch (componentType) {
    case TG3_COMPONENT_TYPE_UNSIGNED_BYTE:
        return *element;
    case TG3_COMPONENT_TYPE_UNSIGNED_SHORT: {
        uint16_t value;
        std::memcpy(&value, element, sizeof(value));
        return value;
    }
    case TG3_COMPONENT_TYPE_UNSIGNED_INT: {
        uint32_t value;
        std::memcpy(&value, element, sizeof(value));
        return value;
    }
    default:
        throw std::runtime_error("glTF indices must use an unsigned integer component type.");
    }
}

void appendPrimitive(const tg3_model& model, const tg3_primitive& primitive, MeshSource& mesh)
{
    if (primitive.mode != TG3_MODE_TRIANGLES) {
        return;
    }

    const int positionIndex = findAttribute(primitive, "POSITION");
    if (positionIndex < 0 || static_cast<uint32_t>(positionIndex) >= model.accessors_count) {
        throw std::runtime_error("glTF triangle primitive has no valid POSITION accessor.");
    }
    const tg3_accessor& positionsAccessor = model.accessors[positionIndex];
    if (positionsAccessor.type != TG3_TYPE_VEC3 ||
        positionsAccessor.component_type != TG3_COMPONENT_TYPE_FLOAT ||
        positionsAccessor.sparse.is_sparse) {
        throw std::runtime_error("glTF POSITION must be a non-sparse FLOAT VEC3 accessor.");
    }
    if (positionsAccessor.count > std::numeric_limits<uint32_t>::max() - mesh.vertices.size()) {
        throw std::runtime_error("glTF model has too many vertices.");
    }

    uint32_t positionStride = 0;
    const uint8_t* positions = accessorData(model, positionsAccessor, positionsAccessor.count,
                                            sizeof(float) * 3, positionStride);

    const tg3_accessor* normalsAccessor = nullptr;
    const uint8_t* normals = nullptr;
    uint32_t normalStride = 0;
    const int normalIndex = findAttribute(primitive, "NORMAL");
    if (normalIndex >= 0 && static_cast<uint32_t>(normalIndex) < model.accessors_count) {
        normalsAccessor = &model.accessors[normalIndex];
        if (normalsAccessor->type == TG3_TYPE_VEC3 &&
            normalsAccessor->component_type == TG3_COMPONENT_TYPE_FLOAT &&
            !normalsAccessor->sparse.is_sparse &&
            normalsAccessor->count == positionsAccessor.count) {
            normals = accessorData(model, *normalsAccessor, normalsAccessor->count,
                                   sizeof(float) * 3, normalStride);
        }
    }

    const uint8_t* texcoords = nullptr;
    uint32_t texcoordStride = 0;
    const int texcoordIndex = findAttribute(primitive, "TEXCOORD_0");
    if (texcoordIndex >= 0 && static_cast<uint32_t>(texcoordIndex) < model.accessors_count) {
        const tg3_accessor& accessor = model.accessors[texcoordIndex];
        if (accessor.type == TG3_TYPE_VEC2 &&
            accessor.component_type == TG3_COMPONENT_TYPE_FLOAT &&
            !accessor.sparse.is_sparse &&
            accessor.count == positionsAccessor.count) {
            texcoords = accessorData(model, accessor, accessor.count, sizeof(float) * 2, texcoordStride);
        }
    }

    const uint32_t vertexOffset = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.reserve(mesh.vertices.size() + static_cast<size_t>(positionsAccessor.count));
    mesh.positionIds.reserve(mesh.positionIds.size() + static_cast<size_t>(positionsAccessor.count));

    for (uint64_t i = 0; i < positionsAccessor.count; ++i) {
        Vertex vertex{};
        vertex.position = readVec3(positions, positionStride, i);
        if (normals) {
            vertex.normal = readVec3(normals, normalStride, i);
            const float length = glm::length(vertex.normal);
            vertex.normal = length > 0.0f ? vertex.normal / length : glm::vec3(0.0f);
        }
        if (texcoords) {
            vertex.texcoord = readVec2(texcoords, texcoordStride, i);
        }
        mesh.vertices.push_back(vertex);
        mesh.positionIds.push_back(vertexOffset + static_cast<uint32_t>(i));
    }

    const size_t firstIndex = mesh.indices.size();
    if (primitive.indices >= 0) {
        if (static_cast<uint32_t>(primitive.indices) >= model.accessors_count) {
            throw std::runtime_error("glTF primitive has an invalid index accessor.");
        }
        const tg3_accessor& accessor = model.accessors[primitive.indices];
        if (accessor.type != TG3_TYPE_SCALAR || accessor.sparse.is_sparse) {
            throw std::runtime_error("glTF index accessor must be a non-sparse SCALAR.");
        }
        const int32_t componentSize = tg3_component_size(accessor.component_type);
        if (componentSize != 1 && componentSize != 2 && componentSize != 4) {
            throw std::runtime_error("glTF index accessor has an unsupported component type.");
        }
        uint32_t stride = 0;
        const uint8_t* data = accessorData(model, accessor, accessor.count,
                                           static_cast<uint32_t>(componentSize), stride);
        if (accessor.count % 3 != 0) {
            throw std::runtime_error("glTF triangle index count is not divisible by three.");
        }
        mesh.indices.reserve(firstIndex + static_cast<size_t>(accessor.count));
        for (uint64_t i = 0; i < accessor.count; ++i) {
            const uint32_t index = readIndex(data, stride, i, accessor.component_type);
            if (index >= positionsAccessor.count) {
                throw std::runtime_error("glTF index references a vertex outside POSITION.");
            }
            mesh.indices.push_back(vertexOffset + index);
        }
    } else {
        if (positionsAccessor.count % 3 != 0) {
            throw std::runtime_error("glTF non-indexed triangle vertex count is not divisible by three.");
        }
        mesh.indices.reserve(firstIndex + static_cast<size_t>(positionsAccessor.count));
        for (uint64_t i = 0; i < positionsAccessor.count; ++i) {
            mesh.indices.push_back(vertexOffset + static_cast<uint32_t>(i));
        }
    }

    if (!normals) {
        for (size_t i = firstIndex; i < mesh.indices.size(); i += 3) {
            Vertex& a = mesh.vertices[mesh.indices[i]];
            Vertex& b = mesh.vertices[mesh.indices[i + 1]];
            Vertex& c = mesh.vertices[mesh.indices[i + 2]];
            const glm::vec3 faceNormal = glm::cross(b.position - a.position, c.position - a.position);
            a.normal += faceNormal;
            b.normal += faceNormal;
            c.normal += faceNormal;
        }
        for (uint64_t i = 0; i < positionsAccessor.count; ++i) {
            Vertex& vertex = mesh.vertices[vertexOffset + static_cast<uint32_t>(i)];
            const float length = glm::length(vertex.normal);
            vertex.normal = length > 0.0f && std::isfinite(length)
                ? vertex.normal / length
                : glm::vec3(0.0f, 1.0f, 0.0f);
        }
    }
}

MeshSource loadGltf(const std::filesystem::path& path)
{
    ParsedModel parsed;
    tg3_parse_options options;
    tg3_parse_options_init(&options);
    options.images_as_is = 1;

    const std::string filename = path.u8string();
    const tg3_error_code result = tg3_parse_file(
        &parsed.model, &parsed.errors, filename.c_str(), static_cast<uint32_t>(filename.size()), &options);
    if (result != TG3_OK || tg3_errors_has_error(&parsed.errors)) {
        std::string message = "Cannot read glTF file: " + filename;
        for (uint32_t i = 0; i < tg3_errors_count(&parsed.errors); ++i) {
            const tg3_error_entry* error = tg3_errors_get(&parsed.errors, i);
            if (error && error->severity == TG3_SEVERITY_ERROR && error->message) {
                message += "\n";
                message += error->message;
            }
        }
        throw std::runtime_error(message);
    }

    MeshSource mesh;
    for (uint32_t i = 0; i < parsed.model.meshes_count; ++i) {
        const tg3_mesh& sourceMesh = parsed.model.meshes[i];
        for (uint32_t j = 0; j < sourceMesh.primitives_count; ++j) {
            appendPrimitive(parsed.model, sourceMesh.primitives[j], mesh);
        }
    }
    if (mesh.indices.empty()) {
        throw std::runtime_error("glTF file contains no triangle primitives: " + filename);
    }
    return mesh;
}

} // namespace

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
