#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

struct TessellationSettings {
    bool enabled = false;
    int level = 1;
    bool displacement = false;
    float amplitude = 0.15f;
    float frequency = 12.0f;
    int source = 0;
    float midlevel = 0.5f;
    float uvScale = 1.0f;
    bool flipV = true;

    glm::vec4 deformation(float radius) const
    {
        return {enabled && displacement ? amplitude * radius : 0.0f, frequency, float(source), midlevel};
    }

    glm::vec4 textureSettings() const { return {uvScale, flipV ? 1.0f : 0.0f, 0, 0}; }

    float maxDisplacement(float radius) const
    {
        return deformation(radius).x * (source == 1 ? 2.0f * std::max(midlevel, 1.0f - midlevel) : 1.0f);
    }
};

struct MeshDrawConstants {
    glm::mat4 viewProjection;
    glm::uvec4 options;
    glm::vec4 deformation;
    glm::vec4 centerRadius;
    glm::vec4 texture;

    MeshDrawConstants(const glm::mat4& matrix, glm::vec4 center,
                      const TessellationSettings& settings, uint32_t colorMode = 0)
        : viewProjection(matrix), options(colorMode, uint32_t(std::clamp(settings.level, 1, 8)), 0, 0),
          deformation(settings.deformation(center.w)), centerRadius(center), texture(settings.textureSettings()) {}
};
static_assert(sizeof(MeshDrawConstants) == 128 && offsetof(MeshDrawConstants, options) == 64 &&
              offsetof(MeshDrawConstants, deformation) == 80 && offsetof(MeshDrawConstants, centerRadius) == 96 &&
              offsetof(MeshDrawConstants, texture) == 112);
