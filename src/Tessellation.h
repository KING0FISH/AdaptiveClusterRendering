#pragma once

#include <algorithm>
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
