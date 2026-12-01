#version 450
#extension GL_GOOGLE_include_directive : require

#include "shadow.glsl"

layout(location = 0) in vec3 surfaceNormal;
layout(location = 1) flat in vec4 surfaceColor;
layout(location = 2) in vec3 worldPosition;
layout(location = 0) out vec4 color;

void main()
{
    vec3 normal = normalize(surfaceNormal);
    float diffuse = max(dot(normal, shadow.lightDirectionEnabled.xyz), 0.0);
    float visibility = shadowVisibility(worldPosition, normal);
    color = vec4(surfaceColor.rgb * (0.2 + 0.8 * diffuse * visibility), 1.0);
}
