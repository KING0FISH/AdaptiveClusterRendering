#version 450
#extension GL_GOOGLE_include_directive : require

#include "displacement.glsl"

layout(triangles, equal_spacing, ccw) in;
layout(location = 0) in vec3 controlNormal[];
layout(location = 1) flat in vec4 controlColor[];
layout(location = 2) in vec3 controlPosition[];
layout(location = 3) in vec2 controlUv[];
layout(location = 4) flat in vec3 controlOffset[];
layout(location = 0) out vec3 surfaceNormal;
layout(location = 1) flat out vec4 surfaceColor;
layout(location = 2) out vec3 worldPosition;

layout(push_constant) uniform DrawParams {
    mat4 viewProjection;
    uvec4 options;
    vec4 displacement;
    vec4 centerRadius;
    vec4 textureSettings;
} params;

void main()
{
    vec3 weight = gl_TessCoord;
    worldPosition = weight.x * controlPosition[0] + weight.y * controlPosition[1] + weight.z * controlPosition[2];
    surfaceNormal = weight.x * controlNormal[0] + weight.y * controlNormal[1] + weight.z * controlNormal[2];
    surfaceColor = controlColor[0];
    vec2 uv = weight.x * controlUv[0] + weight.y * controlUv[1] + weight.z * controlUv[2];
    vec4 modelCenter = params.centerRadius;
    modelCenter.xyz += controlOffset[0];
    applyDisplacement(worldPosition, surfaceNormal, uv, controlPosition[1] - controlPosition[0],
        controlPosition[2] - controlPosition[0], controlUv[1] - controlUv[0], controlUv[2] - controlUv[0],
        params.displacement, modelCenter, params.textureSettings);
    gl_Position = params.viewProjection * vec4(worldPosition, 1);
}
