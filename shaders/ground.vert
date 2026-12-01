#version 450

layout(push_constant) uniform GroundParams {
    mat4 viewProjection;
    vec4 centerRadius;
    vec4 settings;
} params;

layout(location = 0) out vec3 surfaceNormal;
layout(location = 1) flat out vec4 surfaceColor;
layout(location = 2) out vec3 worldPosition;

const vec2 corners[6] = vec2[](vec2(-1, -1), vec2(1, -1), vec2(1, 1),
                              vec2(-1, -1), vec2(1, 1), vec2(-1, 1));

void main()
{
    vec2 offset = corners[gl_VertexIndex] * params.centerRadius.w * 2.0;
    worldPosition = vec3(params.centerRadius.x + offset.x, params.settings.y, params.centerRadius.z + offset.y);
    surfaceNormal = vec3(0, 1, 0);
    surfaceColor = vec4(0.65, 0.65, 0.62, 1);
    gl_Position = params.viewProjection * vec4(worldPosition, 1);
}
