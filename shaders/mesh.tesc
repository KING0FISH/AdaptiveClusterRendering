#version 450

layout(vertices = 3) out;
layout(location = 0) in vec3 surfaceNormal[];
layout(location = 1) flat in vec4 surfaceColor[];
layout(location = 2) in vec3 worldPosition[];
layout(location = 3) in vec2 surfaceUv[];
layout(location = 4) flat in vec3 objectOffset[];
layout(location = 0) out vec3 controlNormal[];
layout(location = 1) flat out vec4 controlColor[];
layout(location = 2) out vec3 controlPosition[];
layout(location = 3) out vec2 controlUv[];
layout(location = 4) flat out vec3 controlOffset[];

layout(push_constant) uniform DrawParams {
    mat4 viewProjection;
    uvec4 options;
} params;

void main()
{
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    controlNormal[gl_InvocationID] = surfaceNormal[gl_InvocationID];
    controlColor[gl_InvocationID] = surfaceColor[gl_InvocationID];
    controlPosition[gl_InvocationID] = worldPosition[gl_InvocationID];
    controlUv[gl_InvocationID] = surfaceUv[gl_InvocationID];
    controlOffset[gl_InvocationID] = objectOffset[gl_InvocationID];
    if (gl_InvocationID == 0) {
        float level = float(params.options.y);
        gl_TessLevelOuter[0] = level;
        gl_TessLevelOuter[1] = level;
        gl_TessLevelOuter[2] = level;
        gl_TessLevelInner[0] = level;
    }
}
