#version 450
#extension GL_GOOGLE_include_directive : require
#include "lod_data.glsl"
layout(set = 0, binding = 1, std430) readonly buffer ClusterData { ClusterInfo clusters[]; };

layout(location = 0) in vec3 position;
layout(push_constant) uniform DrawParams { mat4 viewProjection; } params;

void main()
{
    gl_Position = params.viewProjection * vec4(position + clusters[uint(gl_InstanceIndex)].translation.xyz, 1.0);
}
