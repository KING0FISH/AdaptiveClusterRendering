#version 450
#extension GL_GOOGLE_include_directive : require

#include "lod_data.glsl"

layout(set = 0, binding = 1, std430) readonly buffer ClusterData { ClusterInfo clusters[]; };
layout(set = 0, binding = 2, std430) readonly buffer DrawCommands { uint commands[]; };

layout(push_constant) uniform DrawParams {
    mat4 viewProjection;
    uvec4 options;
    vec4 displacement;
} drawParams;

const uint corners[24] = uint[](0, 1, 2, 3, 4, 5, 6, 7,
                               0, 2, 1, 3, 4, 6, 5, 7,
                               0, 4, 1, 5, 2, 6, 3, 7);

void main()
{
    uint id = uint(gl_InstanceIndex);
    if (commands[id * 5u] == 0u) {
        gl_Position = vec4(0.0, 0.0, -1.0, 1.0);
        return;
    }
    ClusterInfo cluster = clusters[id];
    uint corner = corners[gl_VertexIndex];
    vec3 position = mix(cluster.boundsMin.xyz - drawParams.displacement.x, cluster.boundsMax.xyz + drawParams.displacement.x,
                        vec3(float(corner & 1u), float((corner >> 1u) & 1u), float((corner >> 2u) & 1u)));
    gl_Position = drawParams.viewProjection * vec4(position, 1.0);
}
