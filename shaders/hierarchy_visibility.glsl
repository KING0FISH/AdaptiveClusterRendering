#ifndef HIERARCHY_VISIBILITY_GLSL
#define HIERARCHY_VISIBILITY_GLSL

#include "lod_data.glsl"

layout(set = 0, binding = 0, std430) readonly buffer NodeData { LodNode nodes[]; };
layout(set = 0, binding = 1, std430) readonly buffer ClusterData { ClusterInfo clusters[]; };

struct DrawCommand {
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int vertexOffset;
    uint firstInstance;
};
layout(set = 0, binding = 2, std430) buffer DrawCommands { DrawCommand draws[]; };

struct NodeWork {
    uint scheduledId;
    uint rejected;
};
layout(set = 0, binding = 3, std430) buffer Statistics {
    uint selectedClusters;
    uint selectedTriangles;
    uint levels[8];
    uint occluded;
    uint parentsTested;
    uint parentsRejected;
    uint parentTestsSkipped;
    uint frustumTestsSkipped;
    uint occlusionTestsSkipped;
    NodeWork nodeWork[];
} stats;

// The camera-frustum and Hi-Z shaders each supply their conservative box test.
bool rejectsBounds(vec3 lo, vec3 hi);

bool rejectedNode(uint id)
{
    return id != 0xffffffffu && stats.nodeWork[id].rejected != 0u;
}

void classifyParent(uint slot)
{
    uint id = stats.nodeWork[slot].scheduledId;
    LodNode node = nodes[id];
    if (rejectedNode(node.links.x)) {
        stats.nodeWork[id].rejected = 1u;
        atomicAdd(stats.parentTestsSkipped, 1u);
        return;
    }
    // Round the parent box slightly outwards before projecting it. A borderline group
    // can always fall back to the more precise cluster tests.
    vec3 margin = 4.8e-7 * max(abs(node.minimumError.xyz), abs(node.maximum.xyz));
    bool rejected = rejectsBounds(node.minimumError.xyz - margin, node.maximum.xyz + margin);
    stats.nodeWork[id].rejected = uint(rejected);
    atomicAdd(stats.parentsTested, 1u);
    if (rejected) atomicAdd(stats.parentsRejected, 1u);
}

bool groupRejected(ClusterInfo cluster)
{
    // Coarse clusters belong directly to an internal node. Fine clusters belong to leaves.
    uint owner = cluster.geometry.z;
    return rejectedNode(cluster.geometry.w == 0u ? nodes[owner].links.x : owner);
}

#endif
