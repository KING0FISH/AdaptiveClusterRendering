#ifndef SHADOW_GLSL
#define SHADOW_GLSL

layout(set = 1, binding = 0, std140) uniform ShadowData {
    mat4 lightMatrix;
    vec4 lightDirectionEnabled;
    vec4 sampling;
} shadow;
layout(set = 1, binding = 1) uniform sampler2D shadowDepth;

float shadowVisibility(vec3 position, vec3 normal)
{
    if (shadow.lightDirectionEnabled.w == 0.0) return 1.0;
    vec4 clip = shadow.lightMatrix * vec4(position, 1);
    vec3 projected = clip.xyz / clip.w;
    vec2 uv = projected.xy * 0.5 + 0.5;
    if (projected.z <= 0.0 || projected.z >= 1.0 || any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1))))
        return 1.0;
    float angle = max(dot(normal, shadow.lightDirectionEnabled.xyz), 0.0);
    float bias = max(shadow.sampling.y, shadow.sampling.z * (1.0 - angle));
    float visible = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            float depth = texture(shadowDepth, uv + vec2(x, y) * shadow.sampling.x).r;
            visible += projected.z - bias <= depth ? 1.0 : 0.0;
        }
    return visible / 9.0;
}

#endif
