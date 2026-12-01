#ifndef DISPLACEMENT_GLSL
#define DISPLACEMENT_GLSL

layout(set = 2, binding = 0) uniform sampler2D heightMap;

float textureHeight(vec2 uv, vec4 settings, vec4 textureSettings)
{
    uv *= textureSettings.x;
    if (textureSettings.y != 0.0) uv.y = 1.0 - uv.y;
    return 2.0 * (textureLod(heightMap, uv, 0.0).r - settings.w);
}

void applyDisplacement(inout vec3 position, inout vec3 normal, vec2 uv, vec3 edge1, vec3 edge2,
                       vec2 uv1, vec2 uv2, vec4 settings, vec4 centerRadius, vec4 textureSettings)
{
    if (settings.x == 0.0) return;
    float scale = settings.y / max(centerRadius.w, 0.000001);
    vec3 q = (position - centerRadius.xyz) * scale;
    float height = 0.5 * (sin(q.x) * cos(q.y) + sin(q.y) * cos(q.z));
    float squaredLength = dot(normal, normal);
    vec3 direction = squaredLength > 0.00000001 ? normal * inversesqrt(squaredLength) : vec3(0, 1, 0);
    vec3 gradient = 0.5 * scale * vec3(cos(q.x) * cos(q.y),
        -sin(q.x) * sin(q.y) + cos(q.y) * cos(q.z), -sin(q.y) * sin(q.z));
    if (settings.z == 1.0) {
        height = textureHeight(uv, settings, textureSettings);
        gradient = vec3(0);
        float determinant = uv1.x * uv2.y - uv1.y * uv2.x;
        if (abs(determinant) > 0.00000001) {
            vec3 tangentU = (edge1 * uv2.y - edge2 * uv1.y) / determinant;
            vec3 tangentV = (edge2 * uv1.x - edge1 * uv2.x) / determinant;
            float area = dot(tangentU, cross(tangentV, direction));
            vec2 stepUv = 1.0 / (vec2(textureSize(heightMap, 0)) * textureSettings.x);
            vec2 derivative = vec2(
                textureHeight(uv + vec2(stepUv.x, 0), settings, textureSettings) - textureHeight(uv - vec2(stepUv.x, 0), settings, textureSettings),
                textureHeight(uv + vec2(0, stepUv.y), settings, textureSettings) - textureHeight(uv - vec2(0, stepUv.y), settings, textureSettings)) / (2.0 * stepUv);
            if (abs(area) > 0.00000001)
                gradient = (derivative.x * cross(tangentV, direction) + derivative.y * cross(direction, tangentU)) / area;
        }
    }
    position += direction * (settings.x * height);
    normal = normalize(direction - settings.x * (gradient - direction * dot(gradient, direction)));
}

#endif
