#version 450

layout(push_constant) uniform WallParams {
    mat4 viewProjection;
    vec4 centerRadius;
    vec4 settings;
} params;

const vec2 corners[6] = vec2[](vec2(-1, -1), vec2(1, -1), vec2(1, 1),
                              vec2(-1, -1), vec2(1, 1), vec2(-1, 1));

void main()
{
    vec3 normal = normalize(vec3(3.0, 2.25, 4.0));
    vec3 right = normalize(cross(vec3(0, 1, 0), normal));
    vec3 up = cross(normal, right);
    vec2 corner = corners[gl_VertexIndex];
    vec3 position = params.centerRadius.xyz + params.centerRadius.w *
                    (normal * 1.1 + params.settings.x * (right * corner.x * 0.55 + up * corner.y * 0.85));
    gl_Position = params.viewProjection * vec4(position, 1);
}
