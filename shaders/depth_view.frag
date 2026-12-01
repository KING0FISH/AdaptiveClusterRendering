#version 450

layout(set = 0, binding = 0) uniform sampler2D depthPyramid;
layout(push_constant) uniform ViewParams { vec4 settings; } params;
layout(location = 0) out vec4 color;

void main()
{
    vec2 uv = gl_FragCoord.xy / params.settings.yz;
    float depth = textureLod(depthPyramid, uv, params.settings.x).r;
    float shade = pow(max(1.0 - depth, 0.0), 0.25);
    color = vec4(vec3(shade), 1);
}
