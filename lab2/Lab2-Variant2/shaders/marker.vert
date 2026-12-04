#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

layout(location = 0) out vec3 markerColor;

const vec3 corners[8] = vec3[](
    vec3(-1, -1, -1), vec3(1, -1, -1), vec3(1, 1, -1), vec3(-1, 1, -1),
    vec3(-1, -1,  1), vec3(1, -1,  1), vec3(1, 1,  1), vec3(-1, 1,  1)
);
const int triangles[36] = int[](
    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
    0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
    0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2
);

void main() {
    uint index = uint(gl_InstanceIndex);
    vec3 center;
    if (index < scene.lightCounts.x) {
        center = points[index].positionIntensity.xyz;
        markerColor = points[index].color.rgb;
    } else {
        SpotLight light = spots[index - scene.lightCounts.x];
        center = light.positionIntensity.xyz;
        markerColor = light.colorInnerCos.rgb;
    }
    gl_Position = scene.viewProjection * vec4(center + 0.095 * corners[triangles[gl_VertexIndex]], 1.0);
}
