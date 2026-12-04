#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

layout(location = 0) out vec3 markerColor;

const int segments = 32;
const float fullTurn = 6.28318530718;
const float coneLength = 1.4;

void main() {
    SpotLight light = spots[gl_InstanceIndex];
    vec3 axis = light.directionOuterCos.xyz;
    vec3 reference = abs(axis.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0);
    vec3 right = normalize(cross(reference, axis));
    vec3 up = cross(axis, right);
    float outerCos = light.directionOuterCos.w;
    float radius = coneLength * sqrt(max(1.0 - outerCos * outerCos, 0.0));
    vec3 center = light.positionIntensity.xyz;
    vec3 base = center + axis * (coneLength * outerCos);

    int edge = gl_VertexIndex / 2;
    int endpoint = gl_VertexIndex % 2;
    vec3 position;
    if (edge < segments) {
        float angle = fullTurn * float(edge + endpoint) / float(segments);
        position = base + radius * (cos(angle) * right + sin(angle) * up);
    } else if (edge == segments + 4) {
        position = endpoint == 0 ? center : base;
    } else {
        float angle = fullTurn * float(edge - segments) / 4.0;
        position = endpoint == 0 ? center : base + radius * (cos(angle) * right + sin(angle) * up);
    }
    markerColor = vec3(1.0);
    gl_Position = scene.viewProjection * vec4(position, 1.0);
}
