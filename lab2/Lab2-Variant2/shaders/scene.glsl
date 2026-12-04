layout(std140, set = 0, binding = 0) uniform Scene {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 directionalDirection;
    vec4 directionalRadiance;
    vec4 ambientRadiance;
    uvec4 lightCounts;
} scene;

struct PointLight {
    vec4 positionIntensity;
    vec4 color;
};
struct SpotLight {
    vec4 positionIntensity;
    vec4 colorInnerCos;
    vec4 directionOuterCos;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight points[];
};
layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spots[];
};

layout(std140, set = 1, binding = 0) uniform Model {
    mat4 transform;
    vec4 albedo;
    vec4 specularShininess;
} model;
