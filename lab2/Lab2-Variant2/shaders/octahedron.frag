#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 0) out vec4 outColor;

vec3 unitVector(vec3 direction) {
    return direction * inversesqrt(max(dot(direction, direction), 1e-8));
}

vec3 blinnPhong(vec3 normal, vec3 view, vec3 light, vec3 radiance) {
    float diffuse = max(dot(normal, light), 0.0);
    if (diffuse <= 0.0) {
        return vec3(0.0);
    }
    vec3 halfway = unitVector(light + view);
    float specular = pow(max(dot(normal, halfway), 0.0), model.specularShininess.w);
    return radiance * (model.albedo.rgb * diffuse + model.specularShininess.rgb * specular);
}

void main() {
    vec3 normal = normalize(worldNormal);
    vec3 view = unitVector(scene.cameraPosition.xyz - worldPosition);
    vec3 color = scene.ambientRadiance.rgb * model.albedo.rgb;
    color += blinnPhong(normal, view, -scene.directionalDirection.xyz, scene.directionalRadiance.rgb);

    for (uint i = 0; i < scene.lightCounts.x; ++i) {
        PointLight light = points[i];
        vec3 delta = light.positionIntensity.xyz - worldPosition;
        float distanceSquared = max(dot(delta, delta), 1e-4);
        vec3 radiance = light.color.rgb * light.positionIntensity.w / distanceSquared;
        color += blinnPhong(normal, view, unitVector(delta), radiance);
    }

    for (uint i = 0; i < scene.lightCounts.y; ++i) {
        SpotLight light = spots[i];
        vec3 delta = light.positionIntensity.xyz - worldPosition;
        float distanceSquared = max(dot(delta, delta), 1e-4);
        vec3 incoming = unitVector(delta);
        float angleCos = dot(-incoming, light.directionOuterCos.xyz);
        float inner = light.colorInnerCos.w;
        float outer = light.directionOuterCos.w;
        float falloff = inner > outer ? smoothstep(outer, inner, angleCos) : step(outer, angleCos);
        vec3 radiance = light.colorInnerCos.rgb * light.positionIntensity.w * falloff / distanceSquared;
        color += blinnPhong(normal, view, incoming, radiance);
    }

    outColor = vec4(color, 1.0);
}
