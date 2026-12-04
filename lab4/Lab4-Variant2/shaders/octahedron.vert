#version 450
#extension GL_GOOGLE_include_directive : require

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 out_world_pos;
layout(location = 1) out vec3 out_normal;
layout(location = 2) out vec2 out_uv;

#include "scene.glsl"

layout(std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    vec4 albedo;
    vec4 specular;
    vec4 emission;
    ivec4 maps;
} model_data;

void main() {
    vec4 world_pos = model_data.model * vec4(in_position, 1.0);
    out_world_pos = world_pos.xyz;

    mat3 normal_matrix = transpose(inverse(mat3(model_data.model)));
    out_normal = normalize(normal_matrix * in_normal);

    out_uv = in_uv;
    gl_Position = scene.view_proj * world_pos;
}