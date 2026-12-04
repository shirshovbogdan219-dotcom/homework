#version 450
#extension GL_GOOGLE_include_directive : require
layout(location = 0) in vec3 in_position;
#include "scene.glsl"
layout(std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    vec4 albedo;
    vec4 specular;
    vec4 emission;
    ivec4 maps;
} model_data;
layout(location = 0) out vec4 out_color;
void main() {
    out_color = model_data.albedo;
    gl_Position = scene.view_proj * model_data.model * vec4(in_position, 1.0);
}
