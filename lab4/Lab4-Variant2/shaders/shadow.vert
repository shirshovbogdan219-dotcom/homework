#version 450

layout(location = 0) in vec3 position;

layout(std140, set = 0, binding = 0) uniform Model {
    mat4 transform;
} model;

layout(push_constant) uniform ShadowPass {
    mat4 light_view_projection;
} shadow_pass;

void main() {
    gl_Position = shadow_pass.light_view_projection * model.transform * vec4(position, 1.0);
}
