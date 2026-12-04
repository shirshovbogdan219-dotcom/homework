layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_proj;
    vec4 camera_position;
    vec4 directional_light_direction;
    vec4 directional_light_color;
    vec4 ambient_light;
    uint point_light_count;
    uint spot_light_count;
    mat4 sun_view_proj;
    mat4 spot_view_proj;
    vec4 shadow_parameters;
    ivec4 shadow_flags;
} scene;
