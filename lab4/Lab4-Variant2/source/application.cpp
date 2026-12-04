#define GLM_FORCE_DEPTH_ZERO_TO_ONE // чтобы ортографическая проекция не отсекала Z<=0

#include "application.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <stdexcept>
#include <filesystem>
#include <cstring>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <string>
#include <algorithm>

#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "graphics_internal.hpp"
#include "texture_resources.hpp"
#include "shadow_maps.hpp"

namespace {

    // позиция, нормаль и UV-координаты вершины октаэдра
    struct Vertex {
        glm::vec3 position;
        glm::vec3 normal;
        glm::vec2 uv;
    };

    // позиция для маркеров ламп и линий конусов
    struct SimpleVertex {
        glm::vec3 position;
    };

    // чтение .spv-файла и создание VkShaderModule
    VkShaderModule loadShaderModule(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto end = file.tellg();
        if (end <= 0 || static_cast<size_t>(end) % sizeof(uint32_t) != 0) {
            std::cerr << "Cannot open a valid SPIR-V file: " << path << '\n';
            return VK_NULL_HANDLE;
        }
        const auto size = static_cast<size_t>(end);
        std::vector<uint32_t> buffer(size / sizeof(uint32_t));
        if (!file.seekg(0).read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(size))) {
            std::cerr << "Cannot read shader: " << path << '\n';
            return VK_NULL_HANDLE;
        }

        const VkShaderModuleCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = size,
            .pCode = buffer.data(),
        };

        VkShaderModule result = VK_NULL_HANDLE;
        if (vkCreateShaderModule(graphics::internal::context.device,
            &info, nullptr, &result) != VK_SUCCESS) {
            std::cerr << "Cannot create shader module: " << path << '\n';
            return VK_NULL_HANDLE;
        }
        return result;
    }

} // namespace

namespace application {

    namespace {

        constexpr uint32_t MAX_LIGHTS = 32; // максимум ламп каждого типа
        constexpr uint32_t material_count = 3; // число материалов-текстур
        constexpr uint32_t primary_slot = 0;
        constexpr uint32_t comparison_slot = 1;
        constexpr uint32_t floor_slot = 2;
        constexpr uint32_t model_count = 3;
        constexpr uint32_t model_capacity = model_count + 4 * MAX_LIGHTS;

        // имена текстур для UI
        const char* material_names[] = { "Myasnikov", "lady_Gaga", "meowl" };
        texture_resources::Texture albedo_textures[material_count]; // альбедо для каждого материала
        texture_resources::Texture specular_texture, black_texture; // общая карта спекуляра и чёрная заглушка
        texture_resources::Texture emissive_texture; // общая карта эмиссии
        VkSampler vk_texture_sampler = VK_NULL_HANDLE; // сэмплер для всех текстур

        float controlsWidth() {
            return std::min(390.0f, ImGui::GetIO().DisplaySize.x * 0.42f);
        }

        uint32_t sceneWidth() {
            const auto width = graphics::internal::context.swapchain_extent.width;
            const float display_width = std::max(ImGui::GetIO().DisplaySize.x, 1.0f);
            return std::max(1u, uint32_t(width * (display_width - controlsWidth()) / display_width));
        }

        // процедурная генерация граней октаэдра с нормалями и UV-разверткой
        std::vector<Vertex> generateOctahedronVertices() {
            // 6 вершин октаэдра: по одной на каждую полуось
            const glm::vec3 pos[6] = {
                {  1.0f,  0.0f,  0.0f },
                { -1.0f,  0.0f,  0.0f },
                {  0.0f,  1.0f,  0.0f },
                {  0.0f, -1.0f,  0.0f },
                {  0.0f,  0.0f,  1.0f },
                {  0.0f,  0.0f, -1.0f }
            };

            // индексы 8 треугольных граней
            const uint32_t faces[8][3] = {
                { 2, 4, 0 }, { 2, 1, 4 }, { 2, 5, 1 }, { 2, 0, 5 },
                { 3, 0, 4 }, { 3, 4, 1 }, { 3, 1, 5 }, { 3, 5, 0 }
            };

            std::vector<Vertex> v;
            v.reserve(24);

            // для каждой грани три вершины с одной нормалью
            for (int f = 0; f < 8; ++f) {
                glm::vec3 p0 = pos[faces[f][0]];
                glm::vec3 p1 = pos[faces[f][1]];
                glm::vec3 p2 = pos[faces[f][2]];

                // векторное произведение для нормали грани
                glm::vec3 normal = glm::normalize(glm::cross(p1 - p0, p2 - p0));

                v.push_back({ p0, normal, { 0.5f, 0.0f } });
                v.push_back({ p1, normal, { 0.0f, 1.0f } });
                v.push_back({ p2, normal, { 1.0f, 1.0f } });
            }

            return v;
        }

        // индексный буфер
        std::vector<uint32_t> generateOctahedronIndices() {
            std::vector<uint32_t> ind;
            ind.reserve(24);
            for (uint32_t i = 0; i < 24; ++i) {
                ind.push_back(i);
            }
            return ind;
        }

        // буферы геометрии октаэдра
        VkBuffer vk_vertex_buffer = VK_NULL_HANDLE;
        VmaAllocation vk_vertex_buffer_allocation = VK_NULL_HANDLE;

        VkBuffer vk_index_buffer = VK_NULL_HANDLE;
        VmaAllocation vk_index_buffer_allocation = VK_NULL_HANDLE;
        uint32_t octahedron_index_count = 24;
        constexpr uint32_t floor_index_count = 6;

        // кубик-маркер для ламп и линии-конусы для прожекторов
        VkBuffer vk_marker_cube_buffer = VK_NULL_HANDLE;
        VmaAllocation vk_marker_cube_alloc = VK_NULL_HANDLE;

        VkBuffer vk_cone_vertex_buffer = VK_NULL_HANDLE;
        VmaAllocation vk_cone_vertex_buffer_allocation = VK_NULL_HANDLE;
        uint32_t cone_vertex_count = 0;

        // данные UBO сцены (set = 0, binding = 0)
        struct SceneUniforms {
            glm::mat4 view_proj;
            glm::vec4 camera_position;
            glm::vec4 directional_light_direction;
            glm::vec4 directional_light_color;
            glm::vec4 ambient_light;
            uint32_t point_light_count;
            uint32_t spot_light_count;
            float _pad[2];
            glm::mat4 sun_view_proj;
            glm::mat4 spot_view_proj;
            glm::vec4 shadow_parameters;
            glm::ivec4 shadow_flags;
        };
        static_assert(offsetof(SceneUniforms, sun_view_proj) == 144);
        static_assert(sizeof(SceneUniforms) == 304);

        // SSBO структура прожектора
        struct GPUSpotLight {
            glm::vec4 position;   // xyz = позиция, w = cos(inner angle)
            glm::vec4 direction;  // xyz = направление, w = cos(outer angle)
            glm::vec4 color;      // rgb = цвет, w = интенсивность
        };

        // SSBO структура точечного источника
        struct GPUPointLight {
            glm::vec4 position;   // xyz = позиция, w = интенсивность
            glm::vec4 color;
        };

        // данные UBO модели (set = 1, binding = 0)
        struct ModelUniform {
            glm::mat4 model;
            glm::vec4 albedo;    // rgb = Kd
            glm::vec4 specular;  // rgb = Ks, w = shininess
            glm::vec4 emission;  // rgb = эмиссия, w = сила эмиссии
            glm::ivec4 maps;     // x = используется ли specular map, y = emissive map
        };

        // push-константы для эффектов сэмплирования текстуры
        struct TexturePushConstants {
            float time;
            float strength;
            float color_modulation;
            int32_t effect;
        };

        // внутренние структуры для управления в UI
        struct PointLightData {
            glm::vec3 position{ 1.8f, 1.5f, 1.0f };
            glm::vec3 color{ 1.0f, 0.85f, 0.6f };
            float intensity = 5.0f;
        };

        struct SpotLightData {
            glm::vec3 position{ -1.8f, 2.2f, 1.2f };
            glm::vec3 direction{ 0.8f, -1.0f, -0.6f };
            glm::vec3 color{ 0.3f, 0.7f, 1.0f };
            float intensity = 12.0f;
            float inner_angle_deg = 15.0f;
            float outer_angle_deg = 25.0f;
        };

        // ограничение углов прожектора допустимым диапазоном
        void clampSpotAngles(SpotLightData& light) {
            light.outer_angle_deg = std::clamp(light.outer_angle_deg, 1.1f, 80.0f);
            light.inner_angle_deg = std::clamp(light.inner_angle_deg, 1.0f,
                std::min(60.0f, light.outer_angle_deg - 0.1f));
        }

        // списки ламп, редактируемые в UI
        std::vector<PointLightData> point_lights;
        std::vector<SpotLightData> spot_lights;

        // UBO сцены (камера, свет, счётчики ламп)
        VkBuffer vk_scene_uniform_buffer = VK_NULL_HANDLE;
        VmaAllocation vk_scene_uniform_buffer_allocation = VK_NULL_HANDLE;
        SceneUniforms* vk_scene_uniform_buffer_mapped = nullptr;

        // SSBO массивов источников
        VkBuffer vk_point_ssbo = VK_NULL_HANDLE;
        VmaAllocation vk_point_ssbo_allocation = VK_NULL_HANDLE;
        GPUPointLight* vk_point_ssbo_mapped = nullptr;

        VkBuffer vk_spot_ssbo = VK_NULL_HANDLE;
        VmaAllocation vk_spot_ssbo_allocation = VK_NULL_HANDLE;
        GPUSpotLight* vk_spot_ssbo_mapped = nullptr;

        // динамический UBO модели (для маркеров и материала)
        VkBuffer vk_model_uniform_buffer = VK_NULL_HANDLE;
        VmaAllocation vk_model_uniform_buffer_allocation = VK_NULL_HANDLE;
        std::byte* vk_model_uniform_buffer_mapped = nullptr;
        VkDeviceSize model_uniform_stride = 0;

        // set layout'ы, пул и наборы дескрипторов
        VkDescriptorSetLayout vk_scene_descriptor_set_layout = VK_NULL_HANDLE;
        VkDescriptorSetLayout vk_model_descriptor_set_layout = VK_NULL_HANDLE;
        VkDescriptorPool vk_descriptor_pool = VK_NULL_HANDLE;

        VkDescriptorSet vk_scene_descriptor_set = VK_NULL_HANDLE;
        VkDescriptorSet vk_material_descriptor_sets[material_count] = {};

        // освещённый октаэдр и unlit-маркеры (fill + lines)
        VkPipelineLayout vk_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline vk_pipeline = VK_NULL_HANDLE;

        VkPipeline vk_unlit_pipeline = VK_NULL_HANDLE;
        VkPipeline vk_unlit_lines_pipeline = VK_NULL_HANDLE;

        // настройки единственного октаэдра
        struct OctahedronSettings {
            glm::vec3 position{ 0.0f, 0.0f, 0.0f };
            glm::vec3 rotationDeg{ 0.0f, 0.0f, 0.0f };
            glm::vec3 scale{ 1.2f, 1.2f, 1.2f };
            glm::vec3 albedo{ 1.0f };
            glm::vec3 specular{ 0.42f, 0.42f, 0.42f };
            float shininess = 32.0f;
            bool animate = true;
            int material = 0;
            int effect = 0;
            float effect_strength = 0.35f;
            float color_modulation = 0.25f;
            bool specular_map = true;
            bool emissive_map = true;
            glm::vec3 emission_tint{ 1.0f };
            float emission_strength = 0.45f;
        } octahedron;
        bool show_comparison = true;
        int comparison_material = 2;

        // орбитальная камера вокруг начала координат
        struct Camera {
            glm::vec3 position{ 3.4f, 3.4f, 7.7f };
            float yaw = -114.0f;
            float pitch = -24.0f;
            float fov = 45.0f;
        } camera;

        // параметры освещения сцены
        glm::vec3 dir_light_direction = glm::normalize(glm::vec3(-0.65f, -1.0f, -0.5f));
        glm::vec3 dir_light_color = glm::vec3(0.9f, 0.9f, 0.9f);
        float dir_light_intensity = 1.0f;
        glm::vec3 ambient_light_color = glm::vec3(0.16f, 0.16f, 0.20f);
        bool show_light_visualizers = false;
        bool sun_shadows = true;
        bool soft_shadows = true;
        int shadow_spot_index = 0;
        float shadow_coverage = 12.0f;
        float shadow_bias = 0.0013f;
        glm::mat4 sun_shadow_view_proj(1.0f);
        glm::mat4 spot_shadow_view_proj(1.0f);

        glm::vec3 normalizedLightDirection(const glm::vec3& direction) {
            return glm::dot(direction, direction) > 1e-6f
                ? glm::normalize(direction) : glm::vec3(0, -1, 0);
        }

        glm::mat4 lightView(const glm::vec3& eye, const glm::vec3& direction) {
            const glm::vec3 up = std::abs(direction.y) > 0.98f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
            return glm::lookAt(eye, eye + direction, up);
        }

        void updateShadowMatrices() {
            const float half_size = shadow_coverage * 0.5f;
            auto sun_projection = glm::ortho(-half_size, half_size, -half_size, half_size, 0.1f, 30.0f);
            sun_projection[1][1] *= -1.0f;
            const auto sun_direction = normalizedLightDirection(dir_light_direction);
            sun_shadow_view_proj = sun_projection * lightView(glm::vec3(0, -0.6f, 0) - 12.0f * sun_direction, sun_direction);

            spot_shadow_view_proj = glm::mat4(1.0f);
            if (shadow_spot_index >= 0) {
                const auto& spot = spot_lights[shadow_spot_index];
                glm::mat4 projection = glm::perspective(glm::radians(2.0f * spot.outer_angle_deg), 1.0f, 0.12f, 30.0f);
                projection[1][1] *= -1.0f;
                spot_shadow_view_proj = projection * lightView(spot.position, normalizedLightDirection(spot.direction));
            }

            vk_scene_uniform_buffer_mapped->sun_view_proj = sun_shadow_view_proj;
            vk_scene_uniform_buffer_mapped->spot_view_proj = spot_shadow_view_proj;
            vk_scene_uniform_buffer_mapped->shadow_parameters = glm::vec4(shadow_bias, 0, 0, 0);
            vk_scene_uniform_buffer_mapped->shadow_flags = glm::ivec4(sun_shadows, shadow_spot_index, soft_shadows, 0);
        }
        bool animate_texture = true;
        float texture_time = 0.0f;

        // создание геометрии, UBO и SSBO
        bool createBuffers() {
            auto vertices = generateOctahedronVertices();
            auto indices = generateOctahedronIndices();
            octahedron_index_count = static_cast<uint32_t>(indices.size());

            constexpr float floor_y = -1.34f;
            constexpr float half_size = 7.0f;
            const glm::vec3 up{0, 1, 0};
            const Vertex floor_vertices[]{
                {{-half_size, floor_y, -half_size}, up, {0, 0}},
                {{-half_size, floor_y,  half_size}, up, {0, 1}},
                {{ half_size, floor_y,  half_size}, up, {1, 1}},
                {{ half_size, floor_y, -half_size}, up, {1, 0}},
            };
            const uint32_t first_floor_vertex = static_cast<uint32_t>(vertices.size());
            vertices.insert(vertices.end(), std::begin(floor_vertices), std::end(floor_vertices));
            for (const uint32_t index : {0, 1, 2, 0, 2, 3}) {
                indices.push_back(first_floor_vertex + index);
            }

            // вершинный и индексный буферы октаэдра
            if (!texture_resources::uploadBuffer(vertices.data(), vertices.size() * sizeof(Vertex),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vk_vertex_buffer, vk_vertex_buffer_allocation)) return false;
            if (!texture_resources::uploadBuffer(indices.data(), indices.size() * sizeof(uint32_t),
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT, vk_index_buffer, vk_index_buffer_allocation)) return false;

            // UBO сцены
            {
                VkBufferCreateInfo buf_info = {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .size = sizeof(SceneUniforms),
                    .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                };
                VmaAllocationCreateInfo alloc_info = {
                    .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                    .usage = VMA_MEMORY_USAGE_AUTO,
                };
                VmaAllocationInfo res{};
                if (vmaCreateBuffer(graphics::internal::context.allocator, &buf_info, &alloc_info, &vk_scene_uniform_buffer, &vk_scene_uniform_buffer_allocation, &res) != VK_SUCCESS) return false;
                vk_scene_uniform_buffer_mapped = static_cast<SceneUniforms*>(res.pMappedData);
            }

            // SSBO точечных источников (фиксированный массив MAX_LIGHTS)
            {
                VkBufferCreateInfo buf_info = {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .size = sizeof(GPUPointLight) * MAX_LIGHTS,
                    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                };
                VmaAllocationCreateInfo alloc_info = {
                    .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                    .usage = VMA_MEMORY_USAGE_AUTO,
                };
                VmaAllocationInfo res{};
                if (vmaCreateBuffer(graphics::internal::context.allocator, &buf_info, &alloc_info, &vk_point_ssbo, &vk_point_ssbo_allocation, &res) != VK_SUCCESS) return false;
                vk_point_ssbo_mapped = static_cast<GPUPointLight*>(res.pMappedData);
            }

            // SSBO прожекторных источников
            {
                VkBufferCreateInfo buf_info = {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .size = sizeof(GPUSpotLight) * MAX_LIGHTS,
                    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                };
                VmaAllocationCreateInfo alloc_info = {
                    .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                    .usage = VMA_MEMORY_USAGE_AUTO,
                };
                VmaAllocationInfo res{};
                if (vmaCreateBuffer(graphics::internal::context.allocator, &buf_info, &alloc_info, &vk_spot_ssbo, &vk_spot_ssbo_allocation, &res) != VK_SUCCESS) return false;
                vk_spot_ssbo_mapped = static_cast<GPUSpotLight*>(res.pMappedData);
            }

            // динамический UBO модели (один буфер с несколькими слотами)
            {
                VkPhysicalDeviceProperties properties{};
                vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
                const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
                model_uniform_stride = (sizeof(ModelUniform) + alignment - 1) & ~(alignment - 1);

                const VkBufferCreateInfo buf_info = {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .size = model_uniform_stride * model_capacity,
                    .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                };
                const VmaAllocationCreateInfo alloc_info = {
                    .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                    .usage = VMA_MEMORY_USAGE_AUTO,
                };
                VmaAllocationInfo result{};
                if (vmaCreateBuffer(graphics::internal::context.allocator, &buf_info, &alloc_info,
                    &vk_model_uniform_buffer, &vk_model_uniform_buffer_allocation, &result) != VK_SUCCESS) return false;
                vk_model_uniform_buffer_mapped = static_cast<std::byte*>(result.pMappedData);
            }

            // кубик-маркер для ламп 
            {
                const float s = 0.08f;
                const SimpleVertex cube_v[] = {
                    { { -s,-s, s } },{ { s,-s, s } },{ { s, s, s } },{ { -s,-s, s } },{ { s, s, s } },{ { -s, s, s } },
                    { { -s,-s,-s } },{ { -s, s,-s } },{ { s, s,-s } },{ { -s,-s,-s } },{ { s, s,-s } },{ { s,-s,-s } },
                    { { -s,-s,-s } },{ { -s,-s, s } },{ { -s, s, s } },{ { -s,-s,-s } },{ { -s, s, s } },{ { -s, s,-s } },
                    { { s,-s,-s } },{ { s, s,-s } },{ { s, s, s } },{ { -s,-s,-s } },{ { s, s, s } },{ { s,-s, s } },
                    { { -s, s,-s } },{ { -s, s, s } },{ { s, s, s } },{ { -s, s,-s } },{ { s, s, s } },{ { s, s,-s } },
                    { { -s,-s,-s } },{ { s,-s,-s } },{ { s,-s, s } },{ { -s,-s,-s } },{ { s,-s, s } },{ { -s,-s, s } }
                };
                if (!texture_resources::uploadBuffer(cube_v, sizeof(cube_v),
                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vk_marker_cube_buffer, vk_marker_cube_alloc)) return false;
            }

            // линии конуса прожектора, окружность основания, образующие
            {
                std::vector<SimpleVertex> cone_lines;
                constexpr int segments = 24;
                for (int i = 0; i < segments; ++i) {
                    float a0 = (float(i) / segments) * 2.0f * 3.14159265f;
                    float a1 = (float(i + 1) / segments) * 2.0f * 3.14159265f;
                    // окружность основания
                    cone_lines.push_back({ { std::cos(a0), std::sin(a0), 1.0f } });
                    cone_lines.push_back({ { std::cos(a1), std::sin(a1), 1.0f } });
                    // образующие от вершины конуса к основанию
                    if (i % 6 == 0) {
                        cone_lines.push_back({ { 0.0f, 0.0f, 0.0f } });
                        cone_lines.push_back({ { std::cos(a0), std::sin(a0), 1.0f } });
                    }
                }
                cone_vertex_count = static_cast<uint32_t>(cone_lines.size());
                if (!texture_resources::uploadBuffer(cone_lines.data(), cone_lines.size() * sizeof(SimpleVertex),
                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vk_cone_vertex_buffer, vk_cone_vertex_buffer_allocation)) return false;
            }

            return true;
        }

        // загрузка текстур и создание сэмплера
        bool createTextures(const std::filesystem::path& resource_dir) {
            const char* paths[] = {
                "assets/textures/Myasnikov.png",
                "assets/textures/lady_Gaga.png",
                "assets/textures/meowl.png",
            };
            // загрузка альбедо для каждого материала
            for (uint32_t i = 0; i < material_count; ++i) {
                if (!texture_resources::loadTexture(resource_dir / paths[i], VK_FORMAT_R8G8B8A8_SRGB, albedo_textures[i])) return false;
            }
            // загрузка общей specular-карты, чёрной заглушки и emissive-карты
            if (!texture_resources::loadTexture(resource_dir / "assets/textures/specular.png", VK_FORMAT_R8G8B8A8_UNORM, specular_texture) ||
                !texture_resources::loadTexture(resource_dir / "assets/textures/black1.png", VK_FORMAT_R8G8B8A8_UNORM, black_texture) ||
                !texture_resources::loadTexture(resource_dir / "assets/textures/emissive_map.png", VK_FORMAT_R8G8B8A8_UNORM, emissive_texture)) return false;

            // сэмплер с линейной фильтрацией и повторением
            const VkSamplerCreateInfo sampler_info = {
                .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                .magFilter = VK_FILTER_LINEAR,
                .minFilter = VK_FILTER_LINEAR,
                .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                .maxLod = 0.0f,
            };
            return vkCreateSampler(graphics::internal::context.device, &sampler_info, nullptr, &vk_texture_sampler) == VK_SUCCESS;
        }

        // создание set layout'ов, пула дескрипторов и привязка буферов
        bool createDescriptors() {
            auto& device = graphics::internal::context.device;

            // scene UBO, point SSBO, spot SSBO
            const VkDescriptorSetLayoutBinding scene_bindings[] = {
                {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
                {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
                {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
                {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
                {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            };
            const VkDescriptorSetLayoutCreateInfo scene_layout_info = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .bindingCount = static_cast<uint32_t>(std::size(scene_bindings)),
                .pBindings = scene_bindings,
            };
            if (vkCreateDescriptorSetLayout(device, &scene_layout_info, nullptr, &vk_scene_descriptor_set_layout) != VK_SUCCESS) return false;

            // dynamic model UBO, albedo/specular/emissive карты
            const VkDescriptorSetLayoutBinding model_bindings[] = {
                {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1,
                  .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
                {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
                {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
                {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            };
            const VkDescriptorSetLayoutCreateInfo model_layout_info = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .bindingCount = 4,
                .pBindings = model_bindings,
            };
            if (vkCreateDescriptorSetLayout(device, &model_layout_info, nullptr, &vk_model_descriptor_set_layout) != VK_SUCCESS) return false;

            // pipeline layout для модели
            const VkDescriptorSetLayout set_layouts[] = { vk_scene_descriptor_set_layout, vk_model_descriptor_set_layout };
            const VkPushConstantRange texture_push_range = {
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .offset = 0,
                .size = sizeof(TexturePushConstants),
            };
            const VkPipelineLayoutCreateInfo pipeline_layout_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .setLayoutCount = 2,
                .pSetLayouts = set_layouts,
                .pushConstantRangeCount = 1,
                .pPushConstantRanges = &texture_push_range,
            };
            if (vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &vk_pipeline_layout) != VK_SUCCESS) return false;

            // пул дескрипторов
            const VkDescriptorPoolSize pool_sizes[] = {
                {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
                {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = material_count },
                {.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 3 * material_count + 2 },
                {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
            };
            const VkDescriptorPoolCreateInfo pool_info = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                .maxSets = 1 + material_count,
                .poolSizeCount = 4,
                .pPoolSizes = pool_sizes,
            };
            if (vkCreateDescriptorPool(device, &pool_info, nullptr, &vk_descriptor_pool) != VK_SUCCESS) return false;

            // выделение scene set
            const VkDescriptorSetAllocateInfo scene_alloc = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = vk_descriptor_pool,
                .descriptorSetCount = 1,
                .pSetLayouts = &vk_scene_descriptor_set_layout,
            };
            if (vkAllocateDescriptorSets(device, &scene_alloc, &vk_scene_descriptor_set) != VK_SUCCESS) return false;

            // привязка scene UBO и SSBO источников
            VkDescriptorBufferInfo scene_ubo_info = { .buffer = vk_scene_uniform_buffer, .offset = 0, .range = sizeof(SceneUniforms) };
            VkDescriptorBufferInfo point_ssbo_info = { .buffer = vk_point_ssbo, .offset = 0, .range = sizeof(GPUPointLight) * MAX_LIGHTS };
            VkDescriptorBufferInfo spot_ssbo_info = { .buffer = vk_spot_ssbo, .offset = 0, .range = sizeof(GPUSpotLight) * MAX_LIGHTS };

            const auto sun_map = shadow_maps::descriptor(shadow_maps::Light::Sun);
            const auto spot_map = shadow_maps::descriptor(shadow_maps::Light::Spotlight);
            const VkWriteDescriptorSet scene_writes[] = {
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk_scene_descriptor_set, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &scene_ubo_info },
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk_scene_descriptor_set, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &point_ssbo_info },
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk_scene_descriptor_set, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &spot_ssbo_info },
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk_scene_descriptor_set, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &sun_map },
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk_scene_descriptor_set, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &spot_map },
            };
            vkUpdateDescriptorSets(device, static_cast<uint32_t>(std::size(scene_writes)), scene_writes, 0, nullptr);

            // для каждого материала свой model set со своими текстурами
            for (uint32_t i = 0; i < material_count; ++i) {
                const VkDescriptorSetAllocateInfo model_alloc = {
                    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    .descriptorPool = vk_descriptor_pool,
                    .descriptorSetCount = 1,
                    .pSetLayouts = &vk_model_descriptor_set_layout,
                };
                if (vkAllocateDescriptorSets(device, &model_alloc, &vk_material_descriptor_sets[i]) != VK_SUCCESS) return false;

                const VkDescriptorBufferInfo model_info = { .buffer = vk_model_uniform_buffer, .offset = 0, .range = sizeof(ModelUniform) };
                const VkDescriptorImageInfo images[] = {
                    { vk_texture_sampler, albedo_textures[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
                    { vk_texture_sampler, specular_texture.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
                    { vk_texture_sampler, i == 0 ? black_texture.view : emissive_texture.view,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
                };
                const VkWriteDescriptorSet writes[] = {
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk_material_descriptor_sets[i], .dstBinding = 0,
                      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &model_info },
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk_material_descriptor_sets[i], .dstBinding = 1,
                      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &images[0] },
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk_material_descriptor_sets[i], .dstBinding = 2,
                      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &images[1] },
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk_material_descriptor_sets[i], .dstBinding = 3,
                      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &images[2] },
                };
                vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
            }

            return true;
        }

        // запись model-матрицы маркера в динамический UBO и привязка descriptor set
        void bindMarkerUniform(VkCommandBuffer command, uint32_t& index, const glm::mat4& model, const glm::vec4& color) {
            assert(index < model_capacity);
            const uint32_t dynamic_offset = static_cast<uint32_t>(index++ * model_uniform_stride);

            // заполнение albedo, specular и emission цветом маркера color
            const ModelUniform uniform = {
                model,
                color, // albedo
                color, // specular
                color, // emission
                glm::ivec4(1, 1, 0, 0)  // maps
            };

            std::memcpy(vk_model_uniform_buffer_mapped + dynamic_offset, &uniform, sizeof(uniform));
            vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS,
                vk_pipeline_layout, 1, 1, &vk_material_descriptor_sets[0], 1, &dynamic_offset);
        }

        // создание трёх pipeline
        bool createPipelines(const std::filesystem::path& resource_dir) {
            auto& device = graphics::internal::context.device;

            VkShaderModule vert_m = loadShaderModule(resource_dir / "shaders/octahedron.vert.spv");
            VkShaderModule frag_m = loadShaderModule(resource_dir / "shaders/octahedron.frag.spv");
            if (!vert_m || !frag_m) return false;

            const VkPipelineShaderStageCreateInfo stages[] = {
                {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert_m, .pName = "main" },
                {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag_m, .pName = "main" },
            };

            // описание вершинного входа
            const VkVertexInputBindingDescription vertex_binding = {
                .binding = 0,
                .stride = sizeof(Vertex),
                .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
            };

            const VkVertexInputAttributeDescription vertex_attributes[] = {
                {.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, position) },
                {.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, normal) },
                {.location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,    .offset = offsetof(Vertex, uv) },
            };

            const VkPipelineVertexInputStateCreateInfo vertex_input = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                .vertexBindingDescriptionCount = 1,
                .pVertexBindingDescriptions = &vertex_binding,
                .vertexAttributeDescriptionCount = 3,
                .pVertexAttributeDescriptions = vertex_attributes,
            };

            const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            };

            // viewport и scissor задаются динамически
            const VkPipelineViewportStateCreateInfo viewport_state = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                .viewportCount = 1, .scissorCount = 1,
            };

            const VkPipelineRasterizationStateCreateInfo rasterization = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                .polygonMode = VK_POLYGON_MODE_FILL,
                .cullMode = VK_CULL_MODE_NONE,
                .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
                .lineWidth = 1.0f,
            };

            const VkPipelineMultisampleStateCreateInfo multisample = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            };

            // depth-тест
            const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                .depthTestEnable = VK_TRUE,
                .depthWriteEnable = VK_TRUE,
                .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
            };

            const VkPipelineColorBlendAttachmentState color_attachment = {
                .blendEnable = VK_FALSE,
                .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
            };

            const VkPipelineColorBlendStateCreateInfo color_blend = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                .attachmentCount = 1,
                .pAttachments = &color_attachment,
            };

            const VkDynamicState dynamic_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
            const VkPipelineDynamicStateCreateInfo dynamic_state = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                .dynamicStateCount = 2,
                .pDynamicStates = dynamic_states,
            };

            // сборка основного пайплайна
            const VkGraphicsPipelineCreateInfo pipeline_info = {
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                .stageCount = 2,
                .pStages = stages,
                .pVertexInputState = &vertex_input,
                .pInputAssemblyState = &input_assembly,
                .pViewportState = &viewport_state,
                .pRasterizationState = &rasterization,
                .pMultisampleState = &multisample,
                .pDepthStencilState = &depth_stencil,
                .pColorBlendState = &color_blend,
                .pDynamicState = &dynamic_state,
                .layout = vk_pipeline_layout,
                .renderPass = graphics::internal::context.render_pass,
            };

            if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &vk_pipeline) != VK_SUCCESS) return false;

            vkDestroyShaderModule(device, vert_m, nullptr);
            vkDestroyShaderModule(device, frag_m, nullptr);

            // unlit пайплайны
            VkShaderModule unlit_vert_m = loadShaderModule(resource_dir / "shaders/unlit.vert.spv");
            VkShaderModule unlit_frag_m = loadShaderModule(resource_dir / "shaders/unlit.frag.spv");
            if (!unlit_vert_m || !unlit_frag_m) return false;

            const VkPipelineShaderStageCreateInfo unlit_stages[] = {
                {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = unlit_vert_m, .pName = "main" },
                {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = unlit_frag_m, .pName = "main" },
            };

            const VkVertexInputBindingDescription line_binding = { .binding = 0, .stride = sizeof(SimpleVertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX };
            const VkVertexInputAttributeDescription line_attr = { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 0 };
            const VkPipelineVertexInputStateCreateInfo line_vertex_input = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                .vertexBindingDescriptionCount = 1,
                .pVertexBindingDescriptions = &line_binding,
                .vertexAttributeDescriptionCount = 1,
                .pVertexAttributeDescriptions = &line_attr,
            };

            VkGraphicsPipelineCreateInfo unlit_info = pipeline_info;
            unlit_info.stageCount = 2;
            unlit_info.pStages = unlit_stages;
            unlit_info.pVertexInputState = &line_vertex_input;
            unlit_info.layout = vk_pipeline_layout;

            // маркеры-кубы
            if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &unlit_info, nullptr, &vk_unlit_pipeline) != VK_SUCCESS) return false;

            // конусы прожекторов
            VkPipelineInputAssemblyStateCreateInfo lines_assembly = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                .topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
            };
            unlit_info.pInputAssemblyState = &lines_assembly;

            if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &unlit_info, nullptr, &vk_unlit_lines_pipeline) != VK_SUCCESS) return false;

            vkDestroyShaderModule(device, unlit_vert_m, nullptr);
            vkDestroyShaderModule(device, unlit_frag_m, nullptr);

            const VkShaderModule shadow_shader = loadShaderModule(resource_dir / "shaders/shadow.vert.spv");
            if (!shadow_shader) {
                return false;
            }
            const bool shadow_pipeline_created = shadow_maps::createPipeline(
                shadow_shader, vk_model_descriptor_set_layout, sizeof(Vertex), offsetof(Vertex, position));
            vkDestroyShaderModule(device, shadow_shader, nullptr);
            return shadow_pipeline_created;
        }

    } // namespace

    // создание начальных источников света
    bool initialize(const std::filesystem::path& resource_dir) {
        // стартовые лампы
        point_lights.push_back({ { 1.8f, 1.5f, 1.0f }, { 1.0f, 0.85f, 0.6f }, 2.4f });
        spot_lights.push_back({ { -1.8f, 2.2f, 1.2f }, glm::normalize(glm::vec3(0.8f, -1.0f, -0.6f)), { 0.3f, 0.7f, 1.0f }, 12.0f, 15.0f, 25.0f });

        // пайплайны зависят от дескрипторов, а дескрипторы от буферов
        if (!createBuffers()) {
            std::cerr << "createBuffers() failed! Check VMA allocations.\n";
            return false;
        }

        if (!createTextures(resource_dir)) {
            std::cerr << "Cannot load textures from assets/textures next to the executable.\n";
            return false;
        }

        if (!shadow_maps::createTargets()) {
            return false;
        }

        if (!createDescriptors()) {
            std::cerr << "createDescriptors() failed! Check descriptor layouts/pool.\n";
            return false;
        }

        if (!createPipelines(resource_dir)) {
            std::cerr << "createPipelines() failed! Check shader compilation.\n";
            return false;
        }

        return true;
    }

    // уничтожает все объекты в порядке, обратном созданию
    void shutdown() {
        auto& context = graphics::internal::context;
        vkDeviceWaitIdle(context.device);

        if (vk_unlit_lines_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(context.device, vk_unlit_lines_pipeline, nullptr);
            vk_unlit_lines_pipeline = VK_NULL_HANDLE;
        }
        if (vk_unlit_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(context.device, vk_unlit_pipeline, nullptr);
            vk_unlit_pipeline = VK_NULL_HANDLE;
        }
        if (vk_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(context.device, vk_pipeline, nullptr);
            vk_pipeline = VK_NULL_HANDLE;
        }

        if (vk_pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(context.device, vk_pipeline_layout, nullptr);
            vk_pipeline_layout = VK_NULL_HANDLE;
        }

        if (vk_descriptor_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(context.device, vk_descriptor_pool, nullptr);
            vk_descriptor_pool = VK_NULL_HANDLE;
        }
        shadow_maps::shutdown();
        if (vk_scene_descriptor_set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(context.device, vk_scene_descriptor_set_layout, nullptr);
            vk_scene_descriptor_set_layout = VK_NULL_HANDLE;
        }
        if (vk_model_descriptor_set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(context.device, vk_model_descriptor_set_layout, nullptr);
            vk_model_descriptor_set_layout = VK_NULL_HANDLE;
        }

        if (vk_texture_sampler != VK_NULL_HANDLE) {
            vkDestroySampler(context.device, vk_texture_sampler, nullptr);
            vk_texture_sampler = VK_NULL_HANDLE;
        }
        for (auto& texture : albedo_textures) {
            texture_resources::destroyTexture(texture);
        }
        texture_resources::destroyTexture(specular_texture);
        texture_resources::destroyTexture(black_texture);
        texture_resources::destroyTexture(emissive_texture);

        if (vk_scene_uniform_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, vk_scene_uniform_buffer, vk_scene_uniform_buffer_allocation);
            vk_scene_uniform_buffer = VK_NULL_HANDLE;
        }
        if (vk_point_ssbo != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, vk_point_ssbo, vk_point_ssbo_allocation);
            vk_point_ssbo = VK_NULL_HANDLE;
        }
        if (vk_spot_ssbo != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, vk_spot_ssbo, vk_spot_ssbo_allocation);
            vk_spot_ssbo = VK_NULL_HANDLE;
        }
        if (vk_model_uniform_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, vk_model_uniform_buffer, vk_model_uniform_buffer_allocation);
            vk_model_uniform_buffer = VK_NULL_HANDLE;
        }

        if (vk_vertex_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, vk_vertex_buffer, vk_vertex_buffer_allocation);
            vk_vertex_buffer = VK_NULL_HANDLE;
        }
        if (vk_index_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, vk_index_buffer, vk_index_buffer_allocation);
            vk_index_buffer = VK_NULL_HANDLE;
        }
        if (vk_marker_cube_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, vk_marker_cube_buffer, vk_marker_cube_alloc);
            vk_marker_cube_buffer = VK_NULL_HANDLE;
        }
        if (vk_cone_vertex_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, vk_cone_vertex_buffer, vk_cone_vertex_buffer_allocation);
            vk_cone_vertex_buffer = VK_NULL_HANDLE;
        }
    }

    // обновление данных сцены, камеры, ламп и интерфейса каждый кадр
    void update(double time) {
        const auto& extent = graphics::internal::context.swapchain_extent;
        const float aspect = float(sceneWidth()) / float(extent.height);

        // проекция, анимация и параметры траектории
        static int projection_mode = 0; // 0 = перспективная, 1 = ортографическая
        static bool is_playing = false; // идёт ли анимация
        static float anim_speed = 1.0f; // скорость анимации
        static float anim_radius = 1.2f; // радиус траектории
        static float anim_height = 0.3f; // амплитуда по Y
        static float anim_angle = 0.0f; // текущий угол на траектории

        // сколько секунд прошло с прошлого кадра
        // нужно, чтобы скорость анимации не зависела от FPS
        static double last_time = time;
        const double delta = time - last_time;
        last_time = time;

        // обновление угла анимации
        if (is_playing) {
            anim_angle += float(delta) * anim_speed;
            if (anim_angle > 2.0f * 3.14159265f) {
                anim_angle -= 2.0f * 3.14159265f;
            }
        }

        if (animate_texture) texture_time += float(delta);

        // UI (ImGUI)
        const auto display = ImGui::GetIO().DisplaySize;
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(controlsWidth(), display.y));
        ImGui::Begin("Octahedron Studio - Shadow Mapping", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
            ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
        ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * 0.57f);
        ImGui::Separator();

        // выбор текстуры и эффектов сэмплирования
        if (ImGui::CollapsingHeader("Shadow Mapping", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Sun shadows", &sun_shadows);
            ImGui::Checkbox("Soft shadows (3x3 PCF)", &soft_shadows);
            ImGui::SliderFloat("Sun coverage", &shadow_coverage, 3.0f, 24.0f, "%.1f units", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Depth bias", &shadow_bias, 0.0f, 0.008f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
            const std::string selection = shadow_spot_index < 0 ? "None" : "Spotlight #" + std::to_string(shadow_spot_index + 1);
            if (ImGui::BeginCombo("Spotlight shadow", selection.c_str())) {
                if (ImGui::Selectable("None", shadow_spot_index < 0)) {
                    shadow_spot_index = -1;
                }
                for (int i = 0; i < static_cast<int>(spot_lights.size()); ++i) {
                    const std::string label = "Spotlight #" + std::to_string(i + 1);
                    if (ImGui::Selectable(label.c_str(), shadow_spot_index == i)) {
                        shadow_spot_index = i;
                    }
                }
                ImGui::EndCombo();
            }
        }

        if (ImGui::CollapsingHeader("Texture & Sampling", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Combo("Main texture", &octahedron.material, material_names, material_count);
            ImGui::Checkbox("Show comparison model", &show_comparison);
            if (show_comparison) {
                ImGui::Combo("Comparison texture", &comparison_material, material_names, material_count);
            }
            ImGui::Combo("Sampling Effect", &octahedron.effect, "Original\0Waves + RGB split\0");
            if (octahedron.effect != 0) {
                ImGui::SliderFloat("Effect strength", &octahedron.effect_strength, 0.0f, 1.0f);
                ImGui::SliderFloat("Color modulation", &octahedron.color_modulation, 0.0f, 1.0f);
            }
            ImGui::Checkbox("Animate textures", &animate_texture);
        }

        // карты материала (specular, emissive)
        if (ImGui::CollapsingHeader("Material maps", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::ColorEdit3("Albedo tint", &octahedron.albedo.x);
            ImGui::Checkbox("Specular map", &octahedron.specular_map);
            ImGui::ColorEdit3("Specular tint", &octahedron.specular.x);
            ImGui::SliderFloat("Shininess", &octahedron.shininess, 1.0f, 256.0f);

            // emissive-настройки только для материалов с картой эмиссии
            ImGui::Checkbox("Emissive map", &octahedron.emissive_map);
            ImGui::SliderFloat("Emission", &octahedron.emission_strength, 0.0f, 3.0f);
            ImGui::ColorEdit3("Emission tint", &octahedron.emission_tint.x);
            if (octahedron.material == 0) ImGui::TextDisabled("Myasnikov uses a black emission texture.");
        }

        // анимация октаэдра
        if (ImGui::CollapsingHeader("Octahedron Transform & Animation", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat3("Position", &octahedron.position.x, -5.0f, 5.0f);
            ImGui::SliderFloat3("Rotation", &octahedron.rotationDeg.x, -180.0f, 180.0f);
            ImGui::SliderFloat3("Scale", &octahedron.scale.x, 0.1f, 3.0f);
            ImGui::Separator();
            ImGui::Checkbox("Play animation", &is_playing);
            ImGui::SliderFloat("Speed", &anim_speed, -3.0f, 3.0f);
            ImGui::SliderFloat("Radius", &anim_radius, 0.0f, 3.0f);
            ImGui::SliderFloat("Height", &anim_height, -1.5f, 1.5f);
        }

        // 4. КАМЕРА И ПРОЕКЦИЯ
        if (ImGui::CollapsingHeader("Projection & Camera")) {
            ImGui::RadioButton("Perspective", &projection_mode, 0);
            ImGui::SameLine();
            ImGui::RadioButton("Orthographic", &projection_mode, 1);
            ImGui::SliderFloat3("Camera Pos", &camera.position.x, -15.0f, 15.0f);
            ImGui::SliderFloat("Yaw", &camera.yaw, -180.0f, 180.0f);
            ImGui::SliderFloat("Pitch", &camera.pitch, -89.0f, 89.0f);
            ImGui::SliderFloat("FOV", &camera.fov, 15.0f, 110.0f);
        }

        // направленный и ambient свет
        if (ImGui::CollapsingHeader("Lighting: Directional & Ambient")) {
            ImGui::SliderFloat3("Direction", &dir_light_direction.x, -1.0f, 1.0f);
            // нормализация направления
            if (glm::length(dir_light_direction) > 0.001f) dir_light_direction = glm::normalize(dir_light_direction);
            ImGui::ColorEdit3("Sun Color", &dir_light_color.x);
            ImGui::SliderFloat("Sun Intensity", &dir_light_intensity, 0.0f, 5.0f);
            ImGui::Separator();
            ImGui::ColorEdit3("Ambient Light", &ambient_light_color.x);
            ImGui::Checkbox("Show Light Gizmos", &show_light_visualizers);
        }

        // список точечных источников с добавлением и удалением
        if (ImGui::CollapsingHeader("Point Lights (SSBO Array)")) {
            if (ImGui::Button("+ Add Point Light") && point_lights.size() < MAX_LIGHTS) {
                point_lights.push_back({ { 0.0f, 2.0f, 0.0f }, { 1.0f, 1.0f, 1.0f }, 5.0f });
            }
            ImGui::SameLine();
            ImGui::Text("(Count: %zu)", point_lights.size());

            for (size_t i = 0; i < point_lights.size(); ++i) {
                ImGui::PushID(static_cast<int>(i));
                std::string title = "Point Light #" + std::to_string(i + 1);
                if (ImGui::TreeNode(title.c_str())) {
                    ImGui::SliderFloat3("Position", &point_lights[i].position.x, -10.0f, 10.0f);
                    ImGui::ColorEdit3("Color", &point_lights[i].color.x);
                    ImGui::SliderFloat("Intensity", &point_lights[i].intensity, 0.1f, 30.0f);
                    if (ImGui::Button("Delete")) {
                        point_lights.erase(point_lights.begin() + i);
                        ImGui::TreePop();
                        ImGui::PopID();
                        break;
                    }
                    ImGui::TreePop();
                }
                ImGui::PopID();
            }
        }

        // список прожекторных источников
        if (ImGui::CollapsingHeader("Spot Lights (SSBO Array)")) {
            if (ImGui::Button("+ Add Spot Light") && spot_lights.size() < MAX_LIGHTS) {
                spot_lights.push_back({ { 0.0f, 3.0f, 0.0f }, { 0.0f, -1.0f, 0.0f }, { 1.0f, 1.0f, 1.0f }, 10.0f, 15.0f, 25.0f });
            }
            ImGui::SameLine();
            ImGui::Text("(Count: %zu)", spot_lights.size());

            for (size_t i = 0; i < spot_lights.size(); ++i) {
                ImGui::PushID(static_cast<int>(100 + i));
                std::string title = "Spot Light #" + std::to_string(i + 1);
                if (ImGui::TreeNode(title.c_str())) {
                    ImGui::SliderFloat3("Position", &spot_lights[i].position.x, -10.0f, 10.0f);
                    ImGui::SliderFloat3("Direction", &spot_lights[i].direction.x, -1.0f, 1.0f);
                    if (glm::length(spot_lights[i].direction) > 0.001f) spot_lights[i].direction = glm::normalize(spot_lights[i].direction);
                    else spot_lights[i].direction = glm::vec3(0.0f, -1.0f, 0.0f);
                    ImGui::ColorEdit3("Color", &spot_lights[i].color.x);
                    ImGui::SliderFloat("Intensity", &spot_lights[i].intensity, 0.1f, 50.0f);
                    auto& light = spot_lights[i];
                    // ограничение углов (inner < outer)
                    ImGui::SliderFloat("Inner Angle", &light.inner_angle_deg, 1.0f,
                        std::min(60.0f, light.outer_angle_deg - 0.1f), "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
                    ImGui::SliderFloat("Outer Angle", &light.outer_angle_deg,
                        light.inner_angle_deg + 0.1f, 80.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
                    clampSpotAngles(light);
                    if (ImGui::Button("Delete")) {
                        const int removed_index = static_cast<int>(i);
                        if (shadow_spot_index == removed_index) {
                            shadow_spot_index = -1;
                        } else if (shadow_spot_index > removed_index) {
                            --shadow_spot_index;
                        }
                        spot_lights.erase(spot_lights.begin() + i);
                        ImGui::TreePop();
                        ImGui::PopID();
                        break;
                    }
                    ImGui::TreePop();
                }
                ImGui::PopID();
            }
        }

        ImGui::PopItemWidth();
        ImGui::End();

        // расчёт камеры по yaw/pitch
        glm::vec3 front;
        front.x = cos(glm::radians(camera.yaw)) * cos(glm::radians(camera.pitch));
        front.y = sin(glm::radians(camera.pitch));
        front.z = sin(glm::radians(camera.yaw)) * cos(glm::radians(camera.pitch));
        front = glm::normalize(front);

        glm::mat4 view = glm::lookAt(camera.position, camera.position + front, glm::vec3(0.0f, 1.0f, 0.0f));

        // proj-матрица в зависимости от режима
        glm::mat4 proj;
        if (projection_mode == 0) {
            proj = glm::perspective(glm::radians(camera.fov), aspect, 0.1f, 100.0f);
        }
        else {
            float ortho_size = 5.0f;
            proj = glm::ortho(-ortho_size * aspect, ortho_size * aspect, -ortho_size, ortho_size, 0.1f, 100.0f);
        }
        proj[1][1] *= -1.0f; // инверсия Y 

        // камера, направленный свет, счётчики (scene UBO)
        vk_scene_uniform_buffer_mapped->view_proj = proj * view;
        vk_scene_uniform_buffer_mapped->camera_position = glm::vec4(camera.position, 1.0f);
        vk_scene_uniform_buffer_mapped->directional_light_direction = glm::vec4(normalizedLightDirection(dir_light_direction), 0.0f);
        vk_scene_uniform_buffer_mapped->directional_light_color = glm::vec4(dir_light_color * dir_light_intensity, 1.0f);
        vk_scene_uniform_buffer_mapped->ambient_light = glm::vec4(ambient_light_color, 1.0f);
        vk_scene_uniform_buffer_mapped->point_light_count = static_cast<uint32_t>(point_lights.size());
        vk_scene_uniform_buffer_mapped->spot_light_count = static_cast<uint32_t>(spot_lights.size());

        // point SSBO (только активные лампы)
        for (size_t i = 0; i < point_lights.size(); ++i) {
            vk_point_ssbo_mapped[i].position = glm::vec4(point_lights[i].position, point_lights[i].intensity);
            vk_point_ssbo_mapped[i].color = glm::vec4(point_lights[i].color, 1.0f);
        }

        // углы конвертируются в косинусы, чтобы в шейдере не считать acos
        for (size_t i = 0; i < spot_lights.size(); ++i) {
            clampSpotAngles(spot_lights[i]);
            vk_spot_ssbo_mapped[i].position = glm::vec4(spot_lights[i].position, std::cos(glm::radians(spot_lights[i].inner_angle_deg)));
            vk_spot_ssbo_mapped[i].direction = glm::vec4(spot_lights[i].direction, std::cos(glm::radians(spot_lights[i].outer_angle_deg)));
            vk_spot_ssbo_mapped[i].color = glm::vec4(spot_lights[i].color, spot_lights[i].intensity);
        }

        // расчёт модели октаэдра
        updateShadowMatrices();

        glm::vec3 final_position = octahedron.position;
        if (show_comparison) {
            final_position.x -= 0.9f;
        }
        glm::vec3 final_rotation = octahedron.rotationDeg;

        if (octahedron.animate && is_playing) {
            final_position.x += anim_radius * std::cos(anim_angle);
            final_position.z += anim_radius * std::sin(anim_angle * 2.0f);
            final_position.y += anim_height * std::sin(anim_angle * 3.0f);
            final_rotation.y += anim_angle * 40.0f;
            final_rotation.x += anim_angle * 20.0f;
        }

        // model-матрица октаэдра
        glm::mat4 model = glm::mat4(1.0f);
        model = glm::translate(model, final_position);
        model = glm::rotate(model, glm::radians(final_rotation.x), glm::vec3(1, 0, 0));
        model = glm::rotate(model, glm::radians(final_rotation.y), glm::vec3(0, 1, 0));
        model = glm::rotate(model, glm::radians(final_rotation.z), glm::vec3(0, 0, 1));
        model = glm::scale(model, octahedron.scale);

        // модель и материал
        const ModelUniform uniform = {
            model, glm::vec4(octahedron.albedo, 1.0f), glm::vec4(octahedron.specular, octahedron.shininess),
            glm::vec4(octahedron.emission_tint, octahedron.emission_strength),
            glm::ivec4(int(octahedron.specular_map), int(octahedron.emissive_map), 0, 0),
        };
        std::memcpy(vk_model_uniform_buffer_mapped, &uniform, sizeof(uniform));

        if (show_comparison) {
            const glm::mat4 comparison_model = glm::scale(
                glm::translate(glm::mat4(1.0f), glm::vec3(1.12f, -0.07f, 0.0f)), glm::vec3(0.90f));
            ModelUniform comparison = uniform;
            comparison.model = comparison_model;
            std::memcpy(vk_model_uniform_buffer_mapped + model_uniform_stride, &comparison, sizeof(comparison));
        }

        const ModelUniform floor_uniform{glm::mat4(1.0f), glm::vec4(1.0f), glm::vec4(0.05f, 0.05f, 0.05f, 24.0f),
                                         glm::vec4(0.0f), glm::ivec4(0, 0, 1, 0)};
        std::memcpy(vk_model_uniform_buffer_mapped + floor_slot * model_uniform_stride,
                    &floor_uniform, sizeof(floor_uniform));

        const auto allocator = graphics::internal::context.allocator;
        if (vmaFlushAllocation(allocator, vk_scene_uniform_buffer_allocation, 0, VK_WHOLE_SIZE) != VK_SUCCESS ||
            vmaFlushAllocation(allocator, vk_point_ssbo_allocation, 0, VK_WHOLE_SIZE) != VK_SUCCESS ||
            vmaFlushAllocation(allocator, vk_spot_ssbo_allocation, 0, VK_WHOLE_SIZE) != VK_SUCCESS) {
            throw std::runtime_error("Cannot flush scene buffers");
        }
    }

    // запись команд рендера в командный буфер текущего кадра
    void render(const graphics::internal::FrameData& fd) {
        vkResetCommandBuffer(fd.command_buffer, 0);

        const VkCommandBufferBeginInfo begin_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };

        vkBeginCommandBuffer(fd.command_buffer, &begin_info);

        const auto model_offset = [](uint32_t slot) { return static_cast<uint32_t>(slot * model_uniform_stride); };
        const std::array draws{
            shadow_maps::Draw{octahedron_index_count, floor_index_count, model_offset(floor_slot)},
            shadow_maps::Draw{0, octahedron_index_count, model_offset(primary_slot)},
            shadow_maps::Draw{0, octahedron_index_count, model_offset(comparison_slot)},
        };
        const auto active_draws = std::span(draws).first(show_comparison ? 3 : 2);
        shadow_maps::record(fd.command_buffer, shadow_maps::Light::Sun, sun_shadow_view_proj,
                            vk_vertex_buffer, vk_index_buffer, vk_material_descriptor_sets[0], active_draws);
        shadow_maps::record(fd.command_buffer, shadow_maps::Light::Spotlight, spot_shadow_view_proj,
                            vk_vertex_buffer, vk_index_buffer, vk_material_descriptor_sets[0],
                            shadow_spot_index >= 0 ? active_draws : std::span<const shadow_maps::Draw>{});

        // значения очистки
        const VkClearValue clear_values[] = {
            {.color = {.float32 = { 0.05f, 0.05f, 0.08f, 1.0f } } },
            {.depthStencil = { 1.0f, 0 } },
        };

        // начало render pass
        const VkRenderPassBeginInfo render_pass_begin = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = graphics::internal::context.render_pass,
            .framebuffer = fd.framebuffer,
            .renderArea = {.extent = graphics::internal::context.swapchain_extent },
            .clearValueCount = 2,
            .pClearValues = clear_values,
        };

        vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

        const auto extent = graphics::internal::context.swapchain_extent;
        const uint32_t scene_w = sceneWidth();
        const int32_t scene_x = static_cast<int32_t>(extent.width - scene_w);

        // динамические viewport и scissor
        const VkViewport viewport = {
            .x = static_cast<float>(scene_x), .y = 0.0f,
            .width = static_cast<float>(scene_w),
            .height = float(graphics::internal::context.swapchain_extent.height),
            .minDepth = 0.0f, .maxDepth = 1.0f,
        };
        const VkRect2D scissor = {
            .offset = { scene_x, 0 },
            .extent = { scene_w, extent.height }
        };

        vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
        vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

        // отрисовка октаэдра
        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_pipeline);

        const VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_vertex_buffer, &offset);
        vkCmdBindIndexBuffer(fd.command_buffer, vk_index_buffer, 0, VK_INDEX_TYPE_UINT32);

        // scene set (set=0)
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            vk_pipeline_layout, 0, 1, &vk_scene_descriptor_set, 0, nullptr);

        const auto drawModel = [&](const shadow_maps::Draw& draw, int material, const TexturePushConstants& settings) {
            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                vk_pipeline_layout, 1, 1, &vk_material_descriptor_sets[material], 1, &draw.uniform_offset);
            vkCmdPushConstants(fd.command_buffer, vk_pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                sizeof(settings), &settings);
            vkCmdDrawIndexed(fd.command_buffer, draw.index_count, 1, draw.first_index, 0, 0);
        };
        drawModel(draws[0], 0, {});
        drawModel(draws[1], octahedron.material, {
            texture_time, octahedron.effect_strength, octahedron.color_modulation, octahedron.effect
        });
        if (show_comparison) {
            drawModel(draws[2], comparison_material, {});
        }

        // отрисовка маркеров источников света
        if (show_light_visualizers) {
            uint32_t marker_index = model_count;
            vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_unlit_pipeline);
            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                vk_pipeline_layout, 0, 1, &vk_scene_descriptor_set, 0, nullptr);

            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_marker_cube_buffer, &offset);

            for (const auto& pl : point_lights) {
                glm::mat4 m = glm::translate(glm::mat4(1.0f), pl.position);
                m = glm::scale(m, glm::vec3(1.5f));
                bindMarkerUniform(fd.command_buffer, marker_index, m, glm::vec4(pl.color, 1.0f));
                vkCmdDraw(fd.command_buffer, 36, 1, 0, 0);
            }

            for (const auto& sl : spot_lights) {
                glm::mat4 m = glm::translate(glm::mat4(1.0f), sl.position);
                m = glm::scale(m, glm::vec3(1.5f));
                bindMarkerUniform(fd.command_buffer, marker_index, m, glm::vec4(sl.color, 1.0f)); 
                vkCmdDraw(fd.command_buffer, 36, 1, 0, 0);
            }

            vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_unlit_lines_pipeline);
            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_cone_vertex_buffer, &offset);

            for (const auto& sl : spot_lights) {
                glm::vec3 dir = glm::normalize(sl.direction);
                glm::vec3 default_dir(0.0f, 0.0f, 1.0f);
                glm::mat4 rot(1.0f);

                if (glm::length(dir - default_dir) > 0.0001f) {
                    if (glm::length(dir + default_dir) < 0.0001f) {
                        rot = glm::rotate(glm::mat4(1.0f), glm::radians(180.0f), glm::vec3(1, 0, 0));
                    }
                    else {
                        glm::vec3 axis = glm::cross(default_dir, dir);
                        float angle = std::acos(std::clamp(glm::dot(default_dir, dir), -1.0f, 1.0f));
                        rot = glm::rotate(glm::mat4(1.0f), angle, glm::normalize(axis));
                    }
                }

                const float length = 2.5f;

                // внешний конус
                float radius_outer = length * std::tan(glm::radians(sl.outer_angle_deg));
                glm::mat4 m_outer = glm::translate(glm::mat4(1.0f), sl.position) * rot * glm::scale(glm::mat4(1.0f), glm::vec3(radius_outer, radius_outer, length));
                bindMarkerUniform(fd.command_buffer, marker_index, m_outer, glm::vec4(sl.color, 1.0f));
                vkCmdDraw(fd.command_buffer, cone_vertex_count, 1, 0, 0);

                // внутренний конус
                float radius_inner = length * std::tan(glm::radians(sl.inner_angle_deg));
                glm::mat4 m_inner = glm::translate(glm::mat4(1.0f), sl.position) * rot * glm::scale(glm::mat4(1.0f), glm::vec3(radius_inner, radius_inner, length));
                bindMarkerUniform(fd.command_buffer, marker_index, m_inner, glm::vec4(sl.color * 1.3f, 1.0f));
                vkCmdDraw(fd.command_buffer, cone_vertex_count, 1, 0, 0);
            }
        }

        vkCmdEndRenderPass(fd.command_buffer);
        vkEndCommandBuffer(fd.command_buffer);
        if (vmaFlushAllocation(graphics::internal::context.allocator,
            vk_model_uniform_buffer_allocation, 0, VK_WHOLE_SIZE) != VK_SUCCESS) {
            throw std::runtime_error("Cannot flush model uniforms");
        }
    }

} // namespace application
