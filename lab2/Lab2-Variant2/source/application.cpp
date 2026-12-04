#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <imgui.h>

namespace application {
namespace {

using graphics::internal::context;

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
};

// Each column and vector matches a 16-byte slot in scene.glsl.
struct alignas(16) SceneUniform {
    glm::mat4 viewProjection;
    glm::vec4 cameraPosition;
    glm::vec4 directionalDirection;
    glm::vec4 directionalRadiance;
    glm::vec4 ambientRadiance;
    glm::uvec4 lightCounts;
};

struct alignas(16) ModelUniform {
    glm::mat4 transform;
    glm::vec4 albedo;
    glm::vec4 specularShininess;
};

struct alignas(16) GpuPoint {
    glm::vec4 positionIntensity;
    glm::vec4 color;
};
struct alignas(16) GpuSpot {
    glm::vec4 positionIntensity;
    glm::vec4 colorInnerCos;
    glm::vec4 directionOuterCos;
};

static_assert(sizeof(SceneUniform) == 144);
static_assert(sizeof(ModelUniform) == 96);
static_assert(sizeof(GpuPoint) == 32 && sizeof(GpuSpot) == 48);

struct Buffer {
    VkBuffer handle{};
    VmaAllocation allocation{};
    void* mapped{};
    VkDeviceSize bytes{};
};

struct PointLight {
    glm::vec3 position{-1.8f, 0.7f, 1.6f};
    glm::vec3 color{0.20f, 0.55f, 1.0f};
    float intensity = 4.0f;
};

struct SpotLight {
    PointLight light{{1.9f, 1.4f, 1.0f}, {1.0f, 0.45f, 0.20f}, 8.0f};
    glm::vec3 direction{-1.9f, -1.4f, -1.0f};
    float inner = 15.0f;
    float outer = 29.0f;
};

struct Camera {
    glm::vec3 position{3.0f, 2.0f, 5.5f};
    float yaw = -118.6f;
    float pitch = -17.7f;
    float fov = 43.0f;
};

Camera camera;
glm::vec3 rotation{0.0f};
glm::vec3 albedo{0.30f, 0.66f, 0.79f};
glm::vec3 specular{0.75f};
float shininess = 36.0f;
glm::vec3 ambientColor{0.84f, 0.90f, 1.0f};
float ambientIntensity = 0.20f;
bool directionalEnabled = true;
glm::vec3 directionalDirection{-0.7f, -0.8f, -0.4f};
glm::vec3 directionalColor{1.0f, 0.95f, 0.85f};
float directionalIntensity = 0.85f;
std::vector<PointLight> pointLights(1);
std::vector<SpotLight> spotLights(1);
bool showMarkers = true;
bool showCones = true;
bool autoRotate = false;
float spin = 0.0f;
double previousTime = 0.0;

Buffer vertices, sceneBuffer, modelBuffer, pointBuffer, spotBuffer;
VkDeviceSize maxStorageBytes{};
VkDescriptorSetLayout sceneLayout{}, modelLayout{};
VkDescriptorPool descriptorPool{};
VkDescriptorSet sceneSet{}, modelSet{};
VkPipelineLayout pipelineLayout{};
VkPipeline modelPipeline{}, markerPipeline{}, conePipeline{};
uint32_t vertexCount{};
constexpr uint32_t markerVertexCount = 36;
constexpr uint32_t coneVertexCount = (32 + 4 + 1) * 2;

bool check(VkResult result, const char* operation) {
    if (result == VK_SUCCESS) {
        return true;
    }
    std::cerr << operation << " failed (VkResult " << result << ")\n";
    return false;
}

bool createBuffer(Buffer& buffer, VkDeviceSize bytes, VkBufferUsageFlags usage) {
    const VkBufferCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    const VmaAllocationCreateInfo allocation{
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO,
    };
    VmaAllocationInfo memory{};
    if (!check(vmaCreateBuffer(context.allocator, &info, &allocation, &buffer.handle,
                               &buffer.allocation, &memory), "Creating a mapped buffer")) {
        return false;
    }
    buffer.mapped = memory.pMappedData;
    buffer.bytes = bytes;
    return true;
}

void destroyBuffer(Buffer& buffer) {
    if (buffer.handle) {
        vmaDestroyBuffer(context.allocator, buffer.handle, buffer.allocation);
        buffer = {};
    }
}

bool flush(const Buffer& buffer, VkDeviceSize bytes) {
    return check(vmaFlushAllocation(context.allocator, buffer.allocation, 0, bytes), "Flushing a buffer");
}

bool writeBuffer(const Buffer& buffer, const void* data, size_t bytes) {
    std::memcpy(buffer.mapped, data, bytes);
    return flush(buffer, bytes);
}

void writeDescriptor(VkDescriptorSet set, uint32_t binding, VkDescriptorType type, const Buffer& buffer) {
    const VkDescriptorBufferInfo info{buffer.handle, 0, buffer.bytes};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set,
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = type,
        .pBufferInfo = &info,
    };
    vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
}

template<class GpuLight, class Light, class Pack>
bool uploadLights(const std::vector<Light>& lights, Buffer& buffer, uint32_t binding, Pack pack) {
    const auto needed = std::max<size_t>(lights.size(), 1);
    if (needed > buffer.bytes / sizeof(GpuLight)) {
        const VkDeviceSize maxCount = maxStorageBytes / sizeof(GpuLight);
        const VkDeviceSize doubled = 2 * (buffer.bytes / sizeof(GpuLight));
        const VkDeviceSize capacity = std::min(maxCount, std::max<VkDeviceSize>(needed, doubled));
        Buffer grown;
        if (!createBuffer(grown, capacity * sizeof(GpuLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
            return false;
        }
        // prepare() waits for the previous frame before we replace either descriptor.
        writeDescriptor(sceneSet, binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, grown);
        destroyBuffer(buffer);
        buffer = grown;
    }
    for (size_t i = 0; i < lights.size(); ++i) {
        const GpuLight data = pack(lights[i]);
        auto* destination = static_cast<std::byte*>(buffer.mapped);
        std::memcpy(destination + i * sizeof(GpuLight), &data, sizeof(data));
    }
    return lights.empty() || flush(buffer, lights.size() * sizeof(GpuLight));
}

bool createOctahedron() {
    // The six axis endpoints are equally far from the origin. Every edge is sqrt(2).
    const glm::vec3 top{0, 1, 0};
    const glm::vec3 bottom{0, -1, 0};
    const std::array<glm::vec3, 4> ring{
        glm::vec3(1, 0, 0), glm::vec3(0, 0, 1), glm::vec3(-1, 0, 0), glm::vec3(0, 0, -1)
    };

    std::array<Vertex, 24> mesh{};
    size_t index = 0;
    const auto addFace = [&](glm::vec3 a, glm::vec3 b, glm::vec3 c) {
        // Duplicate vertices between faces so each triangular face has its own normal.
        const glm::vec3 normal = glm::normalize(glm::cross(b - a, c - a));
        mesh[index++] = {a, normal};
        mesh[index++] = {b, normal};
        mesh[index++] = {c, normal};
    };
    for (size_t i = 0; i < ring.size(); ++i) {
        const auto next = (i + 1) % ring.size();
        addFace(top, ring[next], ring[i]);
        addFace(bottom, ring[i], ring[next]);
    }
    vertexCount = static_cast<uint32_t>(mesh.size());
    return createBuffer(vertices, sizeof(mesh), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)
        && writeBuffer(vertices, mesh.data(), sizeof(mesh));
}

bool makeDescriptorLayout(const VkDescriptorSetLayoutBinding* bindings, uint32_t count,
                          VkDescriptorSetLayout& layout) {
    const VkDescriptorSetLayoutCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = count,
        .pBindings = bindings,
    };
    return check(vkCreateDescriptorSetLayout(context.device, &info, nullptr, &layout),
                 "Creating a descriptor layout");
}

bool createDescriptors() {
    constexpr VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkDescriptorSetLayoutBinding sceneBindings[]{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, stages, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stages, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stages, nullptr},
    };
    const VkDescriptorSetLayoutBinding modelBinding{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, stages, nullptr};
    if (!makeDescriptorLayout(sceneBindings, 3, sceneLayout)
        || !makeDescriptorLayout(&modelBinding, 1, modelLayout)) {
        return false;
    }
    const VkDescriptorPoolSize sizes[]{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
    };
    const VkDescriptorPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2, .poolSizeCount = 2, .pPoolSizes = sizes,
    };
    if (!check(vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool),
               "Creating the descriptor pool")) {
        return false;
    }

    const VkDescriptorSetLayout layouts[]{sceneLayout, modelLayout};
    VkDescriptorSet sets[2]{};
    const VkDescriptorSetAllocateInfo allocate{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptorPool,
        .descriptorSetCount = 2,
        .pSetLayouts = layouts,
    };
    if (!check(vkAllocateDescriptorSets(context.device, &allocate, sets), "Allocating descriptor sets")) {
        return false;
    }
    sceneSet = sets[0];
    modelSet = sets[1];
    if (!createBuffer(sceneBuffer, sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
        || !createBuffer(modelBuffer, sizeof(ModelUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)) {
        return false;
    }
    writeDescriptor(sceneSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, sceneBuffer);
    writeDescriptor(modelSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, modelBuffer);

    const VkPipelineLayoutCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = layouts,
    };
    return check(vkCreatePipelineLayout(context.device, &pipelineInfo, nullptr, &pipelineLayout),
                 "Creating the pipeline layout");
}

VkShaderModule loadShader(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto end = file.tellg();
    if (end <= 0 || static_cast<size_t>(end) % sizeof(uint32_t) != 0) {
        std::cerr << "Cannot open a valid SPIR-V file: " << path << '\n';
        return VK_NULL_HANDLE;
    }
    const auto bytes = static_cast<size_t>(end);
    std::vector<uint32_t> code(bytes / sizeof(uint32_t));
    if (!file.seekg(0).read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(bytes))) {
        std::cerr << "Cannot read shader: " << path << '\n';
        return VK_NULL_HANDLE;
    }
    const VkShaderModuleCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = bytes,
        .pCode = code.data(),
    };
    VkShaderModule shader{};
    check(vkCreateShaderModule(context.device, &info, nullptr, &shader), "Creating a shader module");
    return shader;
}

bool createPipeline(const std::filesystem::path& shaderDir, const char* vertexName,
                    const char* fragmentName, VkPrimitiveTopology topology,
                    bool vertexBuffer, VkPipeline& pipeline) {
    const VkShaderModule vertex = loadShader(shaderDir / vertexName);
    const VkShaderModule fragment = loadShader(shaderDir / fragmentName);
    VkResult result = VK_ERROR_INITIALIZATION_FAILED;
    if (vertex && fragment) {
        const VkPipelineShaderStageCreateInfo stages[]{
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vertex, .pName = "main"},
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fragment, .pName = "main"},
        };
        const VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
        const VkVertexInputAttributeDescription attributes[]{
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
        };
        VkPipelineVertexInputStateCreateInfo input{.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        if (vertexBuffer) {
            input.vertexBindingDescriptionCount = 1;
            input.pVertexBindingDescriptions = &binding;
            input.vertexAttributeDescriptionCount = 2;
            input.pVertexAttributeDescriptions = attributes;
        }

        const VkPipelineInputAssemblyStateCreateInfo assembly{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = topology,
        };
        const VkPipelineViewportStateCreateInfo viewport{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1,
        };
        const VkPipelineRasterizationStateCreateInfo raster{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .lineWidth = 1.0f,
        };
        const VkPipelineMultisampleStateCreateInfo multisample{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };
        const VkPipelineDepthStencilStateCreateInfo depth{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
        };
        const VkPipelineColorBlendAttachmentState attachment{
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
                            | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        };
        const VkPipelineColorBlendStateCreateInfo blend{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &attachment,
        };
        const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        const VkPipelineDynamicStateCreateInfo dynamic{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2,
            .pDynamicStates = states,
        };
        const VkGraphicsPipelineCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .stageCount = 2, .pStages = stages,
            .pVertexInputState = &input, .pInputAssemblyState = &assembly, .pViewportState = &viewport,
            .pRasterizationState = &raster, .pMultisampleState = &multisample, .pDepthStencilState = &depth,
            .pColorBlendState = &blend, .pDynamicState = &dynamic, .layout = pipelineLayout,
            .renderPass = context.render_pass,
        };
        result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    }
    vkDestroyShaderModule(context.device, fragment, nullptr);
    vkDestroyShaderModule(context.device, vertex, nullptr);
    return check(result, "Creating a graphics pipeline");
}

glm::vec3 cameraForward() {
    const float yaw = glm::radians(camera.yaw);
    const float pitch = glm::radians(camera.pitch);
    return {std::cos(pitch) * std::cos(yaw), std::sin(pitch), std::cos(pitch) * std::sin(yaw)};
}

glm::vec3 lightDirection(glm::vec3 direction) {
    if (glm::dot(direction, direction) < 1e-8f) {
        return {0.0f, -1.0f, 0.0f};
    }
    return glm::normalize(direction);
}

void editPoint(PointLight& light) {
    ImGui::DragFloat3("Position", &light.position.x, 0.05f);
    ImGui::ColorEdit3("Color", &light.color.x);
    ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 30.0f);
}

template<class Light, class Edit>
void editLightList(const char* label, std::vector<Light>& lights, size_t maxCount, Edit edit) {
    if (!ImGui::CollapsingHeader(label, ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    ImGui::PushID(label);
    ImGui::BeginDisabled(lights.size() >= maxCount);
    if (ImGui::Button("Add light")) {
        lights.emplace_back();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::TextDisabled("%zu active", lights.size());
    for (size_t i = 0; i < lights.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        bool removed = false;
        if (ImGui::TreeNodeEx("Light", ImGuiTreeNodeFlags_DefaultOpen, "Light %zu", i + 1)) {
            edit(lights[i]);
            removed = ImGui::Button("Remove");
            ImGui::TreePop();
        }
        ImGui::PopID();
        if (removed) {
            lights.erase(lights.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    }
    ImGui::PopID();
}

void drawInterface() {
    ImGui::SetNextWindowPos(ImVec2(16, 16), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(350, 660), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Camera and lighting | Variant 2")) {
        ImGui::TextUnformatted("Regular octahedron");
        if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::DragFloat3("Position", &camera.position.x, 0.05f);
            ImGui::SliderFloat("Yaw", &camera.yaw, -180.0f, 180.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Pitch", &camera.pitch, -89.0f, 89.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Field of view", &camera.fov, 20.0f, 100.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
            if (ImGui::Button("Reset camera")) {
                camera = {};
            }
            ImGui::TextDisabled("WASD / Q E move, arrows look");
        }
        if (ImGui::CollapsingHeader("Model and material", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::DragFloat3("Rotation", &rotation.x, 0.75f, -180.0f, 180.0f, "%.0f deg");
            ImGui::Checkbox("Auto-rotate", &autoRotate);
            ImGui::ColorEdit3("Albedo", &albedo.x);
            ImGui::ColorEdit3("Specular color", &specular.x);
            ImGui::SliderFloat("Shininess", &shininess, 1.0f, 256.0f, "%.0f",
                               ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        }
        if (ImGui::CollapsingHeader("Ambient and directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::ColorEdit3("Ambient color", &ambientColor.x);
            ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0.0f, 1.0f);
            ImGui::Checkbox("Directional enabled", &directionalEnabled);
            ImGui::DragFloat3("Direction", &directionalDirection.x, 0.02f);
            ImGui::ColorEdit3("Directional color", &directionalColor.x);
            ImGui::SliderFloat("Directional intensity", &directionalIntensity, 0.0f, 4.0f);
        }
        editLightList("Point lights", pointLights, maxStorageBytes / sizeof(GpuPoint), editPoint);
        editLightList("Spot lights", spotLights, maxStorageBytes / sizeof(GpuSpot), [](SpotLight& spot) {
            editPoint(spot.light);
            ImGui::DragFloat3("Direction", &spot.direction.x, 0.02f);
            ImGui::SliderFloat("Inner half-angle", &spot.inner, 0.0f, spot.outer, "%.1f deg");
            ImGui::SliderFloat("Outer half-angle", &spot.outer, spot.inner, 85.0f, "%.1f deg");
            spot.outer = std::clamp(spot.outer, 0.0f, 85.0f);
            spot.inner = std::clamp(spot.inner, 0.0f, spot.outer);
        });
        if (ImGui::CollapsingHeader("Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Light markers", &showMarkers);
            ImGui::Checkbox("Spotlight cones", &showCones);
        }
    }
    ImGui::End();
}

bool uploadFrame() {
    const auto extent = context.swapchain_extent;
    const glm::vec3 forward = cameraForward();
    const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
    glm::mat4 projection = glm::perspective(glm::radians(camera.fov), aspect, 0.05f, 100.0f);
    projection[1][1] *= -1.0f;
    const SceneUniform scene{
        projection * glm::lookAt(camera.position, camera.position + forward, glm::vec3(0, 1, 0)),
        glm::vec4(camera.position, 1.0f),
        glm::vec4(lightDirection(directionalDirection), 0.0f),
        glm::vec4(directionalEnabled ? directionalColor * directionalIntensity : glm::vec3(0), 0.0f),
        glm::vec4(ambientColor * ambientIntensity, 0.0f),
        glm::uvec4(static_cast<uint32_t>(pointLights.size()), static_cast<uint32_t>(spotLights.size()), 0, 0),
    };

    glm::mat4 transform(1.0f);
    transform = glm::rotate(transform, glm::radians(rotation.y + spin), glm::vec3(0, 1, 0));
    transform = glm::rotate(transform, glm::radians(rotation.x), glm::vec3(1, 0, 0));
    transform = glm::rotate(transform, glm::radians(rotation.z), glm::vec3(0, 0, 1));
    const ModelUniform model{transform, glm::vec4(albedo, 1.0f), glm::vec4(specular, shininess)};

    return uploadLights<GpuPoint>(pointLights, pointBuffer, 1, [](const PointLight& light) {
        return GpuPoint{glm::vec4(light.position, light.intensity), glm::vec4(light.color, 0)};
    }) && uploadLights<GpuSpot>(spotLights, spotBuffer, 2, [](const SpotLight& spot) {
        return GpuSpot{
            glm::vec4(spot.light.position, spot.light.intensity),
            glm::vec4(spot.light.color, std::cos(glm::radians(spot.inner))),
            glm::vec4(lightDirection(spot.direction), std::cos(glm::radians(spot.outer))),
        };
    }) && writeBuffer(sceneBuffer, &scene, sizeof(scene)) && writeBuffer(modelBuffer, &model, sizeof(model));
}

} // namespace

bool initialize(const std::filesystem::path& shaderDir) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context.physical_device, &properties);
    maxStorageBytes = properties.limits.maxStorageBufferRange;

    return createOctahedron() && createDescriptors()
        && createPipeline(shaderDir, "octahedron.vert.spv", "octahedron.frag.spv",
                          VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true, modelPipeline)
        && createPipeline(shaderDir, "marker.vert.spv", "unlit.frag.spv",
                          VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, markerPipeline)
        && createPipeline(shaderDir, "cone.vert.spv", "unlit.frag.spv",
                          VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false, conePipeline);
}

void shutdown() {
    vkDeviceWaitIdle(context.device);
    vkDestroyPipeline(context.device, conePipeline, nullptr);
    vkDestroyPipeline(context.device, markerPipeline, nullptr);
    vkDestroyPipeline(context.device, modelPipeline, nullptr);
    vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
    vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(context.device, modelLayout, nullptr);
    vkDestroyDescriptorSetLayout(context.device, sceneLayout, nullptr);
    destroyBuffer(spotBuffer);
    destroyBuffer(pointBuffer);
    destroyBuffer(modelBuffer);
    destroyBuffer(sceneBuffer);
    destroyBuffer(vertices);
}

void update(double time) {
    const float dt = static_cast<float>(std::clamp(time - previousTime, 0.0, 0.1));
    previousTime = time;
    if (!ImGui::GetIO().WantCaptureKeyboard) {
        const auto axis = [](ImGuiKey positive, ImGuiKey negative) {
            return float(ImGui::IsKeyDown(positive)) - float(ImGui::IsKeyDown(negative));
        };
        constexpr glm::vec3 up{0, 1, 0};
        const glm::vec3 forward = cameraForward();
        const glm::vec3 right = glm::normalize(glm::cross(forward, up));
        const glm::vec3 move = forward * axis(ImGuiKey_W, ImGuiKey_S)
                             + right * axis(ImGuiKey_D, ImGuiKey_A)
                             + up * axis(ImGuiKey_E, ImGuiKey_Q);
        if (glm::dot(move, move) > 0) {
            camera.position += glm::normalize(move) * (2.5f * dt);
        }
        camera.yaw = std::remainder(camera.yaw + 85.0f * dt * axis(ImGuiKey_RightArrow, ImGuiKey_LeftArrow), 360.0f);
        camera.pitch = std::clamp(camera.pitch + 85.0f * dt * axis(ImGuiKey_UpArrow, ImGuiKey_DownArrow), -89.0f, 89.0f);
    }
    if (autoRotate) {
        spin = std::fmod(spin + 27.0f * dt, 360.0f);
    }
    drawInterface();
}

bool render(const graphics::internal::FrameData& frame) {
    if (!uploadFrame()) {
        return false;
    }

    const VkCommandBuffer cmd = frame.command_buffer;
    const VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (!check(vkBeginCommandBuffer(cmd, &begin), "Beginning command recording")) {
        return false;
    }

    const auto extent = context.swapchain_extent;
    VkClearValue clears[2]{};
    clears[0].color = {{0.022f, 0.034f, 0.057f, 1.0f}};
    clears[1].depthStencil = {1.0f, 0};
    const VkRenderPassBeginInfo pass{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context.render_pass,
        .framebuffer = frame.framebuffer,
        .renderArea = {{0, 0}, extent},
        .clearValueCount = 2,
        .pClearValues = clears,
    };
    const VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, extent};
    vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    const VkDescriptorSet sets[]{sceneSet, modelSet};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 2, sets, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, modelPipeline);
    constexpr VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertices.handle, &offset);
    vkCmdDraw(cmd, vertexCount, 1, 0, 0);

    const uint32_t spotCount = static_cast<uint32_t>(spotLights.size());
    const uint32_t lightCount = static_cast<uint32_t>(pointLights.size()) + spotCount;
    if (showMarkers && lightCount) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, markerPipeline);
        vkCmdDraw(cmd, markerVertexCount, lightCount, 0, 0);
    }
    if (showCones && spotCount) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, conePipeline);
        vkCmdDraw(cmd, coneVertexCount, spotCount, 0, 0);
    }
    vkCmdEndRenderPass(cmd);
    return check(vkEndCommandBuffer(cmd), "Ending command recording");
}

} // namespace application
