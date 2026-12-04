#pragma once

#include <span>

#include <glm/mat4x4.hpp>

#include "graphics_internal.hpp"

namespace shadow_maps {

enum class Light { Sun, Spotlight };

struct Draw {
    uint32_t first_index;
    uint32_t index_count;
    uint32_t uniform_offset;
};

bool createTargets();
bool createPipeline(VkShaderModule shader, VkDescriptorSetLayout model_layout,
                    uint32_t vertex_stride, uint32_t position_offset);
VkDescriptorImageInfo descriptor(Light light);
void record(VkCommandBuffer command, Light light, const glm::mat4& view_projection,
            VkBuffer vertices, VkBuffer indices, VkDescriptorSet model_set,
            std::span<const Draw> draws);
void shutdown();

} // namespace shadow_maps
