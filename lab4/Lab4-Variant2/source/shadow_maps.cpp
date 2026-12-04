#include "shadow_maps.hpp"

#include <array>
#include <iostream>

#include <glm/gtc/type_ptr.hpp>

namespace shadow_maps {
namespace {

using graphics::internal::context;

constexpr VkExtent2D map_extent{2048, 2048};
constexpr VkImageLayout sampled_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
constexpr VkImageLayout attachment_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

struct DepthMap {
    VkImage image{};
    VmaAllocation memory{};
    VkImageView view{};
    bool initialized = false;
};

std::array<DepthMap, 2> maps;
VkFormat depth_format = VK_FORMAT_UNDEFINED;
VkSampler compare_sampler{};
VkPipelineLayout pipeline_layout{};
VkPipeline pipeline{};

bool check(VkResult result, const char* operation) {
    if (result == VK_SUCCESS) {
        return true;
    }
    std::cerr << operation << " failed (VkResult " << result << ")\n";
    return false;
}

VkFormat selectDepthFormat() {
    constexpr VkFormatFeatureFlags2 required = VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT
        | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
    for (const auto candidate : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties3 features{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 properties{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &features};
        vkGetPhysicalDeviceFormatProperties2(context.physical_device, candidate, &properties);
        if ((features.optimalTilingFeatures & required) == required) {
            return candidate;
        }
    }
    return VK_FORMAT_UNDEFINED;
}

bool createDepthMap(DepthMap& target) {
    const VkImageCreateInfo image_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = depth_format,
        .extent = {map_extent.width, map_extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VmaAllocationCreateInfo memory_info{
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    };
    if (!check(vmaCreateImage(context.allocator, &image_info, &memory_info,
                              &target.image, &target.memory, nullptr), "Allocating a shadow map")) {
        return false;
    }

    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = target.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = depth_format,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    return check(vkCreateImageView(context.device, &view_info, nullptr, &target.view),
                 "Creating a shadow map view");
}

void transition(VkCommandBuffer command, const DepthMap& target, bool to_attachment) {
    constexpr VkPipelineStageFlags depth_tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                                                | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    const auto old_layout = to_attachment
        ? (target.initialized ? sampled_layout : VK_IMAGE_LAYOUT_UNDEFINED) : attachment_layout;
    const VkImageMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = to_attachment
            ? (target.initialized ? VkAccessFlags(VK_ACCESS_SHADER_READ_BIT) : 0U)
            : VkAccessFlags(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT),
        .dstAccessMask = to_attachment
            ? VkAccessFlags(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
            : VkAccessFlags(VK_ACCESS_SHADER_READ_BIT),
        .oldLayout = old_layout,
        .newLayout = to_attachment ? attachment_layout : sampled_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = target.image,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    const VkPipelineStageFlags source = to_attachment
        ? (target.initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)
        : depth_tests;
    const VkPipelineStageFlags destination = to_attachment ? depth_tests : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    vkCmdPipelineBarrier(command, source, destination, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

} // namespace

bool createTargets() {
    depth_format = selectDepthFormat();
    if (depth_format == VK_FORMAT_UNDEFINED) {
        std::cerr << "No sampled depth format supports comparison\n";
        return false;
    }
    for (auto& map : maps) {
        if (!createDepthMap(map)) {
            return false;
        }
    }

    const VkSamplerCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_LESS,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
    };
    return check(vkCreateSampler(context.device, &info, nullptr, &compare_sampler),
                 "Creating the comparison sampler");
}

bool createPipeline(VkShaderModule shader, VkDescriptorSetLayout model_layout,
                    uint32_t vertex_stride, uint32_t position_offset) {
    const VkPushConstantRange matrix_range{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)};
    const VkPipelineLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &model_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &matrix_range,
    };
    if (!check(vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout),
               "Creating the shadow pipeline layout")) {
        return false;
    }

    const VkPipelineShaderStageCreateInfo stage{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = shader, .pName = "main",
    };
    const VkVertexInputBindingDescription binding{0, vertex_stride, VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription attribute{0, 0, VK_FORMAT_R32G32B32_SFLOAT, position_offset};
    const VkPipelineVertexInputStateCreateInfo vertices{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &attribute,
    };
    const VkPipelineInputAssemblyStateCreateInfo assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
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
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkPipelineColorBlendStateCreateInfo color{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
    };
    const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = states,
    };
    const VkPipelineRenderingCreateInfo rendering{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .depthAttachmentFormat = depth_format,
    };
    const VkGraphicsPipelineCreateInfo pipeline_info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering,
        .stageCount = 1, .pStages = &stage,
        .pVertexInputState = &vertices,
        .pInputAssemblyState = &assembly,
        .pViewportState = &viewport,
        .pRasterizationState = &raster,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depth,
        .pColorBlendState = &color,
        .pDynamicState = &dynamic,
        .layout = pipeline_layout,
        .renderPass = VK_NULL_HANDLE,
    };
    return check(vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline),
                 "Creating the depth-only dynamic rendering pipeline");
}

VkDescriptorImageInfo descriptor(Light light) {
    return {compare_sampler, maps[static_cast<size_t>(light)].view, sampled_layout};
}

void record(VkCommandBuffer command, Light light, const glm::mat4& view_projection,
            VkBuffer vertices, VkBuffer indices, VkDescriptorSet model_set,
            std::span<const Draw> draws) {
    auto& target = maps[static_cast<size_t>(light)];
    transition(command, target, true);
    VkClearValue clear{};
    clear.depthStencil = {1.0f, 0};
    const VkRenderingAttachmentInfo depth_attachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = target.view,
        .imageLayout = attachment_layout,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = clear,
    };
    const VkRenderingInfo rendering{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, map_extent},
        .layerCount = 1,
        .pDepthAttachment = &depth_attachment,
    };
    vkCmdBeginRendering(command, &rendering);
    if (!draws.empty()) {
        const VkViewport viewport{0, 0, float(map_extent.width), float(map_extent.height), 0, 1};
        const VkRect2D scissor{{0, 0}, map_extent};
        vkCmdSetViewport(command, 0, 1, &viewport);
        vkCmdSetScissor(command, 0, 1, &scissor);
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        constexpr VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(command, 0, 1, &vertices, &offset);
        vkCmdBindIndexBuffer(command, indices, 0, VK_INDEX_TYPE_UINT32);
        vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                           sizeof(glm::mat4), glm::value_ptr(view_projection));
        for (const auto& draw : draws) {
            vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1,
                                    &model_set, 1, &draw.uniform_offset);
            vkCmdDrawIndexed(command, draw.index_count, 1, draw.first_index, 0, 0);
        }
    }
    vkCmdEndRendering(command);
    transition(command, target, false);
    target.initialized = true;
}

void shutdown() {
    vkDestroyPipeline(context.device, pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
    vkDestroySampler(context.device, compare_sampler, nullptr);
    for (const auto& target : maps) {
        vkDestroyImageView(context.device, target.view, nullptr);
        if (target.image) {
            vmaDestroyImage(context.allocator, target.image, target.memory);
        }
    }
}

} // namespace shadow_maps
