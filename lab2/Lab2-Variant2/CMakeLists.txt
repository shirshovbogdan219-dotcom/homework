cmake_minimum_required(VERSION 3.24)
project(VulkanLab2 LANGUAGES C CXX)

include(FetchContent)
find_package(Vulkan 1.1 REQUIRED COMPONENTS glslc)

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(GLFW_BUILD_EXAMPLES OFF)
set(GLFW_BUILD_TESTS OFF)
set(GLFW_BUILD_DOCS OFF)
set(GLFW_INSTALL OFF)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 4.0 AND NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
    # GLM 1.0.1 declares a minimum policy version older than CMake 4 supports.
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

FetchContent_Declare(glfw GIT_REPOSITORY https://github.com/glfw/glfw.git GIT_TAG 3.5.1)
FetchContent_Declare(vk-bootstrap GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git GIT_TAG v1.4.321)
FetchContent_Declare(VulkanMemoryAllocator GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git GIT_TAG v3.4.0)
FetchContent_Declare(glm GIT_REPOSITORY https://github.com/g-truc/glm.git GIT_TAG 1.0.1)
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.92.9)
FetchContent_MakeAvailable(glfw vk-bootstrap VulkanMemoryAllocator glm imgui)

add_executable(VulkanLab2
    source/main.cpp source/graphics_internal.cpp source/application.cpp
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)
target_compile_features(VulkanLab2 PRIVATE cxx_std_20)
target_compile_definitions(VulkanLab2 PRIVATE GLM_FORCE_DEPTH_ZERO_TO_ONE)
target_include_directories(VulkanLab2 PRIVATE ${imgui_SOURCE_DIR})
target_link_libraries(VulkanLab2 PRIVATE glfw Vulkan::Vulkan vk-bootstrap::vk-bootstrap
    GPUOpen::VulkanMemoryAllocator glm::glm)
set_target_properties(VulkanLab2 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>")

set(shader_output_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
foreach(shader IN ITEMS octahedron.vert octahedron.frag marker.vert cone.vert unlit.frag)
    set(output "${shader_output_dir}/${shader}.spv")
    add_custom_command(
        OUTPUT "${output}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${shader_output_dir}"
        COMMAND Vulkan::glslc --target-env=vulkan1.1 "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}" -o "${output}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/scene.glsl"
        VERBATIM
    )
    list(APPEND shader_outputs "${output}")
endforeach()
add_custom_target(shaders DEPENDS ${shader_outputs})
add_dependencies(VulkanLab2 shaders)

