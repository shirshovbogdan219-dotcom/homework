cmake_minimum_required(VERSION 3.24)
project(VulkanLab4 LANGUAGES C CXX)

include(FetchContent)
find_package(Vulkan 1.3 REQUIRED COMPONENTS glslc)

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(GLFW_LIBRARY_TYPE STATIC)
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

add_executable(VulkanLab4
    source/main.cpp source/graphics_internal.cpp source/application.cpp source/texture_resources.cpp source/shadow_maps.cpp
    third_party/lodepng/lodepng.cpp
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)
target_compile_features(VulkanLab4 PRIVATE cxx_std_20)
target_include_directories(VulkanLab4 PRIVATE ${imgui_SOURCE_DIR} third_party/lodepng)
target_link_libraries(VulkanLab4 PRIVATE glfw Vulkan::Vulkan vk-bootstrap::vk-bootstrap
    GPUOpen::VulkanMemoryAllocator glm::glm)
set_target_properties(VulkanLab4 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>")
if(MSVC)
    target_compile_options(VulkanLab4 PRIVATE /utf-8)
endif()

set(shader_output_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
foreach(shader IN ITEMS octahedron.vert octahedron.frag unlit.vert unlit.frag shadow.vert)
    set(output "${shader_output_dir}/${shader}.spv")
    add_custom_command(
        OUTPUT "${output}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${shader_output_dir}"
        COMMAND Vulkan::glslc --target-env=vulkan1.3 "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}" -o "${output}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/scene.glsl"
        VERBATIM
    )
    list(APPEND shader_outputs "${output}")
endforeach()

set(texture_output_dir "${CMAKE_CURRENT_BINARY_DIR}/assets/textures")
foreach(texture IN ITEMS Myasnikov.png lady_Gaga.png meowl.png specular.png emissive_map.png black1.png)
    set(input "${CMAKE_CURRENT_SOURCE_DIR}/assets/textures/${texture}")
    set(output "${texture_output_dir}/${texture}")
    add_custom_command(
        OUTPUT "${output}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${texture_output_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${input}" "${output}"
        DEPENDS "${input}"
        VERBATIM
    )
    list(APPEND texture_outputs "${output}")
endforeach()

add_custom_target(lab_resources DEPENDS ${shader_outputs} ${texture_outputs})
add_dependencies(VulkanLab4 lab_resources)
