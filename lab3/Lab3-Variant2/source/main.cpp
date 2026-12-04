#include <cstdint>
#include <cstdlib>

#include <iostream>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_vulkan.h>

#include "graphics_internal.hpp"
#include "application.hpp"

namespace {

constexpr int32_t default_window_width = 1280;
constexpr int32_t default_window_height = 720;

constexpr char default_window_title[] = "Vulkan Lab 3 - Texture Mapping - Variant 2";

GLFWwindow* glfw_window;

std::filesystem::path resourceDirectory(const char* executable) {
#ifdef _WIN32
	std::wstring path(32768, L'\0');
	const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
	if (length > 0 && length < path.size()) {
		path.resize(length);
		return std::filesystem::path(path).parent_path();
	}
#endif
	return std::filesystem::absolute(executable).parent_path();
}

} // namespace

int main(int argc, char** argv) {
	int status = EXIT_SUCCESS;
	const auto resource_dir = resourceDirectory(argc > 0 ? argv[0] : "VulkanLab3");

	if (!glfwInit()) {
		std::cerr << "Failed to initialize GLFW\n";
		return EXIT_FAILURE;
	}

	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

	glfw_window = glfwCreateWindow(default_window_width, default_window_height,
	                               default_window_title, nullptr, nullptr);
	if (glfw_window == nullptr) {
		status = EXIT_FAILURE;
		goto err_null_window;
	}

	glfwSetFramebufferSizeCallback(glfw_window, [](GLFWwindow*, int width, int height){
		if (width == 0 || height == 0) {
			return;
		}

		graphics::internal::resize(width, height);
	});

	if (ImGui::CreateContext() == nullptr) {
		std::cerr << "Failed to create ImGUI context\n";
		status = EXIT_FAILURE;
		goto err_imgui_init;
	}

	if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
		std::cerr << "Failed to initialize ImGUI GLFW backend for Vulkan renderer\n";
		status = EXIT_FAILURE;
		goto err_imgui_glfw_init;
	}

	if (!graphics::internal::initialize(glfw_window)) {
		std::cerr << "Failed to initialize graphics\n";
		status = EXIT_FAILURE;
		goto err_graphics_init;
	}

	if (!application::initialize(resource_dir)) {
		std::cerr << "Failed to initialize application\n";
		status = EXIT_FAILURE;
		goto shutdown_application;
	}

	while (!glfwWindowShouldClose(glfw_window)) {
		const double time = glfwGetTime();

		glfwPollEvents();
		if (glfwGetWindowAttrib(glfw_window, GLFW_ICONIFIED)) {
			glfwWaitEvents();
			continue;
		}

		// The frontend also writes mapped uniforms. Wait for the previous frame first.
		const auto fd = graphics::internal::prepare();
		if (!fd.command_buffer) {
			status = EXIT_FAILURE;
			break;
		}

		ImGui_ImplVulkan_NewFrame();
		ImGui_ImplGlfw_NewFrame();

		ImGui::NewFrame();
		application::update(time);
		ImGui::Render();

		application::render(fd);
		if (!graphics::internal::submitAndPresent()) {
			status = EXIT_FAILURE;
			break;
		}
	}

shutdown_application:
	application::shutdown();
	graphics::internal::shutdown();
err_graphics_init:
	ImGui_ImplGlfw_Shutdown();
err_imgui_glfw_init:
	ImGui::DestroyContext();
err_imgui_init:
	glfwDestroyWindow(glfw_window);
err_null_window:
	glfwTerminate();

	return status;
}
