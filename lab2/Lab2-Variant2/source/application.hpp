#pragma once

#include <filesystem>

#include "graphics_internal.hpp"

namespace application {

bool initialize(const std::filesystem::path& shaderDir);
void shutdown();

void update(double time);
bool render(const graphics::internal::FrameData& fd);

} // namespace application
