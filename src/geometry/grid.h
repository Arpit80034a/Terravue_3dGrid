#pragma once

#include <glm/glm.hpp>
#include <vector>

std::vector<float> createGrid(int extent = 16, float spacing = 1.0f,
                              bool showX = true, bool showY = true,
                              bool showZ = true);
