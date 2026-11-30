#include "grid.h"

#include <algorithm>
#include <cmath>

namespace
{
void addLine(std::vector<float>& vertices, const glm::vec3& from,
             const glm::vec3& to, const glm::vec3& color)
{
    for (const glm::vec3& point : {from, to})
    {
        vertices.insert(vertices.end(),
                        {point.x, point.y, point.z,
                         color.r, color.g, color.b});
    }
}
}

std::vector<float> createGrid(int extent, float spacing,
                              bool showX, bool showY, bool showZ)
{
    extent = std::max(1, std::min(extent, 40));
    spacing = std::max(0.25f, std::min(spacing, static_cast<float>(extent)));
    const int divisions = std::max(1, std::min(
        40, static_cast<int>(std::ceil(extent / spacing))));
    const float step = static_cast<float>(extent) / divisions;
    std::vector<float> vertices;

    const glm::vec3 colors[] = {
        {0.32f, 0.62f, 1.0f},  // X
        {1.0f, 0.30f, 0.82f},  // Y
        {0.28f, 0.88f, 0.58f}  // Z
    };

    for (int i = -divisions; i <= divisions; ++i)
    {
        for (int j = -divisions; j <= divisions; ++j)
        {
            const float a = i * step;
            const float b = j * step;
            const bool major = (i % 5 == 0) && (j % 5 == 0);

            if (showX)
            {
                glm::vec3 color = colors[0] * (major ? 1.0f : 0.58f);
                if (i == 0 && j == 0) color = {0.55f, 0.78f, 1.0f};
                addLine(vertices, {-static_cast<float>(extent), a, b},
                        {static_cast<float>(extent), a, b}, color);
            }
            if (showY)
            {
                glm::vec3 color = colors[1] * (major ? 1.0f : 0.58f);
                if (i == 0 && j == 0) color = {1.0f, 0.68f, 0.92f};
                addLine(vertices, {a, -static_cast<float>(extent), b},
                        {a, static_cast<float>(extent), b}, color);
            }
            if (showZ)
            {
                glm::vec3 color = colors[2] * (major ? 1.0f : 0.58f);
                if (i == 0 && j == 0) color = {0.55f, 1.0f, 0.75f};
                addLine(vertices, {a, b, -static_cast<float>(extent)},
                        {a, b, static_cast<float>(extent)}, color);
            }
        }
    }
    return vertices;
}
