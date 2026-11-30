#include "depth.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

float scaledDepthFromProximity(std::uint8_t proximity,
                               const RelativeDepthOptions& options)
{
    const float minimum = std::max(0.01f, options.minimumScale);
    const float maximum = std::max(minimum + 0.01f, options.maximumScale);
    float amount = static_cast<float>(proximity) / 255.0f;
    if (options.invertProximity)
        amount = 1.0f - amount;
    return maximum - amount * (maximum - minimum);
}

std::vector<float> backProjectRelativeDepth(
    int width, int height,
    const std::uint8_t* bgr,
    const std::uint8_t* proximity,
    const RelativeDepthOptions& options,
    int pixelStride)
{
    if (width <= 0 || height <= 0 || !bgr || !proximity || pixelStride < 1)
        throw std::invalid_argument("Invalid image/depth buffers for back-projection");

    const float focal = options.focalLength > 1.0f
        ? options.focalLength : static_cast<float>(width) * 0.9f;
    const float centerX = width * 0.5f;
    const float centerY = height * 0.5f;
    const int columns = (width + pixelStride - 1) / pixelStride;
    const int rows = (height + pixelStride - 1) / pixelStride;
    std::vector<float> vertices;
    vertices.reserve(static_cast<size_t>(columns) * rows * 6);

    for (int v = 0; v < height; v += pixelStride)
    {
        for (int u = 0; u < width; u += pixelStride)
        {
            const size_t pixel = static_cast<size_t>(v) * width + u;
            const float depth = scaledDepthFromProximity(
                proximity[pixel], options);
            const size_t color = pixel * 3;
            vertices.insert(vertices.end(), {
                (u - centerX) * depth / focal,
                -(v - centerY) * depth / focal,
                -depth,
                bgr[color + 2] / 255.0f,
                bgr[color + 1] / 255.0f,
                bgr[color] / 255.0f
            });
        }
    }
    return vertices;
}
