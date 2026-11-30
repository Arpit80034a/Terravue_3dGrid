#pragma once

#include <cstdint>
#include <vector>

struct RelativeDepthOptions
{
    float focalLength = 0.0f;
    float minimumScale = 1.0f;
    float maximumScale = 10.0f;
    bool invertProximity = false;
};

float scaledDepthFromProximity(std::uint8_t proximity,
                               const RelativeDepthOptions& options);

std::vector<float> backProjectRelativeDepth(
    int width, int height,
    const std::uint8_t* bgr,
    const std::uint8_t* proximity,
    const RelativeDepthOptions& options,
    int pixelStride = 2);
