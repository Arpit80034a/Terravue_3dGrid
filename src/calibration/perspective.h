#pragma once

#include <array>
#include <glm/glm.hpp>
#include <string>
#include <vector>

struct CalibrationOptions
{
    float focalLength = 0.0f;
    glm::vec2 principalPoint{0.0f};
    bool hasPrincipalPoint = false;
};

struct Calibration
{
    float f = 0.0f;
    glm::vec2 c{0.0f};
    glm::mat3 R{1.0f};
    float orthogonalityResidualDegrees = 0.0f;
    bool valid = false;
    bool usedPrior = false;
    std::string status = "Not calibrated";
};

// Each VP is homogeneous (u, v, w); w=0 represents a direction at infinity.
Calibration calibrate(const std::array<glm::vec3, 3>& vanishingPoints,
                      int imageWidth, int imageHeight,
                      const CalibrationOptions& options = {});

glm::vec3 estimateVanishingPoint(
    const std::vector<std::array<glm::vec2, 2>>& lineSegments);

glm::mat4 calibratedProjection(const Calibration& calibration,
                               float imageWidth, float imageHeight);
