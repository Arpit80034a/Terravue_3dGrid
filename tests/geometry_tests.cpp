#include "calibration/perspective.h"
#include "geometry/depth.h"
#include "geometry/grid.h"

#include <cmath>
#include <cstdint>
#include <iostream>

namespace
{
int failures = 0;

void check(bool condition, const char* message)
{
    if (!condition)
    {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

glm::vec3 projectDirection(const glm::vec3& direction,
                           float focal, const glm::vec2& center)
{
    return {focal * direction.x + center.x * direction.z,
            focal * direction.y + center.y * direction.z,
            direction.z};
}

void recoversSyntheticCamera()
{
    constexpr float focal = 850.0f;
    const glm::vec2 center(640.0f, 360.0f);
    const glm::vec3 x(0.8f, 0.0f, 0.6f);
    const glm::vec3 y(0.36f, 0.8f, -0.48f);
    const glm::vec3 z = glm::normalize(glm::cross(x, y));
    const std::array<glm::vec3, 3> points{{
        projectDirection(x, focal, center),
        projectDirection(y, focal, center),
        projectDirection(z, focal, center)}};

    const Calibration calibration = calibrate(points, 1280, 720);
    check(calibration.valid, "three finite orthogonal VPs calibrate");
    check(std::abs(calibration.f - focal) < 0.1f,
          "synthetic focal length is recovered");
    check(glm::length(calibration.c - center) < 0.1f,
          "synthetic principal point is recovered");
    check(calibration.orthogonalityResidualDegrees < 0.01f,
          "synthetic directions have negligible angular residual");
    check(glm::determinant(calibration.R) > 0.999f,
          "camera orientation is right handed");
    for (int axis = 0; axis < 3; ++axis)
    {
        const glm::vec3 cameraDirection(
            calibration.R[axis].x, -calibration.R[axis].y,
            -calibration.R[axis].z);
        const glm::vec3 projected(
            calibration.f * cameraDirection.x +
                calibration.c.x * cameraDirection.z,
            calibration.f * cameraDirection.y +
                calibration.c.y * cameraDirection.z,
            cameraDirection.z);
        const float reprojectionError = glm::length(glm::cross(
            glm::normalize(projected), glm::normalize(points[axis])));
        check(reprojectionError < 1e-4f,
              "synthetic VP reprojection residual is negligible");
    }
}

void handlesNearInfiniteDirectionWithIntrinsicsPrior()
{
    const glm::vec2 center(640.0f, 360.0f);
    const glm::vec3 x(1.0f, 0.0f, 0.0f);
    const glm::vec3 y(0.0f, 0.8f, 0.6f);
    std::array<glm::vec3, 3> points{{
        {1.0f, 0.0f, 0.0f},
        projectDirection(y, 850.0f, center),
        glm::vec3(0.0f)}};
    CalibrationOptions options;
    options.focalLength = 850.0f;
    options.principalPoint = center;
    options.hasPrincipalPoint = true;

    const Calibration calibration = calibrate(points, 1280, 720, options);
    check(calibration.valid, "infinite VP and two known intrinsics calibrate");
    check(std::abs(glm::dot(glm::vec3(calibration.R[0]),
                            glm::vec3(calibration.R[1]))) < 1e-4f,
          "near-infinite camera axes remain orthogonal");
    check(calibration.usedPrior, "underconstrained case reports its priors");
}

void handlesNearZenithView()
{
    const glm::vec2 center(640.0f, 360.0f);
    const glm::vec3 x(std::sqrt(1.0f - 1e-4f), 0.0f, 0.01f);
    const glm::vec3 y(0.0f, 1.0f, 0.0f);
    const glm::vec3 z = glm::normalize(glm::cross(x, y));
    const std::array<glm::vec3, 3> points{{
        projectDirection(x, 850.0f, center),
        {0.0f, 1.0f, 0.0f},
        projectDirection(z, 850.0f, center)}};
    CalibrationOptions options;
    options.focalLength = 850.0f;
    options.principalPoint = center;
    options.hasPrincipalPoint = true;

    const Calibration calibration = calibrate(points, 1280, 720, options);
    check(calibration.valid, "near-zenith directions calibrate with known intrinsics");
    check(calibration.orthogonalityResidualDegrees < 0.01f,
          "near-zenith orientation stays orthogonal");
}

void rejectsDegenerateAndUnderconstrainedInputs()
{
    const std::array<glm::vec3, 3> collinear{{
        {100.0f, 100.0f, 1.0f},
        {200.0f, 200.0f, 1.0f},
        {300.0f, 300.0f, 1.0f}}};
    check(!calibrate(collinear, 1280, 720).valid,
          "collinear VP triangle is rejected");

    const std::array<glm::vec3, 3> partial{{
        {100.0f, 100.0f, 1.0f}, glm::vec3(0.0f), glm::vec3(0.0f)}};
    check(!calibrate(partial, 1280, 720).valid,
          "one direction without intrinsics is underconstrained");
}

void estimatesFiniteAndInfiniteVanishingPoints()
{
    const std::vector<std::array<glm::vec2, 2>> converging{{
        {{{0.0f, 20.0f}, {120.0f, 80.0f}}},
        {{{10.0f, 100.0f}, {120.0f, 80.0f}}},
        {{{20.0f, 30.0f}, {120.0f, 80.0f}}}}};
    const glm::vec3 finiteVp = estimateVanishingPoint(converging);
    check(std::abs(finiteVp.x - 120.0f) < 0.01f &&
          std::abs(finiteVp.y - 80.0f) < 0.01f &&
          std::abs(finiteVp.z - 1.0f) < 1e-6f,
          "line intersections recover a finite VP");

    const std::vector<std::array<glm::vec2, 2>> parallel{{
        {{{0.0f, 10.0f}, {100.0f, 10.0f}}},
        {{{0.0f, 30.0f}, {100.0f, 30.0f}}}}};
    const glm::vec3 infiniteVp = estimateVanishingPoint(parallel);
    check(std::abs(infiniteVp.z) < 1e-6f &&
          std::abs(std::abs(infiniteVp.x) - 1.0f) < 1e-4f,
          "parallel segments preserve a VP at infinity");
}

void gridIsVolumetricAndBounded()
{
    const std::vector<float> grid = createGrid(2, 1.0f);
    check(grid.size() == 3u * 25u * 2u * 6u,
          "grid contains all three complete 3D line families");

    const std::vector<float> xOnly = createGrid(2, 1.0f, true, false, false);
    check(xOnly.size() == 25u * 2u * 6u,
          "individual axis families can be enabled independently");

    const std::vector<float> bounded = createGrid(1000, 0.01f);
    check(bounded.size() <= 3u * 81u * 81u * 2u * 6u,
          "grid density and extent have a hard upper bound");
}

void backProjectsRelativeDepthIntoScaled3dPoints()
{
    const std::uint8_t bgr[] = {
        10,20,30, 40,50,60,
        70,80,90, 100,110,120};
    const std::uint8_t proximity[] = {255,255,255,0};
    RelativeDepthOptions options;
    options.focalLength = 2.0f;
    options.minimumScale = 1.0f;
    options.maximumScale = 9.0f;

    const std::vector<float> points = backProjectRelativeDepth(
        2, 2, bgr, proximity, options, 1);
    check(points.size() == 24, "back-projection produces XYZ and RGB per pixel");
    check(std::abs(points[2] + 1.0f) < 1e-6f,
          "high proximity maps to the configured near scale");
    check(std::abs(points[18 + 2] + 9.0f) < 1e-6f,
          "low proximity maps to the configured far scale");
    check(std::abs(points[3] - 30.0f / 255.0f) < 1e-6f,
          "BGR camera pixels are exported as RGB point colors");
    options.invertProximity = true;
    check(std::abs(scaledDepthFromProximity(255, options) - 9.0f) < 1e-6f,
          "depth polarity can be inverted when model convention differs");
}
}

int main()
{
    recoversSyntheticCamera();
    handlesNearInfiniteDirectionWithIntrinsicsPrior();
    handlesNearZenithView();
    rejectsDegenerateAndUnderconstrainedInputs();
    estimatesFiniteAndInfiniteVanishingPoints();
    gridIsVolumetricAndBounded();
    backProjectsRelativeDepthIntoScaled3dPoints();
    if (failures != 0)
    {
        std::cerr << failures << " geometry test(s) failed.\n";
        return 1;
    }
    std::cout << "All TerraVue geometry tests passed.\n";
    return 0;
}
