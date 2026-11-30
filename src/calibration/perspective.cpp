#include "perspective.h"

#include <algorithm>
#include <cmath>
#include <vector>
#include <glm/gtc/matrix_transform.hpp>

namespace
{
bool finite(const glm::vec3& value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z);
}

bool finitePoint(const glm::vec3& point, glm::vec2& result)
{
    if (!finite(point) || std::abs(point.z) < 1e-7f)
        return false;
    result = glm::vec2(point) / point.z;
    return std::isfinite(result.x) && std::isfinite(result.y);
}

bool solveIntrinsics(const std::array<glm::vec2, 3>& p,
                     glm::vec2& center, float& focal)
{
    const glm::vec2 m = p[1] - p[2];
    const glm::vec2 n = p[0] - p[2];
    const float determinant = m.x * n.y - m.y * n.x;
    if (std::abs(determinant) < 1e-5f)
        return false;

    const float b = glm::dot(p[0], m);
    const float d = glm::dot(p[1], n);
    center = {(b * n.y - m.y * d) / determinant,
              (m.x * d - b * n.x) / determinant};
    const float focalSquared = -glm::dot(p[0] - center, p[1] - center);
    if (!(focalSquared > 1.0f) || !std::isfinite(focalSquared))
        return false;
    focal = std::sqrt(focalSquared);
    return std::isfinite(focal);
}

bool buildRotation(const std::array<glm::vec3, 3>& points,
                   const std::array<bool, 3>& present,
                   float focal, const glm::vec2& center,
                   glm::mat3& rotation, float& residual)
{
    std::array<glm::vec3, 3> directions{};
    std::vector<int> axes;
    for (int i = 0; i < 3; ++i)
    {
        if (!present[i])
            continue;
        glm::vec3 point = points[i];
        if (point.z < 0.0f)
            point = -point;
        glm::vec3 ray((point.x - center.x * point.z) / focal,
                      -(point.y - center.y * point.z) / focal,
                      -point.z);
        const float length = glm::length(ray);
        if (!(length > 1e-7f) || !std::isfinite(length))
            return false;
        directions[i] = ray / length;
        axes.push_back(i);
    }

    if (axes.size() < 2)
        return false;

    residual = 0.0f;
    for (size_t i = 0; i < axes.size(); ++i)
        for (size_t j = i + 1; j < axes.size(); ++j)
            residual = std::max(residual, std::abs(glm::dot(
                directions[axes[i]], directions[axes[j]])));

    glm::vec3 x, y, z;
    if (present[0] && present[1])
    {
        x = directions[0];
        y = directions[1] - x * glm::dot(x, directions[1]);
        if (glm::length(y) < 1e-5f) return false;
        y = glm::normalize(y);
        z = glm::normalize(glm::cross(x, y));
        if (present[2] && glm::dot(z, directions[2]) < 0.0f)
        {
            y = -y;
            z = -z;
        }
    }
    else if (present[0] && present[2])
    {
        x = directions[0];
        z = directions[2] - x * glm::dot(x, directions[2]);
        if (glm::length(z) < 1e-5f) return false;
        z = glm::normalize(z);
        y = glm::normalize(glm::cross(z, x));
    }
    else
    {
        y = directions[1];
        z = directions[2] - y * glm::dot(y, directions[2]);
        if (glm::length(z) < 1e-5f) return false;
        z = glm::normalize(z);
        x = glm::normalize(glm::cross(y, z));
    }

    if (residual > 0.35f)
        return false;
    rotation = glm::mat3(x, y, z);
    return glm::determinant(rotation) > 0.99f;
}
}

Calibration calibrate(const std::array<glm::vec3, 3>& points,
                      int imageWidth, int imageHeight,
                      const CalibrationOptions& options)
{
    Calibration result;
    if (imageWidth <= 0 || imageHeight <= 0)
    {
        result.status = "Image dimensions are unavailable";
        return result;
    }

    std::array<glm::vec2, 3> finitePoints{};
    std::array<bool, 3> present{};
    int count = 0;
    bool allFinite = true;
    for (int i = 0; i < 3; ++i)
    {
        present[i] = finite(points[i]) && glm::length(points[i]) > 1e-7f;
        count += present[i] ? 1 : 0;
        allFinite = finitePoint(points[i], finitePoints[i]) && allFinite;
    }
    if (count < 2)
    {
        result.status = "At least two independent vanishing directions are required";
        return result;
    }

    const bool hasFocalPrior = options.focalLength > 1.0f &&
                               std::isfinite(options.focalLength);
    const bool hasCenterPrior = options.hasPrincipalPoint &&
                                std::isfinite(options.principalPoint.x) &&
                                std::isfinite(options.principalPoint.y);
    if (hasCenterPrior)
        result.c = options.principalPoint;
    else if (hasFocalPrior)
        result.c = {imageWidth * 0.5f, imageHeight * 0.5f};

    if (hasFocalPrior)
        result.f = options.focalLength;

    if (allFinite && count == 3 && !hasCenterPrior && !hasFocalPrior)
    {
        if (!solveIntrinsics(finitePoints, result.c, result.f))
        {
            result.status = "VP triangle is degenerate or implies invalid focal length";
            return result;
        }
    }
    else if (!hasFocalPrior && allFinite && count == 3)
    {
        float focalSquaredSum = 0.0f;
        int constraints = 0;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = i + 1; j < 3; ++j)
            {
                const glm::vec2 a = finitePoints[i] - result.c;
                const glm::vec2 b = finitePoints[j] - result.c;
                const float squared = -glm::dot(a, b);
                if (squared > 1.0f && std::isfinite(squared))
                {
                    focalSquaredSum += squared;
                    ++constraints;
                }
            }
        }
        if (constraints == 0)
        {
            result.status = "Principal-point prior does not yield a valid focal length";
            return result;
        }
        result.f = std::sqrt(focalSquaredSum / constraints);
    }
    else if (!hasFocalPrior)
    {
        result.status = "Underconstrained: provide --focal and, if needed, --principal";
        return result;
    }

    result.usedPrior = hasFocalPrior || hasCenterPrior ||
                       !allFinite || count < 3;
    glm::mat3 rotation(1.0f);
    float residual = 0.0f;
    if (!buildRotation(points, present, result.f, result.c,
                       rotation, residual))
    {
        result.orthogonalityResidualDegrees =
            std::asin(std::min(1.0f, residual)) * 180.0f / 3.14159265358979323846f;
        result.status = residual > 0.35f
            ? "VP directions are not orthogonal under the current intrinsics"
            : "VP directions do not define a stable camera orientation";
        return result;
    }

    result.R = rotation;
    result.orthogonalityResidualDegrees =
        std::asin(std::min(1.0f, residual)) * 180.0f / 3.14159265358979323846f;
    result.valid = true;
    result.status = result.usedPrior
        ? "Calibrated with supplied intrinsics / direction prior"
        : "Calibrated from three finite orthogonal vanishing points";
    return result;
}

glm::vec3 estimateVanishingPoint(
    const std::vector<std::array<glm::vec2, 2>>& segments)
{
    std::vector<glm::vec3> intersections;
    for (size_t i = 0; i < segments.size(); ++i)
    {
        const glm::vec3 a(segments[i][0], 1.0f);
        const glm::vec3 b(segments[i][1], 1.0f);
        const glm::vec3 lineA = glm::cross(a, b);
        for (size_t j = i + 1; j < segments.size(); ++j)
        {
            const glm::vec3 c(segments[j][0], 1.0f);
            const glm::vec3 d(segments[j][1], 1.0f);
            const glm::vec3 lineB = glm::cross(c, d);
            glm::vec3 point = glm::cross(lineA, lineB);
            const float length = glm::length(point);
            if (length < 1e-8f || !std::isfinite(length))
                continue;
            point /= length;
            if (point.z < 0.0f ||
                (std::abs(point.z) < 1e-7f && point.x < 0.0f))
                point = -point;
            intersections.push_back(point);
        }
    }
    if (intersections.empty())
        return glm::vec3(0.0f);

    glm::vec3 mean(0.0f);
    for (const glm::vec3& point : intersections)
        mean += point;
    const float length = glm::length(mean);
    if (length < 1e-7f)
        return glm::vec3(0.0f);
    mean /= length;
    if (std::abs(mean.z) < 1e-5f)
    {
        const glm::vec2 direction = glm::normalize(glm::vec2(mean));
        return {direction.x, direction.y, 0.0f};
    }
    return {mean.x / mean.z, mean.y / mean.z, 1.0f};
}

glm::mat4 calibratedProjection(const Calibration& calibration,
                               float width, float height)
{
    const float nearPlane = 0.05f;
    const float farPlane = 1000.0f;
    glm::mat4 projection(0.0f);
    projection[0][0] = 2.0f * calibration.f / width;
    projection[1][1] = 2.0f * calibration.f / height;
    projection[2][0] = 1.0f - 2.0f * calibration.c.x / width;
    projection[2][1] = 2.0f * calibration.c.y / height - 1.0f;
    projection[2][2] = -(farPlane + nearPlane) / (farPlane - nearPlane);
    projection[2][3] = -1.0f;
    projection[3][2] = -2.0f * farPlane * nearPlane /
                       (farPlane - nearPlane);
    return projection;
}
