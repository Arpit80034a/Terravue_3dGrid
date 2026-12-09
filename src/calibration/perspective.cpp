#include "perspective.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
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

void computeRotationErrors(const glm::mat3& R, float& frobError, float& detError)
{
    const glm::mat3 diff = glm::transpose(R) * R - glm::mat3(1.0f);
    double sumSq = 0.0;
    for (int col = 0; col < 3; ++col)
        for (int row = 0; row < 3; ++row)
            sumSq += static_cast<double>(diff[col][row]) * diff[col][row];
    frobError = static_cast<float>(std::sqrt(sumSq));
    detError = std::abs(glm::determinant(R) - 1.0f);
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
    // Symmetric polar refinement (2 Newton-Schulz steps) to project closely onto SO(3)
    for (int iter = 0; iter < 3; ++iter)
        rotation = 0.5f * (rotation + glm::transpose(glm::inverse(rotation)));
    return glm::determinant(rotation) > 0.99f;
}

void syncIntrinsicsFields(Calibration& cal, float fx, float fy,
                          float cx, float cy, float skew = 0.0f)
{
    cal.K.fx = fx;
    cal.K.fy = fy;
    cal.K.cx = cx;
    cal.K.cy = cy;
    cal.K.skew = skew;
    cal.f = 0.5f * (fx + fy);
    cal.c = {cx, cy};
    cal.hasValidIntrinsics = fx > 1.0f && fy > 1.0f &&
                             std::isfinite(fx) && std::isfinite(fy) &&
                             std::isfinite(cx) && std::isfinite(cy);
}

bool extractJsonNumber(const std::string& text, const std::string& key, double& out)
{
    const std::string pattern = "\"" + key + "\"";
    const size_t pos = text.find(pattern);
    if (pos == std::string::npos)
        return false;
    const size_t colon = text.find(':', pos + pattern.size());
    if (colon == std::string::npos)
        return false;
    const char* start = text.c_str() + colon + 1;
    char* end = nullptr;
    const double val = std::strtod(start, &end);
    if (end == start || !std::isfinite(val))
        return false;
    out = val;
    return true;
}

bool extractJsonString(const std::string& text, const std::string& key, std::string& out)
{
    const std::string pattern = "\"" + key + "\"";
    const size_t pos = text.find(pattern);
    if (pos == std::string::npos)
        return false;
    const size_t colon = text.find(':', pos + pattern.size());
    if (colon == std::string::npos)
        return false;
    const size_t q1 = text.find('"', colon + 1);
    if (q1 == std::string::npos)
        return false;
    const size_t q2 = text.find('"', q1 + 1);
    if (q2 == std::string::npos)
        return false;
    out = text.substr(q1 + 1, q2 - q1 - 1);
    return true;
}
} // namespace

std::string calibrationSourceName(CalibrationSource source)
{
    switch (source)
    {
    case CalibrationSource::DefaultApprox: return "default_approx";
    case CalibrationSource::IndependentCheckerboard: return "checkerboard";
    case CalibrationSource::VanishingPoint: return "vp";
    case CalibrationSource::VanishingPointWithPrior: return "vp_with_prior";
    case CalibrationSource::ManualOverride: return "manual_override";
    }
    return "unknown";
}

glm::mat3 intrinsicMatrix(const Calibration& calibration)
{
    const float fx = calibration.K.fx > 1.0f ? calibration.K.fx : calibration.f;
    const float fy = calibration.K.fy > 1.0f ? calibration.K.fy : calibration.f;
    const float cx = calibration.hasValidIntrinsics ? calibration.K.cx : calibration.c.x;
    const float cy = calibration.hasValidIntrinsics ? calibration.K.cy : calibration.c.y;
    glm::mat3 K(1.0f);
    K[0][0] = fx;
    K[1][1] = fy;
    K[1][0] = calibration.K.skew;
    K[2][0] = cx;
    K[2][1] = cy;
    return K;
}

glm::mat3 inverseIntrinsicMatrix(const Calibration& calibration)
{
    const float fx = calibration.K.fx > 1.0f ? calibration.K.fx : calibration.f;
    const float fy = calibration.K.fy > 1.0f ? calibration.K.fy : calibration.f;
    const float cx = calibration.hasValidIntrinsics ? calibration.K.cx : calibration.c.x;
    const float cy = calibration.hasValidIntrinsics ? calibration.K.cy : calibration.c.y;
    if (!(fx > 1e-6f) || !(fy > 1e-6f))
        return glm::mat3(1.0f);
    const float s = calibration.K.skew;
    glm::mat3 inv(1.0f);
    inv[0][0] = 1.0f / fx;
    inv[1][0] = -s / (fx * fy);
    inv[1][1] = 1.0f / fy;
    inv[2][0] = (s * cy - fy * cx) / (fx * fy);
    inv[2][1] = -cy / fy;
    return inv;
}

glm::mat3 cvToOpenGLMatrix()
{
    glm::mat3 S(1.0f);
    S[1][1] = -1.0f;
    S[2][2] = -1.0f;
    return S;
}

glm::mat3 cvRotationMatrix(const Calibration& calibration)
{
    return cvToOpenGLMatrix() * calibration.R;
}

Calibration makeDefaultCalibration(int imageWidth, int imageHeight,
                                   const std::string& cameraId)
{
    Calibration cal;
    cal.imageWidth = imageWidth;
    cal.imageHeight = imageHeight;
    cal.cameraId = cameraId.empty() ? "default" : cameraId;
    cal.source = CalibrationSource::DefaultApprox;
    const float approxFocal = imageWidth > 0 ? static_cast<float>(imageWidth) * 0.9f : 576.0f;
    const float cx = imageWidth > 0 ? imageWidth * 0.5f : 320.0f;
    const float cy = imageHeight > 0 ? imageHeight * 0.5f : 240.0f;
    syncIntrinsicsFields(cal, approxFocal, approxFocal, cx, cy, 0.0f);
    cal.R = glm::mat3(1.0f);
    computeRotationErrors(cal.R, cal.rotationOrthoErrorFrob, cal.rotationDetError);
    cal.valid = false; // Approx default is not a geometric calibration
    cal.usedPrior = true;
    cal.hasValidRotation = false;
    cal.metricScaleValid = false;
    cal.focalUncertaintyPx = approxFocal * 0.25f;
    cal.principalUncertaintyPx = std::max(10.0f, imageWidth * 0.05f);
    cal.status = "Default approximate intrinsics (0.9 * width)";
    return cal;
}

Calibration makeCheckerboardCalibration(float fx, float fy, float cx, float cy,
                                        int imageWidth, int imageHeight,
                                        const std::string& cameraId,
                                        float reprojectionErrorPx)
{
    Calibration cal;
    cal.imageWidth = imageWidth;
    cal.imageHeight = imageHeight;
    cal.cameraId = cameraId.empty() ? "default" : cameraId;
    cal.source = CalibrationSource::IndependentCheckerboard;
    syncIntrinsicsFields(cal, fx, fy, cx, cy, 0.0f);
    cal.R = glm::mat3(1.0f);
    computeRotationErrors(cal.R, cal.rotationOrthoErrorFrob, cal.rotationDetError);
    cal.valid = cal.hasValidIntrinsics && imageWidth > 0 && imageHeight > 0;
    cal.usedPrior = false;
    cal.hasValidRotation = false;
    cal.metricScaleValid = false;
    cal.focalUncertaintyPx = std::max(0.5f, reprojectionErrorPx * 2.0f);
    cal.principalUncertaintyPx = std::max(0.5f, reprojectionErrorPx * 2.0f);
    cal.status = cal.valid
        ? "Independent checkerboard intrinsics"
        : "Invalid checkerboard intrinsics";
    return cal;
}

Calibration rescaleCalibration(const Calibration& calibration,
                               int newWidth, int newHeight,
                               int cropX, int cropY,
                               int cropWidth, int cropHeight)
{
    if (newWidth <= 0 || newHeight <= 0)
        return calibration;
    const int srcW = cropWidth > 0 ? cropWidth : calibration.imageWidth;
    const int srcH = cropHeight > 0 ? cropHeight : calibration.imageHeight;
    if (srcW <= 0 || srcH <= 0)
    {
        Calibration out = calibration;
        out.imageWidth = newWidth;
        out.imageHeight = newHeight;
        return out;
    }

    const float sx = static_cast<float>(newWidth) / static_cast<float>(srcW);
    const float sy = static_cast<float>(newHeight) / static_cast<float>(srcH);
    const float baseFx = calibration.K.fx > 1.0f ? calibration.K.fx : calibration.f;
    const float baseFy = calibration.K.fy > 1.0f ? calibration.K.fy : calibration.f;
    const float baseCx = calibration.hasValidIntrinsics ? calibration.K.cx : calibration.c.x;
    const float baseCy = calibration.hasValidIntrinsics ? calibration.K.cy : calibration.c.y;

    Calibration out = calibration;
    out.imageWidth = newWidth;
    out.imageHeight = newHeight;
    syncIntrinsicsFields(out,
                         baseFx * sx,
                         baseFy * sy,
                         (baseCx - static_cast<float>(cropX)) * sx,
                         (baseCy - static_cast<float>(cropY)) * sy,
                         calibration.K.skew * sx);
    out.focalUncertaintyPx *= 0.5f * (sx + sy);
    out.principalUncertaintyPx *= 0.5f * (sx + sy);
    return out;
}

bool canApplyCalibrationToCamera(const Calibration& calibration,
                                 const std::string& targetCameraId,
                                 int targetWidth, int targetHeight,
                                 std::string& reason)
{
    if (!calibration.hasValidIntrinsics)
    {
        reason = "Calibration does not contain valid intrinsics";
        return false;
    }
    const std::string srcId = calibration.cameraId.empty() ? "default" : calibration.cameraId;
    const std::string dstId = targetCameraId.empty() ? "default" : targetCameraId;
    if (srcId != dstId && srcId != "default" && dstId != "default")
    {
        reason = "Camera mismatch: calibration belongs to '" + srcId +
                 "' and cannot be applied to unrelated camera '" + dstId + "'";
        return false;
    }
    if (targetWidth <= 0 || targetHeight <= 0)
    {
        reason = "Target resolution is invalid";
        return false;
    }
    reason = "Compatible";
    return true;
}

glm::vec3 backProjectPixel(float u, float v, float depthZ,
                           const Calibration& calibration,
                           bool toOpenGL)
{
    const float fx = calibration.K.fx > 1.0f ? calibration.K.fx : calibration.f;
    const float fy = calibration.K.fy > 1.0f ? calibration.K.fy : calibration.f;
    const float cx = calibration.hasValidIntrinsics ? calibration.K.cx : calibration.c.x;
    const float cy = calibration.hasValidIntrinsics ? calibration.K.cy : calibration.c.y;
    const float safeFx = fx > 1e-6f ? fx : 1.0f;
    const float safeFy = fy > 1e-6f ? fy : 1.0f;
    const float yTerm = (v - cy) / safeFy;
    const float xTerm = ((u - cx) - calibration.K.skew * yTerm) / safeFx;
    const float Xc = xTerm * depthZ;
    const float Yc = yTerm * depthZ;
    const float Zc = depthZ;
    if (toOpenGL)
        return {Xc, -Yc, -Zc};
    return {Xc, Yc, Zc};
}

bool projectPointCV(const glm::vec3& pointCv, const Calibration& calibration,
                    glm::vec2& pixelOut)
{
    if (!(pointCv.z > 1e-6f) || !std::isfinite(pointCv.x) ||
        !std::isfinite(pointCv.y) || !std::isfinite(pointCv.z))
        return false;
    const float fx = calibration.K.fx > 1.0f ? calibration.K.fx : calibration.f;
    const float fy = calibration.K.fy > 1.0f ? calibration.K.fy : calibration.f;
    const float cx = calibration.hasValidIntrinsics ? calibration.K.cx : calibration.c.x;
    const float cy = calibration.hasValidIntrinsics ? calibration.K.cy : calibration.c.y;
    const float yn = pointCv.y / pointCv.z;
    const float xn = pointCv.x / pointCv.z;
    pixelOut.x = fx * xn + calibration.K.skew * yn + cx;
    pixelOut.y = fy * yn + cy;
    return std::isfinite(pixelOut.x) && std::isfinite(pixelOut.y);
}

Calibration calibrate(const std::array<glm::vec3, 3>& points,
                      int imageWidth, int imageHeight,
                      const CalibrationOptions& options)
{
    Calibration result;
    result.imageWidth = imageWidth;
    result.imageHeight = imageHeight;
    result.cameraId = options.cameraId.empty() ? "default" : options.cameraId;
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
    result.source = result.usedPrior
        ? CalibrationSource::VanishingPointWithPrior
        : CalibrationSource::VanishingPoint;
    syncIntrinsicsFields(result, result.f, result.f, result.c.x, result.c.y, 0.0f);

    glm::mat3 rotation(1.0f);
    float residual = 0.0f;
    if (!buildRotation(points, present, result.f, result.c,
                       rotation, residual))
    {
        result.orthogonalityResidualBeforeOrtho = residual;
        result.orthogonalityResidualDegrees =
            std::asin(std::min(1.0f, residual)) * 180.0f / 3.14159265358979323846f;
        result.status = residual > 0.35f
            ? "VP directions are not orthogonal under the current intrinsics"
            : "VP directions do not define a stable camera orientation";
        return result;
    }

    result.R = rotation;
    result.orthogonalityResidualBeforeOrtho = residual;
    result.orthogonalityResidualDegrees =
        std::asin(std::min(1.0f, residual)) * 180.0f / 3.14159265358979323846f;
    computeRotationErrors(result.R, result.rotationOrthoErrorFrob, result.rotationDetError);
    result.hasValidRotation = true;
    result.valid = true;
    result.metricScaleValid = false;
    result.rotationUncertaintyDeg = std::max(0.1f, result.orthogonalityResidualDegrees);
    result.focalUncertaintyPx = result.usedPrior ? result.f * 0.05f : result.f * 0.02f;
    result.principalUncertaintyPx = result.usedPrior ? 10.0f : 5.0f;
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
    const float fx = calibration.K.fx > 1.0f ? calibration.K.fx : calibration.f;
    const float fy = calibration.K.fy > 1.0f ? calibration.K.fy : calibration.f;
    const float cx = calibration.hasValidIntrinsics ? calibration.K.cx : calibration.c.x;
    const float cy = calibration.hasValidIntrinsics ? calibration.K.cy : calibration.c.y;
    glm::mat4 projection(0.0f);
    projection[0][0] = 2.0f * fx / width;
    projection[1][1] = 2.0f * fy / height;
    projection[2][0] = 1.0f - 2.0f * cx / width;
    projection[2][1] = 2.0f * cy / height - 1.0f;
    projection[2][2] = -(farPlane + nearPlane) / (farPlane - nearPlane);
    projection[2][3] = -1.0f;
    projection[3][2] = -2.0f * farPlane * nearPlane /
                       (farPlane - nearPlane);
    return projection;
}

bool saveCalibrationJson(const Calibration& calibration, const std::string& path)
{
    std::ofstream out(path);
    if (!out)
        return false;
    out << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"camera_id\": \"" << calibration.cameraId << "\",\n"
        << "  \"source\": \"" << calibrationSourceName(calibration.source) << "\",\n"
        << "  \"width\": " << calibration.imageWidth << ",\n"
        << "  \"height\": " << calibration.imageHeight << ",\n"
        << "  \"fx\": " << (calibration.K.fx > 1.0f ? calibration.K.fx : calibration.f) << ",\n"
        << "  \"fy\": " << (calibration.K.fy > 1.0f ? calibration.K.fy : calibration.f) << ",\n"
        << "  \"cx\": " << (calibration.hasValidIntrinsics ? calibration.K.cx : calibration.c.x) << ",\n"
        << "  \"cy\": " << (calibration.hasValidIntrinsics ? calibration.K.cy : calibration.c.y) << ",\n"
        << "  \"skew\": " << calibration.K.skew << ",\n"
        << "  \"valid\": " << (calibration.valid ? "true" : "false") << ",\n"
        << "  \"metric_scale_valid\": false\n"
        << "}\n";
    return static_cast<bool>(out);
}

bool loadCalibrationJson(const std::string& path, Calibration& calibrationOut,
                         std::string& errorOut)
{
    std::ifstream in(path);
    if (!in)
    {
        errorOut = "Cannot open calibration JSON: " + path;
        return false;
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();

    double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0, w = 0.0, h = 0.0;
    if (!extractJsonNumber(text, "fx", fx) ||
        !extractJsonNumber(text, "cx", cx) ||
        !extractJsonNumber(text, "cy", cy) ||
        !extractJsonNumber(text, "width", w) ||
        !extractJsonNumber(text, "height", h))
    {
        errorOut = "Missing required fields (fx, cx, cy, width, height) in " + path;
        return false;
    }
    if (!extractJsonNumber(text, "fy", fy))
        fy = fx;

    std::string cameraId = "default";
    extractJsonString(text, "camera_id", cameraId);
    std::string sourceStr = "checkerboard";
    extractJsonString(text, "source", sourceStr);

    Calibration cal = makeCheckerboardCalibration(
        static_cast<float>(fx), static_cast<float>(fy),
        static_cast<float>(cx), static_cast<float>(cy),
        static_cast<int>(std::round(w)), static_cast<int>(std::round(h)),
        cameraId);
    if (sourceStr == "vp")
        cal.source = CalibrationSource::VanishingPoint;
    else if (sourceStr == "vp_with_prior")
        cal.source = CalibrationSource::VanishingPointWithPrior;
    else if (sourceStr == "manual_override")
        cal.source = CalibrationSource::ManualOverride;
    else if (sourceStr == "default_approx")
    {
        cal.source = CalibrationSource::DefaultApprox;
        cal.valid = false;
    }
    calibrationOut = cal;
    return cal.hasValidIntrinsics;
}
