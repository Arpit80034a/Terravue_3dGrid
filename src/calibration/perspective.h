#pragma once

#include <array>
#include <glm/glm.hpp>
#include <string>
#include <vector>

enum class CalibrationSource
{
    DefaultApprox,
    IndependentCheckerboard,
    VanishingPoint,
    VanishingPointWithPrior,
    ManualOverride
};

struct CameraIntrinsics
{
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    float skew = 0.0f;
};

struct CalibrationOptions
{
    float focalLength = 0.0f;
    glm::vec2 principalPoint{0.0f};
    bool hasPrincipalPoint = false;
    std::string cameraId = "default";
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

    // M2 shared calibration metadata & quality diagnostics
    CameraIntrinsics K{};
    CalibrationSource source = CalibrationSource::DefaultApprox;
    int imageWidth = 0;
    int imageHeight = 0;
    std::string cameraId = "default";
    float focalUncertaintyPx = 0.0f;
    float principalUncertaintyPx = 0.0f;
    float rotationUncertaintyDeg = 0.0f;
    float orthogonalityResidualBeforeOrtho = 0.0f;
    float rotationOrthoErrorFrob = 0.0f;
    float rotationDetError = 0.0f;
    bool hasValidIntrinsics = false;
    bool hasValidRotation = false;
    bool metricScaleValid = false; // VPs alone never resolve metric scale
};

std::string calibrationSourceName(CalibrationSource source);

glm::mat3 intrinsicMatrix(const Calibration& calibration);
glm::mat3 inverseIntrinsicMatrix(const Calibration& calibration);
glm::mat3 cvToOpenGLMatrix();
glm::mat3 cvRotationMatrix(const Calibration& calibration);

Calibration makeDefaultCalibration(int imageWidth, int imageHeight,
                                   const std::string& cameraId = "default");

Calibration makeCheckerboardCalibration(float fx, float fy, float cx, float cy,
                                        int imageWidth, int imageHeight,
                                        const std::string& cameraId,
                                        float reprojectionErrorPx = 0.0f);

Calibration rescaleCalibration(const Calibration& calibration,
                               int newWidth, int newHeight,
                               int cropX = 0, int cropY = 0,
                               int cropWidth = 0, int cropHeight = 0);

bool canApplyCalibrationToCamera(const Calibration& calibration,
                                 const std::string& targetCameraId,
                                 int targetWidth, int targetHeight,
                                 std::string& reason);

// Back-projection P = Z * K^-1 * [u, v, 1]^T; if toOpenGL=true applies diag(1,-1,-1).
glm::vec3 backProjectPixel(float u, float v, float depthZ,
                           const Calibration& calibration,
                           bool toOpenGL = true);

bool projectPointCV(const glm::vec3& pointCv, const Calibration& calibration,
                    glm::vec2& pixelOut);

// Each VP is homogeneous (u, v, w); w=0 represents a direction at infinity.
Calibration calibrate(const std::array<glm::vec3, 3>& vanishingPoints,
                      int imageWidth, int imageHeight,
                      const CalibrationOptions& options = {});

glm::vec3 estimateVanishingPoint(
    const std::vector<std::array<glm::vec2, 2>>& lineSegments);

glm::mat4 calibratedProjection(const Calibration& calibration,
                               float imageWidth, float imageHeight);

bool saveCalibrationJson(const Calibration& calibration, const std::string& path);
bool loadCalibrationJson(const std::string& path, Calibration& calibrationOut,
                         std::string& errorOut);
