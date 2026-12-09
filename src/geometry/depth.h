#pragma once

#include "calibration/perspective.h"

#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>
#include <string>
#include <vector>

enum class DepthPolarity
{
    InverseDepth, // Relative disparity-like output (larger = closer), e.g. DA-V2
    DirectDepth   // Direct depth-like output (larger = farther)
};

enum class DepthNormalizationMode
{
    LegacyPercentile, // Per-frame [P2, P98] percentile normalization (baseline)
    Raw,              // Unnormalized raw float32 values
    FixedReference,   // Fixed global [lowBound, highBound] normalization
    Smoothed          // EMA-smoothed bounds + optional temporal depth EMA
};

enum class MetricCalibrationModel
{
    LegacyAU,               // Non-metric 1..10 AU linear mapping from proximity
    ScaleOnly,              // Z = s * d on explicit depth proxy d
    Affine,                 // Z = a * d + b on explicit depth proxy d
    InverseDepth,           // 1/Z = a * r + b on raw relative prediction r
    GroundPlaneScale,       // Scale-only fit assisted by ground-plane intersections
    GroundPlaneInverseDepth // Inverse-depth fit assisted by ground-plane intersections
};

struct RelativeDepthOptions
{
    float focalLength = 0.0f;
    float minimumScale = 1.0f;
    float maximumScale = 10.0f;
    bool invertProximity = false;
};

struct SparseReference
{
    int u = 0;
    int v = 0;
    float rawValue = 0.0f;
    float depthMeters = 0.0f; // Optical-axis depth Z in metres
    float weight = 1.0f;
    bool isGround = false;
};

struct GroundPlaneConstraint
{
    // Plane in CV camera coordinates: n^T X + d0 = 0 (n unit normal).
    // Example: upright camera height h_c above floor Y_cv = h_c has n=(0,1,0), d0=-h_c.
    glm::vec3 normalCv{0.0f, 1.0f, 0.0f};
    float d0 = 0.0f;
    float minRayDot = 0.05f;
    float maxValidDepthMeters = 80.0f;
    bool valid = false;
};

struct DepthCalibrationFit
{
    MetricCalibrationModel model = MetricCalibrationModel::LegacyAU;
    DepthPolarity polarity = DepthPolarity::InverseDepth;
    double scale = 1.0;        // s or a
    double shift = 0.0;        // b
    double minRawValid = 1e-4; // Valid proxy lower bound for inverse-depth inputs
    double minDenominator = 1e-4;
    double maxDepthClip = 200.0;
    double rmseTrain = 0.0;
    double conditionNumber = 1.0;
    std::size_t physicalRefCount = 0;
    std::size_t groundRefCount = 0;
    bool valid = false;
    std::string units = "AU";
    std::string failureReason;
};

class DepthDisplayNormalizer
{
public:
    DepthDisplayNormalizer() = default;

    void configure(DepthNormalizationMode mode, float fixedLow = 0.0f,
                   float fixedHigh = 10.0f, float emaAlpha = 0.25f);
    void reset();

    std::vector<std::uint8_t> normalizeToUint8(
        const float* rawDepth, std::size_t count, bool invert = false,
        float* usedLow = nullptr, float* usedHigh = nullptr);

    std::vector<float> smoothRawFrame(const float* rawDepth, std::size_t count);

    DepthNormalizationMode mode() const { return mode_; }

private:
    DepthNormalizationMode mode_ = DepthNormalizationMode::LegacyPercentile;
    float fixedLow_ = 0.0f;
    float fixedHigh_ = 10.0f;
    float emaAlpha_ = 0.25f;
    bool hasBounds_ = false;
    float emaLow_ = 0.0f;
    float emaHigh_ = 1.0f;
    std::vector<float> emaFrame_;
};

std::string metricModelName(MetricCalibrationModel model);
std::string normalizationModeName(DepthNormalizationMode mode);

float scaledDepthFromProximity(std::uint8_t proximity,
                               const RelativeDepthOptions& options);

// Explicit depth-like proxy d from raw r:
// InverseDepth -> d = 1/r (requires finite r > minValidRaw)
// DirectDepth  -> d = r   (requires finite r > minValidRaw)
bool computeDepthProxy(float rawValue, DepthPolarity polarity, float& proxyOut,
                       float minValidRaw = 1e-4f);

// M1 & M4 weighted sparse-reference fitting
DepthCalibrationFit fitScaleOnly(const std::vector<SparseReference>& refs,
                                 DepthPolarity polarity = DepthPolarity::InverseDepth,
                                 float minValidRaw = 1e-4f);

DepthCalibrationFit fitAffine(const std::vector<SparseReference>& refs,
                              DepthPolarity polarity = DepthPolarity::InverseDepth,
                              float minValidRaw = 1e-4f);

DepthCalibrationFit fitInverseDepth(const std::vector<SparseReference>& refs,
                                    float minDenominator = 1e-4f);

// M4 ground-plane ray intersection: Z = -d0 / (n^T K^-1 [u, v, 1]^T)
bool intersectGroundPlaneRay(float u, float v, const Calibration& calibration,
                             const GroundPlaneConstraint& plane,
                             float& depthZOut);

DepthCalibrationFit fitGroundPlaneAssisted(
    const std::vector<SparseReference>& physicalRefs,
    const std::vector<SparseReference>& groundPixelCandidates,
    const Calibration& calibration,
    const GroundPlaneConstraint& plane,
    MetricCalibrationModel targetModel = MetricCalibrationModel::GroundPlaneInverseDepth,
    float planeWeight = 0.5f,
    float huberDelta = 0.25f);

DepthCalibrationFit fitKnownObjectSize(float measuredLengthMeters,
                                       const glm::vec3& p1Cam,
                                       const glm::vec3& p2Cam,
                                       const DepthCalibrationFit& baseFit);

float euclideanRangeFromOpticalDepth(float u, float v, float depthZ,
                                     const Calibration& calibration);

float opticalDepthFromEuclideanRange(float u, float v, float range,
                                     const Calibration& calibration);

bool evaluateDepthAtPixel(float rawValue, const DepthCalibrationFit& fit,
                          float& depthOut,
                          const RelativeDepthOptions& legacyOptions = {});

// Legacy back-projection preserved for backwards compatibility
std::vector<float> backProjectRelativeDepth(
    int width, int height,
    const std::uint8_t* bgr,
    const std::uint8_t* proximity,
    const RelativeDepthOptions& options,
    int pixelStride = 2);

// M1/M2/M4 calibrated back-projection using shared Calibration K and DepthCalibrationFit
std::vector<float> backProjectCalibratedDepth(
    int width, int height,
    const std::uint8_t* bgr,
    const float* rawDepth,
    const std::uint8_t* proximityFallback,
    const Calibration& calibration,
    const DepthCalibrationFit& fit,
    const RelativeDepthOptions& legacyOptions = {},
    int pixelStride = 2,
    std::size_t* invalidCountOut = nullptr);
