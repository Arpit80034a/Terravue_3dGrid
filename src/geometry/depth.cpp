#include "depth.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace
{
bool solveConditioned2x2LeastSquares(const std::vector<double>& x,
                                    const std::vector<double>& y,
                                    const std::vector<double>& w,
                                    double& aOut, double& bOut,
                                    double& conditionOut,
                                    std::string& reasonOut)
{
    const size_t n = x.size();
    if (n < 2)
    {
        reasonOut = "At least two valid reference points are required for 2-parameter fit";
        return false;
    }

    double sumW = 0.0;
    double sumWX = 0.0;
    double sumWY = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        if (!(w[i] > 0.0) || !std::isfinite(x[i]) || !std::isfinite(y[i]) ||
            !std::isfinite(w[i]))
            continue;
        sumW += w[i];
        sumWX += w[i] * x[i];
        sumWY += w[i] * y[i];
    }
    if (!(sumW > 1e-12))
    {
        reasonOut = "Total reference weight is zero";
        return false;
    }

    const double meanX = sumWX / sumW;
    const double meanY = sumWY / sumW;
    double varX = 0.0;
    double covXY = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        if (!(w[i] > 0.0) || !std::isfinite(x[i]) || !std::isfinite(y[i]))
            continue;
        const double dx = x[i] - meanX;
        const double dy = y[i] - meanY;
        varX += w[i] * dx * dx;
        covXY += w[i] * dx * dy;
    }

    const double sigmaX = std::sqrt(varX / sumW);
    if (!(sigmaX > 1e-7) || !std::isfinite(sigmaX))
    {
        reasonOut = "Rank-deficient references: predictor variance is too small";
        return false;
    }

    // Centering reduces normal-matrix conditioning to max/min of diag(1, sigmaX^2)
    const double a = covXY / varX;
    const double b = meanY - a * meanX;
    if (!std::isfinite(a) || !std::isfinite(b))
    {
        reasonOut = "Non-finite least-squares parameters";
        return false;
    }

    const double cond = std::max(1.0, std::max(sigmaX, 1.0 / sigmaX));
    if (cond > 1e8)
    {
        reasonOut = "Ill-conditioned design matrix";
        return false;
    }
    aOut = a;
    bOut = b;
    conditionOut = cond;
    return true;
}

double computeWeightedRmse(const std::vector<SparseReference>& refs,
                           const DepthCalibrationFit& fit)
{
    double errSq = 0.0;
    double wSum = 0.0;
    for (const auto& ref : refs)
    {
        if (!(ref.weight > 0.0f) || !(ref.depthMeters > 0.0f) ||
            !std::isfinite(ref.depthMeters))
            continue;
        float pred = 0.0f;
        if (!evaluateDepthAtPixel(ref.rawValue, fit, pred))
            return 1e9;
        const double diff = static_cast<double>(pred) - ref.depthMeters;
        errSq += ref.weight * diff * diff;
        wSum += ref.weight;
    }
    return wSum > 0.0 ? std::sqrt(errSq / wSum) : 0.0;
}
} // namespace

std::string metricModelName(MetricCalibrationModel model)
{
    switch (model)
    {
    case MetricCalibrationModel::LegacyAU: return "legacy_au";
    case MetricCalibrationModel::ScaleOnly: return "scale_only";
    case MetricCalibrationModel::Affine: return "affine";
    case MetricCalibrationModel::InverseDepth: return "inverse_depth";
    case MetricCalibrationModel::GroundPlaneScale: return "ground_plane_scale";
    case MetricCalibrationModel::GroundPlaneInverseDepth: return "ground_plane_inverse_depth";
    }
    return "unknown";
}

std::string normalizationModeName(DepthNormalizationMode mode)
{
    switch (mode)
    {
    case DepthNormalizationMode::LegacyPercentile: return "legacy_percentile";
    case DepthNormalizationMode::Raw: return "raw";
    case DepthNormalizationMode::FixedReference: return "fixed_reference";
    case DepthNormalizationMode::Smoothed: return "smoothed";
    }
    return "unknown";
}

void DepthDisplayNormalizer::configure(DepthNormalizationMode mode, float fixedLow,
                                       float fixedHigh, float emaAlpha)
{
    if (mode != mode_ || std::abs(fixedLow - fixedLow_) > 1e-6f ||
        std::abs(fixedHigh - fixedHigh_) > 1e-6f)
        reset();
    mode_ = mode;
    fixedLow_ = fixedLow;
    fixedHigh_ = std::max(fixedLow + 1e-4f, fixedHigh);
    emaAlpha_ = std::max(0.01f, std::min(1.0f, emaAlpha));
}

void DepthDisplayNormalizer::reset()
{
    hasBounds_ = false;
    emaLow_ = 0.0f;
    emaHigh_ = 1.0f;
    emaFrame_.clear();
}

std::vector<float> DepthDisplayNormalizer::smoothRawFrame(const float* rawDepth,
                                                          std::size_t count)
{
    std::vector<float> out(count, 0.0f);
    if (!rawDepth || count == 0)
        return out;
    if (mode_ != DepthNormalizationMode::Smoothed)
    {
        std::copy(rawDepth, rawDepth + count, out.begin());
        return out;
    }
    if (emaFrame_.size() != count)
    {
        emaFrame_.assign(rawDepth, rawDepth + count);
        return emaFrame_;
    }
    for (std::size_t i = 0; i < count; ++i)
    {
        const float val = rawDepth[i];
        if (!std::isfinite(val))
            continue;
        if (!std::isfinite(emaFrame_[i]))
            emaFrame_[i] = val;
        else
            emaFrame_[i] = emaAlpha_ * val + (1.0f - emaAlpha_) * emaFrame_[i];
        out[i] = emaFrame_[i];
    }
    return out;
}

std::vector<std::uint8_t> DepthDisplayNormalizer::normalizeToUint8(
    const float* rawDepth, std::size_t count, bool invert,
    float* usedLow, float* usedHigh)
{
    std::vector<std::uint8_t> out(count, 127);
    if (!rawDepth || count == 0)
        return out;

    float low = fixedLow_;
    float high = fixedHigh_;

    if (mode_ == DepthNormalizationMode::LegacyPercentile ||
        mode_ == DepthNormalizationMode::Smoothed)
    {
        std::vector<float> finiteVals;
        finiteVals.reserve(count);
        for (std::size_t i = 0; i < count; ++i)
            if (std::isfinite(rawDepth[i]))
                finiteVals.push_back(rawDepth[i]);
        if (finiteVals.empty())
            return out;
        std::sort(finiteVals.begin(), finiteVals.end());
        const size_t idxLow = static_cast<size_t>(0.02 * (finiteVals.size() - 1));
        const size_t idxHigh = static_cast<size_t>(0.98 * (finiteVals.size() - 1));
        low = finiteVals[idxLow];
        high = finiteVals[idxHigh];
        if (mode_ == DepthNormalizationMode::Smoothed)
        {
            if (!hasBounds_)
            {
                emaLow_ = low;
                emaHigh_ = high;
                hasBounds_ = true;
            }
            else
            {
                emaLow_ = emaAlpha_ * low + (1.0f - emaAlpha_) * emaLow_;
                emaHigh_ = emaAlpha_ * high + (1.0f - emaAlpha_) * emaHigh_;
            }
            low = emaLow_;
            high = emaHigh_;
        }
    }
    else if (mode_ == DepthNormalizationMode::Raw)
    {
        float minV = std::numeric_limits<float>::infinity();
        float maxV = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < count; ++i)
        {
            if (std::isfinite(rawDepth[i]))
            {
                minV = std::min(minV, rawDepth[i]);
                maxV = std::max(maxV, rawDepth[i]);
            }
        }
        if (!std::isfinite(minV) || !std::isfinite(maxV))
            return out;
        low = minV;
        high = maxV;
    }

    if (usedLow) *usedLow = low;
    if (usedHigh) *usedHigh = high;
    if (high - low < 1e-6f)
        return out;

    const float invRange = 1.0f / (high - low);
    for (std::size_t i = 0; i < count; ++i)
    {
        if (!std::isfinite(rawDepth[i]))
        {
            out[i] = 127;
            continue;
        }
        float norm = std::max(0.0f, std::min(1.0f, (rawDepth[i] - low) * invRange));
        if (invert)
            norm = 1.0f - norm;
        out[i] = static_cast<std::uint8_t>(std::round(norm * 255.0f));
    }
    return out;
}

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

bool computeDepthProxy(float rawValue, DepthPolarity polarity, float& proxyOut,
                       float minValidRaw)
{
    if (!std::isfinite(rawValue) || rawValue <= minValidRaw)
        return false;
    if (polarity == DepthPolarity::InverseDepth)
        proxyOut = 1.0f / rawValue;
    else
        proxyOut = rawValue;
    return std::isfinite(proxyOut) && proxyOut > 0.0f;
}

DepthCalibrationFit fitScaleOnly(const std::vector<SparseReference>& refs,
                                 DepthPolarity polarity,
                                 float minValidRaw)
{
    DepthCalibrationFit fit;
    fit.model = MetricCalibrationModel::ScaleOnly;
    fit.polarity = polarity;
    fit.minRawValid = minValidRaw;
    fit.units = "m";

    double num = 0.0;
    double den = 0.0;
    size_t validCount = 0;
    for (const auto& ref : refs)
    {
        if (!(ref.weight > 0.0f) || !(ref.depthMeters > 0.0f) ||
            !std::isfinite(ref.depthMeters) || !std::isfinite(ref.weight))
            continue;
        float d = 0.0f;
        if (!computeDepthProxy(ref.rawValue, polarity, d, minValidRaw))
            continue;
        num += static_cast<double>(ref.weight) * d * ref.depthMeters;
        den += static_cast<double>(ref.weight) * d * d;
        ++validCount;
    }

    if (validCount == 0)
    {
        fit.failureReason = "No valid positive reference observations";
        return fit;
    }
    if (!(den > 1e-12) || !std::isfinite(den) || !std::isfinite(num))
    {
        fit.failureReason = "Zero or non-finite normal-equation denominator";
        return fit;
    }
    const double s = num / den;
    if (!(s > 0.0) || !std::isfinite(s))
    {
        fit.failureReason = "Estimated scale is non-positive or non-finite";
        return fit;
    }

    fit.scale = s;
    fit.shift = 0.0;
    fit.physicalRefCount = validCount;
    fit.valid = true;
    fit.rmseTrain = computeWeightedRmse(refs, fit);
    return fit;
}

DepthCalibrationFit fitAffine(const std::vector<SparseReference>& refs,
                              DepthPolarity polarity,
                              float minValidRaw)
{
    DepthCalibrationFit fit;
    fit.model = MetricCalibrationModel::Affine;
    fit.polarity = polarity;
    fit.minRawValid = minValidRaw;
    fit.units = "m";

    std::vector<double> dVals;
    std::vector<double> zVals;
    std::vector<double> wVals;
    for (const auto& ref : refs)
    {
        if (!(ref.weight > 0.0f) || !(ref.depthMeters > 0.0f) ||
            !std::isfinite(ref.depthMeters) || !std::isfinite(ref.weight))
            continue;
        float d = 0.0f;
        if (!computeDepthProxy(ref.rawValue, polarity, d, minValidRaw))
            continue;
        dVals.push_back(d);
        zVals.push_back(ref.depthMeters);
        wVals.push_back(ref.weight);
    }

    double a = 0.0, b = 0.0, cond = 1.0;
    if (!solveConditioned2x2LeastSquares(dVals, zVals, wVals, a, b, cond,
                                        fit.failureReason))
        return fit;

    if (!(a > 0.0))
    {
        fit.failureReason = "Affine slope must be positive on depth proxy";
        return fit;
    }
    for (double d : dVals)
    {
        if (a * d + b <= 0.0)
        {
            fit.failureReason = "Affine fit yields non-positive depth on reference set";
            return fit;
        }
    }

    fit.scale = a;
    fit.shift = b;
    fit.conditionNumber = cond;
    fit.physicalRefCount = dVals.size();
    fit.valid = true;
    fit.rmseTrain = computeWeightedRmse(refs, fit);
    return fit;
}

DepthCalibrationFit fitInverseDepth(const std::vector<SparseReference>& refs,
                                    float minDenominator)
{
    DepthCalibrationFit fit;
    fit.model = MetricCalibrationModel::InverseDepth;
    fit.polarity = DepthPolarity::InverseDepth;
    fit.minDenominator = minDenominator;
    fit.units = "m";

    std::vector<double> rVals;
    std::vector<double> invZVals;
    std::vector<double> wVals;
    for (const auto& ref : refs)
    {
        if (!(ref.weight > 0.0f) || !(ref.depthMeters > 1e-5f) ||
            !std::isfinite(ref.depthMeters) || !std::isfinite(ref.rawValue) ||
            !std::isfinite(ref.weight))
            continue;
        rVals.push_back(ref.rawValue);
        invZVals.push_back(1.0 / static_cast<double>(ref.depthMeters));
        wVals.push_back(ref.weight);
    }

    double a = 0.0, b = 0.0, cond = 1.0;
    if (!solveConditioned2x2LeastSquares(rVals, invZVals, wVals, a, b, cond,
                                        fit.failureReason))
        return fit;

    if (!(a > 0.0))
    {
        fit.failureReason = "Inverse-depth slope must be positive (larger disparity = closer)";
        return fit;
    }
    for (double r : rVals)
    {
        if (a * r + b <= minDenominator)
        {
            fit.failureReason = "Inverse-depth denominator is non-positive on reference set";
            return fit;
        }
    }

    fit.scale = a;
    fit.shift = b;
    fit.conditionNumber = cond;
    fit.physicalRefCount = rVals.size();
    fit.valid = true;
    fit.rmseTrain = computeWeightedRmse(refs, fit);
    return fit;
}

bool intersectGroundPlaneRay(float u, float v, const Calibration& calibration,
                             const GroundPlaneConstraint& plane,
                             float& depthZOut)
{
    if (!plane.valid || !calibration.hasValidIntrinsics)
        return false;
    const float nNorm = glm::length(plane.normalCv);
    if (!(nNorm > 1e-6f) || !std::isfinite(plane.d0))
        return false;
    const glm::vec3 n = plane.normalCv / nNorm;
    const float d0 = plane.d0 / nNorm;

    const glm::vec3 ray = backProjectPixel(u, v, 1.0f, calibration, false);
    const float rayLen = glm::length(ray);
    if (!(rayLen > 1e-7f) || !std::isfinite(rayLen))
        return false;

    const float denom = glm::dot(n, ray);
    const float cosAngle = denom / rayLen;
    if (std::abs(cosAngle) < plane.minRayDot)
        return false;

    const float z = -d0 / denom;
    if (!std::isfinite(z) || z <= 0.05f || z > plane.maxValidDepthMeters)
        return false;
    depthZOut = z;
    return true;
}

DepthCalibrationFit fitGroundPlaneAssisted(
    const std::vector<SparseReference>& physicalRefs,
    const std::vector<SparseReference>& groundPixelCandidates,
    const Calibration& calibration,
    const GroundPlaneConstraint& plane,
    MetricCalibrationModel targetModel,
    float planeWeight,
    float huberDelta)
{
    DepthCalibrationFit fail;
    fail.model = targetModel;
    fail.units = "m";

    std::vector<SparseReference> combined;
    size_t physCount = 0;
    for (const auto& r : physicalRefs)
    {
        if (r.weight > 0.0f && r.depthMeters > 0.0f &&
            std::isfinite(r.depthMeters) && std::isfinite(r.rawValue))
        {
            combined.push_back(r);
            ++physCount;
        }
    }

    size_t groundCount = 0;
    if (plane.valid && calibration.hasValidIntrinsics && planeWeight > 0.0f)
    {
        for (const auto& g : groundPixelCandidates)
        {
            float zGround = 0.0f;
            if (!intersectGroundPlaneRay(static_cast<float>(g.u),
                                         static_cast<float>(g.v),
                                         calibration, plane, zGround))
                continue;
            SparseReference pseudo = g;
            pseudo.depthMeters = zGround;
            pseudo.weight = std::max(0.0f, g.weight) * planeWeight;
            pseudo.isGround = true;
            if (pseudo.weight > 0.0f && std::isfinite(pseudo.rawValue))
            {
                combined.push_back(pseudo);
                ++groundCount;
            }
        }
    }

    if (combined.empty())
    {
        fail.failureReason = "No valid physical references or valid ground-plane intersections";
        return fail;
    }

    auto runFit = [&](const std::vector<SparseReference>& weighted) -> DepthCalibrationFit {
        if (targetModel == MetricCalibrationModel::GroundPlaneScale ||
            targetModel == MetricCalibrationModel::ScaleOnly)
        {
            auto f = fitScaleOnly(weighted, DepthPolarity::InverseDepth);
            f.model = MetricCalibrationModel::GroundPlaneScale;
            return f;
        }
        auto f = fitInverseDepth(weighted);
        f.model = MetricCalibrationModel::GroundPlaneInverseDepth;
        return f;
    };

    DepthCalibrationFit fit = runFit(combined);
    if (!fit.valid)
        return fit;

    // 4-step Huber IRLS to resist outliers in ground-mask / sparse references
    std::vector<SparseReference> irlsRefs = combined;
    for (int iter = 0; iter < 4; ++iter)
    {
        for (size_t i = 0; i < combined.size(); ++i)
        {
            float pred = 0.0f;
            if (!evaluateDepthAtPixel(combined[i].rawValue, fit, pred))
                continue;
            const float absErr = std::abs(pred - combined[i].depthMeters);
            const float robust = absErr <= huberDelta
                ? 1.0f
                : huberDelta / std::max(absErr, 1e-6f);
            irlsRefs[i].weight = combined[i].weight * robust;
        }
        DepthCalibrationFit updated = runFit(irlsRefs);
        if (!updated.valid)
            break;
        fit = updated;
    }

    fit.physicalRefCount = physCount;
    fit.groundRefCount = groundCount;
    return fit;
}

DepthCalibrationFit fitKnownObjectSize(float measuredLengthMeters,
                                       const glm::vec3& p1Cam,
                                       const glm::vec3& p2Cam,
                                       const DepthCalibrationFit& baseFit)
{
    DepthCalibrationFit out = baseFit;
    if (!(measuredLengthMeters > 0.0f) || !std::isfinite(measuredLengthMeters))
    {
        out.valid = false;
        out.failureReason = "Measured object length must be positive";
        return out;
    }
    const float relLen = glm::length(p1Cam - p2Cam);
    if (!(relLen > 1e-6f) || !std::isfinite(relLen))
    {
        out.valid = false;
        out.failureReason = "Degenerate endpoints for known object size";
        return out;
    }
    const double s = static_cast<double>(measuredLengthMeters) / relLen;
    if (baseFit.model == MetricCalibrationModel::InverseDepth ||
        baseFit.model == MetricCalibrationModel::GroundPlaneInverseDepth)
    {
        // Under similarity Z' = s * Z, 1/Z' = (a/s)*r + (b/s)
        out.scale = baseFit.scale / s;
        out.shift = baseFit.shift / s;
    }
    else
    {
        out.scale = baseFit.scale * s;
        out.shift = baseFit.shift * s;
    }
    out.units = "m";
    out.valid = true;
    return out;
}

float euclideanRangeFromOpticalDepth(float u, float v, float depthZ,
                                     const Calibration& calibration)
{
    const glm::vec3 p = backProjectPixel(u, v, depthZ, calibration, false);
    return glm::length(p);
}

float opticalDepthFromEuclideanRange(float u, float v, float range,
                                     const Calibration& calibration)
{
    const glm::vec3 ray = backProjectPixel(u, v, 1.0f, calibration, false);
    const float rayNorm = glm::length(ray);
    return rayNorm > 1e-6f ? range / rayNorm : range;
}

bool evaluateDepthAtPixel(float rawValue, const DepthCalibrationFit& fit,
                          float& depthOut,
                          const RelativeDepthOptions& legacyOptions)
{
    if (!std::isfinite(rawValue))
        return false;

    if (fit.model == MetricCalibrationModel::LegacyAU)
    {
        const float minimum = std::max(0.01f, legacyOptions.minimumScale);
        const float maximum = std::max(minimum + 0.01f, legacyOptions.maximumScale);
        float amount = std::max(0.0f, std::min(1.0f, rawValue / 255.0f));
        if (legacyOptions.invertProximity)
            amount = 1.0f - amount;
        depthOut = maximum - amount * (maximum - minimum);
        return std::isfinite(depthOut) && depthOut > 0.0f;
    }

    if (!fit.valid)
        return false;

    if (fit.model == MetricCalibrationModel::InverseDepth ||
        fit.model == MetricCalibrationModel::GroundPlaneInverseDepth)
    {
        const double denom = fit.scale * static_cast<double>(rawValue) + fit.shift;
        if (!(denom > fit.minDenominator) || !std::isfinite(denom))
            return false;
        const double z = 1.0 / denom;
        if (!std::isfinite(z) || z <= 0.0)
            return false;
        depthOut = static_cast<float>(std::min(z, fit.maxDepthClip));
        return true;
    }

    float proxy = 0.0f;
    if (!computeDepthProxy(rawValue, fit.polarity, proxy,
                           static_cast<float>(fit.minRawValid)))
        return false;
    const double z = fit.scale * static_cast<double>(proxy) + fit.shift;
    if (!std::isfinite(z) || z <= 0.0)
        return false;
    depthOut = static_cast<float>(std::min(z, fit.maxDepthClip));
    return true;
}

std::vector<float> backProjectCalibratedDepth(
    int width, int height,
    const std::uint8_t* bgr,
    const float* rawDepth,
    const std::uint8_t* proximityFallback,
    const Calibration& calibration,
    const DepthCalibrationFit& fit,
    const RelativeDepthOptions& legacyOptions,
    int pixelStride,
    std::size_t* invalidCountOut)
{
    if (width <= 0 || height <= 0 || !bgr || pixelStride < 1 ||
        (!rawDepth && !proximityFallback))
        throw std::invalid_argument("Invalid image/depth buffers for back-projection");

    Calibration activeCal = calibration;
    if (!activeCal.hasValidIntrinsics)
    {
        activeCal = makeDefaultCalibration(width, height, calibration.cameraId);
        if (legacyOptions.focalLength > 1.0f)
        {
            activeCal.K.fx = legacyOptions.focalLength;
            activeCal.K.fy = legacyOptions.focalLength;
            activeCal.f = legacyOptions.focalLength;
        }
    }

    const int columns = (width + pixelStride - 1) / pixelStride;
    const int rows = (height + pixelStride - 1) / pixelStride;
    std::vector<float> vertices;
    vertices.reserve(static_cast<size_t>(columns) * rows * 6);

    std::size_t invalidCount = 0;
    for (int v = 0; v < height; v += pixelStride)
    {
        for (int u = 0; u < width; u += pixelStride)
        {
            const size_t pixel = static_cast<size_t>(v) * width + u;
            float depth = 0.0f;
            bool ok = false;
            if (fit.model == MetricCalibrationModel::LegacyAU)
            {
                const float sample = proximityFallback
                    ? static_cast<float>(proximityFallback[pixel])
                    : rawDepth[pixel] * 255.0f;
                ok = evaluateDepthAtPixel(sample, fit, depth, legacyOptions);
            }
            else if (rawDepth)
            {
                ok = evaluateDepthAtPixel(rawDepth[pixel], fit, depth, legacyOptions);
            }
            else if (proximityFallback)
            {
                ok = evaluateDepthAtPixel(static_cast<float>(proximityFallback[pixel]) / 255.0f,
                                          fit, depth, legacyOptions);
            }

            if (!ok)
            {
                ++invalidCount;
                continue;
            }

            const glm::vec3 pGl = backProjectPixel(
                static_cast<float>(u), static_cast<float>(v),
                depth, activeCal, true);
            const size_t color = pixel * 3;
            vertices.insert(vertices.end(), {
                pGl.x, pGl.y, pGl.z,
                bgr[color + 2] / 255.0f,
                bgr[color + 1] / 255.0f,
                bgr[color] / 255.0f
            });
        }
    }
    if (invalidCountOut)
        *invalidCountOut = invalidCount;
    return vertices;
}

std::vector<float> backProjectRelativeDepth(
    int width, int height,
    const std::uint8_t* bgr,
    const std::uint8_t* proximity,
    const RelativeDepthOptions& options,
    int pixelStride)
{
    if (!proximity)
        throw std::invalid_argument("Invalid image/depth buffers for back-projection");
    Calibration cal = makeDefaultCalibration(width, height, "legacy");
    if (options.focalLength > 1.0f)
    {
        cal.K.fx = options.focalLength;
        cal.K.fy = options.focalLength;
        cal.f = options.focalLength;
    }
    DepthCalibrationFit legacyFit;
    legacyFit.model = MetricCalibrationModel::LegacyAU;
    return backProjectCalibratedDepth(width, height, bgr, nullptr, proximity,
                                      cal, legacyFit, options, pixelStride);
}
