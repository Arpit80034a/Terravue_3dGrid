#include "calibration/perspective.h"
#include "geometry/depth.h"
#include "geometry/grid.h"
#include "geometry/reference_io.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <fstream>
#include <cstdio>
#include <vector>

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
    check(calibration.rotationOrthoErrorFrob < 1e-4f,
          "SO(3) orthogonality residual is negligible");
    check(!calibration.metricScaleValid,
          "VP calibration never claims metric scale");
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

void loadsMetricReferencesFromCsvAndJson()
{
    const char* tempDirectory = std::getenv("TEMP");
    const std::string directory =
        tempDirectory && *tempDirectory ? tempDirectory : ".";
    const std::string csvPath = directory + "\\terravue_metric_refs_test.csv";
    const std::string jsonPath = directory + "\\terravue_metric_refs_test.json";
    {
        std::ofstream csv(csvPath);
        csv << "u,v,measurement_m,weight,is_ground,role\n"
            << "12,34,2.5,1,false,fit\n"
            << "20,40,0,0.5,true,fit\n"
            << "30,40,1.5,1,false,test\n";
    }
    {
        std::ofstream json(jsonPath);
        json << R"([{"x":5,"y":9,"depth_meters":3.25},{"u":10,"v":15,"depth_m":0,"is_ground":true},{"u":20,"v":21,"measurement_m":2.0,"role":"test"}])";
    }
    const auto csvRefs = loadMetricReferences(csvPath);
    const auto jsonRefs = loadMetricReferences(jsonPath);
    check(csvRefs.size() == 2 && csvRefs[0].u == 12 &&
              std::abs(csvRefs[0].depthMeters - 2.5f) < 1e-6f &&
              csvRefs[1].isGround,
          "CSV physical and ground references load with their labels");
    check(jsonRefs.size() == 2 && jsonRefs[0].u == 5 &&
              std::abs(jsonRefs[0].depthMeters - 3.25f) < 1e-6f &&
              jsonRefs[1].isGround,
          "JSON physical and ground references load with their labels");
    std::remove(csvPath.c_str());
    std::remove(jsonPath.c_str());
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

void verifiesM1CalibrationModelsAndEdgeCases()
{
    // Exact inverse-depth recovery: 1/Z = 0.2 * r + 0.05
    std::vector<SparseReference> invRefs;
    const float zTrue[] = {1.5f, 2.5f, 4.0f, 8.0f};
    for (int i = 0; i < 4; ++i)
    {
        SparseReference ref;
        ref.rawValue = (1.0f / zTrue[i] - 0.05f) / 0.2f;
        ref.depthMeters = zTrue[i];
        ref.weight = 1.0f;
        invRefs.push_back(ref);
    }
    const DepthCalibrationFit invFit = fitInverseDepth(invRefs);
    check(invFit.valid, "M1 inverse-depth fit succeeds on valid inverse-depth data");
    check(std::abs(invFit.scale - 0.2) < 1e-5 && std::abs(invFit.shift - 0.05) < 1e-5,
          "M1 inverse-depth recovers exact a and b parameters");
    check(invFit.rmseTrain < 1e-5, "M1 inverse-depth training RMSE is near zero");

    // Scale-only and affine on direct depth proxy
    std::vector<SparseReference> directRefs;
    for (int i = 0; i < 4; ++i)
    {
        SparseReference ref;
        ref.rawValue = (zTrue[i] - 0.5f) / 2.0f;
        ref.depthMeters = zTrue[i];
        directRefs.push_back(ref);
    }
    const DepthCalibrationFit affFit = fitAffine(directRefs, DepthPolarity::DirectDepth);
    check(affFit.valid && std::abs(affFit.scale - 2.0) < 1e-5 &&
          std::abs(affFit.shift - 0.5) < 1e-5,
          "M1 affine fit recovers exact direct-depth scale and shift");

    // Failure / edge cases
    check(!fitInverseDepth({}).valid, "M1 rejects empty reference set");
    std::vector<SparseReference> constRefs(3, SparseReference{0, 0, 1.5f, 2.0f, 1.0f, false});
    constRefs[1].depthMeters = 3.0f;
    check(!fitInverseDepth(constRefs).valid, "M1 rejects rank-deficient constant predictions");
    std::vector<SparseReference> badRefs = invRefs;
    badRefs[0].depthMeters = -2.0f;
    badRefs[1].rawValue = std::numeric_limits<float>::quiet_NaN();
    const DepthCalibrationFit filteredFit = fitInverseDepth(badRefs);
    check(filteredFit.valid && filteredFit.physicalRefCount == 2,
          "M1 ignores nonfinite/negative reference depths when >=2 valid remain");
    DepthCalibrationFit badDenom = invFit;
    float outZ = 0.0f;
    check(!evaluateDepthAtPixel(-1.0f, badDenom, outZ),
          "M1 masks non-positive reciprocal denominator");
}

void verifiesM2SharedCalibrationRescaleAndGuards()
{
    const Calibration cb = makeCheckerboardCalibration(
        900.0f, 905.0f, 650.0f, 355.0f, 1280, 720, "webcam:logitech", 0.2f);
    check(cb.valid && cb.source == CalibrationSource::IndependentCheckerboard,
          "M2 checkerboard calibration sets source and validity");

    const Calibration rescaled = rescaleCalibration(cb, 640, 480, 160, 0, 960, 720);
    // Expected: cx' = (650 - 160) * (640/960) = 326.6667, fx' = 900 * (640/960) = 600
    check(std::abs(rescaled.K.fx - 600.0f) < 0.05f &&
          std::abs(rescaled.K.cx - 326.6667f) < 0.1f,
          "M2 rescaleCalibration accurately transforms K under crop + resize");

    std::string reason;
    check(!canApplyCalibrationToCamera(cb, "webcam:other", 1280, 720, reason),
          "M2 prohibits applying calibration from an unrelated camera ID");
    check(canApplyCalibrationToCamera(cb, "webcam:logitech", 640, 480, reason),
          "M2 allows calibration on matching camera ID");

    // Verify backProjectCalibratedDepth uses chosen K (cx=650, fx=900), NOT 576px / width*0.5
    const std::uint8_t bgr[] = {10, 20, 30, 40, 50, 60};
    const float raw[] = {1.0f, 1.0f};
    DepthCalibrationFit unitFit;
    unitFit.model = MetricCalibrationModel::ScaleOnly;
    unitFit.polarity = DepthPolarity::DirectDepth;
    unitFit.scale = 3.0;
    unitFit.valid = true;
    unitFit.units = "m";
    const Calibration customK = makeCheckerboardCalibration(
        900.0f, 900.0f, 1.0f, 0.0f, 2, 1, "cam0");
    const std::vector<float> pts = backProjectCalibratedDepth(
        2, 1, bgr, raw, nullptr, customK, unitFit, {}, 1);
    check(pts.size() == 12, "M2 calibrated back-projection outputs expected vertices");
    // Pixel (0,0) with cx=1, fx=900, Z=3 -> X = (0-1)*3/900 = -1/300, Y_gl = 0, Z_gl = -3
    check(std::abs(pts[0] + (1.0f / 300.0f)) < 1e-5f &&
          std::abs(pts[2] + 3.0f) < 1e-5f,
          "M2 back-projection uses chosen K rather than hardcoded 576px/center");

    // Roundtrip projection <-> backprojection
    const glm::vec3 pCv = backProjectPixel(123.5f, 210.25f, 4.5f, cb, false);
    glm::vec2 uvOut{0.0f};
    check(projectPointCV(pCv, cb, uvOut) &&
          std::abs(uvOut.x - 123.5f) < 1e-3f &&
          std::abs(uvOut.y - 210.25f) < 1e-3f,
          "M2 CV projection/back-projection roundtrips accurately");
}

void verifiesM3NormalizationModesAndReset()
{
    DepthDisplayNormalizer norm;
    const float raw1[] = {0.1f, 0.5f, 1.0f, 2.0f};
    const float raw2[] = {0.2f, 1.0f, 2.0f, 4.0f};

    norm.configure(DepthNormalizationMode::FixedReference, 0.0f, 4.0f, 0.5f);
    const auto uFixed1 = norm.normalizeToUint8(raw1, 4);
    const auto uFixed2 = norm.normalizeToUint8(raw2, 4);
    // In fixed reference [0, 4], value 1.0 always maps to round(0.25 * 255) = 64
    check(uFixed1[2] == 64 && uFixed2[1] == 64,
          "M3 fixed-reference normalization preserves scale across different scenes");

    norm.configure(DepthNormalizationMode::Smoothed, 0.0f, 4.0f, 0.5f);
    const auto s1 = norm.smoothRawFrame(raw1, 4);
    const auto s2 = norm.smoothRawFrame(raw2, 4);
    check(std::abs(s2[3] - 3.0f) < 1e-4f,
          "M3 smoothed mode applies temporal EMA across frames");
    norm.reset();
    const auto sAfterReset = norm.smoothRawFrame(raw2, 4);
    check(std::abs(sAfterReset[3] - 4.0f) < 1e-4f,
          "M3 reset clears EMA state on scene/camera change");
}

void verifiesM4GroundPlaneAndRangeDistinction()
{
    const Calibration cal = makeCheckerboardCalibration(
        600.0f, 600.0f, 320.0f, 240.0f, 640, 480, "cam0");
    GroundPlaneConstraint plane;
    plane.normalCv = {0.0f, 1.0f, 0.0f};
    plane.d0 = -1.5f; // camera height 1.5m above floor Y_cv = 1.5
    plane.minRayDot = 0.05f;
    plane.valid = true;

    // Pixel at horizon (v = 240 -> ray.y = 0) must be rejected
    float zHorizon = 0.0f;
    check(!intersectGroundPlaneRay(320.0f, 240.0f, cal, plane, zHorizon),
          "M4 excludes near-horizon rays parallel to ground plane");

    // Pixel below horizon (v = 440 -> ray.y = 200/600 = 1/3) -> Z = 1.5 / (1/3) = 4.5m
    float zFloor = 0.0f;
    check(intersectGroundPlaneRay(320.0f, 440.0f, cal, plane, zFloor) &&
          std::abs(zFloor - 4.5f) < 1e-4f,
          "M4 recovers exact ground-plane intersection depth");

    // Ground-plane assisted inverse-depth recovery with 1 physical reference + ground pixels
    // True model: 1/Z = 0.3 * r + 0.1
    std::vector<SparseReference> phys{
        {320, 200, (1.0f / 2.0f - 0.1f) / 0.3f, 2.0f, 1.0f, false}
    };
    std::vector<SparseReference> groundCands;
    for (int v : {340, 390, 440})
    {
        float zG = 0.0f;
        intersectGroundPlaneRay(320.0f, static_cast<float>(v), cal, plane, zG);
        SparseReference g;
        g.u = 320;
        g.v = v;
        g.rawValue = (1.0f / zG - 0.1f) / 0.3f;
        g.weight = 1.0f;
        groundCands.push_back(g);
    }
    const DepthCalibrationFit gpFit = fitGroundPlaneAssisted(
        phys, groundCands, cal, plane,
        MetricCalibrationModel::GroundPlaneInverseDepth, 0.5f, 0.25f);
    check(gpFit.valid && gpFit.physicalRefCount == 1 && gpFit.groundRefCount == 3,
          "M4 ground-plane assisted fit combines physical ref and valid ground pixels");
    check(std::abs(gpFit.scale - 0.3) < 1e-4 && std::abs(gpFit.shift - 0.1) < 1e-4,
          "M4 ground-plane assisted fit recovers exact inverse-depth parameters from 1 phys ref");

    // Euclidean range vs optical-axis Z distinction
    const float range = euclideanRangeFromOpticalDepth(620.0f, 240.0f, 4.0f, cal);
    const float zBack = opticalDepthFromEuclideanRange(620.0f, 240.0f, range, cal);
    check(range > 4.4f && std::abs(zBack - 4.0f) < 1e-4f,
          "M4 distinguishes Euclidean range from optical-axis Z");
}
} // namespace

int main()
{
    recoversSyntheticCamera();
    handlesNearInfiniteDirectionWithIntrinsicsPrior();
    handlesNearZenithView();
    rejectsDegenerateAndUnderconstrainedInputs();
    estimatesFiniteAndInfiniteVanishingPoints();
    loadsMetricReferencesFromCsvAndJson();
    gridIsVolumetricAndBounded();
    backProjectsRelativeDepthIntoScaled3dPoints();
    verifiesM1CalibrationModelsAndEdgeCases();
    verifiesM2SharedCalibrationRescaleAndGuards();
    verifiesM3NormalizationModesAndReset();
    verifiesM4GroundPlaneAndRangeDistinction();
    if (failures != 0)
    {
        std::cerr << failures << " geometry test(s) failed.\n";
        return 1;
    }
    std::cout << "All TerraVue geometry tests passed.\n";
    return 0;
}
