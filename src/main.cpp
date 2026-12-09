#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include "calibration/perspective.h"
#include "geometry/depth.h"
#include "geometry/grid.h"
#include "geometry/reference_io.h"
#include "graphics/camera.h"
#include "graphics/renderer.h"
#include "utils/image_loader.h"
#include "utils/live_feed.h"

#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
enum class ViewMode { Free, PhotoCalibration, CalibratedGrid, LiveReconstruction };

struct App
{
    GLFWwindow* window = nullptr;
    Renderer* renderer = nullptr;
    std::string windowTitle;
    Camera navigation;
    Camera liveNavigation;
    LiveFeed liveFeed;
    LiveFrame liveFrame;
    bool hasLiveFrame = false;
    bool invertLiveDepth = false;
    bool exportDepthCsv = false;
    bool logRepeatedFrames = false;
    bool liveCloudOn = true;
    bool metricModeEnabled = false;
    bool useDefaultIntrinsics = false;
    bool placingPhysicalReference = false;
    bool placingGroundReference = false;
    bool calibrationImageIsLive = false;
    bool draggingFocalSlider = false;
    bool draggingCalibrationFocalSlider = false;
    bool placingVanishingPoint = false;
    bool freeGridCamera = false;
    bool uiPointerCaptured = false;
    float liveFocalLength = 0.0f;
    float cameraHeightMeters = 0.0f;
    MetricCalibrationModel metricModel = MetricCalibrationModel::InverseDepth;
    std::uint64_t lastMetricFitInferenceId = 0;
    int calibrationSnapshotWidth = 0;
    int calibrationSnapshotHeight = 0;
    std::vector<float> calibrationSnapshotRawDepth;
    std::vector<SparseReference> physicalReferences;
    std::vector<SparseReference> groundReferences;
    std::string metricStatus = "Relative reconstruction (AU)";
    float calibratedGridDistance = 36.0f;
    std::string liveCameraId = "webcam:0";
    std::string photoCameraId = "photo:default";
    Calibration liveCalibration;
    DepthCalibrationFit liveDepthFit;
    GroundPlaneConstraint groundPlane;
    std::ofstream depthCsv;
    std::uint64_t csvRowsWritten = 0;
    std::string csvStatus = "Ready - terravue_scaled_depth.csv";
    ViewMode mode = ViewMode::Free;
    Calibration calibration;
    CalibrationOptions calibrationOptions;
    std::array<glm::vec3, 3> vanishingPoints{};
    std::array<bool, 3> hasVanishingPoint{};
    std::array<std::vector<std::array<glm::vec2, 2>>, 3> segments;
    int selectedAxis = 1;
    int draggingAxis = -1;
    bool drawingSegment = false;
    bool panningImage = false;
    glm::vec2 segmentStart{0.0f};
    glm::vec2 segmentEnd{0.0f};
    glm::vec2 imagePan{0.0f};
    glm::vec2 originAnchor{0.0f};
    double previousMouseX = 0.0;
    double previousMouseY = 0.0;
    float imageZoom = 1.0f;
    float photoOpacity = 0.75f;
    float worldScale = 1.0f;
    float freeFov = 55.0f;
    float gridSpacing = 1.0f;
    int gridExtent = 16;
    bool gridOn = true;
    std::array<bool, 3> gridFamilies{{true, true, true}};
    bool photoOverlay = false;
    int imageWidth = 0;
    int imageHeight = 0;
    unsigned imageTexture = 0;
};

struct CommandLine
{
    std::string imagePath;
    std::string calibJsonPath;
    std::string cameraId = "webcam:0";
    std::string liveHost = "127.0.0.1";
    unsigned short livePort = 55372;
    float cameraHeightMeters = 0.0f;
    std::string referencesPath;
    std::string metricModelName;
    bool logRepeatedFrames = false;
    bool loadImage = true;
    bool startLive = false;
    CalibrationOptions calibrationOptions;
    std::array<glm::vec3, 3> vanishingPoints{};
    std::array<bool, 3> hasVanishingPoint{};
};

struct Canvas
{
    float x = 0.0f;
    float top = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float scale = 1.0f;
};

struct UiBox
{
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
};

struct LiveLayout
{
    UiBox navLive;
    UiBox navCalibration;
    UiBox navGrid;
    UiBox csvButton;
    UiBox camera;
    UiBox depth;
    UiBox cloud;
    UiBox focalSlider;
    UiBox invertButton;
    UiBox cloudButton;
    UiBox resetButton;
    std::array<UiBox, 4> metrics;
};

struct EditorLayout
{
    UiBox canvas;
    UiBox sidebar;
    std::array<UiBox, 3> axisButtons;
    UiBox placeVpButton;
    UiBox estimateVpButton;
    UiBox clearVpButton;
    UiBox photoButton;
    UiBox focalSlider;
    UiBox cxMinus;
    UiBox cxPlus;
    UiBox cyMinus;
    UiBox cyPlus;
    UiBox gridToggle;
    std::array<UiBox, 3> gridFamilies;
    UiBox extentMinus;
    UiBox extentPlus;
    UiBox spacingMinus;
    UiBox spacingPlus;
    UiBox scaleMinus;
    UiBox scalePlus;
    UiBox gridCameraToggle;
    UiBox gridReset;
};

EditorLayout editorLayoutFor(int width, int height)
{
    EditorLayout layout;
    const float screenWidth = static_cast<float>(std::max(1, width));
    const float screenHeight = static_cast<float>(std::max(1, height));
    const float margin = 20.0f;
    const float sidebarWidth = std::min(
        340.0f, std::max(280.0f, screenWidth * 0.29f));
    const float gap = 14.0f;
    layout.canvas = {margin, 152.0f,
        screenWidth - margin * 2.0f - sidebarWidth - gap,
        std::max(240.0f, screenHeight - 222.0f)};
    layout.sidebar = {layout.canvas.x + layout.canvas.width + gap,
        layout.canvas.y, sidebarWidth, layout.canvas.height};

    const float sideX = layout.sidebar.x + 14.0f;
    const float sideWidth = layout.sidebar.width - 28.0f;
    const float buttonGap = 7.0f;
    const float axisWidth = (sideWidth - buttonGap * 2.0f) / 3.0f;
    for (int axis = 0; axis < 3; ++axis)
        layout.axisButtons[axis] = {
            sideX + axis * (axisWidth + buttonGap), 224.0f,
            axisWidth, 32.0f
        };
    layout.placeVpButton = {sideX, 276.0f, sideWidth, 34.0f};
    layout.estimateVpButton = {sideX, 318.0f,
        (sideWidth - buttonGap) * 0.62f, 34.0f};
    layout.clearVpButton = {
        sideX + (sideWidth - buttonGap) * 0.62f + buttonGap,
        318.0f, (sideWidth - buttonGap) * 0.38f, 34.0f
    };
    layout.photoButton = {sideX, 364.0f, sideWidth, 32.0f};
    layout.focalSlider = {sideX, 435.0f, sideWidth, 10.0f};
    const float halfWidth = (sideWidth - buttonGap) * 0.5f;
    layout.cxMinus = {sideX, 500.0f, halfWidth, 30.0f};
    layout.cxPlus = {sideX + halfWidth + buttonGap, 500.0f,
                     halfWidth, 30.0f};
    layout.cyMinus = {sideX, 538.0f, halfWidth, 30.0f};
    layout.cyPlus = {sideX + halfWidth + buttonGap, 538.0f,
                     halfWidth, 30.0f};

    layout.gridToggle = {sideX, 218.0f, sideWidth, 34.0f};
    for (int axis = 0; axis < 3; ++axis)
        layout.gridFamilies[axis] = {
            sideX + axis * (axisWidth + buttonGap), 270.0f,
            axisWidth, 32.0f
        };
    layout.extentMinus = {sideX, 337.0f, halfWidth, 32.0f};
    layout.extentPlus = {sideX + halfWidth + buttonGap, 337.0f,
                         halfWidth, 32.0f};
    layout.spacingMinus = {sideX, 400.0f, halfWidth, 32.0f};
    layout.spacingPlus = {sideX + halfWidth + buttonGap, 400.0f,
                          halfWidth, 32.0f};
    layout.scaleMinus = {sideX, 463.0f, halfWidth, 32.0f};
    layout.scalePlus = {sideX + halfWidth + buttonGap, 463.0f,
                       halfWidth, 32.0f};
    layout.gridCameraToggle = {sideX, 526.0f, sideWidth, 32.0f};
    layout.gridReset = {sideX, 568.0f, sideWidth, 32.0f};
    return layout;
}

MetricCalibrationModel parseMetricModel(const std::string& value)
{
    if (value == "scale") return MetricCalibrationModel::ScaleOnly;
    if (value == "affine") return MetricCalibrationModel::Affine;
    if (value == "inverse") return MetricCalibrationModel::InverseDepth;
    if (value == "ground-scale") return MetricCalibrationModel::GroundPlaneScale;
    if (value == "ground-inverse")
        return MetricCalibrationModel::GroundPlaneInverseDepth;
    throw std::invalid_argument(
        "--metric-model must be scale, affine, inverse, ground-scale, or ground-inverse");
}

LiveLayout liveLayoutFor(int width, int height)
{
    LiveLayout layout;
    const float screenWidth = static_cast<float>(std::max(1, width));
    const float screenHeight = static_cast<float>(std::max(1, height));
    const float margin = 20.0f;
    const float navY = 16.0f;
    const float navHeight = 36.0f;
    const float navStart = std::max(215.0f, screenWidth * 0.22f);
    layout.navLive = {navStart, navY, 92.0f, navHeight};
    layout.navCalibration = {navStart + 100.0f, navY, 142.0f, navHeight};
    layout.navGrid = {navStart + 250.0f, navY, 116.0f, navHeight};
    layout.csvButton = {screenWidth - 350.0f, navY + 2.0f,
                        135.0f, 32.0f};

    const float metricGap = 12.0f;
    const float metricY = 76.0f;
    const float metricHeight = 62.0f;
    const float metricWidth =
        (screenWidth - margin * 2.0f - metricGap * 3.0f) / 4.0f;
    for (std::size_t i = 0; i < layout.metrics.size(); ++i)
        layout.metrics[i] = {
            margin + i * (metricWidth + metricGap), metricY,
            metricWidth, metricHeight
        };

    const float contentTop = 152.0f;
    const float contentBottom = screenHeight - 70.0f;
    const float contentHeight = std::max(240.0f, contentBottom - contentTop);
    const float leftWidth = std::min(
        390.0f, std::max(260.0f, screenWidth * 0.31f));
    const float contentGap = 14.0f;
    const float panelHeight = (contentHeight - contentGap) * 0.5f;
    layout.camera = {margin, contentTop, leftWidth, panelHeight};
    layout.depth = {margin, contentTop + panelHeight + contentGap,
                    leftWidth, panelHeight};
    layout.cloud = {margin + leftWidth + contentGap, contentTop,
                    std::max(180.0f, screenWidth - margin * 2.0f -
                        leftWidth - contentGap), contentHeight};

    const float controlY = layout.cloud.y + layout.cloud.height - 46.0f;
    const float actionGap = 7.0f;
    const float rightInset = 12.0f;
    const float resetWidth = 72.0f;
    const float cloudWidth = 92.0f;
    const float invertWidth = 106.0f;
    const float actionWidth = resetWidth + cloudWidth +
        invertWidth + actionGap * 2.0f;
    const float actionX = layout.cloud.x + layout.cloud.width -
        rightInset - actionWidth;
    layout.invertButton = {actionX, controlY, invertWidth, 32.0f};
    layout.cloudButton = {actionX + invertWidth + actionGap, controlY,
                          cloudWidth, 32.0f};
    layout.resetButton = {actionX + invertWidth + actionGap +
                              cloudWidth + actionGap,
                          controlY, resetWidth, 32.0f};
    layout.focalSlider = {layout.cloud.x + rightInset, controlY + 17.0f,
        std::max(70.0f, actionX - layout.cloud.x - rightInset * 2.0f), 10.0f};
    return layout;
}

bool pointInBox(const UiBox& box, float x, float y)
{
    return x >= box.x && x <= box.x + box.width &&
           y >= box.y && y <= box.y + box.height;
}

float parseFloat(const char* text, const char* option)
{
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value))
        throw std::invalid_argument(std::string("Invalid number for ") + option);
    return value;
}

bool parseFiniteDouble(const std::string& text, double& value)
{
    std::istringstream input(text);
    input >> value;
    if (!input)
        return false;
    input >> std::ws;
    return input.eof() && std::isfinite(value);
}

bool isNumeric(const char* text)
{
    char* end = nullptr;
    std::strtof(text, &end);
    return end != text && *end == '\0';
}

MetricCalibrationModel parseMetricModel(const std::string& value);

CommandLine parseCommandLine(int argc, char** argv)
{
    CommandLine result;
    result.imagePath = "texture/input.jpg";
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--no-image")
        {
            result.loadImage = false;
        }
        else if (arg == "--live")
        {
            result.startLive = true;
        }
        else if (arg == "--focal" && i + 1 < argc)
        {
            result.calibrationOptions.focalLength =
                parseFloat(argv[++i], "--focal");
            if (result.calibrationOptions.focalLength <= 1.0f)
                throw std::invalid_argument("--focal must be greater than 1 pixel");
        }
        else if (arg == "--principal" && i + 2 < argc)
        {
            result.calibrationOptions.principalPoint = {
                parseFloat(argv[++i], "--principal"),
                parseFloat(argv[++i], "--principal")};
            result.calibrationOptions.hasPrincipalPoint = true;
        }
        else if ((arg == "--vp-x" || arg == "--vp-y" || arg == "--vp-z") &&
                 i + 2 < argc)
        {
            const int axis = arg.back() == 'x' ? 0 : (arg.back() == 'y' ? 1 : 2);
            const float x = parseFloat(argv[++i], arg.c_str());
            const float y = parseFloat(argv[++i], arg.c_str());
            float w = 1.0f;
            if (i + 1 < argc && isNumeric(argv[i + 1]))
                w = parseFloat(argv[++i], arg.c_str());
            result.vanishingPoints[axis] = {x, y, w};
            result.hasVanishingPoint[axis] = true;
        }
        else if (arg == "--image" && i + 1 < argc)
        {
            result.imagePath = argv[++i];
        }
        else if (arg == "--calib-json" && i + 1 < argc)
        {
            result.calibJsonPath = argv[++i];
        }
        else if (arg == "--camera-id" && i + 1 < argc)
        {
            result.cameraId = argv[++i];
        }
        else if (arg == "--host" && i + 1 < argc)
        {
            result.liveHost = argv[++i];
        }
        else if (arg == "--port" && i + 1 < argc)
        {
            result.livePort = static_cast<unsigned short>(std::strtoul(argv[++i], nullptr, 10));
        }
        else if (arg == "--camera-height" && i + 1 < argc)
        {
            result.cameraHeightMeters = parseFloat(argv[++i], "--camera-height");
            if (result.cameraHeightMeters <= 0.0f)
                throw std::invalid_argument("--camera-height must be positive metres");
        }
        else if (arg == "--metric-model" && i + 1 < argc)
        {
            result.metricModelName = argv[++i];
            parseMetricModel(result.metricModelName);
        }
        else if (arg == "--references" && i + 1 < argc)
        {
            result.referencesPath = argv[++i];
        }
        else if (arg == "--log-repeated-frames")
        {
            result.logRepeatedFrames = true;
        }
        else if (!arg.empty() && arg[0] != '-')
        {
            result.imagePath = arg;
        }
        else
        {
            throw std::invalid_argument("Unknown or incomplete option: " + arg);
        }
    }
    return result;
}

void glfwError(int code, const char* description)
{
    std::cerr << "GLFW error " << code << ": " << description << '\n';
}

UiBox imageAreaFor(const App& app, int framebufferWidth, int framebufferHeight)
{
    if (app.mode == ViewMode::PhotoCalibration ||
        app.mode == ViewMode::CalibratedGrid)
        return editorLayoutFor(framebufferWidth, framebufferHeight).canvas;
    return {0.0f, 0.0f, static_cast<float>(framebufferWidth),
            static_cast<float>(framebufferHeight)};
}

Canvas canvasFor(const App& app, int framebufferWidth, int framebufferHeight)
{
    Canvas canvas;
    const UiBox area = imageAreaFor(app, framebufferWidth, framebufferHeight);
    if (app.imageWidth <= 0 || app.imageHeight <= 0)
    {
        canvas.x = area.x;
        canvas.top = area.y;
        canvas.width = area.width;
        canvas.height = area.height;
        canvas.scale = 1.0f;
        return canvas;
    }
    const bool photoMode = app.mode == ViewMode::PhotoCalibration;
    const float zoom = photoMode ? app.imageZoom : 1.0f;
    const glm::vec2 pan = photoMode ? app.imagePan : glm::vec2(0.0f);
    canvas.scale = std::min(
        area.width / app.imageWidth,
        area.height / app.imageHeight) *
        0.88f * zoom;
    canvas.width = app.imageWidth * canvas.scale;
    canvas.height = app.imageHeight * canvas.scale;
    canvas.x = area.x + (area.width - canvas.width) * 0.5f + pan.x;
    canvas.top = area.y + (area.height - canvas.height) * 0.5f + pan.y;
    return canvas;
}

glm::vec2 imagePoint(const App& app, const Canvas& canvas,
                     double mouseX, double mouseY,
                     int windowWidth, int windowHeight,
                     int framebufferWidth, int framebufferHeight)
{
    const float screenX = static_cast<float>(mouseX * framebufferWidth /
                                              std::max(1, windowWidth));
    const float screenY = static_cast<float>(mouseY * framebufferHeight /
                                              std::max(1, windowHeight));
    return {(screenX - canvas.x) / canvas.scale,
            (screenY - canvas.top) / canvas.scale};
}

glm::vec2 screenPoint(const Canvas& canvas, const glm::vec2& image)
{
    return {canvas.x + image.x * canvas.scale,
            canvas.top + image.y * canvas.scale};
}

void recomputeCalibration(App& app)
{
    app.calibrationOptions.cameraId = app.photoCameraId;
    app.calibration = calibrate(app.vanishingPoints,
                                app.imageWidth, app.imageHeight,
                                app.calibrationOptions);
    if (app.calibration.valid)
    {
        std::string reason;
        if (canApplyCalibrationToCamera(app.calibration, app.liveCameraId,
                                        std::max(1, app.imageWidth),
                                        std::max(1, app.imageHeight), reason))
        {
            app.liveCalibration = app.calibration;
            app.liveFocalLength = app.liveCalibration.K.fx;
            app.lastMetricFitInferenceId = 0;
        }
        else
        {
            std::cout << "Live calibration guard: " << reason << '\n';
        }
    }
    if (app.imageWidth > 0 && app.imageHeight > 0)
    {
        std::cout << "Calibration: " << app.calibration.status;
        if (app.calibration.valid)
            std::cout << " | f=" << app.calibration.f
                      << " px | principal=(" << app.calibration.c.x << ", "
                      << app.calibration.c.y << ") | residual="
                      << app.calibration.orthogonalityResidualDegrees << " deg";
        std::cout << '\n';
    }
}

void estimateSelectedVanishingPoint(App& app)
{
    const auto& segments = app.segments[app.selectedAxis];
    if (segments.size() < 2)
    {
        std::cout << "Add at least two line segments for axis "
                  << "XYZ"[app.selectedAxis] << ".\n";
        return;
    }
    const glm::vec3 estimate = estimateVanishingPoint(segments);
    if (glm::length(estimate) < 1e-7f)
    {
        std::cout << "The selected segments do not define a stable vanishing point.\n";
        return;
    }
    app.vanishingPoints[app.selectedAxis] = estimate;
    app.hasVanishingPoint[app.selectedAxis] = true;
    recomputeCalibration(app);
}

void enterVanishingPointNumerically(App& app)
{
    std::cout << "Enter image-space x y [w] for VP " << "XYZ"[app.selectedAxis]
              << " (w=0 means infinity): " << std::flush;
    std::string line;
    if (!std::getline(std::cin, line))
    {
        std::cerr << "Numeric VP input is unavailable on stdin.\n";
        return;
    }
    std::istringstream input(line);
    glm::vec3 point;
    point.z = 1.0f;
    std::string trailing;
    if (!(input >> point.x >> point.y))
    {
        std::cerr << "Expected two or three numeric coordinates.\n";
        return;
    }
    if (!(input >> point.z))
        point.z = 1.0f;
    if ((input >> trailing) || !std::isfinite(point.x) ||
        !std::isfinite(point.y) || !std::isfinite(point.z) ||
        glm::length(point) < 1e-7f)
    {
        std::cerr << "Invalid homogeneous vanishing-point coordinates.\n";
        return;
    }
    app.vanishingPoints[app.selectedAxis] = point;
    app.hasVanishingPoint[app.selectedAxis] = true;
    app.segments[app.selectedAxis].clear();
    recomputeCalibration(app);
}

void rebuildGrid(App& app, Renderer& renderer)
{
    renderer.setGrid(createGrid(app.gridExtent, app.gridSpacing,
                                app.gridFamilies[0], app.gridFamilies[1],
                                app.gridFamilies[2]));
}

RelativeDepthOptions liveDepthOptions(const App& app)
{
    RelativeDepthOptions options;
    options.focalLength = app.liveFocalLength;
    options.invertProximity = app.invertLiveDepth;
    return options;
}

std::string fixedValue(float value, int precision);

Calibration activeLiveCalibration(const App& app)
{
    const int w = app.hasLiveFrame ? app.liveFrame.width : 640;
    const int h = app.hasLiveFrame ? app.liveFrame.height : 480;
    if (app.useDefaultIntrinsics)
        return makeDefaultCalibration(w, h, app.liveCameraId);
    if (app.liveCalibration.hasValidIntrinsics)
    {
        if (app.liveCalibration.imageWidth > 0 && app.liveCalibration.imageHeight > 0 &&
            (app.liveCalibration.imageWidth != w || app.liveCalibration.imageHeight != h))
            return rescaleCalibration(app.liveCalibration, w, h);
        return app.liveCalibration;
    }
    Calibration def = makeDefaultCalibration(w, h, app.liveCameraId);
    if (app.liveFocalLength > 1.0f)
    {
        def.K.fx = app.liveFocalLength;
        def.K.fy = app.liveFocalLength;
        def.f = app.liveFocalLength;
        def.source = CalibrationSource::ManualOverride;
    }
    return def;
}

DepthCalibrationFit activeDepthFit(const App& app)
{
    if (app.metricModeEnabled)
        return app.liveDepthFit;
    return DepthCalibrationFit{};
}

void updateGroundPlaneFromCameraHeight(App& app)
{
    if (!(app.groundPlane.valid && app.cameraHeightMeters > 0.0f))
        return;
    const Calibration calibration = activeLiveCalibration(app);
    glm::vec3 normal(0.0f, 1.0f, 0.0f);
    if (calibration.hasValidRotation)
    {
        normal = cvRotationMatrix(calibration) * glm::vec3(0.0f, -1.0f, 0.0f);
        const float length = glm::length(normal);
        if (!(length > 1e-6f) || !std::isfinite(length))
        {
            app.groundPlane.valid = false;
            app.metricStatus = "Ground-plane fit disabled: invalid VP orientation";
            return;
        }
        normal /= length;
    }
    app.groundPlane.normalCv = normal;
    app.groundPlane.d0 = -app.cameraHeightMeters;
}

void fitLiveMetricCalibration(App& app)
{
    if (!app.metricModeEnabled || !app.hasLiveFrame ||
        !app.liveFrame.hasRawDepth || !app.liveFrame.isNewInference)
        return;
    updateGroundPlaneFromCameraHeight(app);
    if (app.lastMetricFitInferenceId == app.liveFrame.inferenceId)
        return;
    app.lastMetricFitInferenceId = app.liveFrame.inferenceId;

    DepthCalibrationFit fit;
    fit.model = app.metricModel;
    fit.units = "m";
    if (app.liveFrame.rawIsMetricDepth)
    {
        fit.model = MetricCalibrationModel::Affine;
        fit.polarity = DepthPolarity::DirectDepth;
        fit.scale = 1.0;
        fit.shift = 0.0;
        fit.minRawValid = 1e-4;
        fit.valid = std::isfinite(app.liveFrame.rawMin) &&
                    std::isfinite(app.liveFrame.rawMax) &&
                    app.liveFrame.rawMax > fit.minRawValid;
        fit.failureReason = fit.valid ? "" : "Model emitted no valid metric depths";
        fit.units = "m";
        app.liveDepthFit = fit;
        app.metricStatus = fit.valid
            ? "Model-provided metric depth | units m"
            : "Invalid metric model output; reconstruction withheld";
        return;
    }

    const std::size_t expected = static_cast<std::size_t>(
        app.liveFrame.width) * app.liveFrame.height;
    const auto sampleReferences = [&](const std::vector<SparseReference>& source)
    {
        std::vector<SparseReference> samples;
        samples.reserve(source.size());
        for (SparseReference reference : source)
        {
            if (reference.u < 0 || reference.v < 0 ||
                reference.u >= app.liveFrame.width ||
                reference.v >= app.liveFrame.height)
                continue;
            const std::size_t index =
                static_cast<std::size_t>(reference.v) * app.liveFrame.width +
                reference.u;
            if (index >= app.liveFrame.rawDepth.size())
                continue;
            reference.rawValue = app.liveFrame.rawDepth[index];
            if (std::isfinite(reference.rawValue))
                samples.push_back(reference);
        }
        return samples;
    };
    if (app.liveFrame.rawDepth.size() != expected)
    {
        fit.failureReason = "Raw depth dimensions do not match the live frame";
    }
    else
    {
        const std::vector<SparseReference> physical =
            sampleReferences(app.physicalReferences);
        const std::vector<SparseReference> ground =
            sampleReferences(app.groundReferences);
        switch (app.metricModel)
        {
        case MetricCalibrationModel::ScaleOnly:
            fit = fitScaleOnly(physical, DepthPolarity::InverseDepth);
            break;
        case MetricCalibrationModel::Affine:
            fit = fitAffine(physical, DepthPolarity::InverseDepth);
            break;
        case MetricCalibrationModel::GroundPlaneScale:
        case MetricCalibrationModel::GroundPlaneInverseDepth:
            fit = fitGroundPlaneAssisted(
                physical, ground, activeLiveCalibration(app), app.groundPlane,
                app.metricModel);
            break;
        case MetricCalibrationModel::InverseDepth:
            fit = fitInverseDepth(physical);
            break;
        case MetricCalibrationModel::LegacyAU:
            fit.failureReason = "Legacy AU is not a metric calibration model";
            break;
        }
    }
    fit.units = "m";
    app.liveDepthFit = fit;
    if (fit.valid)
    {
        app.metricStatus =
            std::to_string(fit.physicalRefCount ? fit.physicalRefCount :
                app.physicalReferences.size()) + " physical refs";
        if (fit.groundRefCount > 0)
            app.metricStatus += " + " + std::to_string(fit.groundRefCount) +
                                " ground refs";
        app.metricStatus += " | RMSE " + fixedValue(
            static_cast<float>(fit.rmseTrain), 3) + " m";
    }
    else
    {
        app.metricStatus = "Metric fit invalid: " +
            (fit.failureReason.empty() ? "insufficient references" :
                                         fit.failureReason);
    }
}

void beginLiveCalibration(App& app)
{
    if (!app.hasLiveFrame || app.liveFrame.width <= 0 ||
        app.liveFrame.height <= 0)
    {
        app.metricStatus = "Cannot capture calibration: live frame unavailable";
        return;
    }
    const char* tempDirectory = std::getenv("TEMP");
    const std::string snapshotPath = std::string(
        tempDirectory && *tempDirectory ? tempDirectory : ".") +
        "\\terravue_live_calibration.ppm";
    std::ofstream image(snapshotPath, std::ios::binary);
    if (!image)
        throw std::runtime_error("Cannot create live calibration snapshot.");
    image << "P6\n" << app.liveFrame.width << ' ' << app.liveFrame.height
          << "\n255\n";
    const std::size_t pixels =
        static_cast<std::size_t>(app.liveFrame.width) * app.liveFrame.height;
    if (app.liveFrame.bgr.size() != pixels * 3)
        throw std::runtime_error("Live RGB snapshot has invalid dimensions.");
    for (std::size_t i = 0; i < pixels; ++i)
    {
        const char rgb[] = {
            static_cast<char>(app.liveFrame.bgr[i * 3 + 2]),
            static_cast<char>(app.liveFrame.bgr[i * 3 + 1]),
            static_cast<char>(app.liveFrame.bgr[i * 3])};
        image.write(rgb, sizeof(rgb));
    }
    image.close();
    if (!image)
        throw std::runtime_error("Failed to write the live calibration snapshot.");
    int width = 0, height = 0;
    const unsigned texture = loadImage(snapshotPath.c_str(), width, height);
    if (std::remove(snapshotPath.c_str()) != 0)
        std::cerr << "Could not remove temporary calibration snapshot: "
                  << snapshotPath << '\n';
    if (!texture || width != app.liveFrame.width || height != app.liveFrame.height)
        throw std::runtime_error("Cannot load the live calibration snapshot.");
    if (app.imageTexture)
        glDeleteTextures(1, &app.imageTexture);
    app.imageTexture = texture;
    app.imageWidth = width;
    app.imageHeight = height;
    app.photoCameraId = app.liveCameraId;
    app.calibrationOptions.cameraId = app.liveCameraId;
    app.calibrationSnapshotWidth = width;
    app.calibrationSnapshotHeight = height;
    app.calibrationSnapshotRawDepth = app.liveFrame.rawDepth;
    app.calibrationImageIsLive = true;
    app.hasVanishingPoint.fill(false);
    for (auto& family : app.segments)
        family.clear();
    app.imagePan = glm::vec2(0.0f);
    app.imageZoom = 1.0f;
    app.photoOverlay = true;
    app.mode = ViewMode::PhotoCalibration;
    recomputeCalibration(app);
    app.metricStatus = "Live frame captured; annotate VPs and metric references";
}

void rebuildLiveCloud(App& app)
{
    if (!app.renderer || !app.hasLiveFrame)
        return;
    fitLiveMetricCalibration(app);
    const Calibration activeCal = activeLiveCalibration(app);
    if (app.liveFocalLength <= 1.0f)
        app.liveFocalLength = activeCal.K.fx;
    const DepthCalibrationFit fit = activeDepthFit(app);
    if (app.metricModeEnabled && !fit.valid)
    {
        app.renderer->setPointCloud({});
        return;
    }
    if (app.metricModeEnabled && !app.liveFrame.hasRawDepth)
    {
        app.metricStatus = "Metric mode requires raw TVF2 float32 depth";
        app.renderer->setPointCloud({});
        return;
    }
    const RelativeDepthOptions options = liveDepthOptions(app);
    const float* rawPtr = app.liveFrame.hasRawDepth ? app.liveFrame.rawDepth.data() : nullptr;
    app.renderer->setPointCloud(backProjectCalibratedDepth(
        app.liveFrame.width, app.liveFrame.height,
        app.liveFrame.bgr.data(), rawPtr, app.liveFrame.proximity.data(),
        activeCal, fit, options, 3));
}

void writeDepthCsvFrame(App& app)
{
    if (!app.exportDepthCsv || !app.hasLiveFrame)
        return;
    if (!app.logRepeatedFrames && !app.liveFrame.isNewInference)
        return;
    const DepthCalibrationFit fit = activeDepthFit(app);
    if (app.metricModeEnabled && !fit.valid)
    {
        app.csvStatus = "Metric export blocked: " + app.metricStatus;
        return;
    }
    const RelativeDepthOptions options = liveDepthOptions(app);
    const Calibration activeCal = activeLiveCalibration(app);
    const size_t count = app.liveFrame.proximity.size();
    if (count == 0)
        return;

    const size_t centerIndex =
        static_cast<size_t>(app.liveFrame.height / 2) * app.liveFrame.width +
        app.liveFrame.width / 2;
    double sum = 0.0;
    float minimum = std::numeric_limits<float>::infinity();
    float maximum = -std::numeric_limits<float>::infinity();
    std::size_t validSamples = 0;
    for (size_t i = 0; i < count; ++i)
    {
        float depth = 0.0f;
        const float sample = (fit.model != MetricCalibrationModel::LegacyAU &&
                              app.liveFrame.hasRawDepth)
            ? app.liveFrame.rawDepth[i]
            : static_cast<float>(app.liveFrame.proximity[i]);
        if (!evaluateDepthAtPixel(sample, fit, depth, options))
            continue;
        sum += depth;
        minimum = std::min(minimum, depth);
        maximum = std::max(maximum, depth);
        ++validSamples;
    }
    if (validSamples == 0)
        return;

    const float rawCenter = app.liveFrame.hasRawDepth
        ? app.liveFrame.rawDepth[centerIndex]
        : static_cast<float>(app.liveFrame.proximity[centerIndex]);
    float centerDepth = 0.0f;
    const float centerInput = (fit.model != MetricCalibrationModel::LegacyAU &&
                               app.liveFrame.hasRawDepth)
        ? rawCenter
        : static_cast<float>(app.liveFrame.proximity[centerIndex]);
    if (!evaluateDepthAtPixel(centerInput, fit, centerDepth, options))
        centerDepth = 0.0f;

    app.depthCsv << std::fixed << std::setprecision(4)
        << glfwGetTime() << ','
        << app.liveFrame.inferenceId << ','
        << app.liveFrame.captureTimestampMs << ','
        << app.liveFrame.inferenceTimestampMs << ','
        << (app.liveFrame.isNewInference ? 1 : 0) << ','
        << app.liveFrame.width << ',' << app.liveFrame.height << ','
        << calibrationSourceName(activeCal.source) << ','
        << fit.units << ','
        << (fit.valid ? 1 : 0) << ','
        << metricModelName(fit.model) << ','
        << (fit.valid ? fit.rmseTrain : 0.0) << ','
        << fit.physicalRefCount << ',' << fit.groundRefCount << ','
        << activeCal.K.fx << ',' << activeCal.K.fy << ','
        << activeCal.K.cx << ',' << activeCal.K.cy << ','
        << rawCenter << ','
        << centerDepth << ','
        << (sum / validSamples) << ',' << minimum << ',' << maximum << ','
        << app.liveFrame.framesPerSecond << '\n';
    app.depthCsv.flush();
    if (!app.depthCsv)
    {
        std::cerr << "Scaled-depth CSV write failed.\n";
        app.depthCsv.close();
        app.exportDepthCsv = false;
        app.csvStatus = "CSV write failed - export stopped";
        return;
    }
    ++app.csvRowsWritten;
    app.csvStatus = "Recording " + std::to_string(app.csvRowsWritten) +
        " samples (" + fit.units + ") to terravue_scaled_depth.csv";
}

void exportMetricProducts(App& app)
{
    const DepthCalibrationFit fit = activeDepthFit(app);
    if (!app.metricModeEnabled || !fit.valid || !app.hasLiveFrame ||
        !app.liveFrame.hasRawDepth)
    {
        app.metricStatus =
            "Metric export blocked: enable metric mode with valid raw-depth calibration";
        return;
    }
    const std::size_t pixelCount =
        static_cast<std::size_t>(app.liveFrame.width) * app.liveFrame.height;
    if (app.liveFrame.rawDepth.size() != pixelCount ||
        app.liveFrame.bgr.size() != pixelCount * 3)
    {
        app.metricStatus = "Metric export blocked: frame buffers have invalid dimensions";
        return;
    }
    const Calibration calibration = activeLiveCalibration(app);
    const std::vector<float> vertices = backProjectCalibratedDepth(
        app.liveFrame.width, app.liveFrame.height,
        app.liveFrame.bgr.data(), app.liveFrame.rawDepth.data(),
        app.liveFrame.proximity.data(), calibration, fit,
        liveDepthOptions(app), 1);
    const std::size_t vertexCount = vertices.size() / 6;
    const std::string csvPath = "terravue_metric_depth.csv";
    const std::string plyPath = "terravue_point_cloud.ply";
    std::ofstream depthCsv(csvPath, std::ios::trunc);
    std::ofstream pointCloud(plyPath, std::ios::trunc);
    if (!depthCsv || !pointCloud)
    {
        app.metricStatus = "Metric export failed: cannot create output files";
        return;
    }
    depthCsv << "u,v,raw_depth,z_m,x_cv_m,y_cv_m\n"
             << std::fixed << std::setprecision(6);
    for (int v = 0; v < app.liveFrame.height; ++v)
    {
        for (int u = 0; u < app.liveFrame.width; ++u)
        {
            const std::size_t index =
                static_cast<std::size_t>(v) * app.liveFrame.width + u;
            float zMeters = 0.0f;
            if (!evaluateDepthAtPixel(app.liveFrame.rawDepth[index], fit,
                                      zMeters, liveDepthOptions(app)))
                continue;
            const glm::vec3 point = backProjectPixel(
                static_cast<float>(u), static_cast<float>(v), zMeters,
                calibration, false);
            depthCsv << u << ',' << v << ','
                     << app.liveFrame.rawDepth[index] << ',' << zMeters << ','
                     << point.x << ',' << point.y << '\n';
        }
    }
    pointCloud << "ply\nformat ascii 1.0\nelement vertex " << vertexCount
               << "\nproperty float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                  "end_header\n"
               << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < vertices.size(); i += 6)
    {
        pointCloud << vertices[i] << ' ' << vertices[i + 1] << ' '
                   << vertices[i + 2] << ' '
                   << static_cast<int>(std::lround(vertices[i + 3] * 255.0f))
                   << ' '
                   << static_cast<int>(std::lround(vertices[i + 4] * 255.0f))
                   << ' '
                   << static_cast<int>(std::lround(vertices[i + 5] * 255.0f))
                   << '\n';
    }
    depthCsv.flush();
    pointCloud.flush();
    if (!depthCsv || !pointCloud)
    {
        app.metricStatus = "Metric export failed while writing output";
        return;
    }
    app.metricStatus = "Exported " + std::to_string(vertexCount) +
        " metric points to " + csvPath + " and " + plyPath;
}

void drawLiveImagePanel(Renderer& renderer, unsigned texture,
                        int imageWidth, int imageHeight, bool depthPalette,
                        bool invertDepth,
                        int x, int top, int panelWidth, int panelHeight,
                        int framebufferHeight)
{
    if (!texture || imageWidth <= 0 || imageHeight <= 0 ||
        panelWidth <= 0 || panelHeight <= 0)
        return;
    const float scale = std::min(
        static_cast<float>(panelWidth) / imageWidth,
        static_cast<float>(panelHeight) / imageHeight);
    const int width = std::max(1, static_cast<int>(imageWidth * scale));
    const int height = std::max(1, static_cast<int>(imageHeight * scale));
    const int left = x + (panelWidth - width) / 2;
    const int imageTop = top + (panelHeight - height) / 2;
    glViewport(left, framebufferHeight - imageTop - height, width, height);
    glDisable(GL_DEPTH_TEST);
    renderer.image(texture, 1.0f, depthPalette, invertDepth);
}

void drawLivePanels(App& app, Renderer& renderer,
                    int framebufferWidth, int framebufferHeight)
{
    const LiveLayout layout = liveLayoutFor(framebufferWidth, framebufferHeight);
    const glm::vec4 panel(0.055f, 0.075f, 0.11f, 1.0f);
    const glm::vec4 header(0.045f, 0.062f, 0.093f, 1.0f);
    const glm::vec4 metric(0.065f, 0.088f, 0.13f, 1.0f);
    renderer.beginUi(framebufferWidth, framebufferHeight);
    renderer.uiRect(0.0f, 0.0f, static_cast<float>(framebufferWidth),
                    62.0f, header);
    renderer.uiRect(0.0f, static_cast<float>(framebufferHeight - 54),
                    static_cast<float>(framebufferWidth), 54.0f, header);
    for (const UiBox& box : layout.metrics)
        renderer.uiRect(box.x, box.y, box.width, box.height, metric);
    for (const UiBox& box : {layout.camera, layout.depth, layout.cloud})
        renderer.uiRect(box.x, box.y, box.width, box.height, panel);
    renderer.endUi();

    if (app.hasLiveFrame)
    {
        drawLiveImagePanel(renderer, renderer.liveRgbTexture,
                           app.liveFrame.width, app.liveFrame.height, false,
                           false,
                           static_cast<int>(layout.camera.x + 12.0f),
                           static_cast<int>(layout.camera.y + 43.0f),
                           static_cast<int>(layout.camera.width - 24.0f),
                           static_cast<int>(layout.camera.height - 54.0f),
                           framebufferHeight);
        drawLiveImagePanel(renderer, renderer.liveDepthTexture,
                           app.liveFrame.width, app.liveFrame.height, true,
                           app.invertLiveDepth,
                           static_cast<int>(layout.depth.x + 12.0f),
                           static_cast<int>(layout.depth.y + 43.0f),
                           static_cast<int>(layout.depth.width - 24.0f),
                           static_cast<int>(layout.depth.height - 54.0f),
                           framebufferHeight);
    }

    const int cloudX = static_cast<int>(layout.cloud.x + 1.0f);
    const int cloudTop = static_cast<int>(layout.cloud.y + 44.0f);
    const int cloudWidth = static_cast<int>(layout.cloud.width - 2.0f);
    const int cloudHeight = static_cast<int>(layout.cloud.height - 96.0f);
    glViewport(cloudX, framebufferHeight - cloudTop - cloudHeight,
               std::max(1, cloudWidth), std::max(1, cloudHeight));
    glEnable(GL_DEPTH_TEST);
    if (app.hasLiveFrame && app.liveCloudOn)
    {
        const glm::mat4 projection = glm::perspective(
            glm::radians(app.freeFov),
            static_cast<float>(std::max(1, cloudWidth)) /
                static_cast<float>(std::max(1, cloudHeight)),
            0.03f, 100.0f);
        renderer.points(projection * app.liveNavigation.view());
    }
    glDisable(GL_DEPTH_TEST);
    glViewport(0, 0, framebufferWidth, framebufferHeight);
}

void drawUiBorder(Renderer& renderer, const UiBox& box,
                  const glm::vec4& color, float thickness = 1.0f)
{
    renderer.uiRect(box.x, box.y, box.width, thickness, color);
    renderer.uiRect(box.x, box.y + box.height - thickness,
                    box.width, thickness, color);
    renderer.uiRect(box.x, box.y, thickness, box.height, color);
    renderer.uiRect(box.x + box.width - thickness, box.y,
                    thickness, box.height, color);
}

std::string fixedValue(float value, int precision = 1)
{
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(precision) << value;
    return stream.str();
}

void drawLiveDashboard(App& app, Renderer& renderer,
                       int framebufferWidth, int framebufferHeight)
{
    const LiveLayout layout = liveLayoutFor(framebufferWidth, framebufferHeight);
    const glm::vec4 white(0.91f, 0.95f, 1.0f, 1.0f);
    const glm::vec4 muted(0.52f, 0.61f, 0.73f, 1.0f);
    const glm::vec4 accent(0.24f, 0.83f, 0.73f, 1.0f);
    const glm::vec4 border(0.15f, 0.21f, 0.30f, 1.0f);
    const glm::vec4 button(0.085f, 0.12f, 0.18f, 1.0f);
    const glm::vec4 activeButton(0.08f, 0.27f, 0.28f, 1.0f);
    const glm::vec4 green(0.30f, 0.87f, 0.63f, 1.0f);
    double mouseX = 0.0, mouseY = 0.0;
    int windowWidth = 0, windowHeight = 0;
    glfwGetCursorPos(app.window, &mouseX, &mouseY);
    glfwGetWindowSize(app.window, &windowWidth, &windowHeight);
    const float cursorX = static_cast<float>(
        mouseX * framebufferWidth / std::max(1, windowWidth));
    const float cursorY = static_cast<float>(
        mouseY * framebufferHeight / std::max(1, windowHeight));
    const auto hovered = [&](const UiBox& box) {
        return pointInBox(box, cursorX, cursorY);
    };
    const auto buttonBox = [&](const UiBox& box, const std::string& label,
                               bool active, float size)
    {
        const bool hot = hovered(box);
        renderer.uiRect(box.x, box.y, box.width, box.height,
            active ? activeButton :
            (hot ? glm::vec4(0.14f, 0.20f, 0.29f, 1.0f) : button));
        drawUiBorder(renderer, box, active ? accent : border);
        renderer.uiText(box.x + 8.0f, box.y + (box.height - size) * 0.5f,
                        label, size, active ? white : muted);
    };
    const auto metricValue = [&](const UiBox& box, const std::string& label,
                                 const std::string& value,
                                 const std::string& detail)
    {
        renderer.uiText(box.x + 14.0f, box.y + 8.0f, label, 10.5f, muted);
        renderer.uiText(box.x + 14.0f, box.y + 27.0f, value, 17.0f, white);
        renderer.uiText(box.x + box.width - 82.0f, box.y + 32.0f,
                        detail, 10.0f, muted);
    };

    renderer.beginUi(framebufferWidth, framebufferHeight);
    renderer.uiRect(20.0f, 17.0f, 30.0f, 30.0f, accent);
    renderer.uiText(25.0f, 22.0f, "TV", 13.0f,
                    glm::vec4(0.025f, 0.09f, 0.11f, 1.0f));
    renderer.uiText(62.0f, 13.0f, "TerraVue", 21.0f, white);
    renderer.uiText(63.0f, 38.0f, "SPATIAL CAMERA", 9.5f, muted);

    buttonBox(layout.navLive, "Live view",
              app.mode == ViewMode::LiveReconstruction, 12.0f);
    buttonBox(layout.navCalibration, "Calibration",
              app.mode == ViewMode::PhotoCalibration, 12.0f);
    buttonBox(layout.navGrid, "3D grid",
              app.mode == ViewMode::CalibratedGrid ||
                  app.mode == ViewMode::Free, 12.0f);
    buttonBox(layout.csvButton,
              app.exportDepthCsv
                  ? "Stop CSV  " + std::to_string(app.csvRowsWritten)
                  : "Export CSV",
              app.exportDepthCsv, 10.5f);
    const UiBox statusBox{
        static_cast<float>(framebufferWidth) - 190.0f, 18.0f, 170.0f, 32.0f
    };
    renderer.uiRect(statusBox.x, statusBox.y, statusBox.width,
                    statusBox.height, button);
    drawUiBorder(renderer, statusBox, border);
    renderer.uiRect(statusBox.x + 12.0f, statusBox.y + 12.0f,
                    8.0f, 8.0f, app.hasLiveFrame ? green : muted);
    renderer.uiText(statusBox.x + 28.0f, statusBox.y + 8.0f,
                    app.hasLiveFrame ? "CAMERA CONNECTED" : "CONNECTING",
                    11.0f, app.hasLiveFrame ? green : muted);

    const Calibration activeCal = activeLiveCalibration(app);
    const DepthCalibrationFit fit = activeDepthFit(app);
    const std::string fps = app.hasLiveFrame
        ? fixedValue(app.liveFrame.framesPerSecond, 1) + " FPS" : "--";
    float centerVal = 0.0f;
    std::string centerDepth = "--";
    if (app.hasLiveFrame)
    {
        const size_t centerIdx = static_cast<std::size_t>(app.liveFrame.height / 2) *
            app.liveFrame.width + app.liveFrame.width / 2;
        const float centerIn = (fit.model != MetricCalibrationModel::LegacyAU &&
                                app.liveFrame.hasRawDepth)
            ? app.liveFrame.rawDepth[centerIdx]
            : static_cast<float>(app.liveFrame.proximity[centerIdx]);
        if (evaluateDepthAtPixel(centerIn, fit, centerVal, liveDepthOptions(app)))
            centerDepth = fixedValue(centerVal, 2) + " " + fit.units;
        else if (app.metricModeEnabled)
            centerDepth = "Uncalibrated";
    }
    const std::string focal = activeCal.K.fx > 1.0f
        ? fixedValue(activeCal.K.fx, 0) + " px"
        : "--";
    const std::string resolution = app.hasLiveFrame
        ? std::to_string(app.liveFrame.width) + " x " +
              std::to_string(app.liveFrame.height)
        : "Waiting for camera";
    metricValue(layout.metrics[0], "DEPTH INFERENCE", fps,
                app.hasLiveFrame
                    ? fixedValue(app.liveFrame.inferenceMilliseconds, 0) + " ms"
                    : "");
    metricValue(layout.metrics[1], "CENTER DEPTH", centerDepth,
                app.metricModeEnabled
                    ? (fit.valid ? "METRIC" : "NO FIT")
                    : "AU (REL)");
    metricValue(layout.metrics[2], "CALIBRATION K", focal,
                calibrationSourceName(activeCal.source));
    metricValue(layout.metrics[3], "STREAM INPUT", resolution,
                app.liveFrame.rawIsMetricDepth ? "FLOAT32 METRIC" :
                    (app.liveFrame.hasRawDepth ? "FLOAT32 REL" : "UINT8"));

    const auto panelHeader = [&](const UiBox& panelBox,
                                 const std::string& title,
                                 const std::string& rightLabel)
    {
        renderer.uiRect(panelBox.x + 1.0f, panelBox.y + 1.0f,
                        panelBox.width - 2.0f, 40.0f,
                        glm::vec4(0.07f, 0.095f, 0.14f, 1.0f));
        renderer.uiText(panelBox.x + 14.0f, panelBox.y + 11.0f,
                        title, 13.0f, white);
        renderer.uiText(panelBox.x + panelBox.width - 112.0f,
                        panelBox.y + 13.0f, rightLabel, 9.5f, muted);
        drawUiBorder(renderer, panelBox, border);
    };
    panelHeader(layout.camera, "Camera feed", "LIVE INPUT");
    panelHeader(layout.depth, "Relative depth", "MODEL OUTPUT");
    panelHeader(layout.cloud, "3D reconstruction",
                app.liveCloudOn ? "POINT CLOUD" : "CLOUD HIDDEN");
    if (!app.hasLiveFrame)
    {
        renderer.uiText(layout.camera.x + 20.0f,
                        layout.camera.y + 64.0f,
                        app.liveFeed.status(), 12.0f, muted);
        renderer.uiText(layout.depth.x + 20.0f,
                        layout.depth.y + 64.0f,
                        "Depth will appear when the model is ready.",
                        11.0f, muted);
    }

    if (app.hasLiveFrame)
    {
        const UiBox& panel = layout.depth;
        const float barX = panel.x + 15.0f;
        const float barY = panel.y + panel.height - 14.0f;
        const float barWidth = panel.width - 30.0f;
        for (int i = 0; i < 48; ++i)
        {
            const float t = static_cast<float>(i) / 47.0f;
            const glm::vec3 color(
                std::max(0.0f, std::min(1.0f, 1.5f - std::abs(4.0f * t - 3.0f))),
                std::max(0.0f, std::min(1.0f, 1.5f - std::abs(4.0f * t - 2.0f))),
                std::max(0.0f, std::min(1.0f, 1.5f - std::abs(4.0f * t - 1.0f))));
            renderer.uiRect(barX + barWidth * i / 48.0f, barY,
                barWidth / 48.0f + 1.0f, 4.0f,
                glm::vec4(color, 1.0f));
        }
        renderer.uiText(barX, barY - 15.0f, "FAR", 9.5f, white);
        renderer.uiText(barX + barWidth - 35.0f, barY - 15.0f,
                        "NEAR", 9.5f, white);
    }

    const UiBox controlBar{
        layout.cloud.x + 1.0f,
        layout.cloud.y + layout.cloud.height - 45.0f,
        layout.cloud.width - 2.0f, 44.0f
    };
    renderer.uiRect(controlBar.x, controlBar.y, controlBar.width,
                    controlBar.height,
                    glm::vec4(0.07f, 0.095f, 0.14f, 1.0f));
    const float sliderMin = app.hasLiveFrame
        ? app.liveFrame.width * 0.5f : 200.0f;
    const float sliderMax = app.hasLiveFrame
        ? app.liveFrame.width * 1.8f : 900.0f;
    const float currentFocal = app.liveFocalLength > 1.0f
        ? app.liveFocalLength : sliderMin + (sliderMax - sliderMin) * 0.3f;
    const float sliderAmount = std::max(0.0f, std::min(1.0f,
        (currentFocal - sliderMin) / std::max(1.0f, sliderMax - sliderMin)));
    renderer.uiText(layout.focalSlider.x, controlBar.y + 2.0f,
        "Focal length  " + fixedValue(currentFocal, 0) + " px",
        10.0f, muted);
    renderer.uiRect(layout.focalSlider.x, layout.focalSlider.y,
        layout.focalSlider.width, 4.0f,
        glm::vec4(0.17f, 0.23f, 0.31f, 1.0f));
    renderer.uiRect(layout.focalSlider.x, layout.focalSlider.y,
        layout.focalSlider.width * sliderAmount, 4.0f, accent);
    renderer.uiRect(layout.focalSlider.x +
                        layout.focalSlider.width * sliderAmount - 4.0f,
                    layout.focalSlider.y - 4.0f, 8.0f, 12.0f, white);
    buttonBox(layout.invertButton,
              app.invertLiveDepth ? "Depth: flipped" : "Depth: normal",
              app.invertLiveDepth, 10.5f);
    buttonBox(layout.cloudButton,
              app.liveCloudOn ? "Cloud: on" : "Cloud: off",
              app.liveCloudOn, 10.5f);
    buttonBox(layout.resetButton, "Reset view", false, 10.5f);
    drawUiBorder(renderer, layout.camera, border);
    drawUiBorder(renderer, layout.depth, border);
    drawUiBorder(renderer, layout.cloud, border);
    renderer.uiText(22.0f, static_cast<float>(framebufferHeight) - 39.0f,
        "M metric  |  B intrinsics  |  C capture  |  P ref  |  H ground  |  X export",
        11.0f, muted);
    const glm::vec4 csvColor = app.csvStatus.find("failed") != std::string::npos
        ? glm::vec4(1.0f, 0.48f, 0.42f, 1.0f) : muted;
    renderer.uiText(static_cast<float>(framebufferWidth) * 0.52f,
        static_cast<float>(framebufferHeight) - 39.0f,
        app.metricStatus + " | " + app.csvStatus, 9.0f, csvColor);
    renderer.endUi();
}

void drawEditorDashboard(App& app, Renderer& renderer,
                         int framebufferWidth, int framebufferHeight)
{
    const EditorLayout layout =
        editorLayoutFor(framebufferWidth, framebufferHeight);
    const LiveLayout header =
        liveLayoutFor(framebufferWidth, framebufferHeight);
    const glm::vec4 white(0.91f, 0.95f, 1.0f, 1.0f);
    const glm::vec4 muted(0.52f, 0.61f, 0.73f, 1.0f);
    const glm::vec4 accent(0.24f, 0.83f, 0.73f, 1.0f);
    const glm::vec4 border(0.15f, 0.21f, 0.30f, 1.0f);
    const glm::vec4 panel(0.055f, 0.075f, 0.11f, 1.0f);
    const glm::vec4 button(0.085f, 0.12f, 0.18f, 1.0f);
    const glm::vec4 activeButton(0.08f, 0.27f, 0.28f, 1.0f);
    const glm::vec4 axisColors[] = {
        {0.32f, 0.62f, 1.0f, 1.0f},
        {1.0f, 0.30f, 0.82f, 1.0f},
        {0.28f, 0.88f, 0.58f, 1.0f}
    };
    double mouseX = 0.0, mouseY = 0.0;
    int windowWidth = 0, windowHeight = 0;
    glfwGetCursorPos(app.window, &mouseX, &mouseY);
    glfwGetWindowSize(app.window, &windowWidth, &windowHeight);
    const float cursorX = static_cast<float>(
        mouseX * framebufferWidth / std::max(1, windowWidth));
    const float cursorY = static_cast<float>(
        mouseY * framebufferHeight / std::max(1, windowHeight));
    const auto hovered = [&](const UiBox& box) {
        return pointInBox(box, cursorX, cursorY);
    };
    const auto buttonBox = [&](const UiBox& box, const std::string& label,
                               bool active, const glm::vec4& color,
                               float size = 10.5f)
    {
        const bool hot = hovered(box);
        renderer.uiRect(box.x, box.y, box.width, box.height,
            active ? activeButton :
            (hot ? glm::vec4(0.14f, 0.20f, 0.29f, 1.0f) : button));
        drawUiBorder(renderer, box, active ? color : border);
        renderer.uiText(box.x + 8.0f, box.y + (box.height - size) * 0.5f,
                        label, size, active ? white : muted);
    };
    const auto metricValue = [&](const UiBox& box, const std::string& label,
                                 const std::string& value,
                                 const std::string& detail)
    {
        renderer.uiRect(box.x, box.y, box.width, box.height,
                        glm::vec4(0.065f, 0.088f, 0.13f, 1.0f));
        renderer.uiText(box.x + 12.0f, box.y + 8.0f,
                        label, 9.5f, muted);
        renderer.uiText(box.x + 12.0f, box.y + 28.0f,
                        value, 16.0f, white);
        renderer.uiText(box.x + box.width - 74.0f, box.y + 34.0f,
                        detail, 9.0f, muted);
    };
    const std::string csvButtonLabel = app.exportDepthCsv
        ? "Stop CSV  " + std::to_string(app.csvRowsWritten)
        : "Export CSV";
    const UiBox statusBox{
        static_cast<float>(framebufferWidth) - 190.0f,
        18.0f, 170.0f, 32.0f
    };

    renderer.beginUi(framebufferWidth, framebufferHeight);
    renderer.uiRect(0.0f, 0.0f, static_cast<float>(framebufferWidth),
                    62.0f, glm::vec4(0.045f, 0.062f, 0.093f, 1.0f));
    renderer.uiRect(0.0f, static_cast<float>(framebufferHeight - 54),
                    static_cast<float>(framebufferWidth), 54.0f,
                    glm::vec4(0.045f, 0.062f, 0.093f, 1.0f));
    renderer.uiRect(layout.sidebar.x, layout.sidebar.y,
                    layout.sidebar.width, layout.sidebar.height,
                    glm::vec4(0.055f, 0.075f, 0.11f, 1.0f));

    renderer.uiRect(20.0f, 17.0f, 30.0f, 30.0f, accent);
    renderer.uiText(25.0f, 22.0f, "TV", 13.0f,
                    glm::vec4(0.025f, 0.09f, 0.11f, 1.0f));
    renderer.uiText(62.0f, 13.0f, "TerraVue", 21.0f, white);
    renderer.uiText(63.0f, 38.0f, "SPATIAL CAMERA", 9.5f, muted);
    buttonBox(header.navLive, "Live view",
        app.mode == ViewMode::LiveReconstruction, accent, 12.0f);
    buttonBox(header.navCalibration, "Calibration",
        app.mode == ViewMode::PhotoCalibration, accent, 12.0f);
    buttonBox(header.navGrid, "3D grid",
        app.mode == ViewMode::CalibratedGrid, accent, 12.0f);
    buttonBox(header.csvButton, csvButtonLabel,
        app.exportDepthCsv, accent);
    renderer.uiRect(statusBox.x, statusBox.y, statusBox.width,
                    statusBox.height, button);
    drawUiBorder(renderer, statusBox, border);
    renderer.uiRect(statusBox.x + 12.0f, statusBox.y + 12.0f,
                    8.0f, 8.0f,
                    app.hasLiveFrame ? glm::vec4(0.30f, 0.87f, 0.63f, 1.0f)
                                     : muted);
    renderer.uiText(statusBox.x + 28.0f, statusBox.y + 8.0f,
        app.hasLiveFrame ? "CAMERA CONNECTED" : "CAMERA STANDBY",
        10.0f, app.hasLiveFrame ? glm::vec4(0.30f, 0.87f, 0.63f, 1.0f)
                               : muted);

    if (app.mode == ViewMode::PhotoCalibration)
    {
        const std::string imageSize = app.imageWidth > 0
            ? std::to_string(app.imageWidth) + " x " +
                std::to_string(app.imageHeight)
            : "No image loaded";
        const std::string selected = std::string(1, "XYZ"[app.selectedAxis]) +
            "  |  " + std::to_string(
                app.segments[app.selectedAxis].size()) + " lines";
        const float focalValue = app.calibration.valid
            ? app.calibration.f
            : (app.calibrationOptions.focalLength > 1.0f
                ? app.calibrationOptions.focalLength
                : 1.2f * std::max(1, std::max(app.imageWidth, app.imageHeight)));
        const glm::vec2 principalPoint =
            app.calibrationOptions.hasPrincipalPoint
                ? app.calibrationOptions.principalPoint
                : (app.calibration.valid ? app.calibration.c
                    : glm::vec2(app.imageWidth * 0.5f,
                                app.imageHeight * 0.5f));
        const std::string solution = app.calibration.valid
            ? fixedValue(app.calibration.orthogonalityResidualDegrees, 2) +
                " deg residual"
            : "Needs orthogonal VPs";
        const float metricGap = 12.0f;
        const float metricWidth =
            (framebufferWidth - 40.0f - metricGap * 3.0f) / 4.0f;
        const float metricY = 76.0f;
        for (int i = 0; i < 4; ++i)
        {
            const UiBox box{20.0f + i * (metricWidth + metricGap),
                            metricY, metricWidth, 62.0f};
            const std::string axisCount =
                std::to_string(static_cast<int>(app.hasVanishingPoint[0]) +
                    static_cast<int>(app.hasVanishingPoint[1]) +
                    static_cast<int>(app.hasVanishingPoint[2])) + " / 3";
            if (i == 0) metricValue(box, "IMAGE SIZE", imageSize, "PIXELS");
            else if (i == 1) metricValue(box, "SELECTED AXIS", selected, "");
            else if (i == 2) metricValue(box, "VANISHING POINTS", axisCount, "SET");
            else metricValue(box, "CALIBRATION", solution,
                app.calibration.valid ? "VALID" : "PENDING");
        }

        renderer.uiText(layout.canvas.x + 14.0f, layout.canvas.y + 7.0f,
            "IMAGE / VANISHING-POINT VIEW", 9.0f, muted);
        renderer.uiText(layout.sidebar.x + 14.0f,
            layout.sidebar.y + 14.0f, "CAMERA CALIBRATION", 14.0f, white);
        renderer.uiText(layout.sidebar.x + 14.0f,
            layout.sidebar.y + 37.0f,
            "Select an axis, then draw two or more image lines.",
            9.5f, muted);
        for (int axis = 0; axis < 3; ++axis)
            buttonBox(layout.axisButtons[axis],
                std::string("Axis ") + "XYZ"[axis],
                app.selectedAxis == axis, axisColors[axis], 11.0f);
        buttonBox(layout.placeVpButton,
            app.placingVanishingPoint ? "Click image to place VP..." :
                                        "Place VP on image",
            app.placingVanishingPoint, accent);
        buttonBox(layout.estimateVpButton, "Estimate from lines",
            false, accent);
        buttonBox(layout.clearVpButton, "Clear axis",
            false, accent);
        buttonBox(layout.photoButton,
            app.photoOverlay ? "Photo overlay: on" : "Photo overlay: off",
            app.photoOverlay, accent);

        const glm::vec3 vp = app.vanishingPoints[app.selectedAxis];
        std::string vpValue = "Not set";
        if (app.hasVanishingPoint[app.selectedAxis])
        {
            if (std::abs(vp.z) > 1e-7f)
                vpValue = fixedValue(vp.x / vp.z, 0) + ", " +
                          fixedValue(vp.y / vp.z, 0);
            else
                vpValue = "Direction at infinity";
        }
        renderer.uiText(layout.sidebar.x + 14.0f, 405.0f,
            "VP " + std::string(1, "XYZ"[app.selectedAxis]) +
                ": " + vpValue,
            10.0f, axisColors[app.selectedAxis]);
        renderer.uiText(layout.sidebar.x + 14.0f, 419.0f,
            "Focal length  " + fixedValue(focalValue, 0) + " px",
            10.0f, muted);
        const float maxDimension = static_cast<float>(
            std::max(1, std::max(app.imageWidth, app.imageHeight)));
        const float sliderAmount = std::max(0.0f, std::min(1.0f,
            (focalValue - maxDimension * 0.35f) /
                (maxDimension * 1.85f)));
        renderer.uiRect(layout.focalSlider.x, layout.focalSlider.y,
            layout.focalSlider.width, 4.0f,
            glm::vec4(0.17f, 0.23f, 0.31f, 1.0f));
        renderer.uiRect(layout.focalSlider.x, layout.focalSlider.y,
            layout.focalSlider.width * sliderAmount, 4.0f, accent);
        renderer.uiRect(layout.focalSlider.x +
                layout.focalSlider.width * sliderAmount - 4.0f,
            layout.focalSlider.y - 4.0f, 8.0f, 12.0f, white);
        renderer.uiText(layout.sidebar.x + 14.0f, 466.0f,
            "Principal point  (" +
                fixedValue(principalPoint.x, 0) + ", " +
                fixedValue(principalPoint.y, 0) + ") px",
            10.0f, muted);
        buttonBox(layout.cxMinus, "CX -10", false, accent);
        buttonBox(layout.cxPlus, "CX +10", false, accent);
        buttonBox(layout.cyMinus, "CY -10", false, accent);
        buttonBox(layout.cyPlus, "CY +10", false, accent);
        const std::string status = app.calibration.valid
            ? "Intrinsics recovered; VP residual " +
                fixedValue(app.calibration.orthogonalityResidualDegrees, 2) +
                " deg."
            : app.calibration.status;
        renderer.uiText(layout.sidebar.x + 14.0f, 580.0f,
            status.substr(0, 40), 9.0f,
            app.calibration.valid ? accent : muted);
        renderer.uiText(layout.canvas.x + 14.0f,
            layout.canvas.y + layout.canvas.height - 25.0f,
            app.imageTexture
                ? "Drag lines to estimate a VP  |  Shift-click places a VP"
                : "Launch with an image path to begin calibration",
            9.5f, muted);
    }
    else
    {
        const float metricGap = 12.0f;
        const float metricWidth =
            (framebufferWidth - 40.0f - metricGap * 3.0f) / 4.0f;
        const float metricY = 76.0f;
        const UiBox metrics[4] = {
            {20.0f, metricY, metricWidth, 62.0f},
            {20.0f + metricWidth + metricGap, metricY, metricWidth, 62.0f},
            {20.0f + (metricWidth + metricGap) * 2.0f,
                metricY, metricWidth, 62.0f},
            {20.0f + (metricWidth + metricGap) * 3.0f,
                metricY, metricWidth, 62.0f}
        };
        metricValue(metrics[0], "GRID EXTENT",
            std::to_string(app.gridExtent), "CELLS");
        metricValue(metrics[1], "GRID SPACING",
            fixedValue(app.gridSpacing, 2), "UNITS");
        metricValue(metrics[2], "WORLD SCALE",
            fixedValue(app.worldScale, 2), "X");
        metricValue(metrics[3], "CAMERA MODEL",
            app.calibration.valid && !app.freeGridCamera
                ? "Calibrated" : "Free",
            app.calibration.valid ? "PHOTO" : "DEFAULT");

        renderer.uiText(layout.canvas.x + 14.0f, layout.canvas.y + 7.0f,
            "3D GRID VIEWPORT", 9.0f, muted);
        renderer.uiText(layout.sidebar.x + 14.0f,
            layout.sidebar.y + 14.0f, "VOLUMETRIC GRID", 14.0f, white);
        renderer.uiText(layout.sidebar.x + 14.0f,
            layout.sidebar.y + 37.0f,
            "Orthogonal lattice with camera controls.",
            9.5f, muted);
        buttonBox(layout.gridToggle,
            app.gridOn ? "Grid visibility: on" : "Grid visibility: off",
            app.gridOn, accent);
        for (int axis = 0; axis < 3; ++axis)
            buttonBox(layout.gridFamilies[axis],
                std::string(1, "XYZ"[axis]),
                app.gridFamilies[axis], axisColors[axis], 11.0f);
        renderer.uiText(layout.sidebar.x + 14.0f, 316.0f,
            "Grid extent  " + std::to_string(app.gridExtent) + " cells",
            10.0f, muted);
        buttonBox(layout.extentMinus, "Decrease", false, accent);
        buttonBox(layout.extentPlus, "Increase", false, accent);
        renderer.uiText(layout.sidebar.x + 14.0f, 379.0f,
            "Grid spacing  " + fixedValue(app.gridSpacing, 2),
            10.0f, muted);
        buttonBox(layout.spacingMinus, "Decrease", false, accent);
        buttonBox(layout.spacingPlus, "Increase", false, accent);
        renderer.uiText(layout.sidebar.x + 14.0f, 442.0f,
            "World scale  " + fixedValue(app.worldScale, 2),
            10.0f, muted);
        buttonBox(layout.scaleMinus, "Decrease", false, accent);
        buttonBox(layout.scalePlus, "Increase", false, accent);
        buttonBox(layout.gridCameraToggle,
            app.calibration.valid && !app.freeGridCamera
                ? "Camera: calibrated" : "Camera: free orbit",
            !app.calibration.valid || app.freeGridCamera, accent);
        buttonBox(layout.gridReset, "Reset grid view",
            false, accent);
        renderer.uiText(layout.sidebar.x + 14.0f, 612.0f,
            app.calibration.valid
                ? "Wheel zooms; free camera enables orbit."
                : "No calibration: free navigation active.",
            9.0f, muted);
        renderer.uiText(layout.canvas.x + 14.0f,
            layout.canvas.y + layout.canvas.height - 25.0f,
            "Left-drag orbit  |  Right-drag pan  |  Wheel zoom",
            9.5f, muted);
    }

    drawUiBorder(renderer, layout.canvas, border);
    drawUiBorder(renderer, layout.sidebar, border);
    renderer.uiText(22.0f, static_cast<float>(framebufferHeight) - 39.0f,
        "Tab changes workspace  |  E toggles numeric CSV export",
        10.0f, muted);
    const glm::vec4 csvColor =
        app.csvStatus.find("failed") != std::string::npos
            ? glm::vec4(1.0f, 0.48f, 0.42f, 1.0f) : muted;
    renderer.uiText(static_cast<float>(framebufferWidth) * 0.50f,
        static_cast<float>(framebufferHeight) - 39.0f,
        app.csvStatus, 9.0f, csvColor);
    renderer.endUi();
}

void toggleDepthCsvExport(App& app)
{
    if (app.exportDepthCsv)
    {
        app.depthCsv.close();
        app.exportDepthCsv = false;
        app.csvStatus = "Saved " + std::to_string(app.csvRowsWritten) +
            " samples to terravue_scaled_depth.csv";
        std::cout << "Scaled-depth CSV export stopped.\n";
        return;
    }

    app.depthCsv.open("terravue_scaled_depth.csv", std::ios::app);
    if (!app.depthCsv)
    {
        std::cerr << "Cannot open terravue_scaled_depth.csv for writing.\n";
        app.csvStatus = "CSV open failed - check folder permissions";
        return;
    }
    if (app.depthCsv.tellp() == std::streampos(0))
        app.depthCsv << "time_s,inference_id,capture_ts_ms,inference_ts_ms,"
            "is_new_inference,width,height,calib_source,units,"
            "fit_valid,fit_model,fit_rmse_m,physical_refs,ground_refs,"
            "fx,fy,cx,cy,raw_center_r,center_depth,mean_depth,"
            "min_depth,max_depth,model_fps\n";
    if (!app.depthCsv)
    {
        std::cerr << "Cannot write the scaled-depth CSV header.\n";
        app.depthCsv.close();
        app.csvStatus = "CSV header write failed";
        return;
    }
    app.csvRowsWritten = 0;
    app.exportDepthCsv = true;
    app.csvStatus = app.hasLiveFrame
        ? "Recording to terravue_scaled_depth.csv"
        : "Waiting for camera frames to export";
    std::cout << "Writing scaled-depth samples to "
                 "terravue_scaled_depth.csv\n";
}

void resetLiveNavigation(App& app)
{
    app.liveNavigation = Camera{};
    app.liveNavigation.target = {0.0f, 0.0f, -5.0f};
    app.liveNavigation.yaw = 0.0f;
    app.liveNavigation.pitch = 0.0f;
    app.liveNavigation.distance = 14.0f;
}

void setLiveFocalFromCursor(App& app, const UiBox& slider, float cursorX)
{
    if (!app.hasLiveFrame || slider.width <= 0.0f)
        return;
    const float minimum = app.liveFrame.width * 0.5f;
    const float maximum = app.liveFrame.width * 1.8f;
    const float amount = std::max(0.0f, std::min(
        1.0f, (cursorX - slider.x) / slider.width));
    const float focal = minimum + amount * (maximum - minimum);
    if (std::abs(focal - app.liveFocalLength) > 0.5f)
    {
        app.useDefaultIntrinsics = false;
        app.lastMetricFitInferenceId = 0;
        app.liveFocalLength = focal;
        app.liveCalibration = makeDefaultCalibration(
            app.liveFrame.width, app.liveFrame.height, app.liveCameraId);
        app.liveCalibration.K.fx = focal;
        app.liveCalibration.K.fy = focal;
        app.liveCalibration.f = focal;
        app.liveCalibration.source = CalibrationSource::ManualOverride;
        rebuildLiveCloud(app);
    }
}

void setCalibrationFocalFromCursor(App& app, const UiBox& slider,
                                   float cursorX)
{
    if (slider.width <= 0.0f)
        return;
    const float maxDimension = static_cast<float>(
        std::max(1, std::max(app.imageWidth, app.imageHeight)));
    const float minimum = maxDimension * 0.35f;
    const float maximum = maxDimension * 2.2f;
    const float amount = std::max(0.0f, std::min(
        1.0f, (cursorX - slider.x) / slider.width));
    app.calibrationOptions.focalLength =
        minimum + amount * (maximum - minimum);
    recomputeCalibration(app);
}

void keyCallback(GLFWwindow* window, int key, int, int action, int mods)
{
    if (action != GLFW_PRESS)
        return;
    App& app = *static_cast<App*>(glfwGetWindowUserPointer(window));
    bool gridChanged = false;
    switch (key)
    {
    case GLFW_KEY_ESCAPE:
        glfwSetWindowShouldClose(window, GLFW_TRUE);
        break;
    case GLFW_KEY_TAB:
        app.mode = static_cast<ViewMode>((static_cast<int>(app.mode) + 1) % 4);
        app.photoOverlay = app.mode == ViewMode::PhotoCalibration;
        break;
    case GLFW_KEY_L:
        app.mode = app.mode == ViewMode::LiveReconstruction
            ? ViewMode::Free : ViewMode::LiveReconstruction;
        break;
    case GLFW_KEY_M:
        app.metricModeEnabled = !app.metricModeEnabled;
        app.lastMetricFitInferenceId = 0;
        app.liveDepthFit.model = app.metricModel;
        if (app.metricModeEnabled)
        {
            app.metricStatus = "Metric requested; add/import physical references";
            fitLiveMetricCalibration(app);
        }
        else
        {
            app.metricStatus = "Relative reconstruction (AU)";
        }
        rebuildLiveCloud(app);
        break;
    case GLFW_KEY_B:
        app.useDefaultIntrinsics = !app.useDefaultIntrinsics;
        app.lastMetricFitInferenceId = 0;
        app.metricStatus = app.useDefaultIntrinsics
            ? "Using default approximate camera intrinsics"
            : "Using compatible calibrated camera intrinsics";
        rebuildLiveCloud(app);
        break;
    case GLFW_KEY_P:
        if (app.mode == ViewMode::PhotoCalibration)
        {
            app.placingPhysicalReference = true;
            app.placingGroundReference = false;
            app.metricStatus =
                "Click a live calibration pixel for a measured depth reference";
        }
        break;
    case GLFW_KEY_H:
        if (app.mode == ViewMode::PhotoCalibration)
        {
            app.placingGroundReference = app.groundPlane.valid;
            app.placingPhysicalReference = false;
            app.metricStatus = app.groundPlane.valid
                ? "Click visible floor pixels for ground-plane constraints"
                : "Set --camera-height before adding ground-plane pixels";
        }
        break;
    case GLFW_KEY_T:
        if (app.metricModel == MetricCalibrationModel::ScaleOnly)
            app.metricModel = MetricCalibrationModel::Affine;
        else if (app.metricModel == MetricCalibrationModel::Affine)
            app.metricModel = MetricCalibrationModel::InverseDepth;
        else if (app.metricModel == MetricCalibrationModel::InverseDepth)
            app.metricModel = MetricCalibrationModel::GroundPlaneInverseDepth;
        else
            app.metricModel = MetricCalibrationModel::ScaleOnly;
        app.lastMetricFitInferenceId = 0;
        app.liveDepthFit.model = app.metricModel;
        app.metricStatus = "Selected " + metricModelName(app.metricModel) +
                           " calibration";
        fitLiveMetricCalibration(app);
        rebuildLiveCloud(app);
        break;
    case GLFW_KEY_J:
        if (app.calibration.valid)
        {
            const std::string path = "terravue_live_calibration.json";
            if (saveCalibrationJson(app.calibration, path))
                app.metricStatus = "Saved camera calibration: " + path;
            else
                app.metricStatus = "Failed to save camera calibration: " + path;
        }
        else
        {
            app.metricStatus = "Cannot save: VP calibration is invalid";
        }
        break;
    case GLFW_KEY_G: app.gridOn = !app.gridOn; break;
    case GLFW_KEY_V:
        app.invertLiveDepth = !app.invertLiveDepth;
        rebuildLiveCloud(app);
        break;
    case GLFW_KEY_E:
        toggleDepthCsvExport(app);
        break;
    case GLFW_KEY_X:
        exportMetricProducts(app);
        break;
    case GLFW_KEY_O: app.photoOverlay = !app.photoOverlay; break;
    case GLFW_KEY_R:
        app.navigation = Camera{};
        app.liveNavigation = Camera{};
        app.liveNavigation.target = {0.0f, 0.0f, -5.0f};
        app.liveNavigation.yaw = 0.0f;
        app.liveNavigation.pitch = 0.0f;
        app.liveNavigation.distance = 14.0f;
        app.originAnchor = glm::vec2(0.0f);
        break;
    case GLFW_KEY_1: app.selectedAxis = 0; break;
    case GLFW_KEY_2: app.selectedAxis = 1; break;
    case GLFW_KEY_3: app.selectedAxis = 2; break;
    case GLFW_KEY_F1: app.gridFamilies[0] = !app.gridFamilies[0]; gridChanged = true; break;
    case GLFW_KEY_F2: app.gridFamilies[1] = !app.gridFamilies[1]; gridChanged = true; break;
    case GLFW_KEY_F3: app.gridFamilies[2] = !app.gridFamilies[2]; gridChanged = true; break;
    case GLFW_KEY_C:
        if (app.mode == ViewMode::LiveReconstruction)
            beginLiveCalibration(app);
        else
        {
            app.hasVanishingPoint.fill(false);
            for (auto& family : app.segments) family.clear();
            recomputeCalibration(app);
        }
        break;
    case GLFW_KEY_N:
        enterVanishingPointNumerically(app);
        break;
    case GLFW_KEY_LEFT_BRACKET:
    case GLFW_KEY_RIGHT_BRACKET:
    {
        if (app.mode == ViewMode::LiveReconstruction)
        {
            const Calibration activeCal = activeLiveCalibration(app);
            if (app.liveFocalLength <= 1.0f)
                app.liveFocalLength = activeCal.K.fx;
            const float factor = key == GLFW_KEY_RIGHT_BRACKET ? 1.05f : 0.95f;
            app.liveFocalLength *= factor;
            app.liveCalibration = activeCal;
            app.useDefaultIntrinsics = false;
            app.lastMetricFitInferenceId = 0;
            app.liveCalibration.K.fx = app.liveFocalLength;
            app.liveCalibration.K.fy = app.liveFocalLength;
            app.liveCalibration.f = app.liveFocalLength;
            app.liveCalibration.source = CalibrationSource::ManualOverride;
            rebuildLiveCloud(app);
            break;
        }
        if (app.calibrationOptions.focalLength <= 1.0f)
            app.calibrationOptions.focalLength =
                1.2f * std::max(app.imageWidth, app.imageHeight);
        const float factor = key == GLFW_KEY_RIGHT_BRACKET ? 1.05f : 0.95f;
        app.calibrationOptions.focalLength *= factor;
        if (app.imageWidth > 0 && app.imageHeight > 0)
            recomputeCalibration(app);
        break;
    }
    case GLFW_KEY_COMMA:
        app.gridSpacing = std::min(5.0f, app.gridSpacing * 1.25f);
        gridChanged = true;
        break;
    default:
        break;
    }

    if (key == GLFW_KEY_PERIOD)
    {
        app.gridSpacing = std::max(0.25f, app.gridSpacing / 1.25f);
        gridChanged = true;
    }
    else if (key == GLFW_KEY_MINUS)
    {
        app.gridExtent = std::max(4, app.gridExtent - 2);
        gridChanged = true;
    }
    else if (key == GLFW_KEY_EQUAL)
    {
        app.gridExtent = std::min(40, app.gridExtent + 2);
        gridChanged = true;
    }
    else if (key == GLFW_KEY_U)
    {
        app.worldScale = std::max(0.1f, app.worldScale * 0.9f);
    }
    else if (key == GLFW_KEY_I)
    {
        app.worldScale = std::min(10.0f, app.worldScale * 1.1f);
    }
    else if (key == GLFW_KEY_Z)
    {
        app.freeFov = std::max(20.0f, app.freeFov - 2.0f);
    }
    else if (key == GLFW_KEY_X)
    {
        app.freeFov = std::min(100.0f, app.freeFov + 2.0f);
    }
    else if (key == GLFW_KEY_PAGE_UP)
    {
        app.originAnchor.x += 0.5f;
    }
    else if (key == GLFW_KEY_PAGE_DOWN)
    {
        app.originAnchor.x -= 0.5f;
    }
    else if (key == GLFW_KEY_HOME)
    {
        app.originAnchor.y += 0.5f;
    }
    else if (key == GLFW_KEY_END)
    {
        app.originAnchor.y -= 0.5f;
    }
    else if (key == GLFW_KEY_SEMICOLON)
    {
        app.photoOpacity = std::max(0.05f, app.photoOpacity - 0.05f);
    }
    else if (key == GLFW_KEY_APOSTROPHE)
    {
        app.photoOpacity = std::min(1.0f, app.photoOpacity + 0.05f);
    }
    else if ((mods & GLFW_MOD_CONTROL) &&
             (key == GLFW_KEY_LEFT || key == GLFW_KEY_RIGHT ||
              key == GLFW_KEY_UP || key == GLFW_KEY_DOWN))
    {
        glm::vec3& vp = app.vanishingPoints[app.selectedAxis];
        if (!app.hasVanishingPoint[app.selectedAxis])
        {
            vp = {app.imageWidth * 0.5f, app.imageHeight * 0.5f, 1.0f};
            app.hasVanishingPoint[app.selectedAxis] = true;
        }
        const float step = 10.0f;
        if (key == GLFW_KEY_LEFT) vp.x -= step;
        if (key == GLFW_KEY_RIGHT) vp.x += step;
        if (key == GLFW_KEY_UP) vp.y -= step;
        if (key == GLFW_KEY_DOWN) vp.y += step;
        recomputeCalibration(app);
    }
    else if ((mods & GLFW_MOD_SHIFT) &&
             (key == GLFW_KEY_LEFT || key == GLFW_KEY_RIGHT ||
              key == GLFW_KEY_UP || key == GLFW_KEY_DOWN))
    {
        if (!app.calibrationOptions.hasPrincipalPoint)
        {
            app.calibrationOptions.principalPoint = app.calibration.valid
                ? app.calibration.c
                : glm::vec2(app.imageWidth * 0.5f,
                            app.imageHeight * 0.5f);
            app.calibrationOptions.hasPrincipalPoint = true;
        }
        const float step = 10.0f;
        if (key == GLFW_KEY_LEFT) app.calibrationOptions.principalPoint.x -= step;
        if (key == GLFW_KEY_RIGHT) app.calibrationOptions.principalPoint.x += step;
        if (key == GLFW_KEY_UP) app.calibrationOptions.principalPoint.y -= step;
        if (key == GLFW_KEY_DOWN) app.calibrationOptions.principalPoint.y += step;
        recomputeCalibration(app);
    }
    if (gridChanged && app.renderer)
        rebuildGrid(app, *app.renderer);
}

void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods)
{
    App& app = *static_cast<App*>(glfwGetWindowUserPointer(window));
    double x = 0.0, y = 0.0;
    glfwGetCursorPos(window, &x, &y);
    app.previousMouseX = x;
    app.previousMouseY = y;

    if (action == GLFW_RELEASE)
    {
        app.uiPointerCaptured = false;
        app.draggingCalibrationFocalSlider = false;
        app.panningImage = false;
        if (button == GLFW_MOUSE_BUTTON_LEFT &&
            app.mode == ViewMode::PhotoCalibration)
        {
            if (app.drawingSegment)
            {
                int ww, wh, fw, fh;
                glfwGetWindowSize(window, &ww, &wh);
                glfwGetFramebufferSize(window, &fw, &fh);
                const Canvas canvas = canvasFor(app, fw, fh);
                const glm::vec2 end =
                    imagePoint(app, canvas, x, y, ww, wh, fw, fh);
                const glm::vec2 screenStart =
                    screenPoint(canvas, app.segmentStart);
                const glm::vec2 screenEnd = screenPoint(canvas, end);
                if (glm::length(screenEnd - screenStart) >= 6.0f)
                {
                    auto& segments = app.segments[app.selectedAxis];
                    if (segments.size() >= 32)
                        segments.erase(segments.begin());
                    segments.push_back({app.segmentStart, end});
                    estimateSelectedVanishingPoint(app);
                }
            }
            app.draggingAxis = -1;
            app.drawingSegment = false;
        }
        app.draggingFocalSlider = false;
        return;
    }
    if (action != GLFW_PRESS)
        return;

    if (app.mode == ViewMode::LiveReconstruction)
    {
        if (button != GLFW_MOUSE_BUTTON_LEFT)
            return;

        int windowWidth = 0, windowHeight = 0;
        int framebufferWidth = 0, framebufferHeight = 0;
        glfwGetWindowSize(window, &windowWidth, &windowHeight);
        glfwGetFramebufferSize(window, &framebufferWidth, &framebufferHeight);
        const float cursorX = static_cast<float>(
            x * framebufferWidth / std::max(1, windowWidth));
        const float cursorY = static_cast<float>(
            y * framebufferHeight / std::max(1, windowHeight));
        const LiveLayout layout = liveLayoutFor(
            framebufferWidth, framebufferHeight);
        if (pointInBox(layout.navLive, cursorX, cursorY))
        {
            app.uiPointerCaptured = true;
            app.mode = ViewMode::LiveReconstruction;
            return;
        }
        if (pointInBox(layout.navCalibration, cursorX, cursorY))
        {
            app.uiPointerCaptured = true;
            beginLiveCalibration(app);
            return;
        }
        if (pointInBox(layout.navGrid, cursorX, cursorY))
        {
            app.uiPointerCaptured = true;
            app.mode = ViewMode::CalibratedGrid;
            app.photoOverlay = false;
            return;
        }
        if (pointInBox(layout.csvButton, cursorX, cursorY))
        {
            app.uiPointerCaptured = true;
            toggleDepthCsvExport(app);
            return;
        }
        if (cursorX >= layout.focalSlider.x &&
            cursorX <= layout.focalSlider.x + layout.focalSlider.width &&
            cursorY >= layout.focalSlider.y - 8.0f &&
            cursorY <= layout.focalSlider.y + layout.focalSlider.height + 8.0f)
        {
            app.uiPointerCaptured = true;
            app.draggingFocalSlider = true;
            setLiveFocalFromCursor(app, layout.focalSlider, cursorX);
            return;
        }
        if (pointInBox(layout.invertButton, cursorX, cursorY))
        {
            app.uiPointerCaptured = true;
            app.invertLiveDepth = !app.invertLiveDepth;
            rebuildLiveCloud(app);
            return;
        }
        if (pointInBox(layout.cloudButton, cursorX, cursorY))
        {
            app.uiPointerCaptured = true;
            app.liveCloudOn = !app.liveCloudOn;
            return;
        }
        if (pointInBox(layout.resetButton, cursorX, cursorY))
        {
            app.uiPointerCaptured = true;
            resetLiveNavigation(app);
            return;
        }
        return;
    }

    if (app.mode != ViewMode::PhotoCalibration &&
        app.mode != ViewMode::CalibratedGrid)
        return;
    if (button == GLFW_MOUSE_BUTTON_LEFT &&
        app.mode == ViewMode::PhotoCalibration &&
        (app.placingPhysicalReference || app.placingGroundReference))
    {
        int ww = 0, wh = 0, fw = 0, fh = 0;
        glfwGetWindowSize(window, &ww, &wh);
        glfwGetFramebufferSize(window, &fw, &fh);
        const float cursorX = static_cast<float>(x * fw / std::max(1, ww));
        const float cursorY = static_cast<float>(y * fh / std::max(1, wh));
        const Canvas canvas = canvasFor(app, fw, fh);
        if (!pointInBox(editorLayoutFor(fw, fh).canvas, cursorX, cursorY))
            return;
        const glm::vec2 imagePixel =
            imagePoint(app, canvas, x, y, ww, wh, fw, fh);
        const int u = static_cast<int>(std::lround(imagePixel.x));
        const int v = static_cast<int>(std::lround(imagePixel.y));
        if (!app.calibrationImageIsLive ||
            app.liveFrame.inferenceId == 0 ||
            app.liveFrame.width != app.calibrationSnapshotWidth ||
            app.liveFrame.height != app.calibrationSnapshotHeight ||
            u < 0 || v < 0 || u >= app.calibrationSnapshotWidth ||
            v >= app.calibrationSnapshotHeight)
        {
            app.metricStatus =
                "Reference selection requires a current live-frame snapshot";
            app.placingPhysicalReference = false;
            app.placingGroundReference = false;
            return;
        }
        const std::size_t sampleIndex =
            static_cast<std::size_t>(v) * app.calibrationSnapshotWidth + u;
        if (sampleIndex >= app.calibrationSnapshotRawDepth.size())
        {
            app.metricStatus = "Snapshot has no raw TVF2 depth at selected pixel";
            app.placingPhysicalReference = false;
            app.placingGroundReference = false;
            return;
        }
        SparseReference reference;
        reference.u = u;
        reference.v = v;
        reference.rawValue = app.calibrationSnapshotRawDepth[sampleIndex];
        if (app.placingPhysicalReference)
        {
            std::cout << "Measured optical-axis depth at pixel (" << u << ", "
                      << v << ") in metres: " << std::flush;
            std::string input;
            std::getline(std::cin, input);
            double depthMeters = 0.0;
            if (!parseFiniteDouble(input, depthMeters) || depthMeters <= 0.0)
            {
                app.metricStatus = "Rejected reference: depth must be positive metres";
            }
            else
            {
                reference.depthMeters = static_cast<float>(depthMeters);
                app.physicalReferences.push_back(reference);
                app.metricStatus = "Added physical reference at pixel (" +
                    std::to_string(u) + ", " + std::to_string(v) + ")";
            }
        }
        else
        {
            reference.isGround = true;
            reference.depthMeters = 0.0f;
            app.groundReferences.push_back(reference);
            app.metricStatus = "Added ground-plane pixel at (" +
                std::to_string(u) + ", " + std::to_string(v) + ")";
        }
        app.placingPhysicalReference = false;
        app.placingGroundReference = false;
        app.lastMetricFitInferenceId = 0;
        app.metricModeEnabled = true;
        fitLiveMetricCalibration(app);
        rebuildLiveCloud(app);
        return;
    }
    if (button == GLFW_MOUSE_BUTTON_RIGHT)
    {
        if (app.mode == ViewMode::PhotoCalibration)
        {
            int ww, wh, fw, fh;
            glfwGetWindowSize(window, &ww, &wh);
            glfwGetFramebufferSize(window, &fw, &fh);
            const EditorLayout layout = editorLayoutFor(fw, fh);
            const float cursorX = static_cast<float>(
                x * fw / std::max(1, ww));
            const float cursorY = static_cast<float>(
                y * fh / std::max(1, wh));
            app.panningImage = pointInBox(
                layout.canvas, cursorX, cursorY);
        }
        return;
    }
    if (button != GLFW_MOUSE_BUTTON_LEFT)
        return;

    int ww, wh, fw, fh;
    glfwGetWindowSize(window, &ww, &wh);
    glfwGetFramebufferSize(window, &fw, &fh);
    const float cursorX = static_cast<float>(x * fw / std::max(1, ww));
    const float cursorY = static_cast<float>(y * fh / std::max(1, wh));
    const LiveLayout header = liveLayoutFor(fw, fh);
    if (pointInBox(header.navLive, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        app.mode = ViewMode::LiveReconstruction;
        return;
    }
    if (pointInBox(header.navCalibration, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        app.mode = ViewMode::PhotoCalibration;
        app.photoOverlay = true;
        return;
    }
    if (pointInBox(header.navGrid, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        app.mode = ViewMode::CalibratedGrid;
        app.photoOverlay = false;
        return;
    }
    if (pointInBox(header.csvButton, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        toggleDepthCsvExport(app);
        return;
    }

    const EditorLayout layout = editorLayoutFor(fw, fh);
    if (app.mode == ViewMode::CalibratedGrid)
    {
        const auto controlClick = [&]() {
            app.uiPointerCaptured = true;
        };
        bool gridChanged = false;
        if (pointInBox(layout.gridToggle, cursorX, cursorY))
        {
            controlClick();
            app.gridOn = !app.gridOn;
        }
        else
        {
            bool familyClicked = false;
            for (int axis = 0; axis < 3; ++axis)
            {
                if (pointInBox(layout.gridFamilies[axis], cursorX, cursorY))
                {
                    controlClick();
                    app.gridFamilies[axis] = !app.gridFamilies[axis];
                    gridChanged = true;
                    familyClicked = true;
                    break;
                }
            }
            if (!familyClicked &&
                pointInBox(layout.extentMinus, cursorX, cursorY))
            {
                controlClick();
                app.gridExtent = std::max(4, app.gridExtent - 2);
                gridChanged = true;
            }
            else if (!familyClicked &&
                     pointInBox(layout.extentPlus, cursorX, cursorY))
            {
                controlClick();
                app.gridExtent = std::min(40, app.gridExtent + 2);
                gridChanged = true;
            }
            else if (!familyClicked &&
                     pointInBox(layout.spacingMinus, cursorX, cursorY))
            {
                controlClick();
                app.gridSpacing = std::max(0.25f, app.gridSpacing / 1.25f);
                gridChanged = true;
            }
            else if (!familyClicked &&
                     pointInBox(layout.spacingPlus, cursorX, cursorY))
            {
                controlClick();
                app.gridSpacing = std::min(5.0f, app.gridSpacing * 1.25f);
                gridChanged = true;
            }
            else if (!familyClicked &&
                     pointInBox(layout.scaleMinus, cursorX, cursorY))
            {
                controlClick();
                app.worldScale = std::max(0.1f, app.worldScale * 0.9f);
            }
            else if (!familyClicked &&
                     pointInBox(layout.scalePlus, cursorX, cursorY))
            {
                controlClick();
                app.worldScale = std::min(10.0f, app.worldScale * 1.1f);
            }
            else if (!familyClicked &&
                     pointInBox(layout.gridCameraToggle, cursorX, cursorY))
            {
                controlClick();
                app.freeGridCamera = !app.freeGridCamera;
            }
            else if (!familyClicked &&
                     pointInBox(layout.gridReset, cursorX, cursorY))
            {
                controlClick();
                app.navigation = Camera{};
                app.calibratedGridDistance = 36.0f;
                app.originAnchor = glm::vec2(0.0f);
            }
        }
        if (gridChanged && app.renderer)
            rebuildGrid(app, *app.renderer);
        if (!pointInBox(layout.canvas, cursorX, cursorY))
            app.uiPointerCaptured = true;
        return;
    }

    for (int axis = 0; axis < 3; ++axis)
    {
        if (pointInBox(layout.axisButtons[axis], cursorX, cursorY))
        {
            app.uiPointerCaptured = true;
            app.selectedAxis = axis;
            return;
        }
    }
    if (pointInBox(layout.placeVpButton, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        app.placingVanishingPoint = !app.placingVanishingPoint;
        return;
    }
    if (pointInBox(layout.estimateVpButton, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        estimateSelectedVanishingPoint(app);
        return;
    }
    if (pointInBox(layout.clearVpButton, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        app.hasVanishingPoint[app.selectedAxis] = false;
        app.segments[app.selectedAxis].clear();
        recomputeCalibration(app);
        return;
    }
    if (pointInBox(layout.photoButton, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        app.photoOverlay = !app.photoOverlay;
        return;
    }
    const float sliderX = layout.focalSlider.x;
    const float sliderY = layout.focalSlider.y;
    if (cursorX >= sliderX && cursorX <= sliderX + layout.focalSlider.width &&
        cursorY >= sliderY - 8.0f && cursorY <= sliderY + 10.0f)
    {
        app.uiPointerCaptured = true;
        app.draggingCalibrationFocalSlider = true;
        setCalibrationFocalFromCursor(app, layout.focalSlider, cursorX);
        return;
    }
    const auto adjustPrincipal = [&](float dx, float dy)
    {
        if (!app.calibrationOptions.hasPrincipalPoint)
        {
            app.calibrationOptions.principalPoint = {
                app.imageWidth * 0.5f, app.imageHeight * 0.5f};
            app.calibrationOptions.hasPrincipalPoint = true;
        }
        app.calibrationOptions.principalPoint += glm::vec2(dx, dy);
        recomputeCalibration(app);
    };
    if (pointInBox(layout.cxMinus, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        adjustPrincipal(-10.0f, 0.0f);
        return;
    }
    if (pointInBox(layout.cxPlus, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        adjustPrincipal(10.0f, 0.0f);
        return;
    }
    if (pointInBox(layout.cyMinus, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        adjustPrincipal(0.0f, -10.0f);
        return;
    }
    if (pointInBox(layout.cyPlus, cursorX, cursorY))
    {
        app.uiPointerCaptured = true;
        adjustPrincipal(0.0f, 10.0f);
        return;
    }

    if (app.imageWidth <= 0 || app.imageHeight <= 0 ||
        !pointInBox(layout.canvas, cursorX, cursorY))
        return;
    const Canvas canvas = canvasFor(app, fw, fh);
    if (!pointInBox({canvas.x, canvas.top, canvas.width, canvas.height},
                    cursorX, cursorY))
        return;
    const glm::vec2 point = imagePoint(app, canvas, x, y, ww, wh, fw, fh);

    if ((mods & GLFW_MOD_SHIFT) || app.placingVanishingPoint)
    {
        app.vanishingPoints[app.selectedAxis] = {point.x, point.y, 1.0f};
        app.hasVanishingPoint[app.selectedAxis] = true;
        app.segments[app.selectedAxis].clear();
        app.placingVanishingPoint = false;
        recomputeCalibration(app);
        return;
    }

    const glm::vec2 clickScreen(
        static_cast<float>(x * fw / std::max(1, ww)),
        static_cast<float>(y * fh / std::max(1, wh)));
    float nearest = 18.0f;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (!app.hasVanishingPoint[axis] ||
            std::abs(app.vanishingPoints[axis].z) < 1e-7f)
            continue;
        const glm::vec2 marker = screenPoint(
            canvas, glm::vec2(app.vanishingPoints[axis]) /
                    app.vanishingPoints[axis].z);
        const float distance = glm::length(marker - clickScreen);
        if (distance < nearest)
        {
            nearest = distance;
            app.draggingAxis = axis;
        }
    }
    if (app.draggingAxis >= 0)
    {
        app.selectedAxis = app.draggingAxis;
        return;
    }

    app.segmentStart = point;
    app.segmentEnd = point;
    app.drawingSegment = true;
}

void cursorCallback(GLFWwindow* window, double x, double y)
{
    App& app = *static_cast<App*>(glfwGetWindowUserPointer(window));
    const double dx = x - app.previousMouseX;
    const double dy = y - app.previousMouseY;
    app.previousMouseX = x;
    app.previousMouseY = y;

    if (app.draggingCalibrationFocalSlider)
    {
        int ww = 0, wh = 0, fw = 0, fh = 0;
        glfwGetWindowSize(window, &ww, &wh);
        glfwGetFramebufferSize(window, &fw, &fh);
        const EditorLayout layout = editorLayoutFor(fw, fh);
        setCalibrationFocalFromCursor(app, layout.focalSlider,
            static_cast<float>(x * fw / std::max(1, ww)));
        return;
    }
    if (app.mode == ViewMode::LiveReconstruction &&
        app.draggingFocalSlider)
    {
        int ww = 0, wh = 0, fw = 0, fh = 0;
        glfwGetWindowSize(window, &ww, &wh);
        glfwGetFramebufferSize(window, &fw, &fh);
        const LiveLayout layout = liveLayoutFor(fw, fh);
        setLiveFocalFromCursor(app, layout.focalSlider,
            static_cast<float>(x * fw / std::max(1, ww)));
        return;
    }
    if (app.uiPointerCaptured)
        return;

    if (app.mode != ViewMode::PhotoCalibration)
    {
        if (app.mode != ViewMode::Free &&
            app.mode != ViewMode::LiveReconstruction &&
            !(app.mode == ViewMode::CalibratedGrid &&
              (app.freeGridCamera || !app.calibration.valid)))
            return;
        Camera& camera = app.mode == ViewMode::LiveReconstruction
            ? app.liveNavigation : app.navigation;
        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS)
            camera.orbit(static_cast<float>(dx) * 0.25f,
                         static_cast<float>(dy) * 0.25f);
        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS)
            camera.pan(-static_cast<float>(dx) * camera.distance * 0.002f,
                       static_cast<float>(dy) * camera.distance * 0.002f);
        return;
    }

    if (app.panningImage)
    {
        int ww, wh, fw, fh;
        glfwGetWindowSize(window, &ww, &wh);
        glfwGetFramebufferSize(window, &fw, &fh);
        app.imagePan += glm::vec2(
            static_cast<float>(dx * fw / std::max(1, ww)),
            static_cast<float>(dy * fh / std::max(1, wh)));
    }
    if (app.draggingAxis >= 0)
    {
        int ww, wh, fw, fh;
        glfwGetWindowSize(window, &ww, &wh);
        glfwGetFramebufferSize(window, &fw, &fh);
        const glm::vec2 point = imagePoint(
            app, canvasFor(app, fw, fh), x, y, ww, wh, fw, fh);
        app.vanishingPoints[app.draggingAxis] = {point.x, point.y, 1.0f};
        app.hasVanishingPoint[app.draggingAxis] = true;
        recomputeCalibration(app);
    }
    else if (app.drawingSegment)
    {
        int ww, wh, fw, fh;
        glfwGetWindowSize(window, &ww, &wh);
        glfwGetFramebufferSize(window, &fw, &fh);
        const glm::vec2 point = imagePoint(
            app, canvasFor(app, fw, fh), x, y, ww, wh, fw, fh);
        app.segmentEnd = point;
    }
}

void scrollCallback(GLFWwindow* window, double, double amount)
{
    App& app = *static_cast<App*>(glfwGetWindowUserPointer(window));
    if (app.mode == ViewMode::PhotoCalibration ||
        app.mode == ViewMode::CalibratedGrid)
    {
        int ww = 0, wh = 0, fw = 0, fh = 0;
        glfwGetWindowSize(window, &ww, &wh);
        glfwGetFramebufferSize(window, &fw, &fh);
        double x = 0.0, y = 0.0;
        glfwGetCursorPos(window, &x, &y);
        const float cursorX = static_cast<float>(x * fw / std::max(1, ww));
        const float cursorY = static_cast<float>(y * fh / std::max(1, wh));
        if (!pointInBox(editorLayoutFor(fw, fh).canvas, cursorX, cursorY))
            return;
    }
    if (app.mode == ViewMode::Free ||
        app.mode == ViewMode::LiveReconstruction ||
        (app.mode == ViewMode::CalibratedGrid &&
         (app.freeGridCamera || !app.calibration.valid)))
    {
        Camera& camera = app.mode == ViewMode::LiveReconstruction
            ? app.liveNavigation : app.navigation;
        camera.zoom(static_cast<float>(-amount) * 0.12f);
        return;
    }
    if (app.mode == ViewMode::CalibratedGrid)
    {
        app.calibratedGridDistance = std::max(5.0f, std::min(150.0f,
            app.calibratedGridDistance *
                std::exp(static_cast<float>(-amount) * 0.12f)));
        return;
    }

    int ww, wh, fw, fh;
    glfwGetWindowSize(window, &ww, &wh);
    glfwGetFramebufferSize(window, &fw, &fh);
    const Canvas before = canvasFor(app, fw, fh);
    double x = 0.0, y = 0.0;
    glfwGetCursorPos(window, &x, &y);
    const glm::vec2 anchor = imagePoint(app, before, x, y, ww, wh, fw, fh);
    app.imageZoom = std::max(0.2f, std::min(8.0f,
        app.imageZoom * std::exp(static_cast<float>(amount) * 0.12f)));
    const UiBox area = imageAreaFor(app, fw, fh);
    const float newScale = std::min(
        area.width / std::max(1, app.imageWidth),
        area.height / std::max(1, app.imageHeight)) *
        0.88f * app.imageZoom;
    const glm::vec2 cursor(
        static_cast<float>(x * fw / std::max(1, ww)),
        static_cast<float>(y * fh / std::max(1, wh)));
    app.imagePan = cursor - glm::vec2(
        area.x + (area.width - app.imageWidth * newScale) * 0.5f,
        area.y + (area.height - app.imageHeight * newScale) * 0.5f) -
        anchor * newScale;
}

void processFreeNavigation(App& app, float deltaTime)
{
    if (app.mode != ViewMode::Free &&
        app.mode != ViewMode::LiveReconstruction &&
        !(app.mode == ViewMode::CalibratedGrid &&
          (app.freeGridCamera || !app.calibration.valid)))
        return;
    Camera& camera = app.mode == ViewMode::LiveReconstruction
        ? app.liveNavigation : app.navigation;
    const float speed = camera.distance * 0.65f * deltaTime;
    const auto down = [&](int key) {
        return glfwGetKey(app.window, key) == GLFW_PRESS;
    };
    camera.pan(speed * (static_cast<int>(down(GLFW_KEY_D)) -
                        static_cast<int>(down(GLFW_KEY_A))),
               speed * (static_cast<int>(down(GLFW_KEY_E)) -
                        static_cast<int>(down(GLFW_KEY_Q))));
    camera.zoom(speed * (
        static_cast<int>(down(GLFW_KEY_S)) -
        static_cast<int>(down(GLFW_KEY_W))) /
        std::max(1.0f, camera.distance));
    const float rotation = 65.0f * deltaTime;
    camera.orbit(
        rotation * (static_cast<int>(down(GLFW_KEY_RIGHT)) -
                    static_cast<int>(down(GLFW_KEY_LEFT))),
        rotation * (static_cast<int>(down(GLFW_KEY_UP)) -
                    static_cast<int>(down(GLFW_KEY_DOWN))));
}

std::vector<float> makeOverlayLines(const App& app, const Canvas& canvas,
                                    const glm::vec2* currentEnd)
{
    std::vector<float> vertices;
    const glm::vec3 colors[] = {
        {0.32f, 0.62f, 1.0f}, {1.0f, 0.30f, 0.82f}, {0.28f, 0.88f, 0.58f}};
    const auto add = [&](const glm::vec2& a, const glm::vec2& b,
                         const glm::vec3& color)
    {
        const glm::vec2 p = screenPoint(canvas, a);
        const glm::vec2 q = screenPoint(canvas, b);
        vertices.insert(vertices.end(), {p.x,p.y,0,color.r,color.g,color.b,
                                         q.x,q.y,0,color.r,color.g,color.b});
    };

    for (int axis = 0; axis < 3; ++axis)
    {
        for (const auto& segment : app.segments[axis])
            add(segment[0], segment[1], colors[axis]);
    }
    if (app.drawingSegment && currentEnd)
        add(app.segmentStart, *currentEnd, colors[app.selectedAxis]);

    for (int axis = 0; axis < 3; ++axis)
    {
        if (!app.hasVanishingPoint[axis] ||
            std::abs(app.vanishingPoints[axis].z) < 1e-7f)
            continue;
        const glm::vec2 point = glm::vec2(app.vanishingPoints[axis]) /
                                app.vanishingPoints[axis].z;
        const glm::vec2 p = screenPoint(canvas, point);
        const float radius = 8.0f;
        const glm::vec3 color = colors[axis];
        vertices.insert(vertices.end(), {
            p.x-radius,p.y,0,color.r,color.g,color.b, p.x+radius,p.y,0,color.r,color.g,color.b,
            p.x,p.y-radius,0,color.r,color.g,color.b, p.x,p.y+radius,0,color.r,color.g,color.b,
            p.x-radius*.6f,p.y-radius*.6f,0,color.r,color.g,color.b,
            p.x+radius*.6f,p.y+radius*.6f,0,color.r,color.g,color.b,
            p.x-radius*.6f,p.y+radius*.6f,0,color.r,color.g,color.b,
            p.x+radius*.6f,p.y-radius*.6f,0,color.r,color.g,color.b});
    }
    return vertices;
}

std::string modeName(ViewMode mode)
{
    switch (mode)
    {
    case ViewMode::Free: return "FREE NAVIGATION";
    case ViewMode::PhotoCalibration: return "PHOTO CALIBRATION";
    case ViewMode::CalibratedGrid: return "CALIBRATED GRID ONLY";
    case ViewMode::LiveReconstruction: return "LIVE DEPTH RECONSTRUCTION";
    }
    return "UNKNOWN";
}

void updateWindowTitle(App& app)
{
    std::string title = "TerraVue | " + modeName(app.mode);
    if (app.mode == ViewMode::LiveReconstruction)
    {
        title += " | " + app.liveFeed.status();
        if (app.hasLiveFrame)
            title += " | " + std::to_string(
                app.liveFrame.framesPerSecond) + " DEPTH FPS";
    }
    if (title != app.windowTitle)
    {
        app.windowTitle = title;
        glfwSetWindowTitle(app.window, title.c_str());
    }
}

std::vector<std::string> hudLines(const App& app)
{
    std::vector<std::string> lines;
    lines.push_back(modeName(app.mode) + " | GRID " +
        (app.gridOn ? "ON" : "OFF") + " | EXTENT " +
        std::to_string(app.gridExtent) + " | STEP " +
        std::to_string(app.gridSpacing));
    if (app.mode == ViewMode::Free)
    {
        lines.push_back("LMB ORBIT  RMB PAN  W A S D Q E MOVE  WHEEL ZOOM");
        lines.push_back("TAB MODES  F1 F2 F3 FAMILIES  Z X FOV  G GRID  R RESET");
        lines.push_back("COMMA/DOT DENSITY  MINUS/EQUAL EXTENT  U/I SCALE  ESC EXIT");
    }
    else if (app.mode == ViewMode::LiveReconstruction)
    {
        const std::string connection = app.hasLiveFrame
            ? "STREAMING" : app.liveFeed.status();
        lines.push_back("DEPTH WORKER: " + connection);
        if (app.hasLiveFrame)
        {
            const size_t center = static_cast<size_t>(app.liveFrame.height / 2) *
                app.liveFrame.width + app.liveFrame.width / 2;
            const RelativeDepthOptions options = liveDepthOptions(app);
            lines.push_back("DEPTH ANYTHING V2 SMALL CPU | " +
                std::to_string(app.liveFrame.framesPerSecond) + " FPS | " +
                std::to_string(app.liveFrame.inferenceMilliseconds) + " MS");
            lines.push_back("CENTER Z " + std::to_string(
                scaledDepthFromProximity(
                    app.liveFrame.proximity[center], options)) +
                " AU | FOCAL " + std::to_string(app.liveFocalLength) +
                " PX | " + (app.invertLiveDepth ? "INVERTED" : "NORMAL"));
        }
        else
        {
            lines.push_back("WAITING FOR WEBCAM FRAME AND DEPTH MODEL");
        }
        lines.push_back("RGB LEFT TOP | RELATIVE DEPTH LEFT BOTTOM | POINT CLOUD RIGHT");
        lines.push_back("LMB ORBIT RMB PAN WHEEL ZOOM  [/] FOCAL  V DEPTH POLARITY");
        lines.push_back("E CSV SCALED DEPTH TO FILE  L LIVE/FREE  TAB ALL VIEWS  ESC EXIT");
    }
    else
    {
        const std::string status = app.calibration.valid
            ? "CALIBRATED RESID " +
                std::to_string(app.calibration.orthogonalityResidualDegrees) + " DEG"
            : "CALIBRATION INVALID: " + app.calibration.status;
        lines.push_back(status);
        lines.push_back(std::string("VP AXIS ") + "XYZ"[app.selectedAxis] +
            " | LMB DRAG LINES | SHIFT CLICK VP | CTRL ARROWS VP");
        lines.push_back("N NUMERIC VP  1/2/3 AXIS  [/] FOCAL  SHIFT ARROWS PRINCIPAL");
        lines.push_back("RMB PAN PHOTO  WHEEL ZOOM  O PHOTO  ;/' OPACITY  TAB MODE");
    }
    return lines;
}
}

int main(int argc, char** argv)
{
    CommandLine commandLine;
    try
    {
        commandLine = parseCommandLine(argc, argv);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n'
                  << "Usage: GRID_GL.exe [image.jpg|image.png] [--no-image] "
                  << "[--live] "
                  << "[--focal px] [--principal cx cy] "
                  << "[--vp-x x y w] [--vp-y x y w] [--vp-z x y w] "
                  << "[--camera-id id] [--camera-height metres] "
                  << "[--metric-model scale|affine|inverse|ground-scale|ground-inverse] "
                  << "[--references file.csv|file.json]\n";
        return 2;
    }

    glfwSetErrorCallback(glfwError);
    if (!glfwInit())
    {
        std::cerr << "GLFW initialization failed.\n";
        return 1;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);

    App app;
    app.liveCameraId = commandLine.cameraId;
    app.logRepeatedFrames = commandLine.logRepeatedFrames;
    app.cameraHeightMeters = commandLine.cameraHeightMeters;
    app.metricModel = commandLine.metricModelName.empty()
        ? MetricCalibrationModel::InverseDepth
        : parseMetricModel(commandLine.metricModelName);
    app.liveDepthFit.model = app.metricModel;
    app.liveDepthFit.units = "m";
    app.metricModeEnabled = !commandLine.metricModelName.empty() ||
                            !commandLine.referencesPath.empty();
    if (app.metricModeEnabled)
        app.metricStatus = "Metric requested; awaiting valid references";
    if (!commandLine.referencesPath.empty())
    {
        try
        {
            const std::vector<SparseReference> references =
                loadMetricReferences(commandLine.referencesPath);
            for (const SparseReference& reference : references)
            {
                if (reference.isGround)
                    app.groundReferences.push_back(reference);
                else
                    app.physicalReferences.push_back(reference);
            }
            std::cout << "Loaded " << app.physicalReferences.size()
                      << " physical and " << app.groundReferences.size()
                      << " ground reference(s).\n";
        }
        catch (const std::exception& error)
        {
            std::cerr << error.what() << '\n';
            return 2;
        }
    }
    app.photoCameraId = commandLine.loadImage
        ? ("photo:" + commandLine.imagePath) : commandLine.cameraId;
    app.calibrationOptions = commandLine.calibrationOptions;
    app.calibrationOptions.cameraId = app.photoCameraId;
    app.vanishingPoints = commandLine.vanishingPoints;
    app.hasVanishingPoint = commandLine.hasVanishingPoint;
    if (commandLine.cameraHeightMeters > 0.0f)
    {
        app.groundPlane.normalCv = {0.0f, 1.0f, 0.0f};
        app.groundPlane.d0 = -commandLine.cameraHeightMeters;
        app.groundPlane.valid = true;
    }
    if (!commandLine.calibJsonPath.empty())
    {
        Calibration loaded;
        std::string err;
        if (loadCalibrationJson(commandLine.calibJsonPath, loaded, err))
        {
            std::string compatReason;
            if (canApplyCalibrationToCamera(loaded, app.liveCameraId,
                                            std::max(1, loaded.imageWidth),
                                            std::max(1, loaded.imageHeight),
                                            compatReason))
            {
                app.liveCalibration = loaded;
                app.liveFocalLength = loaded.K.fx;
                std::cout << "Loaded calibration JSON (" << calibrationSourceName(loaded.source)
                          << ") for camera '" << app.liveCameraId << "' fx=" << loaded.K.fx << '\n';
            }
            else
            {
                std::cerr << "Rejected calibration JSON: " << compatReason << '\n';
            }
        }
        else
        {
            std::cerr << err << '\n';
        }
    }
    app.mode = commandLine.startLive
        ? ViewMode::LiveReconstruction : ViewMode::Free;
    app.liveNavigation.target = {0.0f, 0.0f, -5.0f};
    app.liveNavigation.yaw = 0.0f;
    app.liveNavigation.pitch = 0.0f;
    app.liveNavigation.distance = 14.0f;
    app.window = glfwCreateWindow(1280, 800, "TerraVue | Free 3D Grid", nullptr, nullptr);
    if (!app.window)
    {
        std::cerr << "GLFW window creation failed.\n";
        glfwTerminate();
        return 1;
    }
    glfwSetWindowSizeLimits(app.window, 960, 700,
                            GLFW_DONT_CARE, GLFW_DONT_CARE);
    glfwMakeContextCurrent(app.window);
    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress)))
    {
        std::cerr << "GLAD could not load OpenGL functions.\n";
        glfwDestroyWindow(app.window);
        glfwTerminate();
        return 1;
    }
    glfwSwapInterval(1);
    glfwSetWindowUserPointer(app.window, &app);
    glfwSetKeyCallback(app.window, keyCallback);
    glfwSetMouseButtonCallback(app.window, mouseButtonCallback);
    glfwSetCursorPosCallback(app.window, cursorCallback);
    glfwSetScrollCallback(app.window, scrollCallback);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_MULTISAMPLE);

    int framebufferWidth = 0, framebufferHeight = 0;
    glfwGetFramebufferSize(app.window, &framebufferWidth, &framebufferHeight);
    glViewport(0, 0, framebufferWidth, framebufferHeight);

    int result = 0;
    Renderer renderer;
    app.renderer = &renderer;
    try
    {
        renderer.init();
        renderer.setGrid(createGrid(app.gridExtent, app.gridSpacing));
        if (commandLine.loadImage)
        {
            std::ifstream input(commandLine.imagePath, std::ios::binary);
            if (input)
                app.imageTexture = loadImage(commandLine.imagePath.c_str(),
                                             app.imageWidth, app.imageHeight);
            else
                std::cerr << "Image not found: " << commandLine.imagePath
                          << " (continuing in free-grid mode).\n";
        }
        if (!app.imageTexture)
            std::cout << "No image loaded; free 3D grid is ready.\n";
        recomputeCalibration(app);
        if (!app.liveFeed.start(commandLine.liveHost, commandLine.livePort))
            std::cerr << "Live feed could not start: "
                      << app.liveFeed.status() << '\n';

        double lastTime = glfwGetTime();
        while (!glfwWindowShouldClose(app.window))
        {
            const double now = glfwGetTime();
            const float deltaTime = static_cast<float>(
                std::min(0.1, std::max(0.0, now - lastTime)));
            lastTime = now;
            processFreeNavigation(app, deltaTime);
            glfwGetFramebufferSize(app.window, &framebufferWidth, &framebufferHeight);
            if (framebufferWidth <= 0 || framebufferHeight <= 0)
            {
                glfwWaitEvents();
                continue;
            }

            app.liveFeed.update();
            LiveFrame latestFrame;
            if (app.liveFeed.takeLatest(latestFrame))
            {
                app.liveFrame = std::move(latestFrame);
                app.hasLiveFrame = true;
                if (app.liveFrame.rawIsMetricDepth)
                    app.metricModeEnabled = true;
                renderer.updateLiveFrame(
                    app.liveFrame.width, app.liveFrame.height,
                    app.liveFrame.bgr.data(), app.liveFrame.proximity.data(),
                    app.liveFrame.inferenceId, app.liveFrame.captureTimestampMs,
                    app.liveFrame.inferenceTimestampMs);
                rebuildLiveCloud(app);
                writeDepthCsvFrame(app);
            }
            updateWindowTitle(app);

            glViewport(0, 0, framebufferWidth, framebufferHeight);
            glClearColor(0.025f, 0.035f, 0.055f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            const bool canvasMode =
                app.mode == ViewMode::PhotoCalibration ||
                app.mode == ViewMode::CalibratedGrid;
            const Canvas canvas = canvasFor(app, framebufferWidth, framebufferHeight);
            const bool showPhoto =
                                   app.mode == ViewMode::PhotoCalibration &&
                                   app.photoOverlay &&
                                   app.imageTexture != 0;

            if (app.mode == ViewMode::LiveReconstruction)
            {
                drawLivePanels(app, renderer, framebufferWidth, framebufferHeight);
            }
            else if (canvasMode)
            {
                const UiBox clip = imageAreaFor(
                    app, framebufferWidth, framebufferHeight);
                glEnable(GL_SCISSOR_TEST);
                glScissor(static_cast<int>(std::floor(clip.x)),
                    framebufferHeight - static_cast<int>(
                        std::ceil(clip.y + clip.height)),
                    static_cast<int>(std::ceil(clip.width)),
                    static_cast<int>(std::ceil(clip.height)));
                const int viewportX = static_cast<int>(std::floor(canvas.x));
                const int viewportTop = static_cast<int>(std::floor(canvas.top));
                const int viewportWidth = std::max(1, static_cast<int>(std::ceil(canvas.width)));
                const int viewportHeight = std::max(1, static_cast<int>(std::ceil(canvas.height)));
                glViewport(viewportX, framebufferHeight - viewportTop - viewportHeight,
                           viewportWidth, viewportHeight);
                if (showPhoto)
                {
                    glDisable(GL_DEPTH_TEST);
                    glEnable(GL_BLEND);
                    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
                    renderer.image(app.imageTexture, app.photoOpacity);
                    glDisable(GL_BLEND);
                    glClear(GL_DEPTH_BUFFER_BIT);
                }

                if (app.gridOn &&
                    (app.calibration.valid ||
                     app.mode == ViewMode::CalibratedGrid))
                {
                    glm::mat4 projection;
                    glm::mat4 view(1.0f);
                    if (app.calibration.valid &&
                        !(app.mode == ViewMode::CalibratedGrid &&
                          app.freeGridCamera))
                    {
                        projection = calibratedProjection(
                            app.calibration, static_cast<float>(app.imageWidth),
                            static_cast<float>(app.imageHeight));
                        view = glm::mat4(app.calibration.R);
                        view[3] = glm::vec4(
                            0.0f, 0.0f, -app.calibratedGridDistance, 1.0f);
                    }
                    else
                    {
                        projection = glm::perspective(
                            glm::radians(app.freeFov),
                            canvas.width / std::max(1.0f, canvas.height),
                            0.05f, 1000.0f);
                        view = app.navigation.view();
                    }
                    const glm::mat4 model = glm::translate(
                        glm::mat4(1.0f), glm::vec3(app.originAnchor, 0.0f)) *
                        glm::scale(glm::mat4(1.0f), glm::vec3(app.worldScale));
                    glEnable(GL_DEPTH_TEST);
                    renderer.grid(projection * view * model);
                }
                if (app.mode == ViewMode::PhotoCalibration)
                {
                    glDisable(GL_DEPTH_TEST);
                    glViewport(0, 0, framebufferWidth, framebufferHeight);
                    const glm::mat4 screen = glm::ortho(
                        0.0f, static_cast<float>(framebufferWidth),
                        static_cast<float>(framebufferHeight), 0.0f, -1.0f, 1.0f);
                    const glm::vec2* pending = app.drawingSegment
                        ? &app.segmentEnd : nullptr;
                    renderer.lines(makeOverlayLines(app, canvas, pending), screen);
                }
                glDisable(GL_SCISSOR_TEST);
            }
            else
            {
                if (app.gridOn)
                {
                    const glm::mat4 projection = glm::perspective(
                        glm::radians(app.freeFov),
                        static_cast<float>(framebufferWidth) / framebufferHeight,
                        0.05f, 1000.0f);
                    const glm::mat4 model = glm::translate(
                        glm::mat4(1.0f), glm::vec3(app.originAnchor, 0.0f)) *
                        glm::scale(glm::mat4(1.0f), glm::vec3(app.worldScale));
                    renderer.grid(projection * app.navigation.view() * model);
                }
            }

            glViewport(0, 0, framebufferWidth, framebufferHeight);
            if (app.mode == ViewMode::LiveReconstruction)
                drawLiveDashboard(app, renderer,
                                  framebufferWidth, framebufferHeight);
            else if (app.mode == ViewMode::PhotoCalibration ||
                     app.mode == ViewMode::CalibratedGrid)
                drawEditorDashboard(app, renderer,
                                    framebufferWidth, framebufferHeight);
            else
                renderer.hud(hudLines(app),
                             framebufferWidth, framebufferHeight);
            glfwSwapBuffers(app.window);
            glfwPollEvents();
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "TerraVue runtime error: " << error.what() << '\n';
        result = 1;
    }

    app.liveFeed.stop();
    if (app.depthCsv.is_open())
        app.depthCsv.close();
    if (app.imageTexture)
        glDeleteTextures(1, &app.imageTexture);
    renderer.destroy();
    glfwDestroyWindow(app.window);
    glfwTerminate();
    return result;
}
