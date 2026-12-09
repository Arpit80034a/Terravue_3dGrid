#pragma once

#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct FontGlyph
{
    float u0 = 0.0f;
    float v0 = 0.0f;
    float u1 = 0.0f;
    float v1 = 0.0f;
    float width = 0.0f;
    float advance = 0.0f;
};

struct Renderer
{
    unsigned vao = 0, vbo = 0, lineVao = 0, lineVbo = 0;
    unsigned uiVao = 0, uiVbo = 0;
    unsigned textVao = 0, textVbo = 0, fontTexture = 0;
    unsigned pointVao = 0, pointVbo = 0;
    unsigned liveRgbTexture = 0, liveDepthTexture = 0;
    unsigned program = 0, imageProgram = 0, uiProgram = 0;
    unsigned textProgram = 0, pointProgram = 0;
    int gridVertexCount = 0;
    int pointVertexCount = 0;
    int liveWidth = 0, liveHeight = 0;
    std::uint64_t liveInferenceId = 0;
    double liveCaptureTimestampMs = 0.0;
    double liveInferenceTimestampMs = 0.0;
    float fontHeight = 20.0f;
    std::array<FontGlyph, 95> fontGlyphs{};
    std::vector<float> uiVertices;
    std::vector<float> textVertices;
    int uiWidth = 0, uiHeight = 0;

    void init();
    void setGrid(const std::vector<float>& vertices);
    void grid(const glm::mat4& matrix);
    void lines(const std::vector<float>& vertices, const glm::mat4& matrix);
    void image(unsigned texture, float opacity = 1.0f,
               bool depthPalette = false, bool invertDepth = false);
    void updateLiveFrame(int width, int height,
                         const std::uint8_t* bgr, const std::uint8_t* proximity,
                         std::uint64_t inferenceId, double captureTimestampMs,
                         double inferenceTimestampMs);
    void setPointCloud(const std::vector<float>& vertices);
    void points(const glm::mat4& matrix);
    void hud(const std::vector<std::string>& lines, int width, int height);
    void beginUi(int width, int height);
    void uiRect(float x, float y, float width, float height,
                const glm::vec4& color);
    void uiText(float x, float y, const std::string& text, float size,
                const glm::vec4& color);
    void endUi();
    void destroy();
};
