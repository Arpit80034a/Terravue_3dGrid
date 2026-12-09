#include "renderer.h"

#include "shader.h"
#include <glad/glad.h>
#include <glm/gtc/type_ptr.hpp>
#include <array>
#include <algorithm>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace
{
void addUiVertex(std::vector<float>& vertices, float x, float y,
                 const glm::vec4& color)
{
    vertices.insert(vertices.end(), {x, y, color.r, color.g, color.b, color.a});
}

void addTextVertex(std::vector<float>& vertices, float x, float y,
                   float u, float v, const glm::vec4& color)
{
    vertices.insert(vertices.end(), {
        x, y, u, v, color.r, color.g, color.b, color.a
    });
}

void appendRectangle(std::vector<float>& vertices, float x, float y,
                     float width, float height, const glm::vec4& color)
{
    addUiVertex(vertices, x, y, color);
    addUiVertex(vertices, x + width, y, color);
    addUiVertex(vertices, x + width, y + height, color);
    addUiVertex(vertices, x, y, color);
    addUiVertex(vertices, x + width, y + height, color);
    addUiVertex(vertices, x, y + height, color);
}
}

void Renderer::init()
{
    constexpr int cellWidth = 32;
    constexpr int cellHeight = 32;
    constexpr int columns = 16;
    constexpr int rows = 6;
    constexpr int atlasWidth = cellWidth * columns;
    constexpr int atlasHeight = cellHeight * rows;
    BITMAPINFO bitmapInfo{};
    bitmapInfo.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bitmapInfo.bmiHeader.biWidth = atlasWidth;
    bitmapInfo.bmiHeader.biHeight = -atlasHeight;
    bitmapInfo.bmiHeader.biPlanes = 1;
    bitmapInfo.bmiHeader.biBitCount = 32;
    bitmapInfo.bmiHeader.biCompression = BI_RGB;

    HDC device = CreateCompatibleDC(nullptr);
    if (!device)
        throw std::runtime_error("Could not create the UI font device context.");
    void* bitmapPixels = nullptr;
    HBITMAP bitmap = CreateDIBSection(
        device, &bitmapInfo, DIB_RGB_COLORS, &bitmapPixels, nullptr, 0);
    if (!bitmap || !bitmapPixels)
    {
        DeleteDC(device);
        throw std::runtime_error("Could not create the UI font atlas bitmap.");
    }
    HGDIOBJ oldBitmap = SelectObject(device, bitmap);
    std::fill_n(static_cast<std::uint8_t*>(bitmapPixels),
                static_cast<std::size_t>(atlasWidth) * atlasHeight * 4, 0);
    HFONT font = CreateFontA(
        -18, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, ANSI_CHARSET,
        OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
        VARIABLE_PITCH, "Segoe UI");
    if (!font)
    {
        SelectObject(device, oldBitmap);
        DeleteObject(bitmap);
        DeleteDC(device);
        throw std::runtime_error("Could not create the UI font.");
    }
    HGDIOBJ oldFont = SelectObject(device, font);
    SetBkMode(device, TRANSPARENT);
    SetTextColor(device, RGB(255, 255, 255));
    TEXTMETRICA textMetrics{};
    if (!GetTextMetricsA(device, &textMetrics))
    {
        SelectObject(device, oldFont);
        DeleteObject(font);
        SelectObject(device, oldBitmap);
        DeleteObject(bitmap);
        DeleteDC(device);
        throw std::runtime_error("Could not read the UI font metrics.");
    }
    fontHeight = static_cast<float>(textMetrics.tmHeight);
    for (int code = 32; code <= 126; ++code)
    {
        const int index = code - 32;
        const int x = (index % columns) * cellWidth;
        const int y = (index / columns) * cellHeight;
        const char character = static_cast<char>(code);
        SIZE extent{};
        if (!GetTextExtentPoint32A(device, &character, 1, &extent))
            continue;
        TextOutA(device, x + 2, y + 3, &character, 1);
        const int glyphWidth = static_cast<int>(extent.cx);
        FontGlyph& glyph = fontGlyphs[static_cast<std::size_t>(index)];
        glyph.u0 = static_cast<float>(x + 1) / atlasWidth;
        glyph.v0 = static_cast<float>(y) / atlasHeight;
        glyph.u1 = static_cast<float>(
            x + std::max(3, glyphWidth + 3)) / atlasWidth;
        glyph.v1 = static_cast<float>(y + cellHeight - 2) / atlasHeight;
        glyph.width = static_cast<float>(std::max(2, glyphWidth + 2));
        glyph.advance = static_cast<float>(std::max(3, glyphWidth + 1));
    }

    std::vector<std::uint8_t> alpha(
        static_cast<std::size_t>(atlasWidth) * atlasHeight);
    const auto* source = static_cast<const std::uint8_t*>(bitmapPixels);
    for (std::size_t pixel = 0; pixel < alpha.size(); ++pixel)
    {
        const std::size_t offset = pixel * 4;
        alpha[pixel] = std::max(source[offset],
            std::max(source[offset + 1], source[offset + 2]));
    }
    SelectObject(device, oldFont);
    DeleteObject(font);
    SelectObject(device, oldBitmap);
    DeleteObject(bitmap);
    DeleteDC(device);

    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glGenVertexArrays(1, &lineVao);
    glGenBuffers(1, &lineVbo);
    glGenVertexArrays(1, &uiVao);
    glGenBuffers(1, &uiVbo);
    glGenVertexArrays(1, &textVao);
    glGenBuffers(1, &textVbo);
    glGenVertexArrays(1, &pointVao);
    glGenBuffers(1, &pointVbo);
    glGenTextures(1, &liveRgbTexture);
    glGenTextures(1, &liveDepthTexture);
    glGenTextures(1, &fontTexture);

    program = makeProgram(
        "#version 330 core\n"
        "layout(location=0) in vec3 p; layout(location=1) in vec3 c;"
        "out vec3 C; uniform mat4 M;"
        "void main(){C=c;gl_Position=M*vec4(p,1);}",
        "#version 330 core\n"
        "in vec3 C;out vec4 F;void main(){F=vec4(C,1);}");
    imageProgram = makeProgram(
        "#version 330 core\n"
        "out vec2 uv;void main(){vec2 p=vec2((gl_VertexID<<1)&2,"
        "gl_VertexID&2);uv=vec2(p.x,1-p.y);gl_Position=vec4(p*2-1,0,1);}",
        "#version 330 core\n"
        "in vec2 uv;out vec4 F;uniform sampler2D tex;uniform float opacity;"
        "uniform int depthPalette;uniform int invertDepth;"
        "void main(){vec3 c=texture(tex,uv).rgb;"
        "if(depthPalette!=0){float t=c.r;if(invertDepth!=0)t=1.0-t;"
        "c=vec3(clamp(1.5-abs(4.0*t-3.0),0.0,1.0),"
        "clamp(1.5-abs(4.0*t-2.0),0.0,1.0),"
        "clamp(1.5-abs(4.0*t-1.0),0.0,1.0));}"
        "F=vec4(c,opacity);}");
    uiProgram = makeProgram(
        "#version 330 core\n"
        "layout(location=0) in vec2 p;layout(location=1) in vec4 c;"
        "out vec4 C;uniform vec2 resolution;"
        "void main(){C=c;vec2 q=vec2(2*p.x/resolution.x-1,"
        "1-2*p.y/resolution.y);gl_Position=vec4(q,0,1);gl_PointSize=2.2;}",
        "#version 330 core\n"
        "in vec4 C;out vec4 F;void main(){F=C;}");
    textProgram = makeProgram(
        "#version 330 core\n"
        "layout(location=0) in vec2 p;layout(location=1) in vec2 t;"
        "layout(location=2) in vec4 c;out vec2 uv;out vec4 C;"
        "uniform vec2 resolution;"
        "void main(){uv=t;C=c;vec2 q=vec2(2*p.x/resolution.x-1,"
        "1-2*p.y/resolution.y);gl_Position=vec4(q,0,1);}",
        "#version 330 core\n"
        "in vec2 uv;in vec4 C;out vec4 F;uniform sampler2D atlas;"
        "void main(){float a=texture(atlas,uv).r;F=vec4(C.rgb,C.a*a);}");
    pointProgram = makeProgram(
        "#version 330 core\n"
        "layout(location=0) in vec3 p;layout(location=1) in vec3 c;"
        "out vec3 C;uniform mat4 M;"
        "void main(){C=c;gl_Position=M*vec4(p,1);gl_PointSize=2.0;}",
        "#version 330 core\n"
        "in vec3 C;out vec4 F;void main(){F=vec4(C,1);}");

    for (unsigned texture : {liveRgbTexture, liveDepthTexture})
    {
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    glBindTexture(GL_TEXTURE_2D, fontTexture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, atlasWidth, atlasHeight, 0,
                 GL_RED, GL_UNSIGNED_BYTE, alpha.data());
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
}

void Renderer::setGrid(const std::vector<float>& vertices)
{
    gridVertexCount = static_cast<int>(vertices.size() / 6);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float),
                 vertices.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), nullptr);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float),
                          reinterpret_cast<void*>(3 * sizeof(float)));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);
}

void Renderer::grid(const glm::mat4& matrix)
{
    glUseProgram(program);
    glUniformMatrix4fv(glGetUniformLocation(program, "M"), 1, GL_FALSE,
                       glm::value_ptr(matrix));
    glBindVertexArray(vao);
    glDrawArrays(GL_LINES, 0, gridVertexCount);
}

void Renderer::lines(const std::vector<float>& vertices, const glm::mat4& matrix)
{
    if (vertices.empty())
        return;
    glUseProgram(program);
    glUniformMatrix4fv(glGetUniformLocation(program, "M"), 1, GL_FALSE,
                       glm::value_ptr(matrix));
    glBindVertexArray(lineVao);
    glBindBuffer(GL_ARRAY_BUFFER, lineVbo);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float),
                 vertices.data(), GL_STREAM_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), nullptr);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float),
                          reinterpret_cast<void*>(3 * sizeof(float)));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(vertices.size() / 6));
}

void Renderer::image(unsigned texture, float opacity, bool depthPalette,
                     bool invertDepth)
{
    if (!texture)
        return;
    glUseProgram(imageProgram);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture);
    glUniform1i(glGetUniformLocation(imageProgram, "tex"), 0);
    glUniform1f(glGetUniformLocation(imageProgram, "opacity"),
                std::max(0.0f, std::min(opacity, 1.0f)));
    glUniform1i(glGetUniformLocation(imageProgram, "depthPalette"),
                depthPalette ? 1 : 0);
    glUniform1i(glGetUniformLocation(imageProgram, "invertDepth"),
                invertDepth ? 1 : 0);
    glBindVertexArray(lineVao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

void Renderer::updateLiveFrame(int width, int height,
                               const std::uint8_t* bgr,
                               const std::uint8_t* proximity,
                               std::uint64_t inferenceId,
                               double captureTimestampMs,
                               double inferenceTimestampMs)
{
    if (width <= 0 || height <= 0 || !bgr || !proximity)
        return;
    liveInferenceId = inferenceId;
    liveCaptureTimestampMs = captureTimestampMs;
    liveInferenceTimestampMs = inferenceTimestampMs;
    glBindTexture(GL_TEXTURE_2D, liveRgbTexture);
    if (width != liveWidth || height != liveHeight)
    {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, width, height, 0,
                     GL_BGR, GL_UNSIGNED_BYTE, bgr);
        glBindTexture(GL_TEXTURE_2D, liveDepthTexture);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, width, height, 0,
                     GL_RED, GL_UNSIGNED_BYTE, proximity);
        liveWidth = width;
        liveHeight = height;
    }
    else
    {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height,
                        GL_BGR, GL_UNSIGNED_BYTE, bgr);
        glBindTexture(GL_TEXTURE_2D, liveDepthTexture);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height,
                        GL_RED, GL_UNSIGNED_BYTE, proximity);
    }
}

void Renderer::setPointCloud(const std::vector<float>& vertices)
{
    pointVertexCount = static_cast<int>(vertices.size() / 6);
    glBindVertexArray(pointVao);
    glBindBuffer(GL_ARRAY_BUFFER, pointVbo);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float),
                 vertices.data(), GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), nullptr);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float),
                          reinterpret_cast<void*>(3 * sizeof(float)));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);
}

void Renderer::points(const glm::mat4& matrix)
{
    if (pointVertexCount <= 0)
        return;
    glUseProgram(pointProgram);
    glUniformMatrix4fv(glGetUniformLocation(pointProgram, "M"), 1, GL_FALSE,
                       glm::value_ptr(matrix));
    glEnable(GL_PROGRAM_POINT_SIZE);
    glBindVertexArray(pointVao);
    glDrawArrays(GL_POINTS, 0, pointVertexCount);
}

void Renderer::hud(const std::vector<std::string>& text, int width, int height)
{
    if (text.empty() || width <= 0 || height <= 0)
        return;

    const float size = 14.0f;
    const float lineHeight = 22.0f;
    float panelWidth = 0.0f;
    for (const std::string& line : text)
        panelWidth = std::max(panelWidth,
            static_cast<float>(line.size()) * size * 0.62f);
    const float x = 18.0f, y = 18.0f;
    const float panelHeight = 20.0f + lineHeight * text.size();
    beginUi(width, height);
    uiRect(x, y, std::min(panelWidth + 32.0f, width - 36.0f),
           panelHeight, glm::vec4(0.035f, 0.055f, 0.085f, 0.94f));
    uiRect(x, y, 3.0f, panelHeight, glm::vec4(0.20f, 0.78f, 0.72f, 1.0f));
    for (std::size_t row = 0; row < text.size(); ++row)
        uiText(x + 14.0f, y + 10.0f + row * lineHeight,
               text[row], size, glm::vec4(0.83f, 0.88f, 0.95f, 1.0f));
    endUi();
}

void Renderer::beginUi(int width, int height)
{
    uiWidth = width;
    uiHeight = height;
    uiVertices.clear();
    textVertices.clear();
}

void Renderer::uiRect(float x, float y, float width, float height,
                      const glm::vec4& color)
{
    if (width <= 0.0f || height <= 0.0f)
        return;
    appendRectangle(uiVertices, x, y, width, height, color);
}

void Renderer::uiText(float x, float y, const std::string& text, float size,
                      const glm::vec4& color)
{
    const float scale = size * 1.15f / std::max(1.0f, fontHeight);
    float cursorX = x;
    const float textHeight = fontHeight * scale;
    for (unsigned char character : text)
    {
        if (character < 32 || character > 126)
            character = '?';
        const FontGlyph& glyph = fontGlyphs[character - 32];
        const float glyphWidth = glyph.width * scale;
        const float x1 = cursorX + glyphWidth;
        const float y1 = y + textHeight;
        addTextVertex(textVertices, cursorX, y,
                      glyph.u0, glyph.v0, color);
        addTextVertex(textVertices, x1, y,
                      glyph.u1, glyph.v0, color);
        addTextVertex(textVertices, x1, y1,
                      glyph.u1, glyph.v1, color);
        addTextVertex(textVertices, cursorX, y,
                      glyph.u0, glyph.v0, color);
        addTextVertex(textVertices, x1, y1,
                      glyph.u1, glyph.v1, color);
        addTextVertex(textVertices, cursorX, y1,
                      glyph.u0, glyph.v1, color);
        cursorX += glyph.advance * scale;
    }
}

void Renderer::endUi()
{
    if (uiWidth <= 0 || uiHeight <= 0)
        return;
    const GLboolean depthEnabled = glIsEnabled(GL_DEPTH_TEST);
    const GLboolean blendEnabled = glIsEnabled(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    if (!uiVertices.empty())
    {
        glBindVertexArray(uiVao);
        glBindBuffer(GL_ARRAY_BUFFER, uiVbo);
        glBufferData(GL_ARRAY_BUFFER, uiVertices.size() * sizeof(float),
                     uiVertices.data(), GL_STREAM_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 6 * sizeof(float), nullptr);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 6 * sizeof(float),
                              reinterpret_cast<void*>(2 * sizeof(float)));
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glUseProgram(uiProgram);
        glUniform2f(glGetUniformLocation(uiProgram, "resolution"),
                    static_cast<float>(uiWidth), static_cast<float>(uiHeight));
        glDrawArrays(GL_TRIANGLES, 0,
                     static_cast<GLsizei>(uiVertices.size() / 6));
    }
    if (!textVertices.empty())
    {
        glBindVertexArray(textVao);
        glBindBuffer(GL_ARRAY_BUFFER, textVbo);
        glBufferData(GL_ARRAY_BUFFER, textVertices.size() * sizeof(float),
                     textVertices.data(), GL_STREAM_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float), nullptr);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float),
                              reinterpret_cast<void*>(2 * sizeof(float)));
        glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, 8 * sizeof(float),
                              reinterpret_cast<void*>(4 * sizeof(float)));
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glEnableVertexAttribArray(2);
        glUseProgram(textProgram);
        glUniform2f(glGetUniformLocation(textProgram, "resolution"),
                    static_cast<float>(uiWidth), static_cast<float>(uiHeight));
        glUniform1i(glGetUniformLocation(textProgram, "atlas"), 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, fontTexture);
        glDrawArrays(GL_TRIANGLES, 0,
                     static_cast<GLsizei>(textVertices.size() / 8));
    }
    if (!blendEnabled)
        glDisable(GL_BLEND);
    if (depthEnabled)
        glEnable(GL_DEPTH_TEST);
}

void Renderer::destroy()
{
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &lineVbo);
    glDeleteBuffers(1, &uiVbo);
    glDeleteBuffers(1, &textVbo);
    glDeleteBuffers(1, &pointVbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteVertexArrays(1, &lineVao);
    glDeleteVertexArrays(1, &uiVao);
    glDeleteVertexArrays(1, &textVao);
    glDeleteVertexArrays(1, &pointVao);
    glDeleteProgram(program);
    glDeleteProgram(imageProgram);
    glDeleteProgram(uiProgram);
    glDeleteProgram(textProgram);
    glDeleteProgram(pointProgram);
    glDeleteTextures(1, &liveRgbTexture);
    glDeleteTextures(1, &liveDepthTexture);
    glDeleteTextures(1, &fontTexture);
}
