
#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

// --------------------------------------------------
// Window
// --------------------------------------------------

const int WINDOW_WIDTH = 1280;
const int WINDOW_HEIGHT = 800;

// --------------------------------------------------
// Camera state
// --------------------------------------------------

glm::vec3 cameraPosition(8.0f, 7.0f, 12.0f);
glm::vec3 cameraTarget(0.0f, 0.0f, 0.0f);

float yaw = -125.0f;
float pitch = -25.0f;

float fov = 55.0f;

bool leftDragging = false;
bool rightDragging = false;

bool vanishingPointMode = false;
bool vKeyPreviouslyDown = false;

double lastMouseX = 0.0;
double lastMouseY = 0.0;

float deltaTime = 0.0f;
float lastFrame = 0.0f;

// Selected screen-space vanishing point
glm::vec2 selectedVP(-1.0f, -1.0f);

// --------------------------------------------------
// Camera helpers
// --------------------------------------------------

glm::vec3 cameraFront()
{
    float y = glm::radians(yaw);
    float p = glm::radians(pitch);

    return glm::normalize(glm::vec3(
        cos(p) * cos(y),
        sin(p),
        cos(p) * sin(y)
    ));
}

glm::vec3 cameraRight()
{
    return glm::normalize(
        glm::cross(cameraFront(), glm::vec3(0, 1, 0))
    );
}

glm::vec3 cameraUp()
{
    return glm::normalize(
        glm::cross(cameraRight(), cameraFront())
    );
}

void resetCamera()
{
    cameraPosition = glm::vec3(8.0f, 7.0f, 12.0f);
    yaw = -125.0f;
    pitch = -25.0f;
    fov = 55.0f;
    selectedVP = glm::vec2(-1.0f);
}

// --------------------------------------------------
// Mouse controls
// --------------------------------------------------

void mouseButtonCallback(
    GLFWwindow* window,
    int button,
    int action,
    int mods
)
{
    if (button == GLFW_MOUSE_BUTTON_LEFT)
    {
        if (action == GLFW_PRESS)
        {
            glfwGetCursorPos(
                window, &lastMouseX, &lastMouseY
            );

            if (vanishingPointMode)
            {
                int width, height;
                glfwGetFramebufferSize(
                    window, &width, &height
                );

                int winW, winH;
                glfwGetWindowSize(
                    window, &winW, &winH
                );

                if (winW > 0 && winH > 0)
                {
                    selectedVP = glm::vec2(
                        static_cast<float>(
                            lastMouseX * width / winW
                        ),
                        static_cast<float>(
                            lastMouseY * height / winH
                        )
                    );
                }
            }
            else
            {
                leftDragging = true;
            }
        }
        else if (action == GLFW_RELEASE)
        {
            leftDragging = false;
        }
    }

    if (button == GLFW_MOUSE_BUTTON_RIGHT)
    {
        if (action == GLFW_PRESS)
        {
            rightDragging = true;
            glfwGetCursorPos(
                window, &lastMouseX, &lastMouseY
            );
        }
        else if (action == GLFW_RELEASE)
        {
            rightDragging = false;
        }
    }
}

void cursorPositionCallback(
    GLFWwindow* window,
    double xpos,
    double ypos
)
{
    double dx = xpos - lastMouseX;
    double dy = ypos - lastMouseY;

    lastMouseX = xpos;
    lastMouseY = ypos;

    if (leftDragging)
    {
        yaw += static_cast<float>(dx) * 0.18f;
        pitch -= static_cast<float>(dy) * 0.18f;

        pitch = glm::clamp(pitch, -89.0f, 89.0f);
    }

    if (rightDragging)
    {
        float panSpeed =
            glm::length(cameraPosition - cameraTarget)
            * 0.0015f;

        cameraPosition -=
            cameraRight() * static_cast<float>(dx)
            * panSpeed;

        cameraPosition +=
            cameraUp() * static_cast<float>(dy)
            * panSpeed;
    }
}

void scrollCallback(
    GLFWwindow* window,
    double xoffset,
    double yoffset
)
{
    float zoomSpeed = 0.9f;

    cameraPosition +=
        cameraFront()
        * static_cast<float>(yoffset)
        * zoomSpeed;
}

// --------------------------------------------------
// Keyboard controls
// --------------------------------------------------

void processInput(GLFWwindow* window)
{
    if (glfwGetKey(window, GLFW_KEY_ESCAPE)
        == GLFW_PRESS)
    {
        glfwSetWindowShouldClose(window, true);
    }

    float speed = 6.0f * deltaTime;

    if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT)
        == GLFW_PRESS)
    {
        speed *= 3.0f;
    }

    glm::vec3 front = cameraFront();
    glm::vec3 right = cameraRight();

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        cameraPosition += front * speed;

    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        cameraPosition -= front * speed;

    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        cameraPosition -= right * speed;

    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        cameraPosition += right * speed;

    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
        cameraPosition.y -= speed;

    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
        cameraPosition.y += speed;

    float rotationSpeed = 65.0f * deltaTime;

    if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)
        yaw -= rotationSpeed;

    if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS)
        yaw += rotationSpeed;

    if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)
        pitch += rotationSpeed;

    if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)
        pitch -= rotationSpeed;

    pitch = glm::clamp(pitch, -89.0f, 89.0f);

    if (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS)
        resetCamera();

    bool vDown =
        glfwGetKey(window, GLFW_KEY_V) == GLFW_PRESS;

    if (vDown && !vKeyPreviouslyDown)
    {
        vanishingPointMode = !vanishingPointMode;

        std::cout
            << "VP selection mode: "
            << (vanishingPointMode ? "ON" : "OFF")
            << std::endl;
    }

    vKeyPreviouslyDown = vDown;
}

// --------------------------------------------------
// Shaders
// --------------------------------------------------

const char* vertexShaderSource = R"(
#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

out vec3 vColor;

uniform mat4 view;
uniform mat4 projection;

void main()
{
    vColor = aColor;

    gl_Position =
        projection * view * vec4(aPos, 1.0);
}
)";

const char* fragmentShaderSource = R"(
#version 330 core

in vec3 vColor;
out vec4 FragColor;

void main()
{
    FragColor = vec4(vColor, 1.0);
}
)";

unsigned int compileShader(
    GLenum type,
    const char* source
)
{
    unsigned int shader = glCreateShader(type);

    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    int success;
    char log[1024];

    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);

    if (!success)
    {
        glGetShaderInfoLog(
            shader, 1024, nullptr, log
        );

        std::cerr << log << std::endl;
    }

    return shader;
}

// --------------------------------------------------
// Grid geometry
// --------------------------------------------------

void addLine(
    std::vector<float>& vertices,
    glm::vec3 a,
    glm::vec3 b,
    glm::vec3 color
)
{
    for (glm::vec3 p : {a, b})
    {
        vertices.push_back(p.x);
        vertices.push_back(p.y);
        vertices.push_back(p.z);

        vertices.push_back(color.r);
        vertices.push_back(color.g);
        vertices.push_back(color.b);
    }
}

std::vector<float> createGrid()
{
    std::vector<float> vertices;

    const int GRID_SIZE = 100;
    const float STEP = 1.0f;

    glm::vec3 minorColor(0.30f, 0.18f, 0.38f);
    glm::vec3 majorColor(0.72f, 0.28f, 0.75f);

    glm::vec3 xAxis(0.95f, 0.30f, 0.35f);
    glm::vec3 zAxis(0.25f, 0.65f, 0.95f);

    for (int i = -GRID_SIZE; i <= GRID_SIZE; ++i)
    {
        float p = i * STEP;

        glm::vec3 color =
            (i % 10 == 0) ? majorColor : minorColor;

        // Lines parallel to Z
        addLine(
            vertices,
            glm::vec3(p, 0.0f, -GRID_SIZE * STEP),
            glm::vec3(p, 0.0f,  GRID_SIZE * STEP),
            color
        );

        // Lines parallel to X
        addLine(
            vertices,
            glm::vec3(-GRID_SIZE * STEP, 0.0f, p),
            glm::vec3( GRID_SIZE * STEP, 0.0f, p),
            color
        );
    }

    // World X axis
    addLine(
        vertices,
        glm::vec3(-100, 0.01f, 0),
        glm::vec3( 100, 0.01f, 0),
        xAxis
    );

    // World Z axis
    addLine(
        vertices,
        glm::vec3(0, 0.01f, -100),
        glm::vec3(0, 0.01f,  100),
        zAxis
    );

    return vertices;
}

// --------------------------------------------------
// Vanishing point alignment
// --------------------------------------------------

// Align the projected world +Z direction to the
// selected screen position by changing camera yaw
// and pitch.
//
// Assumes a symmetric perspective projection,
// with the camera's current position fixed.

void alignVanishingPoint(int fbWidth, int fbHeight)
{
    if (selectedVP.x < 0.0f ||
        selectedVP.y < 0.0f ||
        fbWidth <= 0 || fbHeight <= 0)
    {
        return;
    }

    float aspect =
        static_cast<float>(fbWidth) / fbHeight;

    float tanHalfFov =
        tan(glm::radians(fov) * 0.5f);

    // Screen coordinates to normalized camera ray
    float nx =
        2.0f * selectedVP.x / fbWidth - 1.0f;

    float ny =
        1.0f - 2.0f * selectedVP.y / fbHeight;

    glm::vec3 desiredCameraRay = glm::normalize(
        glm::vec3(
            nx * aspect * tanHalfFov,
            ny * tanHalfFov,
            -1.0f
        )
    );

    // We want the world +Z axis to project along
    // this camera-space direction.
    //
    // Numerically search yaw/pitch for the closest
    // alignment, initialized from the current view.

    glm::vec3 worldDirection(0, 0, 1);

    float bestYaw = yaw;
    float bestPitch = pitch;
    float bestError = 1e9f;

    for (int iy = -180; iy <= 180; iy += 2)
    {
        float candidateYaw = static_cast<float>(iy);

        for (int ip = -85; ip <= 85; ip += 2)
        {
            float candidatePitch = static_cast<float>(ip);

            float yr = glm::radians(candidateYaw);
            float pr = glm::radians(candidatePitch);

            glm::vec3 front(
                cos(pr) * cos(yr),
                sin(pr),
                cos(pr) * sin(yr)
            );

            glm::vec3 right = glm::normalize(
                glm::cross(front, glm::vec3(0,1,0))
            );

            glm::vec3 up = glm::normalize(
                glm::cross(right, front)
            );

            glm::vec3 projected(
                glm::dot(worldDirection, right),
                glm::dot(worldDirection, up),
                -glm::dot(worldDirection, front)
            );

            // Only use directions in front of camera
            if (projected.z >= -0.001f)
                continue;

            projected = glm::normalize(projected);

            float error = glm::length(
                projected - desiredCameraRay
            );

            if (error < bestError)
            {
                bestError = error;
                bestYaw = candidateYaw;
                bestPitch = candidatePitch;
            }
        }
    }

    yaw = bestYaw;
    pitch = bestPitch;

    std::cout
        << "VP aligned: yaw=" << yaw
        << ", pitch=" << pitch
        << ", error=" << bestError
        << std::endl;
}

// --------------------------------------------------
// Main
// --------------------------------------------------

int main()
{
    if (!glfwInit())
    {
        std::cerr << "GLFW initialization failed\n";
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,
                   GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(
        WINDOW_WIDTH,
        WINDOW_HEIGHT,
        "GRID_GL - Interactive Perspective Grid",
        nullptr,
        nullptr
    );

    if (!window)
    {
        std::cerr << "Window creation failed\n";
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);

    if (!gladLoadGLLoader(
        (GLADloadproc)glfwGetProcAddress))
    {
        std::cerr << "GLAD initialization failed\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return -1;
    }

    glfwSetCursorPosCallback(
        window, cursorPositionCallback
    );

    glfwSetMouseButtonCallback(
        window, mouseButtonCallback
    );

    glfwSetScrollCallback(
        window, scrollCallback
    );

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_MULTISAMPLE);

    int initialW, initialH;
    glfwGetFramebufferSize(
        window, &initialW, &initialH
    );
    glViewport(0, 0, initialW, initialH);

    // Compile shaders
    unsigned int vs = compileShader(
        GL_VERTEX_SHADER, vertexShaderSource
    );

    unsigned int fs = compileShader(
        GL_FRAGMENT_SHADER, fragmentShaderSource
    );

    unsigned int program = glCreateProgram();

    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);

    int linked = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);

    if (!linked)
    {
        char log[1024];
        glGetProgramInfoLog(program, 1024, nullptr, log);
        std::cerr << "Shader link error:\n"
                  << log << std::endl;
    }

    glDeleteShader(vs);
    glDeleteShader(fs);

    // Create grid
    std::vector<float> grid = createGrid();

    unsigned int VAO, VBO;

    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);

    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);

    glBufferData(
        GL_ARRAY_BUFFER,
        grid.size() * sizeof(float),
        grid.data(),
        GL_STATIC_DRAW
    );

    glVertexAttribPointer(
        0, 3, GL_FLOAT, GL_FALSE,
        6 * sizeof(float), (void*)0
    );
    glEnableVertexAttribArray(0);

    glVertexAttribPointer(
        1, 3, GL_FLOAT, GL_FALSE,
        6 * sizeof(float),
        (void*)(3 * sizeof(float))
    );
    glEnableVertexAttribArray(1);

    glBindVertexArray(0);

    int vertexCount =
        static_cast<int>(grid.size() / 6);

    float lastTime = static_cast<float>(glfwGetTime());

    bool previousClickSelection = false;

    while (!glfwWindowShouldClose(window))
    {
        float currentTime =
            static_cast<float>(glfwGetTime());

        deltaTime = currentTime - lastTime;
        lastTime = currentTime;

        processInput(window);

        int fbW, fbH;
        glfwGetFramebufferSize(window, &fbW, &fbH);

        if (fbW == 0 || fbH == 0)
        {
            glfwPollEvents();
            continue;
        }

        // Apply selected VP once, then clear it
        if (vanishingPointMode &&
            selectedVP.x >= 0.0f)
        {
            alignVanishingPoint(fbW, fbH);
            selectedVP = glm::vec2(-1.0f);
        }

        glViewport(0, 0, fbW, fbH);

        glClearColor(0.035f, 0.04f, 0.055f, 1.0f);

        glClear(
            GL_COLOR_BUFFER_BIT |
            GL_DEPTH_BUFFER_BIT
        );

        glm::mat4 view = glm::lookAt(
            cameraPosition,
            cameraPosition + cameraFront(),
            glm::vec3(0, 1, 0)
        );

        glm::mat4 projection = glm::perspective(
            glm::radians(fov),
            static_cast<float>(fbW) / fbH,
            0.05f,
            500.0f
        );

        glUseProgram(program);

        glUniformMatrix4fv(
            glGetUniformLocation(program, "view"),
            1, GL_FALSE, glm::value_ptr(view)
        );

        glUniformMatrix4fv(
            glGetUniformLocation(program, "projection"),
            1, GL_FALSE, glm::value_ptr(projection)
        );

        glBindVertexArray(VAO);

        glDrawArrays(
            GL_LINES,
            0,
            vertexCount
        );

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glDeleteVertexArrays(1, &VAO);
    glDeleteBuffers(1, &VBO);
    glDeleteProgram(program);

    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}
