
cmake_minimum_required(VERSION 3.20)

project(GRID_GL LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(CTest)

set(DEPS_DIR "${PROJECT_SOURCE_DIR}/dependencies")

# Application source files
add_executable(GRID_GL

    src/main.cpp
    src/glad.c

    # Geometry
    src/geometry/grid.cpp
    src/geometry/depth.cpp
    src/geometry/reference_io.cpp

    # Live camera/depth stream
    src/utils/live_feed.cpp

    # Graphics
    src/graphics/camera.cpp
    src/graphics/renderer.cpp
    src/graphics/shader.cpp

    # Camera calibration
    src/calibration/perspective.cpp

    # Image loading
    src/utils/image_loader.cpp
)

# Include directories
target_include_directories(GRID_GL PRIVATE
    "${DEPS_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

# GLFW static library
set(GLFW_LIBRARY
    "${DEPS_DIR}/lib/libglfw3.a"
)

if(NOT EXISTS "${GLFW_LIBRARY}")
    message(FATAL_ERROR
        "GLFW library not found: ${GLFW_LIBRARY}"
    )
endif()

# Link libraries
target_link_libraries(GRID_GL PRIVATE
    "${GLFW_LIBRARY}"
    opengl32
    gdi32
    user32
    shell32
    ws2_32
)

if(BUILD_TESTING)
    add_executable(terravue_geometry_tests
        tests/geometry_tests.cpp
        src/calibration/perspective.cpp
        src/geometry/grid.cpp
        src/geometry/depth.cpp
        src/geometry/reference_io.cpp
    )
    target_include_directories(terravue_geometry_tests PRIVATE
        "${DEPS_DIR}/include"
        "${PROJECT_SOURCE_DIR}/src"
    )
    add_test(NAME terravue_geometry_tests COMMAND terravue_geometry_tests)

    add_executable(terravue_live_feed_tests
        tests/live_feed_integration_tests.cpp
        src/calibration/perspective.cpp
        src/geometry/depth.cpp
        src/geometry/reference_io.cpp
        src/utils/live_feed.cpp
    )
    target_include_directories(terravue_live_feed_tests PRIVATE
        "${DEPS_DIR}/include"
        "${PROJECT_SOURCE_DIR}/src"
    )
    target_link_libraries(terravue_live_feed_tests PRIVATE ws2_32)
    add_test(NAME terravue_live_feed_tests COMMAND terravue_live_feed_tests)
endif()
