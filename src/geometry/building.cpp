
#include "building.h"

#include <glm/glm.hpp>

using glm::vec3;

// Add one colored vertex
static void addVertex(
    BuildingMesh& mesh,
    const vec3& p,
    const vec3& color
) {
    mesh.vertices.insert(
        mesh.vertices.end(),
        {p.x, p.y, p.z, color.r, color.g, color.b}
    );
}

// Add a rectangular face made of two triangles
static void addQuad(
    BuildingMesh& mesh,
    vec3 a, vec3 b, vec3 c, vec3 d,
    vec3 color
) {
    addVertex(mesh, a, color);
    addVertex(mesh, b, color);
    addVertex(mesh, c, color);

    addVertex(mesh, a, color);
    addVertex(mesh, c, color);
    addVertex(mesh, d, color);
}

// Add a complete rectangular prism
static void addBox(
    BuildingMesh& mesh,
    vec3 minP,
    vec3 maxP,
    vec3 color
) {
    float x0 = minP.x, y0 = minP.y, z0 = minP.z;
    float x1 = maxP.x, y1 = maxP.y, z1 = maxP.z;

    vec3 front = color;
    vec3 back  = color * 0.70f;
    vec3 left  = color * 0.78f;
    vec3 right = color * 0.88f;
    vec3 top   = color * 1.15f;
    vec3 bottom = color * 0.55f;

    // Front (+Z)
    addQuad(mesh,
        {x0,y0,z1}, {x1,y0,z1},
        {x1,y1,z1}, {x0,y1,z1},
        front);

    // Back (-Z)
    addQuad(mesh,
        {x1,y0,z0}, {x0,y0,z0},
        {x0,y1,z0}, {x1,y1,z0},
        back);

    // Left (-X)
    addQuad(mesh,
        {x0,y0,z0}, {x0,y0,z1},
        {x0,y1,z1}, {x0,y1,z0},
        left);

    // Right (+X)
    addQuad(mesh,
        {x1,y0,z1}, {x1,y0,z0},
        {x1,y1,z0}, {x1,y1,z1},
        right);

    // Top (+Y)
    addQuad(mesh,
        {x0,y1,z1}, {x1,y1,z1},
        {x1,y1,z0}, {x0,y1,z0},
        top);

    // Bottom (-Y)
    addQuad(mesh,
        {x0,y0,z0}, {x1,y0,z0},
        {x1,y0,z1}, {x0,y0,z1},
        bottom);
}

BuildingMesh createBuilding()
{
    BuildingMesh mesh;

    const vec3 concrete(0.58f, 0.60f, 0.63f);
    const vec3 darkFrame(0.12f, 0.15f, 0.20f);
    const vec3 glass(0.16f, 0.36f, 0.50f);
    const vec3 roof(0.32f, 0.35f, 0.39f);

    const int floors = 6;
    const int columns = 5;

    const float width = 8.0f;
    const float depth = 5.0f;
    const float floorHeight = 1.2f;
    const float height = floors * floorHeight;

    // Main building mass
    addBox(mesh,
        {-width/2, 0.0f, -depth/2},
        { width/2, height, depth/2},
        concrete * 0.75f);

    // Front and back glass facade panels
    for (int floor = 0; floor < floors; ++floor)
    {
        float y0 = floor * floorHeight + 0.18f;
        float y1 = (floor + 1) * floorHeight - 0.18f;

        for (int col = 0; col < columns; ++col)
        {
            float cellW = width / columns;
            float x0 = -width/2 + col * cellW + 0.12f;
            float x1 = -width/2 + (col+1) * cellW - 0.12f;

            // Front glass
            addBox(mesh,
                {x0, y0, depth/2 + 0.012f},
                {x1, y1, depth/2 + 0.035f},
                glass);

            // Back glass
            addBox(mesh,
                {x0, y0, -depth/2 - 0.035f},
                {x1, y1, -depth/2 - 0.012f},
                glass);
        }
    }

    // Side glass facade panels
    for (int floor = 0; floor < floors; ++floor)
    {
        float y0 = floor * floorHeight + 0.18f;
        float y1 = (floor + 1) * floorHeight - 0.18f;

        for (int col = 0; col < 3; ++col)
        {
            float cellD = depth / 3.0f;
            float z0 = -depth/2 + col * cellD + 0.12f;
            float z1 = -depth/2 + (col+1) * cellD - 0.12f;

            addBox(mesh,
                {width/2 + 0.012f, y0, z0},
                {width/2 + 0.035f, y1, z1},
                glass);

            addBox(mesh,
                {-width/2 - 0.035f, y0, z0},
                {-width/2 - 0.012f, y1, z1},
                glass);
        }
    }

    // Horizontal concrete floor bands
    for (int floor = 0; floor <= floors; ++floor)
    {
        float y = floor * floorHeight;

        addBox(mesh,
            {-width/2 - 0.08f, y - 0.08f, -depth/2 - 0.08f},
            { width/2 + 0.08f, y + 0.08f,  depth/2 + 0.08f},
            concrete);
    }

    // Front vertical supports
    for (int col = 0; col <= columns; ++col)
    {
        float x = -width/2 + col * width / columns;

        addBox(mesh,
            {x - 0.07f, 0.0f, depth/2 + 0.04f},
            {x + 0.07f, height, depth/2 + 0.12f},
            darkFrame);
    }

    // Roof
    addBox(mesh,
        {-width/2 - 0.15f, height, -depth/2 - 0.15f},
        { width/2 + 0.15f, height + 0.25f, depth/2 + 0.15f},
        roof);

    // Ground platform
    addBox(mesh,
        {-6.5f, -0.25f, -5.0f},
        { 6.5f, -0.05f, 5.0f},
        vec3(0.28f, 0.30f, 0.32f));

    return mesh;
}
