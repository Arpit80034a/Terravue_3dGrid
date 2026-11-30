
#pragma once

#include <vector>

// Each vertex stores:
// x, y, z, red, green, blue
struct BuildingMesh {
    std::vector<float> vertices;
};

BuildingMesh createBuilding();
