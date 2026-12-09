#pragma once

#include "geometry/depth.h"

#include <string>
#include <vector>

std::vector<SparseReference> loadMetricReferences(const std::string& path);
