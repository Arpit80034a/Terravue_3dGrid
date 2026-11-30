#pragma once
#include <glm/glm.hpp>
struct Camera {glm::vec3 target{0,2,0};float yaw=35,pitch=25,distance=25;glm::vec3 eye()const;glm::mat4 view()const;void orbit(float x,float y);void pan(float x,float y);void zoom(float x);};
