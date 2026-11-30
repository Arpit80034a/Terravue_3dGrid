#include "camera.h"
#include <glm/gtc/matrix_transform.hpp>
#include <cmath>
glm::vec3 Camera::eye()const{float a=glm::radians(yaw),b=glm::radians(pitch);return target+distance*glm::vec3(std::cos(b)*std::sin(a),std::sin(b),std::cos(b)*std::cos(a));}
glm::mat4 Camera::view()const{return glm::lookAt(eye(),target,glm::vec3(0,1,0));}
void Camera::orbit(float x,float y){yaw+=x;pitch=glm::clamp(pitch+y,-89.f,89.f);}
void Camera::pan(float x,float y){auto f=glm::normalize(target-eye()),r=glm::normalize(glm::cross(f,glm::vec3(0,1,0))),u=glm::cross(r,f);target+=r*x+u*y;}
void Camera::zoom(float x){distance=glm::clamp(distance*std::exp(x),.5f,200.f);}
