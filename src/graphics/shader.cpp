#include "shader.h"
#include <glad/glad.h>
#include <stdexcept>
unsigned makeProgram(const char* vs,const char* fs){auto compile=[](GLenum t,const char* s){unsigned a=glCreateShader(t);glShaderSource(a,1,&s,nullptr);glCompileShader(a);int ok;glGetShaderiv(a,GL_COMPILE_STATUS,&ok);if(!ok){char log[2048];glGetShaderInfoLog(a,2048,nullptr,log);throw std::runtime_error(log);}return a;};auto a=compile(GL_VERTEX_SHADER,vs),b=compile(GL_FRAGMENT_SHADER,fs);auto p=glCreateProgram();glAttachShader(p,a);glAttachShader(p,b);glLinkProgram(p);glDeleteShader(a);glDeleteShader(b);int ok;glGetProgramiv(p,GL_LINK_STATUS,&ok);if(!ok){char log[2048];glGetProgramInfoLog(p,2048,nullptr,log);throw std::runtime_error(log);}return p;}
