#include "ParticleRenderer.h"

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <string.h>

#include <GL/glew.h>
#include <iostream>
#include <string>
#include <fstream>
#include <sstream>
#include <glm/gtc/type_ptr.hpp>

// CUDA kernel host function implemented in particle_kernel.cu
// devPtr: device pointer to PBO memory (uchar4 per pixel)
// invPV: pointer to 16 floats (column-major) equal to inverse(pvMatrix)
extern "C" void launchVolumeFromPBO(void* devPtr, int width, int height, const float* invPV);

namespace {
    static GLuint compileShader(GLenum type, const char* src) {
        GLuint s = glCreateShader(type);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            GLint len = 0;
            glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
            std::string log(len, '\0');
            glGetShaderInfoLog(s, len, nullptr, &log[0]);
            std::cerr << "Shader compile error: " << log << "\n";
            glDeleteShader(s);
            return 0;
        }
        return s;
    }

    static GLuint createProgram(const char* vsSrc, const char* fsSrc) {
        GLuint vs = compileShader(GL_VERTEX_SHADER, vsSrc);
        if (!vs) return 0;
        GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsSrc);
        if (!fs) {
            glDeleteShader(vs);
            return 0;
        }
        GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        // bind attribute locations for fullscreen quad
        glBindAttribLocation(prog, 0, "inPos");
        glBindAttribLocation(prog, 1, "inUV");
        glLinkProgram(prog);

        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            GLint len = 0;
            glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
            std::string log(len, '\0');
            glGetProgramInfoLog(prog, len, nullptr, &log[0]);
            std::cerr << "Program link error: " << log << "\n";
            glDeleteProgram(prog);
            prog = 0;
        }

        glDeleteShader(vs);
        glDeleteShader(fs);
        return prog;
    }

    static std::string readFile(const std::string& path) {
        std::ifstream ifs(path, std::ios::in | std::ios::binary);
        if (!ifs) {
            return {};
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        return ss.str();
    }
}

ParticleRenderer::ParticleRenderer(int numParticles)
    : numParticles_(numParticles) {
}

ParticleRenderer::~ParticleRenderer() {
    cleanup();
}

bool ParticleRenderer::init() {
    // --- create fullscreen quad (pos.xy, uv.xy) ---
    const float verts[] = {
        // x, y,   u, v
        -1.0f, -1.0f, 0.0f, 0.0f,
         1.0f, -1.0f, 1.0f, 0.0f,
         1.0f,  1.0f, 1.0f, 1.0f,
        -1.0f,  1.0f, 0.0f, 1.0f
    };

    glGenVertexArrays(1, &vao_);
    glBindVertexArray(vao_);

    glGenBuffers(1, &vbo_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);

    // inPos (location 0) - vec2
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);

    // inUV (location 1) - vec2
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);

    // --- create GL texture that will sample from the PBO ---
    glGenTextures(1, &tex_);
    glBindTexture(GL_TEXTURE_2D, tex_);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    // allocate empty RGBA8 texture
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, texW_, texH_, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);

    // --- create PBO used as pixel source for the texture and registered with CUDA ---
    const size_t pboBytes = static_cast<size_t>(texW_) * static_cast<size_t>(texH_) * 4u; // uchar4
    glGenBuffers(1, &pbo_);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, pboBytes, nullptr, GL_STREAM_DRAW); // dynamic streaming
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    // Register PBO with CUDA for mapped writing
    cudaError_t cerr = cudaGraphicsGLRegisterBuffer(&cudaPboResource_, pbo_, cudaGraphicsRegisterFlagsWriteDiscard);
    if (cerr != cudaSuccess) {
        std::cerr << "cudaGraphicsGLRegisterBuffer failed: " << cudaGetErrorString(cerr) << "\n";
        return false;
    }

    // Load textured-quad shaders
    const std::string vertPath = "../shaders/particle.vert";
    const std::string fragPath = "../shaders/particle.frag";

    std::string vsSrc = readFile(vertPath);
    std::string fsSrc = readFile(fragPath);

    if (vsSrc.empty()) {
        std::cerr << "Failed to load vertex shader: " << vertPath << "\n";
        return false;
    }
    if (fsSrc.empty()) {
        std::cerr << "Failed to load fragment shader: " << fragPath << "\n";
        return false;
    }

    shaderProgram_ = createProgram(vsSrc.c_str(), fsSrc.c_str());
    if (!shaderProgram_) {
        std::cerr << "Failed to create shader program\n";
        return false;
    }

    uTexLoc_ = glGetUniformLocation(shaderProgram_, "uTex");

    // No depth test for fullscreen textured quad
    glDisable(GL_DEPTH_TEST);

    return true;
}

void ParticleRenderer::setPV(const glm::mat4& pv) {
    pvMatrix_ = pv;
}

void ParticleRenderer::render() {
    if (!shaderProgram_ || !tex_ || !pbo_ || !cudaPboResource_) return;

    // Map PBO into CUDA address space (get linear device pointer)
    void* devPtr = nullptr;
    size_t mappedSize = 0;
    cudaError_t cerr = cudaGraphicsMapResources(1, &cudaPboResource_, 0);
    if (cerr != cudaSuccess) {
        std::cerr << "cudaGraphicsMapResources failed: " << cudaGetErrorString(cerr) << "\n";
        return;
    }

    cerr = cudaGraphicsResourceGetMappedPointer(&devPtr, &mappedSize, cudaPboResource_);
    if (cerr != cudaSuccess) {
        std::cerr << "cudaGraphicsResourceGetMappedPointer failed: " << cudaGetErrorString(cerr) << "\n";
        cudaGraphicsUnmapResources(1, &cudaPboResource_, 0);
        return;
    }

    // compute inverse PV and pass to CUDA
    glm::mat4 invPV = glm::inverse(pvMatrix_);
    // glm::value_ptr returns column-major (matches GLM default)
    const float* invPVptr = glm::value_ptr(invPV);

    // Ask CUDA to fill the mapped linear buffer (uchar4 per pixel) with volume rendering
    launchVolumeFromPBO(devPtr, texW_, texH_, invPVptr);

    // Unmap PBO so GL can use it
    cerr = cudaGraphicsUnmapResources(1, &cudaPboResource_, 0);
    if (cerr != cudaSuccess) {
        std::cerr << "cudaGraphicsUnmapResources failed: " << cudaGetErrorString(cerr) << "\n";
    }

    // Update GL texture from PBO (PBO is bound as GL_PIXEL_UNPACK_BUFFER)
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_);
    glBindTexture(GL_TEXTURE_2D, tex_);
    // source is the currently bound PBO -> pass nullptr to read from it
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, texW_, texH_, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    // Draw fullscreen quad sampling the texture
    glUseProgram(shaderProgram_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex_);
    if (uTexLoc_ != -1) {
        glUniform1i(uTexLoc_, 0);
    }

    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    glBindVertexArray(0);

    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);
}

void ParticleRenderer::cleanup() {
    if (cudaPboResource_) {
        cudaGraphicsUnregisterResource(cudaPboResource_);
        cudaPboResource_ = nullptr;
    }
    if (pbo_) {
        glDeleteBuffers(1, &pbo_);
        pbo_ = 0;
    }
    if (tex_) {
        glDeleteTextures(1, &tex_);
        tex_ = 0;
    }
    if (vbo_) {
        glDeleteBuffers(1, &vbo_);
        vbo_ = 0;
    }
    if (vao_) {
        glDeleteVertexArrays(1, &vao_);
        vao_ = 0;
    }
    if (shaderProgram_) {
        glDeleteProgram(shaderProgram_);
        shaderProgram_ = 0;
    }
}