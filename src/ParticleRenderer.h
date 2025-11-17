#pragma once

#include <GL/glew.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/glm.hpp>

class ParticleRenderer {
public:
    explicit ParticleRenderer(int numParticles);
    ~ParticleRenderer();

    // Initialize GL objects and register PBO with CUDA.
    // Returns true on success.
    bool init();

    // Map the PBO into CUDA, ask CUDA to fill it, unmap and draw textured quad.
    void render();

    // Cleanup GL and CUDA resources.
    void cleanup();

    // Set projection * view matrix (call every frame if the camera moves)
    void setPV(const glm::mat4& pv);

private:
    int numParticles_;

    // fullscreen quad VAO/VBO
    GLuint vao_{0};
    GLuint vbo_{0};

    // GL texture that is shown on-screen (updated from PBO)
    GLuint tex_{0};
    int texW_{1024};
    int texH_{1024};

    // Pixel Buffer Object that CUDA writes into
    GLuint pbo_{0};
    cudaGraphicsResource* cudaPboResource_{nullptr};

    // shader program for textured quad
    GLuint shaderProgram_{0};
    GLint uTexLoc_{-1};

    // cached PV matrix (proj * view) from the app
    glm::mat4 pvMatrix_{1.0f};
};