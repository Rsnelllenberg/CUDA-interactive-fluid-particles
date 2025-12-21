#pragma once

#include <GL/glew.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/glm.hpp>
#include <vector>
#include "simulation_params.h"
#include "preCalculatedRayValues.h"

// forward
struct GLFWwindow;

class ParticleRenderer {
public:
    explicit ParticleRenderer();
    ~ParticleRenderer();

    bool init();
    void cleanup();

	// Fluid / simulation parameter setters (exposed to UI)
	void setSimulationBox(const glm::vec3& boxMin, const glm::vec3& boxMax);
	void setParticleRadius(float supportRadius);
	void setGravity(float g);
	void setBulkModulus(float k);
    void setRayStepSize(float s);

    void setViscosity(float* v, int count);
	void setRestDenstity(float* ui_restDensity_, int count);
	void setRefractionIndex(float* ri, int count);


	// Set projection * view matrix (call every frame if the camera moves)
	void setPV(const glm::mat4& pv);

	// Provide particle positions from host (copy to device). Each element is float x,y,z.
    // This allocates (or reallocates) an internal device buffer.
	void uploadParticles(const std::vector<glm::vec3>& hostPositions, const std::vector<std::vector<float>>& hostMixtures);
    
	// Main render call: advances simulation by dt and renders to screen
    void render(float dt);

private:
	// rendering and simulation steps
	void particleVolumeRenderer(float3 bboxMin, float3 bboxMax);
	void updateParticles(float dt);
	void renderCurrentFrameToScreen();

	// update or allocate grid/sort buffers as needed
	bool ensureGridBuffers(unsigned int numParticles, unsigned int numCells);
    void updateParticleHash();
    void UpdateGrid(glm::vec3& boxSize);

private:
    // fullscreen quad VAO/VBO
    GLuint vao_{0};
    GLuint vbo_{0};

    // GL texture that is shown on-screen (updated from PBO)
    GLuint tex_{0};
    int texW_{1024};
    int texH_{720};

    // Pixel Buffer Object that CUDA writes into
    GLuint pbo_{0};
    cudaGraphicsResource* cudaPboResource_{nullptr};

    // OpenGL cubemap used as environment map (created & filled in init)
    GLuint cubeMapGL_{0};

    // CUDA-side resources for environment map faces (one cudaArray + texture per face)
    cudaArray_t envCudaArrays_[6] = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
    cudaTextureObject_t envCudaTexObjectsHost_[6] = { 0,0,0,0,0,0 };

    // shader program for textured quad
    GLuint shaderProgram_{0};
    GLint uTexLoc_{-1};

    // cached PV matrix (proj * view) from the app
    glm::mat4 pvMatrix_{1.0f};

    // Simulation box and support radius (used by sampling / integrator)
    glm::vec3 gridBoxMin_{-1.0f, -1.0f, -1.0f};
    glm::vec3 gridBoxMax_{ 1.0f,  1.0f,  1.0f};
    float particleRadius_{0.1f};

    // particle buffer on device 
    float* particle_pos_buffer{nullptr};    // device allocation if uploaded from host (owns) (x,y,z floats)
    float* particle_velocity_buffer{nullptr};   // device velocities owned by renderer (x,y,z floats)
	float* particle_mixture_buffer{nullptr}; // per-particle float mixtures (NUM_MATERIAL_TYPES floats per particle)
    int particleCount_{0};

    // New: SimParams and grid / sorting buffers
    SimParams m_params{};
	PreCalculatedRayValues m_precalculated_ray_values{};
    unsigned int* m_dGridParticleHash_{nullptr};  // grid hash value for each particle
    unsigned int* m_dGridParticleIndex_{nullptr}; // particle index for each particle
    unsigned int* m_dCellStart_{nullptr};         // index of start of each cell in sorted list
    unsigned int* m_dCellEnd_{nullptr};           // index of end of cell
    float* m_dSortedPos_{nullptr};                // sorted positions (x,y,z floats interleaved)
    float* m_dSortedVel_{nullptr};                // sorted velocities (x,y,z floats interleaved)
	float* m_dSortedMixture_{ nullptr };           // sorted mixture data (NUM_MATERIAL_TYPES floats interleaved)
    unsigned int m_numGridCells_{0};
    unsigned int m_gridAllocParticles_{0};
    unsigned int m_gridAllocCells_{0};


    bool hashIsUpdated_{ false };

};