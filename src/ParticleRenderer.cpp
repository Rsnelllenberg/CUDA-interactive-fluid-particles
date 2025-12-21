#include <GL/glew.h>
#include <iostream>
#include <string>
#include <fstream>
#include <sstream>
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <cmath>
#include <corecrt_math_defines.h> 

#include "ParticleRenderer.h"
#include "particle_simulator.h"
#include "fluid_renderer_kernel.h"
#include "hashgrid_functions.h"

// stb_image for HDR loading
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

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

    static void checkCuda(const char* where, cudaError_t err) {
        if (err != cudaSuccess) {
            std::cerr << "CUDA error at " << where << ": " << cudaGetErrorString(err) << "\n";
        }
    }

    // Utility: next power of two (>= v)
    static unsigned int nextPow2(unsigned int v) {
        if (v <= 1) return 1u;
        v--;
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        v++;
        return v;
    }

    // Helper: convert equirectangular HDR (float RGB) to cubemap face texels.
    // inData: float RGB array (h* w * 3)
    // produces faceData (size*size*3 floats)
    static void buildCubemapFaceFromEquirect(const float* inData, int inW, int inH, int faceSize, int faceIndex, float* outFace) {
        // faceIndex: 0:+X,1:-X,2:+Y,3:-Y,4:+Z,5:-Z
        const float invFace = 1.0f / (float)(faceSize);
        for (int y = 0; y < faceSize; ++y) {
            for (int x = 0; x < faceSize; ++x) {
                // map to [-1,1]
                float u = (2.0f * (x + 0.5f) / (float)faceSize) - 1.0f;
                float v = (2.0f * (y + 0.5f) / (float)faceSize) - 1.0f;

                // compute direction for this face (OpenGL convention)
                glm::vec3 dir;
                switch (faceIndex) {
                case 0: dir = glm::vec3(1.0f, -v, -u); break; // +X
                case 1: dir = glm::vec3(-1.0f, -v, u); break; // -X
                case 2: dir = glm::vec3(u, 1.0f, v); break; // +Y
                case 3: dir = glm::vec3(u, -1.0f, -v); break; // -Y
                case 4: dir = glm::vec3(u, -v, 1.0f); break; // +Z
                case 5: dir = glm::vec3(-u, -v, -1.0f); break; // -Z
                default: dir = glm::vec3(0.0f, 0.0f, 1.0f); break;
                }
                dir = glm::normalize(dir);

                // convert direction to equirectangular (lon, lat)
                float theta = atan2f(dir.z, dir.x); // -pi..pi
                float phi = asinf(dir.y); // -pi/2..pi/2

                // map to [0..1]
                float uf = (theta / (2.0f * M_PI)) + 0.5f;
                float vf = 0.5f - (phi / M_PI);

                // sample with bilinear filtering from input HDR
                float fx = uf * (inW - 1);
                float fy = vf * (inH - 1);
                int x0 = static_cast<int>(floorf(fx));
                int y0 = static_cast<int>(floorf(fy));
                int x1 = x0 + 1;
                int y1 = y0 + 1;
                float sx = fx - (float)x0;
                float sy = fy - (float)y0;
                // clamp
                x0 = std::max(0, std::min(inW - 1, x0));
                x1 = std::max(0, std::min(inW - 1, x1));
                y0 = std::max(0, std::min(inH - 1, y0));
                y1 = std::max(0, std::min(inH - 1, y1));

                const float* p00 = inData + (y0 * inW + x0) * 3;
                const float* p10 = inData + (y0 * inW + x1) * 3;
                const float* p01 = inData + (y1 * inW + x0) * 3;
                const float* p11 = inData + (y1 * inW + x1) * 3;

                for (int c = 0; c < 3; ++c) {
                    float v00 = p00[c];
                    float v10 = p10[c];
                    float v01 = p01[c];
                    float v11 = p11[c];
                    float v0 = v00 * (1.0f - sx) + v10 * sx;
                    float v1 = v01 * (1.0f - sx) + v11 * sx;
                    float val = v0 * (1.0f - sy) + v1 * sy;
                    outFace[(y * faceSize + x) * 3 + c] = val;
                }
            }
        }
    }

} // namespace

ParticleRenderer::ParticleRenderer()
{
    // initialize m_params with sensible defaults so CUDA kernels / integrator have valid data
    m_params.particleRadius = particleRadius_; // keep in sync with default support radius

    // Raymarch step size (was previously uninitialized but is used for invRayStep)
    m_params.rayStepSize = 1.0f;

    // compute grid size from simulation box and support radius
    glm::vec3 boxSize = gridBoxMax_ - gridBoxMin_;
    // use cell size = 2 * particleRadius_, then round up to next power of two for each dimension
    const float cellSize = 2.0f * particleRadius_;
    unsigned int rawX = static_cast<unsigned int>(std::max(1u, static_cast<unsigned int>(std::ceil(boxSize.x / cellSize))));
    unsigned int rawY = static_cast<unsigned int>(std::max(1u, static_cast<unsigned int>(std::ceil(boxSize.y / cellSize))));
    unsigned int rawZ = static_cast<unsigned int>(std::max(1u, static_cast<unsigned int>(std::ceil(boxSize.z / cellSize))));
    m_params.gridSize.x = nextPow2(rawX);
    m_params.gridSize.y = nextPow2(rawY);
    m_params.gridSize.z = nextPow2(rawZ);

    m_params.cellSize = cellSize;

    m_params.worldOrigin.x = gridBoxMin_.x; 
    m_params.worldOrigin.y = gridBoxMin_.y; 
    m_params.worldOrigin.z = gridBoxMin_.z;

    m_params.worldSize.x = boxSize.x;
    m_params.worldSize.y = boxSize.y;
    m_params.worldSize.z = boxSize.z;

    // cache number of grid cells
    m_numGridCells_ = m_params.gridSize.x * m_params.gridSize.y * m_params.gridSize.z;

    // start with zero particles; uploadParticles will set this later
    m_params.numParticles = 0;
    m_params.maxParticlesPerCell = 64u;

    // ---- Fluid / material parameters (4 hard-coded types as documented) ----
    // index 0: water, 1: red dye, 2: oil, 3: wood (WIP solid)

    // densities (relative scale used by your solver; tune as needed)
    m_params.particleDensity[0] = 2.75f; // water
    m_params.particleDensity[1] = 2.75f; // red dye (same base density => acts like colored water)
    m_params.particleDensity[2] = 2.20f; // oil (lighter)
    m_params.particleDensity[3] = 7.50f; // wood/solid placeholder (heavier)

    // viscosity
    m_params.viscosity[0] = 0.10f; // water
    m_params.viscosity[1] = 0.15f; // dye (slightly thicker)
    m_params.viscosity[2] = 0.35f; // oil (thicker)
    m_params.viscosity[3] = 5.00f; // wood/solid placeholder (very high)

    // refraction index
    m_params.refractionIndex[0] = 1.333f; // water
    m_params.refractionIndex[1] = 1.333f; // dye (render as water for now)
    m_params.refractionIndex[2] = 1.470f; // oil (typical ~1.46-1.48)
    m_params.refractionIndex[3] = 1.530f; // wood/solid placeholder

    // Phase miscibility (single flag per phase type; interpreted as "this phase participates in mixing")
    m_params.miscible[0] = true;  // water
    m_params.miscible[1] = true;  // dye (mixes with water)
    m_params.miscible[2] = false; // oil (immiscible)
    m_params.miscible[3] = false; // wood/solid

    // bulk modulus (shared)
    m_params.bulk_modulus = 1e3f;

    // Mixture model constants (conservative defaults; adjust from UI later)
    m_params.Cm = 0.25f;  // separation strength
    m_params.Dm = 0.02f;  // diffusion strength

    // Stability helpers (safe defaults)
    m_params.maxDriftSpeed = 2.0f;      // clamp drift to reduce blowups
    m_params.minVolumeFraction = 1e-3f; // avoid division by ~0 in mixture math

    // gravity is a single float (Y-axis magnitude)
    m_params.gravity = 1.0f;

    // push initial params to device constant memory
    setSimParams(&m_params);

    // --- Precompute per-frame / per-camera values for ray kernel ---
    m_precalculated_ray_values.invWidth = 1.0f / float(texW_);
    m_precalculated_ray_values.invHeight = 1.0f / float(texH_);
    m_precalculated_ray_values.invWidthTimes2 = 2.0f * m_precalculated_ray_values.invWidth;
    m_precalculated_ray_values.invHeightTimes2 = 2.0f * m_precalculated_ray_values.invHeight;
    m_precalculated_ray_values.halfPixel = 0.5f;
    m_precalculated_ray_values.invRayStep = 1.0f / fmaxf(1e-6f, m_params.rayStepSize);

    // Precompute kernel normalization/scales based on smoothing radius h.
    // Note: code in helper_functions.cuh expects the smoothing radius h = particleRadius * 2.0f
    {
        const float EPS = 1e-6f;
        const float PI_F = 3.1415926f;
        float h = m_params.particleRadius * 2.0f;
        if (h <= EPS) h = EPS; // avoid div by zero

        float h5 = powf(h, 5.0f);
        float h6 = h5 * h;

        m_precalculated_ray_values.spikyPow3Scale = 15.0f / (PI_F * h6);            // 15 / (PI * h^6)
        m_precalculated_ray_values.spikyPow2Scale = 15.0f / (2.0f * PI_F * h5);     // 15 / (2 * PI * h^5)
        m_precalculated_ray_values.derivativeSpikyPow3Scale = 45.0f / (PI_F * h6);  // 45 / (PI * h^6)
        m_precalculated_ray_values.derivativeSpikyPow2Scale = 15.0f / (PI_F * h5);  // 15 / (PI * h^5)
    }

    setPrecomputedParams(&m_precalculated_ray_values);
}


ParticleRenderer::~ParticleRenderer() {
    cleanup();
}

static void freeIfNotNull(void** p) {
    if (p && *p) {
        cudaFree(*p);
        *p = nullptr;
    }
}

// --------------- Initialization and cleanup ---------------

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

    // --- load HDR equirectangular environment map and build cubemap faces ---
    const std::string hdrPath = "../resources/blue_photo_studio_4k.hdr";
    //const std::string hdrPath = "../resources/moon_lab_2k.hdr";
    int hdrW = 0, hdrH = 0, hdrC = 0;
    float* hdrData = stbi_loadf(hdrPath.c_str(), &hdrW, &hdrH, &hdrC, 3);
    if (!hdrData) {
        std::cerr << "Failed to load HDR image: " << hdrPath << " (stb_image)\n";
        // continue without env map
    } else {
        // target cubemap resolution (power of two, reasonable). You can change faceSize as desired.
        const int faceSize = 512;

        // allocate temporary face buffer and GL cubemap
        std::vector<float> faceBuf(faceSize * faceSize * 3);

        glGenTextures(1, &cubeMapGL_);
        glBindTexture(GL_TEXTURE_CUBE_MAP, cubeMapGL_);
        for (int f = 0; f < 6; ++f) {
            buildCubemapFaceFromEquirect(hdrData, hdrW, hdrH, faceSize, f, faceBuf.data());
            // upload float RGB -> use GL_RGB32F
            glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, GL_RGB32F, faceSize, faceSize, 0, GL_RGB, GL_FLOAT, faceBuf.data());
        }
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
        glBindTexture(GL_TEXTURE_CUBE_MAP, 0);

        // Create CUDA-side arrays + texture objects for each face and copy face data into them.
        for (int f = 0; f < 6; ++f) {
            // build face again (or reuse if you stored) - do it here to keep code simple
            buildCubemapFaceFromEquirect(hdrData, hdrW, hdrH, faceSize, f, faceBuf.data());

            // convert RGB to RGBA float for cuda (float4)
            std::vector<float> faceRGBA(faceSize * faceSize * 4);
            for (int i = 0; i < faceSize * faceSize; ++i) {
                faceRGBA[4 * i + 0] = faceBuf[3 * i + 0];
                faceRGBA[4 * i + 1] = faceBuf[3 * i + 1];
                faceRGBA[4 * i + 2] = faceBuf[3 * i + 2];
                faceRGBA[4 * i + 3] = 1.0f;
            }

            // allocate cudaArray (float4)
            cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float4>();
            cudaError_t err = cudaMallocArray(&envCudaArrays_[f], &channelDesc, faceSize, faceSize);
            if (err != cudaSuccess) {
                std::cerr << "cudaMallocArray failed for env face " << f << ": " << cudaGetErrorString(err) << "\n";
                envCudaArrays_[f] = nullptr;
                continue;
            }

            // copy host face to array
            size_t pitch = faceSize * sizeof(float4);
            err = cudaMemcpy2DToArray(envCudaArrays_[f], 0, 0, faceRGBA.data(), pitch, pitch, faceSize, cudaMemcpyHostToDevice);
            if (err != cudaSuccess) {
                std::cerr << "cudaMemcpy2DToArray failed for env face " << f << ": " << cudaGetErrorString(err) << "\n";
                // free and continue
                cudaFreeArray(envCudaArrays_[f]);
                envCudaArrays_[f] = nullptr;
                continue;
            }

            // create texture object for this array
            cudaResourceDesc resDesc = {};
            resDesc.resType = cudaResourceTypeArray;
            resDesc.res.array.array = envCudaArrays_[f];

            cudaTextureDesc texDesc = {};
            texDesc.addressMode[0] = cudaAddressModeClamp;
            texDesc.addressMode[1] = cudaAddressModeClamp;
            texDesc.filterMode = cudaFilterModeLinear;
            texDesc.readMode = cudaReadModeElementType;
            texDesc.normalizedCoords = 1; // sample with u,v in [0,1]
            texDesc.maxAnisotropy = 1;

            cudaTextureObject_t texObj = 0;
            err = cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
            if (err != cudaSuccess) {
                std::cerr << "cudaCreateTextureObject failed for env face " << f << ": " << cudaGetErrorString(err) << "\n";
                cudaFreeArray(envCudaArrays_[f]);
                envCudaArrays_[f] = nullptr;
                continue;
            }

            envCudaTexObjectsHost_[f] = texObj;
        }

        // copy the 6 texture object handles to device symbol (dev_envFaces)
        setEnvMap(envCudaTexObjectsHost_, 6);

        // free hdr memory
        stbi_image_free(hdrData);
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

void ParticleRenderer::cleanup() {
    if (particle_pos_buffer) {
        cudaFree(particle_pos_buffer);
        particle_pos_buffer = nullptr;
    }
    if (particle_velocity_buffer) {
        cudaFree(particle_velocity_buffer);
        particle_velocity_buffer = nullptr;
    }
    if (particle_mixture_buffer) {
        cudaFree(particle_mixture_buffer);
        particle_mixture_buffer = nullptr;
    }

    particleCount_ = 0;

    // free grid/sort buffers
    if (m_dGridParticleHash_) { cudaFree(m_dGridParticleHash_); m_dGridParticleHash_ = nullptr; }
    if (m_dGridParticleIndex_) { cudaFree(m_dGridParticleIndex_); m_dGridParticleIndex_ = nullptr; }
    if (m_dCellStart_) { cudaFree(m_dCellStart_); m_dCellStart_ = nullptr; }
    if (m_dCellEnd_) { cudaFree(m_dCellEnd_); m_dCellEnd_ = nullptr; }
    if (m_dSortedPos_) { cudaFree(m_dSortedPos_); m_dSortedPos_ = nullptr; }
    if (m_dSortedVel_) { cudaFree(m_dSortedVel_); m_dSortedVel_ = nullptr; }
	if (m_dSortedMixture_) { cudaFree(m_dSortedMixture_); m_dSortedMixture_ = nullptr; }

    m_gridAllocParticles_ = 0;
    m_gridAllocCells_ = 0;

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

    // destroy CUDA texture objects and free arrays for env map
    for (int f = 0; f < 6; ++f) {
        if (envCudaTexObjectsHost_[f]) {
            cudaDestroyTextureObject(envCudaTexObjectsHost_[f]);
            envCudaTexObjectsHost_[f] = 0;
        }
        if (envCudaArrays_[f]) {
            cudaFreeArray(envCudaArrays_[f]);
            envCudaArrays_[f] = nullptr;
        }
    }
    // clear device-side handles
    setEnvMap(nullptr, 0);

    if (cubeMapGL_) {
        glDeleteTextures(1, &cubeMapGL_);
        cubeMapGL_ = 0;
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


// --------------- Parameter setters ---------------

void ParticleRenderer::setSimulationBox(const glm::vec3& boxMin, const glm::vec3& boxMax) {
    gridBoxMin_ = boxMin;
    gridBoxMax_ = boxMax;

    // update SimParams world origin and size so CUDA integrator / neighbour search can use it
    m_params.worldOrigin.x = gridBoxMin_.x;
    m_params.worldOrigin.y = gridBoxMin_.y;
    m_params.worldOrigin.z = gridBoxMin_.z;

    glm::vec3 boxSize = gridBoxMax_ - gridBoxMin_;
    m_params.worldSize.x = boxSize.x;
    m_params.worldSize.y = boxSize.y;
    m_params.worldSize.z = boxSize.z;

    UpdateGrid(boxSize);


    // push changed params to device
    setSimParams(&m_params);
}

void ParticleRenderer::setParticleRadius(float particleRadius) {
    if (particleRadius <= 0.0f) return;
	particleRadius_ = particleRadius;
	m_params.particleRadius = particleRadius;

	// particle radius has a direct effect on grid cell size
	glm::vec3 boxSize = gridBoxMax_ - gridBoxMin_;
    UpdateGrid(boxSize);

	setSimParams(&m_params);

    // Recompute and upload kernel scales because smoothing radius depends on particleRadius.
    {
        const float EPS = 1e-6f;
        const float PI_F = 3.1415926f;
        float h = m_params.particleRadius * 2.0f;
        if (h <= EPS) h = EPS;

        float h5 = powf(h, 5.0f);
        float h6 = h5 * h;

        m_precalculated_ray_values.spikyPow3Scale = 15.0f / (PI_F * h6);
        m_precalculated_ray_values.spikyPow2Scale = 15.0f / (2.0f * PI_F * h5);
        m_precalculated_ray_values.derivativeSpikyPow3Scale = 45.0f / (PI_F * h6);
        m_precalculated_ray_values.derivativeSpikyPow2Scale = 15.0f / (PI_F * h5);
    }

    setPrecomputedParams(&m_precalculated_ray_values);
}

void ParticleRenderer::setGravity(float g) {
	m_params.gravity = g;
	setSimParams(&m_params);
}


void ParticleRenderer::setRestDenstity(float* ui_restDensity_, int count) {
    // Update rest density array (up to count entries)
    for (int i = 0; i < count && i < NUM_MATERIAL_TYPES; ++i) {
        m_params.particleDensity[i] = ui_restDensity_[i];
    }
    setSimParams(&m_params);
}

void ParticleRenderer::setRefractionIndex(float* ri, int count) {
    // Update refractive index array (up to count entries)
    for (int i = 0; i < count && i < NUM_MATERIAL_TYPES; ++i) {
        m_params.refractionIndex[i] = ri[i];
    }
    setSimParams(&m_params);
}

void ParticleRenderer::setViscosity(float* v, int count) {
    // Update viscosity array (up to count entries)
    for (int i = 0; i < count && i < NUM_MATERIAL_TYPES; ++i) {
        m_params.viscosity[i] = v[i];
    }
	setSimParams(&m_params);
}

void ParticleRenderer::setBulkModulus(float k)
{
    m_params.bulk_modulus = k;
    setSimParams(&m_params);
}

void ParticleRenderer::setRayStepSize(float s)
{
    // ensure positive and reasonable
    if (s <= 0.0f) s = 1e-6f;
    m_params.rayStepSize = s;
    setSimParams(&m_params);

	m_precalculated_ray_values.invRayStep = 1.0f / fmaxf(1e-6f, m_params.rayStepSize);
	setPrecomputedParams(&m_precalculated_ray_values);
}

void ParticleRenderer::setPV(const glm::mat4& pv) {
	pvMatrix_ = pv;
}

// --------------- Particle data upload ---------------


// Clears out the current particles and uploads a new set of particles
void ParticleRenderer::uploadParticles(const std::vector<glm::vec3>& hostPositions, const std::vector<std::vector<float>>& hostMixtures) {
    // free previous owned buffers if any
    if (particle_pos_buffer) {
        cudaFree(particle_pos_buffer);
        particle_pos_buffer = nullptr;
    }
    if (particle_velocity_buffer) {
        cudaFree(particle_velocity_buffer);
        particle_velocity_buffer = nullptr;
    }
    if (particle_mixture_buffer) {
        cudaFree(particle_mixture_buffer);
        particle_mixture_buffer = nullptr;
    }

    particleCount_ = static_cast<int>(hostPositions.size());
    if (particleCount_ == 0) {
        particle_pos_buffer = nullptr;
        particle_velocity_buffer = nullptr;
        particle_mixture_buffer = nullptr;
        return;
    }

    size_t bytes = static_cast<size_t>(particleCount_) * 3u * sizeof(float);

    cudaError_t err = cudaMalloc(&particle_pos_buffer, bytes);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc(particle_pos_buffer) failed: " << cudaGetErrorString(err) << "\n";
        particle_pos_buffer = nullptr;
        particleCount_ = 0;
        return;
    }
    

    // allocate velocities buffer and initialize to zero
    err = cudaMalloc(&particle_velocity_buffer, bytes);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc(particle_velocity_buffer) failed: " << cudaGetErrorString(err) << "\n";
        cudaFree(particle_pos_buffer);
        particle_pos_buffer = nullptr;
        particle_velocity_buffer = nullptr;
        particleCount_ = 0;
        return;
    }

    // allocate per-particle mixture buffer (NUM_MATERIAL_TYPES floats per particle) and init to zero
    size_t mixBytes = static_cast<size_t>(particleCount_) * static_cast<size_t>(NUM_MATERIAL_TYPES) * sizeof(float);
    err = cudaMalloc(&particle_mixture_buffer, mixBytes);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc(particle_mixture_buffer) failed: " << cudaGetErrorString(err) << "\n";
        // cleanup previous allocations and abort
        cudaFree(particle_pos_buffer);
        cudaFree(particle_velocity_buffer);
		cudaFree(particle_mixture_buffer);
        particle_pos_buffer = nullptr;
        particle_velocity_buffer = nullptr;
        particle_mixture_buffer = nullptr;
        particleCount_ = 0;
        return;
    }

    // interleave into float array (x,y,z)
    std::vector<float> tmp;
    tmp.reserve(particleCount_ * 3);
    for (const auto& p : hostPositions) {
        tmp.push_back(p.x);
        tmp.push_back(p.y);
        tmp.push_back(p.z);
    }

    err = cudaMemcpy(particle_pos_buffer, tmp.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy to particle_pos_buffer failed: " << cudaGetErrorString(err) << "\n";
        cudaFree(particle_pos_buffer);
        cudaFree(particle_velocity_buffer);
        cudaFree(particle_mixture_buffer);
        particle_pos_buffer = nullptr;
        particle_velocity_buffer = nullptr;
        particle_mixture_buffer = nullptr;
        particleCount_ = 0;
        return;
    }

    err = cudaMemset(particle_velocity_buffer, 0, bytes);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemset(particle_velocity_buffer) failed: " << cudaGetErrorString(err) << "\n";
    }

	// prepare mixture data
    std::vector<float> mixTmp;
    mixTmp.resize(static_cast<size_t>(particleCount_) * static_cast<size_t>(NUM_MATERIAL_TYPES), 0.0f);
    for (size_t i = 0; i < hostMixtures.size() && i < static_cast<size_t>(particleCount_); ++i) {
        const auto& mixVec = hostMixtures[i];
        for (size_t j = 0; j < mixVec.size() && j < static_cast<size_t>(NUM_MATERIAL_TYPES); ++j) {
            mixTmp[i * NUM_MATERIAL_TYPES + j] = mixVec[j];
        }
    }
    err = cudaMemcpy(particle_mixture_buffer, mixTmp.data(), mixBytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy to particle_mixture_buffer failed: " << cudaGetErrorString(err) << "\n";
        cudaFree(particle_pos_buffer);
        cudaFree(particle_velocity_buffer);
        cudaFree(particle_mixture_buffer);
        particle_pos_buffer = nullptr;
        particle_velocity_buffer = nullptr;
        particle_mixture_buffer = nullptr;
        particleCount_ = 0;
        return;
    }

    // Update SimParams with new particle count and push to device
    m_params.numParticles = static_cast<unsigned int>(particleCount_);
    setSimParams(&m_params);
}


// --------------- Main render call ---------------


void ParticleRenderer::render(float dt) {
    if (!shaderProgram_ || !tex_ || !pbo_ || !cudaPboResource_) return;

    // convert glm::vec3 box to CUDA float3
    float3 bboxMin = make_float3(gridBoxMin_.x, gridBoxMin_.y, gridBoxMin_.z);
    float3 bboxMax = make_float3(gridBoxMax_.x, gridBoxMax_.y, gridBoxMax_.z);

    updateParticles(dt);

    particleVolumeRenderer(bboxMin, bboxMax);

    renderCurrentFrameToScreen();
}

void ParticleRenderer::particleVolumeRenderer(float3 bboxMin, float3 bboxMax)
{
    // Determine which particle pointer to pass into CUDA: only pass if we actually have particles
    const float* particlesPtr = nullptr;
    int numParts = 0;
    if (particle_pos_buffer && particleCount_ > 0) {
        particlesPtr = particle_pos_buffer;
        numParts = particleCount_;
    }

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

    glm::mat4 invPV = glm::inverse(pvMatrix_);
    const float* invPVptr = glm::value_ptr(invPV);

    // Ask CUDA to fill the mapped linear buffer (uchar4 per pixel) with volume rendering
    materialDebugRenderer(devPtr, texW_, texH_, invPVptr,
        numParts,
        bboxMin, bboxMax,
		m_dSortedPos_, m_dCellStart_, m_dCellEnd_, m_numGridCells_, 
		m_dSortedMixture_);

    //waterRenderer(devPtr, texW_, texH_, invPVptr,
    //    numParts,
    //    bboxMin, bboxMax,
    //    m_dSortedPos_, m_dCellStart_, m_dCellEnd_, m_numGridCells_);

  //  debugRenderer(devPtr, texW_, texH_, invPVptr,
  //      numParts,
  //      bboxMin, bboxMax,
		//m_dSortedPos_, m_dCellStart_, m_dCellEnd_, m_numGridCells_);

    // Unmap PBO so GL can use it
    cerr = cudaGraphicsUnmapResources(1, &cudaPboResource_, 0);
    if (cerr != cudaSuccess) {
        std::cerr << "cudaGraphicsUnmapResources failed: " << cudaGetErrorString(cerr) << "\n";
    }
}


void ParticleRenderer::updateParticles(float dt)
{
	// --- advance particle simulation (if we have positions and velocities) ---
	// only run integrator if we have both position and velocity buffers
	if (dt && particle_velocity_buffer && particleCount_ > 0) {

		// ensure grid-related device buffers allocated
		if (!ensureGridBuffers(static_cast<unsigned int>(particleCount_), m_numGridCells_)) {
			std::cerr << "Failed to allocate grid buffers\n";
		}
		else {

			//// process collisions / neighbor interactions
			//// NOTE: collide now expects deltaTime as last parameter
			simulateSPH(particle_velocity_buffer,
                particle_pos_buffer,
				particle_mixture_buffer,
                m_dSortedPos_,
                m_dSortedVel_,
                m_dSortedMixture_,
                m_dGridParticleHash_,
                m_dGridParticleIndex_,
                m_dCellStart_,
                m_dCellEnd_,
                static_cast<unsigned int>(particleCount_),
                m_numGridCells_,
				dt);

			hashIsUpdated_ = false;

			updateParticleHash();
		}
	}
}


void ParticleRenderer::renderCurrentFrameToScreen()
{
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

// --------------- Update grid dimensions based on current simulation box and particle radius --------------------

void ParticleRenderer::UpdateGrid(glm::vec3& boxSize)
{
	// keep SimParams particleRadius in sync
	m_params.cellSize = 2.0f * m_params.particleRadius;

	m_params.gridSize.x = static_cast<unsigned int>(std::max(1u, static_cast<unsigned int>(std::ceil(boxSize.x / m_params.cellSize))));
	m_params.gridSize.y = static_cast<unsigned int>(std::max(1u, static_cast<unsigned int>(std::ceil(boxSize.y / m_params.cellSize))));
	m_params.gridSize.z = static_cast<unsigned int>(std::max(1u, static_cast<unsigned int>(std::ceil(boxSize.z / m_params.cellSize))));

	// ensure each grid dimension is a power of two (required by the bitmask wrap in the CUDA kernels)
	m_params.gridSize.x = nextPow2(m_params.gridSize.x);
	m_params.gridSize.y = nextPow2(m_params.gridSize.y);
	m_params.gridSize.z = nextPow2(m_params.gridSize.z);

	// update number of grid cells cache
	m_numGridCells_ = m_params.gridSize.x * m_params.gridSize.y * m_params.gridSize.z;
}

void ParticleRenderer::updateParticleHash()
{
	if (hashIsUpdated_ || !particle_pos_buffer || particleCount_ == 0) {
		return;
	}

	// calculate grid hash
	calcHash(m_dGridParticleHash_, m_dGridParticleIndex_, particle_pos_buffer, particleCount_);

	// sort particles by hash
	sortParticles(m_dGridParticleHash_, m_dGridParticleIndex_, static_cast<unsigned int>(particleCount_));

	// reorder into sorted arrays and find cell start/end
	reorderDataAndFindCellStart(m_dCellStart_,
		m_dCellEnd_,
		m_dSortedPos_,
		m_dSortedVel_,
        m_dSortedMixture_,
		m_dGridParticleHash_,
		m_dGridParticleIndex_,
		particle_pos_buffer,
		particle_velocity_buffer,
        particle_mixture_buffer,
		static_cast<unsigned int>(particleCount_),
		m_numGridCells_);

	hashIsUpdated_ = true;
}

// Allocate grid/sort related device buffers as needed. Called lazily from render().
bool ParticleRenderer::ensureGridBuffers(unsigned int numParticles, unsigned int numCells) {
	// If allocations already match sizes, nothing to do.
	if (m_gridAllocParticles_ == numParticles && m_gridAllocCells_ == numCells) return true;

	// free previous
	if (m_dGridParticleHash_) { cudaFree(m_dGridParticleHash_); m_dGridParticleHash_ = nullptr; }
	if (m_dGridParticleIndex_) { cudaFree(m_dGridParticleIndex_); m_dGridParticleIndex_ = nullptr; }
	if (m_dCellStart_) { cudaFree(m_dCellStart_); m_dCellStart_ = nullptr; }
	if (m_dCellEnd_) { cudaFree(m_dCellEnd_); m_dCellEnd_ = nullptr; }
	if (m_dSortedPos_) { cudaFree(m_dSortedPos_); m_dSortedPos_ = nullptr; }
	if (m_dSortedVel_) { cudaFree(m_dSortedVel_); m_dSortedVel_ = nullptr; }
	if (m_dSortedMixture_) { cudaFree(m_dSortedMixture_); m_dSortedMixture_ = nullptr; }

	cudaError_t err = cudaSuccess;

	if (numParticles > 0) {
		err = cudaMalloc(&m_dGridParticleHash_, sizeof(unsigned int) * (size_t)numParticles);
		if (err != cudaSuccess) { std::cerr << "cudaMalloc m_dGridParticleHash_ failed: " << cudaGetErrorString(err) << "\n"; return false; }
		err = cudaMalloc(&m_dGridParticleIndex_, sizeof(unsigned int) * (size_t)numParticles);
		if (err != cudaSuccess) { std::cerr << "cudaMalloc m_dGridParticleIndex_ failed: " << cudaGetErrorString(err) << "\n"; return false; }
		// sorted pos/vel: 3 floats per particle
		err = cudaMalloc(&m_dSortedPos_, sizeof(float) * 3u * (size_t)numParticles);
		if (err != cudaSuccess) { std::cerr << "cudaMalloc m_dSortedPos_ failed: " << cudaGetErrorString(err) << "\n"; return false; }
		err = cudaMalloc(&m_dSortedVel_, sizeof(float) * 3u * (size_t)numParticles);
		if (err != cudaSuccess) { std::cerr << "cudaMalloc m_dSortedVel_ failed: " << cudaGetErrorString(err) << "\n"; return false; }
		err = cudaMalloc(&m_dSortedMixture_, sizeof(float) * NUM_MATERIAL_TYPES * (size_t)numParticles);
		if (err != cudaSuccess) { std::cerr << "cudaMalloc m_dSortedMixture_ failed: " << cudaGetErrorString(err) << "\n"; return false; }
	}

	if (numCells > 0) {
		err = cudaMalloc(&m_dCellStart_, sizeof(unsigned int) * (size_t)numCells);
		if (err != cudaSuccess) { std::cerr << "cudaMalloc m_dCellStart_ failed: " << cudaGetErrorString(err) << "\n"; return false; }
		err = cudaMalloc(&m_dCellEnd_, sizeof(unsigned int) * (size_t)numCells);
		if (err != cudaSuccess) { std::cerr << "cudaMalloc m_dCellEnd_ failed: " << cudaGetErrorString(err) << "\n"; return false; }
	}

	m_gridAllocParticles_ = numParticles;
	m_gridAllocCells_ = numCells;

	return true;
}