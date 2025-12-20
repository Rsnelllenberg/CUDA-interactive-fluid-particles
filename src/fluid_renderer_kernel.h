#pragma once
#include <cuda_runtime.h>
#include "NVIDIA_classes/helper_math.h"
#include "preCalculatedRayValues.h"


struct Mat4 {
	float m[16];
};

extern "C" {
    // set precomputed per-frame/device constants used by the CUDA kernel
    void setPrecomputedParams(PreCalculatedRayValues* preCalculatedRayValues);

    void waterRenderer(void* devPtr, int width, int height, const float* invPVMatrix,
        int numParticles,
        float3 bboxMin, float3 bboxMax,
        const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells);

    void debugRenderer(void* devPtr, int width, int height, const float* invPVMatrix,
        int numParticles,
        float3 bboxMin, float3 bboxMax,
        const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells);

    void materialDebugRenderer(void* devPtr, int width, int height, const float* invPVMatrix,
        int numParticles,
        float3 bboxMin, float3 bboxMax,
        const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells,
        const float* d_sortedMixture);

    // Set / clear device-side environment map texture objects.
    // - texObjects: pointer to host array of up to 6 cudaTextureObject_t handles (one per cube face).
    //               If nullptr, the device-side array will be cleared (zeros).
    // - count: number of entries in texObjects (max 6).
    void setEnvMap(const cudaTextureObject_t* texObjects, int count);
}