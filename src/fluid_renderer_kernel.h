#pragma once
#include <cuda_runtime.h>
#include "NVIDIA_classes/helper_math.h"

extern "C" {
    void launchVolumeFromPBO(void* devPtr, int width, int height, const float* invPVMatrix,
        const float* d_particles_xyz, int numParticles, float supportRadius,
        float3 bboxMin, float3 bboxMax,
        const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells,
        cudaTextureObject_t envMapTex);
}