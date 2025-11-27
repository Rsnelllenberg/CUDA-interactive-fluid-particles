#pragma once
#include <cuda_runtime.h>
#include "simulation_params.h"
#include "NVIDIA_classes/helper_math.h"

#ifdef __CUDACC__
extern __constant__ SimParams cudaParams;
#endif

// device helper: compute grid cell from world position
__device__ inline int3 calcGridPos(float3 p)
{
    int3 gridPos;
    gridPos.x = floorf((p.x - cudaParams.worldOrigin.x) / cudaParams.cellSize);
    gridPos.y = floorf((p.y - cudaParams.worldOrigin.y) / cudaParams.cellSize);
    gridPos.z = floorf((p.z - cudaParams.worldOrigin.z) / cudaParams.cellSize);
    return gridPos;
}

// device helper: compute grid hash (wraps with bitmask, requires power-of-two gridSize)
__device__ inline unsigned int calcGridHash(int3 gridPos)
{
    gridPos.x = gridPos.x & (cudaParams.gridSize.x - 1);
    gridPos.y = gridPos.y & (cudaParams.gridSize.y - 1);
    gridPos.z = gridPos.z & (cudaParams.gridSize.z - 1);
    return __umul24(__umul24(gridPos.z, cudaParams.gridSize.y), cudaParams.gridSize.x)
        + __umul24(gridPos.y, cudaParams.gridSize.x) + gridPos.x;
}

// Forward-declare kernels (defined in hashgrid_functions.cu)
extern "C" {
    __global__ void calcHashD(unsigned int* gridParticleHash, unsigned int* gridParticleIndex, float3* pos, unsigned int numParticles);
    __global__ void reorderDataAndFindCellStartD(unsigned int* cellStart, unsigned int* cellEnd,
        float3* sortedPos, float3* sortedVel, unsigned int* gridParticleHash, unsigned int* gridParticleIndex,
        float3* oldPos, float3* oldVel, unsigned int numParticles);
}

// Make small helpers inline to avoid multiple-definition on link
static inline unsigned int iDivUp(unsigned int a, unsigned int b) {
    return (a % b != 0) ? (a / b + 1) : (a / b);
}

static inline void computeGridSize(unsigned int n, unsigned int blockSize, unsigned int& numBlocks, unsigned int& numThreads)
{
    numThreads = (n < blockSize) ? n : blockSize;
    numBlocks = iDivUp(n, numThreads);
}