#include <device_launch_parameters.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>
#include "NVIDIA_classes/helper_cuda.h" // for getLastCudaError / checkCudaErrors if you use them
#include "helper_functions.cuh"

namespace cg = cooperative_groups;

// Kernel: calculate grid hash per particle
__global__ void calcHashD(unsigned int* gridParticleHash, unsigned int* gridParticleIndex, float3* pos, unsigned int numParticles)
{
    unsigned int index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= numParticles) return;

    volatile float3 p = pos[index];
    int3 gridPos = calcGridPos(make_float3(p.x, p.y, p.z));
    unsigned int hash = calcGridHash(gridPos);

    gridParticleHash[index] = hash;
    gridParticleIndex[index] = index;
}

// Kernel: reorder into sorted arrays and find cell start/end
__global__ void reorderDataAndFindCellStartD(unsigned int* cellStart, unsigned int* cellEnd,
    float3* sortedPos, float3* sortedVel, unsigned int* gridParticleHash, unsigned int* gridParticleIndex,
    float3* oldPos, float3* oldVel, unsigned int numParticles)
{
    cg::thread_block cta = cg::this_thread_block();
    extern __shared__ unsigned int sharedHash[]; // blockSize + 1
    unsigned int index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    unsigned int hash = 0;

    if (index < numParticles) {
        hash = gridParticleHash[index];
        sharedHash[threadIdx.x + 1] = hash;
        if (index > 0 && threadIdx.x == 0) {
            sharedHash[0] = gridParticleHash[index - 1];
        }
    }

    cg::sync(cta);

    if (index < numParticles) {
        if (index == 0 || hash != sharedHash[threadIdx.x]) {
            cellStart[hash] = index;
            if (index > 0) cellEnd[sharedHash[threadIdx.x]] = index;
        }

        if (index == numParticles - 1) {
            cellEnd[hash] = index + 1;
        }

        unsigned int sortedIndex = gridParticleIndex[index];
        float3 p = oldPos[sortedIndex];
        float3 v = oldVel[sortedIndex];

        sortedPos[index] = p;
        sortedVel[index] = v;
    }
}

// Host wrappers (C linkage) — call these from your application
extern "C" void calcHash(unsigned int* gridParticleHash, unsigned int* gridParticleIndex, float* pos, int numParticles)
{
    unsigned int numThreads, numBlocks;
    computeGridSize((unsigned int)numParticles, 256, numBlocks, numThreads);
    // pos is float3*
    calcHashD << <numBlocks, numThreads >> > ((unsigned int*)gridParticleHash, (unsigned int*)gridParticleIndex, (float3*)pos, (unsigned int)numParticles);
    getLastCudaError("calcHashD kernel");
}

extern "C" void reorderDataAndFindCellStart(unsigned int* cellStart,
    unsigned int* cellEnd,
    float* sortedPos,
    float* sortedVel,
    unsigned int* gridParticleHash,
    unsigned int* gridParticleIndex,
    float* oldPos,
    float* oldVel,
    unsigned int numParticles,
    unsigned int numCells)
{
    unsigned int numThreads, numBlocks;
    computeGridSize(numParticles, 256, numBlocks, numThreads);
    // set all cells to empty
    checkCudaErrors(cudaMemset(cellStart, 0xffffffff, numCells * sizeof(unsigned int)));
    unsigned int smemSize = sizeof(unsigned int) * (numThreads + 1);
    reorderDataAndFindCellStartD << <numBlocks, numThreads, smemSize >> > (
        cellStart, cellEnd, (float3*)sortedPos, (float3*)sortedVel,
        gridParticleHash, gridParticleIndex, (float3*)oldPos, (float3*)oldVel, numParticles);
    getLastCudaError("reorderDataAndFindCellStartD kernel");
}