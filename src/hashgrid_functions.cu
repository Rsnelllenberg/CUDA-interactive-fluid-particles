/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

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
    float3* sortedPos, float3* sortedVel, float* sortedMixture, unsigned int* gridParticleHash, unsigned int* gridParticleIndex,
    float3* oldPos, float3* oldVel, float* oldMixture, unsigned int numParticles)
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
        uint fluidsAmount = NUM_MATERIAL_TYPES;

        for(int c = 0; c < fluidsAmount; c++) {
            float m = oldMixture[fluidsAmount * sortedIndex + c];
            sortedMixture[fluidsAmount * index + c] = m;
		}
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
	float* sortedMixture,
    unsigned int* gridParticleHash,
    unsigned int* gridParticleIndex,
    float* oldPos,
    float* oldVel,
	float* oldMixture,
    unsigned int numParticles,
    unsigned int numCells)
{
    unsigned int numThreads, numBlocks;
    computeGridSize(numParticles, 256, numBlocks, numThreads);
    // set all cells to empty
    checkCudaErrors(cudaMemset(cellStart, 0xffffffff, numCells * sizeof(unsigned int)));
    unsigned int smemSize = sizeof(unsigned int) * (numThreads + 1);
    reorderDataAndFindCellStartD << <numBlocks, numThreads, smemSize >> > (
        cellStart, cellEnd, (float3*)sortedPos, (float3*)sortedVel, sortedMixture,
        gridParticleHash, gridParticleIndex, (float3*)oldPos, (float3*)oldVel, oldMixture, numParticles);
    getLastCudaError("reorderDataAndFindCellStartD kernel");
}