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
__global__ void calcHashD(unsigned int* gridParticleHash, unsigned int* gridParticleIndex, float4* pos, unsigned int numParticles)
{
    unsigned int index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= numParticles) return;

    volatile float4 p4 = pos[index];
    float3 p = make_float3(p4.x, p4.y, p4.z);
    int3 gridPos = calcGridPos(p);
    unsigned int hash = calcGridHash(gridPos);

    gridParticleHash[index] = hash;
    gridParticleIndex[index] = index;
}

// Kernel: reorder into sorted arrays and find cell start/end
__global__ void reorderDataAndFindCellStartD(unsigned int* cellStart, unsigned int* cellEnd,
    float4* sortedPos, float4* sortedVel, unsigned int* gridParticleHash, unsigned int* gridParticleIndex,
    float4* oldPos, float4* oldVel, unsigned int numParticles)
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
        float4 p4 = oldPos[sortedIndex];
        float4 v4 = oldVel[sortedIndex];

        // preserve w component (if any). Write into float4 arrays.
        sortedPos[index] = make_float4(p4.x, p4.y, p4.z, p4.w);
        sortedVel[index] = make_float4(v4.x, v4.y, v4.z, v4.w);
    }
}

// Host wrappers (C linkage) — call these from your application
extern "C" void calcHash(unsigned int* gridParticleHash, unsigned int* gridParticleIndex, float4* pos, int numParticles)
{
    unsigned int numThreads, numBlocks;
    computeGridSize((unsigned int)numParticles, 256, numBlocks, numThreads);
    calcHashD << <numBlocks, numThreads >> > (gridParticleHash, gridParticleIndex, pos, (unsigned int)numParticles);
    getLastCudaError("calcHashD kernel");
}

extern "C" void reorderDataAndFindCellStart(unsigned int* cellStart,
    unsigned int* cellEnd,
    float4* sortedPos,
    float4* sortedVel,
    unsigned int* gridParticleHash,
    unsigned int* gridParticleIndex,
    float4* oldPos,
    float4* oldVel,
    unsigned int numParticles,
    unsigned int numCells)
{
    unsigned int numThreads, numBlocks;
    computeGridSize(numParticles, 256, numBlocks, numThreads);
    // set all cells to empty
    checkCudaErrors(cudaMemset(cellStart, 0xffffffff, numCells * sizeof(unsigned int)));
    unsigned int smemSize = sizeof(unsigned int) * (numThreads + 1);
    reorderDataAndFindCellStartD << <numBlocks, numThreads, smemSize >> > (
        cellStart, cellEnd, sortedPos, sortedVel,
        gridParticleHash, gridParticleIndex, oldPos, oldVel, numParticles);
    getLastCudaError("reorderDataAndFindCellStartD kernel");
}