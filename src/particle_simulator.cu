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

// This file is based on the NVIDIA particle system demo but has been modified.

#include <cooperative_groups.h>
#include <math.h>
#include <stdio.h>
#include <device_launch_parameters.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdlib>

#include "NVIDIA_classes/helper_cuda.h"
#include "NVIDIA_classes/helper_string.h"
#include "NVIDIA_classes/helper_timer.h"  
#include "NVIDIA_classes/helper_math.h"

#include "thrust/device_ptr.h"
#include "thrust/for_each.h"
#include "thrust/iterator/zip_iterator.h"
#include "thrust/sort.h"

namespace cg = cooperative_groups;

#include "particle_simulator.h"
#include "math_constants.h"
#include "simulation_params.h"


__constant__ SimParams cudaParams;

struct integrate_functor
{
    float deltaTime;

    __host__ __device__ integrate_functor(float delta_time)
        : deltaTime(delta_time)
    {
    }

    template <typename Tuple> __device__ void operator()(Tuple t)
    {
        // now using float3 layout
        volatile float3 posData = thrust::get<0>(t);
        volatile float3 velData = thrust::get<1>(t);
        float3          pos = make_float3(posData.x, posData.y, posData.z);
        float3          vel = make_float3(velData.x, velData.y, velData.z);

        // apply gravity only on Y axis (gravity is a scalar in SimParams)
        vel.y += cudaParams.gravity * deltaTime;

        // integrate position
        pos += vel * deltaTime;

        float3 worldMin = cudaParams.worldOrigin;
        float3 worldMax = make_float3(cudaParams.worldOrigin.x + cudaParams.worldSize.x,
            cudaParams.worldOrigin.y + cudaParams.worldSize.y,
            cudaParams.worldOrigin.z + cudaParams.worldSize.z);

        const float r = cudaParams.particleRadius;

        // X axis
        if (pos.x > worldMax.x - r) {
            float penetration = pos.x - (worldMax.x - r);
            pos.x = worldMax.x - r;
            vel.x = 0.0f;
        }
        if (pos.x < worldMin.x + r) {
            float penetration = (worldMin.x + r) - pos.x;
            pos.x = worldMin.x + r;
			vel.x = 0.0f;
        }

        // Y axis
        if (pos.y > worldMax.y - r) {
            float penetration = pos.y - (worldMax.y - r);
            pos.y = worldMax.y - r;
			vel.y = 0.0f;
        }
        if (pos.y < worldMin.y + r) {
            float penetration = (worldMin.y + r) - pos.y;
            pos.y = worldMin.y + r;
			vel.y = 0.0f;
        }

        // Z axis
        if (pos.z > worldMax.z - r) {
            float penetration = pos.z - (worldMax.z - r);
            pos.z = worldMax.z - r;
			vel.z = 0.0f;
         
        }
        if (pos.z < worldMin.z + r) {
            float penetration = (worldMin.z + r) - pos.z;
            pos.z = worldMin.z + r;
			vel.z = 0.0f;
        }

        // store new position and velocity (float3)
        thrust::get<0>(t) = make_float3(pos.x, pos.y, pos.z);
        thrust::get<1>(t) = make_float3(vel.x, vel.y, vel.z);
    }
};

// calculate position in uniform grid
__device__ int3 calcGridPos(float3 p)
{
    int3 gridPos;
    // SimParams::cellSize is scalar in the provided SimParams; use it here
    gridPos.x = floorf((p.x - cudaParams.worldOrigin.x) / cudaParams.cellSize);
    gridPos.y = floorf((p.y - cudaParams.worldOrigin.y) / cudaParams.cellSize);
    gridPos.z = floorf((p.z - cudaParams.worldOrigin.z) / cudaParams.cellSize);
    return gridPos;
}

// calculate address in grid from position (clamping to edges)
__device__ uint calcGridHash(int3 gridPos)
{
    // wrap grid, assumes size is power of 2
    gridPos.x = gridPos.x & (cudaParams.gridSize.x - 1);
    gridPos.y = gridPos.y & (cudaParams.gridSize.y - 1);
    gridPos.z = gridPos.z & (cudaParams.gridSize.z - 1);
    return __umul24(__umul24(gridPos.z, cudaParams.gridSize.y), cudaParams.gridSize.x)
        + __umul24(gridPos.y, cudaParams.gridSize.x) + gridPos.x;
}

// calculate grid hash value for each particle
__global__ void calcHashD(uint* gridParticleHash,  // output
    uint* gridParticleIndex, // output
    float3* pos,               // input: positions (float3)
    uint    numParticles)
{
    uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;

    if (index >= numParticles)
        return;

    volatile float3 p = pos[index];

    // get address in grid
    int3 gridPos = calcGridPos(make_float3(p.x, p.y, p.z));
    uint hash = calcGridHash(gridPos);

    // store grid hash and particle index
    gridParticleHash[index] = hash;
    gridParticleIndex[index] = index;
}

// rearrange particle data into sorted order, and find the start of each cell
// in the sorted hash array
__global__ void reorderDataAndFindCellStartD(uint* cellStart,         // output: cell start index
    uint* cellEnd,           // output: cell end index
    float3* sortedPos,         // output: sorted positions (float3)
    float3* sortedVel,         // output: sorted velocities (float3)
    uint* gridParticleHash,  // input: sorted grid hashes
    uint* gridParticleIndex, // input: sorted particle indices
    float3* oldPos,            // input: position array (float3)
    float3* oldVel,            // input: velocity array (float3)
    uint    numParticles)
{
    // Handle to thread block group
    cg::thread_block       cta = cg::this_thread_block();
    extern __shared__ uint sharedHash[]; // blockSize + 1 elements
    uint                   index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;

    uint hash;

    // handle case when no. of particles not multiple of block size
    if (index < numParticles) {
        hash = gridParticleHash[index];

        // Load hash data into shared memory so that we can look
        // at neighboring particle's hash value without loading
        // two hash values per thread
        sharedHash[threadIdx.x + 1] = hash;

        if (index > 0 && threadIdx.x == 0) {
            // first thread in block must load neighbor particle hash
            sharedHash[0] = gridParticleHash[index - 1];
        }
    }

    cg::sync(cta);

    if (index < numParticles) {
        if (index == 0 || hash != sharedHash[threadIdx.x]) {
            cellStart[hash] = index;

            if (index > 0)
                cellEnd[sharedHash[threadIdx.x]] = index;
        }

        if (index == numParticles - 1) {
            cellEnd[hash] = index + 1;
        }

        // Now use the sorted index to reorder the pos and vel data
        uint   sortedIndex = gridParticleIndex[index];
        float3 pos = oldPos[sortedIndex];
        float3 vel = oldVel[sortedIndex];

        sortedPos[index] = pos;
        sortedVel[index] = vel;
    }
}

// ---------------------- SPH helper device functions and kernels ----------------------
//
// Two-pass SPH: compute densities, then compute forces and write new velocities.
// Uses cellStart/cellEnd produced earlier for neighbor lookup.
//
// Notes:
// - Support radius h is taken from cudaParams.cellSize (comment in SimParams says cellSize usually 2*particleRadius).
// - Mass is taken from cudaParams.refMass.
// - Rest density and pressure stiffness are chosen as sensible defaults for a water-like demo.
// - This is a simple solver approximating incompressibility by using a large pressure stiffness.
// -----------------------------------------------------------------------------------

__device__ inline float poly6_kernel(float r2, float h)
{
    // poly6 kernel: W(r) = 315/(64*pi*h^9) * (h^2 - r^2)^3 for 0 <= r <= h
    const float PI_F = 3.14159265358979323846f;
    float h2 = h * h;
    if (r2 >= h2) return 0.0f;
    float diff = (h2 - r2);
    // compute normalization factor once (could be optimized further)
    float h9 = h2 * h2 * h2 * h; // h^8 * h = h^9 (h2^3 * h)
    // 315/(64*pi*h^9)
    float factor = 315.0f / (64.0f * PI_F * h9);
    float diff3 = diff * diff * diff;
    return factor * diff3;
}

__device__ inline float3 spiky_gradient(const float3& rVec, float r, float h)
{
    // spiky gradient: gradW = -45/(pi*h^6) * (h - r)^2 * r_hat
    const float PI_F = 3.14159265358979323846f;
    if (r <= 0.0f || r >= h) return make_float3(0.0f, 0.0f, 0.0f);
    float coeff = -45.0f / (PI_F * powf(h, 6.0f));
    float k = (h - r) * (h - r);
    float invr = 1.0f / r;
    float3 grad = rVec * (coeff * k * invr);
    return grad;
}

__device__ inline float viscosity_laplacian(float r, float h)
{
    // viscosity laplacian: 45/(pi*h^6) * (h - r)
    const float PI_F = 3.14159265358979323846f;
    if (r >= h) return 0.0f;
    float coeff = 45.0f / (PI_F * powf(h, 6.0f));
    return coeff * (h - r);
}

// Kernel: compute densities for each particle (sorted arrays)
__global__ void computeDensityD(float* densities,
    float3* sortedPos,
    uint* cellStart,
    uint* cellEnd,
    uint numParticles)
{
    uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= numParticles) return;

    float3 pos = sortedPos[index];
    float h = cudaParams.cellSize;
    float mass = cudaParams.refMass;

    // Determine grid cell
    int3 gridPos = calcGridPos(pos);

    float density = 0.0f;

    // Loop over neighbor cells (-1..1 in each axis)
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int3 neighborCell = make_int3(gridPos.x + x, gridPos.y + y, gridPos.z + z);
                uint hash = calcGridHash(neighborCell);
                uint start = cellStart[hash];
                if (start == 0xffffffffu) continue;
                uint end = cellEnd[hash];
                for (uint j = start; j < end; ++j) {
                    float3 posj = sortedPos[j];
                    float3 r = pos - posj;
                    float r2 = dot(r, r);
                    density += mass * poly6_kernel(r2, h);
                }
            }
        }
    }

    // Ensure non-zero density
    densities[index] = max(density, 1e-6f);
}

// Kernel: compute forces and update velocities, write back to original order (using gridParticleIndex)
__global__ void computeForcesD(float3* newVelOut, // pointer to original-order velocities (as float3)
    float3* sortedPos,
    float3* sortedVel,
    uint* gridParticleIndex,
    uint* cellStart,
    uint* cellEnd,
    float* densities,
    uint numParticles,
    float deltaTime)
{
    uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= numParticles) return;

    float3 pos = sortedPos[index];
    float3 vel = sortedVel[index];
    float h = cudaParams.cellSize;
    float mass = cudaParams.refMass;
    float mu = cudaParams.viscosity;

    // Physics parameters for demo (water-like):
    const float restDensity = 1000.0f;         // kg/m^3 (demo)
    const float pressureStiffness = 2000.0f;   // higher makes fluid less compressible (tunable)

    float density_i = densities[index];
    float pressure_i = pressureStiffness * max(density_i - restDensity, 0.0f);

    float3 forcePressure = make_float3(0.0f, 0.0f, 0.0f);
    float3 forceViscosity = make_float3(0.0f, 0.0f, 0.0f);

    int3 gridPos = calcGridPos(pos);

    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int3 neighborCell = make_int3(gridPos.x + x, gridPos.y + y, gridPos.z + z);
                uint hash = calcGridHash(neighborCell);
                uint start = cellStart[hash];
                if (start == 0xffffffffu) continue;
                uint end = cellEnd[hash];
                for (uint j = start; j < end; ++j) {
                    if (j == index) continue;
                    float3 posj = sortedPos[j];
                    float3 velj = sortedVel[j];
                    float3 rVec = pos - posj;
                    float r = sqrtf(dot(rVec, rVec));
                    if (r >= h) continue;

                    float density_j = densities[j];
                    float pressure_j = pressureStiffness * max(density_j - restDensity, 0.0f);

                    // pressure force contribution
                    float3 gradW = spiky_gradient(rVec, r, h);
                    // symmetric pressure term
                    float pressureTermScalar = -mass * (pressure_i / (density_i * density_i) + pressure_j / (density_j * density_j)) * 0.5f;
                    forcePressure += gradW * pressureTermScalar;

                    // viscosity contribution
                    float lapVisc = viscosity_laplacian(r, h);
                    forceViscosity += mu * mass * (velj - vel) / density_j * lapVisc;
                }
            }
        }
    }

    // acceleration = (pressure + viscosity) (note: pressure force already includes negation)
    float3 accel = (forcePressure + forceViscosity);
    // add gravity as acceleration (gravity is scalar applied to Y)
    accel.y += cudaParams.gravity;

    // integrate velocity semi-implicitly
    vel += accel * deltaTime;

    // Boundary handling is performed during integration step; here just write velocity back.
    // Scatter back to original particle order
    uint originalIndex = gridParticleIndex[index];
    newVelOut[originalIndex] = vel;
}

extern "C"
{

    void cudaInit()
    {
        int devID;
        devID = gpuGetMaxGflopsDeviceId();
        checkCudaErrors(cudaSetDevice(devID));
        int major = 0, minor = 0;
        checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, devID));
        checkCudaErrors(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, devID));
        printf("GPU Device %d: \"%s\" with compute capability %d.%d\n\n",
            devID, _ConvertSMVer2ArchName(major, minor), major, minor);
    }

    // copy m_params into device constant memory
    void setSimParams(SimParams* params)
    {
        // copy parameters to constant memory
        checkCudaErrors(cudaMemcpyToSymbol(cudaParams, params, sizeof(SimParams)));
    }

    // Round a / b to nearest higher integer value
    uint iDivUp(uint a, uint b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

    // compute grid and thread block size for a given number of elements
    void computeGridSize(uint n, uint blockSize, uint& numBlocks, uint& numThreads)
    {
        numThreads = min(blockSize, n);
        numBlocks = iDivUp(n, numThreads);
    }

    void integrateSystem(float* pos, float* vel, float deltaTime, uint numParticles)
    {
        // treat host/device buffers as arrays of float3
        thrust::device_ptr<float3> d_pos3((float3*)pos);
        thrust::device_ptr<float3> d_vel3((float3*)vel);

        thrust::for_each(thrust::make_zip_iterator(thrust::make_tuple(d_pos3, d_vel3)),
            thrust::make_zip_iterator(thrust::make_tuple(d_pos3 + numParticles, d_vel3 + numParticles)),
            integrate_functor(deltaTime));
    }

    void calcHash(uint* gridParticleHash, uint* gridParticleIndex, float* pos, int numParticles)
    {
        uint numThreads, numBlocks;
        computeGridSize(numParticles, 256, numBlocks, numThreads);

        // execute the kernel (pos is float3*)
        calcHashD << <numBlocks, numThreads >> > (gridParticleHash, gridParticleIndex, (float3*)pos, numParticles);

        // check if kernel invocation generated an error
        getLastCudaError("Kernel execution failed");
    }

    void reorderDataAndFindCellStart(uint* cellStart,
        uint* cellEnd,
        float* sortedPos,
        float* sortedVel,
        uint* gridParticleHash,
        uint* gridParticleIndex,
        float* oldPos,
        float* oldVel,
        uint   numParticles,
        uint   numCells)
    {
        uint numThreads, numBlocks;
        computeGridSize(numParticles, 256, numBlocks, numThreads);

        // set all cells to empty
        checkCudaErrors(cudaMemset(cellStart, 0xffffffff, numCells * sizeof(uint)));

        uint smemSize = sizeof(uint) * (numThreads + 1);
        reorderDataAndFindCellStartD << <numBlocks, numThreads, smemSize >> > (cellStart,
            cellEnd,
            (float3*)sortedPos,
            (float3*)sortedVel,
            gridParticleHash,
            gridParticleIndex,
            (float3*)oldPos,
            (float3*)oldVel,
            numParticles);
        getLastCudaError("Kernel execution failed: reorderDataAndFindCellStartD");
    }


    void collide(float* newVel,
        float* sortedPos,
        float* sortedVel,
        uint* gridParticleIndex,
        uint* cellStart,
        uint* cellEnd,
        uint   numParticles,
        uint   numCells,
        float  deltaTime)
    {
        // Grid-accelerated SPH:
        // Two-pass approach: compute densities, then forces and velocities.
        // Allocate temporary density buffer on device.
        float* d_densities = nullptr;
        size_t bytes = numParticles * sizeof(float);
        checkCudaErrors(cudaMalloc((void**)&d_densities, bytes));

        // compute densities
        {
            uint numThreads, numBlocks;
            computeGridSize(numParticles, 256, numBlocks, numThreads);
            computeDensityD << <numBlocks, numThreads >> > (d_densities, (float3*)sortedPos, cellStart, cellEnd, numParticles);
            getLastCudaError("Kernel execution failed: computeDensityD");
        }

        // compute forces and write new velocities (scatter back to original order)
        {
            uint numThreads, numBlocks;
            computeGridSize(numParticles, 256, numBlocks, numThreads);
            computeForcesD << <numBlocks, numThreads >> > ((float3*)newVel, (float3*)sortedPos, (float3*)sortedVel,
                gridParticleIndex, cellStart, cellEnd, d_densities, numParticles, deltaTime);
            getLastCudaError("Kernel execution failed: computeForcesD");
        }

        checkCudaErrors(cudaFree(d_densities));
    }

    void sortParticles(uint* dGridParticleHash, uint* dGridParticleIndex, uint numParticles)
    {
        thrust::sort_by_key(thrust::device_ptr<uint>(dGridParticleHash),
            thrust::device_ptr<uint>(dGridParticleHash + numParticles),
            thrust::device_ptr<uint>(dGridParticleIndex));
    }

} // extern "C"
