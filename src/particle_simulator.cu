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

        // Improved boundary handling:
        // - use restitution (typically small or zero) for normal bounce
        // - apply tangential friction to remove excessive sliding
        // - apply a small penetration-correction impulse (pos already clamped) to push particles out
        // This reduces bounciness and prevents hard clamping that causes stacking.
        const float boundaryRestitution = 0.0f;   // 0 = inelastic, 1 = fully elastic
        const float boundaryFriction    = 0.35f;  // fraction of tangential velocity removed on contact
        const float penetrationStiffness = 50.0f; // corrective impulse strength (tune as needed)

        float3 worldMin = cudaParams.worldOrigin;
        float3 worldMax = make_float3(cudaParams.worldOrigin.x + cudaParams.worldSize.x,
            cudaParams.worldOrigin.y + cudaParams.worldSize.y,
            cudaParams.worldOrigin.z + cudaParams.worldSize.z);

        const float r = cudaParams.particleRadius;

        // X axis
        if (pos.x > worldMax.x - r) {
            float penetration = pos.x - (worldMax.x - r);
            pos.x = worldMax.x - r;

            // remove outward normal velocity (reduce bounce)
            if (vel.x > 0.0f) {
                vel.x = -boundaryRestitution * vel.x;
            }

            // tangential friction
            vel.y *= (1.0f - boundaryFriction);
            vel.z *= (1.0f - boundaryFriction);

            // small corrective impulse to push inside if still penetrating due to numerical error
            vel.x += -penetration * penetrationStiffness * deltaTime;
        }
        if (pos.x < worldMin.x + r) {
            float penetration = (worldMin.x + r) - pos.x;
            pos.x = worldMin.x + r;

            if (vel.x < 0.0f) {
                vel.x = -boundaryRestitution * vel.x;
            }

            vel.y *= (1.0f - boundaryFriction);
            vel.z *= (1.0f - boundaryFriction);

            vel.x += penetration * penetrationStiffness * deltaTime;
        }

        // Y axis
        if (pos.y > worldMax.y - r) {
            float penetration = pos.y - (worldMax.y - r);
            pos.y = worldMax.y - r;

            if (vel.y > 0.0f) {
                vel.y = -boundaryRestitution * vel.y;
            }

            vel.x *= (1.0f - boundaryFriction);
            vel.z *= (1.0f - boundaryFriction);

            vel.y += -penetration * penetrationStiffness * deltaTime;
        }
        if (pos.y < worldMin.y + r) {
            float penetration = (worldMin.y + r) - pos.y;
            pos.y = worldMin.y + r;

            if (vel.y < 0.0f) {
                vel.y = -boundaryRestitution * vel.y;
            }

            vel.x *= (1.0f - boundaryFriction);
            vel.z *= (1.0f - boundaryFriction);

            vel.y += penetration * penetrationStiffness * deltaTime;
        }

        // Z axis
        if (pos.z > worldMax.z - r) {
            float penetration = pos.z - (worldMax.z - r);
            pos.z = worldMax.z - r;

            if (vel.z > 0.0f) {
                vel.z = -boundaryRestitution * vel.z;
            }

            vel.x *= (1.0f - boundaryFriction);
            vel.y *= (1.0f - boundaryFriction);

            vel.z += -penetration * penetrationStiffness * deltaTime;
        }
        if (pos.z < worldMin.z + r) {
            float penetration = (worldMin.z + r) - pos.z;
            pos.z = worldMin.z + r;

            if (vel.z < 0.0f) {
                vel.z = -boundaryRestitution * vel.z;
            }

            vel.x *= (1.0f - boundaryFriction);
            vel.y *= (1.0f - boundaryFriction);

            vel.z += penetration * penetrationStiffness * deltaTime;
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
    gridPos.x = gridPos.x & (cudaParams.gridSize.x - 1); // wrap grid, assumes size is power of 2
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

// SPH smoothing kernels (simplified forms)
// h is smoothing radius (in this file we choose h = 2 * particleRadius)
__device__ inline float poly6_kernel(float r, float h)
{
    if (r >= 0.0f && r <= h) {
        float hr = (h * h - r * r);
        // coefficient: 315 / (64 * pi * h^9) // TODO simplify the constant
        float coeff = 315.0f / (64.0f * CUDART_PI_F * powf(h, 9));
        return coeff * hr * hr * hr;
    }
    return 0.0f;
}

__device__ inline float spiky_grad_coeff(float r, float h)
{
    if (r > 0.0f && r <= h) {
        float coeff = 45.0f / (CUDART_PI_F * powf(h, 6));
        return coeff * (h - r) * (h - r);
    }
    return 0.0f;
}

__device__ inline float viscosity_laplace_coeff(float r, float h)
{
    if (r >= 0.0f && r <= h) {
        // coefficient: 45 / (pi * h^6) * (h - r)
        float coeff = 45.0f / (CUDART_PI_F * powf(h, 6));
        return coeff * (h - r);
    }
    return 0.0f;
}

__device__ float3 sphInteraction(float3 posA, float3 posB, float3 velA, float3 velB)
{
    //return make_float3(1.0, 0.0, 0.0f);

    const float eps = 1e-6f;
    float3 rel = posB - posA;
    float r = length(rel);

    // smoothing radius h
    float h = 2.0f * cudaParams.particleRadius;

    if (r <= 0.0f || r >= h) {
        return make_float3(0.0f);
    }

    // Treat refMass as rest density (rho0). Use a safer local density estimate:
    // anchor the estimate around rho0 so we never divide by a tiny value when particles
    // are near the edge of the kernel (Wij -> small). Previously densityEstimate = rho0 * Wij
    // could become ~0 and produce enormous accelerations.
    float rho0 = cudaParams.refMass;
    float Wij = poly6_kernel(r, h);
    float densityEstimate = rho0 * (1.0f + Wij) + eps; // safer, stays O(rho0)

    // pressure (linearized)
    float pressureA = cudaParams.bulk_modulus * (densityEstimate - rho0);

    // pressure "force" per unit mass (approximate acceleration)
    float sgrad = spiky_grad_coeff(r, h);
    float3 grad = (r > eps) ? (rel / r) : make_float3(0.0f);
    float3 pressureAcc = -(pressureA / densityEstimate) * (sgrad * grad);

    // viscosity contribution (per-unit-mass)
    float vlap = viscosity_laplace_coeff(r, h);
    float3 viscAcc = cudaParams.viscosity * (velB - velA) / densityEstimate * vlap;

    float3 result = pressureAcc + viscAcc;

    // Safety clamp to avoid catastrophic accelerations due to parameter issues.
    const float maxAcc = 1e4f;
    float mag2 = dot(result, result);
    if (mag2 > maxAcc * maxAcc) {
        float inv = rsqrtf(mag2);
        result *= (maxAcc * inv);
    }

    return result;
}

// collide a particle against all other particles in a given cell
__device__ float3 collideCell(int3    gridPos,
    uint    index,
    float3  pos,
    float3  vel,
    float3* oldPos,
    float3* oldVel,
    uint* cellStart,
    uint* cellEnd)
{
    uint gridHash = calcGridHash(gridPos);

    // get start and end of bucket for this cell
    uint startIndex = cellStart[gridHash];
    uint endIndex = cellEnd[gridHash];
    float3 dv = make_float3(0.0f);
    if (startIndex != 0xffffffff) // cell is not empty
    {
        for (uint j = startIndex; j < endIndex; j++) {
            if (j != index) // check not self
            {
                float3 pos2 = oldPos[j];
                float3 vel2 = oldVel[j];

                dv += sphInteraction(pos, pos2, vel, vel2);
            }
        }
    }

    return dv;
}

__global__ void collideD(
    float3* newVel,            // output: new velocity (float3)
    float3* oldPos,            // input: sorted positions (float3)
    float3* oldVel,            // input: sorted velocities (float3)
    uint* gridParticleIndex, // input: sorted particle indices
    uint* cellStart,
    uint* cellEnd,
    uint    numParticles,
    float   deltaTime)
{
    uint index = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;

    if (index >= numParticles)
        return;

    // read particle data from sorted arrays
    float3 pos = oldPos[index];
    float3 vel = oldVel[index];

    // get address in grid
    int3 gridPos = calcGridPos(pos);

    // examine neighbouring cells and accumulate acceleration contributions
    float3 dv = make_float3(0.0f);

    for (int z = -1; z <= 1; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                int3 neighbourPos = gridPos + make_int3(x, y, z);
                // collideCell now uses float3* for oldPos/oldVel and returns acceleration-like contribution
                dv += collideCell(neighbourPos, index, pos, vel, oldPos, oldVel, cellStart, cellEnd);
            }
        }
    }

    // convert acceleration -> delta-velocity for this timestep
    dv = dv * deltaTime;

    // write new velocity back to original unsorted location
    uint originalIndex = gridParticleIndex[index];
    newVel[originalIndex] = make_float3(vel.x + dv.x, vel.y + dv.y, vel.z + dv.z);
}


// Brute-force collide kernel: compare every particle to every other particle.
// This is an alternative to collideD for debugging (O(N^2) work).
__global__ void collideD_bruteforce(
    float3* newVel,            // output: new velocity (float3)
    float3* oldPos,            // input: sorted positions (float3)
    float3* oldVel,            // input: sorted velocities (float3)
    uint*   gridParticleIndex, // input: sorted->original index mapping
    uint    numParticles,
    float   deltaTime)
{
    uint index = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= numParticles)
        return;

    // read particle data from sorted arrays
    float3 pos = oldPos[index];
    float3 vel = oldVel[index];

    // accumulate acceleration-like contributions from every other particle
    float3 dv = make_float3(0.0f);

    for (uint j = 0; j < numParticles; ++j) {
        if (j == index) continue;

        float3 pos2 = oldPos[j];
        float3 vel2 = oldVel[j];

        dv += sphInteraction(pos, pos2, vel, vel2);
    }

    // convert acceleration -> delta-velocity for this timestep
    dv = dv * deltaTime;

    // write new velocity back to original unsorted location (preserve same mapping as collideD)
    uint originalIndex = gridParticleIndex[index];
    newVel[originalIndex] = make_float3(vel.x + dv.x, vel.y + dv.y, vel.z + dv.z);
}


// Grid-accelerated two-pass SPH kernels: density then forces using cellStart/cellEnd.
// This replaces the brute-force two-pass approach and uses the existing grid data.

__global__ void computeDensityGridD(
    float* densities,      // output: per-particle density (sorted order)
    float3* sortedPos,     // input: sorted positions
    uint*   cellStart,
    uint*   cellEnd,
    uint    numParticles)
{
    uint idx = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (idx >= numParticles) return;

    const float h = 2.0f * cudaParams.particleRadius;
    const float particleMass = 1.0f;
    const float eps = 1e-6f;

    float rho = 0.0f;
    float3 p = sortedPos[idx];

    int3 gridPos = calcGridPos(p);

    // search neighbours in 3x3x3 cells
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int3 neighbourPos = gridPos + make_int3(x, y, z);
                uint hash = calcGridHash(neighbourPos);
                uint startIndex = cellStart[hash];
                if (startIndex == 0xffffffff) continue;
                uint endIndex = cellEnd[hash];
                for (uint j = startIndex; j < endIndex; ++j) {
                    float3 pj = sortedPos[j];
                    float r = length(p - pj);
                    if (r <= h) {
                        rho += particleMass * poly6_kernel(r, h);
                    }
                }
            }
        }
    }

    densities[idx] = rho + eps;
}

__global__ void computeForcesGridD(
    float3* newVel,         // output: new velocity (unsorted index)
    float3* sortedPos,      // input: sorted positions
    float3* sortedVel,      // input: sorted velocities
    uint*   gridParticleIndex, // mapping sortedIndex -> originalIndex
    float*  densities,      // input: per-particle densities (sorted order)
    uint*   cellStart,
    uint*   cellEnd,
    uint    numParticles,
    float   deltaTime)
{
    uint i = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (i >= numParticles) return;

    const float h = 2.0f * cudaParams.particleRadius;
    const float particleMass = 1.0f;
    const float restDensity = cudaParams.refMass;
    const float eps = 1e-6f;

    float3 pos_i = sortedPos[i];
    float3 vel_i = sortedVel[i];
    float rho_i = densities[i];
    float p_i = cudaParams.bulk_modulus * (rho_i - restDensity);

    float3 acc = make_float3(0.0f);

    int3 gridPos = calcGridPos(pos_i);

    // accumulate from neighbours within neighbouring cells
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int3 neighbourPos = gridPos + make_int3(x, y, z);
                uint hash = calcGridHash(neighbourPos);
                uint startIndex = cellStart[hash];
                if (startIndex == 0xffffffff) continue;
                uint endIndex = cellEnd[hash];
                for (uint j = startIndex; j < endIndex; ++j) {
                    if (j == i) continue;
                    float3 pos_j = sortedPos[j];
                    float3 vel_j = sortedVel[j];

                    float3 rel = pos_j - pos_i;
                    float r = length(rel);
                    if (r <= 0.0f || r >= h) continue;

                    float rho_j = densities[j];
                    float p_j = cudaParams.bulk_modulus * (rho_j - restDensity);

                    float sgrad = spiky_grad_coeff(r, h);
                    float3 grad = (r > eps) ? (rel / r) : make_float3(0.0f);

                    // symmetric pressure formulation (per-unit-mass acceleration)
                    float pressureFactor = (p_i / (rho_i * rho_i)) + (p_j / (rho_j * rho_j));
                    float3 pressureAcc = -particleMass * pressureFactor * (sgrad * grad);

                    // viscosity term (per-unit-mass)
                    float vlap = viscosity_laplace_coeff(r, h);
                    float3 viscAcc = cudaParams.viscosity * particleMass * (vel_j - vel_i) / rho_j * vlap;

                    acc += pressureAcc + viscAcc;
                }
            }
        }
    }

    // safety clamp
    const float maxAcc = 1e4f;
    float accMag2 = dot(acc, acc);
    if (accMag2 > maxAcc * maxAcc) {
        acc *= (maxAcc * rsqrtf(accMag2));
    }

    float3 new_v = vel_i + acc * deltaTime;

    uint originalIndex = gridParticleIndex[i];
    newVel[originalIndex] = new_v;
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
        // Grid-accelerated two-pass SPH:
        // 1) compute per-particle density using neighboring cells
        // 2) compute forces using neighboring cells and densities

        // allocate per-particle density buffer on device (sorted order)
        float* d_densities = nullptr;
        size_t bytes = sizeof(float) * (size_t)numParticles;
        checkCudaErrors(cudaMalloc((void**)&d_densities, bytes));

        // density pass
        {
            uint numThreads, numBlocks;
            computeGridSize(numParticles, 128, numBlocks, numThreads);
            computeDensityGridD << <numBlocks, numThreads >> > (d_densities, (float3*)sortedPos, cellStart, cellEnd, numParticles);
            getLastCudaError("Kernel execution failed: computeDensityGridD");
        }

        // forces pass
        {
            uint numThreads, numBlocks;
            computeGridSize(numParticles, 64, numBlocks, numThreads);
            computeForcesGridD << <numBlocks, numThreads >> > ((float3*)newVel,
                (float3*)sortedPos,
                (float3*)sortedVel,
                gridParticleIndex,
                d_densities,
                cellStart,
                cellEnd,
                numParticles,
                deltaTime);


            getLastCudaError("Kernel execution failed: computeForcesGridD");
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
