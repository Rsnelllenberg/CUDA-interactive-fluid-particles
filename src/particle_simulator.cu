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
#include "helper_functions.cuh"
#include "hashgrid_functions.h"

struct predict_function
{
    float deltaTime;

    __host__ __device__ predict_function(float delta_time)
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

        // store new position and velocity (float3)
        thrust::get<0>(t) = make_float3(pos.x, pos.y, pos.z);
        thrust::get<1>(t) = make_float3(vel.x, vel.y, vel.z);
    }
};

struct predict_to_buf_function
{
    float deltaTime;

    __host__ __device__ predict_to_buf_function(float delta_time)
        : deltaTime(delta_time)
    {
    }

    // Tuple: (origPos, origVel, outPredPos, outPredVel)
    template <typename Tuple> __device__ void operator()(Tuple t)
    {
        // read original position/velocity
        volatile float3 posData = thrust::get<0>(t);
        volatile float3 velData = thrust::get<1>(t);
        float3 pos = make_float3(posData.x, posData.y, posData.z);
        float3 vel = make_float3(velData.x, velData.y, velData.z);

        // apply gravity only on Y axis
        vel.y += cudaParams.gravity * deltaTime;

        // integrate position (simple prediction step)
        pos += vel * deltaTime;

        // write predicted position/velocity into outputs (float3)
        thrust::get<2>(t) = make_float3(pos.x, pos.y, pos.z);
        thrust::get<3>(t) = make_float3(vel.x, vel.y, vel.z);
    }
};


// ---------------------- SPH helper device functions and kernels ----------------------
//
// Two-pass SPH: compute densities, then compute forces and write new velocities.
// Uses cellStart/cellEnd produced earlier for neighbor lookup.
//
// Notes:
// - Support radius h is taken from cudaParams.cellSize (comment in SimParams says cellSize usually 2*particleRadius).
  // - Mass is taken from cudaParams.refMass.
  // - Rest density is computed as the average density across particles at each step.
  // - Pressure stiffness may be taken from cudaParams.bulk_modulus if > 0, otherwise default.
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

__device__ inline float3 very_spiky_gradient(const float3& rVec, float r, float h)
{

    float3 grad = rVec * powf((1.0f-r)/h, 6.0f);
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
// Now also atomically accumulates density sum into densitySum[0]
__global__ void computeDensityD(float* densities,
    float3* predictedPos,
    uint* cellStart,
    uint* cellEnd,
    uint numParticles)
{
    uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= numParticles) return;

    float3 pos = predictedPos[index];
    float h = cudaParams.cellSize;
    float mass = cudaParams.particleMass;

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
                    float3 posj = predictedPos[j];
                    float3 r = pos - posj;
                    float r2 = dot(r, r);
                    density += mass * poly6_kernel(r2, h);
                }
            }
        }
    }

    // Ensure non-zero density
    density = max(density, 1e-6f);
    densities[index] = density;
}

// Kernel: compute forces and update velocities, write back to original order (using gridParticleIndex)
// restDensity is passed in to compute pressure from density deviations.
__global__ void computeForcesD(float3* newVelOut, // pointer to original-order velocities (as float3)
	float3* newPosOut,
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
    float mass = cudaParams.particleMass;
	float restDensity = cudaParams.restDensity;
    float mu = cudaParams.viscosity;

    // pressure stiffness: allow runtime tuning via bulk_modulus if set (>0), otherwise default
    float pressureStiffness = (cudaParams.bulk_modulus > 0.0f) ? cudaParams.bulk_modulus : 2000.0f;

    float density_i = densities[index];
    float pressure_i = pressureStiffness * max(density_i - restDensity, 0.0f);

    float3 forcePressure = make_float3(0.0f, 0.0f, 0.0f);
    float3 forceViscosity = make_float3(0.0f, 0.0f, 0.0f);

    int3 gridPos = calcGridPos(pos);

    // Near-pressure tuning constants (adjust to taste)
    const float nearRadius = 0.5f * h;          // distance inside which near-pressure acts
    const float near_force_multiplier = 5;        // strength of the near-pressure repulsion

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
                    // symmetric pressure term (note: factor 0.5 to be symmetric)
                    float pressureTermScalar = -mass * (pressure_i / (density_i * density_i) + pressure_j / (density_j * density_j)) * 0.5f;
                    forcePressure += gradW * pressureTermScalar;

                    // viscosity contribution
                    float lapVisc = viscosity_laplacian(r, h);
                    forceViscosity += mu * mass * (velj - vel) / density_j * lapVisc;

                    // --- near-pressure (short-range repulsion) to avoid collapse ---
                    // pressure force contribution
                    gradW = very_spiky_gradient(rVec, r, h);
                    forcePressure += gradW * pressureTermScalar * near_force_multiplier;
                }
            }
        }
    }

    // acceleration = (pressure + viscosity) (note: pressure force already includes negation)
    float3 accel = (forcePressure + forceViscosity);
	// add gravity
    accel.y += cudaParams.gravity;

    // integrate velocity semi-implicitly
    vel += accel * deltaTime;
	pos += vel * deltaTime;

    float3 worldMin = cudaParams.worldOrigin;
    float3 worldMax = make_float3(cudaParams.worldOrigin.x + cudaParams.worldSize.x,
        cudaParams.worldOrigin.y + cudaParams.worldSize.y,
        cudaParams.worldOrigin.z + cudaParams.worldSize.z);

    // NOTE: changed boundary handling:
    //  - ignore particle radius when clamping (prevents artificial sticking at radius offset)
    //  - apply a damped reflection (restitution) and tangential friction instead of zeroing velocity
    //  - small velocity threshold to avoid jitter
    const float restitution = 0.6f; // bounce damping (0..1)
    const float velEpsilon = 1e-4f;

    // X axis
    if (pos.x > worldMax.x) {
        float penetration = pos.x - worldMax.x;
        pos.x = worldMax.x;
        vel.x = -vel.x * restitution;
        // nudge if tiny velocities cause sticking/jitter
        if (fabsf(vel.x) < velEpsilon) vel.x = 0.0f;
    }
    if (pos.x < worldMin.x) {
        float penetration = worldMin.x - pos.x;
        pos.x = worldMin.x;
        vel.x = -vel.x * restitution;
        if (fabsf(vel.x) < velEpsilon) vel.x = 0.0f;
    }

    // Y axis
    if (pos.y > worldMax.y) {
        float penetration = pos.y - worldMax.y;
        pos.y = worldMax.y;
        vel.y = -vel.y * restitution;
        if (fabsf(vel.y) < velEpsilon) vel.y = 0.0f;
    }
    if (pos.y < worldMin.y) {
        float penetration = worldMin.y - pos.y;
        pos.y = worldMin.y;
        vel.y = -vel.y * restitution;
        if (fabsf(vel.y) < velEpsilon) vel.y = 0.0f;
    }

    // Z axis
    if (pos.z > worldMax.z) {
        float penetration = pos.z - worldMax.z;
        pos.z = worldMax.z;
        vel.z = -vel.z * restitution;
        if (fabsf(vel.z) < velEpsilon) vel.z = 0.0f;
    }
    if (pos.z < worldMin.z) {
        float penetration = worldMin.z - pos.z;
        pos.z = worldMin.z;
        vel.z = -vel.z * restitution;
        if (fabsf(vel.z) < velEpsilon) vel.z = 0.0f;
    }

    // Scatter back to original particle order
    uint originalIndex = gridParticleIndex[index];
    newVelOut[originalIndex] = vel;
    newPosOut[originalIndex] = pos;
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

    //predictedPos is the actual pos buffer it currently is just the pos 
    void simulateSPH(float* vel_buffer,
		float* pos_buffer,
        float* sortedPos,
        float* sortedVel,
        uint* gridParticleHash,
        uint* gridParticleIndex,
        uint* cellStart,
        uint* cellEnd,
        uint   numParticles,
        uint   numCells,
        float  deltaTime)
    {
        if (numParticles == 0) return;

        // Allocate temporary buffers for predicted positions/velocities (float3 arrays)
        float3* d_predicted_pos = nullptr;
        float3* d_predicted_vel = nullptr;
        size_t bytesF3 = static_cast<size_t>(numParticles) * sizeof(float3);
        checkCudaErrors(cudaMalloc((void**)&d_predicted_pos, bytesF3));
        checkCudaErrors(cudaMalloc((void**)&d_predicted_vel, bytesF3));

        // 1) Predict positions/velocities into the temporary predicted buffers
        {
            thrust::device_ptr<float3> d_orig_pos3((float3*)pos_buffer);
            thrust::device_ptr<float3> d_orig_vel3((float3*)vel_buffer);
            thrust::device_ptr<float3> d_pred_pos3(d_predicted_pos);
            thrust::device_ptr<float3> d_pred_vel3(d_predicted_vel);

            thrust::for_each(
                thrust::make_zip_iterator(thrust::make_tuple(d_orig_pos3, d_orig_vel3, d_pred_pos3, d_pred_vel3)),
                thrust::make_zip_iterator(thrust::make_tuple(d_orig_pos3 + numParticles, d_orig_vel3 + numParticles, d_pred_pos3 + numParticles, d_pred_vel3 + numParticles)),
                predict_to_buf_function(deltaTime));
        }

        // 2) Build hash from predicted positions and sort
        calcHash(gridParticleHash, gridParticleIndex, (float*)d_predicted_pos, static_cast<int>(numParticles));
        sortParticles(gridParticleHash, gridParticleIndex, numParticles);

        // 3) Reorder predicted data into sorted arrays and compute cellStart/cellEnd
        // Note: reorderDataAndFindCellStart will write into sortedPos/sortedVel and fill cellStart/cellEnd
        reorderDataAndFindCellStart(cellStart,
            cellEnd,
            sortedPos,
            sortedVel,
            gridParticleHash,
            gridParticleIndex,
            (float*)d_predicted_pos,
            (float*)d_predicted_vel,
            numParticles,
            numCells);

        // 4) Compute densities using sorted predicted positions
        float* d_densities = nullptr;
        size_t bytesDens = static_cast<size_t>(numParticles) * sizeof(float);
        checkCudaErrors(cudaMalloc((void**)&d_densities, bytesDens));

        {
            uint numThreads = 0, numBlocks = 0;
            computeGridSize(numParticles, 256, numBlocks, numThreads);
            computeDensityD <<< numBlocks, numThreads >>> (d_densities, (float3*)sortedPos, cellStart, cellEnd, numParticles);
            getLastCudaError("Kernel execution failed: computeDensityD");
        }

        // 5) Reorder original (unchanged) pos/vel into the same sorted arrays (overwrite sortedPos/sortedVel)
        //    This yields sorted original positions/velocities arranged in the predicted-hash order,
        //    so neighbor indices correspond to predicted positions while forces use original positions/velocities.
        reorderDataAndFindCellStart(cellStart,
            cellEnd,
            sortedPos,
            sortedVel,
            gridParticleHash,
            gridParticleIndex,
            pos_buffer,
            vel_buffer,
            numParticles,
            numCells);

        // 6) Compute forces using sorted original pos/vel and densities computed from predicted positions.
        {
            uint numThreads = 0, numBlocks = 0;
            computeGridSize(numParticles, 256, numBlocks, numThreads);
            computeForcesD <<< numBlocks, numThreads >>> ((float3*)vel_buffer, (float3*)pos_buffer, (float3*)sortedPos, (float3*)sortedVel,
                gridParticleIndex, cellStart, cellEnd, d_densities, numParticles, deltaTime);
            getLastCudaError("Kernel execution failed: computeForcesD");
        }

        // 7) cleanup temporaries
        cudaFree(d_densities);
        cudaFree(d_predicted_pos);
        cudaFree(d_predicted_vel);
    }

    void sortParticles(uint* dGridParticleHash, uint* dGridParticleIndex, uint numParticles)
    {
        thrust::sort_by_key(thrust::device_ptr<uint>(dGridParticleHash),
            thrust::device_ptr<uint>(dGridParticleHash + numParticles),
            thrust::device_ptr<uint>(dGridParticleIndex));
    }

} // extern "C"
