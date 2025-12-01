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
//
// Implementation notes
// - Use common WCSPH kernels (poly6 for density, spiky for pressure gradient, viscosity laplacian).
// - This file previously had simplified/incorrect kernel implementations. The new kernels below
//   use the standard shapes (unnormalized constants can be tuned with bulk_modulus / viscosity).
//
// -----------------------------------------------------------------------------------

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
    float* near_densities,
    float3* predictedPos,
    uint* cellStart,
    uint* cellEnd,
    uint numParticles)
{
    uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= numParticles) return;

    float3 posi = predictedPos[index];
    float h = cudaParams.particleRadius * 2;
	float h2 = h * h;
    float mass = cudaParams.particleMass;

    // Determine grid cell
    int3 gridPos = calcGridPos(posi);

    float density = 0.0f;
    float near_density = 0.0f;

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
                    float3 r = posi - posj;
					float r_len2 = dot(r, r);
					if (h2 <= r_len2) continue;

					float r_len = sqrtf(r_len2);
                    density += mass * DensityKernel(r_len, h);
					near_density += mass * NearDensityKernel(r_len, h); // near-density uses spiky kernel
                }
            }
        }
    }

    // Ensure non-zero density
    density = max(density, 1e-6f);
    densities[index] = density;
    near_densities[index] = near_density;
}

// Kernel: compute forces and update velocities, write back to original order (using gridParticleIndex)
__global__ void computeForcesD(float3* newVelOut, // pointer to original-order velocities (as float3)
    float3* newPosOut,
    float3* sortedPos,
    float3* sortedVel,
    uint* gridParticleIndex,
    uint* cellStart,
    uint* cellEnd,
    float* densities,
    float* near_densities,
    uint numParticles,
    float deltaTime)
{
    uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= numParticles) return;

    float3 pos = sortedPos[index];
    float3 vel = sortedVel[index];
    float h = cudaParams.particleRadius * 2;
    float mass = cudaParams.particleMass;
    float restDensity = cudaParams.restDensity;
    float mu = cudaParams.viscosity;

    // pressure stiffness: allow runtime tuning via bulk_modulus if set (>0), otherwise default
    float pressureStiffness = (cudaParams.bulk_modulus > 0.0f) ? cudaParams.bulk_modulus : 2000.0f;

    float density_i = densities[index];
    float near_density_i = near_densities[index];

    // Pressure and near-pressure based on reference implementation
    float pressure_i = pressureStiffness * (density_i - restDensity); // PressureFromDensity
    const float near_force_multiplier = 20.0f; // can be tuned, corresponds to nearPressureMultiplier
    float near_pressure_i = near_density_i * near_force_multiplier;

    float3 pressureForce = make_float3(0.0f, 0.0f, 0.0f);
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

                    float3 offsetToNeighbour = posj - pos; // neighbourPos - pos
                    float r = sqrtf(dot(offsetToNeighbour, offsetToNeighbour));
                    if (r >= h || r <= 0.0f) continue;

                    float density_j = densities[j];
                    float near_density_j = near_densities[j];

                    // neighbour pressures
                    float pressure_j = pressureStiffness * (density_j - restDensity);
                    float near_pressure_j = near_density_j * near_force_multiplier;

                    // average pressures (shared)
                    float sharedPressure = 0.5f * (pressure_i + pressure_j);
                    float sharedNearPressure = 0.5f * (near_pressure_i + near_pressure_j);

                    // direction from i to neighbour (matches reference)
                    float3 dir = make_float3(offsetToNeighbour.x / r, offsetToNeighbour.y / r, offsetToNeighbour.z / r);

                    // kernel derivatives
                    float dW = density_derivative(r, h);
                    float dnW = near_density_derivative(r, h);

                    const float EPS = 1e-6f;

                    // Pressure contribution: dir * dW * sharedPressure / density_j
                    if (density_j > EPS) {
                        float coef = (sharedPressure * dW) / density_j;
                        pressureForce += dir * coef;
                    }

                    // Near-pressure contribution: dir * dnW * sharedNearPressure / near_density_j
                    if (near_density_j > EPS) {
                        float coefNear = (sharedNearPressure * dnW) / near_density_j;
						pressureForce += dir * coefNear;
                    }

                    // viscosity contribution (standard form)
                    float lapVisc = viscosity_laplacian(r, h);
                    forceViscosity += mu * mass * (velj - vel) / density_j * lapVisc;
                }
            }
        }
    }

    // Combine, divide by particle density (as in reference) and add gravity
    float3 combined = pressureForce + forceViscosity;

    // acceleration = combined / density_i
    float3 accel = combined / density_i;
    accel.y += cudaParams.gravity;

    // integrate velocity semi-implicitly
    vel += accel * deltaTime;
    pos += vel * deltaTime;

    float3 worldMin = cudaParams.worldOrigin;
    float3 worldMax = cudaParams.worldOrigin + cudaParams.worldSize;

    // Improved boundary handling:
    // - clamp position to the boundary
    // - compute penetration and a corrective velocity that would remove penetration over one timestep
    // - ensure the final velocity component points out of the boundary (away from the wall)
    //   rather than blindly reversing it (which can push the particle back inside on the next tick).
    const float restitution = 0.9f;       // bounce damping (0..1)
    const float velEpsilon = 1e-4f;       // threshold to suppress jitter
    const float pushStrength = 1.0f;      // scale factor for corrective velocity
    float invDt = 1.0f / max(deltaTime, 1e-6f);

    // X axis
    if (pos.x > worldMax.x) {
        float penetration = pos.x - worldMax.x;
        pos.x = worldMax.x;
        // corrective velocity (negative) to remove penetration over one timestep
        float corrective = -(penetration * invDt * pushStrength);
        // base: if current velocity points outwards (positive), flip it to point inward with restitution;
        // otherwise leave as-is (already pointing inward).
        float base = (vel.x > 0.0f) ? (-vel.x * restitution) : vel.x;
        // choose the velocity that points more strongly inward (more negative)
        vel.x = fminf(base, corrective);
        if (fabsf(vel.x) < velEpsilon) vel.x = 0.0f;
    }
    if (pos.x < worldMin.x) {
        float penetration = worldMin.x - pos.x;
        pos.x = worldMin.x;
        // corrective velocity (positive)
        float corrective = (penetration * invDt * pushStrength);
        // base: if current velocity points outwards (negative), flip it to point inward with restitution;
        // otherwise leave as-is (already pointing inward).
        float base = (vel.x < 0.0f) ? (-vel.x * restitution) : vel.x;
        // choose the velocity that points more strongly inward (more positive)
        vel.x = fmaxf(base, corrective);
        if (fabsf(vel.x) < velEpsilon) vel.x = 0.0f;
    }

    // Y axis
    if (pos.y > worldMax.y) {
        float penetration = pos.y - worldMax.y;
        pos.y = worldMax.y;
        float corrective = -(penetration * invDt * pushStrength);
        float base = (vel.y > 0.0f) ? (-vel.y * restitution) : vel.y;
        vel.y = fminf(base, corrective);
        if (fabsf(vel.y) < velEpsilon) vel.y = 0.0f;
    }
    if (pos.y < worldMin.y) {
        float penetration = worldMin.y - pos.y;
        pos.y = worldMin.y;
        float corrective = (penetration * invDt * pushStrength);
        float base = (vel.y < 0.0f) ? (-vel.y * restitution) : vel.y;
        vel.y = fmaxf(base, corrective);
        if (fabsf(vel.y) < velEpsilon) vel.y = 0.0f;
    }

    // Z axis
    if (pos.z > worldMax.z) {
        float penetration = pos.z - worldMax.z;
        pos.z = worldMax.z;
        float corrective = -(penetration * invDt * pushStrength);
        float base = (vel.z > 0.0f) ? (-vel.z * restitution) : vel.z;
        vel.z = fminf(base, corrective);
        if (fabsf(vel.z) < velEpsilon) vel.z = 0.0f;
    }
    if (pos.z < worldMin.z) {
        float penetration = worldMin.z - pos.z;
        pos.z = worldMin.z;
        float corrective = (penetration * invDt * pushStrength);
        float base = (vel.z < 0.0f) ? (-vel.z * restitution) : vel.z;
        vel.z = fmaxf(base, corrective);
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

        float* d_near_densities = nullptr;
        size_t bytesNearDens = static_cast<size_t>(numParticles) * sizeof(float);
        checkCudaErrors(cudaMalloc((void**)&d_near_densities, bytesNearDens));

        {
            uint numThreads = 0, numBlocks = 0;
            computeGridSize(numParticles, 256, numBlocks, numThreads);
            computeDensityD <<< numBlocks, numThreads >>> (d_densities, d_near_densities, (float3*)sortedPos, cellStart, cellEnd, numParticles);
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
                gridParticleIndex, cellStart, cellEnd, d_densities, d_near_densities, numParticles, deltaTime);
            getLastCudaError("Kernel execution failed: computeForcesD");
        }

        // 7) cleanup temporaries
        cudaFree(d_densities);
        cudaFree(d_near_densities);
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
