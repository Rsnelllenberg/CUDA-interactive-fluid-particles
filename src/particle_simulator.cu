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
        // now using float4 layout
        volatile float4 posData = thrust::get<0>(t);
        volatile float4 velData = thrust::get<1>(t);
        float3 pos = make_float3(posData.x, posData.y, posData.z);
        float3 vel = make_float3(velData.x, velData.y, velData.z);

        // apply gravity only on Y axis (gravity is a scalar in SimParams)
        vel.y += cudaParams.gravity * deltaTime;
        // integrate position
        pos += vel * deltaTime * 0.01f;

        // store new position and velocity (write back into float4 preserving w)
        thrust::get<0>(t) = make_float4(pos.x, pos.y, pos.z, posData.w);
        thrust::get<1>(t) = make_float4(vel.x, vel.y, vel.z, velData.w);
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
        volatile float4 posData = thrust::get<0>(t);
        volatile float4 velData = thrust::get<1>(t);
        float3 pos = make_float3(posData.x, posData.y, posData.z);
        float3 vel = make_float3(velData.x, velData.y, velData.z);

        // apply gravity only on Y axis
        vel.y += cudaParams.gravity * deltaTime;

        // integrate position (simple prediction step)
        pos += vel * deltaTime;

        // write predicted position/velocity into outputs (float4)
        thrust::get<2>(t) = make_float4(pos.x, pos.y, pos.z, posData.w);
        thrust::get<3>(t) = make_float4(vel.x, vel.y, vel.z, velData.w);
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
    float4* predictedPos,
    uint* cellStart,
    uint* cellEnd,
    uint numParticles)
{
    uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= numParticles) return;

    float3 posi = make_float3(predictedPos[index].x, predictedPos[index].y, predictedPos[index].z);
    float h = cudaParams.particleRadius * 2;
	float h2 = h * h;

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
                    float3 posj = make_float3(predictedPos[j].x, predictedPos[j].y, predictedPos[j].z);
                    float3 r = posi - posj;
					float r_len2 = dot(r, r);
					if (h2 <= r_len2) continue;

					float r_len = sqrtf(r_len2);
                    density += DensityKernel(r_len, h);
					near_density += NearDensityKernel(r_len, h); // near-density uses spiky kernel
                }
            }
        }
    }

    // Ensure non-zero density
    density = max(density, 1e-6f);
    densities[index] = density;
    near_densities[index] = near_density;
}

__device__ void resolveBounderyCollisions(float deltaTime, float3& pos, float3& vel)
{
    float3 worldMin = cudaParams.worldOrigin;
    float3 worldMax = cudaParams.worldOrigin + cudaParams.worldSize;
    const float restitution = 0.3f;       // bounce damping (0..1)

    // X axis
    if (pos.x > worldMax.x) {
        pos.x = worldMax.x;
		vel.x = vel.x * -restitution;
    }
    if (pos.x < worldMin.x) {
		pos.x = worldMin.x;
		vel.x = vel.x * -restitution;
    }

    // Y axis
    if (pos.y > worldMax.y) {
		pos.y = worldMax.y;
		vel.y = vel.y * -restitution;
    }
    if (pos.y < worldMin.y) {
		pos.y = worldMin.y;
		vel.y = vel.y * -restitution;
    }

    // Z axis
    if (pos.z > worldMax.z) {
		pos.z = worldMax.z;
		vel.z = vel.z * -restitution;
    }
    if (pos.z < worldMin.z) {
		pos.z = worldMin.z;
		vel.z = vel.z * -restitution;
    }
}

// Kernel: compute forces and update velocities, write back to original order (using gridParticleIndex)
__global__ void computeForcesD(float4* newVelOut, // pointer to original-order velocities (as float4)
    float4* newPosOut,
    float4* sortedPos,
    float4* sortedVel,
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

    float3 pos = make_float3(sortedPos[index].x, sortedPos[index].y, sortedPos[index].z);
    float3 vel = make_float3(sortedVel[index].x, sortedVel[index].y, sortedVel[index].z);
    float h = cudaParams.particleRadius * 2;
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
                    float3 posj = make_float3(sortedPos[j].x, sortedPos[j].y, sortedPos[j].z);
                    float3 velj = make_float3(sortedVel[j].x, sortedVel[j].y, sortedVel[j].z);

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
                    float3 dir = offsetToNeighbour / r;

                    // kernel derivatives
                    float dW = DensityDerivative(r, h);
                    float dnW = NearDensityDerivative(r, h);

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
                    forceViscosity += mu * (velj - vel) / density_j * lapVisc;
                }
            }
        }
    }

    // Combine, divide by particle density (as in reference) and add gravity
    float3 combined = pressureForce + forceViscosity;

    // acceleration = combined / density_i
    float3 accel = combined / density_i;
    //accel.y += cudaParams.gravity;

    // integrate velocity semi-implicitly
    vel += accel * deltaTime;
    pos += vel * deltaTime;

    resolveBounderyCollisions(deltaTime, pos, vel);

    // Scatter back to original particle order
    uint originalIndex = gridParticleIndex[index];
    newVelOut[originalIndex] = make_float4(vel.x, vel.y, vel.z, newVelOut[originalIndex].w);
    newPosOut[originalIndex] = make_float4(pos.x, pos.y, pos.z, newPosOut[originalIndex].w);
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
    void simulateSPH(float4* vel_buffer,
        float4* pos_buffer,
        float4* sortedPos,
        float4* sortedVel,
        uint* gridParticleHash,
        uint* gridParticleIndex,
        uint* cellStart,
        uint* cellEnd,
        uint   numParticles,
        uint   numCells,
        float  deltaTime)
    {
        if (numParticles == 0) return;

        // 1) Predict positions/velocities into the temporary predicted buffers
        {
            thrust::device_ptr<float4> d_orig_pos4((float4*)pos_buffer);
            thrust::device_ptr<float4> d_orig_vel4((float4*)vel_buffer);

            thrust::for_each(
                thrust::make_zip_iterator(thrust::make_tuple(d_orig_pos4, d_orig_vel4)),
                thrust::make_zip_iterator(thrust::make_tuple(d_orig_pos4 + numParticles, d_orig_vel4 + numParticles)),
                predict_function(deltaTime));
        }

        // 2) Build hash from predicted positions and sort
        calcHash(gridParticleHash, gridParticleIndex, (float4*)pos_buffer, static_cast<int>(numParticles));
        sortParticles(gridParticleHash, gridParticleIndex, numParticles);

        // 3) Reorder predicted data into sorted arrays and compute cellStart/cellEnd
        // Note: reorderDataAndFindCellStart will write into sortedPos/sortedVel and fill cellStart/cellEnd
        reorderDataAndFindCellStart(cellStart,
            cellEnd,
            (float4*)sortedPos,
            (float4*)sortedVel,
            gridParticleHash,
            gridParticleIndex,
            (float4*)pos_buffer,
            (float4*)vel_buffer,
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
            computeDensityD <<< numBlocks, numThreads >>> (d_densities, d_near_densities, (float4*)sortedPos, cellStart, cellEnd, numParticles);
            getLastCudaError("Kernel execution failed: computeDensityD");
        }

        // 6) Compute forces using sorted original pos/vel and densities computed from predicted positions.
        {
            uint numThreads = 0, numBlocks = 0;
            computeGridSize(numParticles, 256, numBlocks, numThreads);
            computeForcesD <<< numBlocks, numThreads >>> ((float4*)vel_buffer, (float4*)pos_buffer, (float4*)sortedPos, (float4*)sortedVel,
                gridParticleIndex, cellStart, cellEnd, d_densities, d_near_densities, numParticles, deltaTime);
            getLastCudaError("Kernel execution failed: computeForcesD");
        }

        // 7) cleanup temporaries
        cudaFree(d_densities);
        cudaFree(d_near_densities);
    }

    void sortParticles(uint* dGridParticleHash, uint* dGridParticleIndex, uint numParticles)
    {
        thrust::sort_by_key(thrust::device_ptr<uint>(dGridParticleHash),
            thrust::device_ptr<uint>(dGridParticleHash + numParticles),
            thrust::device_ptr<uint>(dGridParticleIndex));
    }

} // extern "C"
