#pragma once
#include <cuda_runtime.h>
#include "simulation_params.h"
#include "preCalculatedRayValues.h"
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

__device__ inline float poly6_kernel_from_r2(float r2, float h)
{
    // poly6 kernel: proportional to (h^2 - r^2)^3 for r < h (unnormalized factor omitted intentionally
    // so the pressure/bulk_modulus parameters control strength). We still clamp to zero for r >= h.
    const float h2 = h * h;
    if (r2 >= h2) return 0.0f;
    float diff = h2 - r2;
    return diff * diff * diff; // (h^2 - r^2)^3
}

__device__ inline float poly6_kernel_derivative(float r, float h)
{
    // derivative w.r.t. r of (h^2 - r^2)^3  -> d/dr = -6 * r * (h^2 - r^2)^2
    if (r <= 0.0f || r >= h) return 0.0f;
    float h2 = h * h;
    float term = h2 - r * r;
    return -6.0f * r * term * term;
}

// derivative of the density kernel with respect to r (DensityDerivative)
// d/dr (h^2 - r^2)^3 = -6 * r * (h^2 - r^2)^2
__device__ inline float density_derivative(float r, float h)
{
    if (r <= 0.0f || r >= h) return 0.0f;
    float h2 = h * h;
    float term = h2 - r * r;
    return -6.0f * r * term * term;
}

// derivative of the near density kernel (h - r)^3 : d/dr = -3 * (h - r)^2
__device__ inline float near_density_derivative(float r, float h)
{
    if (r <= 0.0f || r >= h) return 0.0f;
    float term = h - r;
    return -3.0f * term * term;
}

// spiky kernel gradient magnitude (unnormalized magnitude):
// typical normalized spiky gradient = -45/(pi*h^6) * (h - r)^2
// we return the scalar coefficient to multiply the normalized direction (rVec / r).
__device__ inline float spiky_gradient_scalar(float r, float h)
{
    if (r <= 0.0f || r >= h) return 0.0f;
    const float PI_F = 3.14159265358979323846f;
    float coeff = -45.0f / (PI_F * powf(h, 6.0f));
    float term = h - r;
    return coeff * term * term; // will be multiplied by (rVec / r) to get vector gradient
}

// ------------------ Added kernels matching the SebLague lague repo ------------------
// These implement the exact kernel shapes and derivatives you pasted, with 3D normalization.
// Use smoothing radius = h (commonly h = particleRadius * 2 in this project).

__device__ inline float SmoothingKernelPoly6(float dst, float radius)
{
    const float PI_F = 3.1415926f;
    if (dst < radius)
    {
        // 315 / (64 * PI * r^9)
        float denom = 64.0f * PI_F * powf(fabsf(radius), 9.0f);
        float scale = 315.0f / denom;
        float v = radius * radius - dst * dst;
        return v * v * v * scale;
    }
    return 0.0f;
}

__device__ inline float SpikyKernelPow3(float dst, float radius)
{
    const float PI_F = 3.1415926f;
    if (dst < radius)
    {
        // 15 / (PI * r^6)
        float scale = 15.0f / (PI_F * powf(radius, 6.0f));
        float v = radius - dst;
        return v * v * v * scale;
    }
    return 0.0f;
}

__device__ inline float SpikyKernelPow2(float dst, float radius)
{
    const float PI_F = 3.1415926f;
    if (dst < radius)
    {
        // 15 / (2 * PI * r^5)
        float scale = 15.0f / (2.0f * PI_F * powf(radius, 5.0f));
        float v = radius - dst;
        return v * v * scale;
    }
    return 0.0f;
}

__device__ inline float DerivativeSpikyPow3(float dst, float radius)
{
    const float PI_F = 3.1415926f;
    if (dst <= radius)
    {
        // -45 / (PI * r^6) * (h - r)^2  (negative because derivative decreases with r)
        float scale = 45.0f / (powf(radius, 6.0f) * PI_F);
        float v = radius - dst;
        return -v * v * scale;
    }
    return 0.0f;
}

__device__ inline float DerivativeSpikyPow2(float dst, float radius)
{
    const float PI_F = 3.1415926f;
    if (dst <= radius)
    {
        // -15 / (PI * r^5) * (h - r)
        float scale = 15.0f / (powf(radius, 5.0f) * PI_F);
        float v = radius - dst;
        return -v * scale;
    }
    return 0.0f;
}

__device__ inline float DensityKernel(float dst, float radius)
{
    // matches the reference repo choice
    return SpikyKernelPow2(dst, radius);
}

__device__ inline float NearDensityKernel(float dst, float radius)
{
    return SpikyKernelPow3(dst, radius);
}

__device__ inline float DensityDerivative(float dst, float radius)
{
    return DerivativeSpikyPow2(dst, radius);
}

__device__ inline float NearDensityDerivative(float dst, float radius)
{
    return DerivativeSpikyPow3(dst, radius);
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