#include <device_launch_parameters.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include "NVIDIA_classes/helper_math.h"

#include "helper_functions.cuh"

// small POD mat4 to pass as kernel parameter (copied by value)
struct Mat4 {
    float m[16];
};

// device-side smoothstep
__device__ inline float smoothstep_dev(float edge0, float edge1, float x) {
    float t = 0.0f;
    if (edge1 != edge0) t = (x - edge0) / (edge1 - edge0);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// multiply mat4 (column-major) by vec4
__device__ inline float4 mulMat4Vec4(const Mat4& M, float4 v) {
    float4 r;
    r.x = M.m[0] * v.x + M.m[4] * v.y + M.m[8] * v.z + M.m[12] * v.w;
    r.y = M.m[1] * v.x + M.m[5] * v.y + M.m[9] * v.z + M.m[13] * v.w;
    r.z = M.m[2] * v.x + M.m[6] * v.y + M.m[10] * v.z + M.m[14] * v.w;
    r.w = M.m[3] * v.x + M.m[7] * v.y + M.m[11] * v.z + M.m[15] * v.w;
    return r;
}

// ray-box intersection (AABB using provided extents)
__device__ bool rayBoxIntersect(float3 orig, float3 dir, float3 boxMin, float3 boxMax, float tmin_box, float tmax_box, float& tnear, float& tfar) {
    tnear = -1e20f;
    tfar = 1e20f;

    // X
    if (fabsf(dir.x) < 1e-6f) {
        if (orig.x < boxMin.x || orig.x > boxMax.x) return false;
    }
    else {
        float tx1 = (boxMin.x - orig.x) / dir.x;
        float tx2 = (boxMax.x - orig.x) / dir.x;
        if (tx1 > tx2) { float tmp = tx1; tx1 = tx2; tx2 = tmp; }
        tnear = fmaxf(tnear, tx1);
        tfar = fminf(tfar, tx2);
        if (tnear > tfar) return false;
    }

    // Y
    if (fabsf(dir.y) < 1e-6f) {
        if (orig.y < boxMin.y || orig.y > boxMax.y) return false;
    }
    else {
        float ty1 = (boxMin.y - orig.y) / dir.y;
        float ty2 = (boxMax.y - orig.y) / dir.y;
        if (ty1 > ty2) { float tmp = ty1; ty1 = ty2; ty2 = tmp; }
        tnear = fmaxf(tnear, ty1);
        tfar = fminf(tfar, ty2);
        if (tnear > tfar) return false;
    }

    // Z
    if (fabsf(dir.z) < 1e-6f) {
        if (orig.z < boxMin.z || orig.z > boxMax.z) return false;
    }
    else {
        float tz1 = (boxMin.z - orig.z) / dir.z;
        float tz2 = (boxMax.z - orig.z) / dir.z;
        if (tz1 > tz2) { float tmp = tz1; tz1 = tz2; tz2 = tmp; }
        tnear = fmaxf(tnear, tz1);
        tfar = fminf(tfar, tz2);
        if (tnear > tfar) return false;
    }

    // clamp to provided near/far
    if (tfar < tmin_box || tnear > tmax_box) return false;
    if (tnear < tmin_box) tnear = tmin_box;
    if (tfar > tmax_box) tfar = tmax_box;
    return true;
}

// sample density function in volume (simple grey cube distribution)
// pos assumed in world space; return scalar density [0..1]
__device__ float sampleDensityProcedural(float3 pos) {
    // Map pos in [-1,1] - simple falloff from center
    float d = length(pos);
    // use device smoothstep
    float density = 1.0f - smoothstep_dev(0.0f, 1.732f, d);
    // add subtle structure:
    density += 0.15f * (sinf(pos.x * 10.0f) * sinf(pos.y * 10.0f) * sinf(pos.z * 6.0f) + 1.0f) * 0.5f;
    return clamp(density, 0.0f, 1.0f);
}

// ---------------- Grid-accelerated particle density sampler ----------------
// sorted positions are interleaved float[3 * numParticles] (x,y,z)
__device__ float sampleDensityFromParticlesGrid(const float* d_sortedPos_xyz, const unsigned int* cellStart, const unsigned int* cellEnd, int numParticles, float3 p, float supportRadius)
{
    if (!d_sortedPos_xyz || !cellStart || !cellEnd || numParticles <= 0) return 0.0f;
    const float h = supportRadius;
    const float h2 = h * h;
    float density = 0.0f;

    int3 gridPos = calcGridPos(p);

    // search 3x3x3 neighbor cells (same radius used in particle_simulator)
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int3 neighborCell = make_int3(gridPos.x + x, gridPos.y + y, gridPos.z + z);
                uint hash = calcGridHash(neighborCell);
                uint start = cellStart[hash];
                if (start == 0xffffffffu) continue;
                uint end = cellEnd[hash];
                for (uint j = start; j < end; ++j) {
                    // read sorted pos
                    float px = d_sortedPos_xyz[3 * j + 0];
                    float py = d_sortedPos_xyz[3 * j + 1];
                    float pz = d_sortedPos_xyz[3 * j + 2];
                    float3 pp = make_float3(px, py, pz);
                    float3 diff = p - pp;
                    float r2 = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
                    if (r2 >= h2) continue;
                    float r = sqrtf(r2 + 1e-12f);
                    float q = fmaxf(0.0f, 1.0f - r / h);
                    float w = q * q * q; // (1 - r/h)^3
                    density += w;
                }
            }
        }
    }
    return density;
}

// Device helper: sample density at world-space position from particle set (naive O(N))
// kept for fallback
__device__ float sampleDensityFromParticles_naive(const float* d_particles_xyz, int numParticles, float3 p, float supportRadius) {
    if (!d_particles_xyz || numParticles <= 0) return 0.0f;
    const float h = supportRadius;
    const float h2 = h * h;
    float density = 0.0f;
    for (int i = 0; i < numParticles; ++i) {
        float px = d_particles_xyz[3 * i + 0];
        float py = d_particles_xyz[3 * i + 1];
        float pz = d_particles_xyz[3 * i + 2];
        float3 pp = make_float3(px, py, pz);
        float3 diff = p - pp;
        float r2 = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
        if (r2 >= h2) continue;
        float r = sqrtf(r2 + 1e-12f);
        float q = fmaxf(0.0f, 1.0f - r / h);
        float w = q * q * q; // (1 - r/h)^3
        density += w; // mass = 1 in demo
    }
    return density;
}

// ---- Volume rendering kernel (samples density on-the-fly from particles if provided) ----
__global__ void volumeKernelDebug(uchar4* buf, int w, int h, Mat4 invPV,
    const float* d_particles_xyz, int numParticles, float supportRadius,
    float3 bboxMin, float3 bboxMax,
    const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= w || py >= h) return;
    int idx = py * w + px;

    // compute NDC coordinates (center of pixel)
    float ndcX = ((px + 0.5f) / (float)w) * 2.0f - 1.0f;
    float ndcY = 1.0f - ((py + 0.5f) / (float)h) * 2.0f;

    // compute world-space positions for near and far plane
    float4 clipNear = make_float4(ndcX, ndcY, -1.0f, 1.0f);
    float4 clipFar = make_float4(ndcX, ndcY, 1.0f, 1.0f);

    float4 worldNear4 = mulMat4Vec4(invPV, clipNear);
    float4 worldFar4 = mulMat4Vec4(invPV, clipFar);
    if (fabsf(worldNear4.w) < 1e-6f || fabsf(worldFar4.w) < 1e-6f) {
        buf[idx] = make_uchar4(0, 0, 0, 255);
        return;
    }
    float invWn = 1.0f / worldNear4.w;
    float invWf = 1.0f / worldFar4.w;
    float4 wn = worldNear4 * invWn;
    float4 wf = worldFar4 * invWf;
    float3 worldNear = make_float3(wn.x, wn.y, wn.z);
    float3 worldFar = make_float3(wf.x, wf.y, wf.z);

    float3 rayDir = worldFar - worldNear;
    float rayLen = length(rayDir);
    if (rayLen < 1e-6f) {
        buf[idx] = make_uchar4(0, 0, 0, 255);
        return;
    }
    rayDir = rayDir * (1.0f / rayLen);

    // intersect with provided bbox
    float tnear, tfar;
    if (!rayBoxIntersect(worldNear, rayDir, bboxMin, bboxMax, 0.0f, 1e20f, tnear, tfar)) {
        buf[idx] = make_uchar4(0, 0, 0, 255);
        return;
    }

    
	float dt = cudaParams.particleRadius * 0.5f; // step size
    const int steps = (tfar - tnear) / dt;
    float t = tnear;

    float3 accumColor = make_float3(0.0f, 0.0f, 0.0f);
    float accumAlpha = 0.0f;

    for (int i = 0; i < steps; ++i) {
        float sampleT = t + 0.5f * dt;
        float3 pos = worldNear + rayDir * sampleT;

        // sample density: if grid-sorted particle data is available use grid sampler; else naive particle list; else procedural
        // Note: sampleDensityFromParticles* returns kernel-weight-sum (unitless).
        float kernelSum = 0.0f; // raw kernel sum
        if (d_sortedPos_xyz && d_cellStart && d_cellEnd && numCells > 0) {
            kernelSum = sampleDensityFromParticlesGrid(d_sortedPos_xyz, d_cellStart, d_cellEnd, numParticles, pos, supportRadius);
        }
        else if (d_particles_xyz && numParticles > 0) {
            kernelSum = sampleDensityFromParticles_naive(d_particles_xyz, numParticles, pos, supportRadius);
        }
        else {
            // procedural returns [0..1] scalar; treat it like kernelSum in [0..1]
            kernelSum = sampleDensityProcedural(pos);
        }

        // physical density (same units as simulator's rest density): kernelSum * particleMass
        float physicalDensity = kernelSum * cudaParams.particleMass;
        float refDensity = cudaParams.restDensity;

        // Choose color: white when close to rest density, blue if below, red if above.
        // Use a small relative tolerance around restDensity to consider "close".
        const float tolRel = 0.05f; // 5% tolerance
        float relDiff = (refDensity > 0.0f) ? fabsf(physicalDensity - refDensity) / refDensity : 0.0f;

        float3 sampleCol;
        if (relDiff <= tolRel) {
            // within tolerance -> white
            sampleCol = make_float3(1.0f, 1.0f, 1.0f);
        }
        else if (physicalDensity < refDensity) {
            // below reference -> blue channel scaled by closeness (0..1)
            float blueIntensity = (refDensity > 0.0f) ? clamp(physicalDensity / refDensity, 0.0f, 1.0f) : 0.0f;
            sampleCol = make_float3(0.0f, 0.0f, blueIntensity);
        } else {
            // above reference -> red channel scaled by how much above reference (0..1)
            float redIntensity = (refDensity > 0.0f) ? clamp((physicalDensity - refDensity) / refDensity, 0.0f, 1.0f) : 1.0f;
            sampleCol = make_float3(redIntensity, 0.0f, 0.0f);
        }

        // heuristic normalization for opacity (preserve previous visual opacity behavior)
        float densityForOpacity = clamp(kernelSum * 1.5f, 0.0f, 1.0f);
        float opacity = 1.0f - expf(-densityForOpacity * 1.5f * dt * 10.0f);
        float oneMinusA = 1.0f - accumAlpha;
        accumColor = accumColor + sampleCol * (opacity * oneMinusA);
        accumAlpha += opacity * oneMinusA;

        if (accumAlpha >= 0.995f) break;
        t += dt;
    }

    float3 out = accumColor;
    unsigned char r = (unsigned char)(clamp(out.x, 0.0f, 1.0f) * 255.0f);
    unsigned char g = (unsigned char)(clamp(out.y, 0.0f, 1.0f) * 255.0f);
    unsigned char b = (unsigned char)(clamp(out.z, 0.0f, 1.0f) * 255.0f);
    unsigned char a = (unsigned char)(255.0f);
    buf[idx] = make_uchar4(r, g, b, a);
}

// ---- Water-like volume kernel and helper device functions ----

// refract helper (GLSL-like) - I is incident direction, N is normal, eta is ratio (eta = n1/n2)
__device__ inline float3 refractVec(const float3 I, const float3 N, float eta) {
    float cosi = dot(-1 * I, N);
    float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
    if (k < 0.0f) return make_float3(0.0f, 0.0f, 0.0f);
    return eta * I + (eta * cosi - sqrtf(k)) * N;
}

// simple Schlick Fresnel approximation
__device__ inline float fresnelSchlick(float cosTheta, float F0) {
    return F0 + (1.0f - F0) * powf(1.0f - cosTheta, 5.0f);
}

// sample density at pos using available data (wrapper used for gradient calc)
__device__ float sampleDensityAny(const float* d_particles_xyz, int numParticles, const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells, float3 pos, float supportRadius) {
    if (d_sortedPos_xyz && d_cellStart && d_cellEnd && numCells > 0) {
        return sampleDensityFromParticlesGrid(d_sortedPos_xyz, d_cellStart, d_cellEnd, numParticles, pos, supportRadius);
    }
    else if (d_particles_xyz && numParticles > 0) {
        return sampleDensityFromParticles_naive(d_particles_xyz, numParticles, pos, supportRadius);
    }
    else {
        return sampleDensityProcedural(pos);
    }
}

__global__ void volumeKernelWater(uchar4* buf, int w, int h, Mat4 invPV,
    const float* d_particles_xyz, int numParticles, float supportRadius,
    float3 bboxMin, float3 bboxMax,
    const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells) {

    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= w || py >= h) return;
    int idx = py * w + px;

    // compute NDC coordinates (center of pixel)
    float ndcX = ((px + 0.5f) / (float)w) * 2.0f - 1.0f;
    float ndcY = 1.0f - ((py + 0.5f) / (float)h) * 2.0f;

    // compute world-space positions for near and far plane
    float4 clipNear = make_float4(ndcX, ndcY, -1.0f, 1.0f);
    float4 clipFar = make_float4(ndcX, ndcY, 1.0f, 1.0f);

    float4 worldNear4 = mulMat4Vec4(invPV, clipNear);
    float4 worldFar4 = mulMat4Vec4(invPV, clipFar);
    if (fabsf(worldNear4.w) < 1e-6f || fabsf(worldFar4.w) < 1e-6f) {
        buf[idx] = make_uchar4(0, 0, 0, 255);
        return;
    }
    float invWn = 1.0f / worldNear4.w;
    float invWf = 1.0f / worldFar4.w;
    float4 wn = worldNear4 * invWn;
    float4 wf = worldFar4 * invWf;
    float3 worldNear = make_float3(wn.x, wn.y, wn.z);
    float3 worldFar = make_float3(wf.x, wf.y, wf.z);

    float3 rayDir = worldFar - worldNear;
    float rayLen = length(rayDir);
    if (rayLen < 1e-6f) {
        buf[idx] = make_uchar4(0, 0, 0, 255);
        return;
    }
    rayDir = rayDir * (1.0f / rayLen);

    // intersect with provided bbox
    float tnear, tfar;
    if (!rayBoxIntersect(worldNear, rayDir, bboxMin, bboxMax, 0.0f, 1e20f, tnear, tfar)) {
        buf[idx] = make_uchar4(0, 0, 0, 255);
        return;
    }

    // step size (slightly finer for water effect)
    float dt = cudaParams.particleRadius * 0.35f;
    int steps = max(1, (int)((tfar - tnear) / dt));
    float t = tnear;

    float3 accumColor = make_float3(0.0f, 0.0f, 0.0f);
    float accumAlpha = 0.0f;

    // water detection threshold (relative to reference/rest density)
    const float waterThresholdRel = 0.7f; // treat as water if density >= 90% of restDensity

    // refractive indices
    const float etaAir = 1.0f;
    const float etaWater = 1.333f;
    const float etaRatio = etaAir / etaWater;

    // base Fresnel reflectance at normal incidence for air-water
    const float F0 = ((etaAir - etaWater) / (etaAir + etaWater)) * ((etaAir - etaWater) / (etaAir + etaWater)); // ~0.02

    for (int i = 0; i < steps; ++i) {
        float sampleT = t + 0.5f * dt;
        float3 pos = worldNear + rayDir * sampleT;

        // sample kernel sum
        float kernelSum = sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pos, supportRadius);

        // convert to physical density
        float physicalDensity = kernelSum * cudaParams.particleMass;
        float refDensity = cudaParams.restDensity;
        float densityRel = (refDensity > 0.0f) ? (physicalDensity / refDensity) : 0.0f;

        float3 sampleCol = make_float3(0.0f, 0.0f, 0.0f);
        float opacity = 0.0f;

        if (densityRel >= waterThresholdRel) {
            // compute density gradient to estimate normal (central differences)
            float eps = fmaxf(supportRadius * 0.25f, 0.01f);
            float dpx = sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, make_float3(pos.x + eps, pos.y, pos.z), supportRadius);
            float dmx = sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, make_float3(pos.x - eps, pos.y, pos.z), supportRadius);
            float dpy = sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, make_float3(pos.x, pos.y + eps, pos.z), supportRadius);
            float dmy = sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, make_float3(pos.x, pos.y - eps, pos.z), supportRadius);
            float dpz = sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, make_float3(pos.x, pos.y, pos.z + eps), supportRadius);
            float dmz = sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, make_float3(pos.x, pos.y, pos.z - eps), supportRadius);

            float3 grad = make_float3((dpx - dmx) * 0.5f / eps, (dpy - dmy) * 0.5f / eps, (dpz - dmz) * 0.5f / eps);
            float3 n = grad;
            float nlen = length(n);
            if (nlen < 1e-6f) {
                // fallback normal (pointing opposite view to create refractive distortion)
                n = -rayDir;
            } else {
                n = n * (1.0f / nlen);
            }

            // ensure normal points against incoming ray
            if (dot(rayDir, n) > 0.0f) n = -n;

            // compute refracted direction
            float3 refr = refractVec(rayDir, n, etaRatio);
            // fallback if total internal reflection (rare for air -> water): use reflection
            bool tir = (refr.x == 0.0f && refr.y == 0.0f && refr.z == 0.0f);

            float cosTheta = fmaxf(0.0f, dot(-rayDir, n));
            float fresnel = fresnelSchlick(cosTheta, F0);

            // approximate environment sampling using direction's y to pick a sky color gradient
            float3 envDir = tir ? reflect(rayDir, n) : refr;
            float envT = clamp(envDir.y * 0.5f + 0.5f, 0.0f, 1.0f);
            // sky top (light) and bottom (darker blue)
            float3 skyTop = make_float3(0.75f, 0.9f, 1.0f);
            float3 skyBottom = make_float3(0.02f, 0.06f, 0.2f);
            float3 envColor = skyTop * envT + skyBottom * (1.0f - envT);

            // add a subtle cyan-blue tint to refraction based on density
            float blueTintAmount = clamp((densityRel - waterThresholdRel) / (1.0f - waterThresholdRel), 0.0f, 1.0f);
            float3 waterTint = make_float3(0.0f, 0.12f, 0.45f);
            float3 refractedColor = envColor * (1.0f - 0.5f * blueTintAmount) + waterTint * (0.8f * blueTintAmount);

            // combine reflection and refraction
            float3 reflectedColor = make_float3(1.0f, 1.0f, 1.0f); // simple bright specular
            sampleCol = refractedColor * (1.0f - fresnel) + reflectedColor * fresnel * 0.25f;

            // apply simple absorption to make deeper / denser water darker/bluer
            float absorption = expf(-3.0f * (densityRel - waterThresholdRel) * dt);
            sampleCol *= absorption;

            // opacity - water is fairly transparent; scale by how much above threshold
            opacity = clamp((densityRel - waterThresholdRel) * 1.8f, 0.02f, 0.85f);
        }
        else {
            // non-water region: light gray/blueish low-opacity fog
            float fall = clamp(kernelSum * 0.8f, 0.0f, 1.0f);
            sampleCol = make_float3(0.6f * fall, 0.65f * fall, 0.8f * fall);
            opacity = 1.0f - expf(-fall * 1.0f * dt * 10.0f);
        }

        float oneMinusA = 1.0f - accumAlpha;
        accumColor = accumColor + sampleCol * (opacity * oneMinusA);
        accumAlpha += opacity * oneMinusA;

        if (accumAlpha >= 0.995f) break;
        t += dt;
    }

    float3 out = accumColor;
    unsigned char r = (unsigned char)(clamp(out.x, 0.0f, 1.0f) * 255.0f);
    unsigned char g = (unsigned char)(clamp(out.y, 0.0f, 1.0f) * 255.0f);
    unsigned char b = (unsigned char)(clamp(out.z, 0.0f, 1.0f) * 255.0f);
    unsigned char a = (unsigned char)(255.0f);
    buf[idx] = make_uchar4(r, g, b, a);
}

// Host entry called from the GL side. 'devPtr' is a device pointer (mapped PBO).
// Now accepts optional sorted grid arrays so sampling is accelerated by the hash grid.
//extern "C" void launchVolumeFromPBO(void* devPtr, int width, int height, const float* invPVMatrix,
//    const float* d_particles_xyz, int numParticles, float supportRadius,
//    float3 bboxMin, float3 bboxMax,
//    const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells) {
//    if (!devPtr || width <= 0 || height <= 0 || !invPVMatrix) return;
//
//    Mat4 invPV;
//    memcpy(invPV.m, invPVMatrix, sizeof(invPV.m));
//
//    uchar4* d_buf = reinterpret_cast<uchar4*>(devPtr);
//
//    // launch 2D kernel over pixels: block (16x16) is a good default for image work
//    dim3 block(16, 16);
//    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
//
//    volumeKernelDebug << <grid, block >> > (d_buf, width, height, invPV, d_particles_xyz, numParticles, supportRadius, bboxMin, bboxMax, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells);
//
//    cudaError_t err = cudaGetLastError();
//    if (err != cudaSuccess) {
//        fprintf(stderr, "volumeKernel launch error: %s\n", cudaGetErrorString(err));
//    }
//
//    err = cudaDeviceSynchronize();
//    if (err != cudaSuccess) {
//        fprintf(stderr, "cudaDeviceSynchronize error: %s\n", cudaGetErrorString(err));
//    }
//}

// New host entry to launch the water-like volume kernel
extern "C" void launchVolumeFromPBO(void* devPtr, int width, int height, const float* invPVMatrix,
    const float* d_particles_xyz, int numParticles, float supportRadius,
    float3 bboxMin, float3 bboxMax,
    const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells) {
    if (!devPtr || width <= 0 || height <= 0 || !invPVMatrix) return;

    Mat4 invPV;
    memcpy(invPV.m, invPVMatrix, sizeof(invPV.m));

    uchar4* d_buf = reinterpret_cast<uchar4*>(devPtr);

    // launch 2D kernel over pixels: block (16x16) is a good default for image work
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    volumeKernelWater << <grid, block >> > (d_buf, width, height, invPV, d_particles_xyz, numParticles, supportRadius, bboxMin, bboxMax, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "volumeKernelWater launch error: %s\n", cudaGetErrorString(err));
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaDeviceSynchronize error: %s\n", cudaGetErrorString(err));
    }
}