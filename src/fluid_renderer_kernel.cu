#include <device_launch_parameters.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include "NVIDIA_classes/helper_math.h"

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

// Device helper: sample density at world-space position from particle set (naive O(N))
__device__ float sampleDensityFromParticles(const float* d_particles_xyz, int numParticles, float3 p, float supportRadius) {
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
__global__ void volumeKernel(uchar4* buf, int w, int h, Mat4 invPV,
    const float* d_particles_xyz, int numParticles, float supportRadius,
    float3 bboxMin, float3 bboxMax) {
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

    const int steps = 64;
    float dt = (tfar - tnear) / (float)steps;
    float t = tnear;

    float3 accumColor = make_float3(0.0f, 0.0f, 0.0f);
    float accumAlpha = 0.0f;

    for (int i = 0; i < steps; ++i) {
        float sampleT = t + 0.5f * dt;
        float3 pos = worldNear + rayDir * sampleT;

        // sample density: if particles available use particle sampler; else fallback to procedural
        float density = 0.0f;
        if (d_particles_xyz && numParticles > 0) {
            density = sampleDensityFromParticles(d_particles_xyz, numParticles, pos, supportRadius);
            // heuristic normalization to map kernel sums into [0,1] roughly
            density = clamp(density * 1.5f, 0.0f, 1.0f);
        }
        else {
            density = sampleDensityProcedural(pos);
        }

        float3 sampleCol = make_float3(density, density, density);
        float opacity = 1.0f - expf(-density * 1.5f * dt * 10.0f);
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
    unsigned char a = (unsigned char)(clamp(accumAlpha, 0.0f, 1.0f) * 255.0f);
    buf[idx] = make_uchar4(r, g, b, a);
}

// Host entry called from the GL side. 'devPtr' is a device pointer (mapped PBO).
// Now accepts an optional particle buffer (device float triplets) and its count;
// supportRadius used by the on-the-fly sampler.
extern "C" void launchVolumeFromPBO(void* devPtr, int width, int height, const float* invPVMatrix,
    const float* d_particles_xyz, int numParticles, float supportRadius,
    float3 bboxMin, float3 bboxMax) {
    if (!devPtr || width <= 0 || height <= 0 || !invPVMatrix) return;

    Mat4 invPV;
    memcpy(invPV.m, invPVMatrix, sizeof(invPV.m));

    uchar4* d_buf = reinterpret_cast<uchar4*>(devPtr);

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    volumeKernel << <grid, block >> > (d_buf, width, height, invPV, d_particles_xyz, numParticles, supportRadius, bboxMin, bboxMax);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "volumeKernel launch error: %s\n", cudaGetErrorString(err));
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaDeviceSynchronize error: %s\n", cudaGetErrorString(err));
    }
}