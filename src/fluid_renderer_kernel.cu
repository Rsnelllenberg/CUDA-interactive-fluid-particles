#include <device_launch_parameters.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstring>


#include "NVIDIA_classes/helper_math.h"
#include "NVIDIA_classes/helper_cuda.h"
#include "NVIDIA_classes/helper_string.h"
#include "NVIDIA_classes/helper_timer.h"  

#include "helper_functions.cuh"
#include <texture_types.h>

__constant__ PreCalculatedRayValues cudaPreCalculatedRayValues;

// small POD mat4 to pass as kernel parameter (copied by value)
struct Mat4 {
    float m[16];
};

// Device-global texture objects for environment map faces (set from host once)
__device__ cudaTextureObject_t dev_envFaces[6] = { 0,0,0,0,0,0 };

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

// --- Cubemap sampling helpers (device) ---
// Map 3D direction to cube-face index and (u,v) in [0,1] for that face.
// Face order used here matches OpenGL order: +X, -X, +Y, -Y, +Z, -Z
__device__ inline int faceAndUVFromDir(const float3 d, float& u, float& v) {
    float absX = fabsf(d.x);
    float absY = fabsf(d.y);
    float absZ = fabsf(d.z);

    int face = 0;
    float sc, tc; // intermediate coords in [-1,1]

    if (absX >= absY && absX >= absZ) {
        // major axis X
        if (d.x > 0.0f) {
            // +X
            face = 0;
            sc = -d.z / absX;
            tc = -d.y / absX;
        } else {
            // -X
            face = 1;
            sc = d.z / absX;
            tc = -d.y / absX;
        }
    } else if (absY >= absX && absY >= absZ) {
        // major axis Y
        if (d.y > 0.0f) {
            // +Y
            face = 2;
            sc = d.x / absY;
            tc = d.z / absY;
        } else {
            // -Y
            face = 3;
            sc = d.x / absY;
            tc = -d.z / absY;
        }
    } else {
        // major axis Z
        if (d.z > 0.0f) {
            // +Z
            face = 4;
            sc = d.x / absZ;
            tc = -d.y / absZ;
        } else {
            // -Z
            face = 5;
            sc = -d.x / absZ;
            tc = -d.y / absZ;
        }
    }

    // convert from [-1,1] to [0,1]
    u = 0.5f * (sc + 1.0f);
    v = 0.5f * (tc + 1.0f);
    return face;
}

// Sample environment map given a world-space direction. Returns linear RGB [0..1].
__device__ inline float3 sampleEnvironmentMap(const float3 dir) {
    // Normalize direction
    float3 d = dir;
    d.y = -d.y;
    float len = sqrtf(d.x*d.x + d.y*d.y + d.z*d.z);
    if (len < 1e-6f) return make_float3(0.0f, 0.0f, 0.0f);
    d.x /= len; d.y /= len; d.z /= len;

    float u, v;
    int face = faceAndUVFromDir(d, u, v);

    // Bound uv
    u = fminf(fmaxf(u, 0.0f), 1.0f);
    v = fminf(fmaxf(v, 0.0f), 1.0f);

    // sample appropriate face texture object (float4)
    cudaTextureObject_t tex = dev_envFaces[face];
    if (tex == 0) return make_float3(1.0f, 0.0f, 0.0f);

    // tex2D uses coordinates in [0,1] when normalizedCoords=1.0
    float4 c = tex2D<float4>(tex, u, v);
    return make_float3(c.x, c.y, c.z);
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

    int3 gridPos = calcGridPos(p);
    float h = cudaParams.particleRadius * 2;
    float h2 = h * h;
    float mass = cudaParams.particleMass;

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
                    float px = d_sortedPos_xyz[3 * j + 0];
                    float py = d_sortedPos_xyz[3 * j + 1];
                    float pz = d_sortedPos_xyz[3 * j + 2];
                    float3 posj = make_float3(px, py, pz);
                    float3 r = p - posj;
                    float r_len2 = dot(r, r);
                    if (h2 <= r_len2) continue;

                    float r_len = sqrtf(r_len2);
                    density += mass * DensityKernel(r_len, h);
                }
            }
        }
    }
    return density;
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
    float ndcX = ((px + cudaPreCalculatedRayValues.halfPixel) * cudaPreCalculatedRayValues.invWidthTimes2) - 1.0f;
    float ndcY = 1.0f - ((py + cudaPreCalculatedRayValues.halfPixel) * cudaPreCalculatedRayValues.invHeightTimes2);

    // compute world-space positions for near and far plane
    float4 clipNear = make_float4(ndcX, ndcY, -1.0f, 1.0f);
    float4 clipFar = make_float4(ndcX, ndcY, 1.0f, 1.0f);

    float4 worldNear4 = mulMat4Vec4(invPV, clipNear);
    float4 worldFar4 = mulMat4Vec4(invPV, clipFar);
    if (fabsf(worldNear4.w) < 1e-6f || fabsf(worldFar4.w) < 1e-6f) {
        float3 dir = make_float3(clipFar.x, clipFar.y, clipFar.z);
        float3 envCol = sampleEnvironmentMap(dir);
        unsigned char r = (unsigned char)(clamp(envCol.x, 0.0f, 1.0f) * 255.0f);
        unsigned char g = (unsigned char)(clamp(envCol.y, 0.0f, 1.0f) * 255.0f);
        unsigned char b = (unsigned char)(clamp(envCol.z, 0.0f, 1.0f) * 255.0f);
        buf[idx] = make_uchar4(r, g, b, 255);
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
        float3 envCol = sampleEnvironmentMap(rayDir);
        unsigned char r = (unsigned char)(clamp(envCol.x, 0.0f, 1.0f) * 255.0f);
        unsigned char g = (unsigned char)(clamp(envCol.y, 0.0f, 1.0f) * 255.0f);
        unsigned char b = (unsigned char)(clamp(envCol.z, 0.0f, 1.0f) * 255.0f);
        buf[idx] = make_uchar4(r, g, b, 255);
        return;
    }
    rayDir = normalize(rayDir);

    // intersect with provided bbox
    float tnear, tfar;
    if (!rayBoxIntersect(worldNear, rayDir, bboxMin, bboxMax, 0.0f, 1e20f, tnear, tfar)) {
        float3 envCol = sampleEnvironmentMap(rayDir);
        unsigned char r = (unsigned char)(clamp(envCol.x, 0.0f, 1.0f) * 255.0f);
        unsigned char g = (unsigned char)(clamp(envCol.y, 0.0f, 1.0f) * 255.0f);
        unsigned char b = (unsigned char)(clamp(envCol.z, 0.0f, 1.0f) * 255.0f);
        buf[idx] = make_uchar4(r, g, b, 255);
        return;
    }

    // step size (kept simple)
    float dt = cudaParams.rayStepSize;
    float invDt = cudaPreCalculatedRayValues.invRayStep;
    int steps = max(1, (int)((tfar - tnear) * invDt));
    float t = tnear;

    // simple threshold: if density (relative to restDensity) is >= this -> semi-transparent blue contribution
    const float waterThresholdRel = cudaParams.restDensity * 0.7f;

    float3 accumColor = make_float3(0.0f, 0.0f, 0.0f);
    float accumAlpha = 0.0f;

    for (int i = 0; i < steps; ++i) {
        float sampleT = t + 0.5f * dt;
        float3 pos = worldNear + rayDir * sampleT;

        // sample kernel sum (particles or procedural)
        float kernelSum = sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pos, supportRadius);

        // convert to physical density and compare relative to rest density
        float physicalDensity = kernelSum * cudaParams.particleMass;
        float refDensity = cudaParams.restDensity;
        float densityRel = (refDensity > 0.0f) ? (physicalDensity / refDensity) : 0.0f;

        if (densityRel >= waterThresholdRel) {
            // compute a local normal from density gradient (central differences)
            float eps = fmaxf(1e-3f, supportRadius * 0.5f);
            float dx = (sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pos + make_float3(eps, 0, 0), supportRadius)
                      - sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pos - make_float3(eps, 0, 0), supportRadius)) * (0.5f / eps);
            float dy = (sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pos + make_float3(0, eps, 0), supportRadius)
                      - sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pos - make_float3(0, eps, 0), supportRadius)) * (0.5f / eps);
            float dz = (sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pos + make_float3(0, 0, eps), supportRadius)
                      - sampleDensityAny(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pos - make_float3(0, 0, eps), supportRadius)) * (0.5f / eps);

            float3 grad = make_float3(dx, dy, dz);
            float glen = length(grad);
            // Normal should point from fluid -> air (surface normal outwards). density gradient points towards increasing density (into fluid),
            // so we take -grad to get outward normal.
            float3 N = (glen > 1e-6f) ? normalize(-grad) : make_float3(0.0f, 1.0f, 0.0f);

            // material indices
            float nAir = (float)cudaParams.refractionIndexAir;
            float nFluid = (float)cudaParams.refractionIndexFluid;
            // eta = n1 / n2  (incident medium / transmitted medium)
            float eta = nAir / nFluid;

            // compute refracted direction (if TIR occurs refractVec returns zero)
            float3 refrDir = refractVec(rayDir, N, eta);
            bool tir = (fabsf(refrDir.x) < 1e-6f && fabsf(refrDir.y) < 1e-6f && fabsf(refrDir.z) < 1e-6f);

            // reflection direction
            float3 reflDir = reflect(rayDir, N);

            // Fresnel: compute F0 for dielectric and use Schlick
            float F0 = powf((nAir - nFluid) / (nAir + nFluid), 2.0f);
            float cosTheta = clamp(dot(-rayDir, N), 0.0f, 1.0f);
            float fresnel = fresnelSchlick(cosTheta, F0);

            // sample environment for transmitted and reflected rays
            float3 envTrans = make_float3(0.0f, 0.0f, 0.0f);
            if (!tir) envTrans = sampleEnvironmentMap(refrDir);
            // when TIR occurs, treat envTrans as black and use reflected env
            float3 envRefl = sampleEnvironmentMap(reflDir);

            // combine according to fresnel (fresnel gives reflection weight)
            float3 envCombined = envRefl * fresnel + envTrans * (1.0f - fresnel);

            // tint the transmitted color slightly towards water color to give the blue look
            const float3 waterTint = make_float3(0.0f, 0.1f, 0.9f);
            float3 sampleCol = lerp(waterTint * 0.9f + envCombined * 0.1f, envCombined, 0.35f);

            // opacity: simple mapping from how much above threshold (kept small so it's translucent)
            float opacity = 0.05f;

            // front-to-back compositing
            float oneMinusA = 1.0f - accumAlpha;
            accumColor = accumColor + sampleCol * (opacity * oneMinusA);
            accumAlpha += opacity * oneMinusA;

            if (accumAlpha >= 0.995f) break;
        }

        t += dt;
    }

    // composite accumulated volume color over environment map background
    // If the ray exits the volume (or the volume is partially transparent), sample the environment along the ray
    float3 envCol = sampleEnvironmentMap(rayDir);
    float oneMinusAccum = 1.0f - accumAlpha;
    float3 finalCol = accumColor + envCol * oneMinusAccum;

    unsigned char rr = (unsigned char)(clamp(finalCol.x, 0.0f, 1.0f) * 255.0f);
    unsigned char gg = (unsigned char)(clamp(finalCol.y, 0.0f, 1.0f) * 255.0f);
    unsigned char bb = (unsigned char)(clamp(finalCol.z, 0.0f, 1.0f) * 255.0f);
    unsigned char aa = (unsigned char)(255.0f);
    buf[idx] = make_uchar4(rr, gg, bb, aa);
}

extern "C" {

    // copy m_params into device constant memory
	void setPrecomputedParams(PreCalculatedRayValues* preCalculatedRayValues) {
        checkCudaErrors(cudaMemcpyToSymbol(cudaPreCalculatedRayValues, preCalculatedRayValues, sizeof(PreCalculatedRayValues)));
	}


    void launchVolumeFromPBO(void* devPtr, int width, int height, const float* invPVMatrix,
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

    void setEnvMap(const cudaTextureObject_t* texObjects, int count)
    {
        // Prepare host-side temporary array of 6 handles
        cudaTextureObject_t tmp[6] = { 0,0,0,0,0,0 };
        if (texObjects && count > 0) {
            int n = (count < 6) ? count : 6;
            for (int i = 0; i < n; ++i) tmp[i] = texObjects[i];
        }
        // Copy to device symbol 'dev_envFaces' (device-global array of 6 texture objects)
        cudaError_t err = cudaMemcpyToSymbol(dev_envFaces, tmp, sizeof(tmp));
        if (err != cudaSuccess) {
            fprintf(stderr, "setEnvMap: cudaMemcpyToSymbol(dev_envFaces) failed: %s\n", cudaGetErrorString(err));
        }
    }

}

