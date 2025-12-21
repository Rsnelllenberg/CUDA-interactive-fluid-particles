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
#include "fluid_renderer_kernel.h"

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

__device__ inline void sampleFromParticlesGrid(
    const float* d_sortedPos_xyz,
    const unsigned int* cellStart,
    const unsigned int* cellEnd,
    unsigned int numCells,
    int numParticles,
    float3 p,
    bool needDensity,
    bool needGradient,
    bool needMaterialWeights,
    const float* d_sortedMixture,
    float* outDensity,        // pointer to single float (optional)
    float3* outGrad,         // pointer to float3 (optional)
    float* outWeights        // pointer to array of length NUM_MATERIAL_TYPES (optional)
) {
    // initialize outputs
    if (needDensity && outDensity) *outDensity = 0.0f;
    if (needGradient && outGrad) *outGrad = make_float3(0.0f, 0.0f, 0.0f);
    if (needMaterialWeights && outWeights) {
#pragma unroll
        for (int m = 0; m < NUM_MATERIAL_TYPES; ++m) outWeights[m] = 0.0f;
    }

    // nothing to do if no grid data
    if (!d_sortedPos_xyz || !cellStart || !cellEnd || numCells == 0 || numParticles <= 0) {
        return;
    }

    const float h = cudaParams.particleRadius * 2.0f;
    const float h2 = h * h;

    int3 gridPos = calcGridPos(p);
    float totalWeights = 0.0f;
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
                    // read particle position
                    float px = d_sortedPos_xyz[3 * j + 0];
                    float py = d_sortedPos_xyz[3 * j + 1];
                    float pz = d_sortedPos_xyz[3 * j + 2];
                    float3 pj = make_float3(px, py, pz);

                    float3 rvec = p - pj;
                    float r2 = dot(rvec, rvec);
                    if (r2 >= h2) continue; // outside kernel support

                    float r = sqrtf(r2);
                    // compute kernel weight(s)
                    float w = DensityKernel(r, h);
                    if (needDensity && outDensity) {
                        *outDensity += w;
                    }
                    if (needGradient && outGrad) {
                        float deriv = DensityDerivative(r, h);
                        // gradDensity accumulates rvec * derivative divides by r to normilize
                        *outGrad = *outGrad + (rvec * deriv) / r;
                    }
                    if (needMaterialWeights && outWeights && d_sortedMixture) {
						totalWeights += w;
                        const float* mixPtr = d_sortedMixture + j * NUM_MATERIAL_TYPES;
                        #pragma unroll
                        for (int m = 0; m < NUM_MATERIAL_TYPES; ++m) {
                            outWeights[m] += w * mixPtr[m];
                        }
                    }
                }
            }
        }
    }
    if (needMaterialWeights && outWeights) {
        // normalize by total weight to get proper mixture proportions
        if (totalWeights > 1e-6f) {
            #pragma unroll
            for (int m = 0; m < NUM_MATERIAL_TYPES; ++m) {
                outWeights[m] /= totalWeights;
            }
        }
    }
}

__device__ float sampleDensity(const float* d_sortedPos_xyz, int numParticles, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells, float3 pos) {
    if (d_sortedPos_xyz && d_cellStart && d_cellEnd && numCells > 0) {
        // call unified helper (use provided numCells)
        float density = 0.0f;
        sampleFromParticlesGrid(d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells,
            numParticles, pos,
            /*needDensity*/ true, /*needGradient*/ false, /*needMaterialWeights*/ false,
            /*d_sortedMixture*/ nullptr,
            &density, nullptr, nullptr);
        return density;
    }
    else {
        return sampleDensityProcedural(pos);
    }
}

__device__ float sampleDensityAndMaterial(const float* d_sortedPos_xyz, const float* d_sortedMixture, int numParticles, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells,
    float3 pos, float* weights) // array of length NUM_MATERIAL_TYPES
{
    float density = 0.0f;
    if (d_sortedPos_xyz && d_cellStart && d_cellEnd && numCells > 0) {
        sampleFromParticlesGrid(d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells,
            numParticles, pos,
            /*needDensity*/ true, /*needGradient*/ false, /*needMaterialWeights*/ true,
            d_sortedMixture,
            &density, nullptr, weights);
    }
    return density;

}

__device__ void sampleDensityAndNormal(
    const float* d_sortedPos_xyz, int numParticles,
    const unsigned int* cellStart, const unsigned int* cellEnd, unsigned int numCells,
    float3 pos,
    float* outDensity,      // optional (may be nullptr)
    float3* outNormal)      // optional (may be nullptr)
{
    // compute densitySum and gradient (if particle grid available)
    float densitySum = 0.0f;
    float3 gradDensity = make_float3(0.0f, 0.0f, 0.0f);

    if (d_sortedPos_xyz && cellStart && cellEnd && numCells > 0) {
        // reuse unified sampling helper to compute density + gradient
        sampleFromParticlesGrid(d_sortedPos_xyz, cellStart, cellEnd, numCells,
            numParticles, pos,
            /*needDensity*/ true, /*needGradient*/ true, /*needMaterialWeights*/ false,
            /*d_sortedMixture*/ nullptr,
            &densitySum, &gradDensity, nullptr);
    }
    else {
        // fallback procedural density
        densitySum = sampleDensityProcedural(pos);
        gradDensity = make_float3(0.0f, 0.0f, 0.0f);
    }

    // compute normal from density gradient (points out of high-density region)
    float3 normal;
    float gradLen2 = dot(gradDensity, gradDensity);
    if (gradLen2 > 1e-12f) {
        normal = normalize(-gradDensity); // convention: outward from high-density
    }
    else {
        normal = make_float3(0.0f, 1.0f, 0.0f);
    }

    if (outDensity) *outDensity = densitySum;
    if (outNormal) *outNormal = normal;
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

// helper to pack float3 color into uchar4 buffer (deduplicates repeated code)
__device__ inline void storeColorToBuf(uchar4* buf, int idx, const float3 color) {
    unsigned char r = (unsigned char)(clamp(color.x, 0.0f, 1.0f) * 255.0f);
    unsigned char g = (unsigned char)(clamp(color.y, 0.0f, 1.0f) * 255.0f);
    unsigned char b = (unsigned char)(clamp(color.z, 0.0f, 1.0f) * 255.0f);
    buf[idx] = make_uchar4(r, g, b, 255);
}

// VERY inefficient volume normal computation via density gradient (not used in final kernel)
//__device__ float3 computeVolumeNormalAny(
//    const float* d_particles_xyz, int numParticles,
//    const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells,
//    float3 pos)
//{
//	float supportRadius = cudaParams.particleRadius;
//    // central difference step - proportional to support radius but clamped to a small epsilon
//    float eps = fmaxf(supportRadius * 0.25f, 0.005f);
//
//    // sample densities around pos
//    float3 ppx = make_float3(pos.x + eps, pos.y, pos.z);
//    float3 pmx = make_float3(pos.x - eps, pos.y, pos.z);
//    float3 ppy = make_float3(pos.x, pos.y + eps, pos.z);
//    float3 pmy = make_float3(pos.x, pos.y - eps, pos.z);
//    float3 ppz = make_float3(pos.x, pos.y, pos.z + eps);
//    float3 pmz = make_float3(pos.x, pos.y, pos.z - eps);
//
//    float dx = sampleDensity(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, ppx)
//             - sampleDensity(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pmx);
//    float dy = sampleDensity(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, ppy)
//             - sampleDensity(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pmy);
//    float dz = sampleDensity(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, ppz)
//             - sampleDensity(d_particles_xyz, numParticles, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, pmz);
//
//    float3 grad = make_float3(dx, dy, dz) * (0.5f / eps);
//
//    // We want a normal pointing out from the higher-density region (surface normal).
//    // If density is higher inside the fluid, grad points towards higher density; invert to get outward normal.
//    float3 n = normalize(-grad);
//
//    // Fallback if gradient is zero
//    if (isnan(n.x) || isnan(n.y) || isnan(n.z)) {
//        return make_float3(0.0f, 1.0f, 0.0f);
//    }
//    return n;
//}


// Ensure normal points opposite to the ray direction (i.e. roughly facing the camera)
__device__ inline void orientNormalOppositeRay(float3& normal, const float3& rayDir)
{
    // If normal points in similar direction as rayDir (dot > 0), flip it.
    float d = dot(normal, rayDir);
    if (d > 0.0f) {
        normal = make_float3(-normal.x, -normal.y, -normal.z);
    }
}

// Old meant of single material classification based on density threshold
__device__ uint getMaterialFromDensity(float density)
{
    return (density > cudaParams.particleDensity[0] * 0.5f) ? 1u : 0u; // TODO replacy with classifyMaterial if multiple materials
}

// Map material index -> debug color
__device__ inline float3 mapMaterialToColor(unsigned int matIdx)
{
    // Provide a distinct color per material index; extend as needed.
    switch (matIdx) {
    case 0: return make_float3(0.9f, 0.08f, 0.08f); // background / air (dark)
    case 1: return make_float3(0.02f, 0.12f, 0.8f);  // blue (water)
    case 2: return make_float3(0.09f, 0.05f, 0.05f);  // red
    case 3: return make_float3(0.05f, 0.8f, 0.05f);  // green
    case 4: return make_float3(0.95f, 0.85f, 0.05f); // yellow
    case 5: return make_float3(0.8f, 0.05f, 0.8f);   // magenta
    case 6: return make_float3(0.05f, 0.8f, 0.8f);   // cyan
    case 7: return make_float3(0.95f, 0.5f, 0.1f);   // orange
    default:
        // fallback: generate color from index hash
    {
        unsigned int h = matIdx * 1664525u + 1013904223u;
        float r = ((h >> 0) & 0xFF) / 255.0f;
        float g = ((h >> 8) & 0xFF) / 255.0f;
        float b = ((h >> 16) & 0xFF) / 255.0f;
        return make_float3(r, g, b);
    }
    }
}

//__device__ float sign(float x)
//
//{
//
//    const  int pos = signbit(x);
//
//    const int neg = signbit(-x);
//
//    return (pos - neg) / (pos + neg);
//
//}
//
//__device__ float3 sign(float3 x)
//
//{
//	return make_float3(sign(x.x), sign(x.y), sign(x.z));
//}

__device__ void boxEdgeNormal(float3& pos, float3& bboxMin, float3& bboxMax, float3& normal)
{
	//if (pos.x != 0.0f && pos.y != 0.0f && pos.z != 0.0f) {
 //       float3 minfaces = 1.0 + sign(bboxMin - pos);
 //       float3 maxfaces = 1.0 + sign(pos - bboxMax);
 //       normal = maxfaces - minfaces;
 //   } else {
        // compute absolute distances to each face
        float dxMin = fabsf(pos.x - bboxMin.x);
        float dxMax = fabsf(bboxMax.x - pos.x);
        float dyMin = fabsf(pos.y - bboxMin.y);
        float dyMax = fabsf(bboxMax.y - pos.y);
        float dzMin = fabsf(pos.z - bboxMin.z);
        float dzMax = fabsf(bboxMax.z - pos.z);

        // find smallest distance -> closest face
        float minDist = dxMin;
        int faceIdx = 0; // 0: dxMin, 1: dxMax, 2: dyMin, 3: dyMax, 4: dzMin, 5: dzMax
        if (dxMax < minDist) { minDist = dxMax; faceIdx = 1; }
        if (dyMin < minDist) { minDist = dyMin; faceIdx = 2; }
        if (dyMax < minDist) { minDist = dyMax; faceIdx = 3; }
        if (dzMin < minDist) { minDist = dzMin; faceIdx = 4; }
        if (dzMax < minDist) { minDist = dzMax; faceIdx = 5; }

        // set outward normal for that face
        switch (faceIdx) {
        case 0: normal = make_float3(-1.0f, 0.0f, 0.0f); break; // x == bboxMin
        case 1: normal = make_float3(1.0f, 0.0f, 0.0f); break;  // x == bboxMax
        case 2: normal = make_float3(0.0f, -1.0f, 0.0f); break; // y == bboxMin
        case 3: normal = make_float3(0.0f, 1.0f, 0.0f); break;  // y == bboxMax
        case 4: normal = make_float3(0.0f, 0.0f, -1.0f); break; // z == bboxMin
        case 5: default: normal = make_float3(0.0f, 0.0f, 1.0f); break;  // z == bboxMax
        }
    //}
}

__device__ void setupCamera(int px, int py, Mat4& invPV, uchar4* buf, int idx, float3& worldNear, float3& worldFar, float3& rayDir, const float3& bboxMin, const float3& bboxMax, float& tnear, float& tfar, bool& retFlag)
{
    retFlag = true;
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
        storeColorToBuf(buf, idx, envCol);
        return;
    }
    float invWn = 1.0f / worldNear4.w;
    float invWf = 1.0f / worldFar4.w;
    float4 wn = worldNear4 * invWn;
    float4 wf = worldFar4 * invWf;
    worldNear = make_float3(wn.x, wn.y, wn.z);
    worldFar = make_float3(wf.x, wf.y, wf.z);

    rayDir = worldFar - worldNear;
    float rayLen = length(rayDir);
    if (rayLen < 1e-6f) {
        float3 envCol = sampleEnvironmentMap(rayDir);
        storeColorToBuf(buf, idx, envCol);
        return;
    }
    rayDir = normalize(rayDir);

    // intersect with provided bbox
    if (!rayBoxIntersect(worldNear, rayDir, bboxMin, bboxMax, 0.0f, 1e20f, tnear, tfar)) {
        float3 envCol = sampleEnvironmentMap(rayDir);
        storeColorToBuf(buf, idx, envCol);
        return;
    }
    retFlag = false;
}

__device__ void findSurfaceNormal(
    const float* d_sortedPos_xyz, int numParticles,
    const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells,
    float3 p0, float3 p1, float3* outNormal, int maxIters, unsigned int previousMaterial)
{
    // Ensure sensible iteration count
    if (maxIters <= 0) maxIters = 2;

    float3 left = p0;
    float3 right = p1;

    for (int i = 0; i < maxIters; ++i) {
        float3 mid = make_float3(0.5f * (left.x + right.x), 0.5f * (left.y + right.y), 0.5f * (left.z + right.z));
        float density = sampleDensity(d_sortedPos_xyz, numParticles, d_cellStart, d_cellEnd, numCells, mid);
		uint mm = getMaterialFromDensity(density);

        if (mm == previousMaterial) {
            left = mid;
        }
        else {
            right = mid;
        }
    }

    // compute normal at final midpoint
    float3 finalMid = make_float3(0.5f * (left.x + right.x), 0.5f * (left.y + right.y), 0.5f * (left.z + right.z));
    float dummyDensity = 0.0f;
    sampleDensityAndNormal(d_sortedPos_xyz, numParticles, d_cellStart, d_cellEnd, numCells, finalMid, &dummyDensity, outNormal);
}

__global__ void volumeKernelWater(uchar4* buf, int w, int h, Mat4 invPV,
    int numParticles,
    float3 bboxMin, float3 bboxMax,
    const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells) {

    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= w || py >= h) return;
    int idx = py * w + px;


    float tnear, tfar;
    float3 worldNear, worldFar, rayDir;

    bool retFlag;
    setupCamera(px, py, invPV, buf, idx, worldNear, worldFar, rayDir, bboxMin, bboxMax, tnear, tfar, retFlag);
    if (retFlag) return;

    // step size (kept simple)
    float dt = cudaParams.rayStepSize;
    float invDt = cudaPreCalculatedRayValues.invRayStep;
    int steps = max(1, (int)((tfar - tnear) * invDt));


    float3 accumColor = make_float3(0.0f, 0.0f, 0.0f);
    float accumAlpha = 0.0f;

    float3 pos = worldNear + rayDir * tnear;
	float3 rayStep = rayDir * dt;

    float3 normal = make_float3(0.0f, 1.0f, 0.0f);
    uint previousMaterial = 0;
	uint currentMaterial = 0; 

    if(tnear < 0.01f) {
        // starting inside the volume - classify initial material
        previousMaterial = getMaterialFromDensity(sampleDensity(d_sortedPos_xyz, numParticles, d_cellStart, d_cellEnd, numCells, pos));
	}

    // parameters for optical behavior
    const float refractiveIndexWater = 1.333f;
    const float baseF0 = 0.02f; // base reflectivity for water
    // tuned water tint (clear water is desaturated, slightly green-blue)
    const float3 waterTint = make_float3(0.02f, 0.12f, 0.18f);

    for (int i = 0; i < steps + 1; ++i) {
        // sample kernel sum (particles or procedural)
        if(i == steps) {
			currentMaterial = 0; // at end, assume air
            boxEdgeNormal(pos, bboxMin, bboxMax, normal);
            orientNormalOppositeRay(normal, rayDir);
        } else if (i == 0 && tnear > 1.0f) {
            currentMaterial = getMaterialFromDensity(sampleDensity(d_sortedPos_xyz, numParticles,
                d_cellStart, d_cellEnd, numCells,
                pos));

            boxEdgeNormal(pos, bboxMin, bboxMax, normal);
            orientNormalOppositeRay(normal, rayDir);
        }
        else {
            currentMaterial = getMaterialFromDensity(sampleDensity(d_sortedPos_xyz, numParticles,
                d_cellStart, d_cellEnd, numCells,
                pos));

            if (previousMaterial != currentMaterial) {
                findSurfaceNormal( d_sortedPos_xyz, numParticles,
                    d_cellStart, d_cellEnd, numCells,
                    pos - rayStep, pos, &normal, 3, previousMaterial);
            }
        }

        if (currentMaterial == 1) {
            float opacity = 0.02f * dt;
            float oneMinusA = 1.0f - accumAlpha;
            accumColor = accumColor + waterTint * (opacity * oneMinusA);
            accumAlpha += opacity * oneMinusA;

            if (accumAlpha >= 0.995f) break;
        }

        if (previousMaterial != currentMaterial) {

			

            // incident is current rayDir
            float cosTheta = clamp(dot(-rayDir, normal), 0.0f, 1.0f);
            float F = fresnelSchlick(cosTheta, baseF0);

            // compute reflection direction (for environment reflection)
            float3 reflectDir = rayDir - 2.0f * dot(rayDir, normal) * normal;
            reflectDir = normalize(reflectDir);

            float eta;
            // if entering water: air -> water
            if (previousMaterial == 0 && currentMaterial == 1) {
                eta = 1.0f / refractiveIndexWater;
            }
            else if (previousMaterial == 1 && currentMaterial == 0) {    // exiting water: water -> air
                eta = refractiveIndexWater / 1.0f;
            }

            float3 refracted = refractVec(rayDir, normal, eta);
            if (length(refracted) > 1e-6f) {
                rayDir = normalize(refracted);
            }
            else {
                rayDir = reflectDir;
            }

            // Add a reflection contribution at the boundary based on Fresnel term
            float3 envReflection = sampleEnvironmentMap(reflectDir);
            float boundaryReflectionStrength = F * (1.0f - accumAlpha);
            accumColor += envReflection * boundaryReflectionStrength;
            accumAlpha += boundaryReflectionStrength;
            if (accumAlpha >= 0.995f) break;

            // update ray step to the new direction
            rayStep = rayDir * dt;
        }

        previousMaterial = currentMaterial;
        pos += rayStep;
    }

    // composite accumulated volume color over environment map background
    // If the ray exits the volume (or the volume is partially transparent), sample the environment along the ray
    float3 envCol = sampleEnvironmentMap(rayDir);
    float oneMinusAccum = 1.0f - accumAlpha;
    float3 finalCol = accumColor + envCol * oneMinusAccum;

    storeColorToBuf(buf, idx, finalCol);
}

// ---------------- Debug density visualization kernel ----------------
// Visualizes the density field:
// - densities lower than rest density -> blue
// - densities close to rest density -> white
// - densities above rest density -> red
__global__ void debugKernelDensity(uchar4* buf, int w, int h, Mat4 invPV,
    int numParticles,
    float3 bboxMin, float3 bboxMax,
    const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= w || py >= h) return;
    int idx = py * w + px;

    float tnear, tfar;
    float3 worldNear, worldFar, rayDir;

    bool retFlag;
    setupCamera(px, py, invPV, buf, idx, worldNear, worldFar, rayDir, bboxMin, bboxMax, tnear, tfar, retFlag);
    if (retFlag) return;

    // step size
    float dt = cudaParams.rayStepSize;
    float invDt = cudaPreCalculatedRayValues.invRayStep;
    int steps = max(1, (int)((tfar - tnear) * invDt));

    float3 accumColor = make_float3(0.0f, 0.0f, 0.0f);
    float accumAlpha = 0.0f;

    float3 pos = worldNear + rayDir * tnear;
    float3 rayStep = rayDir * dt;

    // Color ramp anchors
    const float3 blue = make_float3(0.0f, 0.0f, 1.0f);
    const float3 white = make_float3(1.0f, 1.0f, 1.0f);
    const float3 red = make_float3(1.0f, 0.0f, 0.0f);

    // physical density (use index 0 / water for now)
    const float refDensity = cudaParams.particleDensity[0];
    const float invRefDensity = (refDensity > 1e-12f) ? (1.0f / refDensity) : 0.0f;

    for (int i = 0; i < steps; ++i) {
        float kernelSum = sampleDensity(d_sortedPos_xyz, numParticles, d_cellStart, d_cellEnd, numCells, pos);
        float densityRel = kernelSum * invRefDensity;
        float sampleAlpha = 0.1f * dt;
        // Map densityRel to color:
        //  - [0,1] -> blue -> white
        //  - [1,2+] -> white -> red (clamp above 2)
        float3 sampleColor;
        if (densityRel <= 1.0f) {
            float tcol = fminf(fmaxf(densityRel, 0.0f), 1.0f);
            sampleColor = blue * (1.0f - tcol) + white * tcol;
            if(kernelSum <= 1e-12f) {
                sampleAlpha = 0.0f;
			}
        }
        else {
            float tcol = fminf(fmaxf(densityRel - 1.0f, 0.0f), 1.0f); // (densityRel-1)/1
            sampleColor = white * (1.0f - tcol) + red * tcol;
            sampleAlpha = 0.02f * dt;
        }

        // Accumulative compositing (front-to-back)
        // Use density to drive opacity; tuned for visibility.
        

        float oneMinusA = 1.0f - accumAlpha;
        accumColor = accumColor + sampleColor * (sampleAlpha * oneMinusA);
        accumAlpha += sampleAlpha * oneMinusA;

        if (accumAlpha >= 0.995f) break;

        pos += rayStep;
    }

    // Composite over environment map
    float3 envCol = sampleEnvironmentMap(rayDir);
    float oneMinusAccum = 1.0f - accumAlpha;
    float3 finalCol = accumColor + envCol * oneMinusAccum;

    unsigned char rr = (unsigned char)(clamp(finalCol.x, 0.0f, 1.0f) * 255.0f);
    unsigned char gg = (unsigned char)(clamp(finalCol.y, 0.0f, 1.0f) * 255.0f);
    unsigned char bb = (unsigned char)(clamp(finalCol.z, 0.0f, 1.0f) * 255.0f);
    buf[idx] = make_uchar4(rr, gg, bb, 255);
}

// Ray-marching debug kernel that assigns per-sample material via particle mixtures (if available)
// and renders the dominant material color along the ray using simple alpha compositing.
__global__ void debugKernelMaterial(uchar4* buf, int w, int h, Mat4 invPV,
    int numParticles,
    float3 bboxMin, float3 bboxMax,
    const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells,
    const float* d_sortedMixture)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= w || py >= h) return;
    int idx = py * w + px;


    float tnear, tfar;
    float3 worldNear, worldFar, rayDir;

    bool retFlag;
    setupCamera(px, py, invPV, buf, idx, worldNear, worldFar, rayDir, bboxMin, bboxMax, tnear, tfar, retFlag);
    if (retFlag) return;

    // step size (kept simple)
    float dt = cudaParams.rayStepSize;
    float invDt = cudaPreCalculatedRayValues.invRayStep;
    int steps = max(1, (int)((tfar - tnear) * invDt));


    float3 accumColor = make_float3(0.0f, 0.0f, 0.0f);
    float accumAlpha = 0.0f;

    float3 pos = worldNear + rayDir * tnear;
    float3 rayStep = rayDir * dt;

    for (int i = 0; i < steps; ++i) {
        unsigned int finalMat = 0;

		float3 matColor = make_float3(0.0f, 0.0f, 0.0f);
        if (d_sortedMixture && d_sortedPos_xyz && d_cellStart && d_cellEnd && numCells > 0 && numParticles > 0) {
            // Use unified helper to compute per-material weighted contributions
            float weights[NUM_MATERIAL_TYPES];
            #pragma unroll
            for (int m = 0; m < NUM_MATERIAL_TYPES; ++m) weights[m] = 0.0f;
            
            // sampleDensityAndMaterial returns density; weights[] are populated with per-material contributions
            float density = sampleDensityAndMaterial( 
                d_sortedPos_xyz, d_sortedMixture,
                numParticles,
                d_cellStart, d_cellEnd, numCells,
                pos, weights);

            // pick dominant material from weights (use max weight)
            float maxW = 0.0f;
            int argMax = 0;
            for (int m = 0; m < NUM_MATERIAL_TYPES; ++m) {
                if (weights[m] > maxW) { maxW = weights[m]; argMax = m; }
                matColor = matColor + weights[m] * mapMaterialToColor(m);
            }
            finalMat = (unsigned int)argMax;

            // use a small threshold on maxW to decide whether the sample contributes opacity
            float weightThreshold = 1e-5f;
            float sampleAlpha = (maxW > weightThreshold) ? (0.02f * dt) : 0.0f;

            float oneMinusA = 1.0f - accumAlpha;
            accumColor = accumColor + matColor * (sampleAlpha * oneMinusA);
            accumAlpha += sampleAlpha * oneMinusA;
            if (accumAlpha >= 0.995f) break;
        } else {
            // no particle mixture data -> nothing to do this sample
        }

		pos += rayStep;
    }

    // composite over environment color sampled along ray direction
    float3 envCol = sampleEnvironmentMap(rayDir);
    float oneMinusAccum = 1.0f - accumAlpha;
    float3 finalCol = accumColor + envCol * oneMinusAccum;
    storeColorToBuf(buf, idx, finalCol);
}


extern "C" {

    // copy m_params into device constant memory
	void setPrecomputedParams(PreCalculatedRayValues* preCalculatedRayValues) {
        checkCudaErrors(cudaMemcpyToSymbol(cudaPreCalculatedRayValues, preCalculatedRayValues, sizeof(PreCalculatedRayValues)));
	}

    void materialDebugRenderer(void* devPtr, int width, int height, const float* invPVMatrix,
        int numParticles,
        float3 bboxMin, float3 bboxMax,
        const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells,
        const float* d_sortedMixture)
    {
        if (!devPtr || width <= 0 || height <= 0 || !invPVMatrix) return;

        Mat4 invPV;
        memcpy(invPV.m, invPVMatrix, sizeof(invPV.m));

        uchar4* d_buf = reinterpret_cast<uchar4*>(devPtr);

        // launch 2D kernel over pixels: block (16x16) is a good default for image work
        dim3 block(16, 16);
        dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

        debugKernelMaterial << <grid, block >> > (d_buf, width, height, invPV, numParticles, bboxMin, bboxMax, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells, d_sortedMixture);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "debugKernelMaterial launch error: %s\n", cudaGetErrorString(err));
        }

        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaDeviceSynchronize error: %s\n", cudaGetErrorString(err));
        }
    }

	// render volume into PBO
    void waterRenderer(void* devPtr, int width, int height, const float* invPVMatrix,
        int numParticles,
        float3 bboxMin, float3 bboxMax,
        const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells) {
        if (!devPtr || width <= 0 || height <= 0 || !invPVMatrix) return;

        Mat4 invPV;
        memcpy(invPV.m, invPVMatrix, sizeof(invPV.m));

        uchar4* d_buf = reinterpret_cast<uchar4*>(devPtr);

        // launch 2D kernel over pixels: block (16x16) is a good default for image work
        dim3 block(16, 16);
        dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

        volumeKernelWater << <grid, block >> > (d_buf, width, height, invPV, numParticles, bboxMin, bboxMax, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "volumeKernelWater launch error: %s\n", cudaGetErrorString(err));
        }

        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaDeviceSynchronize error: %s\n", cudaGetErrorString(err));
        }
    }

    // render volume into PBO
    void debugRenderer(void* devPtr, int width, int height, const float* invPVMatrix,
        int numParticles,
        float3 bboxMin, float3 bboxMax,
        const float* d_sortedPos_xyz, const unsigned int* d_cellStart, const unsigned int* d_cellEnd, unsigned int numCells) {
        if (!devPtr || width <= 0 || height <= 0 || !invPVMatrix) return;

        Mat4 invPV;
        memcpy(invPV.m, invPVMatrix, sizeof(invPV.m));

        uchar4* d_buf = reinterpret_cast<uchar4*>(devPtr);

        // launch 2D kernel over pixels: block (16x16) is a good default for image work
        dim3 block(16, 16);
        dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

        debugKernelDensity << <grid, block >> > (d_buf, width, height, invPV, numParticles, bboxMin, bboxMax, d_sortedPos_xyz, d_cellStart, d_cellEnd, numCells);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "debugKernelDensity launch error: %s\n", cudaGetErrorString(err));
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

