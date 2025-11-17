#pragma once

// Lightweight host/device helpers and operator overloads for CUDA float3/float4.
// Inline __host__ __device__ implementations so NVCC will inline to efficient code.

#include <cuda_runtime.h>
#include <cmath>

// scalar clamp
static inline __host__ __device__ float f_clamp(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

// constructors
static inline __host__ __device__ float3 f3_make(float x, float y, float z) { return make_float3(x, y, z); }
static inline __host__ __device__ float4 f4_make(float x, float y, float z, float w) { return make_float4(x, y, z, w); }

// basic scalar ops for float3/float4
static inline __host__ __device__ float3 f3_scale(const float3& a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
static inline __host__ __device__ float4 f4_scale(const float4& a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }

// length / dot / normalize
static inline __host__ __device__ float f3_dot(const float3& a, const float3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline __host__ __device__ float f3_length(const float3& a) { return sqrtf(f3_dot(a, a)); }
static inline __host__ __device__ float3 f3_normalize(const float3& a) {
    float L = f3_length(a);
    return (L > 1e-12f) ? f3_scale(a, 1.0f / L) : make_float3(0.0f, 0.0f, 0.0f);
}

static inline __host__ __device__ float f4_dot(const float4& a, const float4& b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }
static inline __host__ __device__ float f4_length(const float4& a) { return sqrtf(f4_dot(a, a)); }
static inline __host__ __device__ float4 f4_normalize(const float4& a) {
    float L = f4_length(a);
    return (L > 1e-12f) ? f4_scale(a, 1.0f / L) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// conversions
static inline __host__ __device__ float4 f3_to_f4(const float3& v, float w = 0.0f) { return make_float4(v.x, v.y, v.z, w); }
static inline __host__ __device__ float3 f4_to_f3(const float4& v) { return make_float3(v.x, v.y, v.z); }

// Lerp
static inline __host__ __device__ float3 f3_lerp(const float3& a, const float3& b, float t) {
    return make_float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}
static inline __host__ __device__ float4 f4_lerp(const float4& a, const float4& b, float t) {
    return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
}

// Operator overloads implement arithmetic directly (removed duplicate f3_add/f3_sub helpers).
// float3
static inline __host__ __device__ float3 operator+(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
static inline __host__ __device__ float3 operator-(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
static inline __host__ __device__ float3 operator*(const float3& a, const float3& b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}
static inline __host__ __device__ float3 operator/(const float3& a, const float3& b) {
    return make_float3(a.x / b.x, a.y / b.y, a.z / b.z);
}
static inline __host__ __device__ float3 operator*(const float3& a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
static inline __host__ __device__ float3 operator*(float s, const float3& a) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
static inline __host__ __device__ float3 operator-(const float3& a) {
    return make_float3(-a.x, -a.y, -a.z);
}

// float4
static inline __host__ __device__ float4 operator+(const float4& a, const float4& b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
static inline __host__ __device__ float4 operator-(const float4& a, const float4& b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}
static inline __host__ __device__ float4 operator*(const float4& a, const float4& b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
static inline __host__ __device__ float4 operator/(const float4& a, const float4& b) {
    return make_float4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w);
}
static inline __host__ __device__ float4 operator*(const float4& a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}
static inline __host__ __device__ float4 operator*(float s, const float4& a) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}
static inline __host__ __device__ float4 operator-(const float4& a) {
    return make_float4(-a.x, -a.y, -a.z, -a.w);
}