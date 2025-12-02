#pragma once

#include "vector_types.h"

// pre-calculated ray values to optimize per-pixel ray calculations
struct PreCalculatedRayValues
{
    // inverse framebuffer dims for fast NDC calculation on-device
    float invWidth;          // 1.0f / width
    float invHeight;         // 1.0f / height

    // common combinations used by the kernel to avoid per-pixel divides
    float invWidthTimes2;    // 2.0f * invWidth
    float invHeightTimes2;   // 2.0f * invHeight

    // pixel center offset (0.5f)
    float halfPixel;

    // inverse of ray step (1.0f / dt) to replace divisions when computing steps
    float invRayStep;
};