#include "simulation_params.h"
#include "preCalculatedRayValues.h"

// Single device definition: exactly one translation unit must define this.
__constant__ SimParams cudaParams;
__constant__ PreCalculatedRayValues cudaPreCalculatedRayValues;