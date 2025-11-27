#ifndef SIMULATION_PARAMS_H
#define SIMULATION_PARAMS_H

#include "vector_types.h"
typedef unsigned int uint;

// simulation parameters
struct SimParams
{
    float  particleRadius;
	float  cellSize; // usually 2.0 * particleRadius
    uint3  gridSize;

	float3 worldOrigin;
	float3 worldSize;

    uint numParticles;
    uint maxParticlesPerCell;

    float particleMass;
    float restDensity;
    float bulk_modulus;
    float viscosity;
    float gravity; // We only consider gravity in the y-axis for now

};



#endif // SIMULATION_PARAMS_H