#ifndef SIMULATION_PARAMS_H
#define SIMULATION_PARAMS_H

#include "vector_types.h"
typedef unsigned int uint;

// simulation parameters
struct SimParams
{
	float  rayStepSize;

    float  particleRadius;
	float  cellSize; // tries to get 2.0 * particleRadius, but rounded to power of two
    uint3  gridSize;

	float3 worldOrigin;
	float3 worldSize;

    uint numParticles;
    uint maxParticlesPerCell;

    float gravity; // We only consider gravity in the y-axis for now
    float bulk_modulus;

	// fluid parameters
    float restDensity;
    float viscosity;
    //float refractionIndex; 

};



#endif // SIMULATION_PARAMS_H