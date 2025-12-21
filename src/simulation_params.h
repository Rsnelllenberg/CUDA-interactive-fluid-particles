#ifndef SIMULATION_PARAMS_H
#define SIMULATION_PARAMS_H

#include "vector_types.h"
typedef unsigned int uint;

uint const NUM_MATERIAL_TYPES = 4; // preferably keep it a multiple of 4 for better memory alignment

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

	// Unmixable fluid types:
    // index 0: water,
    // index 1: red dye
    // index 2: oil,
    // index 3: wood (WIP solid),
    // fluid parameters (per-fluid arrays)
    float particleDensity[NUM_MATERIAL_TYPES];
    float viscosity[NUM_MATERIAL_TYPES];
    float refractionIndex[NUM_MATERIAL_TYPES];

    // Phase miscibility
    bool miscible[NUM_MATERIAL_TYPES];

    // Mixture model constants
    float Cm;      // separation constant
    float Dm;      // diffusion constant

    // Stability helpers
    float maxDriftSpeed;
    float minVolumeFraction;


};



#endif // SIMULATION_PARAMS_H