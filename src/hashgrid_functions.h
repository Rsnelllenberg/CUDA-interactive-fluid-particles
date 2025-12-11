#pragma once

#include <cuda_runtime.h>
#include "simulation_params.h"

// Export simulator entry points implemented in particle_simulator.cu
extern "C" {

	void calcHash(unsigned int* gridParticleHash, unsigned int* gridParticleIndex, float4* pos, int numParticles);

	void reorderDataAndFindCellStart(unsigned int* cellStart,
		unsigned int* cellEnd,
		float4* sortedPos,
		float4* sortedVel,
		unsigned int* gridParticleHash,
		unsigned int* gridParticleIndex,
		float4* oldPos,
		float4* oldVel,
		unsigned int numParticles,
		unsigned int numCells);
}