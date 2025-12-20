#pragma once

#include <cuda_runtime.h>
#include "simulation_params.h"

// Export simulator entry points implemented in particle_simulator.cu
extern "C" {

	void calcHash(unsigned int* gridParticleHash, unsigned int* gridParticleIndex, float* pos, int numParticles);

	void reorderDataAndFindCellStart(unsigned int* cellStart,
		unsigned int* cellEnd,
		float* sortedPos,
		float* sortedVel,
        float* sortedMixture,
		unsigned int* gridParticleHash,
		unsigned int* gridParticleIndex,
		float* oldPos,
		float* oldVel,
        float* oldMixture,
		unsigned int numParticles,
		unsigned int numCells);
}