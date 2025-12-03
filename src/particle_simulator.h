#pragma once

#include <cuda_runtime.h>
#include "simulation_params.h"

// Export simulator entry points implemented in particle_simulator.cu
extern "C" {

	// initialize CUDA device for this demo
	void cudaInit();

	void resolveBounderyCollisions(float deltaTime, float3& pos, float3& vel);

	void setSimParams(SimParams* params);

	void sortParticles(unsigned int* dGridParticleHash, unsigned int* dGridParticleIndex, unsigned int numParticles);

	// collide now accepts deltaTime so kernels can scale neighbor contributions by the timestep
	void simulateSPH(float* vel_buffer,
		float* pos_buffer,
		float* sortedPos,
		float* sortedVel,
		uint* gridParticleHash,
		uint* gridParticleIndex,
		uint* cellStart,
		uint* cellEnd,
		uint   numParticles,
		uint   numCells,
		float  deltaTime);
}