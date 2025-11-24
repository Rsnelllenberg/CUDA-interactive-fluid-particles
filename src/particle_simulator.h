#pragma once

#include <cuda_runtime.h>
#include "simulation_params.h"

// Export simulator entry points implemented in particle_simulator.cu
extern "C" {

    // initialize CUDA device for this demo
    void cudaInit();

	void setSimParams(SimParams* params);

    // Modular simulator API (implemented in particle_simulator.cu)
    void integrateSystem(float* pos, float* vel, float deltaTime, unsigned int numParticles);

    void calcHash(unsigned int* gridParticleHash, unsigned int* gridParticleIndex, float* pos, int numParticles);

    void sortParticles(unsigned int* dGridParticleHash, unsigned int* dGridParticleIndex, unsigned int numParticles);

    void reorderDataAndFindCellStart(unsigned int* cellStart,
        unsigned int* cellEnd,
        float* sortedPos,
        float* sortedVel,
        unsigned int* gridParticleHash,
        unsigned int* gridParticleIndex,
        float* oldPos,
        float* oldVel,
        unsigned int numParticles,
        unsigned int numCells);

    // collide now accepts deltaTime so kernels can scale neighbor contributions by the timestep
    void collide(float* newVel,
        float* sortedPos,
        float* sortedVel,
        unsigned int* gridParticleIndex,
        unsigned int* cellStart,
        unsigned int* cellEnd,
        unsigned int numParticles,
        unsigned int numCells,
        float deltaTime);
}