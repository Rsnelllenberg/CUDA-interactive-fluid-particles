#include "ParticleRenderWindow.h"

int main() {
    const int numParticles = 10000000;
    ParticleRenderWindow win(numParticles, 1280, 720, "CUDA Particles (3D) - UI");
    if (!win.init()) {
        return -1;
    }
    return win.run();
}