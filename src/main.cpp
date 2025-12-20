#include "ParticleRenderWindow.h"

int main() {
    ParticleRenderWindow win(1280, 720, "CUDA Particles (3D) - UI");
    if (!win.init()) {
        return -1;
    }
    return win.run();
}