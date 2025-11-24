extern "C" {

    void launchVolumeFromPBO(void* devPtr, int width, int height, const float* invPVMatrix,
        const float* d_particles_xyz, int numParticles, float supportRadius,
        float3 bboxMin, float3 bboxMax);

}