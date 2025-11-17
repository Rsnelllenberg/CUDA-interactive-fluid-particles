cmake_minimum_required(VERSION 3.20)
project(CudaParticles LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Find OpenGL and GLM
find_package(OpenGL REQUIRED)
find_package(GLM REQUIRED)

# Find GLFW (for window/context)
find_package(glfw3 REQUIRED)
find_package(GLEW REQUIRED)

# Add executable (list shader files explicitly so they appear in the IDE/project)
add_executable(CudaParticles
    src/main.cpp
    src/particle_kernel.cu
    src/ParticleRenderer.cpp
    src/ParticleRenderer.h
    src/cuda_vec_utils.h

    # Shaders (listed explicitly for easy discoverability in IDEs)
    shaders/particle.vert
    shaders/particle.frag
)

target_link_libraries(CudaParticles
    OpenGL::GL
    glfw
    GLEW::GLEW
)

# Include directories
target_include_directories(CudaParticles PRIVATE
    ${GLM_INCLUDE_DIRS}
    include
)

# Copy the entire shaders/ directory to the target output directory after build.
# This keeps the runtime layout simple and the runtime code can load "shaders/<name>".
add_custom_command(TARGET CudaParticles POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:CudaParticles>/shaders
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/shaders
        $<TARGET_FILE_DIR:CudaParticles>/shaders
)

# Enable CUDA separable compilation
set_target_properties(CudaParticles PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)