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

find_package(CUDAToolkit REQUIRED)

find_package(Stb REQUIRED)

# I could not get it to work with vcpkg and find_package, so using FetchContent here.
# Fetch ImGui (core + backends)
include(FetchContent)
FetchContent_Declare(
  imgui
  GIT_REPOSITORY https://github.com/ocornut/imgui.git
  GIT_TAG v1.89.8
)
FetchContent_MakeAvailable(imgui)

# Create imgui static target (core + GLFW + OpenGL3 backends)
add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(imgui PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)

# Define which OpenGL loader ImGui backend should expect (we use GLEW)
target_compile_definitions(imgui PRIVATE IMGUI_IMPL_OPENGL_LOADER_GLEW)

# Link imgui against required libs
target_link_libraries(imgui PUBLIC
    OpenGL::GL
    GLEW::GLEW
    glfw
)

# Add executable (list shader files explicitly so they appear in the IDE/project)
add_executable(CudaParticles
    src/main.cpp
    src/fluid_renderer_kernel.h
    src/ParticleRenderer.cpp
    src/ParticleRenderer.h
    src/particle_simulator.h
    src/simulation_params.h
    src/preCalculatedRayValues.h
    src/hashgrid_functions.h
   


    # ParticleRenderWindow (UI + window wrapper)
    src/ParticleRenderWindow.cpp
    src/ParticleRenderWindow.h


    # Shaders (listed explicitly for easy discoverability in IDEs)
    shaders/particle.vert
    shaders/particle.frag

    # Fully copied NVIDIA CUDA helper headers (for simplicity)
    src/NVIDIA_classes/helper_cuda.h
    src/NVIDIA_classes/helper_math.h
    src/NVIDIA_classes/helper_timer.h
    src/NVIDIA_classes/helper_string.h
    src/NVIDIA_classes/exception.h

    src/fluid_renderer_kernel.cu
    src/particle_simulator.cu
    src/hashgrid_functions.cu
    src/cuda_params.cu

    src/helper_functions.cuh

)

target_link_libraries(CudaParticles
    OpenGL::GL
    glfw
    GLEW::GLEW
    imgui
)

# Include directories
target_include_directories(CudaParticles PRIVATE
    ${GLM_INCLUDE_DIRS}
    ${OPENGL_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${Stb_INCLUDE_DIR}
    include
)

# Copy the entire shaders/ directory to the target output directory after build.
# This keeps the runtime layout simple and the runtime code can load "shaders/<name>".
add_custom_command(TARGET CudaParticles POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:CudaParticles>/shaders
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/shaders
        $<TARGET_FILE_DIR:CudaParticles>/shaders
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:CudaParticles>/resources
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/resources
        $<TARGET_FILE_DIR:CudaParticles>/resources
)

# Enable CUDA separable compilation
set_target_properties(CudaParticles PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
