#pragma once

#include "ParticleRenderer.h"
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <string>

#include <GL/glew.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <array>

#include <chrono>
#include <thread>

// Simple window + UI wrapper that owns a ParticleRenderer and the camera state.
// Uses ImGui for the parameter UI (GLFW + OpenGL3 back end).
class ParticleRenderWindow {
public:
    // numParticles argument removed: particle count is determined from the generated points.
    ParticleRenderWindow(int winW = 1280, int winH = 720, const char* title = "CUDA Particles (3D)");
    ~ParticleRenderWindow();

    // Initialize window, GL, ImGui and the renderer. Returns false on failure.
    bool init();

    void particleInitialization();

    // Run the main loop; returns the process exit code (0 by default).
    int run();

private:
    // internal helpers
    bool initGLFW();
    bool initGLEW();
    bool initImGui();
    void shutdownImGui();
    void updateCamera(float dt);
    void rebuildPV();

    // ImGui UI for parameters
    void drawUI();

    // Camera state (per-window)
    struct CameraState {
        float yaw = 0.0f;
        float pitch = 0.2f;
        float distance = 6.0f;
        glm::vec3 target = glm::vec3(0.0f);
        bool leftDown = false;
        double lastX = 0.0, lastY = 0.0;
    };

    // static callbacks bridge
    static void cursorPosCallback(GLFWwindow* w, double xpos, double ypos);
    static void mouseButtonCallback(GLFWwindow* w, int button, int action, int mods);
    static void scrollCallback(GLFWwindow* w, double xoff, double yoff);

    // helper to create a cube of particles (fills grid inside bounds)
    void createCube(const glm::vec3& bMin, const glm::vec3& bMax, int maxToAdd, int materialIndex, float spacing, std::vector<glm::vec3>& outPts, std::vector<std::vector<float>>& outMixtures);


private:
    int winW_;
    int winH_;
    std::string title_;

    GLFWwindow* window_{ nullptr };
    ParticleRenderer renderer_;

    CameraState cam_;

    // UI-controlled parameters (copy of renderer internals we expose)
	glm::vec3 ui_boxMin_{ -80.0f, -30.0f, -30.0f };
	glm::vec3 ui_boxMax_{ 80.0f,  30.0f,  30.0f };
    float ui_particleRadius_{ 0.5f };
    float ui_gravity_{ 1.0f };

	// Add ray step size UI value (exposed to renderer / volume renderer sampling)
    float ui_rayStepSize_{ 1.0f };

	// fluid parameters: per-fluid arrays (compatible with SimParams arrays)
    std::array<float, NUM_MATERIAL_TYPES> ui_particleDensity_{ { 5.0f, 5.0f, 5.0f, 5.0f } };
    std::array<float, NUM_MATERIAL_TYPES> ui_viscosity_{ { 0.5f, 0.5f, 0.5f, 0.5f } };
    std::array<float, NUM_MATERIAL_TYPES> ui_refractionIndex_{ { 1.333f, 1.333f, 1.333f, 1.333f } };

	// single bulk modulus (still a global parameter)
	float ui_bulkModulus_{ 80.0f };

	// ui_simSpeed_ scales the timestep passed to the simulator (1.0 = realtime).
// ui_maxFps_ when > 0 enforces a maximum framerate (frames per second).
	float ui_simSpeed_ = 0.3f;
	int   ui_maxFps_ = 0; // 0 = unlimited

    // ImGui context flags / glsl version
    const char* glsl_version_ = "#version 330";

    // local copy of SimParams exposed to UI; kept in sync with renderer via setSimParams()
    SimParams uiSimParams_{};

    // FPS display / smoothing (updated each frame in run())
    double ui_fps_{ 0.0 };           // smoothed FPS value
    double ui_frameTimeMs_{ 0.0 };   // smoothed frame time in ms
    double fpsSmoothing_{ 0.08 };    // smoothing factor (alpha) for EMA
};