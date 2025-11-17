#include <cuda_runtime.h>
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <iostream>
#include "ParticleRenderer.h"

struct CameraState {
    float yaw = 0.0f;     // horizontal angle (radians)
    float pitch = 0.2f;   // vertical angle (radians)
    float distance = 6.0f;
    glm::vec3 target = glm::vec3(0.0f, 0.0f, 0.0f);

    bool leftDown = false;
    double lastX = 0.0, lastY = 0.0;
};

static void cursorPosCallback(GLFWwindow* w, double xpos, double ypos) {
    CameraState* cam = static_cast<CameraState*>(glfwGetWindowUserPointer(w));
    if (!cam) return;

    if (cam->leftDown) {
        const float sensitivity = 0.0045f;
        double dx = xpos - cam->lastX;
        double dy = ypos - cam->lastY;
        cam->yaw -= (float)(dx * sensitivity);
        cam->pitch -= (float)(dy * sensitivity);
        // clamp pitch to avoid gimballock
        const float maxPitch = glm::radians(89.0f);
        cam->pitch = glm::clamp(cam->pitch, -maxPitch, maxPitch);
    }
    cam->lastX = xpos;
    cam->lastY = ypos;
}

static void mouseButtonCallback(GLFWwindow* w, int button, int action, int mods) {
    CameraState* cam = static_cast<CameraState*>(glfwGetWindowUserPointer(w));
    if (!cam) return;

    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        if (action == GLFW_PRESS) {
            cam->leftDown = true;
            double x, y;
            glfwGetCursorPos(w, &x, &y);
            cam->lastX = x; cam->lastY = y;
        } else if (action == GLFW_RELEASE) {
            cam->leftDown = false;
        }
    }
}

static void scrollCallback(GLFWwindow* w, double /*xoff*/, double yoff) {
    CameraState* cam = static_cast<CameraState*>(glfwGetWindowUserPointer(w));
    if (!cam) return;
    // zoom (exponential for nice feel)
    float zoomFactor = 1.0f - (float)yoff * 0.12f;
    cam->distance = glm::clamp(cam->distance * zoomFactor, 0.5f, 50.0f);
}

int main() {
    if (!glfwInit()) {
        std::cerr << "Failed to init GLFW\n";
        return -1;
    }

    GLFWwindow* window = glfwCreateWindow(1280, 720, "CUDA Particles (3D) - Camera Control", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create window\n";
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1); // vsync

    if (glewInit() != GLEW_OK) {
        std::cerr << "Failed to init GLEW\n";
        return -1;
    }

    const int numParticles = 1024;

    ParticleRenderer renderer(numParticles);
    if (!renderer.init()) {
        std::cerr << "ParticleRenderer initialization failed\n";
        return -1;
    }

    // camera state stored per-window
    CameraState cam;
    glfwSetWindowUserPointer(window, &cam);

    // callbacks
    glfwSetCursorPosCallback(window, cursorPosCallback);
    glfwSetMouseButtonCallback(window, mouseButtonCallback);
    glfwSetScrollCallback(window, scrollCallback);

    // show cursor (you can hide with GLFW_CURSOR_DISABLED if you prefer)
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);

    // timing
    double lastTime = glfwGetTime();

    // Main loop
    while (!glfwWindowShouldClose(window)) {
        // poll events
        glfwPollEvents();

        // close on ESC
        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            glfwSetWindowShouldClose(window, GLFW_TRUE);
            break;
        }

        // frame delta
        double now = glfwGetTime();
        float dt = (float)glm::clamp(now - lastTime, 0.0, 0.1);
        lastTime = now;

        // keyboard: WASD to pan target, QE to move target up/down
        const float panSpeedBase = 2.0f;
        float panSpeed = panSpeedBase * dt * glm::max(1.0f, cam.distance * 0.25f);
        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) {
            cam.target += glm::vec3(0.0f, 0.0f, -1.0f) * panSpeed;
        }
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) {
            cam.target += glm::vec3(0.0f, 0.0f, 1.0f) * panSpeed;
        }
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
            cam.target += glm::vec3(-1.0f, 0.0f, 0.0f) * panSpeed;
        }
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
            cam.target += glm::vec3(1.0f, 0.0f, 0.0f) * panSpeed;
        }
        if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) {
            cam.target += glm::vec3(0.0f, -1.0f, 0.0f) * panSpeed;
        }
        if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) {
            cam.target += glm::vec3(0.0f, 1.0f, 0.0f) * panSpeed;
        }

        // framebuffer size & viewport
        int fbw = 0, fbh = 0;
        glfwGetFramebufferSize(window, &fbw, &fbh);
        if (fbw == 0 || fbh == 0) {
            glfwSwapBuffers(window);
            continue;
        }
        glViewport(0, 0, fbw, fbh);

        // build projection and view matrices
        float aspect = fbw / (float)fbh;
        glm::mat4 proj = glm::perspective(glm::radians(60.0f), aspect, 0.05f, 100.0f);

        // compute camera position from spherical coords
        float cy = cosf(cam.pitch);
        glm::vec3 camOffset = glm::vec3(sinf(cam.yaw) * cy, sinf(cam.pitch), cosf(cam.yaw) * cy) * cam.distance;
        glm::vec3 camPos = cam.target + camOffset;
        glm::mat4 view = glm::lookAt(camPos, cam.target, glm::vec3(0.0f, 1.0f, 0.0f));

        glm::mat4 pv = proj * view;
        renderer.setPV(pv);

        // Give renderer a chance to adjust point size if desired (kept internal)
        glClearColor(0.03f, 0.035f, 0.045f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        renderer.render();

        glfwSwapBuffers(window);
    }

    renderer.cleanup();

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}