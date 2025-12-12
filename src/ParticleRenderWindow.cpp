#include "ParticleRenderWindow.h"


ParticleRenderWindow::ParticleRenderWindow(int numParticles, int winW, int winH, const char* title)
    : numParticles_(numParticles),
      winW_(winW),
      winH_(winH),
      title_(title),
      renderer_(numParticles) {
}

ParticleRenderWindow::~ParticleRenderWindow() {
    // ensure renderer cleaned up if not already
    renderer_.cleanup();
    shutdownImGui();
    if (window_) {
        glfwDestroyWindow(window_);
        window_ = nullptr;
    }
    glfwTerminate();
}

bool ParticleRenderWindow::initGLFW() {
    if (!glfwInit()) {
        std::cerr << "Failed to init GLFW\n";
        return false;
    }

    // Request core profile; matches GLEW usage in project.
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    window_ = glfwCreateWindow(winW_, winH_, title_.c_str(), nullptr, nullptr);
    if (!window_) {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return false;
    }

    // set camera pointer as user data for callbacks
    glfwSetWindowUserPointer(window_, &cam_);

    // set callbacks
    glfwSetCursorPosCallback(window_, cursorPosCallback);
    glfwSetMouseButtonCallback(window_, mouseButtonCallback);
    glfwSetScrollCallback(window_, scrollCallback);

    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1); // vsync
    return true;
}

bool ParticleRenderWindow::initGLEW() {
    if (glewInit() != GLEW_OK) {
        std::cerr << "Failed to init GLEW\n";
        return false;
    }
    return true;
}

bool ParticleRenderWindow::initImGui() {
    // Create ImGui context
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    (void)io;

    // Setup style
    ImGui::StyleColorsDark();

    // Setup Platform/Renderer backends
    if (!ImGui_ImplGlfw_InitForOpenGL(window_, true)) {
        std::cerr << "ImGui_ImplGlfw_InitForOpenGL failed\n";
        return false;
    }
    if (!ImGui_ImplOpenGL3_Init(glsl_version_)) {
        std::cerr << "ImGui_ImplOpenGL3_Init failed\n";
        return false;
    }
    return true;
}

void ParticleRenderWindow::shutdownImGui() {
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

bool ParticleRenderWindow::init() {
    if (!initGLFW()) return false;
    if (!initGLEW()) return false;

    if (!renderer_.init()) {
        std::cerr << "ParticleRenderer initialization failed\n";
        return false;
    }

    if (!initImGui()) {
        std::cerr << "ImGui initialization failed\n";
        return false;
    }

    particleInitialization();


    // Build initial SimParams from UI values and send to renderer.
    uiSimParams_.worldOrigin.x = ui_boxMin_.x;
    uiSimParams_.worldOrigin.y = ui_boxMin_.y;
    uiSimParams_.worldOrigin.z = ui_boxMin_.z;

	uiSimParams_.worldSize.x = ui_boxMax_.x - ui_boxMin_.x;
	uiSimParams_.worldSize.y = ui_boxMax_.y - ui_boxMin_.y;
	uiSimParams_.worldSize.z = ui_boxMax_.z - ui_boxMin_.z;

    uiSimParams_.particleRadius = ui_particleRadius_;
    uiSimParams_.gravity = ui_gravity_;
	// copy per-fluid UI arrays into uiSimParams_ arrays
    for (unsigned int i = 0; i < MAX_FLUID_TYPES; ++i) {
        uiSimParams_.particleDensity[i] = ui_particleDensity_[i];
        uiSimParams_.viscosity[i] = ui_viscosity_[i];
        uiSimParams_.refractionIndex[i] = ui_refractionIndex_[i];
    }
	uiSimParams_.bulk_modulus = ui_bulkModulus_;

    // push initial ray step size into SimParams and renderer
    uiSimParams_.rayStepSize = ui_rayStepSize_;
    renderer_.setRayStepSize(ui_rayStepSize_);

	// push initial fluid params into renderer (renderer currently exposes single-fluid setters;
	renderer_.setRestDenstity(ui_particleDensity_.data(), MAX_FLUID_TYPES);
	renderer_.setViscosity(ui_viscosity_.data(), MAX_FLUID_TYPES);
    renderer_.setRefractionIndex(ui_refractionIndex_.data(), MAX_FLUID_TYPES);

	// push other initial params into renderer
	renderer_.setSimulationBox(ui_boxMin_, ui_boxMax_);
	renderer_.setParticleRadius(ui_particleRadius_);
	renderer_.setGravity(ui_gravity_);
    renderer_.setBulkModulus(ui_bulkModulus_);

    return true;
}

void ParticleRenderWindow::particleInitialization()
{
    // --- populate a small default particle set for immediate visual feedback ---
    if (numParticles_ > 0) {
        std::vector<glm::vec3> pts;
        pts.reserve(numParticles_);

        // Use UI box bounds and particle radius to place initial particles inside the simulation box
        // leaving a margin equal to particle radius so particles do not start outside the box.
        glm::vec3 innerMin = ui_boxMin_ + glm::vec3(ui_particleRadius_);
        glm::vec3 innerMax = ui_boxMax_ - glm::vec3(ui_particleRadius_);
        glm::vec3 innerSize = innerMax - innerMin;

        // If the user provided an inverted or too-small box, fall back to a small centered cluster.
        bool validBox = (innerSize.x > 0.0f && innerSize.y > 0.0f && innerSize.z > 0.0f);

        if (!validBox) {
            // fallback: place a small packed cube around box center
            glm::vec3 center = (ui_boxMin_ + ui_boxMax_) * 0.5f;
            int dim = static_cast<int>(std::ceil(std::cbrt((double)numParticles_)));
            float extent = glm::max(0.5f, ui_particleRadius_ * 2.5f);
            float spacing = (dim > 1) ? (2.0f * extent / (dim - 1)) : 0.0f;
            for (int z = 0; z < dim && (int)pts.size() < numParticles_; ++z) {
                for (int y = 0; y < dim && (int)pts.size() < numParticles_; ++y) {
                    for (int x = 0; x < dim && (int)pts.size() < numParticles_; ++x) {
                        float px = center.x - extent + x * spacing;
                        float py = center.y - extent + y * spacing;
                        float pz = center.z - extent + z * spacing;
                        pts.emplace_back(px, py, pz);
                    }
                }
            }
        }
        else {
            // spacing base is at least twice the particle radius to avoid initial overlap
            float baseSpacing = ui_particleRadius_ * 1.3f;
            if (baseSpacing <= 1e-5f) baseSpacing = 1e-5f;

            // compute number of samples along each axis (at least 1)
            int nx = std::max(1, (int)std::floor(innerSize.x / baseSpacing) + 1);
            int ny = std::max(1, (int)std::floor(innerSize.y / baseSpacing) + 1);
            int nz = std::max(1, (int)std::floor(innerSize.z / baseSpacing) + 1);

            // compute actual spacing to evenly fill available inner size
            float stepX = (nx > 1) ? (innerSize.x / (nx - 1)) : 0.0f;
            float stepY = (ny > 1) ? (innerSize.y / (ny - 1)) : 0.0f;
            float stepZ = (nz > 1) ? (innerSize.z / (nz - 1)) : 0.0f;

            for (int z = 0; z < nz && (int)pts.size() < numParticles_; ++z) {
                for (int y = 0; y < ny && (int)pts.size() < numParticles_; ++y) {
                    for (int x = 0; x < nx && (int)pts.size() < numParticles_; ++x) {
                        float px = innerMin.x + x * stepX;
                        float py = innerMin.y + y * stepY;
                        float pz = innerMin.z + z * stepZ;
                        pts.emplace_back(px, py, pz);
                    }
                }
            }
        }

        renderer_.uploadParticles(pts);
    }
}

void ParticleRenderWindow::cursorPosCallback(GLFWwindow* w, double xpos, double ypos) {
    CameraState* cam = static_cast<CameraState*>(glfwGetWindowUserPointer(w));
    if (!cam) return;
    if (cam->leftDown) {
        const float sensitivity = 0.0045f;
        double dx = xpos - cam->lastX;
        double dy = ypos - cam->lastY;
        cam->yaw -= (float)(dx * sensitivity);
        cam->pitch -= (float)(dy * sensitivity);
        const float maxPitch = glm::radians(89.0f);
        cam->pitch = glm::clamp(cam->pitch, -maxPitch, maxPitch);
    }
    cam->lastX = xpos;
    cam->lastY = ypos;
}

void ParticleRenderWindow::mouseButtonCallback(GLFWwindow* w, int button, int action, int mods) {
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

void ParticleRenderWindow::scrollCallback(GLFWwindow* w, double /*xoff*/, double yoff) {
    CameraState* cam = static_cast<CameraState*>(glfwGetWindowUserPointer(w));
    if (!cam) return;
    float zoomFactor = 1.0f - (float)yoff * 0.12f;
    cam->distance = glm::clamp(cam->distance * zoomFactor, 0.5f, 50.0f);
}

void ParticleRenderWindow::drawUI() {
    ImGui::Begin("Scene Parameters");

    // show FPS at the top of the window
    ImGui::Text("FPS: %.1f (%.2f ms)", ui_fps_, ui_frameTimeMs_);

    ImGui::PushItemWidth(120);

    ImGui::Text("Box bounds");
    // Drag handles for box bounds; update renderer when changed
    bool minChanged = ImGui::DragFloat3("Min", &ui_boxMin_.x, 0.01f, -1000.0f, 1000.0f, "%.3f");
    bool maxChanged = ImGui::DragFloat3("Max", &ui_boxMax_.x, 0.01f, -1000.0f, 1000.0f, "%.3f");
    if (minChanged || maxChanged) {
        // keep box sane if user accidentally inverts it (optional)
        // but we simply pass values through; renderer should handle ordering if needed.
        renderer_.setSimulationBox(ui_boxMin_, ui_boxMax_);
    }

    ImGui::Separator();
    ImGui::Text("SPH / Simulation");
    // Drag handles for support radius; update renderer when changed
    if (ImGui::InputFloat("Support radius", &ui_particleRadius_, 0.01f, 0.1f, "%.4f")) {
        if (ui_particleRadius_ < 1e-5f) ui_particleRadius_ = 1e-5f;
        renderer_.setParticleRadius(ui_particleRadius_);
    }
    if (ImGui::InputFloat("Gravity", &ui_gravity_, 0.1f, 1.0f, "%.3f")) {
        renderer_.setGravity(ui_gravity_);
    }

    // Ray step size control (volume renderer sampling)
    if (ImGui::DragFloat("Ray step size", &ui_rayStepSize_, 0.01f, 0.001f, 10.0f, "%.4f")) {
        if (ui_rayStepSize_ < 1e-6f) ui_rayStepSize_ = 1e-6f;
        renderer_.setRayStepSize(ui_rayStepSize_);
    }

    // Fluid parameters (exposed to UI) - now per-fluid
    ImGui::Separator();
    ImGui::Text("Fluid parameters");

    // human-friendly names for types (matches comment in SimParams)
    const char* fluidNames[MAX_FLUID_TYPES] = { "Water", "Red dye", "Oil", "Wood" };

    bool densityChanged = false;
    bool viscosityChanged = false;
	bool refrIndexChanged = false;

    for (int i = 0; i < (int)MAX_FLUID_TYPES; ++i) {
        ImGui::PushID(i);
        // Rest density per fluid
        char labelDensity[64];
        snprintf(labelDensity, sizeof(labelDensity), "Rest density (%s)", fluidNames[i]);
        if (ImGui::DragFloat(labelDensity, &ui_particleDensity_[i], 0.1f, 0.01f, 1e5f, "%.3f")) {
            if (ui_particleDensity_[i] < 0.01f) ui_particleDensity_[i] = 0.01f;
            uiSimParams_.particleDensity[i] = ui_particleDensity_[i];
            densityChanged = true;
        }

        // Viscosity per fluid
        char labelVisc[64];
        snprintf(labelVisc, sizeof(labelVisc), "Viscosity (%s)", fluidNames[i]);
        if (ImGui::DragFloat(labelVisc, &ui_viscosity_[i], 0.01f, 0.0f, 10.0f, "%.3f")) {
            if (ui_viscosity_[i] < 0.0f) ui_viscosity_[i] = 0.0f;
            uiSimParams_.viscosity[i] = ui_viscosity_[i];
            viscosityChanged = true;
        }

        // Refraction index per fluid (informational for now)
        char labelRefr[64];
        snprintf(labelRefr, sizeof(labelRefr), "Refraction (%s)", fluidNames[i]);
        if (ImGui::InputFloat(labelRefr, &ui_refractionIndex_[i], 0.0f, 0.0f, "%.4f")) {
            if (ui_refractionIndex_[i] < 0.0f) ui_refractionIndex_[i] = 0.0f;
            uiSimParams_.refractionIndex[i] = ui_refractionIndex_[i];
        }

        ImGui::Separator();
        ImGui::PopID();
    }

    // After the loop, if any per-fluid arrays changed, push the entire arrays to the renderer
    if (densityChanged) {
        renderer_.setRestDenstity(ui_particleDensity_.data(), MAX_FLUID_TYPES);
    }
    if (viscosityChanged) {
        renderer_.setViscosity(ui_viscosity_.data(), MAX_FLUID_TYPES);
    }
    if (refrIndexChanged) {
        renderer_.setRefractionIndex(ui_refractionIndex_.data(), MAX_FLUID_TYPES);
	}

    // Bulk modulus remains a single scalar
    if (ImGui::DragFloat("Bulk Modulus", &ui_bulkModulus_, 1.0f, 0.0f, 1e4f, "%.3f")) {
        uiSimParams_.bulk_modulus = ui_bulkModulus_;
        renderer_.setBulkModulus(ui_bulkModulus_);
    }

    // Simulation speed and max FPS controls
    ImGui::Separator();
    ImGui::Text("Simulation Control");
    // sim speed: multiplier on dt passed to simulator
    if (ImGui::DragFloat("Sim speed", &ui_simSpeed_, 0.01f, 0.0f, 10.0f, "%.3f")) {
        if (ui_simSpeed_ < 0.0f) ui_simSpeed_ = 0.0f;
    }
    // max FPS: 0 = unlimited
    ImGui::SameLine();
    ImGui::TextDisabled("(0 = unlimited)");
    ImGui::DragInt("Max FPS", &ui_maxFps_, 1, 0, 240);

    ImGui::Separator();
    ImGui::Text("Camera");
    ImGui::Text("Yaw: %.2f  Pitch: %.2f  Dist: %.2f", cam_.yaw, cam_.pitch, cam_.distance);
    ImGui::Text("Target: (%.2f, %.2f, %.2f)", cam_.target.x, cam_.target.y, cam_.target.z);

    ImGui::PopItemWidth();
    ImGui::End();
}

void ParticleRenderWindow::rebuildPV() {
    int fbw = 0, fbh = 0;
    glfwGetFramebufferSize(window_, &fbw, &fbh);
    if (fbw == 0 || fbh == 0) return;
    glViewport(0, 0, fbw, fbh);

    float aspect = fbw / (float)fbh;
    glm::mat4 proj = glm::perspective(glm::radians(60.0f), aspect, 0.05f, 100.0f);
    float cy = cosf(cam_.pitch);
    glm::vec3 camOffset = glm::vec3(sinf(cam_.yaw) * cy, sinf(cam_.pitch), cosf(cam_.yaw) * cy) * cam_.distance;
    glm::vec3 camPos = cam_.target + camOffset;
    glm::mat4 view = glm::lookAt(camPos, cam_.target, glm::vec3(0.0f, 1.0f, 0.0f));
    glm::mat4 pv = proj * view;
    renderer_.setPV(pv);
}

void ParticleRenderWindow::updateCamera(float dt) {
    // Keyboard pan (WASD Q/E) - now relative to the camera orientation (uses camera forward/right vectors).
    const float panSpeedBase = 2.0f;
    float panSpeed = panSpeedBase * dt * glm::max(1.0f, cam_.distance * 0.25f);

    // Recompute camera position & basis (same math as rebuildPV) to derive forward/right vectors.
    float cy = cosf(cam_.pitch);
    glm::vec3 camOffset = glm::vec3(sinf(cam_.yaw) * cy, sinf(cam_.pitch), cosf(cam_.yaw) * cy) * cam_.distance;
    glm::vec3 camPos = cam_.target + camOffset;

    // forward: direction from camera to target (includes pitch)
    glm::vec3 forward = glm::normalize(cam_.target - camPos);
    // right: perpendicular to forward and world up
    const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
    glm::vec3 right = glm::normalize(glm::cross(forward, worldUp));
    if (!std::isfinite(right.x) || !std::isfinite(right.y) || !std::isfinite(right.z)) {
        // fallback to yaw-only basis if cross produced NaNs (e.g., degenerate forward)
        right = glm::normalize(glm::vec3(cosf(cam_.yaw), 0.0f, -sinf(cam_.yaw)));
    }

    if (glfwGetKey(window_, GLFW_KEY_W) == GLFW_PRESS) cam_.target += forward * panSpeed;
    if (glfwGetKey(window_, GLFW_KEY_S) == GLFW_PRESS) cam_.target -= forward * panSpeed;
    if (glfwGetKey(window_, GLFW_KEY_A) == GLFW_PRESS) cam_.target -= right * panSpeed;
    if (glfwGetKey(window_, GLFW_KEY_D) == GLFW_PRESS) cam_.target += right * panSpeed;
    // Q/E remain world vertical movement
    if (glfwGetKey(window_, GLFW_KEY_Q) == GLFW_PRESS) cam_.target += glm::vec3(0.0f, -1.0f, 0.0f) * panSpeed;
    if (glfwGetKey(window_, GLFW_KEY_E) == GLFW_PRESS) cam_.target += glm::vec3(0.0f, 1.0f, 0.0f) * panSpeed;
}

int ParticleRenderWindow::run() {
    if (!window_) {
        std::cerr << "Window not initialized\n";
        return -1;
    }

    double lastTime = glfwGetTime();
    while (!glfwWindowShouldClose(window_)) {
        // Frame start timestamp
        double frameStart = glfwGetTime();

        glfwPollEvents();

        // exit on ESC
        if (glfwGetKey(window_, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            glfwSetWindowShouldClose(window_, GLFW_TRUE);
            break;
        }

        float dt = (float)glm::clamp(frameStart - lastTime, 0.0, 0.1);
        lastTime = frameStart;

        updateCamera(dt);
        rebuildPV();

        // start the ImGui frame
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        drawUI();

        ImGui::Render();

        // clear
        glClearColor(0.03f, 0.035f, 0.045f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        // render scene via renderer (advance sim by dt * simSpeed first)
        float simDt = dt * ui_simSpeed_;
        renderer_.render(simDt);

        // render ImGui on top
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window_);

        // Compute time and enforce max FPS if requested (ui_maxFps_ > 0).
        // We measure the full frame duration including any sleep we do to cap FPS.
        double frameEndBeforeSleep = glfwGetTime();
        double frameDurationBeforeSleep = frameEndBeforeSleep - frameStart;
        if (ui_maxFps_ > 0) {
            double targetFrame = 1.0 / (double)ui_maxFps_;
            if (frameDurationBeforeSleep < targetFrame) {
                double sleepSecs = targetFrame - frameDurationBeforeSleep;
                std::this_thread::sleep_for(std::chrono::duration<double>(sleepSecs));
            }
        }

        // final measured frame duration (includes sleep)
        double frameEnd = glfwGetTime();
        double frameDuration = frameEnd - frameStart;

        // update smoothed FPS and ms (exponential moving average)
        double instFps = (frameDuration > 0.0) ? (1.0 / frameDuration) : 0.0;
        double alpha = fpsSmoothing_;
        ui_fps_ = ui_fps_ * (1.0 - alpha) + instFps * alpha;
        ui_frameTimeMs_ = ui_frameTimeMs_ * (1.0 - alpha) + (frameDuration * 1000.0) * alpha;
    }

    return 0;
}