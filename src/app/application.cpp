#include "app/application.hpp"
#include "ai/bot_controller.hpp"
#include "core/constants.hpp"
#include "core/cosmetics.hpp"
#include "game/match_manager.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

namespace rl {

namespace {
constexpr const char* kSettingsFile = "settings.cfg";
constexpr int kMaxFrameSteps = 8;
} // namespace

Application::Application() = default;

Application::~Application() {
    Shutdown();
}

std::string Application::SerializeSettings(const UserSettings& s) {
    std::ostringstream oss;
    oss << "resolution_scale=" << s.resolution_scale << "\n"
        << "vsync=" << (s.vsync ? 1 : 0) << "\n"
        << "master_volume=" << s.master_volume << "\n"
        << "last_mode=" << static_cast<int>(s.last_mode) << "\n"
        << "last_team_size=" << static_cast<int>(s.last_team_size) << "\n"
        << "last_difficulty=" << static_cast<int>(s.last_difficulty) << "\n"
        << "arena_theme=" << static_cast<int>(s.arena_theme) << "\n"
        << "loadout_body=" << static_cast<int>(s.loadout.body) << "\n"
        << "loadout_blue_primary=" << static_cast<int>(s.loadout.blue_primary_idx) << "\n"
        << "loadout_orange_primary=" << static_cast<int>(s.loadout.orange_primary_idx) << "\n"
        << "loadout_accent=" << static_cast<int>(s.loadout.accent_idx) << "\n"
        << "loadout_finish=" << static_cast<int>(s.loadout.finish) << "\n"
        << "loadout_wheels=" << static_cast<int>(s.loadout.wheels) << "\n"
        << "loadout_boost=" << static_cast<int>(s.loadout.boost) << "\n"
        << "loadout_trail=" << static_cast<int>(s.loadout.trail) << "\n"
        << "loadout_topper=" << static_cast<int>(s.loadout.topper) << "\n"
        << "loadout_goal_explosion=" << static_cast<int>(s.loadout.goal_explosion) << "\n"
        << "loadout_decal_index=" << static_cast<int>(s.loadout.decal_index) << "\n"
        << "loadout_custom_decal=" << s.loadout.custom_decal_name.data() << "\n"
        << "freeplay_boost_mode=" << static_cast<int>(s.freeplay.boost_mode) << "\n"
        << "freeplay_recharge_delay=" << s.freeplay.boost_recharge_delay << "\n"
        << "freeplay_game_speed=" << s.freeplay.game_speed << "\n"
        << "freeplay_disable_goal_reset=" << (s.freeplay.disable_goal_reset ? 1 : 0) << "\n"
        << "freeplay_show_controls_hud=" << (s.freeplay.show_controls_hud ? 1 : 0) << "\n"
        << "freeplay_player_team=" << static_cast<int>(s.freeplay.player_team) << "\n"
        << "cam_fov=" << s.camera.fov_deg << "\n"
        << "cam_distance=" << s.camera.distance << "\n"
        << "cam_height=" << s.camera.height << "\n"
        << "cam_angle=" << s.camera.angle_deg << "\n"
        << "cam_stiffness=" << s.camera.stiffness << "\n"
        << "local_players=" << static_cast<int>(s.local_players) << "\n"
        << "split_layout=" << static_cast<int>(s.split_layout) << "\n"
        << "local_team_split=" << static_cast<int>(s.local_team_split) << "\n"
        << "spectator_mode=" << (s.spectator_mode ? 1 : 0) << "\n"
        << "spectator_orange_difficulty=" << static_cast<int>(s.spectator_orange_difficulty) << "\n";
    for (size_t i = 0; i < InputManager::NUM_BINDABLE_ACTIONS; ++i) {
        const ControlBind* b = InputManager::GetBindSlot(s.bindings, i);
        oss << "bind_" << i << "_sc=" << (b ? b->scancode : 0) << "\n"
            << "bind_" << i << "_mb=" << (b ? b->mouse_button : 0) << "\n";
    }
    return oss.str();
}

bool Application::DeserializeSettings(const std::string& text, UserSettings& out) {
    std::istringstream iss(text);
    std::string line;
    bool parsed_any = false;
    while (std::getline(iss, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        std::string key = line.substr(0, eq);
        std::string val = line.substr(eq + 1);
        try {
            if (key == "resolution_scale") {
                float r = std::stof(val);
                if (std::isfinite(r)) {
                    if (r < 0.62f) out.resolution_scale = 0.50f;
                    else if (r < 0.88f) out.resolution_scale = 0.75f;
                    else out.resolution_scale = 1.00f;
                    parsed_any = true;
                }
            } else if (key == "vsync") {
                out.vsync = (std::stoi(val) != 0);
                parsed_any = true;
            } else if (key == "master_volume") {
                float v = std::stof(val);
                if (std::isfinite(v)) {
                    out.master_volume = std::clamp(v, 0.0f, 1.0f);
                    parsed_any = true;
                }
            } else if (key == "last_mode") {
                int m = std::clamp(std::stoi(val), 0, 3);
                out.last_mode = static_cast<GameMode>(m);
                parsed_any = true;
            } else if (key == "last_team_size") {
                int ts = std::clamp(std::stoi(val), 1, 3);
                out.last_team_size = static_cast<uint8_t>(ts);
                parsed_any = true;
            } else if (key == "last_difficulty") {
                int d = std::clamp(std::stoi(val), 0, static_cast<int>(BotDifficulty::Neural));
                out.last_difficulty = static_cast<BotDifficulty>(d);
                parsed_any = true;
            } else if (key == "arena_theme") {
                int v = std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_ARENA_THEMES) - 1);
                out.arena_theme = static_cast<ArenaTheme>(v);
                parsed_any = true;
            } else if (key == "loadout_body") {
                int v = std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_CAR_BODIES) - 1);
                out.loadout.body = static_cast<CarBodyId>(v);
                parsed_any = true;
            } else if (key == "loadout_blue_primary") {
                out.loadout.blue_primary_idx = static_cast<uint8_t>(
                    std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_BLUE_COLORS) - 1));
                parsed_any = true;
            } else if (key == "loadout_orange_primary") {
                out.loadout.orange_primary_idx = static_cast<uint8_t>(
                    std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_ORANGE_COLORS) - 1));
                parsed_any = true;
            } else if (key == "loadout_accent") {
                out.loadout.accent_idx = static_cast<uint8_t>(
                    std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_ACCENT_COLORS) - 1));
                parsed_any = true;
            } else if (key == "loadout_finish") {
                int v = std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_PAINT_FINISHES) - 1);
                out.loadout.finish = static_cast<PaintFinish>(v);
                parsed_any = true;
            } else if (key == "loadout_wheels") {
                int v = std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_WHEEL_STYLES) - 1);
                out.loadout.wheels = static_cast<WheelStyle>(v);
                parsed_any = true;
            } else if (key == "loadout_boost") {
                int v = std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_BOOST_STYLES) - 1);
                out.loadout.boost = static_cast<BoostStyle>(v);
                parsed_any = true;
            } else if (key == "loadout_trail") {
                int v = std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_TRAIL_STYLES) - 1);
                out.loadout.trail = static_cast<TrailStyle>(v);
                parsed_any = true;
            } else if (key == "loadout_topper") {
                int v = std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_TOPPER_STYLES) - 1);
                out.loadout.topper = static_cast<TopperStyle>(v);
                parsed_any = true;
            } else if (key == "loadout_goal_explosion") {
                int v = std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_GOAL_EXPLOSIONS) - 1);
                out.loadout.goal_explosion = static_cast<GoalExplosionStyle>(v);
                parsed_any = true;
            } else if (key == "loadout_decal_index") {
                out.loadout.decal_index = static_cast<int16_t>(std::max(0, std::stoi(val)));
                parsed_any = true;
            } else if (key == "loadout_custom_decal") {
                out.loadout.custom_decal_name.fill('\0');
                const size_t n = std::min(out.loadout.custom_decal_name.size() - 1, val.size());
                std::memcpy(out.loadout.custom_decal_name.data(), val.data(), n);
                parsed_any = true;
            } else if (key == "freeplay_boost_mode") {
                int v = std::clamp(std::stoi(val), 0, 2);
                out.freeplay.boost_mode = static_cast<TrainingBoostMode>(v);
                parsed_any = true;
            } else if (key == "freeplay_recharge_delay") {
                float v = std::stof(val);
                if (std::isfinite(v)) {
                    out.freeplay.boost_recharge_delay = std::clamp(v, 0.5f, 3.0f);
                    parsed_any = true;
                }
            } else if (key == "freeplay_game_speed") {
                float v = std::stof(val);
                if (std::isfinite(v)) {
                    out.freeplay.game_speed = std::clamp(v, 0.5f, 1.0f);
                    parsed_any = true;
                }
            } else if (key == "freeplay_disable_goal_reset") {
                out.freeplay.disable_goal_reset = (std::stoi(val) != 0);
                parsed_any = true;
            } else if (key == "freeplay_show_controls_hud") {
                out.freeplay.show_controls_hud = (std::stoi(val) != 0);
                parsed_any = true;
            } else if (key == "freeplay_player_team") {
                out.freeplay.player_team = (std::stoi(val) != 0) ? Team::Orange : Team::Blue;
                parsed_any = true;
            } else if (key == "cam_fov") {
                float v = std::stof(val);
                if (std::isfinite(v)) {
                    out.camera.fov_deg = std::clamp(v, 60.0f, 120.0f);
                    parsed_any = true;
                }
            } else if (key == "cam_distance") {
                float v = std::stof(val);
                if (std::isfinite(v)) {
                    out.camera.distance = std::clamp(v, 100.0f, 400.0f);
                    parsed_any = true;
                }
            } else if (key == "cam_height") {
                float v = std::stof(val);
                if (std::isfinite(v)) {
                    out.camera.height = std::clamp(v, 40.0f, 200.0f);
                    parsed_any = true;
                }
            } else if (key == "cam_angle") {
                float v = std::stof(val);
                if (std::isfinite(v)) {
                    out.camera.angle_deg = std::clamp(v, -15.0f, 0.0f);
                    parsed_any = true;
                }
            } else if (key == "cam_stiffness") {
                float v = std::stof(val);
                if (std::isfinite(v)) {
                    out.camera.stiffness = std::clamp(v, 0.0f, 1.0f);
                    parsed_any = true;
                }
            } else if (key == "local_players") {
                int np = std::clamp(std::stoi(val), 1, cfg::MAX_LOCAL_PLAYERS);
                out.local_players = static_cast<uint8_t>(np);
                parsed_any = true;
            } else if (key == "split_layout") {
                int sl = std::clamp(std::stoi(val), 0, 1);
                out.split_layout = static_cast<SplitScreenLayout>(sl);
                parsed_any = true;
            } else if (key == "local_team_split") {
                int ts = std::clamp(std::stoi(val), 0, 1);
                out.local_team_split = static_cast<LocalTeamSplit>(ts);
                parsed_any = true;
            } else if (key == "spectator_mode") {
                out.spectator_mode = (std::stoi(val) != 0);
                parsed_any = true;
            } else if (key == "spectator_orange_difficulty") {
                int d = std::clamp(std::stoi(val), 0, static_cast<int>(BotDifficulty::Neural));
                out.spectator_orange_difficulty = static_cast<BotDifficulty>(d);
                parsed_any = true;
            } else if (key.rfind("bind_", 0) == 0) {
                auto pos = key.find('_', 5);
                if (pos != std::string::npos) {
                    size_t idx = static_cast<size_t>(std::stoul(key.substr(5, pos - 5)));
                    std::string suffix = key.substr(pos + 1);
                    if (ControlBind* slot = InputManager::GetBindSlot(out.bindings, idx)) {
                        int v = std::stoi(val);
                        if (suffix == "sc") slot->scancode = v;
                        else if (suffix == "mb") slot->mouse_button = v;
                        parsed_any = true;
                    }
                }
            }
        } catch (...) {
            // Ignore malformed individual entry and continue
        }
    }
    return parsed_any;
}

bool Application::SaveSettingsToFile(const std::string& path, const UserSettings& s) {
    if (path.empty()) {
        return false;
    }
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    ofs << SerializeSettings(s);
    ofs.flush();
    return ofs.good();
}

bool Application::LoadSettingsFromFile(const std::string& path, UserSettings& out) {
    if (path.empty()) {
        return false;
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return DeserializeSettings(oss.str(), out);
}

void Application::SetSettingsPath(std::string path) {
    settings_path_ = path.empty() ? std::string(kSettingsFile) : std::move(path);
}

bool Application::ShouldLockMouseCursor(bool window_focused,
                                        bool menu_open,
                                        MatchPhase phase) noexcept {
    if (!window_focused || menu_open) {
        return false;
    }
    switch (phase) {
    case MatchPhase::KickoffCountdown:
    case MatchPhase::ActivePlay:
    case MatchPhase::GoalScored:
    case MatchPhase::OvertimeCountdown:
        return true;
    case MatchPhase::MainMenu:
    case MatchPhase::ReplayPlayback:
    case MatchPhase::MatchOver:
        return false;
    }
    return false;
}

Application::CursorControlState Application::ComputeCursorState(bool window_focused,
                                                                bool menu_open,
                                                                MatchPhase phase,
                                                                bool using_gamepad_ui) noexcept {
    if (!window_focused) {
        return {false, true};
    }
    if (ShouldLockMouseCursor(window_focused, menu_open, phase)) {
        return {true, false};
    }
    return {false, !using_gamepad_ui};
}

bool Application::ShouldRevealCursorOnMouseMotion(int dx, int dy,
                                                  int& accum_px,
                                                  int threshold_px) noexcept {
    const int step = std::abs(dx) + std::abs(dy);
    if (step <= 0) {
        return false;
    }
    accum_px += step;
    if (accum_px >= std::max(1, threshold_px)) {
        accum_px = 0;
        return true;
    }
    return false;
}

void Application::UpdateCursorLock() noexcept {
    if (!window_ || !match_manager_) {
        return;
    }
    const CursorControlState want = ComputeCursorState(
        window_focused_, menu_hud_.IsMenuOpen(), match_manager_->State().phase, using_gamepad_ui_);

    const bool lock_changed = (want.locked != cursor_locked_);
    const bool vis_changed = (want.visible != cursor_visible_);
    if (!lock_changed && !vis_changed) {
        return;
    }

    const bool was_locked = cursor_locked_;
    cursor_locked_ = want.locked;
    cursor_visible_ = want.visible;

    if (lock_changed) {
        SDL_SetRelativeMouseMode(cursor_locked_ ? SDL_TRUE : SDL_FALSE);
        if (was_locked && !cursor_locked_) {
            // Suppress synthetic SDL_MOUSEMOTION emitted when leaving relative mode or warping
            suppress_motion_frames_ = 2;
            mouse_reveal_accum_px_ = 0;
            if (window_focused_) {
                SDL_WarpMouseInWindow(window_, win_w_ / 2, win_h_ / 2);
            }
        }
    }

    SDL_ShowCursor(cursor_visible_ ? SDL_ENABLE : SDL_DISABLE);
}

void Application::LoadSettingsFromDisk() {
    (void)LoadSettingsFromFile(settings_path_, settings_);
    settings_.player_loadouts[0] = settings_.loadout;
    // Give P2..P4 distinct starter presets if uncustomized so splitscreen cars pop immediately
    settings_.player_loadouts[1].body = CarBodyId::Fennec;
    settings_.player_loadouts[1].blue_primary_idx = 4;
    settings_.player_loadouts[1].orange_primary_idx = 1;
    settings_.player_loadouts[1].accent_idx = 2;
    settings_.player_loadouts[1].wheels = WheelStyle::Sport5Spoke;
    settings_.player_loadouts[1].boost = BoostStyle::PlasmaBlue;

    settings_.player_loadouts[2].body = CarBodyId::Dominus;
    settings_.player_loadouts[2].blue_primary_idx = 6;
    settings_.player_loadouts[2].orange_primary_idx = 3;
    settings_.player_loadouts[2].accent_idx = 3;
    settings_.player_loadouts[2].wheels = WheelStyle::NeonRing;
    settings_.player_loadouts[2].boost = BoostStyle::Emerald;

    settings_.player_loadouts[3].body = CarBodyId::Breakout;
    settings_.player_loadouts[3].blue_primary_idx = 8;
    settings_.player_loadouts[3].orange_primary_idx = 2;
    settings_.player_loadouts[3].accent_idx = 6;
    settings_.player_loadouts[3].wheels = WheelStyle::GoldAlloy;
    settings_.player_loadouts[3].boost = BoostStyle::Inferno;
}

void Application::SaveSettingsToDisk() const {
    (void)SaveSettingsToFile(settings_path_, settings_);
}

void Application::LoadSeasonFromDisk() {
    (void)SeasonManager::LoadFromFile(season_path_, season_);
}

void Application::SaveSeasonToDisk() const {
    (void)SeasonManager::SaveToFile(season_path_, season_);
}

bool Application::Initialize(int width, int height) {
    Shutdown();
#if defined(__ANDROID__)
    if (const char* base = SDL_AndroidGetInternalStoragePath()) {
        const std::string dir(base);
        settings_path_ = dir + "/settings.cfg";
        season_path_ = dir + "/season.cfg";
        // Copy neural bot policy from APK assets into internal storage once so pure C++ NNPolicy can fread it.
        const std::string policy_dst = dir + "/rl_policy.bin";
        if (SDL_RWops* src = SDL_RWFromFile("artifacts/rl_policy.bin", "rb")) {
            const Sint64 sz = SDL_RWsize(src);
            if (sz > 0 && sz < 8 * 1024 * 1024) {
                std::vector<uint8_t> buf(static_cast<size_t>(sz));
                const size_t got = SDL_RWread(src, buf.data(), 1, buf.size());
                if (got == buf.size()) {
                    if (std::FILE* fp = std::fopen(policy_dst.c_str(), "wb")) {
                        (void)std::fwrite(buf.data(), 1, buf.size(), fp);
                        std::fclose(fp);
                        (void)BotController::LoadNeuralPolicy(policy_dst.c_str());
                    }
                }
            }
            SDL_RWclose(src);
        }
    }
#endif
    win_w_ = std::max(320, width);
    win_h_ = std::max(240, height);
    LoadSettingsFromDisk();
    LoadSeasonFromDisk();

#if defined(_WIN32)
    SDL_SetMainReady();
#endif
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO | SDL_INIT_GAMECONTROLLER | SDL_INIT_EVENTS) != 0) {
        std::fprintf(stderr, "[Application] SDL_Init failed: %s\n", SDL_GetError());
        return false;
    }
    sdl_initialized_ = true;

#if defined(__ANDROID__)
    // Prevent Android touch events from synthesizing left mouse clicks (which are bound to Boost!).
    SDL_SetHint(SDL_HINT_TOUCH_MOUSE_EVENTS, "0");
    SDL_SetHint(SDL_HINT_MOUSE_TOUCH_EVENTS, "0");
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 0);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 0);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 0);
    SDL_SetHint(SDL_HINT_ORIENTATIONS, "LandscapeLeft LandscapeRight");

    window_ = SDL_CreateWindow(
        "vroomGL",
        SDL_WINDOWPOS_UNDEFINED,
        SDL_WINDOWPOS_UNDEFINED,
        win_w_,
        win_h_,
        SDL_WINDOW_OPENGL | SDL_WINDOW_FULLSCREEN | SDL_WINDOW_SHOWN);
    if (window_) {
        SDL_GetWindowSize(window_, &win_w_, &win_h_);
        input_.SetTouchWindowSize(win_w_, win_h_);
    }
#else
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 0);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 0);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 0);

    window_ = SDL_CreateWindow(
        "vroomGL (C++20 / OpenGL 3.3)",
        SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,
        win_w_,
        win_h_,
        SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_SHOWN);
#endif

    if (!window_) {
        std::fprintf(stderr, "[Application] SDL_CreateWindow failed: %s\n", SDL_GetError());
        Shutdown();
        return false;
    }

    gl_ctx_ = SDL_GL_CreateContext(window_);
    if (!gl_ctx_) {
        std::fprintf(stderr, "[Application] SDL_GL_CreateContext failed: %s\n", SDL_GetError());
        Shutdown();
        return false;
    }

    SDL_GL_MakeCurrent(window_, gl_ctx_);

    if (!gl::LoadFunctions()) {
        std::fprintf(stderr, "[Application] Failed to load OpenGL 3.3 Core functions.\n");
        Shutdown();
        return false;
    }

    const GLubyte* gl_ver = gl::GetString(GL_VERSION);
    const GLubyte* gl_ren = gl::GetString(GL_RENDERER);
    std::fprintf(stdout, "[OpenGL] Version: %s | Renderer: %s\n",
                 gl_ver ? reinterpret_cast<const char*>(gl_ver) : "unknown",
                 gl_ren ? reinterpret_cast<const char*>(gl_ren) : "unknown");

    SDL_GL_SetSwapInterval(settings_.vsync ? 1 : 0);

    if (!renderer_.Initialize(win_w_, win_h_, settings_.resolution_scale)) {
        std::fprintf(stderr, "[Application] Renderer initialization failed.\n");
        Shutdown();
        return false;
    }
    renderer_.SetArenaTheme(settings_.arena_theme);

    // Resolve persisted custom decal filename against scanned decals/custom/
    if (settings_.loadout.custom_decal_name[0] != '\0') {
        const int found = renderer_.Decals().FindByFilename(settings_.loadout.custom_decal_name.data());
        if (found >= 0) {
            settings_.loadout.decal_index = static_cast<int16_t>(found);
        } else {
            settings_.loadout.decal_index = 0;
        }
    } else if (settings_.loadout.decal_index >= renderer_.Decals().Count()) {
        settings_.loadout.decal_index = 0;
    }

    if (!font_.InitializeGL()) {
        std::fprintf(stderr, "[Application] BitmapFont initialization failed.\n");
        Shutdown();
        return false;
    }

    audio_.Initialize(settings_.master_volume);
    input_.Initialize();
    for (auto& cam : cameras_) {
        cam.SetSettings(settings_.camera);
    }

    match_manager_ = std::make_unique<MatchManager>();
    match_manager_->ResetToMainMenu();
    menu_hud_.OpenMainMenu();

    window_focused_ = (SDL_GetWindowFlags(window_) & SDL_WINDOW_INPUT_FOCUS) != 0;
    cursor_locked_ = false;
    cursor_visible_ = true;
    using_gamepad_ui_ = false;
    mouse_reveal_accum_px_ = 0;
    suppress_motion_frames_ = 0;
    SDL_SetRelativeMouseMode(SDL_FALSE);
    SDL_ShowCursor(SDL_ENABLE);

    running_ = true;
    return true;
}

void Application::ApplySettings() {
    if (window_) {
        SDL_GL_SetSwapInterval(settings_.vsync ? 1 : 0);
    }
    renderer_.Resize(win_w_, win_h_, settings_.resolution_scale);
    renderer_.SetArenaTheme(settings_.arena_theme);
    audio_.SetMasterVolume(settings_.master_volume);
    for (auto& cam : cameras_) {
        cam.SetSettings(settings_.camera);
    }
    if (match_manager_) {
        settings_.player_loadouts[0] = settings_.loadout;
        match_manager_->SetHumanLoadouts(settings_.player_loadouts);
        match_manager_->SetFreePlaySettings(settings_.freeplay);
    }
    SaveSettingsToDisk();
}

void Application::StartNewMatch() {
    active_match_is_season_ = false;
    active_match_is_lan_ = false;
    season_result_recorded_ = false;
    MatchConfig cfg{};
    cfg.mode = settings_.last_mode;
    cfg.team_size = settings_.last_team_size;
    cfg.bot_difficulty = settings_.last_difficulty;
    std::random_device rd;
    const uint32_t entropy = static_cast<uint32_t>(SDL_GetPerformanceCounter()) ^
                             static_cast<uint32_t>(SDL_GetTicks()) ^ rd();
    cfg.random_seed = entropy ^ 0xA5A51337u;
    cfg.human_team = ((entropy & 1u) != 0u) ? Team::Orange : Team::Blue;
    cfg.match_duration_sec = cfg::SOCCAR_MATCH_SECONDS;
    cfg.mutators = settings_.mutators;
    cfg.spectator_mode = settings_.spectator_mode;
    if (settings_.spectator_mode) {
        cfg.num_local_players = 1u;
        cfg.separate_orange_difficulty = true;
        cfg.orange_bot_difficulty = settings_.spectator_orange_difficulty;
    } else {
        cfg.num_local_players = std::clamp<uint8_t>(settings_.local_players, 1u,
                                                    static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
    }
    cfg.local_team_split = settings_.local_team_split;

    match_manager_->SetHumanControlled(!settings_.spectator_mode);
    settings_.player_loadouts[0] = settings_.loadout;
    match_manager_->SetHumanLoadouts(settings_.player_loadouts);
    match_manager_->StartMatch(cfg);
    renderer_.Particles().Clear();
    events_tracker_.Reset();
    frame_events_ = GameEvents{};
    game_feel_.Reset();
    renderer_.SetCarVisualTilts({});
    spectator_cam_mode_ = -1;

    const PhysicsSnapshot snap = match_manager_->GetRenderSnapshot(1.0f);
    const uint8_t num_local = match_manager_->NumLocalPlayers();
    for (uint8_t p = 0; p < cfg::MAX_LOCAL_PLAYERS; ++p) {
        cameras_[p].SetSettings(settings_.camera);
        cameras_[p].SetBallCam(true);
        if (settings_.spectator_mode && p == 0u) {
            cameras_[0].ResetDirector(snap);
        } else if (p < num_local) {
            const uint8_t cid = match_manager_->HumanCarId(p);
            if (cid < snap.num_cars) {
                cameras_[p].Reset(snap.cars[cid].pos, snap.cars[cid].orient, snap.ball.pos);
            }
        }
    }
    menu_hud_.CloseMenu();
    accumulator_ = 0.0;
}

void Application::StartLanHostMatch() {
    active_match_is_season_ = false;
    active_match_is_lan_ = true;
    season_result_recorded_ = false;
    lan_snap_accum_ = 0.0f;

    const uint8_t total_p = std::clamp<uint8_t>(lan_.HostTotalPlayers(), 1u,
                                                static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
    const uint8_t min_ts = (settings_.local_team_split == LocalTeamSplit::Coop)
                               ? std::clamp<uint8_t>(total_p, 1u, 3u)
                               : std::clamp<uint8_t>(static_cast<uint8_t>((total_p + 1u) / 2u), 1u, 3u);

    MatchConfig cfg{};
    cfg.mode = settings_.last_mode;
    cfg.team_size = std::max(settings_.last_team_size, min_ts);
    cfg.bot_difficulty = settings_.last_difficulty;
    std::random_device rd;
    const uint32_t entropy = static_cast<uint32_t>(SDL_GetPerformanceCounter()) ^
                             static_cast<uint32_t>(SDL_GetTicks()) ^ rd();
    cfg.random_seed = entropy ^ 0x4C414E31u;
    cfg.human_team = Team::Blue; // Host + Co-op squad play Blue vs Orange Bots
    cfg.match_duration_sec = cfg::SOCCAR_MATCH_SECONDS;
    cfg.num_local_players = total_p;
    cfg.local_team_split = settings_.local_team_split;

    std::array<CarLoadout, cfg::MAX_LOCAL_PLAYERS> loadouts = settings_.player_loadouts;
    loadouts[0] = settings_.loadout;
    for (uint8_t s = 1u; s < total_p; ++s) {
        loadouts[s] = lan_.GetGuestLoadout(s);
    }

    match_manager_->SetHumanControlled(true);
    match_manager_->SetHumanLoadouts(loadouts);
    match_manager_->StartMatch(cfg);
    renderer_.Particles().Clear();
    events_tracker_.Reset();
    frame_events_ = GameEvents{};
    game_feel_.Reset();
    renderer_.SetCarVisualTilts({});

    const PhysicsSnapshot snap = match_manager_->GetRenderSnapshot(1.0f);
    cameras_[0].SetSettings(settings_.camera);
    cameras_[0].SetBallCam(true);
    const uint8_t cid = match_manager_->HumanCarId(0);
    if (cid < snap.num_cars) {
        cameras_[0].Reset(snap.cars[cid].pos, snap.cars[cid].orient, snap.ball.pos);
    }
    menu_hud_.CloseMenu();
    accumulator_ = 0.0;
}

void Application::StartFreePlay() {
    active_match_is_season_ = false;
    active_match_is_lan_ = false;
    season_result_recorded_ = false;
    MatchConfig cfg{};
    cfg.mode = GameMode::FreePlay;
    cfg.team_size = 1;
    cfg.bot_difficulty = settings_.last_difficulty;
    cfg.random_seed = static_cast<uint32_t>(SDL_GetTicks()) ^ 0xF4EE91A7u;
    cfg.match_duration_sec = 0.0f;
    cfg.freeplay = settings_.freeplay;

    match_manager_->SetHumanControlled(true);
    match_manager_->SetHumanLoadout(settings_.loadout);
    match_manager_->StartMatch(cfg);
    renderer_.Particles().Clear();
    events_tracker_.Reset();
    frame_events_ = GameEvents{};
    game_feel_.Reset();
    renderer_.SetCarVisualTilts({});
    cameras_[0].SetSettings(settings_.camera);

    const PhysicsSnapshot snap = match_manager_->GetRenderSnapshot(1.0f);
    if (snap.num_cars > 0) {
        cameras_[0].Reset(snap.cars[0].pos, snap.cars[0].orient, snap.ball.pos);
    }
    menu_hud_.CloseMenu();
    accumulator_ = 0.0;
}

void Application::StartTrainingPack(TrainingPackCategory cat) {
    active_match_is_season_ = false;
    season_result_recorded_ = false;
    MatchConfig cfg{};
    cfg.mode = GameMode::TrainingPack;
    cfg.team_size = 1;
    cfg.training_category = cat;
    cfg.bot_difficulty = settings_.last_difficulty;
    cfg.random_seed = static_cast<uint32_t>(SDL_GetTicks()) ^ 0x74A19E01u;
    cfg.match_duration_sec = 0.0f;

    match_manager_->SetHumanControlled(true);
    match_manager_->SetHumanLoadout(settings_.loadout);
    match_manager_->StartMatch(cfg);
    renderer_.Particles().Clear();
    events_tracker_.Reset();
    frame_events_ = GameEvents{};
    game_feel_.Reset();
    renderer_.SetCarVisualTilts({});
    cameras_[0].SetSettings(settings_.camera);

    const PhysicsSnapshot snap = match_manager_->GetRenderSnapshot(1.0f);
    if (snap.num_cars > 0) {
        cameras_[0].Reset(snap.cars[0].pos, snap.cars[0].orient, snap.ball.pos);
    }
    prev_training_shot_index_ = match_manager_->State().training.shot_index;
    prev_training_shot_timer_ = match_manager_->State().training.shot_timer;
    menu_hud_.CloseMenu();
    accumulator_ = 0.0;
}

void Application::StartSeasonMatch() {
    if (!season_.active || season_.completed) {
        return;
    }
    active_match_is_season_ = true;
    season_result_recorded_ = false;

    MatchConfig cfg{};
    cfg.mode = GameMode::Soccar;
    cfg.team_size = season_.team_size;
    cfg.bot_difficulty = season_.difficulty;
    cfg.random_seed = season_.seed ^ (static_cast<uint32_t>(season_.current_round + 1u) * 0x9E3779B9u);
    cfg.human_team = Team::Blue;
    cfg.match_duration_sec = cfg::SOCCAR_MATCH_SECONDS;
    cfg.num_local_players = season_.local_players;
    cfg.local_team_split = LocalTeamSplit::Coop;

    renderer_.SetArenaTheme(season_.arena_theme);
    match_manager_->SetHumanControlled(true);
    settings_.player_loadouts[0] = settings_.loadout;
    match_manager_->SetHumanLoadouts(settings_.player_loadouts);
    match_manager_->StartMatch(cfg);
    renderer_.Particles().Clear();
    events_tracker_.Reset();
    frame_events_ = GameEvents{};
    game_feel_.Reset();
    renderer_.SetCarVisualTilts({});

    const PhysicsSnapshot snap = match_manager_->GetRenderSnapshot(1.0f);
    const uint8_t num_local = match_manager_->NumLocalPlayers();
    for (uint8_t p = 0; p < cfg::MAX_LOCAL_PLAYERS; ++p) {
        cameras_[p].SetSettings(settings_.camera);
        cameras_[p].SetBallCam(true);
        if (p < num_local) {
            const uint8_t cid = match_manager_->HumanCarId(p);
            if (cid < snap.num_cars) {
                cameras_[p].Reset(snap.cars[cid].pos, snap.cars[cid].orient, snap.ball.pos);
            }
        }
    }
    menu_hud_.CloseMenu();
    accumulator_ = 0.0;
}

int Application::Run() {
    if (!running_) {
        return 1;
    }

    const double perf_freq = static_cast<double>(SDL_GetPerformanceFrequency());
    Uint64 prev_counter = SDL_GetPerformanceCounter();
#if defined(__ANDROID__)
    float perf_log_accum_sec = 0.0f;
    double perf_cpu_accum_ms = 0.0;
    double perf_swap_accum_ms = 0.0;
    uint32_t perf_frame_count = 0;
    auto swap_and_log_android_perf = [&](MatchPhase phase, Uint64 frame_start_counter) noexcept {
        const Uint64 pre_swap_counter = SDL_GetPerformanceCounter();
        SDL_GL_SwapWindow(window_);
        const Uint64 post_swap_counter = SDL_GetPerformanceCounter();
        const double cpu_ms = static_cast<double>(pre_swap_counter - frame_start_counter) * 1000.0 / perf_freq;
        const double swap_ms = static_cast<double>(post_swap_counter - pre_swap_counter) * 1000.0 / perf_freq;
        perf_cpu_accum_ms += cpu_ms;
        perf_swap_accum_ms += swap_ms;
        ++perf_frame_count;
        if (perf_log_accum_sec >= 1.0f && perf_frame_count > 0) {
            const double inv_n = 1.0 / static_cast<double>(perf_frame_count);
            SDL_Log("[vroomGL-Perf] phase=%d res=%.2f fps=%.1f ms=%.2f cpu=%.2f swap=%.2f draws=%u",
                    static_cast<int>(phase),
                    settings_.resolution_scale,
                    fps_smooth_,
                    frame_ms_smooth_,
                    perf_cpu_accum_ms * inv_n,
                    perf_swap_accum_ms * inv_n,
                    static_cast<unsigned>(renderer_.LastFrameTelemetry().draw_calls));
            perf_log_accum_sec = (perf_log_accum_sec >= 2.0f) ? 0.0f : (perf_log_accum_sec - 1.0f);
            perf_cpu_accum_ms = 0.0;
            perf_swap_accum_ms = 0.0;
            perf_frame_count = 0;
        }
    };
#endif

    while (running_) {
        const Uint64 now_counter = SDL_GetPerformanceCounter();
        double frame_dt = static_cast<double>(now_counter - prev_counter) / perf_freq;
        prev_counter = now_counter;
        if (frame_dt < 0.0) frame_dt = 0.0;
        if (frame_dt > 0.25) frame_dt = 0.25;

        const float frame_dt_f = static_cast<float>(frame_dt);
        total_time_ += frame_dt_f;
        const float inst_ms = frame_dt_f * 1000.0f;
        const float inst_fps = (frame_dt_f > 1e-5f) ? (1.0f / frame_dt_f) : 60.0f;
        frame_ms_smooth_ = frame_ms_smooth_ * 0.92f + inst_ms * 0.08f;
        fps_smooth_ = fps_smooth_ * 0.92f + inst_fps * 0.08f;
#if defined(__ANDROID__)
        perf_log_accum_sec += frame_dt_f;
#endif

        // 1. Poll SDL events
        if (suppress_motion_frames_ > 0) {
            --suppress_motion_frames_;
        }
        input_.BeginFrame();
        if (input_.LastInputWasGamepad() && !cursor_locked_) {
            using_gamepad_ui_ = true;
            mouse_reveal_accum_px_ = 0;
        }
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) {
                running_ = false;
                break;
            }
            if (ev.type == SDL_CONTROLLERBUTTONDOWN) {
                using_gamepad_ui_ = true;
                mouse_reveal_accum_px_ = 0;
            } else if (ev.type == SDL_CONTROLLERAXISMOTION) {
                if (std::abs(static_cast<int>(ev.caxis.value)) > 10000) {
                    using_gamepad_ui_ = true;
                    mouse_reveal_accum_px_ = 0;
                }
            } else if (ev.type == SDL_MOUSEBUTTONDOWN || ev.type == SDL_MOUSEWHEEL) {
                using_gamepad_ui_ = false;
                mouse_reveal_accum_px_ = 0;
            } else if (ev.type == SDL_MOUSEMOTION) {
                if (!cursor_locked_ && suppress_motion_frames_ == 0 && using_gamepad_ui_) {
                    if (ShouldRevealCursorOnMouseMotion(ev.motion.xrel, ev.motion.yrel, mouse_reveal_accum_px_, 4)) {
                        using_gamepad_ui_ = false;
                    }
                }
            } else if (ev.type == SDL_WINDOWEVENT) {
                if (ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED ||
                    ev.window.event == SDL_WINDOWEVENT_RESIZED) {
                    win_w_ = std::max(1, ev.window.data1);
                    win_h_ = std::max(1, ev.window.data2);
                    renderer_.Resize(win_w_, win_h_, settings_.resolution_scale);
#if defined(__ANDROID__)
                    input_.SetTouchWindowSize(win_w_, win_h_);
#endif
                } else if (ev.window.event == SDL_WINDOWEVENT_FOCUS_LOST ||
                           ev.window.event == SDL_WINDOWEVENT_MINIMIZED ||
                           ev.window.event == SDL_WINDOWEVENT_HIDDEN) {
                    window_focused_ = false;
                    UpdateCursorLock();
                } else if (ev.window.event == SDL_WINDOWEVENT_FOCUS_GAINED ||
                           ev.window.event == SDL_WINDOWEVENT_RESTORED) {
                    window_focused_ = (SDL_GetWindowFlags(window_) & SDL_WINDOW_INPUT_FOCUS) != 0;
                    UpdateCursorLock();
                }
            }
            input_.ProcessEvent(ev, settings_.bindings);
        }

        if (!running_) {
            break;
        }

        // Handle edge-triggered toggles (independent ball cam per active local player, or spectator cam)
        const uint8_t active_players = match_manager_->NumLocalPlayers();
        const bool lan_client_active = lan_.IsClientInMatch() && lan_.HasClientSnapshot();
        const bool is_spectating = !lan_client_active && !match_manager_->IsHumanControlled() &&
                                   match_manager_->Config().mode != GameMode::FreePlay &&
                                   match_manager_->Config().mode != GameMode::TrainingPack &&
                                   match_manager_->State().phase != MatchPhase::MainMenu;
        const bool allow_cam_toggle = !menu_hud_.IsMenuOpen() && !menu_hud_.IsLoading();
        if (is_spectating && allow_cam_toggle) {
            const int n_cars = static_cast<int>(match_manager_->World().NumCars());
            const int n_modes = n_cars + 1; // -1 (Director) .. n_cars - 1
            if (input_.ConsumeMenuRight()) {
                int idx = spectator_cam_mode_ + 1;
                idx = (idx + 1) % n_modes;
                spectator_cam_mode_ = idx - 1;
                audio_.TriggerUiToggle();
            } else if (input_.ConsumeMenuLeft()) {
                int idx = spectator_cam_mode_ + 1;
                idx = (idx + n_modes - 1) % n_modes;
                spectator_cam_mode_ = idx - 1;
                audio_.TriggerUiToggle();
            }
            if (input_.ConsumePlayerBallCamToggle(0u, 1u)) {
                if (spectator_cam_mode_ < 0 && n_cars > 0) {
                    spectator_cam_mode_ = 0;
                    cameras_[0].SetBallCam(true);
                } else {
                    cameras_[0].ToggleBallCam();
                }
            }
        } else if (match_manager_->State().phase == MatchPhase::ReplayPlayback && allow_cam_toggle) {
            if (input_.ConsumePlayerBallCamToggle(0u, 1u)) {
                replay_director_cam_ = !replay_director_cam_;
                audio_.TriggerUiToggle();
            }
        } else {
            for (uint8_t p = 0; p < active_players && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                const uint8_t eff_local = (lan_client_active || active_match_is_lan_) ? 1u : active_players;
                if (input_.ConsumePlayerBallCamToggle(p, eff_local) && allow_cam_toggle) {
                    cameras_[p].ToggleBallCam();
                }
            }
        }
        const bool skip_replay_edge = input_.ConsumeSkipReplay();
        const bool in_car_builder = (menu_hud_.CurrentScreen() == MenuScreen::PreMatchCarBuilder);
        const bool menu_back_edge = menu_hud_.IsMenuOpen() && !in_car_builder && input_.ConsumeMenuBack();
        if (input_.ConsumePauseToggle() || menu_back_edge) {
            const MatchPhase phase = lan_client_active ? lan_.ClientMatchState().phase : match_manager_->State().phase;
            const MenuScreen prev_screen = menu_hud_.CurrentScreen();
            menu_hud_.HandleBackPressed(phase != MatchPhase::MainMenu);
            if (prev_screen == MenuScreen::LanLobby && menu_hud_.CurrentScreen() != MenuScreen::LanLobby) {
                lan_.Disconnect();
                active_match_is_lan_ = false;
            }
            if (menu_hud_.CurrentScreen() != prev_screen) {
                if (prev_screen == MenuScreen::None && menu_hud_.CurrentScreen() == MenuScreen::PauseMenu) {
                    audio_.TriggerUiSelect();
                } else {
                    audio_.TriggerUiBack();
                }
            }
        }

        // Update LAN session (Host beacon/inputs or Client discovery/snapshots)
        if (lan_.IsHosting()) {
            LanHostSettings hcfg{};
            hcfg.mode = settings_.last_mode;
            hcfg.team_size = settings_.last_team_size;
            hcfg.arena_theme = settings_.arena_theme;
            hcfg.team_split = settings_.local_team_split;
            hcfg.difficulty = settings_.last_difficulty;
            hcfg.in_match = active_match_is_lan_ && (match_manager_->State().phase != MatchPhase::MainMenu);
            lan_.UpdateHost(frame_dt_f, hcfg, settings_.loadout);
        } else if (lan_.IsClient()) {
            const bool was_in_match = lan_.IsClientInMatch();
            lan_.UpdateClient(frame_dt_f, settings_.loadout);
            if (lan_.IsClientInMatch() && !was_in_match) {
                renderer_.SetArenaTheme(lan_.ClientArenaTheme());
                renderer_.Particles().Clear();
                cameras_[0].SetSettings(settings_.camera);
                cameras_[0].SetBallCam(true);
                menu_hud_.CloseMenu();
            } else if (!lan_.IsClientConnected() && was_in_match) {
                menu_hud_.OpenLanLobby();
            }
        }

        UpdateCursorLock();

        // 2. Fixed 120 Hz simulation loop (paused when menu is open, MainMenu, or LAN Client)
        const MatchState& pre_state = match_manager_->State();
        const GameMode cfg_mode = lan_client_active ? lan_.ClientMatchConfig().mode : match_manager_->Config().mode;
        input_.SetScoreboardPadEnabled(cfg_mode != GameMode::FreePlay &&
                                       cfg_mode != GameMode::TrainingPack);

        const bool sim_running = !lan_client_active && !menu_hud_.IsMenuOpen() && !menu_hud_.IsLoading() && (pre_state.phase != MatchPhase::MainMenu);
        if (lan_client_active && !menu_hud_.IsMenuOpen() && !menu_hud_.IsLoading()) {
            lan_client_input_accum_ += frame_dt_f;
            if (lan_client_input_accum_ >= (1.0f / 60.0f) || skip_replay_edge) {
                lan_client_input_accum_ = 0.0f;
                const CarInput cin = input_.SamplePlayerInput(0u, 1u, settings_.bindings);
                lan_.SendClientInput(cin, skip_replay_edge, settings_.loadout);
            }
        }
        if (sim_running && pre_state.phase == MatchPhase::ReplayPlayback &&
            last_phase_ == MatchPhase::ReplayPlayback) {
            if (skip_replay_edge) {
                audio_.TriggerUiSelect();
                if (match_manager_->CastReplaySkipVote(0)) {
                    accumulator_ = 0.0;
                }
            }
            for (uint8_t p = 1; p < active_players && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                if (active_match_is_lan_ && lan_.IsHosting()) {
                    if (lan_.ConsumeGuestSkipReplay(p)) {
                        audio_.TriggerUiSelect();
                        if (match_manager_->CastReplaySkipVote(p)) {
                            accumulator_ = 0.0;
                            break;
                        }
                    }
                    continue;
                }
                const auto pmenu = input_.ConsumePlayerMenuInput(p, active_players);
                if (pmenu.confirm) {
                    audio_.TriggerUiSelect();
                    if (match_manager_->CastReplaySkipVote(p)) {
                        accumulator_ = 0.0;
                        break;
                    }
                }
            }
        }

        const FreePlayCommand fp_cmd = input_.ConsumeFreePlayCommand();
        const TrainingCommand tr_cmd = input_.ConsumeTrainingCommand();
        if (sim_running && cfg_mode == GameMode::FreePlay && !menu_hud_.IsMenuOpen()) {
            const Uint8* ks = SDL_GetKeyboardState(nullptr);
            const bool save_down = ks && (ks[SDL_SCANCODE_F5] || ks[SDL_SCANCODE_7]);
            const bool load_down = ks && (ks[SDL_SCANCODE_F6] || ks[SDL_SCANCODE_8]);
            const bool hb_down   = ks && ks[SDL_SCANCODE_9];
            const bool tr_down   = ks && ks[SDL_SCANCODE_0];
            if (save_down && !prev_fp_save_) {
                const PhysicsSnapshot& s = match_manager_->World().CurrentSnapshot();
                if (s.num_cars > 0) {
                    fp_checkpoint_.valid = true;
                    fp_checkpoint_.car_pos = s.cars[0].pos;
                    fp_checkpoint_.car_orient = s.cars[0].orient;
                    fp_checkpoint_.car_vel = s.cars[0].vel;
                    fp_checkpoint_.car_ang_vel = s.cars[0].ang_vel;
                    fp_checkpoint_.car_boost = s.cars[0].boost;
                    fp_checkpoint_.ball_pos = s.ball.pos;
                    fp_checkpoint_.ball_vel = s.ball.vel;
                    fp_checkpoint_.ball_ang_vel = s.ball.ang_vel;
                    audio_.TriggerUiEquip();
                }
            }
            if (load_down && !prev_fp_load_ && fp_checkpoint_.valid) {
                PhysicsWorld& pw = match_manager_->MutableWorld();
                pw.PlaceCar(0, fp_checkpoint_.car_pos, fp_checkpoint_.car_orient,
                            fp_checkpoint_.car_vel, fp_checkpoint_.car_ang_vel);
                pw.MutableCar(0).boost = fp_checkpoint_.car_boost;
                pw.PlaceBall(fp_checkpoint_.ball_pos, fp_checkpoint_.ball_vel, fp_checkpoint_.ball_ang_vel);
                pw.SyncSnapshots();
                cameras_[0].Reset(fp_checkpoint_.car_pos, fp_checkpoint_.car_orient, fp_checkpoint_.ball_pos);
                renderer_.Particles().Clear();
                audio_.TriggerUiSelect();
            }
            if (hb_down && !prev_fp_hitbox_) {
                settings_.freeplay.show_hitbox = !settings_.freeplay.show_hitbox;
                match_manager_->SetFreePlaySettings(settings_.freeplay);
                audio_.TriggerUiToggle();
            }
            if (tr_down && !prev_fp_traj_) {
                settings_.freeplay.show_ball_trajectory = !settings_.freeplay.show_ball_trajectory;
                match_manager_->SetFreePlaySettings(settings_.freeplay);
                audio_.TriggerUiToggle();
            }
            prev_fp_save_ = save_down;
            prev_fp_load_ = load_down;
            prev_fp_hitbox_ = hb_down;
            prev_fp_traj_ = tr_down;
        }
        if (sim_running && cfg_mode == GameMode::FreePlay &&
            fp_cmd != FreePlayCommand::None) {
            if (match_manager_->ExecuteFreePlayCommand(fp_cmd)) {
                audio_.TriggerUiToggle();
                if (fp_cmd == FreePlayCommand::ToggleBotAutoPilot) {
                    settings_.freeplay.bot_autopilot = match_manager_->Config().freeplay.bot_autopilot;
                } else if (fp_cmd == FreePlayCommand::ResetBall) {
                    const PhysicsSnapshot snap = match_manager_->GetRenderSnapshot(1.0f);
                    if (snap.num_cars > 0) {
                        cameras_[0].Reset(snap.cars[0].pos, snap.cars[0].orient, snap.ball.pos);
                    }
                    renderer_.Particles().Clear();
                }
            }
        } else if (sim_running && cfg_mode == GameMode::TrainingPack &&
                   tr_cmd != TrainingCommand::None) {
            const TrainingCommand exec_cmd =
                (tr_cmd == TrainingCommand::ResetShot && match_manager_->State().training.pack_finished)
                    ? TrainingCommand::RestartPack
                    : tr_cmd;
            if (match_manager_->ExecuteTrainingCommand(exec_cmd)) {
                audio_.TriggerUiToggle();
                const PhysicsSnapshot snap = match_manager_->GetRenderSnapshot(1.0f);
                if (snap.num_cars > 0) {
                    cameras_[0].Reset(snap.cars[0].pos, snap.cars[0].orient, snap.ball.pos);
                }
                renderer_.Particles().Clear();
                prev_training_shot_index_ = match_manager_->State().training.shot_index;
                prev_training_shot_timer_ = match_manager_->State().training.shot_timer;
            }
        }

        std::array<CarInput, cfg::MAX_LOCAL_PLAYERS> human_inputs{};
        if (sim_running) {
            if (active_match_is_lan_ && lan_.IsHosting()) {
                human_inputs[0] = input_.SamplePlayerInput(0u, 1u, settings_.bindings);
                for (uint8_t p = 1; p < active_players && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                    human_inputs[p] = lan_.GetGuestInput(p);
                }
            } else {
                for (uint8_t p = 0; p < active_players && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                    human_inputs[p] = input_.SamplePlayerInput(p, active_players, settings_.bindings);
                }
            }
        }

        if (sim_running) {
            frame_events_.ClearFrameEvents();
            std::array<uint8_t, cfg::MAX_LOCAL_PLAYERS> human_car_ids{0, 1, 2, 3};
            for (uint8_t p = 0; p < active_players && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                human_car_ids[p] = match_manager_->HumanCarId(p);
            }

            const bool is_replay_phase = (match_manager_->State().phase == MatchPhase::ReplayPlayback);
            const Uint8* kb_state = SDL_GetKeyboardState(nullptr);
            const bool replay_slowmo = is_replay_phase && !menu_hud_.IsMenuOpen() &&
                ((kb_state && (kb_state[SDL_SCANCODE_LSHIFT] || kb_state[SDL_SCANCODE_RSHIFT])) ||
                 human_inputs[0].throttle < -0.25f);
            double match_speed = 1.0;
            if (cfg_mode == GameMode::FreePlay) {
                match_speed = static_cast<double>(std::clamp(settings_.freeplay.game_speed, 0.5f, 1.0f));
            } else if (match_manager_->Config().mutators.speed == MutatorGameSpeed::Turbo) {
                match_speed = 1.25;
            } else if (match_manager_->Config().mutators.speed == MutatorGameSpeed::SlowMo) {
                match_speed = 0.75;
            }
            const double sim_speed = is_replay_phase
                                         ? (replay_slowmo ? 0.40 : 1.0)
                                         : match_speed;
            accumulator_ += frame_dt * sim_speed;
            int steps = 0;
            while (accumulator_ >= static_cast<double>(cfg::DT) && steps < kMaxFrameSteps) {
                const MatchPhase phase_before_step = match_manager_->State().phase;
                match_manager_->StepMulti(human_inputs);

                const PhysicsSnapshot& prev_snap = match_manager_->World().PreviousSnapshot();
                const PhysicsSnapshot& curr_snap = match_manager_->World().CurrentSnapshot();
                const MatchState& step_ms = match_manager_->State();
                const StepEvents& step_events = match_manager_->LastStepEvents();
                const bool suppress_goal_fx = (cfg_mode == GameMode::FreePlay &&
                                               settings_.freeplay.disable_goal_reset);

                std::array<CarInput, cfg::MAX_LOCAL_PLAYERS> fx_inputs = human_inputs;
                if (cfg_mode == GameMode::FreePlay && settings_.freeplay.bot_autopilot) {
                    fx_inputs[0] = match_manager_->LastCarInput(0u);
                }
                events_tracker_.UpdateFromSimStep(
                    prev_snap, curr_snap, phase_before_step, step_ms,
                    step_events, fx_inputs, active_players, human_car_ids,
                    suppress_goal_fx, frame_events_);

                const bool is_replay_step = (step_ms.phase == MatchPhase::ReplayPlayback);
                if (!is_replay_step && step_ms.phase != MatchPhase::MatchOver) {
                    const bool in_countdown =
                        (step_ms.phase == MatchPhase::KickoffCountdown ||
                         step_ms.phase == MatchPhase::OvertimeCountdown);
                    for (uint8_t c = 0; c < curr_snap.num_cars && c < cfg::MAX_CARS; ++c) {
                        const int8_t pslot = match_manager_->PlayerSlotForCar(c);
                        const bool human_boost_held =
                            !in_countdown &&
                            (pslot >= 0 && pslot < static_cast<int8_t>(active_players) &&
                             human_inputs[static_cast<size_t>(pslot)].boost);
                        const bool car_boosting = !in_countdown &&
                                                  ((prev_snap.cars[c].boost > curr_snap.cars[c].boost + 0.01f) ||
                                                   curr_snap.cars[c].disruptor_active ||
                                                   (human_boost_held && curr_snap.cars[c].boost > 0.2f));
                        if (car_boosting || (!in_countdown && curr_snap.cars[c].is_supersonic)) {
                            renderer_.Particles().EmitCarEffects(
                                curr_snap.cars[c], car_boosting, cfg::DT,
                                step_ms.car_loadouts[c].boost, total_time_,
                                step_ms.car_loadouts[c].trail);
                        }
                    }

                    if (curr_snap.heatseeker.active && curr_snap.ball.vel.LengthSq() > 400.0f * 400.0f) {
                        const StepEvents hs_only{};
                        renderer_.Particles().EmitFromEvents(
                            curr_snap, hs_only, cfg::DT, GoalExplosionStyle::Classic, false);
                    }
                }

                if (cfg_mode == GameMode::TrainingPack) {
                    const TrainingPackState& ts = step_ms.training;
                    if (ts.shot_index != prev_training_shot_index_ ||
                        ts.shot_timer > prev_training_shot_timer_ + 0.5f) {
                        if (curr_snap.num_cars > 0) {
                            cameras_[0].Reset(curr_snap.cars[0].pos, curr_snap.cars[0].orient, curr_snap.ball.pos);
                        }
                        renderer_.Particles().Clear();
                    }
                    prev_training_shot_index_ = ts.shot_index;
                    prev_training_shot_timer_ = ts.shot_timer;
                }

                accumulator_ -= static_cast<double>(cfg::DT);
                ++steps;
            }
            if (steps >= kMaxFrameSteps) {
                accumulator_ = std::min(accumulator_, static_cast<double>(cfg::DT));
            }

            const PhysicsSnapshot& latest_snap = match_manager_->World().CurrentSnapshot();
            const MatchState& latest_ms = match_manager_->State();
            GoalExplosionStyle ge_style = GoalExplosionStyle::Classic;
            if (frame_events_.goal.scored) {
                const int8_t sc_id = frame_events_.goal.scorer_car_id;
                if (sc_id >= 0 && sc_id < static_cast<int8_t>(cfg::MAX_CARS)) {
                    ge_style = latest_ms.car_loadouts[static_cast<size_t>(sc_id)].goal_explosion;
                }
            }

            if (latest_ms.phase != MatchPhase::ReplayPlayback &&
                latest_ms.phase != MatchPhase::MatchOver) {
                renderer_.Particles().EmitFromGameEvents(latest_snap, frame_events_, ge_style, false);
                game_feel_.Update(frame_dt_f, latest_snap, frame_events_,
                                  human_inputs, active_players, human_car_ids);
                renderer_.SetCarVisualTilts(game_feel_.GetCarTilts());
                for (uint8_t p = 0; p < active_players && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                    cameras_[p].ApplyGameEvents(frame_events_, human_car_ids[p], true);
                    if (window_focused_) {
                        GameFeelSystem::ApplyRumble(
                            input_.ControllerHandleForPlayer(p, active_players),
                            game_feel_.GetRumbleCommand(p));
                    }
                }
                if (!window_focused_) {
                    for (uint8_t p = 0; p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                        GameFeelSystem::ApplyRumble(
                            input_.ControllerHandleForPlayer(p, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS)),
                            RumbleCommand{});
                    }
                }
                audio_.SetListener(
                    cameras_[0].Position(),
                    cameras_[0].Target() - cameras_[0].Position(),
                    cameras_[0].Up());
                if (window_focused_) {
                    float best_d2 = 4500.0f * 4500.0f;
                    const CarState* nearest = nullptr;
                    const Vec3 listener_p = cameras_[0].Position();
                    for (uint8_t c = 0; c < latest_snap.num_cars && c < cfg::MAX_CARS; ++c) {
                        if (c == human_car_ids[0] || latest_snap.cars[c].is_demolished) {
                            continue;
                        }
                        const float d2 = (latest_snap.cars[c].pos - listener_p).LengthSq();
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            nearest = &latest_snap.cars[c];
                        }
                    }
                    if (nearest) {
                        const auto [n_pan, n_gain] = audio_.ComputeSpatialPanAndGain(nearest->pos, 4500.0f, 0.0f);
                        audio_.SetNearbyCarAudio(true, nearest->vel.Length() / cfg::CAR_MAX_SPEED,
                                                 nearest->is_boosting || nearest->disruptor_active,
                                                 n_pan, n_gain * 0.55f);
                    } else {
                        audio_.SetNearbyCarAudio(false, 0.0f, false, 0.0f, 0.0f);
                    }
                }
                audio_.UpdateFromGameEvents(frame_events_, human_car_ids[0]);
                audio_.UpdateRumbleAndLandingAudio(latest_snap, latest_ms, human_car_ids[0]);
                if (!window_focused_) {
                    audio_.SetEngineParams(false, 0.0f, 0.0f, false);
                    audio_.SetDriftIntensity(0.0f);
                    audio_.SetNearbyCarAudio(false, 0.0f, false, 0.0f, 0.0f);
                }
            } else {
                game_feel_.Reset();
                renderer_.SetCarVisualTilts({});
                for (uint8_t p = 0; p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                    GameFeelSystem::ApplyRumble(
                        input_.ControllerHandleForPlayer(p, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS)),
                        RumbleCommand{});
                }
                if (latest_ms.phase == MatchPhase::MatchOver) {
                    audio_.UpdateFromGameEvents(frame_events_, human_car_ids[0]);
                audio_.UpdateRumbleAndLandingAudio(latest_snap, latest_ms, human_car_ids[0]);
                }
            }
        } else {
            audio_.SetEngineParams(false, 0.0f, 0.0f, false);
            audio_.SetDriftIntensity(0.0f);
            audio_.SetNearbyCarAudio(false, 0.0f, false, 0.0f, 0.0f);
            renderer_.SetCarVisualTilts({});
            for (uint8_t p = 0; p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                GameFeelSystem::ApplyRumble(
                    input_.ControllerHandleForPlayer(p, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS)),
                    RumbleCommand{});
            }
        }

        // 3. Interpolated render snapshot & camera update
        const bool is_lan_client_view = lan_.IsClientInMatch() && lan_.HasClientSnapshot();
        const float alpha = sim_running ? std::clamp(static_cast<float>(accumulator_ / cfg::DT), 0.0f, 1.0f) : 1.0f;
        const PhysicsSnapshot render_snap = is_lan_client_view
                                                ? lan_.GetInterpolatedClientSnapshot()
                                                : match_manager_->GetRenderSnapshot(alpha);
        const MatchState& match_state = is_lan_client_view
                                            ? lan_.ClientMatchState()
                                            : match_manager_->State();
        const MatchConfig& active_cfg = is_lan_client_view
                                            ? lan_.ClientMatchConfig()
                                            : match_manager_->Config();
        const auto* active_boost_pads = is_lan_client_view
                                            ? &lan_.ClientBoostPads()
                                            : &match_manager_->World().GetBoostPads();

        // Host broadcasts 60 Hz authoritative UDP snapshots to connected LAN guests
        if (active_match_is_lan_ && lan_.IsHosting() && match_state.phase != MatchPhase::MainMenu) {
            lan_snap_accum_ += frame_dt_f;
            if (lan_snap_accum_ >= (1.0f / 60.0f)) {
                lan_snap_accum_ = 0.0f;
                std::array<uint8_t, cfg::MAX_LOCAL_PLAYERS> hids{0, 1, 2, 3};
                for (uint8_t p = 0; p < active_players && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                    hids[p] = match_manager_->HumanCarId(p);
                }
                lan_.BroadcastSnapshot(render_snap, match_state, match_manager_->Config(),
                                       settings_.arena_theme, hids);
            }
        }
        if (is_lan_client_view) {
            renderer_.SetArenaTheme(lan_.ClientArenaTheme());
        }

        const bool phase_changed = (match_state.phase != last_phase_);
        last_phase_ = match_state.phase;

        // Auto-record offline Season League match result when match finishes
        if (active_match_is_season_ && !season_result_recorded_ &&
            match_state.phase == MatchPhase::MatchOver) {
            if (SeasonManager::RecordPlayerMatchResult(
                    season_, match_state.blue_score, match_state.orange_score)) {
                SaveSeasonToDisk();
            }
            season_result_recorded_ = true;
        }

        const bool in_garage = (menu_hud_.CurrentScreen() == MenuScreen::Garage);
        const bool in_main_menu_showcase = (match_state.phase == MatchPhase::MainMenu) && !in_garage;
        if (in_garage || in_main_menu_showcase) {
            // Live 3D Showcase of player's customized car in Futura Garden!
            // - Main Menu: Heroic low 3/4 car + ball at center field (just like Rocket League!)
            // - Garage:    Closer 360-degree spinning turntable with optional live boost flame
            PhysicsSnapshot showcase_snap{};
            showcase_snap.num_cars = 1;
            showcase_snap.cars[0].id = 0;
            showcase_snap.cars[0].team = menu_hud_.GaragePreviewTeam();
            showcase_snap.cars[0].pos = in_garage
                                            ? Vec3{0.0f, 0.0f, cfg::CAR_RESTING_Z}
                                            : Vec3{0.0f, -130.0f, cfg::CAR_RESTING_Z};
            showcase_snap.cars[0].orient = in_garage
                                               ? Quat::FromEuler(0.0f, 0.55f, 0.0f)
                                               : Quat::FromEuler(0.0f, -0.35f, 0.0f);
            showcase_snap.cars[0].boost = 100.0f;
            showcase_snap.cars[0].vel = Vec3::Zero();
            showcase_snap.ball.pos = in_garage
                                         ? Vec3{0.0f, 1600.0f, cfg::BALL_RADIUS}
                                         : Vec3{178.0f, 118.0f, cfg::BALL_RADIUS};
            showcase_snap.boost_pad_active_mask = 0x3FFFFFFFFULL;

            MatchState showcase_match{};
            showcase_match.phase = MatchPhase::MainMenu;
            showcase_match.car_loadouts[0] = settings_.loadout;

            if (in_garage && menu_hud_.GaragePreviewBoost()) {
                showcase_snap.cars[0].is_supersonic = true;
                renderer_.Particles().EmitCarEffects(
                    showcase_snap.cars[0], true, frame_dt_f,
                    settings_.loadout.boost, total_time_, settings_.loadout.trail);
                audio_.SetEngineParams(true, 0.42f, 0.55f, true);
            } else {
                audio_.SetEngineParams(false, 0.0f, 0.0f, false);
            }
            renderer_.Particles().Update(frame_dt_f);

            if (in_garage) {
                cameras_[0].SetGarageTurntable(total_time_, showcase_snap.cars[0].pos);
            } else {
                cameras_[0].SetMainMenuHero(total_time_, showcase_snap.cars[0].pos);
            }
            renderer_.SetCarVisualTilts({});
            renderer_.RenderScene(showcase_snap, showcase_match, cameras_[0], total_time_,
                                  &match_manager_->World().GetBoostPads());

            font_.BeginFrame(win_w_, win_h_);
            const MenuAction menu_act = menu_hud_.UpdateAndDrawMenu(
                font_, win_w_, win_h_, input_, settings_, match_manager_->Config(),
                match_state, &renderer_.Decals(), frame_dt_f, &audio_, &season_, &lan_);
            font_.EndFrame();

            // Render real rotating 3D car previews inside each player's Pre-Match Car Builder box
            if (menu_hud_.CurrentScreen() == MenuScreen::PreMatchCarBuilder) {
                const uint8_t np = menu_hud_.PreMatchBuilderNumPlayers();
                const auto preview_vps = MenuHud::ComputeBuilderPreviewViewports(win_w_, win_h_, np);
                for (uint8_t p = 0; p < np && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                    renderer_.RenderCarPreviewViewport(
                        settings_.player_loadouts[p],
                        menu_hud_.PreMatchBuilderPlayerTeam(p),
                        preview_vps[p],
                        total_time_,
                        static_cast<float>(p) * 1.15f);
                }
            }

            switch (menu_act) {
            case MenuAction::StartMatch:
            case MenuAction::RestartMatch:
                ApplySettings();
                StartNewMatch();
                menu_hud_.StartLoadingScreen(settings_.arena_theme, settings_.last_mode,
                                             settings_.last_team_size, settings_.local_players);
                break;
            case MenuAction::StartSeasonMatch:
                ApplySettings();
                StartSeasonMatch();
                menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::Soccar,
                                             season_.team_size, season_.local_players,
                                             true, static_cast<uint8_t>(season_.current_round + 1u));
                break;
            case MenuAction::StartLanMatch:
                ApplySettings();
                StartLanHostMatch();
                menu_hud_.StartLoadingScreen(settings_.arena_theme, settings_.last_mode,
                                             settings_.last_team_size, lan_.HostTotalPlayers());
                break;
            case MenuAction::LanDisconnect:
                lan_.Disconnect();
                active_match_is_lan_ = false;
                break;
            case MenuAction::SeasonChanged:
                SaveSeasonToDisk();
                break;
            case MenuAction::StartFreePlay:
                ApplySettings();
                StartFreePlay();
                menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::FreePlay, 1u, 1u);
                break;
            case MenuAction::StartStrikerPack:
                ApplySettings();
                StartTrainingPack(TrainingPackCategory::Striker);
                menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::TrainingPack, 1u, 1u);
                break;
            case MenuAction::StartGoaliePack:
                ApplySettings();
                StartTrainingPack(TrainingPackCategory::Goalie);
                menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::TrainingPack, 1u, 1u);
                break;
            case MenuAction::StartAerialPack:
                ApplySettings();
                StartTrainingPack(TrainingPackCategory::Aerial);
                menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::TrainingPack, 1u, 1u);
                break;
            case MenuAction::StartAirDribblePack:
                ApplySettings();
                StartTrainingPack(TrainingPackCategory::AirDribble);
                menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::TrainingPack, 1u, 1u);
                break;
            case MenuAction::ResetFreePlayShot:
                match_manager_->ExecuteFreePlayCommand(FreePlayCommand::ResetBall);
                menu_hud_.CloseMenu();
                break;
            case MenuAction::TrainingResetShot:
            case MenuAction::TrainingNextShot:
            case MenuAction::TrainingPrevShot:
            case MenuAction::TrainingRestartPack:
                break;
            case MenuAction::QuitApp:
                running_ = false;
                break;
            case MenuAction::SettingsChanged:
                ApplySettings();
                break;
            case MenuAction::ExportTemplates: {
                const int n = DecalManager::ExportAllTemplates(renderer_.Decals().DecalsRoot());
                renderer_.Decals().ReloadCustomDecals();
                menu_hud_.SetGarageToast("EXPORTED " + std::to_string(n) + " TEMPLATES TO decals/templates/");
                break;
            }
            case MenuAction::ReloadDecals: {
                const int n = renderer_.Decals().ReloadCustomDecals();
                if (settings_.loadout.custom_decal_name[0] != '\0') {
                    const int found = renderer_.Decals().FindByFilename(settings_.loadout.custom_decal_name.data());
                    if (found >= 0) {
                        settings_.loadout.decal_index = static_cast<int16_t>(found);
                    } else {
                        settings_.loadout.decal_index = 0;
                        settings_.loadout.custom_decal_name.fill('\0');
                    }
                }
                ApplySettings();
                menu_hud_.SetGarageToast("LOADED " + std::to_string(n) + " CUSTOM DECAL(S) FROM decals/custom/");
                break;
            }
            case MenuAction::ResumeMatch:
            case MenuAction::ReturnToMainMenu:
            case MenuAction::None:
                break;
            }

            UpdateCursorLock();
#if defined(__ANDROID__)
            swap_and_log_android_perf(match_state.phase, now_counter);
#else
            SDL_GL_SwapWindow(window_);
#endif
            continue;
        }

        const bool is_spectating_view =
            !is_lan_client_view &&
            !match_manager_->IsHumanControlled() &&
            active_cfg.mode != GameMode::FreePlay &&
            active_cfg.mode != GameMode::TrainingPack &&
            match_state.phase != MatchPhase::MainMenu;
        const uint8_t render_hid = is_lan_client_view
                                       ? lan_.ClientAssignedCarId()
                                       : (is_spectating_view
                                              ? ((spectator_cam_mode_ >= 0 && spectator_cam_mode_ < render_snap.num_cars)
                                                     ? static_cast<uint8_t>(spectator_cam_mode_)
                                                     : uint8_t{0xFFu})
                                              : match_manager_->HumanCarId(0));
        const bool is_match_over = (match_state.phase == MatchPhase::MatchOver);
        const bool use_splitscreen = (active_players >= 2u) &&
                                     !is_spectating_view &&
                                     !active_match_is_lan_ &&
                                     !is_lan_client_view &&
                                     (match_state.phase != MatchPhase::MainMenu) &&
                                     (match_state.phase != MatchPhase::ReplayPlayback) &&
                                     !is_match_over;

        PhysicsSnapshot podium_snap = render_snap;
        MatchState podium_ms = match_state;
        if (is_match_over) {
            const bool is_tie = (match_state.blue_score == match_state.orange_score);
            const bool blue_won = (match_state.blue_score > match_state.orange_score);
            // Collect winning squad cars sorted by MVP score descending
            std::array<uint8_t, cfg::MAX_CARS> squad{};
            uint8_t squad_n = 0;
            for (uint8_t c = 0; c < render_snap.num_cars && c < cfg::MAX_CARS; ++c) {
                if (!is_tie && ((blue_won && render_snap.cars[c].team != Team::Blue) ||
                                (!blue_won && render_snap.cars[c].team != Team::Orange))) {
                    continue;
                }
                squad[squad_n++] = c;
            }
            if (squad_n == 0 && render_snap.num_cars > 0) {
                squad[squad_n++] = 0;
            }
            for (uint8_t i = 0; i < squad_n; ++i) {
                for (uint8_t j = static_cast<uint8_t>(i + 1u); j < squad_n; ++j) {
                    const auto& ci = render_snap.cars[squad[i]];
                    const auto& cj = render_snap.cars[squad[j]];
                    const int pi = ci.goals * 100 + ci.saves * 50 + ci.shots * 10 + ci.demos * 20;
                    const int pj = cj.goals * 100 + cj.saves * 50 + cj.shots * 10 + cj.demos * 20;
                    if (pj > pi) std::swap(squad[i], squad[j]);
                }
            }
            // Heroic V-formation facing the camera (+Y toward SetPodiumOrbit camera)
            static constexpr std::array<Vec3, 3> kPodiumSlots = {{
                {   0.0f, -180.0f, cfg::CAR_RESTING_Z}, // MVP center-front
                {-210.0f, -295.0f, cfg::CAR_RESTING_Z}, // Left flank
                { 210.0f, -295.0f, cfg::CAR_RESTING_Z}, // Right flank
            }};
            static constexpr std::array<float, 3> kPodiumYaw = {{
                1.5707963f, 1.32f, 1.82f
            }};
            const uint8_t show_n = std::min<uint8_t>(squad_n, 3u);
            podium_snap.num_cars = show_n;
            for (uint8_t i = 0; i < show_n; ++i) {
                const uint8_t src = squad[i];
                podium_snap.cars[i] = render_snap.cars[src];
                podium_snap.cars[i].id = i;
                podium_snap.cars[i].pos = kPodiumSlots[i];
                podium_snap.cars[i].vel = Vec3::Zero();
                podium_snap.cars[i].ang_vel = Vec3::Zero();
                podium_snap.cars[i].orient = Quat::FromEuler(0.0f, kPodiumYaw[i], 0.0f);
                podium_snap.cars[i].is_demolished = false;
                podium_snap.cars[i].on_ground = true;
                podium_snap.cars[i].boost = 100.0f;
                podium_snap.cars[i].is_boosting = (i == 0);
                podium_ms.car_loadouts[i] = match_state.car_loadouts[src];
                podium_ms.car_names[i] = match_state.car_names[src];
            }
            // Place gleaming ball cleanly behind the podium center
            podium_snap.ball.pos = {0.0f, -455.0f, cfg::BALL_RADIUS};
            podium_snap.ball.vel = Vec3::Zero();
            podium_snap.ball.orient = Quat::FromEuler(0.0f, total_time_ * 0.45f, total_time_ * 0.25f);
            // Gentle victory boost plume on the MVP car
            if (show_n > 0) {
                const float puff = std::fmod(total_time_, 0.9f);
                if (puff < 0.45f) {
                    renderer_.Particles().EmitCarEffects(
                        podium_snap.cars[0], true, frame_dt_f,
                        podium_ms.car_loadouts[0].boost, total_time_,
                        podium_ms.car_loadouts[0].trail);
                }
            }
            if (phase_changed) {
                renderer_.Particles().Clear();
            }
            cameras_[0].SetPodiumOrbit(total_time_, Vec3{0.0f, -240.0f, cfg::CAR_RESTING_Z});
            renderer_.Particles().Update(frame_dt_f);
        }

        if (match_state.phase == MatchPhase::MainMenu) {
            cameras_[0].SetMenuOrbit(total_time_);
        } else if (is_match_over) {
            // Camera already positioned by SetPodiumOrbit above
        } else if (match_state.phase == MatchPhase::ReplayPlayback) {
            const Team scoring_team = static_cast<Team>(match_state.last_scoring_team);
            const float dur = std::max(0.1f, match_state.replay_duration_sec);
            const float replay_progress = std::clamp(1.0f - (match_state.phase_timer / dur), 0.0f, 1.0f);
            if (phase_changed) {
                replay_goal_fx_fired_ = false;
                replay_director_cam_ = false;
                renderer_.Particles().Clear();
                cameras_[0].ResetReplay(render_snap, match_state.last_scorer_car_id, scoring_team);
            }
            if (replay_director_cam_) {
                cameras_[0].UpdateDirector(frame_dt_f, render_snap);
            } else {
                cameras_[0].UpdateReplay(frame_dt_f, render_snap, match_state.last_scorer_car_id,
                                         scoring_team, replay_progress);
            }

            // Live replay audio + goal explosion particles + shake when ball crosses the goal line
            if (!menu_hud_.IsMenuOpen()) {
                StepEvents rep_ev{};
                if (!replay_goal_fx_fired_ &&
                    (render_snap.ball.is_exploded || std::fabs(render_snap.ball.pos.y) > cfg::ARENA_EXTENT_Y)) {
                    replay_goal_fx_fired_ = true;
                    rep_ev.goal_scored = true;
                    rep_ev.scoring_team = scoring_team;
                    GoalExplosionStyle ge_style = GoalExplosionStyle::Classic;
                    const int8_t sc_id = match_state.last_scorer_car_id;
                    if (sc_id >= 0 && sc_id < static_cast<int8_t>(cfg::MAX_CARS)) {
                        ge_style = match_state.car_loadouts[static_cast<size_t>(sc_id)].goal_explosion;
                    }
                    renderer_.Particles().EmitFromEvents(render_snap, rep_ev, frame_dt_f, ge_style, false);
                    cameras_[0].AddShake(0.95f);
                }
                for (uint8_t c = 0; c < render_snap.num_cars && c < cfg::MAX_CARS; ++c) {
                    if (render_snap.cars[c].is_boosting || render_snap.cars[c].is_supersonic) {
                        renderer_.Particles().EmitCarEffects(
                            render_snap.cars[c], render_snap.cars[c].is_boosting, frame_dt_f,
                            match_state.car_loadouts[c].boost, total_time_,
                            match_state.car_loadouts[c].trail);
                    }
                }
                audio_.SetListener(
                    cameras_[0].Position(),
                    cameras_[0].Target() - cameras_[0].Position(),
                    cameras_[0].Up());
                audio_.UpdateFromFrame(render_snap, match_state, rep_ev, CarInput{}, render_hid);
                audio_.UpdateRumbleAndLandingAudio(render_snap, match_state, render_hid);
                if (!window_focused_) {
                    audio_.SetEngineParams(false, 0.0f, 0.0f, false);
                    audio_.SetDriftIntensity(0.0f);
                    audio_.SetNearbyCarAudio(false, 0.0f, false, 0.0f, 0.0f);
                }
            }
        } else if (use_splitscreen) {
            for (uint8_t p = 0; p < active_players && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                const uint8_t cid = match_manager_->HumanCarId(p);
                if (cid < render_snap.num_cars) {
                    if (phase_changed &&
                        (match_state.phase == MatchPhase::KickoffCountdown ||
                         match_state.phase == MatchPhase::OvertimeCountdown)) {
                        cameras_[p].Reset(render_snap.cars[cid].pos, render_snap.cars[cid].orient, render_snap.ball.pos);
                    }
                    cameras_[p].Update(frame_dt_f, render_snap.cars[cid], render_snap.ball.pos);
                }
            }
        } else if (is_spectating_view && spectator_cam_mode_ < 0) {
            if (phase_changed &&
                (match_state.phase == MatchPhase::KickoffCountdown ||
                 match_state.phase == MatchPhase::OvertimeCountdown)) {
                cameras_[0].ResetDirector(render_snap);
            }
            cameras_[0].UpdateDirector(frame_dt_f, render_snap);
        } else if (render_hid < render_snap.num_cars) {
            if (phase_changed &&
                (match_state.phase == MatchPhase::KickoffCountdown ||
                 match_state.phase == MatchPhase::OvertimeCountdown)) {
                cameras_[0].Reset(render_snap.cars[render_hid].pos, render_snap.cars[render_hid].orient, render_snap.ball.pos);
            }
            cameras_[0].Update(frame_dt_f, render_snap.cars[render_hid], render_snap.ball.pos);
        }

        if (sim_running || is_lan_client_view) {
            if (is_lan_client_view && match_state.phase == MatchPhase::ActivePlay) {
                for (uint8_t c = 0; c < render_snap.num_cars && c < cfg::MAX_CARS; ++c) {
                    if (render_snap.cars[c].is_boosting || render_snap.cars[c].is_supersonic) {
                        renderer_.Particles().EmitCarEffects(
                            render_snap.cars[c], render_snap.cars[c].is_boosting, frame_dt_f,
                            match_state.car_loadouts[c].boost, total_time_,
                            match_state.car_loadouts[c].trail);
                    }
                }
                const CarInput cin = input_.SamplePlayerInput(0u, 1u, settings_.bindings);
                StepEvents dummy_ev{};
                audio_.SetListener(
                    cameras_[0].Position(),
                    cameras_[0].Target() - cameras_[0].Position(),
                    cameras_[0].Up());
                audio_.UpdateFromFrame(render_snap, match_state, dummy_ev, cin, render_hid);
            }
            renderer_.Particles().Update(frame_dt_f);
        }

        // 4. 3D Forward Scene Pass (offscreen scaled FBO -> blit to screen)
        if (use_splitscreen) {
            const auto vps = ComputeSplitScreenViewports(win_w_, win_h_, active_players, settings_.split_layout);
            renderer_.BeginMultiView();
            for (uint8_t p = 0; p < active_players && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                renderer_.RenderViewport(render_snap, match_state, cameras_[p], total_time_,
                                         vps[p], &match_manager_->World().GetBoostPads());
            }
            renderer_.EndMultiView();

            // 5. Native-resolution 2D Per-Viewport Nameplates/HUD, Dividers, Shared HUD & Menu Pass
            font_.BeginFrame(win_w_, win_h_);
            for (uint8_t p = 0; p < active_players && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
                const uint8_t cid = match_manager_->HumanCarId(p);
                menu_hud_.DrawNameplates(font_, win_w_, win_h_, render_snap, match_state,
                                         cameras_[p], cid, &vps[p]);
                menu_hud_.DrawSplitScreenPlayerHud(font_, vps[p], render_snap, match_state,
                                                   match_manager_->Config(), cameras_[p].IsBallCam(),
                                                   p, cid, active_players, &input_);
            }
            menu_hud_.DrawSplitScreenDividers(font_, win_w_, win_h_, active_players, settings_.split_layout);
            (void)menu_hud_.DrawHud(
                font_, win_w_, win_h_, render_snap, match_state,
                match_manager_->Config(), cameras_[0].IsBallCam(),
                fps_smooth_, frame_ms_smooth_, render_hid, &input_, total_time_,
                /*draw_local_car_hud=*/false);
        } else {
            // Update FreePlay / Training overlays (#9 Hitbox, #5 Ball Trajectory)
            if (cfg_mode == GameMode::FreePlay &&
                (settings_.freeplay.show_hitbox || settings_.freeplay.show_ball_trajectory)) {
                std::array<Vec3, 36> traj_pts{};
                size_t traj_n = 0;
                if (settings_.freeplay.show_ball_trajectory) {
                    const auto& pred = match_manager_->RefreshPrediction();
                    const size_t n_pred = static_cast<size_t>(std::max<int32_t>(0, pred.count));
                    const size_t step_stride = std::max<size_t>(1, n_pred / 36);
                    for (size_t i = 0; i < n_pred && traj_n < traj_pts.size(); i += step_stride) {
                        traj_pts[traj_n++] = pred.points[i].pos;
                    }
                }
                renderer_.SetTrainingOverlays(settings_.freeplay.show_hitbox, traj_pts.data(), traj_n);
            } else {
                renderer_.SetTrainingOverlays(false, nullptr, 0);
            }
            const PhysicsSnapshot& scene_snap = is_match_over ? podium_snap : render_snap;
            const MatchState& scene_ms = is_match_over ? podium_ms : match_state;
            renderer_.RenderScene(scene_snap, scene_ms, cameras_[0], total_time_,
                                  active_boost_pads);

            // 5. Native-resolution 2D Nameplates, HUD & Menu Pass
            font_.BeginFrame(win_w_, win_h_);
            if (!is_match_over) {
                menu_hud_.DrawNameplates(font_, win_w_, win_h_, render_snap, match_state, cameras_[0], render_hid);
            }
            menu_hud_.SetMatchOverSeasonMode(active_match_is_season_);
            const bool skip_clicked = menu_hud_.DrawHud(
                font_, win_w_, win_h_, render_snap, match_state,
                active_cfg, cameras_[0].IsBallCam(),
                fps_smooth_, frame_ms_smooth_, render_hid, &input_, total_time_,
                /*draw_local_car_hud=*/!is_match_over);
            if (skip_clicked && match_state.phase == MatchPhase::ReplayPlayback) {
                audio_.TriggerUiSelect();
                if (is_lan_client_view) {
                    lan_.SendClientInput(CarInput{}, true, settings_.loadout);
                } else if (sim_running && match_manager_->CastReplaySkipVote(0)) {
                    accumulator_ = 0.0;
                }
            }
            if (is_match_over && !menu_hud_.IsMenuOpen()) {
                const MatchOverAction moa = menu_hud_.PollMatchOverAction();
                if (moa == MatchOverAction::Rematch) {
                    ApplySettings();
                    if (active_match_is_season_) {
                        StartSeasonMatch();
                        menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::Soccar,
                                                     season_.team_size, season_.local_players,
                                                     true, static_cast<uint8_t>(season_.current_round + 1u));
                    } else {
                        StartNewMatch();
                        menu_hud_.StartLoadingScreen(settings_.arena_theme, settings_.last_mode,
                                                     settings_.last_team_size, settings_.local_players);
                    }
                } else if (moa == MatchOverAction::SeasonTable) {
                    lan_.Disconnect();
                    active_match_is_lan_ = false;
                    active_match_is_season_ = false;
                    match_manager_->ResetToMainMenu();
                    renderer_.Particles().Clear();
                    events_tracker_.Reset();
                    frame_events_ = GameEvents{};
                    game_feel_.Reset();
                    renderer_.SetCarVisualTilts({});
                    menu_hud_.OpenSeasonHub();
                } else if (moa == MatchOverAction::PlayHub) {
                    lan_.Disconnect();
                    active_match_is_lan_ = false;
                    active_match_is_season_ = false;
                    match_manager_->ResetToMainMenu();
                    renderer_.Particles().Clear();
                    events_tracker_.Reset();
                    frame_events_ = GameEvents{};
                    game_feel_.Reset();
                    renderer_.SetCarVisualTilts({});
                    menu_hud_.OpenPlayHub();
                }
            }
        }

        const MenuAction menu_act = menu_hud_.UpdateAndDrawMenu(
            font_, win_w_, win_h_, input_, settings_, active_cfg,
            match_state, &renderer_.Decals(), frame_dt_f, &audio_, &season_, &lan_);
#if defined(__ANDROID__)
        input_.SetTouchWindowSize(win_w_, win_h_);
        const bool p1_needs_touch =
            is_lan_client_view ? !input_.HasController()
                               : (active_players >= 2u
                                      ? (input_.ConnectedControllerCount() < static_cast<int>(active_players))
                                      : !input_.HasController());
        const bool show_touch_controls =
            !menu_hud_.IsMenuOpen() &&
            !menu_hud_.IsLoading() &&
            match_state.phase != MatchPhase::MainMenu &&
            match_state.phase != MatchPhase::MatchOver &&
            p1_needs_touch;
        input_.SetTouchControlsEnabled(show_touch_controls);
        if (show_touch_controls) {
            menu_hud_.DrawTouchControls(font_, win_w_, win_h_, input_.GetTouchOverlayState(),
                                        cameras_[0].IsBallCam());
        }
#endif
        if (menu_hud_.IsLoading()) {
            menu_hud_.DrawLoadingScreen(font_, win_w_, win_h_, frame_dt_f);
        }
        font_.EndFrame();

        switch (menu_act) {
        case MenuAction::StartMatch:
            ApplySettings();
            StartNewMatch();
            menu_hud_.StartLoadingScreen(settings_.arena_theme, settings_.last_mode,
                                         settings_.last_team_size, settings_.local_players);
            break;
        case MenuAction::RestartMatch:
            ApplySettings();
            if (active_match_is_season_) {
                StartSeasonMatch();
                menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::Soccar,
                                             season_.team_size, season_.local_players,
                                             true, static_cast<uint8_t>(season_.current_round + 1u));
            } else {
                StartNewMatch();
                menu_hud_.StartLoadingScreen(settings_.arena_theme, settings_.last_mode,
                                             settings_.last_team_size, settings_.local_players);
            }
            break;
        case MenuAction::StartSeasonMatch:
            ApplySettings();
            StartSeasonMatch();
            menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::Soccar,
                                         season_.team_size, season_.local_players,
                                         true, static_cast<uint8_t>(season_.current_round + 1u));
            break;
        case MenuAction::StartLanMatch:
            ApplySettings();
            StartLanHostMatch();
            menu_hud_.StartLoadingScreen(settings_.arena_theme, settings_.last_mode,
                                         settings_.last_team_size, lan_.HostTotalPlayers());
            break;
        case MenuAction::LanDisconnect:
            lan_.Disconnect();
            active_match_is_lan_ = false;
            break;
        case MenuAction::SeasonChanged:
            SaveSeasonToDisk();
            break;
        case MenuAction::StartFreePlay:
            ApplySettings();
            StartFreePlay();
            menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::FreePlay, 1u, 1u);
            break;
        case MenuAction::StartStrikerPack:
            ApplySettings();
            StartTrainingPack(TrainingPackCategory::Striker);
            menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::TrainingPack, 1u, 1u);
            break;
        case MenuAction::StartGoaliePack:
            ApplySettings();
            StartTrainingPack(TrainingPackCategory::Goalie);
            menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::TrainingPack, 1u, 1u);
            break;
        case MenuAction::StartAerialPack:
            ApplySettings();
            StartTrainingPack(TrainingPackCategory::Aerial);
            menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::TrainingPack, 1u, 1u);
            break;
        case MenuAction::StartAirDribblePack:
            ApplySettings();
            StartTrainingPack(TrainingPackCategory::AirDribble);
            menu_hud_.StartLoadingScreen(settings_.arena_theme, GameMode::TrainingPack, 1u, 1u);
            break;
        case MenuAction::ResetFreePlayShot:
            match_manager_->ExecuteFreePlayCommand(FreePlayCommand::ResetBall);
            renderer_.Particles().Clear();
            {
                const PhysicsSnapshot rsnap = match_manager_->GetRenderSnapshot(1.0f);
                if (rsnap.num_cars > 0) {
                    cameras_[0].Reset(rsnap.cars[0].pos, rsnap.cars[0].orient, rsnap.ball.pos);
                }
            }
            menu_hud_.CloseMenu();
            break;
        case MenuAction::TrainingResetShot:
        case MenuAction::TrainingNextShot:
        case MenuAction::TrainingPrevShot:
        case MenuAction::TrainingRestartPack: {
            TrainingCommand cmd = TrainingCommand::ResetShot;
            if (menu_act == MenuAction::TrainingNextShot) cmd = TrainingCommand::NextShot;
            else if (menu_act == MenuAction::TrainingPrevShot) cmd = TrainingCommand::PrevShot;
            else if (menu_act == MenuAction::TrainingRestartPack) cmd = TrainingCommand::RestartPack;
            if (match_manager_->ExecuteTrainingCommand(cmd)) {
                renderer_.Particles().Clear();
                const PhysicsSnapshot rsnap = match_manager_->GetRenderSnapshot(1.0f);
                if (rsnap.num_cars > 0) {
                    cameras_[0].Reset(rsnap.cars[0].pos, rsnap.cars[0].orient, rsnap.ball.pos);
                }
                prev_training_shot_index_ = match_manager_->State().training.shot_index;
                prev_training_shot_timer_ = match_manager_->State().training.shot_timer;
            }
            menu_hud_.CloseMenu();
            break;
        }
        case MenuAction::ResumeMatch:
            menu_hud_.CloseMenu();
            break;
        case MenuAction::ReturnToMainMenu:
            lan_.Disconnect();
            active_match_is_lan_ = false;
            match_manager_->ResetToMainMenu();
            renderer_.Particles().Clear();
            events_tracker_.Reset();
            frame_events_ = GameEvents{};
            game_feel_.Reset();
            renderer_.SetCarVisualTilts({});
            if (active_match_is_season_) {
                active_match_is_season_ = false;
                menu_hud_.OpenSeasonHub();
            } else {
                menu_hud_.OpenMainMenu();
            }
            break;
        case MenuAction::QuitApp:
            running_ = false;
            break;
        case MenuAction::SettingsChanged:
            ApplySettings();
            break;
        case MenuAction::ExportTemplates: {
            const int exported = DecalManager::ExportAllTemplates(renderer_.Decals().DecalsRoot());
            menu_hud_.SetGarageToast("EXPORTED " + std::to_string(exported) + " TEMPLATES TO decals/templates/");
            break;
        }
        case MenuAction::ReloadDecals: {
            const int loaded = renderer_.Decals().ReloadCustomDecals();
            if (settings_.loadout.custom_decal_name[0] != '\0') {
                const int idx = renderer_.Decals().FindByFilename(settings_.loadout.custom_decal_name.data());
                if (idx >= 0) {
                    settings_.loadout.decal_index = static_cast<int16_t>(idx);
                } else {
                    settings_.loadout.decal_index = 0;
                    settings_.loadout.custom_decal_name.fill('\0');
                }
            } else if (settings_.loadout.decal_index >= renderer_.Decals().Count()) {
                settings_.loadout.decal_index = 0;
            }
            ApplySettings();
            menu_hud_.SetGarageToast("RELOADED " + std::to_string(loaded) + " CUSTOM DECAL(S)");
            break;
        }
        case MenuAction::None:
            break;
        }

        UpdateCursorLock();
#if defined(__ANDROID__)
        swap_and_log_android_perf(match_state.phase, now_counter);
#else
        SDL_GL_SwapWindow(window_);
#endif
    }

    SaveSettingsToDisk();
    return 0;
}

void Application::Shutdown() noexcept {
    running_ = false;
    lan_.Disconnect();
    if (cursor_locked_ || !cursor_visible_ || sdl_initialized_) {
        SDL_SetRelativeMouseMode(SDL_FALSE);
        SDL_ShowCursor(SDL_ENABLE);
        cursor_locked_ = false;
        cursor_visible_ = true;
    }
    for (uint8_t p = 0; p < cfg::MAX_LOCAL_PLAYERS; ++p) {
        GameFeelSystem::ApplyRumble(
            input_.ControllerHandleForPlayer(p, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS)),
            RumbleCommand{});
    }
    menu_hud_.ShutdownGL();
    font_.ShutdownGL();
    renderer_.Shutdown();
    audio_.Shutdown();
    input_.Shutdown();
    match_manager_.reset();

    if (gl_ctx_) {
        SDL_GL_DeleteContext(gl_ctx_);
        gl_ctx_ = nullptr;
    }
    if (window_) {
        SDL_DestroyWindow(window_);
        window_ = nullptr;
    }
    if (sdl_initialized_) {
        SDL_Quit();
        sdl_initialized_ = false;
    }
}

} // namespace rl
