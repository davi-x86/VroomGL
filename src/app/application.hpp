#pragma once

#include "audio/synth_audio.hpp"
#include "core/game_events.hpp"
#include "core/types.hpp"
#include "game/season_mode.hpp"
#include "input/input_manager.hpp"
#include "net/lan_session.hpp"
#include "render/camera.hpp"
#include "render/game_feel.hpp"
#include "render/gl_loader.hpp"
#include "render/renderer.hpp"
#include "ui/bitmap_font.hpp"
#include "ui/menu_hud.hpp"

#include <memory>
#include <string>

namespace rl {

class MatchManager;

class Application {
public:
    Application();
    ~Application();

    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    bool Initialize(int width = 1280, int height = 720);
    int Run();
    void Shutdown() noexcept;

    // Pure serialization helpers (usable in headless tests)
    static std::string SerializeSettings(const UserSettings& s);
    static bool DeserializeSettings(const std::string& text, UserSettings& out);
    static bool SaveSettingsToFile(const std::string& path, const UserSettings& s);
    static bool LoadSettingsFromFile(const std::string& path, UserSettings& out);
    void SetSettingsPath(std::string path);

    // Pure cursor-lock & visibility policy helpers (usable in headless tests)
    struct CursorControlState {
        bool locked = false;
        bool visible = true;
        constexpr bool operator==(const CursorControlState&) const noexcept = default;
    };
    [[nodiscard]] static bool ShouldLockMouseCursor(bool window_focused,
                                                    bool menu_open,
                                                    MatchPhase phase) noexcept;
    [[nodiscard]] static CursorControlState ComputeCursorState(bool window_focused,
                                                               bool menu_open,
                                                               MatchPhase phase,
                                                               bool using_gamepad_ui) noexcept;
    [[nodiscard]] static bool ShouldRevealCursorOnMouseMotion(int dx, int dy,
                                                              int& accum_px,
                                                              int threshold_px = 4) noexcept;

private:
    void ApplySettings();
    void UpdateCursorLock() noexcept;
    void StartNewMatch();
    void StartLanHostMatch();
    void StartSeasonMatch();
    void StartFreePlay();
    void StartTrainingPack(TrainingPackCategory cat);
    void LoadSettingsFromDisk();
    void SaveSettingsToDisk() const;
    void LoadSeasonFromDisk();
    void SaveSeasonToDisk() const;

    SDL_Window* window_ = nullptr;
    SDL_GLContext gl_ctx_ = nullptr;
    bool sdl_initialized_ = false;
    bool running_ = false;
    bool window_focused_ = true;
    bool cursor_locked_ = false;
    bool cursor_visible_ = true;
    bool using_gamepad_ui_ = false;
    int mouse_reveal_accum_px_ = 0;
    int suppress_motion_frames_ = 0;

    int win_w_ = 1280;
    int win_h_ = 720;

    UserSettings settings_{};
    std::array<Camera, cfg::MAX_LOCAL_PLAYERS> cameras_{};
    Renderer renderer_{};
    BitmapFont font_{};
    SynthAudio audio_{};
    InputManager input_{};
    MenuHud menu_hud_{};
    LanSession lan_{};
    std::unique_ptr<MatchManager> match_manager_;
    GameEventsTracker events_tracker_{};
    GameEvents frame_events_{};
    GameFeelSystem game_feel_{};

    double accumulator_ = 0.0;
    float total_time_ = 0.0f;
    float fps_smooth_ = 60.0f;
    float frame_ms_smooth_ = 16.67f;
    MatchPhase last_phase_ = MatchPhase::MainMenu;
    std::string settings_path_ = "settings.cfg";
    std::string season_path_ = "season.cfg";
    SeasonState season_{};
    bool active_match_is_season_ = false;
    bool active_match_is_lan_ = false;
    float lan_snap_accum_ = 0.0f;
    float lan_client_input_accum_ = 0.0f;
    bool season_result_recorded_ = false;
    uint8_t prev_training_shot_index_ = 0;
    float prev_training_shot_timer_ = 0.0f;
    bool replay_goal_fx_fired_ = false;
    bool replay_director_cam_ = false;
    int spectator_cam_mode_ = -1; // -1 = Director Cam, 0..num_cars-1 = Follow Car

    struct FreeplayCheckpoint {
        bool valid = false;
        Vec3 car_pos{};
        Quat car_orient = Quat::Identity();
        Vec3 car_vel{};
        Vec3 car_ang_vel{};
        float car_boost = 100.0f;
        Vec3 ball_pos{};
        Vec3 ball_vel{};
        Vec3 ball_ang_vel{};
    } fp_checkpoint_{};
    bool prev_fp_save_ = false;
    bool prev_fp_load_ = false;
    bool prev_fp_hitbox_ = false;
    bool prev_fp_traj_ = false;
};

} // namespace rl
