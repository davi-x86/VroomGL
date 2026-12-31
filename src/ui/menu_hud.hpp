#pragma once

#include "core/cosmetics.hpp"
#include "core/types.hpp"
#include "game/season_mode.hpp"
#include "input/input_manager.hpp"
#include "net/lan_session.hpp"
#include "render/camera.hpp"
#include "render/decal_manager.hpp"
#include "ui/bitmap_font.hpp"
#include "ui/sdf_ui.hpp"

#include <string>
#include <vector>

namespace rl {

class SynthAudio;
enum class UiSound : uint8_t;

enum class MenuScreen : uint8_t {
    None = 0,
    MainHome = 1,
    PlaySetup = 2,
    Options = 3,
    PauseMenu = 4,
    Controls = 5,
    Garage = 6,
    TrainingHub = 7,
    FreePlaySetup = 8,
    Credits = 9,
    PlayHub = 10,
    LocalPartySetup = 11,
    ArcadeHub = 12,
    SeasonHub = 13,
    PreMatchCarBuilder = 14,
    LanLobby = 15
};

enum class MenuAction : uint8_t {
    None = 0,
    StartMatch = 1,
    ResumeMatch = 2,
    RestartMatch = 3,
    ReturnToMainMenu = 4,
    QuitApp = 5,
    SettingsChanged = 6,
    ExportTemplates = 7,
    ReloadDecals = 8,
    StartFreePlay = 9,
    ResetFreePlayShot = 10,
    StartStrikerPack = 11,
    StartGoaliePack = 12,
    StartAerialPack = 13,
    TrainingResetShot = 14,
    TrainingNextShot = 15,
    TrainingPrevShot = 16,
    TrainingRestartPack = 17,
    StartSeasonMatch = 18,
    SeasonChanged = 19,
    StartLanMatch = 20,
    LanDisconnect = 21,
    StartAirDribblePack = 22
};

enum class MatchOverAction : uint8_t {
    None = 0,
    Rematch = 1,
    PlayHub = 2,
    SeasonTable = 3
};

class MenuHud {
public:
    static constexpr float kPreMatchBuilderDurationSec = 60.0f;
    static constexpr int kBuilderNumRows = 7; // 0=Body, 1=Primary, 2=Accent, 3=Wheels, 4=Boost, 5=Decal, 6=READY

    struct UiRect {
        float x = 0.0f;
        float y = 0.0f;
        float w = 0.0f;
        float h = 0.0f;
        [[nodiscard]] constexpr bool Contains(float px, float py) const noexcept {
            return px >= x && px <= (x + w) && py >= y && py <= (y + h);
        }
    };

    MenuHud() noexcept = default;
    ~MenuHud();

    void ShutdownGL() noexcept;

    void OpenMainMenu() noexcept;
    void OpenPauseMenu() noexcept;
    void OpenGarage(MenuScreen return_to = MenuScreen::MainHome) noexcept;
    void OpenPlayHub() noexcept;
    void OpenSeasonHub() noexcept;
    void OpenLanLobby() noexcept;
    void StartLoadingScreen(ArenaTheme theme, GameMode mode, uint8_t team_size,
                            uint8_t local_players, bool is_season = false,
                            uint8_t season_round = 0) noexcept;
    [[nodiscard]] bool IsLoading() const noexcept { return loading_active_; }
    void DrawLoadingScreen(BitmapFont& font, int win_w, int win_h, float dt) noexcept;
    void OpenPreMatchCarBuilder(uint8_t num_players,
                                LocalTeamSplit split,
                                uint8_t team_size,
                                bool is_season,
                                MenuScreen return_to = MenuScreen::PlaySetup) noexcept;
    void HandleBackPressed(bool in_active_match) noexcept;
    void CloseMenu() noexcept;
    void SetMatchOverSeasonMode(bool is_season) noexcept { matchover_is_season_ = is_season; }
    [[nodiscard]] MatchOverAction PollMatchOverAction() noexcept {
        const MatchOverAction a = pending_matchover_action_;
        pending_matchover_action_ = MatchOverAction::None;
        return a;
    }

    [[nodiscard]] bool IsMenuOpen() const noexcept { return screen_ != MenuScreen::None; }
    [[nodiscard]] MenuScreen CurrentScreen() const noexcept { return screen_; }
    [[nodiscard]] Team GaragePreviewTeam() const noexcept { return garage_preview_team_; }
    [[nodiscard]] bool GaragePreviewBoost() const noexcept { return garage_preview_boost_; }
    [[nodiscard]] float PreMatchBuilderTimeRemaining() const noexcept { return builder_timer_; }
    [[nodiscard]] bool IsPreMatchPlayerReady(uint8_t player_idx) const noexcept {
        return (player_idx < cfg::MAX_LOCAL_PLAYERS) && builder_ready_[player_idx];
    }
    [[nodiscard]] uint8_t PreMatchBuilderNumPlayers() const noexcept { return builder_num_players_; }
    [[nodiscard]] Team PreMatchBuilderPlayerTeam(uint8_t player_idx) const noexcept {
        return (player_idx < cfg::MAX_LOCAL_PLAYERS) ? builder_teams_[player_idx] : Team::Blue;
    }
    void SetGarageToast(const std::string& msg, float duration_sec = 3.5f);

    // Pure headless step for the 60s Pre-Match Car Builder (used by UI and unit tests)
    MenuAction StepPreMatchBuilderHeadless(
        float dt,
        const std::array<InputManager::PlayerMenuInput, cfg::MAX_LOCAL_PLAYERS>& inputs,
        UserSettings& settings,
        int decal_count = static_cast<int>(cosmetics::NUM_BUILTIN_DECALS)) noexcept;

    // Pure responsive layout helpers (used by UI and layout unit tests)
    [[nodiscard]] static std::array<UiRect, 6> ComputePlayHubCardRects(int win_w, int win_h) noexcept;
    [[nodiscard]] static std::array<UiRect, cfg::MAX_LOCAL_PLAYERS> ComputeBuilderPanelRects(
        int win_w, int win_h, uint8_t num_players) noexcept;
    [[nodiscard]] static std::array<ViewportRect, cfg::MAX_LOCAL_PLAYERS> ComputeBuilderPreviewViewports(
        int win_w, int win_h, uint8_t num_players) noexcept;

    MenuAction UpdateAndDrawMenu(BitmapFont& font,
                                 int win_w, int win_h,
                                 InputManager& input,
                                 UserSettings& settings,
                                 const MatchConfig& current_match_cfg,
                                 const MatchState& current_match_state,
                                 const DecalManager* decals = nullptr,
                                 float dt = 1.0f / 60.0f,
                                 SynthAudio* audio = nullptr,
                                 SeasonState* season = nullptr,
                                 LanSession* lan = nullptr);

    void DrawNameplates(BitmapFont& font,
                        int win_w, int win_h,
                        const PhysicsSnapshot& snap,
                        const MatchState& match,
                        const Camera& cam,
                        uint8_t human_car_id = 0,
                        const ViewportRect* viewport = nullptr);

    void DrawSplitScreenDividers(BitmapFont& font,
                                 int win_w, int win_h,
                                 uint8_t num_players,
                                 SplitScreenLayout layout);

    void DrawSplitScreenPlayerHud(BitmapFont& font,
                                  const ViewportRect& vp,
                                  const PhysicsSnapshot& snap,
                                  const MatchState& match,
                                  const MatchConfig& cfg,
                                  bool ball_cam,
                                  uint8_t player_idx,
                                  uint8_t car_id,
                                  uint8_t num_local_players,
                                  InputManager* input = nullptr);

    // Returns true if the on-screen Skip Replay button was clicked this frame.
    bool DrawHud(BitmapFont& font,
                 int win_w, int win_h,
                 const PhysicsSnapshot& snap,
                 const MatchState& match,
                 const MatchConfig& cfg,
                 bool ball_cam,
                 float fps,
                 float frame_ms,
                 uint8_t human_car_id = 0,
                 InputManager* input = nullptr,
                 float time_sec = 0.0f,
                 bool draw_local_car_hud = true);

#if defined(__ANDROID__)
    void DrawTouchControls(BitmapFont& font,
                           int win_w, int win_h,
                           const InputManager::TouchOverlayState& ts,
                           bool ball_cam_active) noexcept;
#endif

    static const char* CarDisplayName(const MatchState& match, int8_t car_id) noexcept;
    static std::vector<ScoreboardRow> BuildScoreboardRows(const PhysicsSnapshot& snap,
                                                          const MatchState& match);

    static const char* ModeName(GameMode m) noexcept;
    static const char* SplitLayoutName(uint8_t num_players, SplitScreenLayout layout) noexcept;
    static const char* LocalTeamSplitName(LocalTeamSplit split) noexcept;
    static const char* TrainingBoostModeName(TrainingBoostMode m) noexcept;
    static const char* DifficultyName(BotDifficulty d) noexcept;
    static const char* RumbleItemName(RumbleItem item) noexcept;
    static const char* RumbleItemShort(RumbleItem item) noexcept;

private:
    using Rect = UiRect;

    MenuAction HandlePreMatchCarBuilderMenu(BitmapFont& font, int win_w, int win_h,
                                            InputManager& input, UserSettings& settings,
                                            const DecalManager* decals, float dt);
    void ApplyBuilderRowDelta(uint8_t player_idx, int row, int delta,
                              UserSettings& settings, const DecalManager* decals,
                              int decal_count) noexcept;
    [[nodiscard]] bool AllBuilderPlayersReady() const noexcept;

    MenuAction HandleMainHomeMenu(BitmapFont& font, int win_w, int win_h,
                                  InputManager& input, UserSettings& settings,
                                  const DecalManager* decals);
    MenuAction HandleTrainingHubMenu(BitmapFont& font, int win_w, int win_h,
                                     InputManager& input, UserSettings& settings,
                                     const DecalManager* decals);
    MenuAction HandleFreePlaySetupMenu(BitmapFont& font, int win_w, int win_h,
                                       InputManager& input, UserSettings& settings,
                                       const DecalManager* decals);
    MenuAction HandlePlayHubMenu(BitmapFont& font, int win_w, int win_h,
                                 InputManager& input, UserSettings& settings,
                                 const DecalManager* decals, const SeasonState* season);
    MenuAction HandleLocalPartyMenu(BitmapFont& font, int win_w, int win_h,
                                    InputManager& input, UserSettings& settings);
    MenuAction HandleArcadeHubMenu(BitmapFont& font, int win_w, int win_h,
                                   InputManager& input, UserSettings& settings);
    MenuAction HandleSeasonHubMenu(BitmapFont& font, int win_w, int win_h,
                                   InputManager& input, UserSettings& settings,
                                   SeasonState* season);
    MenuAction HandleLanLobbyMenu(BitmapFont& font, int win_w, int win_h,
                                  InputManager& input, UserSettings& settings,
                                  LanSession* lan);
    MenuAction HandlePlaySetupMenu(BitmapFont& font, int win_w, int win_h,
                                   InputManager& input, UserSettings& settings);
    MenuAction HandleOptionsMenu(BitmapFont& font, int win_w, int win_h,
                                 InputManager& input, UserSettings& settings);
    MenuAction HandlePauseMenu(BitmapFont& font, int win_w, int win_h,
                               InputManager& input, UserSettings& settings,
                               const MatchConfig& match_cfg, const MatchState& match_state);
    MenuAction HandleControlsMenu(BitmapFont& font, int win_w, int win_h,
                                  InputManager& input, UserSettings& settings);
    MenuAction HandleGarageMenu(BitmapFont& font, int win_w, int win_h,
                                InputManager& input, UserSettings& settings,
                                const DecalManager* decals, float dt);
    MenuAction HandleCreditsMenu(BitmapFont& font, int win_w, int win_h,
                                 InputManager& input, UserSettings& settings,
                                 const DecalManager* decals);

    void DrawMainTitleAndCarBadge(BitmapFont& font, float w, float h,
                                  const UserSettings& settings, const DecalManager* decals,
                                  bool show_team_toggle_hint, int click_x, int click_y,
                                  bool clicked, float mx, float my);
    void DrawFooterBar(BitmapFont& font, float w, float h, const char* hint_left);
    void PlayUiSfx(UiSound sound) const noexcept;

    MenuScreen screen_ = MenuScreen::MainHome;
    MenuScreen options_return_screen_ = MenuScreen::MainHome;
    MenuScreen controls_return_screen_ = MenuScreen::Options;
    MenuScreen garage_return_screen_ = MenuScreen::MainHome;
    MenuScreen training_return_screen_ = MenuScreen::MainHome;
    MenuScreen freeplay_return_screen_ = MenuScreen::TrainingHub;
    MenuScreen builder_return_screen_ = MenuScreen::PlaySetup;
    bool builder_is_season_ = false;
    uint8_t builder_num_players_ = 2;
    uint8_t builder_team_size_ = 1;
    LocalTeamSplit builder_team_split_ = LocalTeamSplit::Versus;
    float builder_timer_ = kPreMatchBuilderDurationSec;
    std::array<Team, cfg::MAX_LOCAL_PLAYERS> builder_teams_{Team::Blue, Team::Orange, Team::Blue, Team::Orange};
    std::array<int, cfg::MAX_LOCAL_PLAYERS> builder_selected_row_{0, 0, 0, 0};
    std::array<bool, cfg::MAX_LOCAL_PLAYERS> builder_ready_{false, false, false, false};
    Team garage_preview_team_ = Team::Blue;
    bool garage_preview_boost_ = false;
    bool show_more_options_ = false;
    bool season_creating_new_ = false;
    uint8_t season_draft_teams_ = 6;
    uint8_t season_draft_team_size_ = 2;
    uint8_t season_draft_players_ = 1;
    bool lan_tab_join_ = false;
    std::array<uint8_t, 4> lan_manual_ip_{192, 168, 1, 100};
    int lan_manual_octet_ = 3;
    std::string garage_toast_;
    float garage_toast_timer_ = 0.0f;
    float anim_time_ = 0.0f;
    float screen_fade_ = 1.0f;
    float last_dt_ = 1.0f / 60.0f;
    std::array<float, 6> home_slide_t_{};
    bool loading_active_ = false;
    float loading_timer_ = 0.0f;
    ArenaTheme loading_theme_ = ArenaTheme::DFHStadium;
    GameMode loading_mode_ = GameMode::Soccar;
    uint8_t loading_team_size_ = 1u;
    uint8_t loading_local_players_ = 1u;
    bool loading_is_season_ = false;
    uint8_t loading_season_round_ = 0u;
    uint8_t loading_tip_idx_ = 0u;
    float last_mx_ = -1.0f;
    float last_my_ = -1.0f;
    int selected_row_ = 0;
    ControllerType active_controller_type_ = ControllerType::None;
    SynthAudio* ui_audio_ = nullptr;

    SdfUiRenderer sdf_ui_;
    float hud_last_time_sec_ = -1.0f;
    MatchPhase hud_prev_phase_ = MatchPhase::MainMenu;
    int hud_prev_countdown_ = -1;
    float countdown_anim_t_ = 1.0f;
    float go_banner_timer_ = 0.0f;
    float goal_banner_t_ = 1.0f;
    float last10_anim_t_ = 0.0f;
    bool matchover_is_season_ = false;
    int matchover_selected_ = 0;
    MatchOverAction pending_matchover_action_ = MatchOverAction::None;
};

} // namespace rl
