#pragma once

#include "core/types.hpp"

#if defined(__ANDROID__)
#include <SDL.h>
#else
#include <SDL2/SDL.h>
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace rl {

class InputManager {
public:
    static constexpr size_t NUM_BINDABLE_ACTIONS = 14;

    InputManager() noexcept = default;
    ~InputManager();

    InputManager(const InputManager&) = delete;
    InputManager& operator=(const InputManager&) = delete;

    void Initialize() noexcept;
    void Shutdown() noexcept;

    // Call once per SDL event loop frame before ProcessEvent().
    void BeginFrame() noexcept;
    void ProcessEvent(const SDL_Event& ev, InputBindings& bindings) noexcept;

    // Builds CarInput from current keyboard/mouse state + active SDL_GameController.
    [[nodiscard]] CarInput SampleCarInput(const InputBindings& bindings) const noexcept;
    [[nodiscard]] CarInput SamplePlayerInput(uint8_t player_idx,
                                             uint8_t num_local_players,
                                             const InputBindings& bindings) const noexcept;

    // Edge-triggered actions
    [[nodiscard]] bool ConsumeBallCamToggle() noexcept;
    [[nodiscard]] bool ConsumePlayerBallCamToggle(uint8_t player_idx, uint8_t num_local_players = 1) noexcept;
    [[nodiscard]] bool ConsumePauseToggle() noexcept;
    [[nodiscard]] bool ConsumeSkipReplay() noexcept;
    [[nodiscard]] FreePlayCommand ConsumeFreePlayCommand() noexcept;
    [[nodiscard]] TrainingCommand ConsumeTrainingCommand() noexcept;

    // Scoreboard hold state (TAB / optional controller Back)
    [[nodiscard]] bool IsScoreboardHeld() const noexcept { return !capturing_rebind_ && scoreboard_held_; }
    void SetScoreboardHeld(bool held) noexcept { scoreboard_held_ = held; }
    void SetScoreboardPadEnabled(bool enabled) noexcept { scoreboard_pad_enabled_ = enabled; }

    // Interactive key/mouse rebinding capture
    void BeginRebind(size_t action_index) noexcept;
    void CancelRebind() noexcept;
    [[nodiscard]] bool IsCapturingRebind() const noexcept { return capturing_rebind_; }
    [[nodiscard]] size_t RebindActionIndex() const noexcept { return rebind_action_idx_; }

    // Menu UI input helpers
    struct PlayerMenuInput {
        bool up = false;
        bool down = false;
        bool left = false;
        bool right = false;
        bool confirm = false;
        bool back = false;
    };
    [[nodiscard]] int MouseX() const noexcept { return mouse_x_; }
    [[nodiscard]] int MouseY() const noexcept { return mouse_y_; }
    [[nodiscard]] bool ConsumeLeftClick(int& out_x, int& out_y) noexcept;
    [[nodiscard]] bool ConsumeMenuUp() noexcept;
    [[nodiscard]] bool ConsumeMenuDown() noexcept;
    [[nodiscard]] bool ConsumeMenuLeft() noexcept;
    [[nodiscard]] bool ConsumeMenuRight() noexcept;
    [[nodiscard]] bool ConsumeMenuConfirm() noexcept;
    [[nodiscard]] bool ConsumeMenuBack() noexcept;
    [[nodiscard]] PlayerMenuInput ConsumePlayerMenuInput(uint8_t player_idx, uint8_t num_local_players) noexcept;
    [[nodiscard]] bool HasController() const noexcept { return ConnectedControllerCount() > 0; }
#if defined(__ANDROID__)
    struct TouchLayout {
        float stick_cx = 0.0f, stick_cy = 0.0f, stick_r = 0.0f;
        float boost_cx = 0.0f, boost_cy = 0.0f, boost_r = 0.0f;
        float jump_cx  = 0.0f, jump_cy  = 0.0f, jump_r  = 0.0f;
        float slide_cx = 0.0f, slide_cy = 0.0f, slide_r = 0.0f;
        float cam_cx   = 0.0f, cam_cy   = 0.0f, cam_w   = 0.0f, cam_h   = 0.0f;
        float pause_cx = 0.0f, pause_cy = 0.0f, pause_w = 0.0f, pause_h = 0.0f;
    };
    static TouchLayout ComputeTouchLayout(int win_w, int win_h) noexcept;
    struct TouchOverlayState {
        bool stick_active = false;
        float stick_origin_x = 0.0f;
        float stick_origin_y = 0.0f;
        float stick_x = 0.0f;
        float stick_y = 0.0f;
        bool boost_down = false;
        bool jump_down = false;
        bool slide_down = false;
        bool cam_down = false;
        bool pause_down = false;
    };
    void SetTouchControlsEnabled(bool enabled) noexcept { touch_controls_enabled_ = enabled; }
    void SetTouchWindowSize(int w, int h) noexcept { touch_win_w_ = (w > 1 ? w : 1); touch_win_h_ = (h > 1 ? h : 1); }
    [[nodiscard]] const TouchOverlayState& GetTouchOverlayState() const noexcept { return touch_state_; }
#endif
    [[nodiscard]] int ConnectedControllerCount() const noexcept;
    [[nodiscard]] ControllerType ActiveControllerType() const noexcept;
    [[nodiscard]] ControllerType ControllerTypeForPlayer(uint8_t player_idx, uint8_t num_local_players = 1) const noexcept;
    [[nodiscard]] SDL_GameController* ControllerHandleForPlayer(uint8_t player_idx, uint8_t num_local_players) const noexcept;
    [[nodiscard]] const char* InputSourceLabel(uint8_t player_idx, uint8_t num_local_players) const noexcept;
    [[nodiscard]] const CarInput& LastPlayer1Input() const noexcept { return last_p1_input_; }
    [[nodiscard]] bool LastInputWasGamepad() const noexcept { return HasController() && last_input_gamepad_; }
    [[nodiscard]] static const char* ControllerTypeName(ControllerType type) noexcept;
    [[nodiscard]] static ControllerType DetectControllerTypeFromName(const char* name) noexcept;

    // Pure input-assignment mapping helper (usable in headless tests)
    static void ResolveInputMapping(uint8_t player_idx,
                                    uint8_t num_local_players,
                                    int connected_pads,
                                    int& out_pad_slot,
                                    bool& out_uses_kb_p1,
                                    bool& out_uses_kb_p2) noexcept;

    // Pure helpers (usable in headless tests without SDL window)
    static ControlBind* GetBindSlot(InputBindings& bindings, size_t action_index) noexcept;
    static const ControlBind* GetBindSlot(const InputBindings& bindings, size_t action_index) noexcept;
    static const char* GetActionName(size_t action_index) noexcept;
    static std::string FormatControlBind(const ControlBind& bind);
    static bool AreBindingsValid(const InputBindings& bindings) noexcept;

private:
    struct PadSlot {
        SDL_GameController* handle = nullptr;
        SDL_JoystickID instance_id = -1;
        ControllerType type = ControllerType::None;
        bool ball_cam_edge = false;
        bool prev_ball_cam_down = false;
        bool prev_pause_down = false;
        bool prev_skip_down = false;
        PlayerMenuInput menu_edges{};
        bool prev_stick_up = false;
        bool prev_stick_down = false;
        bool prev_stick_left = false;
        bool prev_stick_right = false;
        std::array<Uint32, 4> nav_hold_start_ms{};
        std::array<Uint32, 4> nav_last_rep_ms{};
        std::array<bool, 4> prev_nav_dir{};
    };

    void OpenAvailableControllers() noexcept;
    bool OpenControllerAtDeviceIndex(int device_idx) noexcept;
    [[nodiscard]] const PadSlot* FindActivePad(int logical_idx) const noexcept;
    [[nodiscard]] PadSlot* FindActivePad(int logical_idx) noexcept;
    [[nodiscard]] CarInput SampleKeyboardP1(const InputBindings& bindings,
                                            const Uint8* key_state, int num_keys,
                                            Uint32 mouse_mask) const noexcept;
    [[nodiscard]] CarInput SampleKeyboardP2(const Uint8* key_state, int num_keys) const noexcept;
    void MergeGamepadInput(SDL_GameController* pad, CarInput& out) const noexcept;
    bool IsBindDown(const ControlBind& bind, const Uint8* key_state, int num_keys, Uint32 mouse_mask) const noexcept;
    static float ApplyDeadzone(Sint16 raw, float deadzone = 0.14f) noexcept;
    static ControllerType DetectSdlControllerType(SDL_GameController* pad) noexcept;

    std::array<PadSlot, cfg::MAX_LOCAL_PLAYERS> pads_{};
    bool last_input_gamepad_ = false;

    bool kb_p1_ball_cam_edge_ = false;
    bool kb_p2_ball_cam_edge_ = false;
    bool pause_edge_ = false;
    bool skip_replay_edge_ = false;
    bool prev_kb_p1_ball_cam_down_ = false;
    bool prev_kb_p2_ball_cam_down_ = false;
    bool prev_pause_down_ = false;
    bool prev_skip_replay_down_ = false;

    bool capturing_rebind_ = false;
    size_t rebind_action_idx_ = 0;

    int mouse_x_ = 0;
    int mouse_y_ = 0;
    bool mouse_left_clicked_ = false;
    int click_x_ = 0;
    int click_y_ = 0;

    bool menu_up_edge_ = false;
    bool menu_down_edge_ = false;
    bool menu_left_edge_ = false;
    bool menu_right_edge_ = false;
    bool menu_confirm_edge_ = false;
    bool menu_back_edge_ = false;
    PlayerMenuInput kb_p1_menu_{};
    PlayerMenuInput kb_p2_menu_{};
    bool prev_stick_up_ = false;
    bool prev_stick_down_ = false;
    bool prev_stick_left_ = false;
    bool prev_stick_right_ = false;

    FreePlayCommand freeplay_cmd_edge_ = FreePlayCommand::None;
    TrainingCommand training_cmd_edge_ = TrainingCommand::None;
    bool scoreboard_held_ = false;
    bool scoreboard_pad_enabled_ = true;
    bool prev_fp_reset_down_ = false;
    bool prev_fp_up_down_ = false;
    bool prev_fp_right_down_ = false;
    bool prev_fp_down_down_ = false;
    bool prev_fp_left_down_ = false;
    mutable CarInput last_p1_input_{};

#if defined(__ANDROID__)
    struct TouchFinger {
        SDL_FingerID id = 0;
        float x = 0.0f;
        float y = 0.0f;
        bool active = false;
    };
    std::array<TouchFinger, 8> touch_fingers_{};
    bool touch_controls_enabled_ = false;
    int touch_win_w_ = 1280;
    int touch_win_h_ = 800;
    SDL_FingerID stick_finger_id_ = -1;
    bool stick_finger_active_ = false;
    bool prev_touch_cam_down_ = false;
    bool prev_touch_pause_down_ = false;
    TouchOverlayState touch_state_{};
    void UpdateTouchState() noexcept;
#endif
};

} // namespace rl
