#include "input/input_manager.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace rl {

ControllerType InputManager::DetectControllerTypeFromName(const char* name) noexcept {
    if (!name || name[0] == '\0') {
        return ControllerType::Xbox;
    }
    std::string lower;
    for (const char* p = name; *p != '\0'; ++p) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    if (lower.find("playstation") != std::string::npos ||
        lower.find("dualshock") != std::string::npos ||
        lower.find("dualsense") != std::string::npos ||
        lower.find("sony") != std::string::npos ||
        lower.find("ps3") != std::string::npos ||
        lower.find("ps4") != std::string::npos ||
        lower.find("ps5") != std::string::npos) {
        return ControllerType::PlayStation;
    }
    if (lower.find("nintendo") != std::string::npos ||
        lower.find("switch") != std::string::npos ||
        lower.find("joy-con") != std::string::npos ||
        lower.find("joycon") != std::string::npos ||
        lower.find("pro controller") != std::string::npos ||
        lower.find("wii") != std::string::npos) {
        return ControllerType::Nintendo;
    }
    return ControllerType::Xbox;
}

const char* InputManager::ControllerTypeName(ControllerType type) noexcept {
    switch (type) {
    case ControllerType::Xbox:        return "XBOX";
    case ControllerType::PlayStation: return "PLAYSTATION";
    case ControllerType::Nintendo:    return "NINTENDO";
    case ControllerType::None:        return "KEYBOARD / MOUSE";
    }
    return "KEYBOARD / MOUSE";
}

InputManager::~InputManager() {
    Shutdown();
}

ControllerType InputManager::DetectSdlControllerType(SDL_GameController* pad) noexcept {
    if (!pad) {
        return ControllerType::None;
    }
    const SDL_GameControllerType sdl_type = SDL_GameControllerGetType(pad);
    switch (sdl_type) {
    case SDL_CONTROLLER_TYPE_PS3:
    case SDL_CONTROLLER_TYPE_PS4:
    case SDL_CONTROLLER_TYPE_PS5:
        return ControllerType::PlayStation;
    case SDL_CONTROLLER_TYPE_NINTENDO_SWITCH_PRO:
#if SDL_VERSION_ATLEAST(2, 24, 0)
    case SDL_CONTROLLER_TYPE_NINTENDO_SWITCH_JOYCON_LEFT:
    case SDL_CONTROLLER_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT:
    case SDL_CONTROLLER_TYPE_NINTENDO_SWITCH_JOYCON_PAIR:
#endif
        return ControllerType::Nintendo;
    case SDL_CONTROLLER_TYPE_XBOX360:
    case SDL_CONTROLLER_TYPE_XBOXONE:
        return ControllerType::Xbox;
    default:
        return DetectControllerTypeFromName(SDL_GameControllerName(pad));
    }
}

void InputManager::Initialize() noexcept {
    // Use physical button positions consistently across Xbox, PlayStation, and Nintendo controllers
    // (DirectInput legacy API is intentionally deferred for a future phase).
    SDL_SetHint(SDL_HINT_GAMECONTROLLER_USE_BUTTON_LABELS, "0");
    if ((SDL_WasInit(SDL_INIT_GAMECONTROLLER) & SDL_INIT_GAMECONTROLLER) == 0) {
        SDL_InitSubSystem(SDL_INIT_GAMECONTROLLER);
    }
    OpenAvailableControllers();
}

void InputManager::Shutdown() noexcept {
    for (auto& pad : pads_) {
        if (pad.handle) {
            SDL_GameControllerClose(pad.handle);
        }
        pad = PadSlot{};
    }
    last_input_gamepad_ = false;
}

bool InputManager::OpenControllerAtDeviceIndex(int device_idx) noexcept {
    if (!SDL_IsGameController(device_idx)) {
        return false;
    }
    const SDL_JoystickID inst_id = SDL_JoystickGetDeviceInstanceID(device_idx);
    if (inst_id >= 0) {
        for (const auto& pad : pads_) {
            if (pad.handle && pad.instance_id == inst_id) {
                return false; // Already open
            }
        }
    }
    for (auto& pad : pads_) {
        if (!pad.handle) {
            SDL_GameController* opened = SDL_GameControllerOpen(device_idx);
            if (!opened) {
                return false;
            }
            SDL_Joystick* joy = SDL_GameControllerGetJoystick(opened);
            pad = PadSlot{};
            pad.handle = opened;
            pad.instance_id = joy ? SDL_JoystickInstanceID(joy) : -1;
            pad.type = DetectSdlControllerType(opened);
            return true;
        }
    }
    return false;
}

void InputManager::OpenAvailableControllers() noexcept {
    const int num_joysticks = SDL_NumJoysticks();
    for (int i = 0; i < num_joysticks; ++i) {
        (void)OpenControllerAtDeviceIndex(i);
    }
}

int InputManager::ConnectedControllerCount() const noexcept {
    int count = 0;
    for (const auto& pad : pads_) {
        if (pad.handle != nullptr) {
            ++count;
        }
    }
    return count;
}

const InputManager::PadSlot* InputManager::FindActivePad(int logical_idx) const noexcept {
    if (logical_idx < 0) {
        return nullptr;
    }
    int seen = 0;
    for (const auto& pad : pads_) {
        if (pad.handle != nullptr) {
            if (seen == logical_idx) {
                return &pad;
            }
            ++seen;
        }
    }
    return nullptr;
}

InputManager::PadSlot* InputManager::FindActivePad(int logical_idx) noexcept {
    return const_cast<PadSlot*>(static_cast<const InputManager*>(this)->FindActivePad(logical_idx));
}

ControllerType InputManager::ActiveControllerType() const noexcept {
    const PadSlot* p0 = FindActivePad(0);
    return p0 ? p0->type : ControllerType::None;
}

void InputManager::ResolveInputMapping(uint8_t player_idx,
                                       uint8_t num_local_players,
                                       int connected_pads,
                                       int& out_pad_slot,
                                       bool& out_uses_kb_p1,
                                       bool& out_uses_kb_p2) noexcept {
    out_pad_slot = -1;
    out_uses_kb_p1 = false;
    out_uses_kb_p2 = false;
    if (player_idx >= cfg::MAX_LOCAL_PLAYERS) {
        return;
    }
    const int n_pads = std::max(0, connected_pads);
    if (num_local_players <= 1u) {
        if (player_idx == 0u) {
            out_uses_kb_p1 = true;
            out_pad_slot = (n_pads > 0) ? 0 : -1;
        }
        return;
    }

    if (n_pads >= static_cast<int>(num_local_players)) {
        out_pad_slot = static_cast<int>(player_idx);
        if (player_idx == 0u) {
            out_uses_kb_p1 = true;
        }
    } else {
        if (player_idx == 0u) {
            out_uses_kb_p1 = true;
        } else {
            const int pad_idx = static_cast<int>(player_idx) - 1;
            if (pad_idx < n_pads) {
                out_pad_slot = pad_idx;
            } else if (pad_idx == n_pads) {
                out_uses_kb_p2 = true;
            }
        }
    }
}

ControllerType InputManager::ControllerTypeForPlayer(uint8_t player_idx, uint8_t num_local_players) const noexcept {
    int pad_slot = -1;
    bool kb1 = false;
    bool kb2 = false;
    ResolveInputMapping(player_idx, num_local_players, ConnectedControllerCount(), pad_slot, kb1, kb2);
    const PadSlot* pad = FindActivePad(pad_slot);
    return pad ? pad->type : ControllerType::None;
}

SDL_GameController* InputManager::ControllerHandleForPlayer(uint8_t player_idx,
                                                              uint8_t num_local_players) const noexcept {
    int pad_slot = -1;
    bool kb1 = false;
    bool kb2 = false;
    ResolveInputMapping(player_idx, num_local_players, ConnectedControllerCount(), pad_slot, kb1, kb2);
    const PadSlot* pad = FindActivePad(pad_slot);
    return pad ? pad->handle : nullptr;
}

const char* InputManager::InputSourceLabel(uint8_t player_idx, uint8_t num_local_players) const noexcept {
    int pad_slot = -1;
    bool kb1 = false;
    bool kb2 = false;
    ResolveInputMapping(player_idx, num_local_players, ConnectedControllerCount(), pad_slot, kb1, kb2);
    if (kb1 && pad_slot >= 0) return "KB+PAD1";
    if (kb1) return "WASD";
    if (kb2) return "ARROWS";
    switch (pad_slot) {
    case 0: return "PAD 1";
    case 1: return "PAD 2";
    case 2: return "PAD 3";
    case 3: return "PAD 4";
    default: return "NO PAD";
    }
}

void InputManager::BeginFrame() noexcept {
    mouse_left_clicked_ = false;
    menu_up_edge_ = false;
    menu_down_edge_ = false;
    menu_left_edge_ = false;
    menu_right_edge_ = false;
    menu_confirm_edge_ = false;
    menu_back_edge_ = false;
    kb_p1_menu_ = PlayerMenuInput{};
    kb_p2_menu_ = PlayerMenuInput{};
    freeplay_cmd_edge_ = FreePlayCommand::None;
    training_cmd_edge_ = TrainingCommand::None;
    SDL_GetMouseState(&mouse_x_, &mouse_y_);

    int num_keys = 0;
    const Uint8* key_state = SDL_GetKeyboardState(&num_keys);
    bool tab_down = (key_state && num_keys > SDL_SCANCODE_TAB && key_state[SDL_SCANCODE_TAB] != 0);
    const Uint32 now_ms = SDL_GetTicks();
    constexpr Uint32 kNavRepeatDelayMs = 380u;
    constexpr Uint32 kNavRepeatIntervalMs = 130u;

    const PadSlot* p1_pad = FindActivePad(0);
    for (auto& pad : pads_) {
        pad.menu_edges = PlayerMenuInput{};
        if (!pad.handle) {
            pad.prev_stick_up = pad.prev_stick_down = pad.prev_stick_left = pad.prev_stick_right = false;
            pad.prev_nav_dir.fill(false);
            continue;
        }
        const bool is_p1 = (&pad == p1_pad);
        const float ls_x = ApplyDeadzone(SDL_GameControllerGetAxis(pad.handle, SDL_CONTROLLER_AXIS_LEFTX), 0.20f);
        const float ls_y = ApplyDeadzone(SDL_GameControllerGetAxis(pad.handle, SDL_CONTROLLER_AXIS_LEFTY), 0.20f);
        const bool stick_up = (ls_y < -0.55f);
        const bool stick_down = (ls_y > 0.55f);
        const bool stick_left = (ls_x < -0.55f);
        const bool stick_right = (ls_x > 0.55f);

        const bool dpad_up = (SDL_GameControllerGetButton(pad.handle, SDL_CONTROLLER_BUTTON_DPAD_UP) != 0);
        const bool dpad_down = (SDL_GameControllerGetButton(pad.handle, SDL_CONTROLLER_BUTTON_DPAD_DOWN) != 0);
        const bool dpad_left = (SDL_GameControllerGetButton(pad.handle, SDL_CONTROLLER_BUTTON_DPAD_LEFT) != 0);
        const bool dpad_right = (SDL_GameControllerGetButton(pad.handle, SDL_CONTROLLER_BUTTON_DPAD_RIGHT) != 0);

        if (stick_up && !pad.prev_stick_up) {
            pad.menu_edges.up = true;
            if (is_p1) last_input_gamepad_ = true;
        }
        if (stick_down && !pad.prev_stick_down) {
            pad.menu_edges.down = true;
            if (is_p1) last_input_gamepad_ = true;
        }
        if (stick_left && !pad.prev_stick_left) {
            pad.menu_edges.left = true;
            if (is_p1) last_input_gamepad_ = true;
        }
        if (stick_right && !pad.prev_stick_right) {
            pad.menu_edges.right = true;
            if (is_p1) last_input_gamepad_ = true;
        }

        const std::array<bool, 4> held_dirs = {
            stick_up || dpad_up,
            stick_down || dpad_down,
            stick_left || dpad_left,
            stick_right || dpad_right
        };
        std::array<bool*, 4> edge_ptrs = {
            &pad.menu_edges.up,
            &pad.menu_edges.down,
            &pad.menu_edges.left,
            &pad.menu_edges.right
        };
        for (size_t d = 0; d < 4; ++d) {
            if (held_dirs[d]) {
                if (!pad.prev_nav_dir[d]) {
                    pad.nav_hold_start_ms[d] = now_ms;
                    pad.nav_last_rep_ms[d] = now_ms;
                } else if ((now_ms - pad.nav_hold_start_ms[d]) >= kNavRepeatDelayMs &&
                           (now_ms - pad.nav_last_rep_ms[d]) >= kNavRepeatIntervalMs) {
                    *edge_ptrs[d] = true;
                    pad.nav_last_rep_ms[d] = now_ms;
                    if (is_p1) last_input_gamepad_ = true;
                }
            }
            pad.prev_nav_dir[d] = held_dirs[d];
        }

        pad.prev_stick_up = stick_up;
        pad.prev_stick_down = stick_down;
        pad.prev_stick_left = stick_left;
        pad.prev_stick_right = stick_right;
    }

    const PadSlot* primary_pad = FindActivePad(0);
    if (primary_pad && primary_pad->handle) {
        if (scoreboard_pad_enabled_) {
            tab_down |= (SDL_GameControllerGetButton(primary_pad->handle, SDL_CONTROLLER_BUTTON_BACK) != 0);
        }
        if (primary_pad->menu_edges.up) menu_up_edge_ = true;
        if (primary_pad->menu_edges.down) menu_down_edge_ = true;
        if (primary_pad->menu_edges.left) menu_left_edge_ = true;
        if (primary_pad->menu_edges.right) menu_right_edge_ = true;
        prev_stick_up_ = primary_pad->prev_stick_up;
        prev_stick_down_ = primary_pad->prev_stick_down;
        prev_stick_left_ = primary_pad->prev_stick_left;
        prev_stick_right_ = primary_pad->prev_stick_right;
    } else {
        prev_stick_up_ = prev_stick_down_ = prev_stick_left_ = prev_stick_right_ = false;
    }
    scoreboard_held_ = tab_down;
}

void InputManager::ProcessEvent(const SDL_Event& ev, InputBindings& bindings) noexcept {
    switch (ev.type) {
    case SDL_CONTROLLERDEVICEADDED:
        (void)OpenControllerAtDeviceIndex(ev.cdevice.which);
        break;

    case SDL_CONTROLLERDEVICEREMOVED:
        for (auto& pad : pads_) {
            if (pad.handle && ev.cdevice.which == pad.instance_id) {
                SDL_GameControllerClose(pad.handle);
                pad = PadSlot{};
                break;
            }
        }
        if (ConnectedControllerCount() == 0) {
            last_input_gamepad_ = false;
        }
        OpenAvailableControllers();
        break;

#if defined(__ANDROID__)
    case SDL_FINGERDOWN: {
        last_input_gamepad_ = false;
        const float fx = ev.tfinger.x;
        const float fy = ev.tfinger.y;
        if (!touch_controls_enabled_) {
            mouse_x_ = static_cast<int>(fx * static_cast<float>(touch_win_w_));
            mouse_y_ = static_cast<int>(fy * static_cast<float>(touch_win_h_));
            mouse_left_clicked_ = true;
            click_x_ = mouse_x_;
            click_y_ = mouse_y_;
            break;
        }
        for (auto& f : touch_fingers_) {
            if (!f.active || f.id == ev.tfinger.fingerId) {
                f = TouchFinger{ev.tfinger.fingerId, fx, fy, true};
                const TouchLayout lay = ComputeTouchLayout(touch_win_w_, touch_win_h_);
                const float px = fx * static_cast<float>(touch_win_w_);
                const float py = fy * static_cast<float>(touch_win_h_);
                // Claim left-half touches below the pause pill as the floating thumbstick.
                const bool in_pause = (std::fabs(px - lay.pause_cx) <= lay.pause_w * 0.65f &&
                                       std::fabs(py - lay.pause_cy) <= lay.pause_h * 0.65f);
                if (!stick_finger_active_ && !in_pause && fx < 0.48f && fy > 0.14f) {
                    stick_finger_active_ = true;
                    stick_finger_id_ = ev.tfinger.fingerId;
                    const float margin = lay.stick_r * 1.15f;
                    const float cx = std::clamp(px, margin, static_cast<float>(touch_win_w_) * 0.40f);
                    const float cy = std::clamp(py, margin + lay.pause_cy, static_cast<float>(touch_win_h_) - margin);
                    touch_state_.stick_origin_x = cx / static_cast<float>(std::max(1, touch_win_w_));
                    touch_state_.stick_origin_y = cy / static_cast<float>(std::max(1, touch_win_h_));
                }
                break;
            }
        }
        UpdateTouchState();
        break;
    }

    case SDL_FINGERMOTION: {
        last_input_gamepad_ = false;
        const float fx = ev.tfinger.x;
        const float fy = ev.tfinger.y;
        if (!touch_controls_enabled_) {
            mouse_x_ = static_cast<int>(fx * static_cast<float>(touch_win_w_));
            mouse_y_ = static_cast<int>(fy * static_cast<float>(touch_win_h_));
            break;
        }
        for (auto& f : touch_fingers_) {
            if (f.active && f.id == ev.tfinger.fingerId) {
                f.x = fx;
                f.y = fy;
                break;
            }
        }
        UpdateTouchState();
        break;
    }

    case SDL_FINGERUP: {
        if (!touch_controls_enabled_) {
            break;
        }
        for (auto& f : touch_fingers_) {
            if (f.active && f.id == ev.tfinger.fingerId) {
                f.active = false;
            }
        }
        if (stick_finger_active_ && ev.tfinger.fingerId == stick_finger_id_) {
            stick_finger_active_ = false;
            stick_finger_id_ = -1;
        }
        UpdateTouchState();
        break;
    }
#endif

    case SDL_MOUSEMOTION:
        mouse_x_ = ev.motion.x;
        mouse_y_ = ev.motion.y;
        break;

    case SDL_MOUSEBUTTONDOWN:
        last_input_gamepad_ = false;
        mouse_x_ = ev.button.x;
        mouse_y_ = ev.button.y;
        if (capturing_rebind_) {
            if (ControlBind* slot = GetBindSlot(bindings, rebind_action_idx_)) {
                slot->scancode = 0;
                slot->mouse_button = static_cast<int32_t>(ev.button.button);
            }
            capturing_rebind_ = false;
            return;
        }
        if (ev.button.button == SDL_BUTTON_LEFT) {
            mouse_left_clicked_ = true;
            click_x_ = ev.button.x;
            click_y_ = ev.button.y;
        }
        break;

    case SDL_KEYDOWN:
        last_input_gamepad_ = false;
        if (ev.key.repeat != 0) {
            break;
        }
        if (capturing_rebind_) {
            if (ev.key.keysym.scancode == SDL_SCANCODE_ESCAPE) {
                capturing_rebind_ = false;
                return;
            }
            if (ControlBind* slot = GetBindSlot(bindings, rebind_action_idx_)) {
                slot->scancode = static_cast<int32_t>(ev.key.keysym.scancode);
                slot->mouse_button = 0;
            }
            capturing_rebind_ = false;
            return;
        }
        // Menu navigation edges (global + independent P1 WASD / P2 Arrows for Car Builder)
        switch (ev.key.keysym.scancode) {
        case SDL_SCANCODE_W:
            kb_p1_menu_.up = true;
            break;
        case SDL_SCANCODE_S:
            kb_p1_menu_.down = true;
            break;
        case SDL_SCANCODE_A:
            kb_p1_menu_.left = true;
            break;
        case SDL_SCANCODE_D:
            kb_p1_menu_.right = true;
            break;
        case SDL_SCANCODE_SPACE:
        case SDL_SCANCODE_E:
            kb_p1_menu_.confirm = true;
            break;
        case SDL_SCANCODE_Q:
            kb_p1_menu_.back = true;
            break;
        case SDL_SCANCODE_UP:
            menu_up_edge_ = true;
            kb_p2_menu_.up = true;
            break;
        case SDL_SCANCODE_DOWN:
            menu_down_edge_ = true;
            kb_p2_menu_.down = true;
            break;
        case SDL_SCANCODE_LEFT:
            menu_left_edge_ = true;
            kb_p2_menu_.left = true;
            break;
        case SDL_SCANCODE_RIGHT:
            menu_right_edge_ = true;
            kb_p2_menu_.right = true;
            break;
        case SDL_SCANCODE_RETURN:
        case SDL_SCANCODE_KP_ENTER:
            menu_confirm_edge_ = true;
            kb_p2_menu_.confirm = true;
            break;
        case SDL_SCANCODE_RSHIFT:
        case SDL_SCANCODE_RCTRL:
            kb_p2_menu_.confirm = true;
            break;
        case SDL_SCANCODE_BACKSPACE:
            kb_p2_menu_.back = true;
            break;
        case SDL_SCANCODE_R:
            freeplay_cmd_edge_ = FreePlayCommand::ResetBall;
            training_cmd_edge_ = TrainingCommand::ResetShot;
            break;
        case SDL_SCANCODE_LEFTBRACKET:
            training_cmd_edge_ = TrainingCommand::PrevShot;
            break;
        case SDL_SCANCODE_RIGHTBRACKET:
            training_cmd_edge_ = TrainingCommand::NextShot;
            break;
        case SDL_SCANCODE_TAB:
            scoreboard_held_ = true;
            break;
        case SDL_SCANCODE_1:
            freeplay_cmd_edge_ = FreePlayCommand::TakePossession;
            break;
        case SDL_SCANCODE_2:
            freeplay_cmd_edge_ = FreePlayCommand::PassBall;
            break;
        case SDL_SCANCODE_3:
            freeplay_cmd_edge_ = FreePlayCommand::LaunchBall;
            break;
        case SDL_SCANCODE_4:
            freeplay_cmd_edge_ = FreePlayCommand::DefendShot;
            break;
        case SDL_SCANCODE_5:
            freeplay_cmd_edge_ = FreePlayCommand::RollToWall;
            break;
        case SDL_SCANCODE_6:
        case SDL_SCANCODE_F8:
            freeplay_cmd_edge_ = FreePlayCommand::ToggleBotAutoPilot;
            break;
        default:
            break;
        }
        break;

    case SDL_KEYUP:
        if (ev.key.keysym.scancode == SDL_SCANCODE_TAB) {
            scoreboard_held_ = false;
        }
        break;

    case SDL_CONTROLLERBUTTONDOWN:
        if (!capturing_rebind_) {
            ControllerType ev_type = ActiveControllerType();
            PadSlot* ev_pad = nullptr;
            for (auto& pad : pads_) {
                if (pad.handle && pad.instance_id == ev.cbutton.which) {
                    ev_type = pad.type;
                    ev_pad = &pad;
                    break;
                }
            }
            const bool is_nintendo = (ev_type == ControllerType::Nintendo);
            const Uint8 confirm_btn = is_nintendo ? SDL_CONTROLLER_BUTTON_B : SDL_CONTROLLER_BUTTON_A;
            const Uint8 back_btn = is_nintendo ? SDL_CONTROLLER_BUTTON_A : SDL_CONTROLLER_BUTTON_B;
            const bool is_p1_pad = (ev_pad != nullptr && ev_pad == FindActivePad(0));
            if (is_p1_pad) {
                last_input_gamepad_ = true;
            }
            if (ev.cbutton.button == SDL_CONTROLLER_BUTTON_DPAD_UP) {
                if (is_p1_pad) menu_up_edge_ = true;
                if (ev_pad) ev_pad->menu_edges.up = true;
            } else if (ev.cbutton.button == SDL_CONTROLLER_BUTTON_DPAD_DOWN) {
                if (is_p1_pad) menu_down_edge_ = true;
                if (ev_pad) ev_pad->menu_edges.down = true;
            } else if (ev.cbutton.button == SDL_CONTROLLER_BUTTON_DPAD_LEFT) {
                if (is_p1_pad) menu_left_edge_ = true;
                if (ev_pad) ev_pad->menu_edges.left = true;
            } else if (ev.cbutton.button == SDL_CONTROLLER_BUTTON_DPAD_RIGHT) {
                if (is_p1_pad) menu_right_edge_ = true;
                if (ev_pad) ev_pad->menu_edges.right = true;
            } else if (ev.cbutton.button == confirm_btn) {
                if (is_p1_pad) menu_confirm_edge_ = true;
                if (ev_pad) ev_pad->menu_edges.confirm = true;
            } else if (ev.cbutton.button == back_btn) {
                if (is_p1_pad) menu_back_edge_ = true;
                if (ev_pad) ev_pad->menu_edges.back = true;
            } else if (is_p1_pad && scoreboard_pad_enabled_ && ev.cbutton.button == SDL_CONTROLLER_BUTTON_BACK) {
                scoreboard_held_ = true;
            } else if (is_p1_pad && ev.cbutton.button == SDL_CONTROLLER_BUTTON_START) {
                last_input_gamepad_ = true;
            }
        }
        break;

    case SDL_CONTROLLERBUTTONUP:
        if (ev.cbutton.button == SDL_CONTROLLER_BUTTON_BACK) {
            const PadSlot* primary = FindActivePad(0);
            if (primary && primary->instance_id == ev.cbutton.which) {
                scoreboard_held_ = false;
            }
        }
        break;

    default:
        break;
    }

    // Update edge-triggered game bindings (ball_cam & pause_menu) on keyboard/mouse/controllers
    if (!capturing_rebind_) {
        int num_keys = 0;
        const Uint8* key_state = SDL_GetKeyboardState(&num_keys);
        const Uint32 mouse_mask = SDL_GetMouseState(nullptr, nullptr);

        const bool kb_p1_ball_cam_down = IsBindDown(bindings.ball_cam, key_state, num_keys, mouse_mask);
        const bool kb_p2_ball_cam_down =
            (key_state != nullptr) &&
            ((num_keys > SDL_SCANCODE_M && key_state[SDL_SCANCODE_M] != 0) ||
             (num_keys > SDL_SCANCODE_KP_1 && key_state[SDL_SCANCODE_KP_1] != 0));
        bool pause_down = IsBindDown(bindings.pause_menu, key_state, num_keys, mouse_mask);
        bool skip_down = IsBindDown(bindings.jump, key_state, num_keys, mouse_mask) ||
                         (key_state && num_keys > SDL_SCANCODE_RETURN &&
                          (key_state[SDL_SCANCODE_RETURN] != 0 ||
                           (num_keys > SDL_SCANCODE_KP_ENTER && key_state[SDL_SCANCODE_KP_ENTER] != 0)));

        for (auto& pad : pads_) {
            if (!pad.handle) {
                continue;
            }
            const bool pad_bc = (SDL_GameControllerGetButton(pad.handle, SDL_CONTROLLER_BUTTON_Y) != 0);
            const bool pad_pause = (SDL_GameControllerGetButton(pad.handle, SDL_CONTROLLER_BUTTON_START) != 0);
            const bool pad_skip = (SDL_GameControllerGetButton(pad.handle, SDL_CONTROLLER_BUTTON_A) != 0) ||
                                  (SDL_GameControllerGetButton(pad.handle, SDL_CONTROLLER_BUTTON_X) != 0);
            if (pad_bc && !pad.prev_ball_cam_down) {
                pad.ball_cam_edge = true;
            }
            if (pad_pause && !pad.prev_pause_down) {
                pause_edge_ = true;
            }
            if (pad_skip && !pad.prev_skip_down) {
                skip_replay_edge_ = true;
            }
            pad.prev_ball_cam_down = pad_bc;
            pad.prev_pause_down = pad_pause;
            pad.prev_skip_down = pad_skip;
        }

        const PadSlot* primary_pad = FindActivePad(0);
        if (primary_pad && primary_pad->handle) {
            const bool fp_reset = (SDL_GameControllerGetButton(primary_pad->handle, SDL_CONTROLLER_BUTTON_BACK) != 0);
            const bool fp_up = (SDL_GameControllerGetButton(primary_pad->handle, SDL_CONTROLLER_BUTTON_DPAD_UP) != 0);
            const bool fp_right = (SDL_GameControllerGetButton(primary_pad->handle, SDL_CONTROLLER_BUTTON_DPAD_RIGHT) != 0);
            const bool fp_down = (SDL_GameControllerGetButton(primary_pad->handle, SDL_CONTROLLER_BUTTON_DPAD_DOWN) != 0);
            const bool fp_left = (SDL_GameControllerGetButton(primary_pad->handle, SDL_CONTROLLER_BUTTON_DPAD_LEFT) != 0);

            if (fp_reset && !prev_fp_reset_down_) freeplay_cmd_edge_ = FreePlayCommand::ResetBall;
            else if (fp_up && !prev_fp_up_down_) freeplay_cmd_edge_ = FreePlayCommand::TakePossession;
            else if (fp_right && !prev_fp_right_down_) freeplay_cmd_edge_ = FreePlayCommand::PassBall;
            else if (fp_down && !prev_fp_down_down_) freeplay_cmd_edge_ = FreePlayCommand::LaunchBall;
            else if (fp_left && !prev_fp_left_down_) freeplay_cmd_edge_ = FreePlayCommand::DefendShot;

            if (fp_reset && !prev_fp_reset_down_) training_cmd_edge_ = TrainingCommand::ResetShot;
            else if (fp_left && !prev_fp_left_down_) training_cmd_edge_ = TrainingCommand::PrevShot;
            else if (fp_right && !prev_fp_right_down_) training_cmd_edge_ = TrainingCommand::NextShot;

            prev_fp_reset_down_ = fp_reset;
            prev_fp_up_down_ = fp_up;
            prev_fp_right_down_ = fp_right;
            prev_fp_down_down_ = fp_down;
            prev_fp_left_down_ = fp_left;

            if (scoreboard_pad_enabled_ && fp_reset) {
                scoreboard_held_ = true;
            }
        }

        if (key_state && num_keys > SDL_SCANCODE_TAB && key_state[SDL_SCANCODE_TAB] != 0) {
            scoreboard_held_ = true;
        }

        if (kb_p1_ball_cam_down && !prev_kb_p1_ball_cam_down_) {
            kb_p1_ball_cam_edge_ = true;
        }
        if (kb_p2_ball_cam_down && !prev_kb_p2_ball_cam_down_) {
            kb_p2_ball_cam_edge_ = true;
        }
        if (pause_down && !prev_pause_down_) {
            pause_edge_ = true;
        }
        if (skip_down && !prev_skip_replay_down_) {
            skip_replay_edge_ = true;
        }
        prev_kb_p1_ball_cam_down_ = kb_p1_ball_cam_down;
        prev_kb_p2_ball_cam_down_ = kb_p2_ball_cam_down;
        prev_pause_down_ = pause_down;
        prev_skip_replay_down_ = skip_down;
    }
}

bool InputManager::IsBindDown(const ControlBind& bind, const Uint8* key_state, int num_keys,
                              Uint32 mouse_mask) const noexcept {
    if (bind.scancode > 0 && bind.scancode < num_keys && key_state != nullptr) {
        if (key_state[bind.scancode] != 0) {
            return true;
        }
    }
    if (bind.mouse_button > 0) {
        if ((mouse_mask & SDL_BUTTON(bind.mouse_button)) != 0) {
            return true;
        }
    }
    return false;
}

float InputManager::ApplyDeadzone(Sint16 raw, float deadzone) noexcept {
    float v = static_cast<float>(raw) / 32767.0f;
    v = std::clamp(v, -1.0f, 1.0f);
    float mag = std::fabs(v);
    if (mag < deadzone) {
        return 0.0f;
    }
    float scaled = (mag - deadzone) / (1.0f - deadzone);
    return (v >= 0.0f) ? scaled : -scaled;
}

CarInput InputManager::SampleKeyboardP1(const InputBindings& bindings,
                                        const Uint8* key_state, int num_keys,
                                        Uint32 mouse_mask) const noexcept {
    CarInput out{};
    // Keyboard + mouse sampling (supports shared keys such as W/S and A/D)
    const bool kb_fwd = IsBindDown(bindings.throttle_fwd, key_state, num_keys, mouse_mask);
    const bool kb_back = IsBindDown(bindings.throttle_back, key_state, num_keys, mouse_mask);
    const bool kb_left = IsBindDown(bindings.steer_left, key_state, num_keys, mouse_mask);
    const bool kb_right = IsBindDown(bindings.steer_right, key_state, num_keys, mouse_mask);
    const bool kb_pitch_up = IsBindDown(bindings.pitch_up, key_state, num_keys, mouse_mask);
    const bool kb_pitch_down = IsBindDown(bindings.pitch_down, key_state, num_keys, mouse_mask);
    const bool kb_roll_left = IsBindDown(bindings.roll_left, key_state, num_keys, mouse_mask);
    const bool kb_roll_right = IsBindDown(bindings.roll_right, key_state, num_keys, mouse_mask);

    out.throttle = (kb_fwd ? 1.0f : 0.0f) - (kb_back ? 1.0f : 0.0f);
    out.steer = (kb_right ? 1.0f : 0.0f) - (kb_left ? 1.0f : 0.0f);
    out.pitch = (kb_pitch_up ? 1.0f : 0.0f) - (kb_pitch_down ? 1.0f : 0.0f);
    out.handbrake = IsBindDown(bindings.powerslide_airroll, key_state, num_keys, mouse_mask);
    out.jump = IsBindDown(bindings.jump, key_state, num_keys, mouse_mask);
    out.boost = IsBindDown(bindings.boost, key_state, num_keys, mouse_mask);
    out.use_item = IsBindDown(bindings.use_item, key_state, num_keys, mouse_mask);

    const float kb_roll = (kb_roll_right ? 1.0f : 0.0f) - (kb_roll_left ? 1.0f : 0.0f);
    if (out.handbrake) {
        out.roll = std::clamp(kb_roll + out.steer, -1.0f, 1.0f);
        out.yaw = 0.0f;
    } else {
        out.roll = kb_roll;
        out.yaw = out.steer;
    }
    return out;
}

CarInput InputManager::SampleKeyboardP2(const Uint8* key_state, int num_keys) const noexcept {
    CarInput out{};
    if (!key_state || num_keys <= 0) {
        return out;
    }
    auto key_down = [&](SDL_Scancode sc) noexcept -> bool {
        return static_cast<int>(sc) < num_keys && key_state[sc] != 0;
    };
    const bool fwd = key_down(SDL_SCANCODE_UP);
    const bool back = key_down(SDL_SCANCODE_DOWN);
    const bool left = key_down(SDL_SCANCODE_LEFT);
    const bool right = key_down(SDL_SCANCODE_RIGHT);

    out.throttle = (fwd ? 1.0f : 0.0f) - (back ? 1.0f : 0.0f);
    out.steer = (right ? 1.0f : 0.0f) - (left ? 1.0f : 0.0f);
    out.pitch = (back ? 1.0f : 0.0f) - (fwd ? 1.0f : 0.0f);
    out.jump = key_down(SDL_SCANCODE_RCTRL) || key_down(SDL_SCANCODE_KP_0) || key_down(SDL_SCANCODE_SLASH);
    out.boost = key_down(SDL_SCANCODE_RSHIFT) || key_down(SDL_SCANCODE_KP_ENTER) || key_down(SDL_SCANCODE_PERIOD);
    out.handbrake = key_down(SDL_SCANCODE_RALT) || key_down(SDL_SCANCODE_COMMA);
    out.use_item = key_down(SDL_SCANCODE_N) || key_down(SDL_SCANCODE_KP_2);

    if (out.handbrake) {
        out.roll = out.steer;
        out.yaw = 0.0f;
    } else {
        out.roll = 0.0f;
        out.yaw = out.steer;
    }
    return out;
}

void InputManager::MergeGamepadInput(SDL_GameController* pad, CarInput& out) const noexcept {
    if (!pad) {
        return;
    }
    const float rt = std::clamp(
        static_cast<float>(SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_TRIGGERRIGHT)) / 32767.0f,
        0.0f, 1.0f);
    const float lt = std::clamp(
        static_cast<float>(SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_TRIGGERLEFT)) / 32767.0f,
        0.0f, 1.0f);
    const float pad_throttle = rt - lt;
    if (std::fabs(pad_throttle) > 0.05f) {
        out.throttle = std::clamp(pad_throttle, -1.0f, 1.0f);
    }

    const float ls_x = ApplyDeadzone(SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_LEFTX));
    const float ls_y = ApplyDeadzone(SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_LEFTY));
    const bool pad_airroll =
        (SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_X) != 0) ||
        (SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_LEFTSHOULDER) != 0);
    out.handbrake = out.handbrake || pad_airroll;

    if (std::fabs(ls_x) > 0.001f) {
        out.steer = ls_x;
        if (out.handbrake) {
            out.roll = ls_x;
            out.yaw = 0.0f;
        } else {
            out.yaw = ls_x;
        }
    }
    if (std::fabs(ls_y) > 0.001f) {
        out.pitch = ls_y; // Pull stick down (+Y) = nose up (+pitch)
    }

    out.jump = out.jump || (SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_A) != 0);
    out.boost = out.boost || (SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_B) != 0);
    out.use_item = out.use_item ||
                   (SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_RIGHTSHOULDER) != 0) ||
                   (SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_LEFTSTICK) != 0);
}

CarInput InputManager::SampleCarInput(const InputBindings& bindings) const noexcept {
    return SamplePlayerInput(0u, 1u, bindings);
}

CarInput InputManager::SamplePlayerInput(uint8_t player_idx,
                                         uint8_t num_local_players,
                                         const InputBindings& bindings) const noexcept {
    CarInput out{};
    if (capturing_rebind_) {
        return out;
    }

    int pad_slot = -1;
    bool use_kb_p1 = false;
    bool use_kb_p2 = false;
    ResolveInputMapping(player_idx, num_local_players, ConnectedControllerCount(), pad_slot, use_kb_p1, use_kb_p2);

    if (use_kb_p1 || use_kb_p2) {
        int num_keys = 0;
        const Uint8* key_state = SDL_GetKeyboardState(&num_keys);
        if (use_kb_p1) {
#if defined(__ANDROID__)
            // Do not read mouse-left-click Boost when touch controls are active on Android.
            const Uint32 mouse_mask = touch_controls_enabled_ ? 0u : SDL_GetMouseState(nullptr, nullptr);
#else
            const Uint32 mouse_mask = SDL_GetMouseState(nullptr, nullptr);
#endif
            out = SampleKeyboardP1(bindings, key_state, num_keys, mouse_mask);
        } else {
            out = SampleKeyboardP2(key_state, num_keys);
        }
    }

    if (pad_slot >= 0) {
        if (const PadSlot* pad = FindActivePad(pad_slot)) {
            MergeGamepadInput(pad->handle, out);
        }
    }

#if defined(__ANDROID__)
    if (player_idx == 0u && touch_controls_enabled_) {
        if (touch_state_.stick_active) {
            const float mag = std::hypot(touch_state_.stick_x, touch_state_.stick_y);
            if (mag > 0.14f) {
                out.steer = std::clamp(out.steer + touch_state_.stick_x, -1.0f, 1.0f);
                out.throttle = std::clamp(out.throttle - touch_state_.stick_y, -1.0f, 1.0f);
                out.yaw = std::clamp(out.yaw + touch_state_.stick_x, -1.0f, 1.0f);
                out.pitch = std::clamp(out.pitch + touch_state_.stick_y, -1.0f, 1.0f);
            }
        }
        if (touch_state_.boost_down) {
            out.boost = true;
            if (std::fabs(out.throttle) < 0.05f) {
                out.throttle = 1.0f;
            }
        }
        if (touch_state_.jump_down) {
            out.jump = true;
        }
        if (touch_state_.slide_down) {
            out.handbrake = true;
        }
    }
#endif

    if (player_idx == 0u) {
        last_p1_input_ = out;
    }
    return out;
}

#if defined(__ANDROID__)
InputManager::TouchLayout InputManager::ComputeTouchLayout(int win_w, int win_h) noexcept {
    const float wf = static_cast<float>(std::max(320, win_w));
    const float hf = static_cast<float>(std::max(240, win_h));
    const float s = std::min(wf, hf); // uniform scale for ANY aspect ratio (16:10, 16:9, 20:9)

    TouchLayout lay{};
    const float edge_x = std::max(24.0f, s * 0.045f);
    const float edge_y = std::max(20.0f, s * 0.045f);

    // Floating left thumbstick rest anchor (bottom-left safe area, clear of BALL CAM pill)
    lay.stick_r  = std::clamp(s * 0.145f, 54.0f, 128.0f);
    lay.stick_cx = edge_x + lay.stick_r + s * 0.04f;
    lay.stick_cy = hf - edge_y - lay.stick_r - s * 0.08f;

    // Right action cluster anchored to bottom-right safe area, clear of the radial boost gauge
    const float gauge_reserve = std::clamp(s * 0.21f, 96.0f, 170.0f);
    lay.boost_r  = std::clamp(s * 0.095f, 44.0f, 84.0f);
    lay.jump_r   = std::clamp(s * 0.086f, 40.0f, 76.0f);
    lay.slide_r  = std::clamp(s * 0.074f, 34.0f, 66.0f);

    lay.boost_cx = wf - edge_x - gauge_reserve - lay.boost_r * 0.55f;
    lay.boost_cy = hf - edge_y - lay.boost_r - s * 0.12f;

    lay.jump_cx  = lay.boost_cx - lay.boost_r - lay.jump_r - s * 0.032f;
    lay.jump_cy  = hf - edge_y - lay.jump_r - s * 0.035f;

    lay.slide_cx = lay.boost_cx;
    lay.slide_cy = lay.boost_cy - lay.boost_r - lay.slide_r - s * 0.038f;

    // Top utility pills anchored in true pixels (CAM top-right, || below FPS pill)
    lay.cam_w    = std::clamp(s * 0.145f, 78.0f, 128.0f);
    lay.cam_h    = std::clamp(s * 0.068f, 36.0f, 54.0f);
    lay.cam_cx   = wf - edge_x - lay.cam_w * 0.5f;
    lay.cam_cy   = edge_y + lay.cam_h * 0.5f + 4.0f;

    lay.pause_w  = std::clamp(s * 0.115f, 62.0f, 102.0f);
    lay.pause_h  = lay.cam_h;
    lay.pause_cx = edge_x + lay.pause_w * 0.5f;
    lay.pause_cy = edge_y + 44.0f + lay.pause_h * 0.5f; // cleanly below top-left FPS pill
    return lay;
}

void InputManager::UpdateTouchState() noexcept {
    TouchOverlayState next{};
    const float wf = static_cast<float>(std::max(1, touch_win_w_));
    const float hf = static_cast<float>(std::max(1, touch_win_h_));
    const TouchLayout lay = ComputeTouchLayout(touch_win_w_, touch_win_h_);

    const float rest_ox = lay.stick_cx / wf;
    const float rest_oy = lay.stick_cy / hf;
    next.stick_origin_x = stick_finger_active_ ? touch_state_.stick_origin_x : rest_ox;
    next.stick_origin_y = stick_finger_active_ ? touch_state_.stick_origin_y : rest_oy;

    auto hit_circle_px = [](float px, float py, float cx, float cy, float r) -> bool {
        const float dx = px - cx;
        const float dy = py - cy;
        const float hit_r = r * 1.18f; // generous thumb slop around the exact rendered circle
        return (dx * dx + dy * dy) <= (hit_r * hit_r);
    };
    auto hit_rect_px = [](float px, float py, float cx, float cy, float w, float h) -> bool {
        return std::fabs(px - cx) <= (w * 0.62f) && std::fabs(py - cy) <= (h * 0.65f);
    };

    for (const auto& f : touch_fingers_) {
        if (!f.active) {
            continue;
        }
        const float px = f.x * wf;
        const float py = f.y * hf;
        if (stick_finger_active_ && f.id == stick_finger_id_) {
            const float ox = next.stick_origin_x * wf;
            const float oy = next.stick_origin_y * hf;
            const float dx = px - ox;
            const float dy = py - oy;
            const float len = std::hypot(dx, dy);
            const float max_r = lay.stick_r;
            const float scale = (len > max_r && len > 1e-5f) ? (max_r / len) : 1.0f;
            next.stick_active = true;
            next.stick_x = std::clamp((dx * scale) / max_r, -1.0f, 1.0f);
            next.stick_y = std::clamp((dy * scale) / max_r, -1.0f, 1.0f);
            continue;
        }
        // Exact pixel-matched hit-testing against the rendered TouchLayout
        if (hit_circle_px(px, py, lay.boost_cx, lay.boost_cy, lay.boost_r)) next.boost_down = true;
        if (hit_circle_px(px, py, lay.jump_cx,  lay.jump_cy,  lay.jump_r))  next.jump_down  = true;
        if (hit_circle_px(px, py, lay.slide_cx, lay.slide_cy, lay.slide_r)) next.slide_down = true;
        if (hit_rect_px(px, py, lay.cam_cx,   lay.cam_cy,   lay.cam_w,   lay.cam_h))   next.cam_down   = true;
        if (hit_rect_px(px, py, lay.pause_cx, lay.pause_cy, lay.pause_w, lay.pause_h)) next.pause_down = true;
    }

    if (next.cam_down && !prev_touch_cam_down_) {
        kb_p1_ball_cam_edge_ = true;
    }
    if (next.pause_down && !prev_touch_pause_down_) {
        pause_edge_ = true;
    }
    prev_touch_cam_down_ = next.cam_down;
    prev_touch_pause_down_ = next.pause_down;
    touch_state_ = next;
}
#endif

bool InputManager::ConsumeBallCamToggle() noexcept {
    return ConsumePlayerBallCamToggle(0u, 1u);
}

bool InputManager::ConsumePlayerBallCamToggle(uint8_t player_idx, uint8_t num_local_players) noexcept {
    int pad_slot = -1;
    bool use_kb_p1 = false;
    bool use_kb_p2 = false;
    ResolveInputMapping(player_idx, num_local_players, ConnectedControllerCount(), pad_slot, use_kb_p1, use_kb_p2);

    bool triggered = false;
    if (use_kb_p1 && kb_p1_ball_cam_edge_) {
        kb_p1_ball_cam_edge_ = false;
        triggered = true;
    }
    if (use_kb_p2 && kb_p2_ball_cam_edge_) {
        kb_p2_ball_cam_edge_ = false;
        triggered = true;
    }
    if (pad_slot >= 0) {
        if (PadSlot* pad = FindActivePad(pad_slot)) {
            if (pad->ball_cam_edge) {
                pad->ball_cam_edge = false;
                triggered = true;
            }
        }
    }
    return triggered;
}

bool InputManager::ConsumePauseToggle() noexcept {
    bool v = pause_edge_;
    pause_edge_ = false;
    return v;
}

bool InputManager::ConsumeSkipReplay() noexcept {
    bool v = skip_replay_edge_;
    skip_replay_edge_ = false;
    return v;
}

FreePlayCommand InputManager::ConsumeFreePlayCommand() noexcept {
    FreePlayCommand cmd = freeplay_cmd_edge_;
    freeplay_cmd_edge_ = FreePlayCommand::None;
    return cmd;
}

TrainingCommand InputManager::ConsumeTrainingCommand() noexcept {
    TrainingCommand cmd = training_cmd_edge_;
    training_cmd_edge_ = TrainingCommand::None;
    return cmd;
}

void InputManager::BeginRebind(size_t action_index) noexcept {
    if (action_index < NUM_BINDABLE_ACTIONS) {
        capturing_rebind_ = true;
        rebind_action_idx_ = action_index;
    }
}

void InputManager::CancelRebind() noexcept {
    capturing_rebind_ = false;
}

bool InputManager::ConsumeLeftClick(int& out_x, int& out_y) noexcept {
    if (!mouse_left_clicked_) {
        return false;
    }
    mouse_left_clicked_ = false;
    out_x = click_x_;
    out_y = click_y_;
    return true;
}

bool InputManager::ConsumeMenuUp() noexcept {
    bool v = menu_up_edge_;
    menu_up_edge_ = false;
    return v;
}

bool InputManager::ConsumeMenuDown() noexcept {
    bool v = menu_down_edge_;
    menu_down_edge_ = false;
    return v;
}

bool InputManager::ConsumeMenuLeft() noexcept {
    bool v = menu_left_edge_;
    menu_left_edge_ = false;
    return v;
}

bool InputManager::ConsumeMenuRight() noexcept {
    bool v = menu_right_edge_;
    menu_right_edge_ = false;
    return v;
}

bool InputManager::ConsumeMenuConfirm() noexcept {
    bool v = menu_confirm_edge_;
    menu_confirm_edge_ = false;
    return v;
}

bool InputManager::ConsumeMenuBack() noexcept {
    bool v = menu_back_edge_;
    menu_back_edge_ = false;
    return v;
}

InputManager::PlayerMenuInput InputManager::ConsumePlayerMenuInput(uint8_t player_idx,
                                                                   uint8_t num_local_players) noexcept {
    PlayerMenuInput out{};
    if (capturing_rebind_) {
        return out;
    }
    int pad_slot = -1;
    bool use_kb_p1 = false;
    bool use_kb_p2 = false;
    ResolveInputMapping(player_idx, num_local_players, ConnectedControllerCount(), pad_slot, use_kb_p1, use_kb_p2);

    auto merge = [](PlayerMenuInput& dst, PlayerMenuInput& src) noexcept {
        dst.up = dst.up || src.up;
        dst.down = dst.down || src.down;
        dst.left = dst.left || src.left;
        dst.right = dst.right || src.right;
        dst.confirm = dst.confirm || src.confirm;
        dst.back = dst.back || src.back;
        src = PlayerMenuInput{};
    };

    if (use_kb_p1) {
        merge(out, kb_p1_menu_);
    }
    if (use_kb_p2) {
        merge(out, kb_p2_menu_);
    }
    if (pad_slot >= 0) {
        if (PadSlot* pad = FindActivePad(pad_slot)) {
            merge(out, pad->menu_edges);
        }
    }
    return out;
}

ControlBind* InputManager::GetBindSlot(InputBindings& bindings, size_t action_index) noexcept {
    switch (action_index) {
    case 0: return &bindings.throttle_fwd;
    case 1: return &bindings.throttle_back;
    case 2: return &bindings.steer_left;
    case 3: return &bindings.steer_right;
    case 4: return &bindings.pitch_up;
    case 5: return &bindings.pitch_down;
    case 6: return &bindings.roll_left;
    case 7: return &bindings.roll_right;
    case 8: return &bindings.jump;
    case 9: return &bindings.boost;
    case 10: return &bindings.powerslide_airroll;
    case 11: return &bindings.ball_cam;
    case 12: return &bindings.use_item;
    case 13: return &bindings.pause_menu;
    default: return nullptr;
    }
}

const ControlBind* InputManager::GetBindSlot(const InputBindings& bindings, size_t action_index) noexcept {
    return GetBindSlot(const_cast<InputBindings&>(bindings), action_index);
}

const char* InputManager::GetActionName(size_t action_index) noexcept {
    static constexpr std::array<const char*, NUM_BINDABLE_ACTIONS> kNames = {{
        "Throttle Forward",
        "Brake / Reverse",
        "Steer Left",
        "Steer Right",
        "Air Pitch Up",
        "Air Pitch Down",
        "Air Roll Left",
        "Air Roll Right",
        "Jump / Dodge",
        "Boost",
        "Powerslide / AirRoll",
        "Ball Cam Toggle",
        "Use Rumble Item",
        "Pause / Menu"
    }};
    return (action_index < kNames.size()) ? kNames[action_index] : "Unknown";
}

std::string InputManager::FormatControlBind(const ControlBind& bind) {
    if (bind.mouse_button > 0) {
        switch (bind.mouse_button) {
        case SDL_BUTTON_LEFT: return "Mouse Left";
        case SDL_BUTTON_MIDDLE: return "Mouse Middle";
        case SDL_BUTTON_RIGHT: return "Mouse Right";
        case SDL_BUTTON_X1: return "Mouse X1";
        case SDL_BUTTON_X2: return "Mouse X2";
        default: return "Mouse " + std::to_string(bind.mouse_button);
        }
    }
    if (bind.scancode > 0) {
        const char* name = SDL_GetScancodeName(static_cast<SDL_Scancode>(bind.scancode));
        if (name && name[0] != '\0') {
            return std::string(name);
        }
        return "Key #" + std::to_string(bind.scancode);
    }
    return "Unbound";
}

bool InputManager::AreBindingsValid(const InputBindings& bindings) noexcept {
    // Shared ground + air keys (e.g. W/S and A/D) are explicitly valid.
    // Every critical action must have a valid bound scancode or mouse button.
    for (size_t i = 0; i < NUM_BINDABLE_ACTIONS; ++i) {
        const ControlBind* slot = GetBindSlot(bindings, i);
        if (!slot || !slot->IsBound()) {
            return false;
        }
    }
    return true;
}

} // namespace rl
