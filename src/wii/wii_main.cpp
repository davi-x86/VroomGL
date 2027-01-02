#include "core/constants.hpp"
#include "core/types.hpp"
#include "game/match_manager.hpp"
#include "render/camera.hpp"
#include "wii/gx_renderer.hpp"
#include "wii/wii_audio.hpp"

#include <fat.h>
#include <gccore.h>
#include <ogc/lwp_watchdog.h>
#include <wiiuse/wpad.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

namespace {

float NormalizeStick(s8 val, float deadzone = 0.14f) noexcept {
    const float f = std::clamp(static_cast<float>(val) / 100.0f, -1.0f, 1.0f);
    return (std::fabs(f) < deadzone) ? 0.0f : f;
}

float NormalizeClassicStick(u16 val, u16 center, u16 max_val, float deadzone = 0.14f) noexcept {
    const float span = static_cast<float>(std::max<int>(1, static_cast<int>(max_val) - static_cast<int>(center)));
    const float f = std::clamp((static_cast<float>(val) - static_cast<float>(center)) / span, -1.0f, 1.0f);
    return (std::fabs(f) < deadzone) ? 0.0f : f;
}

struct WiiButtons {
    bool ball_cam = false;
    bool pause_btn = false;
    bool confirm = false;
    bool cancel = false;
    bool dpad_up = false;
    bool dpad_down = false;
    bool dpad_left = false;
    bool dpad_right = false;
    bool nav_up = false;
    bool nav_down = false;
    bool nav_left = false;
    bool nav_right = false;
    bool exit_app = false;
};

struct StickNavState {
    int prev_x = 0;
    int prev_y = 0;
};

rl::CarInput SampleWiiInput(WiiButtons& btn, StickNavState& nav) noexcept {
    WPAD_ScanPads();
    PAD_ScanPads();

    rl::CarInput in{};
    btn = WiiButtons{};
    float nav_ax = 0.0f;
    float nav_ay = 0.0f;

    // 1. GameCube Controller (Port 0)
    const u32 pad_held = PAD_ButtonsHeld(0);
    const u32 pad_down = PAD_ButtonsDown(0);
    const s8 gcx = PAD_StickX(0);
    const s8 gcy = PAD_StickY(0);
    const s8 cstick_x = PAD_SubStickX(0);
    const s8 cstick_y = PAD_SubStickY(0);
    if (pad_held || pad_down || std::abs(gcx) > 12 || std::abs(gcy) > 12 ||
        std::abs(cstick_x) > 35 || std::abs(cstick_y) > 35) {
        const float sx = NormalizeStick(gcx);
        const float sy = NormalizeStick(gcy);
        in.steer = sx;
        in.yaw = sx;
        in.pitch = -sy;
        nav_ax += sx;
        nav_ay += sy;
        in.throttle += static_cast<float>(PAD_TriggerR(0)) / 255.0f;
        in.throttle -= static_cast<float>(PAD_TriggerL(0)) / 255.0f;
        if (pad_held & PAD_BUTTON_A) in.jump = true;
        if (pad_held & PAD_BUTTON_B) in.boost = true;
        if (pad_held & PAD_BUTTON_X) in.handbrake = true;
        if (pad_down & PAD_BUTTON_A) btn.confirm = true;
        if (pad_down & PAD_BUTTON_B) btn.cancel = true;
        if (pad_down & PAD_BUTTON_Y) btn.ball_cam = true;
        if (pad_down & PAD_BUTTON_START) btn.pause_btn = true;
        if (pad_down & PAD_BUTTON_UP)    btn.dpad_up = true;
        if (pad_down & PAD_BUTTON_DOWN)  btn.dpad_down = true;
        if (pad_down & PAD_BUTTON_LEFT)  btn.dpad_left = true;
        if (pad_down & PAD_BUTTON_RIGHT) btn.dpad_right = true;
        // Rumble Use Item on GC: C-Stick push in any direction OR D-Pad Up
        if ((pad_held & PAD_BUTTON_UP) || std::abs(cstick_x) > 42 || std::abs(cstick_y) > 42) {
            in.use_item = true;
        }
        if (pad_held & PAD_TRIGGER_Z) {
            in.roll = -sx;
            in.yaw = 0.0f;
        }
    }

    // 2. Wiimote + Nunchuk / Classic Controller (Channel 0)
    const u32 w_held = WPAD_ButtonsHeld(0);
    const u32 w_down = WPAD_ButtonsDown(0);
    if (w_down & WPAD_BUTTON_HOME) {
        btn.exit_app = true;
    }

    expansion_t exp{};
    WPAD_Expansion(0, &exp);
    if (exp.type == WPAD_EXP_CLASSIC) {
        const float lx = NormalizeClassicStick(exp.classic.ljs.pos.x, exp.classic.ljs.center.x, exp.classic.ljs.max.x);
        const float ly = NormalizeClassicStick(exp.classic.ljs.pos.y, exp.classic.ljs.center.y, exp.classic.ljs.max.y);
        nav_ax += lx;
        nav_ay += ly;
        if (std::fabs(lx) > 0.01f) {
            in.steer = std::clamp(in.steer + lx, -1.0f, 1.0f);
            in.yaw = std::clamp(in.yaw + lx, -1.0f, 1.0f);
        }
        if (std::fabs(ly) > 0.01f) {
            in.pitch = std::clamp(in.pitch - ly, -1.0f, 1.0f);
        }
        if (w_held & WPAD_CLASSIC_BUTTON_FULL_R) in.throttle += 1.0f;
        if (w_held & WPAD_CLASSIC_BUTTON_FULL_L) in.throttle -= 1.0f;
        if (w_held & WPAD_CLASSIC_BUTTON_A) in.jump = true;
        if (w_held & WPAD_CLASSIC_BUTTON_B) in.boost = true;
        if (w_held & WPAD_CLASSIC_BUTTON_X) in.handbrake = true;
        if (w_down & WPAD_CLASSIC_BUTTON_A) btn.confirm = true;
        if (w_down & WPAD_CLASSIC_BUTTON_B) btn.cancel = true;
        if (w_down & WPAD_CLASSIC_BUTTON_Y) btn.ball_cam = true;
        if (w_down & WPAD_CLASSIC_BUTTON_PLUS) btn.pause_btn = true;
        if (w_down & WPAD_CLASSIC_BUTTON_UP)    btn.dpad_up = true;
        if (w_down & WPAD_CLASSIC_BUTTON_DOWN)  btn.dpad_down = true;
        if (w_down & WPAD_CLASSIC_BUTTON_LEFT)  btn.dpad_left = true;
        if (w_down & WPAD_CLASSIC_BUTTON_RIGHT) btn.dpad_right = true;
        if ((w_held & WPAD_CLASSIC_BUTTON_ZR) || (w_held & WPAD_CLASSIC_BUTTON_UP)) {
            in.use_item = true;
        }
        if (w_held & WPAD_CLASSIC_BUTTON_ZL) {
            in.roll = -in.steer;
            in.yaw = 0.0f;
        }
    } else if (exp.type == WPAD_EXP_NUNCHUK) {
        const float nx = NormalizeClassicStick(exp.nunchuk.js.pos.x, exp.nunchuk.js.center.x, exp.nunchuk.js.max.x);
        const float ny = NormalizeClassicStick(exp.nunchuk.js.pos.y, exp.nunchuk.js.center.y, exp.nunchuk.js.max.y);
        nav_ax += nx;
        nav_ay += ny;
        in.steer = std::clamp(in.steer + nx, -1.0f, 1.0f);
        in.yaw = std::clamp(in.yaw + nx, -1.0f, 1.0f);
        in.throttle = std::clamp(in.throttle + ny, -1.0f, 1.0f);
        in.pitch = std::clamp(in.pitch - ny, -1.0f, 1.0f);
        if (w_held & WPAD_BUTTON_A) in.jump = true;
        if (w_held & WPAD_BUTTON_B) in.handbrake = true;
        if (w_held & WPAD_NUNCHUK_BUTTON_Z) in.boost = true;
        if (w_down & WPAD_BUTTON_A) btn.confirm = true;
        if (w_down & WPAD_BUTTON_B) btn.cancel = true;
        if (w_down & WPAD_NUNCHUK_BUTTON_C) btn.ball_cam = true;
        if (w_down & WPAD_BUTTON_PLUS) btn.pause_btn = true;
        if (w_down & WPAD_BUTTON_UP)    btn.dpad_up = true;
        if (w_down & WPAD_BUTTON_DOWN)  btn.dpad_down = true;
        if (w_down & WPAD_BUTTON_LEFT)  btn.dpad_left = true;
        if (w_down & WPAD_BUTTON_RIGHT) btn.dpad_right = true;
        if ((w_held & WPAD_BUTTON_UP) || (w_held & WPAD_BUTTON_1)) {
            in.use_item = true;
        }
    } else {
        // Horizontal Wiimote (held sideways: UP=Left, DOWN=Right, RIGHT=Up, LEFT=Down)
        if (w_held & WPAD_BUTTON_UP)    in.steer = -1.0f;
        if (w_held & WPAD_BUTTON_DOWN)  in.steer = 1.0f;
        if (w_held & WPAD_BUTTON_2)     in.throttle = 1.0f;
        if (w_held & WPAD_BUTTON_1)     in.throttle = -1.0f;
        if (w_held & WPAD_BUTTON_A)     in.jump = true;
        if (w_held & WPAD_BUTTON_B)     in.boost = true;
        if ((w_down & WPAD_BUTTON_2) || (w_down & WPAD_BUTTON_A)) btn.confirm = true;
        if ((w_down & WPAD_BUTTON_1) || (w_down & WPAD_BUTTON_B)) btn.cancel = true;
        if (w_down & WPAD_BUTTON_MINUS) btn.ball_cam = true;
        if (w_down & WPAD_BUTTON_PLUS)  btn.pause_btn = true;
        if (w_down & WPAD_BUTTON_RIGHT) btn.dpad_up = true;
        if (w_down & WPAD_BUTTON_LEFT)  btn.dpad_down = true;
        if (w_down & WPAD_BUTTON_UP)    btn.dpad_left = true;
        if (w_down & WPAD_BUTTON_DOWN)  btn.dpad_right = true;
        if (w_held & WPAD_BUTTON_RIGHT) in.use_item = true;
    }

    // Analog stick discrete edge triggers for smooth menu navigation
    const int cur_x = (nav_ax > 0.55f) ? 1 : ((nav_ax < -0.55f) ? -1 : 0);
    const int cur_y = (nav_ay > 0.55f) ? 1 : ((nav_ay < -0.55f) ? -1 : 0);
    btn.nav_up    = btn.dpad_up    || (cur_y == 1  && nav.prev_y != 1);
    btn.nav_down  = btn.dpad_down  || (cur_y == -1 && nav.prev_y != -1);
    btn.nav_left  = btn.dpad_left  || (cur_x == -1 && nav.prev_x != -1);
    btn.nav_right = btn.dpad_right || (cur_x == 1  && nav.prev_x != 1);
    nav.prev_x = cur_x;
    nav.prev_y = cur_y;

    in.throttle = std::clamp(in.throttle, -1.0f, 1.0f);
    return in;
}

const char* ShortModeName(rl::GameMode m) noexcept {
    switch (m) {
    case rl::GameMode::Soccar:     return "SOCCAR";
    case rl::GameMode::Rumble:     return "RUMBLE";
    case rl::GameMode::Heatseeker: return "HEATSEEK";
    case rl::GameMode::BeachBall:  return "BEACH";
    case rl::GameMode::FreePlay:   return "FREE PLAY";
    default:                       return "SOCCAR";
    }
}

const char* ShortDiffName(rl::BotDifficulty d) noexcept {
    switch (d) {
    case rl::BotDifficulty::Bronze:        return "BRONZE";
    case rl::BotDifficulty::Silver:        return "SILVER";
    case rl::BotDifficulty::Gold:          return "GOLD";
    case rl::BotDifficulty::Platinum:      return "PLAT";
    case rl::BotDifficulty::Diamond:       return "DIAMOND";
    case rl::BotDifficulty::Champion:      return "CHAMP";
    case rl::BotDifficulty::GrandChampion: return "GC";
    case rl::BotDifficulty::SSL:           return "SSL";
    default:                               return "GOLD";
    }
}

constexpr rl::GameMode kWiiModes[5] = {
    rl::GameMode::Soccar,
    rl::GameMode::Rumble,
    rl::GameMode::Heatseeker,
    rl::GameMode::BeachBall,
    rl::GameMode::FreePlay
};

} // namespace

int main() {
    WPAD_Init();
    PAD_Init();
    const bool sd_ok = fatInitDefault();

    rl::wii::GxRenderer renderer;
    if (!renderer.Initialize(sd_ok)) {
        return 1;
    }

    auto audio = std::make_unique<rl::wii::WiiAudio>();
    audio->Initialize(0.78f);

    // Heap-allocated MatchManager (never Wii stack!) — telemetry & neural disabled via Makefile flags
    auto match_mgr = std::make_unique<rl::MatchManager>();

    rl::wii::WiiMenuState menu{};
    menu.screen = rl::wii::WiiMenuScreen::MainMenu;
    menu.cursor = 0;
    menu.mode = rl::GameMode::Soccar;
    menu.team_size = 1;
    menu.bot_diff = rl::BotDifficulty::Gold;

    int mode_idx = 0;
    int car_idx = 0;
    int diff_idx = static_cast<int>(rl::BotDifficulty::Gold);
    uint32_t seed_counter = 1337u;
    char mode_label[48]{};

    rl::Camera cam;
    cam.SetBallCam(true);

    auto apply_human_car_body = [&]() {
        rl::CarLoadout lo{};
        lo.body = menu.car_body;
        match_mgr->SetHumanLoadout(lo);
    };

    auto silence_gameplay_audio = [&]() {
        audio->Synth().SetEngineParams(false, 0.0f, 0.0f, false);
        audio->Synth().SetNearbyCarAudio(false, 0.0f, false, 0.0f, 0.0f);
        audio->Synth().SetDriftIntensity(0.0f);
    };

    auto setup_menu_backdrop = [&]() {
        rl::MatchConfig cfg{};
        cfg.mode = rl::GameMode::FreePlay;
        cfg.team_size = 1;
        cfg.human_team = rl::Team::Blue;
        cfg.num_local_players = 1;
        cfg.random_seed = seed_counter++;
        match_mgr->SetHumanControlled(true);
        apply_human_car_body();
        match_mgr->StartMatch(cfg);
        apply_human_car_body();
        renderer.ClearParticles();
        silence_gameplay_audio();
    };

    auto start_selected_match = [&]() {
        rl::MatchConfig cfg{};
        cfg.random_seed = seed_counter++;
        cfg.human_team = rl::Team::Blue;
        cfg.num_local_players = 1;
        cfg.mode = menu.mode;
        cfg.bot_difficulty = menu.bot_diff;
        if (menu.mode == rl::GameMode::FreePlay) {
            cfg.team_size = 1;
            cfg.freeplay.boost_mode = rl::TrainingBoostMode::Unlimited;
            std::snprintf(mode_label, sizeof(mode_label), "FREE PLAY");
        } else {
            cfg.team_size = static_cast<uint8_t>(std::clamp(menu.team_size, 1, 3));
            cfg.match_duration_sec = rl::cfg::SOCCAR_MATCH_SECONDS;
            std::snprintf(mode_label, sizeof(mode_label), "%s %dV%d %s",
                          ShortModeName(cfg.mode), cfg.team_size, cfg.team_size,
                          ShortDiffName(cfg.bot_difficulty));
        }
        match_mgr->SetHumanControlled(true);
        apply_human_car_body();
        match_mgr->StartMatch(cfg);
        apply_human_car_body();
        renderer.ClearParticles();

        const rl::PhysicsSnapshot snap = match_mgr->GetRenderSnapshot(1.0f);
        const uint8_t hid = match_mgr->HumanCarId(0);
        if (hid < snap.num_cars) {
            cam.Reset(snap.cars[hid].pos, snap.cars[hid].orient, snap.ball.pos);
        }
        menu.screen = rl::wii::WiiMenuScreen::None;
        menu.cursor = 0;
    };

    setup_menu_backdrop();

    float time_sec = 0.0f;
    constexpr float kFrameDt = 1.0f / 60.0f;
    rl::MatchPhase prev_phase = match_mgr->State().phase;
    bool prev_replay_exploded = false;
    StickNavState stick_nav{};

    while (true) {
        WiiButtons btn{};
        const rl::CarInput cin = SampleWiiInput(btn, stick_nav);
        if (btn.exit_app) {
            break;
        }

        // =====================================================================
        // 1. MAIN MENU STATE (Live 3D Hero Car + Arena + Native GX Menu)
        // =====================================================================
        if (menu.screen == rl::wii::WiiMenuScreen::MainMenu) {
            constexpr int kMainMenuRows = 6;
            if (btn.nav_up) {
                menu.cursor = (menu.cursor + kMainMenuRows - 1) % kMainMenuRows;
                audio->Synth().TriggerUiHover();
            } else if (btn.nav_down) {
                menu.cursor = (menu.cursor + 1) % kMainMenuRows;
                audio->Synth().TriggerUiHover();
            }

            if (btn.nav_left || btn.nav_right) {
                const int dir = btn.nav_right ? 1 : -1;
                if (menu.cursor == 1) {
                    mode_idx = (mode_idx + dir + 5) % 5;
                    menu.mode = kWiiModes[mode_idx];
                    audio->Synth().TriggerUiToggle();
                } else if (menu.cursor == 2) {
                    car_idx = (car_idx + dir + static_cast<int>(rl::cosmetics::NUM_CAR_BODIES)) %
                              static_cast<int>(rl::cosmetics::NUM_CAR_BODIES);
                    menu.car_body = static_cast<rl::CarBodyId>(car_idx);
                    apply_human_car_body();
                    match_mgr->MutableWorld().SyncSnapshots();
                    audio->Synth().TriggerUiEquip();
                } else if (menu.cursor == 3 && menu.mode != rl::GameMode::FreePlay) {
                    menu.team_size = ((menu.team_size - 1 + dir + 3) % 3) + 1;
                    audio->Synth().TriggerUiToggle();
                } else if (menu.cursor == 4 && menu.mode != rl::GameMode::FreePlay) {
                    diff_idx = (diff_idx + dir + 8) % 8;
                    menu.bot_diff = static_cast<rl::BotDifficulty>(diff_idx);
                    audio->Synth().TriggerUiToggle();
                }
            }

            if (btn.pause_btn || (btn.confirm && menu.cursor == 0)) {
                audio->Synth().TriggerUiSelect();
                start_selected_match();
                prev_phase = match_mgr->State().phase;
            } else if (btn.confirm && menu.cursor == 1) {
                mode_idx = (mode_idx + 1) % 5;
                menu.mode = kWiiModes[mode_idx];
                audio->Synth().TriggerUiToggle();
            } else if (btn.confirm && menu.cursor == 2) {
                car_idx = (car_idx + 1) % static_cast<int>(rl::cosmetics::NUM_CAR_BODIES);
                menu.car_body = static_cast<rl::CarBodyId>(car_idx);
                apply_human_car_body();
                match_mgr->MutableWorld().SyncSnapshots();
                audio->Synth().TriggerUiEquip();
            } else if (btn.confirm && menu.cursor == 3 && menu.mode != rl::GameMode::FreePlay) {
                menu.team_size = (menu.team_size % 3) + 1;
                audio->Synth().TriggerUiToggle();
            } else if (btn.confirm && menu.cursor == 4 && menu.mode != rl::GameMode::FreePlay) {
                diff_idx = (diff_idx + 1) % 8;
                menu.bot_diff = static_cast<rl::BotDifficulty>(diff_idx);
                audio->Synth().TriggerUiToggle();
            } else if (btn.confirm && menu.cursor == 5) {
                audio->Synth().TriggerUiBack();
                break;
            }

            silence_gameplay_audio();
            time_sec += kFrameDt;
            const rl::PhysicsSnapshot snap = match_mgr->GetRenderSnapshot(1.0f);
            const uint8_t hid = match_mgr->HumanCarId(0);
            if (hid < snap.num_cars) {
                cam.SetMainMenuHero(time_sec, snap.cars[hid].pos);
            } else {
                cam.SetMenuOrbit(time_sec);
            }
            renderer.SetSimTimeMs(0.0f);
            renderer.RenderFrame(snap, match_mgr->State(), cam,
                                 match_mgr->World().GetBoostPads(),
                                 hid, mode_label, time_sec, menu);
            continue;
        }

        // =====================================================================
        // 2. IN-GAME PAUSE MENU STATE (Frozen 3D Scene + GX Overlay)
        // =====================================================================
        if (menu.screen == rl::wii::WiiMenuScreen::PauseMenu) {
            if (btn.nav_up) {
                menu.cursor = (menu.cursor + 2) % 3;
                audio->Synth().TriggerUiHover();
            } else if (btn.nav_down) {
                menu.cursor = (menu.cursor + 1) % 3;
                audio->Synth().TriggerUiHover();
            }

            if (btn.cancel || btn.pause_btn) {
                audio->Synth().TriggerUiBack();
                menu.screen = rl::wii::WiiMenuScreen::None;
            } else if (btn.confirm) {
                if (menu.cursor == 0) {
                    audio->Synth().TriggerUiSelect();
                    menu.screen = rl::wii::WiiMenuScreen::None;
                } else if (menu.cursor == 1) {
                    audio->Synth().TriggerUiSelect();
                    if (match_mgr->State().mode == rl::GameMode::FreePlay) {
                        match_mgr->ExecuteFreePlayCommand(rl::FreePlayCommand::ResetBall);
                        menu.screen = rl::wii::WiiMenuScreen::None;
                    } else {
                        start_selected_match();
                        prev_phase = match_mgr->State().phase;
                    }
                } else {
                    audio->Synth().TriggerUiBack();
                    menu.screen = rl::wii::WiiMenuScreen::MainMenu;
                    menu.cursor = 0;
                    setup_menu_backdrop();
                }
            }

            silence_gameplay_audio();
            const rl::PhysicsSnapshot snap = match_mgr->GetRenderSnapshot(1.0f);
            renderer.RenderFrame(snap, match_mgr->State(), cam,
                                 match_mgr->World().GetBoostPads(),
                                 match_mgr->HumanCarId(0), mode_label, time_sec, menu);
            continue;
        }

        // =====================================================================
        // 3. ACTIVE GAMEPLAY STATE (120 Hz Physics, 60 FPS GX + AESND Audio)
        // =====================================================================
        if (btn.ball_cam) {
            cam.ToggleBallCam();
        }

        if (match_mgr->State().phase == rl::MatchPhase::MatchOver) {
            if (btn.confirm || btn.pause_btn) {
                audio->Synth().TriggerUiSelect();
                start_selected_match();
                prev_phase = match_mgr->State().phase;
            } else if (btn.cancel) {
                audio->Synth().TriggerUiBack();
                menu.screen = rl::wii::WiiMenuScreen::MainMenu;
                menu.cursor = 0;
                setup_menu_backdrop();
                continue;
            }
        } else if (btn.pause_btn) {
            audio->Synth().TriggerUiSelect();
            menu.screen = rl::wii::WiiMenuScreen::PauseMenu;
            menu.cursor = 0;
            silence_gameplay_audio();
            continue;
        } else if (btn.confirm && match_mgr->State().phase == rl::MatchPhase::ReplayPlayback) {
            match_mgr->CastReplaySkipVote(0);
        }

        // Free Play quick D-Pad ball drills
        if (match_mgr->State().mode == rl::GameMode::FreePlay) {
            if (btn.dpad_down)       match_mgr->ExecuteFreePlayCommand(rl::FreePlayCommand::ResetBall);
            else if (btn.dpad_left)  match_mgr->ExecuteFreePlayCommand(rl::FreePlayCommand::PassBall);
            else if (btn.dpad_right) match_mgr->ExecuteFreePlayCommand(rl::FreePlayCommand::LaunchBall);
            else if (btn.dpad_up)    match_mgr->ExecuteFreePlayCommand(rl::FreePlayCommand::TakePossession);
        }

        // 2 ticks at 120 Hz per 60 Hz Wii VSync frame
        const u64 sim_t0 = gettime();
        rl::StepEvents merged_ev{};
        for (int step = 0; step < 2; ++step) {
            match_mgr->Step(cin);
            const rl::StepEvents& sev = match_mgr->LastStepEvents();
            if (sev.num_ball_touches > 0 && merged_ev.num_ball_touches == 0) {
                merged_ev.num_ball_touches = sev.num_ball_touches;
                merged_ev.ball_touches = sev.ball_touches;
            }
            if (sev.ball_hit_backboard) {
                merged_ev.ball_hit_backboard = true;
                merged_ev.backboard_hit_speed = std::max(merged_ev.backboard_hit_speed, sev.backboard_hit_speed);
            }
            if (sev.num_boost_pickups > 0 && merged_ev.num_boost_pickups == 0) {
                merged_ev.num_boost_pickups = sev.num_boost_pickups;
                merged_ev.boost_pickups = sev.boost_pickups;
            }
            if (sev.num_demos > 0 && merged_ev.num_demos == 0) {
                merged_ev.num_demos = sev.num_demos;
                merged_ev.demos = sev.demos;
            }
            if (sev.goal_scored) {
                merged_ev.goal_scored = true;
                merged_ev.scoring_team = sev.scoring_team;
            }
        }
        const u64 sim_t1 = gettime();
        renderer.SetSimTimeMs(static_cast<float>(ticks_to_microsecs(sim_t1 - sim_t0)) * 0.001f);

        const rl::MatchState& ms = match_mgr->State();
        const rl::PhysicsSnapshot snap = match_mgr->GetRenderSnapshot(1.0f);
        const uint8_t hid = match_mgr->HumanCarId(0);
        const bool phase_changed = (ms.phase != prev_phase);
        prev_phase = ms.phase;

        if (ms.phase == rl::MatchPhase::ReplayPlayback) {
            const rl::Team scoring_team = static_cast<rl::Team>(ms.last_scoring_team);
            const float dur = std::max(0.1f, ms.replay_duration_sec);
            const float progress = std::clamp(1.0f - (ms.phase_timer / dur), 0.0f, 1.0f);
            if (phase_changed) {
                prev_replay_exploded = false;
                renderer.ClearParticles();
                cam.ResetReplay(snap, ms.last_scorer_car_id, scoring_team);
            }
            if (snap.ball.is_exploded && !prev_replay_exploded) {
                prev_replay_exploded = true;
                merged_ev.goal_scored = true;
                merged_ev.scoring_team = scoring_team;
            }
            cam.UpdateReplay(kFrameDt, snap, ms.last_scorer_car_id, scoring_team, progress);
        } else {
            prev_replay_exploded = false;
            if (hid < snap.num_cars) {
                if (phase_changed &&
                    (ms.phase == rl::MatchPhase::KickoffCountdown ||
                     ms.phase == rl::MatchPhase::OvertimeCountdown)) {
                    renderer.ClearParticles();
                    cam.Reset(snap.cars[hid].pos, snap.cars[hid].orient, snap.ball.pos);
                }
                cam.Update(kFrameDt, snap.cars[hid], snap.ball.pos);
            }
        }

        // Update 3D spatial audio (AESND) & GX particles
        audio->Synth().SetListener(cam.Position(), cam.Target() - cam.Position(), cam.Up());
        audio->Synth().UpdateFromFrame(snap, ms, merged_ev, cin, hid);
        audio->Synth().UpdateRumbleAndLandingAudio(snap, ms, hid);
        renderer.EmitStepEvents(snap, merged_ev);
        renderer.EmitCarEffects(snap, ms, kFrameDt);

        time_sec += kFrameDt;
        renderer.RenderFrame(snap, ms, cam, match_mgr->World().GetBoostPads(), hid, mode_label, time_sec, menu);
    }

    audio->Shutdown();
    renderer.Shutdown();
    return 0;
}
