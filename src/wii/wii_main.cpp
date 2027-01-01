#include "core/constants.hpp"
#include "core/types.hpp"
#include "game/match_manager.hpp"
#include "render/camera.hpp"
#include "wii/gx_renderer.hpp"
#include "wii/wii_audio.hpp"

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
    bool start_reset = false;
    bool skip_replay = false;
    bool mode_next = false;
    bool mode_prev = false;
    bool diff_up = false;
    bool diff_down = false;
    bool exit_app = false;
};

rl::CarInput SampleWiiInput(WiiButtons& btn) noexcept {
    WPAD_ScanPads();
    PAD_ScanPads();

    rl::CarInput in{};
    btn = WiiButtons{};

    // 1. GameCube Controller (Port 0)
    const u32 pad_held = PAD_ButtonsHeld(0);
    const u32 pad_down = PAD_ButtonsDown(0);
    if (pad_held || pad_down || std::abs(PAD_StickX(0)) > 12 || std::abs(PAD_StickY(0)) > 12) {
        const float sx = NormalizeStick(PAD_StickX(0));
        const float sy = NormalizeStick(PAD_StickY(0));
        in.steer = sx;
        in.yaw = sx;
        in.pitch = -sy;
        in.throttle += static_cast<float>(PAD_TriggerR(0)) / 255.0f;
        in.throttle -= static_cast<float>(PAD_TriggerL(0)) / 255.0f;
        if (pad_held & PAD_BUTTON_A) in.jump = true;
        if (pad_held & PAD_BUTTON_B) in.boost = true;
        if (pad_held & PAD_BUTTON_X) in.handbrake = true;
        if (pad_down & PAD_BUTTON_A) btn.skip_replay = true;
        if (pad_down & PAD_BUTTON_Y) btn.ball_cam = true;
        if (pad_down & PAD_BUTTON_START) btn.start_reset = true;
        if (pad_down & PAD_BUTTON_RIGHT) btn.mode_next = true;
        if (pad_down & PAD_BUTTON_LEFT)  btn.mode_prev = true;
        if (pad_down & PAD_BUTTON_UP)    btn.diff_up = true;
        if (pad_down & PAD_BUTTON_DOWN)  btn.diff_down = true;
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
        if (w_down & WPAD_CLASSIC_BUTTON_A) btn.skip_replay = true;
        if (w_down & WPAD_CLASSIC_BUTTON_Y) btn.ball_cam = true;
        if (w_down & WPAD_CLASSIC_BUTTON_PLUS) btn.start_reset = true;
        if (w_down & WPAD_CLASSIC_BUTTON_RIGHT) btn.mode_next = true;
        if (w_down & WPAD_CLASSIC_BUTTON_LEFT)  btn.mode_prev = true;
        if (w_down & WPAD_CLASSIC_BUTTON_UP)    btn.diff_up = true;
        if (w_down & WPAD_CLASSIC_BUTTON_DOWN)  btn.diff_down = true;
        if (w_held & WPAD_CLASSIC_BUTTON_ZL) {
            in.roll = -in.steer;
            in.yaw = 0.0f;
        }
    } else if (exp.type == WPAD_EXP_NUNCHUK) {
        const float nx = NormalizeClassicStick(exp.nunchuk.js.pos.x, exp.nunchuk.js.center.x, exp.nunchuk.js.max.x);
        const float ny = NormalizeClassicStick(exp.nunchuk.js.pos.y, exp.nunchuk.js.center.y, exp.nunchuk.js.max.y);
        in.steer = std::clamp(in.steer + nx, -1.0f, 1.0f);
        in.yaw = std::clamp(in.yaw + nx, -1.0f, 1.0f);
        in.throttle = std::clamp(in.throttle + ny, -1.0f, 1.0f);
        in.pitch = std::clamp(in.pitch - ny, -1.0f, 1.0f);
        if (w_held & WPAD_BUTTON_A) in.jump = true;
        if (w_held & WPAD_BUTTON_B) in.handbrake = true;
        if (w_held & WPAD_NUNCHUK_BUTTON_Z) in.boost = true;
        if (w_down & WPAD_BUTTON_A) btn.skip_replay = true;
        if (w_down & WPAD_NUNCHUK_BUTTON_C) btn.ball_cam = true;
        if (w_down & WPAD_BUTTON_PLUS) btn.start_reset = true;
        if (w_down & WPAD_BUTTON_RIGHT) btn.mode_next = true;
        if (w_down & WPAD_BUTTON_LEFT)  btn.mode_prev = true;
        if (w_down & WPAD_BUTTON_UP)    btn.diff_up = true;
        if (w_down & WPAD_BUTTON_DOWN)  btn.diff_down = true;
    } else {
        if (w_held & WPAD_BUTTON_UP)    in.steer = -1.0f;
        if (w_held & WPAD_BUTTON_DOWN)  in.steer = 1.0f;
        if (w_held & WPAD_BUTTON_2)     in.throttle = 1.0f;
        if (w_held & WPAD_BUTTON_1)     in.throttle = -1.0f;
        if (w_held & WPAD_BUTTON_A)     in.jump = true;
        if (w_held & WPAD_BUTTON_B)     in.boost = true;
        if (w_down & WPAD_BUTTON_2)     btn.skip_replay = true;
        if (w_down & WPAD_BUTTON_MINUS) btn.ball_cam = true;
        if (w_down & WPAD_BUTTON_PLUS)  btn.start_reset = true;
    }

    in.throttle = std::clamp(in.throttle, -1.0f, 1.0f);
    return in;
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

} // namespace

int main() {
    WPAD_Init();
    PAD_Init();

    rl::wii::GxRenderer renderer;
    if (!renderer.Initialize()) {
        return 1;
    }

    auto audio = std::make_unique<rl::wii::WiiAudio>();
    audio->Initialize(0.78f);

    // Allocate MatchManager on heap (never Wii stack!) — telemetry completely disabled via -DVROOM_NO_TELEMETRY
    auto match_mgr = std::make_unique<rl::MatchManager>();

    // Mode slots: 0 = 1v1 Soccar, 1 = 2v2 Soccar, 2 = 3v3 Soccar, 3 = Free Play
    int mode_slot = 0;
    int diff_idx = static_cast<int>(rl::BotDifficulty::Gold); // 0..7 (Bronze..SSL)
    uint32_t seed_counter = 1337u;
    char mode_label[48]{};

    rl::Camera cam;
    cam.SetBallCam(true);

    auto start_selected_match = [&]() {
        rl::MatchConfig cfg{};
        cfg.random_seed = seed_counter++;
        cfg.human_team = rl::Team::Blue;
        cfg.num_local_players = 1;
        cfg.bot_difficulty = static_cast<rl::BotDifficulty>(diff_idx);
        if (mode_slot == 3) {
            cfg.mode = rl::GameMode::FreePlay;
            cfg.team_size = 1;
            cfg.freeplay.boost_mode = rl::TrainingBoostMode::Unlimited;
            std::snprintf(mode_label, sizeof(mode_label), "FREE PLAY");
        } else {
            cfg.mode = rl::GameMode::Soccar;
            cfg.team_size = static_cast<uint8_t>(mode_slot + 1);
            cfg.match_duration_sec = rl::cfg::SOCCAR_MATCH_SECONDS;
            std::snprintf(mode_label, sizeof(mode_label), "%dV%d %s",
                          mode_slot + 1, mode_slot + 1, ShortDiffName(cfg.bot_difficulty));
        }
        match_mgr->SetHumanControlled(true);
        match_mgr->StartMatch(cfg);
        renderer.ClearParticles();

        const rl::PhysicsSnapshot snap = match_mgr->GetRenderSnapshot(1.0f);
        const uint8_t hid = match_mgr->HumanCarId(0);
        if (hid < snap.num_cars) {
            cam.Reset(snap.cars[hid].pos, snap.cars[hid].orient, snap.ball.pos);
        }
    };

    start_selected_match();

    float time_sec = 0.0f;
    constexpr float kFrameDt = 1.0f / 60.0f;
    rl::MatchPhase prev_phase = match_mgr->State().phase;

    while (true) {
        WiiButtons btn{};
        const rl::CarInput cin = SampleWiiInput(btn);
        if (btn.exit_app) {
            break;
        }
        if (btn.ball_cam) {
            cam.ToggleBallCam();
        }
        if (btn.mode_next) {
            mode_slot = (mode_slot + 1) % 4;
            start_selected_match();
        } else if (btn.mode_prev) {
            mode_slot = (mode_slot + 3) % 4;
            start_selected_match();
        } else if (btn.diff_up) {
            diff_idx = (diff_idx + 1) % 8;
            start_selected_match();
        } else if (btn.diff_down) {
            diff_idx = (diff_idx + 7) % 8;
            start_selected_match();
        } else if (btn.start_reset) {
            if (mode_slot == 3) {
                match_mgr->ExecuteFreePlayCommand(rl::FreePlayCommand::ResetBall);
            } else if (match_mgr->State().phase == rl::MatchPhase::ReplayPlayback) {
                match_mgr->CastReplaySkipVote(0);
            } else {
                start_selected_match();
            }
        } else if (btn.skip_replay && match_mgr->State().phase == rl::MatchPhase::ReplayPlayback) {
            match_mgr->CastReplaySkipVote(0);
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
                renderer.ClearParticles();
                cam.ResetReplay(snap, ms.last_scorer_car_id, scoring_team);
            }
            cam.UpdateReplay(kFrameDt, snap, ms.last_scorer_car_id, scoring_team, progress);
        } else if (hid < snap.num_cars) {
            if (phase_changed &&
                (ms.phase == rl::MatchPhase::KickoffCountdown ||
                 ms.phase == rl::MatchPhase::OvertimeCountdown)) {
                renderer.ClearParticles();
                cam.Reset(snap.cars[hid].pos, snap.cars[hid].orient, snap.ball.pos);
            }
            cam.Update(kFrameDt, snap.cars[hid], snap.ball.pos);
        }

        // Update 3D spatial audio (AESND) & GX particles
        audio->Synth().SetListener(cam.Position(), cam.Target() - cam.Position(), cam.Up());
        audio->Synth().UpdateFromFrame(snap, ms, merged_ev, cin, hid);
        audio->Synth().UpdateRumbleAndLandingAudio(snap, ms, hid);
        renderer.EmitStepEvents(snap, merged_ev);
        renderer.EmitCarEffects(snap, kFrameDt);

        time_sec += kFrameDt;
        renderer.RenderFrame(snap, ms, cam, match_mgr->World().GetBoostPads(), hid, mode_label, time_sec);
    }

    audio->Shutdown();
    renderer.Shutdown();
    return 0;
}
