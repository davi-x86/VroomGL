#include "core/constants.hpp"
#include "core/types.hpp"
#include "game/kickoffs.hpp"
#include "physics/physics_world.hpp"
#include "render/camera.hpp"
#include "wii/gx_renderer.hpp"

#include <gccore.h>
#include <wiiuse/wpad.h>

#include <algorithm>
#include <cmath>
#include <memory>

namespace {

float NormalizeStick(s8 val, float deadzone = 0.14f) noexcept {
    const float f = std::clamp(static_cast<float>(val) / 100.0f, -1.0f, 1.0f);
    if (std::fabs(f) < deadzone) {
        return 0.0f;
    }
    return f;
}

float NormalizeClassicStick(u16 val, u16 center, u16 max_val, float deadzone = 0.14f) noexcept {
    const float span = static_cast<float>(std::max<int>(1, static_cast<int>(max_val) - static_cast<int>(center)));
    const float f = std::clamp((static_cast<float>(val) - static_cast<float>(center)) / span, -1.0f, 1.0f);
    if (std::fabs(f) < deadzone) {
        return 0.0f;
    }
    return f;
}

rl::CarInput SampleWiiInput(bool& out_ball_cam_edge, bool& out_reset_edge, bool& out_exit) noexcept {
    WPAD_ScanPads();
    PAD_ScanPads();

    rl::CarInput in{};
    out_ball_cam_edge = false;
    out_reset_edge = false;
    out_exit = false;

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
        if (pad_down & PAD_BUTTON_Y) out_ball_cam_edge = true;
        if (pad_down & PAD_BUTTON_START) out_reset_edge = true;
        if (pad_held & PAD_TRIGGER_Z) {
            in.roll = -sx;
            in.yaw = 0.0f;
        }
    }

    // 2. Wiimote + Nunchuk / Classic Controller (Channel 0)
    const u32 w_held = WPAD_ButtonsHeld(0);
    const u32 w_down = WPAD_ButtonsDown(0);
    if (w_down & WPAD_BUTTON_HOME) {
        out_exit = true;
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
        if (w_down & WPAD_CLASSIC_BUTTON_Y) out_ball_cam_edge = true;
        if (w_down & WPAD_CLASSIC_BUTTON_PLUS) out_reset_edge = true;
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
        if (w_down & WPAD_NUNCHUK_BUTTON_C) out_ball_cam_edge = true;
        if (w_down & WPAD_BUTTON_PLUS) out_reset_edge = true;
    } else {
        // Sideways Wiimote fallback
        if (w_held & WPAD_BUTTON_UP)    in.steer = -1.0f;
        if (w_held & WPAD_BUTTON_DOWN)  in.steer = 1.0f;
        if (w_held & WPAD_BUTTON_2)     in.throttle = 1.0f;
        if (w_held & WPAD_BUTTON_1)     in.throttle = -1.0f;
        if (w_held & WPAD_BUTTON_A)     in.jump = true;
        if (w_held & WPAD_BUTTON_B)     in.boost = true;
        if (w_down & WPAD_BUTTON_MINUS) out_ball_cam_edge = true;
        if (w_down & WPAD_BUTTON_PLUS)  out_reset_edge = true;
    }

    in.throttle = std::clamp(in.throttle, -1.0f, 1.0f);
    return in;
}

} // namespace

int main() {
    WPAD_Init();
    PAD_Init();

    rl::wii::GxRenderer renderer;
    if (!renderer.Initialize()) {
        return 1;
    }

    // Allocate PhysicsWorld on the heap (ReplayRingBuffer is too large for Wii stack)
    rl::MatchConfig cfg{};
    cfg.mode = rl::GameMode::FreePlay;
    cfg.team_size = 1;
    auto world = std::make_unique<rl::PhysicsWorld>(cfg);
    rl::SetupKickoff(*world, 1, 0);
    world->SetReplayRecordingEnabled(false);

    rl::Camera cam;
    cam.SetBallCam(true);
    {
        const auto& s = world->CurrentSnapshot();
        if (s.num_cars > 0) {
            cam.Reset(s.cars[0].pos, s.cars[0].orient, s.ball.pos);
        }
    }

    float time_sec = 0.0f;
    constexpr float kFrameDt = 1.0f / 60.0f;

    while (true) {
        bool ball_cam_edge = false;
        bool reset_edge = false;
        bool exit_req = false;
        const rl::CarInput cin = SampleWiiInput(ball_cam_edge, reset_edge, exit_req);
        if (exit_req) {
            break;
        }
        if (ball_cam_edge) {
            cam.ToggleBallCam();
        }
        if (reset_edge) {
            rl::SetupKickoff(*world, 1, 0);
            const auto& s = world->CurrentSnapshot();
            if (s.num_cars > 0) {
                cam.Reset(s.cars[0].pos, s.cars[0].orient, s.ball.pos);
            }
        }

        // 2 physics ticks at 120 Hz per 60 Hz Wii VSync frame
        for (int step = 0; step < 2; ++step) {
            if (world->NumCars() > 0) {
                world->MutableCar(0).boost = rl::cfg::CAR_BOOST_MAX; // Unlimited Free Play boost
                world->SetCarInput(0, cin);
            }
            world->Step(rl::cfg::DT);
            if (world->LastStepEvents().goal_scored) {
                rl::SetupKickoff(*world, 1, 0);
            }
        }

        const rl::PhysicsSnapshot& snap = world->CurrentSnapshot();
        if (snap.num_cars > 0) {
            cam.Update(kFrameDt, snap.cars[0], snap.ball.pos);
        }

        time_sec += kFrameDt;
        renderer.RenderFrame(snap, cam, world->GetBoostPads(), time_sec);
    }

    renderer.Shutdown();
    return 0;
}
