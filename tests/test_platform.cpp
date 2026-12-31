#include "test_harness.hpp"

#include "app/application.hpp"
#include "audio/synth_audio.hpp"
#include "core/constants.hpp"
#include "core/cosmetics.hpp"
#include "core/game_events.hpp"
#include "core/types.hpp"
#include "game/match_manager.hpp"
#include "input/input_manager.hpp"
#include "render/camera.hpp"
#include "render/decal_manager.hpp"
#include "render/game_feel.hpp"
#include "render/gl_loader.hpp"
#include "render/mesh_gen.hpp"
#include "render/obj_loader.hpp"
#include "render/particles.hpp"
#include "render/renderer.hpp"
#include "render/shader.hpp"
#include "ui/bitmap_font.hpp"
#include "ui/menu_hud.hpp"
#include "ui/procedural_art.hpp"

#include <SDL2/SDL.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

void VerifyMeshValid(const rl::MeshData& m, bool is_triangle_mesh = true, bool check_unit_normals = true) {
    RL_ASSERT(!m.vertices.empty());
    RL_ASSERT(!m.indices.empty());
    for (uint32_t idx : m.indices) {
        RL_ASSERT(idx < m.vertices.size());
    }
    for (const auto& v : m.vertices) {
        RL_ASSERT(std::isfinite(v.pos.x) && std::isfinite(v.pos.y) && std::isfinite(v.pos.z));
        RL_ASSERT(std::isfinite(v.normal.x) && std::isfinite(v.normal.y) && std::isfinite(v.normal.z));
        RL_ASSERT(std::isfinite(v.color.x) && std::isfinite(v.color.y) && std::isfinite(v.color.z));
        if (check_unit_normals) {
            RL_ASSERT_NEAR(v.normal.Length(), 1.0f, 1e-3f);
        }
    }
    if (is_triangle_mesh) {
        RL_ASSERT_EQ(m.indices.size() % 3, static_cast<size_t>(0));
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            const auto& v0 = m.vertices[m.indices[i + 0]];
            const auto& v1 = m.vertices[m.indices[i + 1]];
            const auto& v2 = m.vertices[m.indices[i + 2]];
            const rl::Vec3 geom_n = (v1.pos - v0.pos).Cross(v2.pos - v0.pos);
            RL_ASSERT(geom_n.Dot(v0.normal) > 0.0f);
        }
    }
}

} // namespace

RL_TEST(Platform_ProceduralMeshesValid) {
    VerifyMeshValid(rl::mesh_gen::GenerateArenaFloor());
    VerifyMeshValid(rl::mesh_gen::GenerateArenaWalls());
    VerifyMeshValid(rl::mesh_gen::GenerateArenaCeilingGridLines(), false);
    VerifyMeshValid(rl::mesh_gen::GenerateOctaneCar());
    VerifyMeshValid(rl::mesh_gen::GenerateWheel());
    VerifyMeshValid(rl::mesh_gen::GenerateUnitSphere());
    VerifyMeshValid(rl::mesh_gen::GenerateFlatRing(0.8f, 1.0f));
    VerifyMeshValid(rl::mesh_gen::GenerateBoostPadBase());
    VerifyMeshValid(rl::mesh_gen::GenerateRumbleSpikes());
    VerifyMeshValid(rl::mesh_gen::GenerateUnitCube());

    rl::MeshData ball = rl::mesh_gen::GenerateBall(rl::cfg::BALL_RADIUS, 2);
    VerifyMeshValid(ball);
    RL_ASSERT(ball.indices.size() % 3 == 0);
    for (const auto& v : ball.vertices) {
        RL_ASSERT_NEAR(v.pos.Length(), rl::cfg::BALL_RADIUS, 1e-2f);
    }

    const float beach_r = rl::cfg::BALL_RADIUS * 1.35f;
    rl::MeshData beach_ball = rl::mesh_gen::GenerateBeachBall(beach_r);
    VerifyMeshValid(beach_ball);
    for (const auto& v : beach_ball.vertices) {
        RL_ASSERT_NEAR(v.pos.Length(), beach_r, 1e-2f);
    }

    // Verify all 6 car bodies have valid meshes and painted UV coordinates in [0, 1]
    for (size_t i = 0; i < rl::cosmetics::NUM_CAR_BODIES; ++i) {
        const auto body_id = static_cast<rl::CarBodyId>(i);
        const rl::MeshData body = rl::mesh_gen::GenerateCarBody(body_id);
        VerifyMeshValid(body);
        size_t uv_mapped_verts = 0;
        for (const auto& v : body.vertices) {
            RL_ASSERT(std::isfinite(v.u) && std::isfinite(v.v));
            if (v.u >= 0.0f && v.v >= 0.0f) {
                RL_ASSERT(v.u <= 1.001f && v.v <= 1.001f);
                ++uv_mapped_verts;
            }
        }
        RL_ASSERT(uv_mapped_verts >= 24);
        const rl::Vec3 mount = rl::mesh_gen::TopperMountPos(body_id);
        RL_ASSERT(std::isfinite(mount.x) && std::isfinite(mount.y) && std::isfinite(mount.z));
        RL_ASSERT(mount.z > 20.0f);
    }

    // Verify all 6 styled wheels and all 5 non-empty toppers
    for (size_t i = 0; i < rl::cosmetics::NUM_WHEEL_STYLES; ++i) {
        VerifyMeshValid(rl::mesh_gen::GenerateWheelStyled(static_cast<rl::WheelStyle>(i)));
    }
    for (size_t i = 1; i < rl::cosmetics::NUM_TOPPER_STYLES; ++i) {
        VerifyMeshValid(rl::mesh_gen::GenerateTopper(static_cast<rl::TopperStyle>(i)));
    }
}

RL_TEST(Platform_TakumiRXTMeshGeometry) {
    const rl::MeshData mesh = rl::mesh_gen::GenerateCarBody(rl::CarBodyId::TakumiRXT);
    VerifyMeshValid(mesh);

    const size_t tris = mesh.indices.size() / 3;
    RL_ASSERT(tris >= 1200 && tris <= 2200);

    size_t uv_mapped_verts = 0;
    float min_x = 1e9f, max_x = -1e9f;
    float min_y = 1e9f, max_y = -1e9f;
    float min_z = 1e9f, max_z = -1e9f;

    for (const auto& v : mesh.vertices) {
        RL_ASSERT(std::isfinite(v.u) && std::isfinite(v.v));
        if (v.u >= 0.0f || v.v >= 0.0f) {
            RL_ASSERT(v.u >= 0.0f && v.u <= 1.0f);
            RL_ASSERT(v.v >= 0.0f && v.v <= 1.0f);
            ++uv_mapped_verts;
        }
        min_x = std::min(min_x, v.pos.x);
        max_x = std::max(max_x, v.pos.x);
        min_y = std::min(min_y, v.pos.y);
        max_y = std::max(max_y, v.pos.y);
        min_z = std::min(min_z, v.pos.z);
        max_z = std::max(max_z, v.pos.z);
    }

    RL_ASSERT(uv_mapped_verts >= 100);
    RL_ASSERT(min_x >= -56.0f && max_x <= 76.0f);
    RL_ASSERT(std::fabs(min_y) <= 43.0f && std::fabs(max_y) <= 43.0f);
    RL_ASSERT(min_z >= 2.0f && max_z <= 40.5f);

    // Wheel-well clearance around all 4 authentic RL wheel centers (+38/-34, ±30.5f, +10.5f, R=12.5)
    auto check_wheel_clearance = [](const rl::Vec3& p) {
        const float ay = std::fabs(p.y);
        if (ay >= 24.5f && ay <= 36.5f) {
            for (float cx : {38.0f, -34.0f}) {
                RL_ASSERT(std::hypot(p.x - cx, p.z - 10.5f) >= 13.6f);
            }
        }
    };

    for (const auto& v : mesh.vertices) {
        check_wheel_clearance(v.pos);
    }
    for (size_t i = 0; i < mesh.indices.size(); i += 3) {
        const rl::Vec3 tri[3] = {
            mesh.vertices[mesh.indices[i + 0]].pos,
            mesh.vertices[mesh.indices[i + 1]].pos,
            mesh.vertices[mesh.indices[i + 2]].pos,
        };
        for (int e = 0; e < 3; ++e) {
            const rl::Vec3& a = tri[e];
            const rl::Vec3& b = tri[(e + 1) % 3];
            const rl::Vec3 mid = rl::Vec3::Lerp(a, b, 0.5f);
            const bool in_band =
                (std::fabs(a.y) >= 24.5f && std::fabs(a.y) <= 36.5f) ||
                (std::fabs(b.y) >= 24.5f && std::fabs(b.y) <= 36.5f) ||
                (std::fabs(mid.y) >= 24.5f && std::fabs(mid.y) <= 36.5f);
            if (in_band) {
                for (float t : {0.25f, 0.50f, 0.75f}) {
                    check_wheel_clearance(rl::Vec3::Lerp(a, b, t));
                }
            } else {
                // Still check quartiles in case an edge straddles [24.5f, 36.5f]
                for (float t : {0.25f, 0.75f}) {
                    check_wheel_clearance(rl::Vec3::Lerp(a, b, t));
                }
            }
        }
    }

    // Roof height near TopperMountPos(CarBodyId::TakumiRXT) == {-7.0f, 0.0f, 37.8f}
    const rl::Vec3 mount = rl::mesh_gen::TopperMountPos(rl::CarBodyId::TakumiRXT);
    RL_ASSERT_NEAR(mount.x, -7.0f, 1e-3f);
    RL_ASSERT_NEAR(mount.y, 0.0f, 1e-3f);
    RL_ASSERT_NEAR(mount.z, 37.8f, 1e-3f);

    bool found_roof_vert = false;
    float roof_max_z = -1e9f;
    for (const auto& v : mesh.vertices) {
        if (std::fabs(v.pos.x - mount.x) <= 14.0f &&
            std::fabs(v.pos.y - mount.y) <= 16.0f &&
            v.pos.z > 30.0f) {
            found_roof_vert = true;
            roof_max_z = std::max(roof_max_z, v.pos.z);
        }
    }
    RL_ASSERT(found_roof_vert);
    RL_ASSERT(roof_max_z >= mount.z - 0.5f && roof_max_z <= mount.z + 0.5f);
}

RL_TEST(Platform_AllSixCarObjsLoadCleanly) {
    for (size_t i = 0; i < rl::cosmetics::NUM_CAR_BODIES; ++i) {
        const auto body = static_cast<rl::CarBodyId>(i);
        const std::string path = rl::obj_loader::FindCarModelPath(rl::cosmetics::BodySlug(body));
        RL_ASSERT(!path.empty());

        rl::MeshData loaded;
        RL_ASSERT(rl::obj_loader::LoadCarObj(path, loaded));
        VerifyMeshValid(loaded);

        const size_t tris = loaded.indices.size() / 3;
        RL_ASSERT(tris >= 800 && tris <= 2200);

        size_t uv_mapped = 0;
        for (const auto& v : loaded.vertices) {
            if (v.u >= 0.0f && v.v >= 0.0f) {
                RL_ASSERT(v.u <= 1.0f && v.v <= 1.0f);
                ++uv_mapped;
            }
        }
        RL_ASSERT(uv_mapped >= 100);
    }
}

RL_TEST(Platform_DecalTemplatesAndImageRoundTrip) {
    namespace fs = std::filesystem;
    const fs::path tmp_root = fs::temp_directory_path() / "rl_decal_unit_test";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);

    const int exported = rl::DecalManager::ExportAllTemplates(tmp_root.string());
    RL_ASSERT_EQ(exported, static_cast<int>(rl::cosmetics::NUM_CAR_BODIES));

    const fs::path takumi_tpl = tmp_root / "templates" / "template_takumi_rxt.png";
    const fs::path starter_bugdroid = tmp_root / "custom" / "takumi_bugdroid.png";
    const fs::path readme_path = tmp_root / "README_DECALS.txt";

    RL_ASSERT(fs::exists(takumi_tpl));
    RL_ASSERT(fs::exists(starter_bugdroid));
    RL_ASSERT(fs::exists(readme_path));

    // Reload exported Takumi RX-T UV template PNG and verify 512x512 RGBA content
    std::vector<uint8_t> rgba;
    int w = 0, h = 0;
    RL_ASSERT(rl::DecalManager::LoadImageRGBA(takumi_tpl.string(), rgba, w, h));
    RL_ASSERT_EQ(w, rl::DecalManager::TEX_SIZE);
    RL_ASSERT_EQ(h, rl::DecalManager::TEX_SIZE);
    RL_ASSERT_EQ(rgba.size(), static_cast<size_t>(w * h * 4));

    // Reload starter Bugdroid custom decal PNG and verify it contains opaque Android green pixels
    rgba.clear();
    w = 0;
    h = 0;
    RL_ASSERT(rl::DecalManager::LoadImageRGBA(starter_bugdroid.string(), rgba, w, h));
    RL_ASSERT_EQ(w, rl::DecalManager::TEX_SIZE);
    RL_ASSERT_EQ(h, rl::DecalManager::TEX_SIZE);
    size_t green_opaque_pixels = 0;
    for (size_t i = 0; i < rgba.size(); i += 4) {
        if (rgba[i + 3] > 200 && rgba[i + 1] > 180 && rgba[i + 0] < 120) {
            ++green_opaque_pixels;
        }
    }
    RL_ASSERT(green_opaque_pixels > 5000);

    fs::remove_all(tmp_root, ec);
}

RL_TEST(Platform_SynthAudioRenderSamples) {
    rl::SynthAudio synth;
    synth.SetMasterVolume(0.8f);

    std::vector<float> buf(2048 * 2, 0.0f);

    // 1. Quiet initially (procedural fallback mode without LoadSoundBank)
    synth.RenderSamples(buf.data(), 2048);
    for (float s : buf) {
        RL_ASSERT(std::isfinite(s));
        RL_ASSERT(s >= -1.0f && s <= 1.0f);
    }

    // 2. Trigger gameplay + UI events via procedural fallback -> verify audible bounded output
    synth.SetEngineParams(true, 0.85f, 1.0f, true);
    synth.TriggerImpact(0.9f);
    synth.TriggerJump(false);
    synth.TriggerJump(true);
    synth.TriggerGoal();
    synth.TriggerDemo();
    synth.TriggerSupersonic();
    synth.TriggerCountdownBeep(true);
    synth.TriggerBoostPickup(true);
    synth.TriggerUiHover();
    synth.TriggerUiToggle();
    synth.TriggerUiSelect();
    synth.TriggerUiBack();
    synth.TriggerUiEquip();
    synth.RenderSamples(buf.data(), 2048);

    double energy = 0.0;
    for (float s : buf) {
        RL_ASSERT(std::isfinite(s));
        RL_ASSERT(s >= -1.0f && s <= 1.0f);
        energy += static_cast<double>(s) * static_cast<double>(s);
    }
    RL_ASSERT(energy > 0.1);

    // 3. Load all 17 pre-rendered stereo WAV files from assets/audio/ and mix polyphonically
    rl::SynthAudio wav_audio;
    const int loaded = wav_audio.LoadSoundBank("assets/audio");
    RL_ASSERT_EQ(loaded, static_cast<int>(rl::SynthAudio::NUM_SFX));
    RL_ASSERT_EQ(wav_audio.LoadedSampleCount(), static_cast<int>(rl::SynthAudio::NUM_SFX));

    wav_audio.SetMasterVolume(0.85f);
    wav_audio.TriggerImpact(0.30f);
    wav_audio.TriggerImpact(0.95f);
    wav_audio.TriggerJump(true);
    wav_audio.TriggerGoal();
    wav_audio.TriggerBoostPickup(true);
    wav_audio.TriggerUiSelect();
    wav_audio.TriggerUiEquip();
    wav_audio.RenderSamples(buf.data(), 2048);

    double wav_energy = 0.0;
    for (float s : buf) {
        RL_ASSERT(std::isfinite(s));
        RL_ASSERT(s >= -1.0f && s <= 1.0f);
        wav_energy += static_cast<double>(s) * static_cast<double>(s);
    }
    RL_ASSERT(wav_energy > 0.5);

    // 4. Muted volume produces exact silence
    wav_audio.SetMasterVolume(0.0f);
    wav_audio.RenderSamples(buf.data(), 512);
    for (int i = 0; i < 512 * 2; ++i) {
        RL_ASSERT_NEAR(buf[static_cast<size_t>(i)], 0.0f, 1e-6f);
    }
}

RL_TEST(Platform_InputBindingsAndSettingsRoundTrip) {
    rl::UserSettings settings{};
    RL_ASSERT_NEAR(settings.resolution_scale, 1.0f, 1e-6f);
    // Default bindings intentionally share W/S and A/D across ground and air
    RL_ASSERT(rl::InputManager::AreBindingsValid(settings.bindings));
    RL_ASSERT_EQ(settings.bindings.throttle_fwd.scancode, settings.bindings.pitch_down.scancode);
    RL_ASSERT_EQ(settings.bindings.throttle_back.scancode, settings.bindings.pitch_up.scancode);

    for (size_t i = 0; i < rl::InputManager::NUM_BINDABLE_ACTIONS; ++i) {
        const char* name = rl::InputManager::GetActionName(i);
        RL_ASSERT(name != nullptr && name[0] != '\0');
        const rl::ControlBind* slot = rl::InputManager::GetBindSlot(settings.bindings, i);
        RL_ASSERT(slot != nullptr);
        RL_ASSERT(slot->IsBound());
    }

    settings.resolution_scale = 0.75f;
    settings.vsync = false;
    settings.master_volume = 0.45f;
    settings.last_mode = rl::GameMode::Rumble;
    settings.last_team_size = 3;
    settings.last_difficulty = rl::BotDifficulty::SSL;
    settings.arena_theme = rl::ArenaTheme::NeoTokyo;
    settings.bindings.jump = rl::ControlBind{0, 3}; // Right mouse button
    settings.loadout.body = rl::CarBodyId::TakumiRXT;
    settings.loadout.blue_primary_idx = 3;
    settings.loadout.orange_primary_idx = 5;
    settings.loadout.accent_idx = 7;
    settings.loadout.finish = rl::PaintFinish::Pearlescent;
    settings.loadout.wheels = rl::WheelStyle::NeonRing;
    settings.loadout.boost = rl::BoostStyle::Rainbow;
    settings.loadout.trail = rl::TrailStyle::VoidPurple;
    settings.loadout.topper = rl::TopperStyle::Halo;
    settings.loadout.goal_explosion = rl::GoalExplosionStyle::Supernova;
    settings.loadout.decal_index = 6;
    settings.loadout.custom_decal_name.fill('\0');
    std::strncpy(settings.loadout.custom_decal_name.data(), "takumi_bugdroid.png",
                 settings.loadout.custom_decal_name.size() - 1);
    settings.freeplay.boost_mode = rl::TrainingBoostMode::AutoRefill;
    settings.freeplay.boost_recharge_delay = 2.0f;
    settings.freeplay.game_speed = 0.70f;
    settings.freeplay.disable_goal_reset = true;
    settings.freeplay.show_controls_hud = false;
    settings.freeplay.player_team = rl::Team::Orange;

    std::string serialized = rl::Application::SerializeSettings(settings);
    rl::UserSettings loaded{};
    RL_ASSERT(rl::Application::DeserializeSettings(serialized, loaded));

    RL_ASSERT_NEAR(loaded.resolution_scale, 0.75f, 1e-5f);
    RL_ASSERT_EQ(loaded.vsync, false);
    RL_ASSERT_NEAR(loaded.master_volume, 0.45f, 1e-5f);
    RL_ASSERT(loaded.last_mode == rl::GameMode::Rumble);
    RL_ASSERT_EQ(loaded.last_team_size, 3);
    RL_ASSERT(loaded.last_difficulty == rl::BotDifficulty::SSL);
    RL_ASSERT(loaded.arena_theme == rl::ArenaTheme::NeoTokyo);
    RL_ASSERT(loaded.bindings == settings.bindings);
    RL_ASSERT(rl::InputManager::AreBindingsValid(loaded.bindings));
    RL_ASSERT(loaded.loadout.body == rl::CarBodyId::TakumiRXT);
    RL_ASSERT_EQ(loaded.loadout.blue_primary_idx, static_cast<uint8_t>(3));
    RL_ASSERT_EQ(loaded.loadout.orange_primary_idx, static_cast<uint8_t>(5));
    RL_ASSERT_EQ(loaded.loadout.accent_idx, static_cast<uint8_t>(7));
    RL_ASSERT(loaded.loadout.finish == rl::PaintFinish::Pearlescent);
    RL_ASSERT(loaded.loadout.wheels == rl::WheelStyle::NeonRing);
    RL_ASSERT(loaded.loadout.boost == rl::BoostStyle::Rainbow);
    RL_ASSERT(loaded.loadout.trail == rl::TrailStyle::VoidPurple);
    RL_ASSERT(loaded.loadout.topper == rl::TopperStyle::Halo);
    RL_ASSERT(loaded.loadout.goal_explosion == rl::GoalExplosionStyle::Supernova);
    RL_ASSERT_EQ(loaded.loadout.decal_index, static_cast<int16_t>(6));
    RL_ASSERT_EQ(std::string(loaded.loadout.custom_decal_name.data()), std::string("takumi_bugdroid.png"));
    RL_ASSERT(loaded.freeplay == settings.freeplay);
}

RL_TEST(Platform_FreePlayTrainingModeAndCommands) {
    rl::MatchManager mm;
    rl::MatchConfig cfg{};
    cfg.mode = rl::GameMode::FreePlay;
    cfg.freeplay.boost_mode = rl::TrainingBoostMode::Unlimited;
    cfg.freeplay.disable_goal_reset = false;
    cfg.freeplay.player_team = rl::Team::Blue;

    mm.SetHumanControlled(true);
    mm.StartMatch(cfg);

    RL_ASSERT_EQ(mm.World().NumCars(), static_cast<uint8_t>(1));
    RL_ASSERT(mm.State().phase == rl::MatchPhase::ActivePlay);
    RL_ASSERT_NEAR(mm.World().GetCar(0).boost, rl::cfg::CAR_BOOST_MAX, 1e-2f);

    // 1. Unlimited boost stays at 100 while boosting
    rl::CarInput boost_in{};
    boost_in.throttle = 1.0f;
    boost_in.boost = true;
    mm.RunHeadlessSteps(60, boost_in);
    RL_ASSERT_NEAR(mm.World().GetCar(0).boost, rl::cfg::CAR_BOOST_MAX, 1e-2f);

    // 2. Switching live to Standard boost consumes boost normally (even if crossing a small pad)
    cfg.freeplay.boost_mode = rl::TrainingBoostMode::Standard;
    mm.SetFreePlaySettings(cfg.freeplay);
    mm.RunHeadlessSteps(120, boost_in);
    RL_ASSERT(mm.World().GetCar(0).boost < 90.0f);

    // 3. Auto-Refill recharges after delay when not boosting
    cfg.freeplay.boost_mode = rl::TrainingBoostMode::AutoRefill;
    cfg.freeplay.boost_recharge_delay = 0.5f;
    mm.SetFreePlaySettings(cfg.freeplay);
    const float boost_before_refill = mm.World().GetCar(0).boost;
    mm.RunHeadlessSteps(180, rl::CarInput{});
    RL_ASSERT(mm.World().GetCar(0).boost > boost_before_refill + 10.0f);

    // 4. Ball control hotkeys produce valid finite ball trajectories
    for (rl::FreePlayCommand cmd : {
             rl::FreePlayCommand::TakePossession,
             rl::FreePlayCommand::PassBall,
             rl::FreePlayCommand::LaunchBall,
             rl::FreePlayCommand::DefendShot,
             rl::FreePlayCommand::RollToWall,
             rl::FreePlayCommand::ResetBall}) {
        RL_ASSERT(mm.ExecuteFreePlayCommand(cmd));
        const rl::BallState& b = mm.World().GetBall();
        RL_ASSERT(std::isfinite(b.pos.x) && std::isfinite(b.pos.y) && std::isfinite(b.pos.z));
        RL_ASSERT(std::isfinite(b.vel.x) && std::isfinite(b.vel.y) && std::isfinite(b.vel.z));
    }
}

RL_TEST(Platform_CameraMatricesAndClamping) {
    rl::Camera cam;
    rl::CarState car{};
    car.pos = {0.0f, -2000.0f, 17.01f};
    car.vel = {0.0f, 1200.0f, 0.0f};
    car.orient = rl::Quat::FromEuler(0.0f, 1.5707963f, 0.0f);
    rl::Vec3 ball_pos{400.0f, 500.0f, 250.0f};

    cam.SetBallCam(true);
    cam.Reset(car.pos, car.orient, ball_pos);
    for (int i = 0; i < 60; ++i) {
        cam.Update(1.0f / 60.0f, car, ball_pos);
    }

    rl::Mat4 view = cam.ViewMatrix();
    rl::Mat4 proj = cam.ProjectionMatrix(16.0f / 9.0f);
    for (float v : view.m) RL_ASSERT(std::isfinite(v));
    for (float v : proj.m) RL_ASSERT(std::isfinite(v));

    RL_ASSERT(std::fabs(cam.Position().x) < rl::cfg::ARENA_EXTENT_X);
    RL_ASSERT(std::fabs(cam.Position().y) < rl::cfg::ARENA_EXTENT_Y);
    RL_ASSERT(cam.Position().z > 0.0f && cam.Position().z < rl::cfg::ARENA_HEIGHT_Z);

    cam.SetBallCam(false);
    cam.Update(1.0f / 60.0f, car, ball_pos);
    rl::Mat4 view2 = cam.ViewMatrix();
    for (float v : view2.m) RL_ASSERT(std::isfinite(v));

    // Reversing in Car Cam must stay behind the car rather than flipping 180 deg in front
    car.vel = {0.0f, -600.0f, 0.0f};
    car.on_ground = true;
    cam.Reset(car.pos, car.orient, ball_pos);
    for (int i = 0; i < 60; ++i) {
        cam.Update(1.0f / 60.0f, car, ball_pos);
    }
    RL_ASSERT(cam.Position().y < car.pos.y - 150.0f);

    // Inside Blue goal: camera enters the goal box behind the car like Rocket League
    car.pos = {0.0f, -5600.0f, 17.01f};
    car.vel = {0.0f, 0.0f, 0.0f};
    cam.SetBallCam(true);
    cam.Reset(car.pos, car.orient, {0.0f, -1000.0f, rl::cfg::BALL_RADIUS});
    for (int i = 0; i < 30; ++i) {
        cam.Update(1.0f / 60.0f, car, {0.0f, -1000.0f, rl::cfg::BALL_RADIUS});
    }
    RL_ASSERT(cam.Position().y < -5700.0f);
    RL_ASSERT(cam.Position().z >= 28.0f);

    // Overhead ball: camera never clips below the floor
    car.pos = {0.0f, 0.0f, 17.01f};
    cam.Reset(car.pos, car.orient, {0.0f, 50.0f, 1600.0f});
    for (int i = 0; i < 30; ++i) {
        cam.Update(1.0f / 60.0f, car, {0.0f, 50.0f, 1600.0f});
    }
    RL_ASSERT(cam.Position().z >= 28.0f);

    // Garage turntable orbit produces valid finite matrices above floor
    cam.SetGarageTurntable(1.25f, {0.0f, 0.0f, 17.01f});
    rl::Mat4 garage_view = cam.ViewMatrix();
    rl::Mat4 garage_proj = cam.ProjectionMatrix(16.0f / 9.0f);
    for (float v : garage_view.m) RL_ASSERT(std::isfinite(v));
    for (float v : garage_proj.m) RL_ASSERT(std::isfinite(v));
    RL_ASSERT(cam.Position().z > 40.0f);
}

RL_TEST(Platform_ParticlesAndBitmapFontAtlas) {
    rl::ParticleSystem ps;
    for (size_t i = 0; i < rl::ParticleSystem::MAX_PARTICLES + 64; ++i) {
        ps.Spawn({0.0f, 0.0f, 50.0f}, {10.0f, 0.0f, 20.0f}, {1.0f, 0.5f, 0.1f}, 20.0f, 0.5f);
    }
    ps.Update(0.1f);
    RL_ASSERT(ps.ActiveCount() <= rl::ParticleSystem::MAX_PARTICLES);
    RL_ASSERT(ps.ActiveCount() > 0);
    ps.Update(1.0f);
    RL_ASSERT_EQ(ps.ActiveCount(), static_cast<size_t>(0));

    // NaN / non-finite max_life and dt guards: never create stuck NaN particles or corrupt pool
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    ps.Spawn({0.0f, 0.0f, 50.0f}, {10.0f, 0.0f, 20.0f}, {1.0f, 0.5f, 0.1f}, 20.0f, kNaN);
    ps.Spawn({0.0f, 0.0f, 50.0f}, {10.0f, 0.0f, 20.0f}, {1.0f, 0.5f, 0.1f}, 20.0f, 0.5f);
    ps.Update(kNaN);
    RL_ASSERT(ps.ActiveCount() <= rl::ParticleSystem::MAX_PARTICLES);
    ps.Update(10.0f);
    RL_ASSERT_EQ(ps.ActiveCount(), static_cast<size_t>(0));

    std::array<uint8_t, rl::BitmapFont::ATLAS_W * rl::BitmapFont::ATLAS_H * 4> atlas{};
    rl::BitmapFont::BuildAtlasRGBA(atlas);
    // Check solid white block at cell 127 (x=120..127, y=56..63)
    const size_t solid_off = static_cast<size_t>((60 * rl::BitmapFont::ATLAS_W + 124) * 4);
    RL_ASSERT_EQ(atlas[solid_off + 3], 255);

    // Check glyph 'A' (65 - 32 = 33 -> col 1, row 2 -> x=8..15, y=16..23) has lit pixels
    int lit_pixels = 0;
    for (int y = 16; y < 24; ++y) {
        for (int x = 8; x < 16; ++x) {
            if (atlas[static_cast<size_t>((y * rl::BitmapFont::ATLAS_W + x) * 4 + 3)] > 0) {
                ++lit_pixels;
            }
        }
    }
    RL_ASSERT(lit_pixels > 10);

    // Verify anti-aliased TrueType atlas loads and computes proportional glyph widths
    RL_ASSERT(rl::BitmapFont::LoadTrueTypeAtlasCPU());
    const float w_wide = rl::BitmapFont::MeasureWidth("WWWW", 1.5f);
    const float w_narrow = rl::BitmapFont::MeasureWidth("IIII", 1.5f);
    const float w_hello = rl::BitmapFont::MeasureWidth("ROCKET LEAGUE", 2.0f);
    RL_ASSERT(w_wide > w_narrow * 1.6f);
    RL_ASSERT(w_hello > 80.0f && w_hello < 400.0f);
}

RL_TEST(Platform_ConditionalOpenGL33SmokeTest) {
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::printf("  [skip] SDL_Init(SDL_INIT_VIDEO) unavailable in headless env: %s\n", SDL_GetError());
        return;
    }

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

    SDL_Window* win = SDL_CreateWindow("rl_gl_smoke",
                                       SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
                                       640, 360,
                                       SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (!win) {
        std::printf("  [skip] SDL_CreateWindow unavailable in headless env: %s\n", SDL_GetError());
        SDL_Quit();
        return;
    }

    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    if (!ctx) {
        std::printf("  [skip] OpenGL 3.3 Core context unavailable: %s\n", SDL_GetError());
        SDL_DestroyWindow(win);
        SDL_Quit();
        return;
    }

    SDL_GL_MakeCurrent(win, ctx);
    RL_ASSERT(rl::gl::LoadFunctions());

    rl::Renderer renderer;
    RL_ASSERT(renderer.Initialize(640, 360, 0.50f));
    RL_ASSERT(renderer.IsReady());
    RL_ASSERT_EQ(renderer.FboWidth(), 320);
    RL_ASSERT_EQ(renderer.FboHeight(), 180);

    renderer.Resize(800, 600, 0.75f);
    RL_ASSERT_EQ(renderer.FboWidth(), 600);
    RL_ASSERT_EQ(renderer.FboHeight(), 450);

    rl::BitmapFont font;
    RL_ASSERT(font.InitializeGL());

    rl::PhysicsSnapshot snap{};
    snap.num_cars = 2;
    snap.cars[0].pos = {0.0f, -1500.0f, 17.01f};
    snap.cars[0].team = rl::Team::Blue;
    snap.cars[1].pos = {0.0f, 1500.0f, 17.01f};
    snap.cars[1].team = rl::Team::Orange;
    snap.ball.pos = {0.0f, 0.0f, rl::cfg::BALL_RADIUS};
    snap.boost_pad_active_mask = 0x3FFFFFFFFULL;

    rl::MatchState match{};
    match.phase = rl::MatchPhase::ActivePlay;

    rl::Camera cam;
    cam.Reset(snap.cars[0].pos, snap.cars[0].orient, snap.ball.pos);

    renderer.RenderScene(snap, match, cam, 0.5f);
    font.BeginFrame(800, 600);
    font.DrawText(16.0f, 16.0f, 2.0f, "GL SMOKE TEST", 1.0f, 1.0f, 1.0f, 1.0f);
    font.EndFrame();

    RL_ASSERT_EQ(rl::gl::GetError(), static_cast<GLenum>(GL_NO_ERROR));

    font.ShutdownGL();
    renderer.Shutdown();
    SDL_GL_DeleteContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
}

RL_TEST(Platform_CameraSettingsAffectCameraAndPersist) {
    // 1. Verify each of the 5 CameraSettings fields measurably affects Camera outputs
    rl::CarState car{};
    car.pos = {0.0f, -1500.0f, rl::cfg::CAR_RESTING_Z};
    car.vel = {0.0f, 0.0f, 0.0f};
    car.orient = rl::Quat::FromEuler(0.0f, 1.5707963f, 0.0f);
    car.on_ground = true;
    const rl::Vec3 ball_pos{0.0f, 500.0f, rl::cfg::BALL_RADIUS};

    auto settle_camera = [&](const rl::CameraSettings& cs, const rl::CarState& c, int frames) {
        rl::Camera cam;
        cam.SetBallCam(true);
        cam.SetSettings(cs);
        cam.Reset(c.pos, c.orient, ball_pos);
        for (int i = 0; i < frames; ++i) {
            cam.Update(1.0f / 60.0f, c, ball_pos);
        }
        return cam;
    };

    // 1a. FOV changes ProjectionMatrix
    {
        rl::CameraSettings cs_narrow{};
        cs_narrow.fov_deg = 70.0f;
        rl::CameraSettings cs_wide{};
        cs_wide.fov_deg = 115.0f;
        const rl::Camera cam_narrow = settle_camera(cs_narrow, car, 10);
        const rl::Camera cam_wide = settle_camera(cs_wide, car, 10);
        const rl::Mat4 p1 = cam_narrow.ProjectionMatrix(16.0f / 9.0f);
        const rl::Mat4 p2 = cam_wide.ProjectionMatrix(16.0f / 9.0f);
        RL_ASSERT(std::fabs(p1.m[0] - p2.m[0]) > 0.2f);
        RL_ASSERT(std::fabs(p1.m[5] - p2.m[5]) > 0.3f);
    }

    // 1b. Distance changes camera eye distance from car
    {
        rl::CameraSettings cs_close{};
        cs_close.distance = 140.0f;
        rl::CameraSettings cs_far{};
        cs_far.distance = 360.0f;
        const rl::Camera cam_close = settle_camera(cs_close, car, 60);
        const rl::Camera cam_far = settle_camera(cs_far, car, 60);
        const float d_close = rl::Vec3::Distance(cam_close.Position(), car.pos);
        const float d_far = rl::Vec3::Distance(cam_far.Position(), car.pos);
        RL_ASSERT(d_far - d_close > 150.0f);
    }

    // 1c. Height changes camera eye Z
    {
        rl::CameraSettings cs_low{};
        cs_low.height = 50.0f;
        rl::CameraSettings cs_high{};
        cs_high.height = 180.0f;
        const rl::Camera cam_low = settle_camera(cs_low, car, 60);
        const rl::Camera cam_high = settle_camera(cs_high, car, 60);
        RL_ASSERT(cam_high.Position().z - cam_low.Position().z > 70.0f);
    }

    // 1d. Angle changes look target pitch / vertical offset
    {
        rl::CameraSettings cs_flat{};
        cs_flat.angle_deg = 0.0f;
        rl::CameraSettings cs_steep{};
        cs_steep.angle_deg = -14.0f;
        const rl::Camera cam_flat = settle_camera(cs_flat, car, 60);
        const rl::Camera cam_steep = settle_camera(cs_steep, car, 60);
        const float pitch_diff = std::fabs(cam_flat.Target().z - cam_steep.Target().z) +
                                 std::fabs(cam_flat.Position().z - cam_steep.Position().z);
        RL_ASSERT(pitch_diff > 10.0f);
    }

    // 1e. Stiffness changes high-speed follow pullback under sustained 2000 uu/s velocity
    {
        rl::CarState fast_car = car;
        fast_car.vel = {0.0f, 2000.0f, 0.0f};
        rl::CameraSettings cs_loose{};
        cs_loose.stiffness = 0.0f;
        rl::CameraSettings cs_stiff{};
        cs_stiff.stiffness = 1.0f;
        const rl::Camera cam_loose = settle_camera(cs_loose, fast_car, 45);
        const rl::Camera cam_stiff = settle_camera(cs_stiff, fast_car, 45);
        const float dist_loose = rl::Vec3::Distance(cam_loose.Position(), fast_car.pos);
        const float dist_stiff = rl::Vec3::Distance(cam_stiff.Position(), fast_car.pos);
        RL_ASSERT(dist_loose - dist_stiff > 20.0f);
    }

    // 2. Verify NaN/Inf safety in Camera::SetSettings
    {
        rl::Camera cam_nan;
        rl::CameraSettings bad{};
        bad.fov_deg = std::numeric_limits<float>::quiet_NaN();
        bad.distance = std::numeric_limits<float>::infinity();
        bad.height = -999.0f;
        bad.angle_deg = 50.0f;
        bad.stiffness = std::numeric_limits<float>::quiet_NaN();
        cam_nan.SetSettings(bad);
        const rl::CameraSettings& safe = cam_nan.Settings();
        RL_ASSERT(std::isfinite(safe.fov_deg) && safe.fov_deg >= 60.0f && safe.fov_deg <= 120.0f);
        RL_ASSERT(std::isfinite(safe.distance) && safe.distance >= 100.0f && safe.distance <= 400.0f);
        RL_ASSERT(std::isfinite(safe.height) && safe.height >= 40.0f && safe.height <= 200.0f);
        RL_ASSERT(std::isfinite(safe.angle_deg) && safe.angle_deg >= -15.0f && safe.angle_deg <= 0.0f);
        RL_ASSERT(std::isfinite(safe.stiffness) && safe.stiffness >= 0.0f && safe.stiffness <= 1.0f);
    }

    // 3. Verify disk persistence round-trip and corrupt/missing file safety
    namespace fs = std::filesystem;
    const fs::path tmp_cfg = fs::temp_directory_path() / "rl_camera_persist_test.cfg";
    std::error_code ec;
    fs::remove(tmp_cfg, ec);

    rl::UserSettings missing_out{};
    RL_ASSERT(!rl::Application::LoadSettingsFromFile(tmp_cfg.string(), missing_out));
    RL_ASSERT(missing_out.camera == rl::CameraSettings{});

    rl::UserSettings saved{};
    saved.camera.fov_deg = 95.0f;
    saved.camera.distance = 320.0f;
    saved.camera.height = 130.0f;
    saved.camera.angle_deg = -7.0f;
    saved.camera.stiffness = 0.80f;
    RL_ASSERT(rl::Application::SaveSettingsToFile(tmp_cfg.string(), saved));

    rl::UserSettings reloaded{};
    RL_ASSERT(rl::Application::LoadSettingsFromFile(tmp_cfg.string(), reloaded));
    RL_ASSERT_NEAR(reloaded.camera.fov_deg, 95.0f, 1e-4f);
    RL_ASSERT_NEAR(reloaded.camera.distance, 320.0f, 1e-4f);
    RL_ASSERT_NEAR(reloaded.camera.height, 130.0f, 1e-4f);
    RL_ASSERT_NEAR(reloaded.camera.angle_deg, -7.0f, 1e-4f);
    RL_ASSERT_NEAR(reloaded.camera.stiffness, 0.80f, 1e-4f);

    // Corrupt / NaN values in file fall back safely without NaN propagation
    {
        std::ofstream ofs(tmp_cfg, std::ios::trunc);
        ofs << "cam_fov=nan\n"
            << "cam_distance=inf\n"
            << "cam_height=not_a_number\n"
            << "cam_angle=-99.0\n"
            << "cam_stiffness=nan\n";
    }
    rl::UserSettings corrupt_out{};
    RL_ASSERT(rl::Application::LoadSettingsFromFile(tmp_cfg.string(), corrupt_out));
    RL_ASSERT(std::isfinite(corrupt_out.camera.fov_deg) && corrupt_out.camera.fov_deg >= 60.0f && corrupt_out.camera.fov_deg <= 120.0f);
    RL_ASSERT(std::isfinite(corrupt_out.camera.distance) && corrupt_out.camera.distance >= 100.0f && corrupt_out.camera.distance <= 400.0f);
    RL_ASSERT(std::isfinite(corrupt_out.camera.height) && corrupt_out.camera.height >= 40.0f && corrupt_out.camera.height <= 200.0f);
    RL_ASSERT(std::isfinite(corrupt_out.camera.angle_deg) && corrupt_out.camera.angle_deg >= -15.0f && corrupt_out.camera.angle_deg <= 0.0f);
    RL_ASSERT(std::isfinite(corrupt_out.camera.stiffness) && corrupt_out.camera.stiffness >= 0.0f && corrupt_out.camera.stiffness <= 1.0f);

    fs::remove(tmp_cfg, ec);
}

RL_TEST(Platform_ProceduralArtAndOpenGLHudSmoke) {
    // 1. Headless CPU verification of BuildProceduralBadgeRGBA for all 4 callout types
    std::vector<uint8_t> prev_rgba;
    for (rl::PlayCalloutType type : {rl::PlayCalloutType::FirstTouch,
                                     rl::PlayCalloutType::AerialHit,
                                     rl::PlayCalloutType::EpicSave,
                                     rl::PlayCalloutType::Demolition}) {
        std::vector<uint8_t> rgba;
        rl::ProceduralArt::BuildProceduralBadgeRGBA(type, 64, rgba);
        RL_ASSERT_EQ(rgba.size(), static_cast<size_t>(64 * 64 * 4));
        size_t non_zero_alpha = 0;
        for (size_t i = 3; i < rgba.size(); i += 4) {
            if (rgba[i] > 128) {
                ++non_zero_alpha;
            }
        }
        RL_ASSERT(non_zero_alpha > 150);
        if (!prev_rgba.empty()) {
            RL_ASSERT(rgba != prev_rgba);
        }
        prev_rgba = rgba;
    }

    // 2. Verify InputManager scoreboard hold state & rebind capture suppression
    {
        rl::InputManager input;
        RL_ASSERT(!input.IsScoreboardHeld());
        input.SetScoreboardHeld(true);
        RL_ASSERT(input.IsScoreboardHeld());
        input.BeginRebind(0);
        RL_ASSERT(input.IsCapturingRebind());
        RL_ASSERT(!input.IsScoreboardHeld());
        input.CancelRebind();
        RL_ASSERT(input.IsScoreboardHeld());
        input.SetScoreboardHeld(false);
        RL_ASSERT(!input.IsScoreboardHeld());
    }

    // 3. OpenGL 3.3 smoke test for TAB scoreboard, play callouts, TrainingHub & Options UI
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::printf("  [skip] SDL_Init(SDL_INIT_VIDEO) unavailable in headless env: %s\n", SDL_GetError());
        return;
    }

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

    SDL_Window* win = SDL_CreateWindow("rl_hud_smoke",
                                       SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
                                       1280, 720,
                                       SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (!win) {
        std::printf("  [skip] SDL_CreateWindow unavailable in headless env: %s\n", SDL_GetError());
        SDL_Quit();
        return;
    }

    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    if (!ctx) {
        std::printf("  [skip] OpenGL 3.3 Core context unavailable: %s\n", SDL_GetError());
        SDL_DestroyWindow(win);
        SDL_Quit();
        return;
    }

    SDL_GL_MakeCurrent(win, ctx);
    RL_ASSERT(rl::gl::LoadFunctions());

    rl::BitmapFont font;
    RL_ASSERT(font.InitializeGL());

    rl::InputManager input;
    rl::MenuHud hud;
    rl::UserSettings settings{};

    rl::PhysicsSnapshot snap{};
    snap.num_cars = 6;
    for (uint8_t i = 0; i < 6; ++i) {
        snap.cars[i].id = i;
        snap.cars[i].team = (i < 3) ? rl::Team::Blue : rl::Team::Orange;
        snap.cars[i].is_human = (i == 0);
        snap.cars[i].goals = static_cast<int32_t>(i % 2);
        snap.cars[i].shots = static_cast<int32_t>(i + 1);
        snap.cars[i].saves = static_cast<int32_t>(i % 3);
        snap.cars[i].demos = static_cast<int32_t>(i == 0 ? 1 : 0);
    }

    rl::MatchConfig cfg{};
    cfg.mode = rl::GameMode::Soccar;
    cfg.team_size = 3;

    rl::MatchState match{};
    match.phase = rl::MatchPhase::ActivePlay;
    match.blue_score = 2;
    match.orange_score = 1;
    match.time_remaining = 185.0f;
    const char* names[6] = {"YOU", "BOOMER", "MERTZY", "SULTAN", "VIPER", "TEX"};
    for (size_t i = 0; i < 6; ++i) {
        std::strncpy(match.car_names[i].data(), names[i], match.car_names[i].size() - 1);
    }
    match.num_active_callouts = 4;
    match.active_callouts[0] = {rl::PlayCalloutType::EpicSave, 0, rl::Team::Blue, 2.5f, 100};
    match.active_callouts[1] = {rl::PlayCalloutType::AerialHit, 1, rl::Team::Blue, 2.0f, 90};
    match.active_callouts[2] = {rl::PlayCalloutType::FirstTouch, 3, rl::Team::Orange, 1.5f, 80};
    match.active_callouts[3] = {rl::PlayCalloutType::Demolition, 0, rl::Team::Blue, 1.0f, 70};

    // Draw TAB scoreboard + active callout feed + procedural medals
    hud.CloseMenu();
    input.SetScoreboardHeld(true);
    font.BeginFrame(1280, 720);
    (void)hud.DrawHud(font, 1280, 720, snap, match, cfg, true, 60.0f, 16.6f, 0, &input, 1.0f);
    for (int k = 0; k < 4; ++k) {
        rl::ProceduralArt::DrawTrainingPackIcon(font, k, 100.0f + k * 60.0f, 100.0f, 36.0f, 1.0f);
    }
    font.EndFrame();

    // Exercise TrainingHub menu rendering (MainHome -> press Down -> Enter opens TrainingHub)
    hud.OpenMainMenu();
    SDL_Event down_ev{};
    down_ev.type = SDL_KEYDOWN;
    down_ev.key.keysym.scancode = SDL_SCANCODE_DOWN;
    SDL_Event enter_ev{};
    enter_ev.type = SDL_KEYDOWN;
    enter_ev.key.keysym.scancode = SDL_SCANCODE_RETURN;

    auto send_key = [&](const SDL_Event& ev) {
        input.BeginFrame();
        input.ProcessEvent(ev, settings.bindings);
        font.BeginFrame(1280, 720);
        (void)hud.UpdateAndDrawMenu(font, 1280, 720, input, settings, cfg, match, nullptr, 1.0f / 60.0f, nullptr);
        font.EndFrame();
    };

    send_key(down_ev);   // row 1 = GARAGE
    send_key(enter_ev);  // open Garage
    RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::Garage);

    // Navigate back and open TrainingHub (row 2 = TRAINING)
    hud.OpenMainMenu();
    send_key(down_ev);   // row 1
    send_key(down_ev);   // row 2 = TRAINING
    send_key(enter_ev);  // open TrainingHub
    RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::TrainingHub);

    // Navigate back and open Options menu (row 3 = OPTIONS)
    hud.OpenMainMenu();
    send_key(down_ev);   // row 1
    send_key(down_ev);   // row 2
    send_key(down_ev);   // row 3 = OPTIONS
    send_key(enter_ev);  // open Options
    RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::Options);

    RL_ASSERT_EQ(rl::gl::GetError(), static_cast<GLenum>(GL_NO_ERROR));

    hud.ShutdownGL();
    font.ShutdownGL();
    SDL_GL_DeleteContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
}

RL_TEST(Platform_NoMenuMusicAssetOrPlayback) {
    namespace fs = std::filesystem;
    const fs::path audio_dir = fs::path("assets") / "audio";
    RL_ASSERT(fs::exists(audio_dir) && fs::is_directory(audio_dir));

    size_t wav_count = 0;
    for (const auto& entry : fs::directory_iterator(audio_dir)) {
        RL_ASSERT(entry.is_regular_file());
        std::string fname = entry.path().filename().string();
        std::string lower = fname;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        RL_ASSERT(lower.find("bgm") == std::string::npos);
        RL_ASSERT(lower.find("music") == std::string::npos);
        RL_ASSERT(lower.find("song") == std::string::npos);
        RL_ASSERT(lower.find("theme") == std::string::npos);
        RL_ASSERT(lower.find(".ogg") == std::string::npos);
        RL_ASSERT(lower.find(".mp3") == std::string::npos);
        RL_ASSERT(lower.find(".flac") == std::string::npos);
        if (entry.path().extension() == ".wav") {
            ++wav_count;
        }
    }
    RL_ASSERT_EQ(wav_count, rl::SynthAudio::NUM_SFX);

    // SynthAudio loaded with assets/audio stays completely silent across menu frames without SFX triggers
    rl::SynthAudio audio;
    RL_ASSERT_EQ(audio.LoadSoundBank(audio_dir.string()), static_cast<int>(rl::SynthAudio::NUM_SFX));
    audio.SetMasterVolume(0.85f);
    audio.SetEngineParams(false, 0.0f, 0.0f, false);

    rl::PhysicsSnapshot snap{};
    rl::MatchState menu_match{};
    menu_match.phase = rl::MatchPhase::MainMenu;
    audio.UpdateFromFrame(snap, menu_match, rl::StepEvents{}, rl::CarInput{}, 0);

    std::vector<float> buf(2048 * 2, 0.0f);
    for (int block = 0; block < 4; ++block) {
        audio.RenderSamples(buf.data(), 2048);
        for (float s : buf) {
            RL_ASSERT(std::isfinite(s));
            RL_ASSERT_NEAR(s, 0.0f, 1e-6f);
        }
    }
}

RL_TEST(Platform_ArenaThemesTrailsAndCameraShake) {
    // 1. All 4 arena palettes have distinct sky colors, finite unit light dirs, and valid names
    std::array<rl::Vec3, rl::cosmetics::NUM_ARENA_THEMES> skies{};
    for (size_t i = 0; i < rl::cosmetics::NUM_ARENA_THEMES; ++i) {
        const auto theme = static_cast<rl::ArenaTheme>(i);
        const char* name = rl::cosmetics::ArenaThemeName(theme);
        RL_ASSERT(name != nullptr && name[0] != '\0');
        const rl::cosmetics::ArenaPalette pal = rl::cosmetics::GetArenaPalette(theme);
        RL_ASSERT(std::isfinite(pal.sky_color.x) && std::isfinite(pal.sky_color.y) && std::isfinite(pal.sky_color.z));
        RL_ASSERT(pal.light_dir.Length() > 0.5f);
        skies[i] = pal.sky_color;
    }
    for (size_t i = 0; i < skies.size(); ++i) {
        for (size_t j = i + 1; j < skies.size(); ++j) {
            RL_ASSERT(rl::Vec3::Distance(skies[i], skies[j]) > 0.05f);
        }
    }

    // 2. All 6 supersonic trail styles emit twin wheel-edge particles cleanly
    for (size_t i = 0; i < rl::cosmetics::NUM_TRAIL_STYLES; ++i) {
        const auto style = static_cast<rl::TrailStyle>(i);
        const char* name = rl::cosmetics::TrailName(style);
        RL_ASSERT(name != nullptr && name[0] != '\0');
        rl::ParticleSystem ps;
        rl::CarState car{};
        car.pos = {0.0f, 0.0f, rl::cfg::CAR_RESTING_Z};
        car.vel = {2200.0f, 0.0f, 0.0f};
        car.is_supersonic = true;
        ps.EmitCarEffects(car, false, rl::cfg::DT, rl::BoostStyle::Standard, 1.0f, style);
        ps.Update(0.01f);
        RL_ASSERT_EQ(ps.ActiveCount(), static_cast<size_t>(2));
    }

    // 3. Camera shake trauma adds bounded shake, offsets camera, decays to zero, and stays clamped
    rl::Camera cam;
    rl::CarState car{};
    car.pos = {0.0f, -1500.0f, rl::cfg::CAR_RESTING_Z};
    car.orient = rl::Quat::FromEuler(0.0f, 1.5707963f, 0.0f);
    car.on_ground = true;
    const rl::Vec3 ball_pos{0.0f, 500.0f, rl::cfg::BALL_RADIUS};

    cam.Reset(car.pos, car.orient, ball_pos);
    cam.Update(1.0f / 60.0f, car, ball_pos);
    const rl::Vec3 base_eye = cam.Position();

    cam.AddShake(0.90f);
    RL_ASSERT_NEAR(cam.Trauma(), 0.90f, 1e-4f);
    cam.Update(1.0f / 60.0f, car, ball_pos);
    RL_ASSERT(rl::Vec3::Distance(cam.Position(), base_eye) > 0.5f);
    RL_ASSERT(cam.Position().z >= 28.0f);

    // Decay over 0.5s returns trauma cleanly to 0
    for (int i = 0; i < 30; ++i) {
        cam.Update(1.0f / 60.0f, car, ball_pos);
    }
    RL_ASSERT_NEAR(cam.Trauma(), 0.0f, 1e-4f);
}

RL_TEST(Platform_SplitScreenViewportsInputMappingAndSettings) {
    // 1. Viewport layout coverage & non-overlap across 1P, 2P (H/V), 3P (H/V), 4P (2x2)
    const std::array<std::pair<int, int>, 2> sizes = {{{1280, 720}, {1365, 767}}};
    for (const auto& [w, h] : sizes) {
        for (uint8_t np = 1; np <= 4; ++np) {
            for (rl::SplitScreenLayout lay : {rl::SplitScreenLayout::Horizontal, rl::SplitScreenLayout::Vertical}) {
                const auto vps = rl::ComputeSplitScreenViewports(w, h, np, lay);
                int64_t total_area = 0;
                for (uint8_t i = 0; i < np; ++i) {
                    RL_ASSERT(vps[i].w > 0 && vps[i].h > 0);
                    RL_ASSERT(vps[i].x >= 0 && vps[i].y >= 0);
                    RL_ASSERT(vps[i].x + vps[i].w <= w);
                    RL_ASSERT(vps[i].y + vps[i].h <= h);
                    total_area += static_cast<int64_t>(vps[i].w) * static_cast<int64_t>(vps[i].h);
                    for (uint8_t j = static_cast<uint8_t>(i + 1); j < np; ++j) {
                        const bool sep_x = (vps[i].x + vps[i].w <= vps[j].x) || (vps[j].x + vps[j].w <= vps[i].x);
                        const bool sep_y = (vps[i].y + vps[i].h <= vps[j].y) || (vps[j].y + vps[j].h <= vps[i].y);
                        RL_ASSERT(sep_x || sep_y);
                    }
                }
                RL_ASSERT_EQ(total_area, static_cast<int64_t>(w) * static_cast<int64_t>(h));
            }
        }
    }

    // 2. Input assignment matrix across 0..4 gamepads
    int pad = -1;
    bool kb1 = false, kb2 = false;

    // 1P with 1 pad -> KB+M + Pad 0
    rl::InputManager::ResolveInputMapping(0, 1, 1, pad, kb1, kb2);
    RL_ASSERT_EQ(pad, 0);
    RL_ASSERT(kb1 && !kb2);

    // 2P with 0 pads -> P1=KB1, P2=KB2 (Arrows)
    rl::InputManager::ResolveInputMapping(0, 2, 0, pad, kb1, kb2);
    RL_ASSERT_EQ(pad, -1);
    RL_ASSERT(kb1 && !kb2);
    rl::InputManager::ResolveInputMapping(1, 2, 0, pad, kb1, kb2);
    RL_ASSERT_EQ(pad, -1);
    RL_ASSERT(!kb1 && kb2);

    // 2P with 1 pad -> P1=KB1, P2=Pad 0
    rl::InputManager::ResolveInputMapping(0, 2, 1, pad, kb1, kb2);
    RL_ASSERT_EQ(pad, -1);
    RL_ASSERT(kb1 && !kb2);
    rl::InputManager::ResolveInputMapping(1, 2, 1, pad, kb1, kb2);
    RL_ASSERT_EQ(pad, 0);
    RL_ASSERT(!kb1 && !kb2);

    // 4P with 4 pads -> P1=KB1+Pad0, P2=Pad1, P3=Pad2, P4=Pad3
    for (uint8_t p = 0; p < 4; ++p) {
        rl::InputManager::ResolveInputMapping(p, 4, 4, pad, kb1, kb2);
        RL_ASSERT_EQ(pad, static_cast<int>(p));
        RL_ASSERT_EQ(kb1, p == 0);
        RL_ASSERT(!kb2);
    }

    // 4P with 2 pads -> P1=KB1, P2=Pad0, P3=Pad1, P4=KB2
    rl::InputManager::ResolveInputMapping(0, 4, 2, pad, kb1, kb2);
    RL_ASSERT(pad == -1 && kb1 && !kb2);
    rl::InputManager::ResolveInputMapping(1, 4, 2, pad, kb1, kb2);
    RL_ASSERT(pad == 0 && !kb1 && !kb2);
    rl::InputManager::ResolveInputMapping(2, 4, 2, pad, kb1, kb2);
    RL_ASSERT(pad == 1 && !kb1 && !kb2);
    rl::InputManager::ResolveInputMapping(3, 4, 2, pad, kb1, kb2);
    RL_ASSERT(pad == -1 && !kb1 && kb2);

    // 3. Settings persistence round-trip for splitscreen options
    rl::UserSettings s{};
    s.local_players = 3;
    s.split_layout = rl::SplitScreenLayout::Vertical;
    s.local_team_split = rl::LocalTeamSplit::Coop;
    const std::string text = rl::Application::SerializeSettings(s);
    rl::UserSettings loaded{};
    RL_ASSERT(rl::Application::DeserializeSettings(text, loaded));
    RL_ASSERT_EQ(loaded.local_players, static_cast<uint8_t>(3));
    RL_ASSERT(loaded.split_layout == rl::SplitScreenLayout::Vertical);
    RL_ASSERT(loaded.local_team_split == rl::LocalTeamSplit::Coop);
}

RL_TEST(Platform_CursorLockPolicyStateMachine) {
    using State = rl::Application::CursorControlState;

    // 1. Active gameplay phases lock & hide cursor regardless of active UI device
    for (bool pad_ui : {false, true}) {
        RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::KickoffCountdown, pad_ui) == (State{true, false}));
        RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::ActivePlay, pad_ui) == (State{true, false}));
        RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::GoalScored, pad_ui) == (State{true, false}));
        RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::OvertimeCountdown, pad_ui) == (State{true, false}));
    }

    // 2. Menus, MainMenu, ReplayPlayback, MatchOver with mouse active -> unlocked & visible
    RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::MainMenu, false) == (State{false, true}));
    RL_ASSERT(rl::Application::ComputeCursorState(true, true, rl::MatchPhase::MainMenu, false) == (State{false, true}));
    RL_ASSERT(rl::Application::ComputeCursorState(true, true, rl::MatchPhase::ActivePlay, false) == (State{false, true}));
    RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::ReplayPlayback, false) == (State{false, true}));
    RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::MatchOver, false) == (State{false, true}));

    // 3. Controller-priority in menus (e.g. paused with controller or navigating main menu / replay / match over with pad)
    //    -> unlocked (so mouse motion is received) & hidden
    RL_ASSERT(rl::Application::ComputeCursorState(true, true, rl::MatchPhase::MainMenu, true) == (State{false, false}));
    RL_ASSERT(rl::Application::ComputeCursorState(true, true, rl::MatchPhase::ActivePlay, true) == (State{false, false}));
    RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::ReplayPlayback, true) == (State{false, false}));
    RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::MatchOver, true) == (State{false, false}));

    // 4. Focus loss / minimized ALWAYS unlocks and shows cursor even if controller was active
    RL_ASSERT(rl::Application::ComputeCursorState(false, false, rl::MatchPhase::ActivePlay, false) == (State{false, true}));
    RL_ASSERT(rl::Application::ComputeCursorState(false, false, rl::MatchPhase::ActivePlay, true) == (State{false, true}));
    RL_ASSERT(rl::Application::ComputeCursorState(false, true, rl::MatchPhase::MainMenu, true) == (State{false, true}));

    // 5. Mouse motion reveal deadzone (ignores 1-3px jitter, reveals on >= 4px travel)
    int accum = 0;
    RL_ASSERT(!rl::Application::ShouldRevealCursorOnMouseMotion(0, 0, accum, 4));
    RL_ASSERT(!rl::Application::ShouldRevealCursorOnMouseMotion(1, 0, accum, 4));
    RL_ASSERT(!rl::Application::ShouldRevealCursorOnMouseMotion(0, -2, accum, 4));
    RL_ASSERT(rl::Application::ShouldRevealCursorOnMouseMotion(1, 0, accum, 4));
    RL_ASSERT_EQ(accum, 0);
    RL_ASSERT(rl::Application::ShouldRevealCursorOnMouseMotion(-5, 0, accum, 4));
}

RL_TEST(Platform_PlayHubNavigationAndBackTransitions) {
    rl::MenuHud hud;
    hud.OpenMainMenu();
    RL_ASSERT(hud.CurrentScreen() == rl::MenuScreen::MainHome);

    hud.OpenPlayHub();
    RL_ASSERT(hud.CurrentScreen() == rl::MenuScreen::PlayHub);
    hud.HandleBackPressed(false);
    RL_ASSERT(hud.CurrentScreen() == rl::MenuScreen::MainHome);

    hud.OpenSeasonHub();
    RL_ASSERT(hud.CurrentScreen() == rl::MenuScreen::SeasonHub);
    hud.HandleBackPressed(false);
    RL_ASSERT(hud.CurrentScreen() == rl::MenuScreen::PlayHub);
    hud.HandleBackPressed(false);
    RL_ASSERT(hud.CurrentScreen() == rl::MenuScreen::MainHome);
}

RL_TEST(Platform_PlayHubAndCarBuilderLayoutSanity) {
    auto rects_overlap = [](const rl::MenuHud::UiRect& a, const rl::MenuHud::UiRect& b) {
        return (a.x < b.x + b.w) && (a.x + a.w > b.x) &&
               (a.y < b.y + b.h) && (a.y + a.h > b.y);
    };

    // Verify PlayHub 2x3 card grid is non-overlapping, centered, and in-bounds across resolutions
    for (const auto& [w, h] : std::array<std::pair<int, int>, 3>{{{1280, 720}, {1920, 1080}, {960, 540}}}) {
        const auto cards = rl::MenuHud::ComputePlayHubCardRects(w, h);
        for (size_t i = 0; i < cards.size(); ++i) {
            RL_ASSERT(cards[i].w >= 160.0f);
            RL_ASSERT(cards[i].h >= 110.0f);
            RL_ASSERT(cards[i].x >= 16.0f);
            RL_ASSERT(cards[i].x + cards[i].w <= static_cast<float>(w) - 16.0f);
            RL_ASSERT(cards[i].y >= 80.0f);
            RL_ASSERT(cards[i].y + cards[i].h <= static_cast<float>(h) - 70.0f);
            for (size_t j = i + 1; j < cards.size(); ++j) {
                RL_ASSERT(!rects_overlap(cards[i], cards[j]));
            }
        }
        // Horizontal centering symmetry: left margin == right margin
        const float left_margin = cards[0].x;
        const float right_margin = static_cast<float>(w) - (cards[2].x + cards[2].w);
        RL_ASSERT_NEAR(left_margin, right_margin, 1.5f);
    }

    // Verify PreMatchCarBuilder panels AND 3D car preview viewports for 2P, 3P, 4P
    for (const auto& [w, h] : std::array<std::pair<int, int>, 3>{{{1280, 720}, {1920, 1080}, {960, 540}}}) {
        for (uint8_t np = 2; np <= 4; ++np) {
            const auto panels = rl::MenuHud::ComputeBuilderPanelRects(w, h, np);
            const auto vps = rl::MenuHud::ComputeBuilderPreviewViewports(w, h, np);
            for (uint8_t i = 0; i < np; ++i) {
                RL_ASSERT(panels[i].w >= 180.0f);
                RL_ASSERT(panels[i].h >= 180.0f);
                RL_ASSERT(panels[i].x >= 16.0f);
                RL_ASSERT(panels[i].x + panels[i].w <= static_cast<float>(w) - 16.0f);
                RL_ASSERT(panels[i].y >= 96.0f);
                RL_ASSERT(panels[i].y + panels[i].h <= static_cast<float>(h) - 38.0f);

                // Each 3D car preview viewport must fit strictly inside its player's panel
                RL_ASSERT(vps[i].w >= 100);
                RL_ASSERT(vps[i].h >= 50);
                RL_ASSERT(static_cast<float>(vps[i].x) >= panels[i].x);
                RL_ASSERT(static_cast<float>(vps[i].y) >= panels[i].y);
                RL_ASSERT(static_cast<float>(vps[i].x + vps[i].w) <= panels[i].x + panels[i].w);
                RL_ASSERT(static_cast<float>(vps[i].y + vps[i].h) <= panels[i].y + panels[i].h);

                for (uint8_t j = static_cast<uint8_t>(i + 1); j < np; ++j) {
                    RL_ASSERT(!rects_overlap(panels[i], panels[j]));
                    const rl::MenuHud::UiRect va{static_cast<float>(vps[i].x), static_cast<float>(vps[i].y),
                                                 static_cast<float>(vps[i].w), static_cast<float>(vps[i].h)};
                    const rl::MenuHud::UiRect vb{static_cast<float>(vps[j].x), static_cast<float>(vps[j].y),
                                                 static_cast<float>(vps[j].w), static_cast<float>(vps[j].h)};
                    RL_ASSERT(!rects_overlap(va, vb));
                }
            }
        }
    }
}

RL_TEST(Platform_PreMatchCarBuilderCountdownReadyAndPerPlayerLoadouts) {
    using PIn = rl::InputManager::PlayerMenuInput;

    // 1. Timer countdown -> auto-start at 0s
    {
        rl::MenuHud hud;
        rl::UserSettings settings{};
        hud.OpenPreMatchCarBuilder(2, rl::LocalTeamSplit::Versus, 1, false, rl::MenuScreen::LocalPartySetup);
        RL_ASSERT(hud.CurrentScreen() == rl::MenuScreen::PreMatchCarBuilder);
        RL_ASSERT_NEAR(hud.PreMatchBuilderTimeRemaining(), 60.0f, 1e-3f);
        RL_ASSERT(hud.PreMatchBuilderPlayerTeam(0) == rl::Team::Blue);
        RL_ASSERT(hud.PreMatchBuilderPlayerTeam(1) == rl::Team::Orange);

        std::array<PIn, rl::cfg::MAX_LOCAL_PLAYERS> idle{};
        RL_ASSERT(hud.StepPreMatchBuilderHeadless(25.0f, idle, settings) == rl::MenuAction::None);
        RL_ASSERT_NEAR(hud.PreMatchBuilderTimeRemaining(), 35.0f, 1e-3f);
        RL_ASSERT(hud.StepPreMatchBuilderHeadless(34.5f, idle, settings) == rl::MenuAction::None);
        RL_ASSERT_NEAR(hud.PreMatchBuilderTimeRemaining(), 0.5f, 1e-3f);
        RL_ASSERT(hud.StepPreMatchBuilderHeadless(0.6f, idle, settings) == rl::MenuAction::StartMatch);
        RL_ASSERT_NEAR(hud.PreMatchBuilderTimeRemaining(), 0.0f, 1e-3f);
    }

    // 2. Simultaneous independent per-player loadout cycling + P1 parity + early start when all ready
    {
        rl::MenuHud hud;
        rl::UserSettings settings{};
        settings.loadout.body = rl::CarBodyId::Octane;
        settings.player_loadouts[1].body = rl::CarBodyId::Fennec;
        hud.OpenPreMatchCarBuilder(2, rl::LocalTeamSplit::Versus, 1, false, rl::MenuScreen::PlaySetup);

        // Same frame: P1 cycles Body right (Octane -> Fennec), P2 cycles Body left (Fennec -> Octane)
        std::array<PIn, rl::cfg::MAX_LOCAL_PLAYERS> in{};
        in[0].right = true;
        in[1].left = true;
        RL_ASSERT(hud.StepPreMatchBuilderHeadless(0.5f, in, settings) == rl::MenuAction::None);
        RL_ASSERT(settings.player_loadouts[0].body == rl::CarBodyId::Fennec);
        RL_ASSERT(settings.loadout.body == rl::CarBodyId::Fennec); // P1 parity preserved!
        RL_ASSERT(settings.player_loadouts[1].body == rl::CarBodyId::Octane);

        // Move both players down to Row 1 (Primary Color) and cycle simultaneously
        in = {};
        in[0].down = true;
        in[1].down = true;
        RL_ASSERT(hud.StepPreMatchBuilderHeadless(0.1f, in, settings) == rl::MenuAction::None);

        in = {};
        in[0].right = true; // P1 Blue primary 0 -> 1
        in[1].right = true; // P2 Orange primary 0 -> 1
        RL_ASSERT(hud.StepPreMatchBuilderHeadless(0.1f, in, settings) == rl::MenuAction::None);
        RL_ASSERT_EQ(settings.player_loadouts[0].blue_primary_idx, static_cast<uint8_t>(1));
        RL_ASSERT_EQ(settings.loadout.blue_primary_idx, static_cast<uint8_t>(1));
        RL_ASSERT_EQ(settings.player_loadouts[1].orange_primary_idx, static_cast<uint8_t>(1));

        // Move P1 to READY row (row 6: 5 downs from row 1) and mark READY
        for (int k = 0; k < 5; ++k) {
            in = {};
            in[0].down = true;
            in[1].down = true;
            RL_ASSERT(hud.StepPreMatchBuilderHeadless(0.05f, in, settings) == rl::MenuAction::None);
        }

        // Only P1 marks READY -> must NOT start yet
        in = {};
        in[0].confirm = true;
        RL_ASSERT(hud.StepPreMatchBuilderHeadless(0.05f, in, settings) == rl::MenuAction::None);
        RL_ASSERT(hud.IsPreMatchPlayerReady(0));
        RL_ASSERT(!hud.IsPreMatchPlayerReady(1));

        // P1 presses back -> un-readies
        in = {};
        in[0].back = true;
        RL_ASSERT(hud.StepPreMatchBuilderHeadless(0.05f, in, settings) == rl::MenuAction::None);
        RL_ASSERT(!hud.IsPreMatchPlayerReady(0));

        // Both P1 & P2 mark READY -> immediately starts match before timer hits 0!
        in = {};
        in[0].confirm = true;
        in[1].confirm = true;
        RL_ASSERT(hud.StepPreMatchBuilderHeadless(0.05f, in, settings) == rl::MenuAction::StartMatch);
        RL_ASSERT(hud.PreMatchBuilderTimeRemaining() > 50.0f);
    }

    // 3. Season co-op builder returns StartSeasonMatch & Back returns to SeasonHub
    {
        rl::MenuHud hud;
        rl::UserSettings settings{};
        hud.OpenPreMatchCarBuilder(2, rl::LocalTeamSplit::Coop, 2, true, rl::MenuScreen::SeasonHub);
        RL_ASSERT(hud.PreMatchBuilderPlayerTeam(0) == rl::Team::Blue);
        RL_ASSERT(hud.PreMatchBuilderPlayerTeam(1) == rl::Team::Blue);

        hud.HandleBackPressed(false);
        RL_ASSERT(hud.CurrentScreen() == rl::MenuScreen::SeasonHub);

        hud.OpenPreMatchCarBuilder(2, rl::LocalTeamSplit::Coop, 2, true, rl::MenuScreen::SeasonHub);
        std::array<PIn, rl::cfg::MAX_LOCAL_PLAYERS> idle{};
        RL_ASSERT(hud.StepPreMatchBuilderHeadless(60.5f, idle, settings) == rl::MenuAction::StartSeasonMatch);
    }
}

RL_TEST(Platform_GameEventsAndGameFeelIntegration) {
    // 1. GameEventsTracker::UpdateFromSimStep across ball impact, wall contact/landing,
    //    boost pickup, jump/double-jump/flip, drift, supersonic entry, countdown 3-2-1-GO!,
    //    last-10s ticks, and goal scored.
    rl::GameEventsTracker tracker;
    tracker.Reset();
    rl::GameEvents ev{};

    rl::PhysicsSnapshot prev_snap{};
    rl::PhysicsSnapshot curr_snap{};
    prev_snap.num_cars = 2;
    curr_snap.num_cars = 2;
    for (uint8_t i = 0; i < 2; ++i) {
        prev_snap.cars[i].id = i;
        curr_snap.cars[i].id = i;
        prev_snap.cars[i].team = (i == 0) ? rl::Team::Blue : rl::Team::Orange;
        curr_snap.cars[i].team = prev_snap.cars[i].team;
        prev_snap.cars[i].boost = 50.0f;
        curr_snap.cars[i].boost = 50.0f;
    }

    std::array<rl::CarInput, rl::cfg::MAX_LOCAL_PLAYERS> human_inputs{};
    const std::array<uint8_t, rl::cfg::MAX_LOCAL_PLAYERS> human_ids{0, 1, 2, 3};

    // 1a. Countdown 3 -> 2 -> 1 -> GO!
    rl::MatchState ms{};
    ms.mode = rl::GameMode::Soccar;
    ms.phase = rl::MatchPhase::KickoffCountdown;
    ms.time_remaining = 300.0f;

    const std::array<std::pair<float, int8_t>, 3> countdown_steps = {{
        {2.85f, 3},
        {1.85f, 2},
        {0.85f, 1},
    }};
    for (const auto& [timer_val, expected_sec] : countdown_steps) {
        ms.phase_timer = timer_val;
        ev.ClearFrameEvents();
        tracker.UpdateFromSimStep(prev_snap, curr_snap, rl::MatchPhase::KickoffCountdown,
                                  ms, rl::StepEvents{}, human_inputs, 1, human_ids, false, ev);
        RL_ASSERT(ev.match.countdown_tick_fired);
        RL_ASSERT_EQ(ev.match.countdown_tick, expected_sec);
    }

    // Transition into ActivePlay -> GO! (countdown_tick == 0)
    ms.phase = rl::MatchPhase::ActivePlay;
    ms.phase_timer = 0.0f;
    ev.ClearFrameEvents();
    tracker.UpdateFromSimStep(prev_snap, curr_snap, rl::MatchPhase::KickoffCountdown,
                              ms, rl::StepEvents{}, human_inputs, 1, human_ids, false, ev);
    RL_ASSERT(ev.match.countdown_tick_fired);
    RL_ASSERT_EQ(ev.match.countdown_tick, static_cast<int8_t>(0));

    // 1b. Ball impact, wall contact, boost pickup, jump/double-jump/flip, drift, supersonic entry
    prev_snap.cars[0].on_ground = true;
    prev_snap.cars[0].has_world_contact = false;
    prev_snap.cars[0].has_jumped = false;
    prev_snap.cars[0].has_double_jumped = false;
    prev_snap.cars[0].has_flipped = false;
    prev_snap.cars[0].is_supersonic = false;
    prev_snap.cars[0].vel = {800.0f, 0.0f, 0.0f};
    prev_snap.cars[0].orient = rl::Quat::Identity();
    prev_snap.cars[0].handbrake_val = 0.0f;

    curr_snap.cars[0].on_ground = true;
    curr_snap.cars[0].has_world_contact = true;
    curr_snap.cars[0].world_contact_normal = {-1.0f, 0.0f, 0.0f};
    curr_snap.cars[0].has_jumped = true;
    curr_snap.cars[0].has_double_jumped = true;
    curr_snap.cars[0].has_flipped = true;
    curr_snap.cars[0].is_supersonic = true;
    curr_snap.cars[0].orient = rl::Quat::Identity();
    curr_snap.cars[0].vel = {1800.0f, 520.0f, 0.0f}; // Forward 1800 + lateral 520 along UnitY
    curr_snap.cars[0].handbrake_val = 0.85f;
    curr_snap.cars[0].boost = 49.0f;
    curr_snap.cars[0].is_boosting = true;
    curr_snap.ball.vel = {2200.0f, 100.0f, 300.0f};

    // Car 1 tests hard floor landing
    prev_snap.cars[1].on_ground = false;
    prev_snap.cars[1].vel = {0.0f, 0.0f, -520.0f};
    curr_snap.cars[1].on_ground = true;
    curr_snap.cars[1].vel = {0.0f, 0.0f, 0.0f};

    rl::StepEvents step_ev{};
    step_ev.num_ball_touches = 1;
    step_ev.ball_touches[0] = {0, rl::Team::Blue, {0.0f, 100.0f, 92.75f}, {0.0f, 1.0f, 0.0f}, 3600.0f};
    step_ev.num_boost_pickups = 1;
    step_ev.boost_pickups[0] = {0, 3, true};

    ev.ClearFrameEvents();
    tracker.UpdateFromSimStep(prev_snap, curr_snap, rl::MatchPhase::ActivePlay,
                              ms, step_ev, human_inputs, 1, human_ids, false, ev);

    RL_ASSERT_EQ(ev.num_ball_impacts, static_cast<uint8_t>(1));
    RL_ASSERT_NEAR(ev.ball_impacts[0].impact_force, 3600.0f, 1e-3f);
    RL_ASSERT(ev.num_world_impacts >= 2); // Car 0 wall contact + Car 1 hard landing
    bool saw_wall = false;
    bool saw_floor = false;
    for (uint8_t w = 0; w < ev.num_world_impacts; ++w) {
        if (ev.world_impacts[w].is_wall) saw_wall = true;
        if (ev.world_impacts[w].is_floor) saw_floor = true;
    }
    RL_ASSERT(saw_wall && saw_floor);

    RL_ASSERT(ev.cars[0].boost_picked_up);
    RL_ASSERT(ev.cars[0].picked_up_large_pad);
    RL_ASSERT(ev.cars[0].jump_started);
    RL_ASSERT(ev.cars[0].double_jump_started);
    RL_ASSERT(ev.cars[0].flip_started);
    RL_ASSERT(ev.cars[0].is_drifting);
    RL_ASSERT(ev.cars[0].drift_started);
    RL_ASSERT(ev.cars[0].drift_intensity > 0.3f && ev.cars[0].drift_intensity <= 1.0f);
    RL_ASSERT(ev.cars[0].is_supersonic);
    RL_ASSERT(ev.cars[0].supersonic_entered);

    // 1c. Last-10-seconds ticks + Goal scored
    ms.time_remaining = 9.6f;
    ev.ClearFrameEvents();
    tracker.UpdateFromSimStep(curr_snap, curr_snap, rl::MatchPhase::ActivePlay,
                              ms, rl::StepEvents{}, human_inputs, 1, human_ids, false, ev);
    RL_ASSERT(ev.match.last_10_seconds_active);
    RL_ASSERT_EQ(ev.match.last_10_seconds_tick, static_cast<int8_t>(10));

    ms.time_remaining = 8.4f;
    ms.last_scorer_car_id = 0;
    ms.last_goal_speed_kmh = 98.5f;
    rl::StepEvents goal_step{};
    goal_step.goal_scored = true;
    goal_step.scoring_team = rl::Team::Blue;
    ev.ClearFrameEvents();
    tracker.UpdateFromSimStep(curr_snap, curr_snap, rl::MatchPhase::ActivePlay,
                              ms, goal_step, human_inputs, 1, human_ids, false, ev);
    RL_ASSERT(ev.match.last_10_seconds_active);
    RL_ASSERT_EQ(ev.match.last_10_seconds_tick, static_cast<int8_t>(9));
    RL_ASSERT(ev.goal.scored);
    RL_ASSERT(ev.goal.scoring_team == rl::Team::Blue);
    RL_ASSERT_EQ(ev.goal.scorer_car_id, static_cast<int8_t>(0));

    // 2. GameFeelSystem::Update: bounded visual tilts, airborne decay, and impact/goal/boost rumble
    rl::GameFeelSystem gf;
    gf.Reset();

    rl::PhysicsSnapshot gf_snap{};
    gf_snap.num_cars = 1;
    gf_snap.cars[0].id = 0;
    gf_snap.cars[0].on_ground = true;
    gf_snap.cars[0].orient = rl::Quat::Identity();
    gf_snap.cars[0].boost = 80.0f;
    gf_snap.cars[0].is_boosting = true;
    gf_snap.cars[0].ang_vel = {0.0f, 0.0f, 2.5f};

    human_inputs[0].throttle = 1.0f;
    human_inputs[0].steer = -0.8f;
    human_inputs[0].boost = true;

    rl::GameEvents gf_ev{};
    gf_ev.num_cars = 1;
    gf_ev.cars[0].car_id = 0;
    gf_ev.cars[0].is_boosting = true;
    gf_ev.match.phase = rl::MatchPhase::ActivePlay;

    for (int f = 0; f < 20; ++f) {
        gf_snap.cars[0].vel = {400.0f + 50.0f * static_cast<float>(f), 0.0f, 0.0f};
        gf.Update(1.0f / 60.0f, gf_snap, gf_ev, human_inputs, 1, human_ids);
        const rl::Vec2 tilt = gf.GetCarTilts()[0];
        RL_ASSERT(std::isfinite(tilt.x) && std::isfinite(tilt.y));
        RL_ASSERT(std::fabs(tilt.x) <= rl::GameFeelSystem::kMaxPitchRad + 1e-5f);
        RL_ASSERT(std::fabs(tilt.y) <= rl::GameFeelSystem::kMaxRollRad + 1e-5f);
    }
    const rl::Vec2 ground_tilt = gf.GetCarTilts()[0];
    RL_ASSERT(std::fabs(ground_tilt.x) > 0.01f);
    RL_ASSERT(std::fabs(ground_tilt.y) > 0.01f);
    RL_ASSERT(gf.GetRumbleCommand(0).active);
    const uint16_t boost_low = gf.GetRumbleCommand(0).low_freq;

    // Impact-scaled rumble > steady boost rumble, and goal rumble >= strong impact
    gf_ev.num_ball_impacts = 1;
    gf_ev.ball_impacts[0] = {0, rl::Team::Blue, {}, {}, 4800.0f, 2500.0f};
    gf.Update(1.0f / 60.0f, gf_snap, gf_ev, human_inputs, 1, human_ids);
    const rl::RumbleCommand impact_rumble = gf.GetRumbleCommand(0);
    RL_ASSERT(impact_rumble.active);
    RL_ASSERT(impact_rumble.low_freq > boost_low);

    gf_ev.num_ball_impacts = 0;
    gf_ev.goal.scored = true;
    gf.Update(1.0f / 60.0f, gf_snap, gf_ev, human_inputs, 1, human_ids);
    const rl::RumbleCommand goal_rumble = gf.GetRumbleCommand(0);
    RL_ASSERT(goal_rumble.active);
    RL_ASSERT(goal_rumble.low_freq >= impact_rumble.low_freq);

    // Airborne decay toward 0 tilt and rumble settles to inactive when idle
    gf_snap.cars[0].on_ground = false;
    gf_snap.cars[0].is_boosting = false;
    human_inputs[0] = rl::CarInput{};
    gf_ev = rl::GameEvents{};
    gf_ev.match.phase = rl::MatchPhase::ActivePlay;
    for (int f = 0; f < 45; ++f) {
        gf.Update(1.0f / 60.0f, gf_snap, gf_ev, human_inputs, 1, human_ids);
    }
    RL_ASSERT_NEAR(gf.GetCarTilts()[0].x, 0.0f, 0.01f);
    RL_ASSERT_NEAR(gf.GetCarTilts()[0].y, 0.0f, 0.01f);
    RL_ASSERT(!gf.GetRumbleCommand(0).active);

    // 3. Camera::ApplyGameEvents & Camera::EffectiveFovDegrees()
    rl::Camera cam;
    rl::CarState cam_car{};
    cam_car.id = 0;
    cam_car.pos = {0.0f, -1200.0f, rl::cfg::CAR_RESTING_Z};
    cam_car.vel = {0.0f, 1900.0f, 0.0f};
    cam_car.orient = rl::Quat::FromEuler(0.0f, 1.5707963f, 0.0f);
    cam.Reset(cam_car.pos, cam_car.orient, {0.0f, 400.0f, rl::cfg::BALL_RADIUS});
    const float base_fov = cam.FovDegrees();
    RL_ASSERT_NEAR(cam.EffectiveFovDegrees(), base_fov, 1e-4f);

    rl::GameEvents cam_ev{};
    cam_ev.num_cars = 1;
    cam_ev.cars[0].car_id = 0;
    cam_ev.cars[0].is_boosting = true;
    cam.ApplyGameEvents(cam_ev, 0, true);
    for (int f = 0; f < 30; ++f) {
        cam.Update(1.0f / 60.0f, cam_car, {0.0f, 400.0f, rl::cfg::BALL_RADIUS});
    }
    RL_ASSERT(cam.EffectiveFovDegrees() > base_fov + 1.5f);

    cam_ev.num_ball_impacts = 1;
    cam_ev.ball_impacts[0] = {0, rl::Team::Blue, {}, {}, 3500.0f, 2000.0f};
    cam.ApplyGameEvents(cam_ev, 0, true);
    const float impact_trauma = cam.Trauma();
    RL_ASSERT(impact_trauma > 0.1f);

    cam_ev.num_ball_impacts = 0;
    cam_ev.goal.scored = true;
    cam.ApplyGameEvents(cam_ev, 0, true);
    RL_ASSERT(cam.Trauma() > impact_trauma);

    // NaN dt guard on Camera::Update and Camera::UpdateReplay
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    auto assert_cam_finite = [&](const rl::Camera& c) {
        const rl::Vec3& p = c.Position();
        const rl::Vec3& t = c.Target();
        RL_ASSERT(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z));
        RL_ASSERT(std::isfinite(t.x) && std::isfinite(t.y) && std::isfinite(t.z));
        const rl::Mat4 v = c.ViewMatrix();
        const rl::Mat4 pr = c.ProjectionMatrix(16.0f / 9.0f);
        for (float fval : v.m) RL_ASSERT(std::isfinite(fval));
        for (float fval : pr.m) RL_ASSERT(std::isfinite(fval));
    };
    cam.Update(kNaN, cam_car, {0.0f, 400.0f, rl::cfg::BALL_RADIUS});
    assert_cam_finite(cam);
    cam.Update(1.0f / 60.0f, cam_car, {0.0f, 400.0f, rl::cfg::BALL_RADIUS});
    assert_cam_finite(cam);

    rl::PhysicsSnapshot rep_snap{};
    rep_snap.num_cars = 1;
    rep_snap.cars[0] = cam_car;
    rep_snap.ball.pos = {0.0f, 4800.0f, 150.0f};
    cam.ResetReplay(rep_snap, 0, rl::Team::Blue);
    cam.UpdateReplay(kNaN, rep_snap, 0, rl::Team::Blue, 0.30f);
    assert_cam_finite(cam);
    cam.UpdateReplay(kNaN, rep_snap, 0, rl::Team::Blue, 0.90f);
    assert_cam_finite(cam);
    cam.UpdateReplay(1.0f / 60.0f, rep_snap, 0, rl::Team::Blue, 0.90f);
    assert_cam_finite(cam);
}

RL_TEST(Platform_ProceduralAudioGameEventsAndDrift) {
    // 1. Standalone procedural mode (never calling LoadSoundBank)
    rl::SynthAudio synth;
    synth.SetMasterVolume(0.8f);
    RL_ASSERT_EQ(synth.LoadedSampleCount(), 0);

    // MainMenu phase without UI triggers must produce exact 0.0f silence
    std::vector<float> buf(2048 * 2, 0.0f);
    rl::GameEvents menu_ev{};
    menu_ev.match.phase = rl::MatchPhase::MainMenu;
    synth.UpdateFromGameEvents(menu_ev, 0);
    for (int b = 0; b < 3; ++b) {
        synth.RenderSamples(buf.data(), 2048);
        for (float s : buf) {
            RL_ASSERT(std::isfinite(s));
            RL_ASSERT_NEAR(s, 0.0f, 1e-6f);
        }
    }

    // 2. Drive UpdateFromGameEvents with ball impact, wall impact, active drift,
    //    jump/flip, boost pickup, countdown, goal, and UI events -> zero heap allocs
    rl::GameEvents active_ev{};
    active_ev.match.phase = rl::MatchPhase::ActivePlay;
    active_ev.match.countdown_tick_fired = true;
    active_ev.match.countdown_tick = 0;
    active_ev.num_cars = 1;
    active_ev.cars[0].car_id = 0;
    active_ev.cars[0].speed_uu = 1650.0f;
    active_ev.cars[0].is_boosting = true;
    active_ev.cars[0].boost_picked_up = true;
    active_ev.cars[0].picked_up_large_pad = true;
    active_ev.cars[0].flip_started = true;
    active_ev.cars[0].is_drifting = true;
    active_ev.cars[0].drift_intensity = 0.85f;
    active_ev.num_ball_impacts = 1;
    active_ev.ball_impacts[0] = {0, rl::Team::Blue, {0.0f, 0.0f, 92.75f}, {0.0f, 1.0f, 0.0f}, 4200.0f, 2200.0f};
    active_ev.num_world_impacts = 1;
    active_ev.world_impacts[0] = {0, -1, {4000.0f, 0.0f, 300.0f}, {-1.0f, 0.0f, 0.0f}, 950.0f, true, false, false, false};
    active_ev.goal.scored = true;
    active_ev.num_ui_events = 3;
    active_ev.ui_events[0] = {rl::UiEventKind::Confirm, 0};
    active_ev.ui_events[1] = {rl::UiEventKind::Toggle, 0};
    active_ev.ui_events[2] = {rl::UiEventKind::Equip, 0};

#if RL_HAS_ALLOC_COUNTER
    rl::test::ResetAllocCount();
    rl::test::SetAllocCounting(true);
#endif
    synth.UpdateFromGameEvents(active_ev, 0);
    synth.RenderSamples(buf.data(), 2048);
#if RL_HAS_ALLOC_COUNTER
    rl::test::SetAllocCounting(false);
    RL_ASSERT_EQ(rl::test::GetAllocCount(), static_cast<size_t>(0));
#endif

    double energy = 0.0;
    for (float s : buf) {
        RL_ASSERT(std::isfinite(s));
        RL_ASSERT(s >= -1.0f && s <= 1.0f);
        energy += static_cast<double>(s) * static_cast<double>(s);
    }
    RL_ASSERT(energy > 0.1);
}

RL_TEST(Platform_RendererBudgetInstancedParticlesAndSdfUi) {
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::printf("  [skip] SDL_Init(SDL_INIT_VIDEO) unavailable in headless env: %s\n", SDL_GetError());
        return;
    }

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

    SDL_Window* win = SDL_CreateWindow("rl_budget_test",
                                       SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
                                       1280, 720,
                                       SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (!win) {
        std::printf("  [skip] SDL_CreateWindow unavailable in headless env: %s\n", SDL_GetError());
        SDL_Quit();
        return;
    }

    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    if (!ctx) {
        std::printf("  [skip] OpenGL 3.3 Core context unavailable: %s\n", SDL_GetError());
        SDL_DestroyWindow(win);
        SDL_Quit();
        return;
    }

    SDL_GL_MakeCurrent(win, ctx);
    RL_ASSERT(rl::gl::LoadFunctions());

    rl::Renderer renderer;
    RL_ASSERT(renderer.Initialize(1280, 720, 1.0f));
    rl::BitmapFont font;
    RL_ASSERT(font.InitializeGL());
    rl::MenuHud hud;
    hud.CloseMenu();

    rl::PhysicsSnapshot snap{};
    snap.num_cars = 6;
    for (uint8_t i = 0; i < 6; ++i) {
        snap.cars[i].id = i;
        snap.cars[i].team = (i < 3) ? rl::Team::Blue : rl::Team::Orange;
        snap.cars[i].is_human = (i == 0);
        snap.cars[i].pos = {static_cast<float>((i % 3) - 1) * 400.0f,
                            (i < 3) ? -1200.0f : 1200.0f,
                            rl::cfg::CAR_RESTING_Z};
        snap.cars[i].vel = {0.0f, (i < 3) ? 1400.0f : -1400.0f, 0.0f};
        snap.cars[i].orient = rl::Quat::FromEuler(0.0f, (i < 3) ? 1.5707963f : -1.5707963f, 0.0f);
        snap.cars[i].boost = (i == 0) ? 95.0f : 50.0f;
        snap.cars[i].is_boosting = (i == 0);
    }
    snap.ball.pos = {0.0f, 0.0f, rl::cfg::BALL_RADIUS};
    snap.boost_pad_active_mask = 0x3FFFFFFFFULL;

    rl::MatchConfig cfg{};
    cfg.mode = rl::GameMode::Soccar;
    cfg.team_size = 3;

    rl::MatchState match{};
    match.phase = rl::MatchPhase::ActivePlay;
    match.blue_score = 2;
    match.orange_score = 1;
    match.time_remaining = 8.5f; // Exercises last-10s HUD alert
    match.car_loadouts[0].body = rl::CarBodyId::TakumiRXT;
    match.car_loadouts[0].topper = rl::TopperStyle::Halo;

    // Populate both additive sparks/boost and alpha drift smoke particles
    rl::GameEvents ev{};
    ev.num_cars = 1;
    ev.cars[0].car_id = 0;
    ev.cars[0].is_boosting = true;
    ev.cars[0].boost_started = true;
    ev.cars[0].is_drifting = true;
    ev.cars[0].drift_intensity = 0.90f;
    ev.num_ball_impacts = 1;
    ev.ball_impacts[0] = {0, rl::Team::Blue, snap.ball.pos, {0.0f, 1.0f, 0.0f}, 3200.0f, 1800.0f};
    renderer.Particles().EmitFromGameEvents(snap, ev, rl::GoalExplosionStyle::Classic, true);
    renderer.Particles().Update(1.0f / 60.0f);
    RL_ASSERT(renderer.Particles().ActiveCount() > 0);

    rl::Camera cam;
    cam.Reset(snap.cars[0].pos, snap.cars[0].orient, snap.ball.pos);

    // 1. Single-player RenderScene budget check
    renderer.RenderScene(snap, match, cam, 1.0f);
    RL_ASSERT(renderer.LastFrameTelemetry().draw_calls <= 55u);
    RL_ASSERT(renderer.Particles().LastDrawCalls() >= 1u);
    RL_ASSERT(renderer.Particles().LastDrawCalls() <= 2u);

    // 2. 4P splitscreen multi-view + Car Builder preview viewport
    const auto vps = rl::ComputeSplitScreenViewports(1280, 720, 4, rl::SplitScreenLayout::Horizontal);
    renderer.BeginMultiView();
    for (uint8_t p = 0; p < 4; ++p) {
        renderer.RenderViewport(snap, match, cam, 1.0f, vps[p]);
    }
    renderer.EndMultiView();
    renderer.RenderCarPreviewViewport(match.car_loadouts[0], rl::Team::Blue,
                                      rl::ViewportRect{60, 140, 320, 180}, 1.5f);

    // 3. DrawHud across 3-2-1-GO!, last-10s alert, GOAL!, Replay HUD, and all VectorIcons
    auto draw_phase_hud = [&](rl::MatchPhase phase, float timer, float time_rem, float t_sec) {
        match.phase = phase;
        match.phase_timer = timer;
        match.time_remaining = time_rem;
        font.BeginFrame(1280, 720);
        (void)hud.DrawHud(font, 1280, 720, snap, match, cfg, true, 60.0f, 8.0f, 0, nullptr, t_sec);
        font.EndFrame();
    };
    draw_phase_hud(rl::MatchPhase::KickoffCountdown, 2.5f, 300.0f, 1.0f);
    draw_phase_hud(rl::MatchPhase::KickoffCountdown, 1.5f, 300.0f, 2.0f);
    draw_phase_hud(rl::MatchPhase::KickoffCountdown, 0.5f, 300.0f, 3.0f);
    draw_phase_hud(rl::MatchPhase::ActivePlay, 0.0f, 8.5f, 3.5f); // GO! + radial gauge + last-10s
    match.last_scoring_team = static_cast<uint8_t>(rl::Team::Blue);
    match.last_scorer_car_id = 0;
    match.last_goal_speed_kmh = 104.0f;
    draw_phase_hud(rl::MatchPhase::GoalScored, 2.0f, 8.5f, 4.0f);
    match.replay_duration_sec = 5.0f;
    draw_phase_hud(rl::MatchPhase::ReplayPlayback, 3.0f, 8.5f, 5.0f);

    font.BeginFrame(1280, 720);
    float icon_x = 100.0f;
    for (rl::ProceduralArt::VectorIcon icon : {
             rl::ProceduralArt::VectorIcon::Arrow,
             rl::ProceduralArt::VectorIcon::Boost,
             rl::ProceduralArt::VectorIcon::Sound,
             rl::ProceduralArt::VectorIcon::Controller,
             rl::ProceduralArt::VectorIcon::Trophy,
             rl::ProceduralArt::VectorIcon::Alert}) {
        rl::ProceduralArt::DrawVectorIcon(font, icon, icon_x, 200.0f, 24.0f, 0.2f, 0.85f, 1.0f, 1.0f);
        icon_x += 48.0f;
    }
    font.EndFrame();

    // 4. Average CPU frame time over 10 frames (after 2 warmup frames)
    match.phase = rl::MatchPhase::ActivePlay;
    for (int w = 0; w < 2; ++w) {
        renderer.RenderScene(snap, match, cam, 6.0f + w * 0.016f);
        font.BeginFrame(1280, 720);
        (void)hud.DrawHud(font, 1280, 720, snap, match, cfg, true, 60.0f, 8.0f, 0, nullptr, 6.0f + w * 0.016f);
        font.EndFrame();
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < 10; ++f) {
        const float ts = 6.1f + f * 0.016f;
        renderer.RenderScene(snap, match, cam, ts);
        font.BeginFrame(1280, 720);
        (void)hud.DrawHud(font, 1280, 720, snap, match, cfg, true, 60.0f, 8.0f, 0, nullptr, ts);
        font.EndFrame();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_cpu_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;
#ifdef NDEBUG
    RL_ASSERT(avg_cpu_ms < 16.67);
#else
    RL_ASSERT(avg_cpu_ms < 50.0);
#endif

    RL_ASSERT_EQ(rl::gl::GetError(), static_cast<GLenum>(GL_NO_ERROR));

    hud.ShutdownGL();
    font.ShutdownGL();
    renderer.Shutdown();
    SDL_GL_DeleteContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
}

RL_TEST(Platform_GamepadOnlyNavigationFlowAndP1Lock) {
    // 1. Verify P1-only UI navigation contract & gamepad-vs-mouse cursor priority
    {
        int pad = -1;
        bool kb1 = false, kb2 = false;
        rl::InputManager::ResolveInputMapping(0, 2, 2, pad, kb1, kb2);
        RL_ASSERT_EQ(pad, 0);
        RL_ASSERT(kb1);
        rl::InputManager::ResolveInputMapping(1, 2, 2, pad, kb1, kb2);
        RL_ASSERT_EQ(pad, 1);
        RL_ASSERT(!kb1 && !kb2);

        using State = rl::Application::CursorControlState;
        RL_ASSERT(rl::Application::ComputeCursorState(true, true, rl::MatchPhase::MainMenu, true) == (State{false, false}));
        RL_ASSERT(rl::Application::ComputeCursorState(true, true, rl::MatchPhase::MainMenu, false) == (State{false, true}));
        RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::ActivePlay, true) == (State{true, false}));
        RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::ReplayPlayback, true) == (State{false, false}));
        RL_ASSERT(rl::Application::ComputeCursorState(true, false, rl::MatchPhase::ReplayPlayback, false) == (State{false, true}));
    }

    // 2. Replay skip voting isolation across local players (1P vote insufficient in 2P)
    {
        rl::MatchManager mm;
        rl::MatchConfig cfg{};
        cfg.mode = rl::GameMode::Soccar;
        cfg.team_size = 1;
        cfg.num_local_players = 2;
        mm.SetHumanControlled(true);
        mm.StartMatch(cfg);
        mm.RunHeadlessSteps(365);
        RL_ASSERT_EQ(mm.State().phase, rl::MatchPhase::ActivePlay);

        mm.MutableWorld().PlaceBall({0.0f, 4980.0f, 200.0f}, {0.0f, 2400.0f, 0.0f});
        for (int i = 0; i < 40 && mm.State().phase == rl::MatchPhase::ActivePlay; ++i) {
            mm.Step(rl::CarInput{});
        }
        RL_ASSERT_EQ(mm.State().phase, rl::MatchPhase::GoalScored);
        mm.RunHeadlessSteps(250);
        RL_ASSERT_EQ(mm.State().phase, rl::MatchPhase::ReplayPlayback);

        // P1 vote alone registers bit 0 but does NOT skip 2P replay yet; P2 vote completes skip
        RL_ASSERT(!mm.CastReplaySkipVote(0));
        RL_ASSERT_EQ(mm.State().phase, rl::MatchPhase::ReplayPlayback);
        RL_ASSERT_EQ(mm.State().replay_skip_votes_mask, static_cast<uint8_t>(1u));
        RL_ASSERT(mm.CastReplaySkipVote(1));
        RL_ASSERT_EQ(mm.State().phase, rl::MatchPhase::KickoffCountdown);
    }

    // 3. Full gamepad-only navigation flow with virtual SDL2 controllers & GL MenuHud
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMECONTROLLER) != 0) {
        std::printf("  [skip] SDL video/gamecontroller unavailable in headless env: %s\n", SDL_GetError());
        return;
    }

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

    SDL_Window* win = SDL_CreateWindow("rl_gamepad_nav_test",
                                       SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
                                       1280, 720,
                                       SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (!win) {
        std::printf("  [skip] SDL_CreateWindow unavailable in headless env: %s\n", SDL_GetError());
        SDL_Quit();
        return;
    }

    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    if (!ctx) {
        std::printf("  [skip] OpenGL 3.3 Core context unavailable: %s\n", SDL_GetError());
        SDL_DestroyWindow(win);
        SDL_Quit();
        return;
    }

    SDL_GL_MakeCurrent(win, ctx);
    RL_ASSERT(rl::gl::LoadFunctions());

    const int vidx0 = SDL_JoystickAttachVirtual(SDL_JOYSTICK_TYPE_GAMECONTROLLER, 6, 15, 1);
    const int vidx1 = SDL_JoystickAttachVirtual(SDL_JOYSTICK_TYPE_GAMECONTROLLER, 6, 15, 1);
    RL_ASSERT(vidx0 >= 0 && vidx1 >= 0);

    {
        rl::BitmapFont font;
        RL_ASSERT(font.InitializeGL());

        rl::InputManager input;
        input.Initialize();
        RL_ASSERT(input.ConnectedControllerCount() >= 2);

        SDL_GameController* p1_pad = input.ControllerHandleForPlayer(0, 2);
        SDL_GameController* p2_pad = input.ControllerHandleForPlayer(1, 2);
        RL_ASSERT(p1_pad != nullptr && p2_pad != nullptr && p1_pad != p2_pad);
        const SDL_JoystickID p1_inst = SDL_JoystickInstanceID(SDL_GameControllerGetJoystick(p1_pad));
        const SDL_JoystickID p2_inst = SDL_JoystickInstanceID(SDL_GameControllerGetJoystick(p2_pad));

        rl::MenuHud hud;
        rl::UserSettings settings{};
        rl::MatchConfig cfg{};
        rl::MatchState match{};
        match.phase = rl::MatchPhase::MainMenu;

        auto make_cbtn = [](SDL_JoystickID which, Uint8 button) {
            SDL_Event ev{};
            ev.type = SDL_CONTROLLERBUTTONDOWN;
            ev.cbutton.which = which;
            ev.cbutton.button = button;
            ev.cbutton.state = SDL_PRESSED;
            return ev;
        };

        auto step_menu = [&](const SDL_Event* ev, bool in_active_match = false) -> rl::MenuAction {
            input.BeginFrame();
            if (ev) {
                input.ProcessEvent(*ev, settings.bindings);
            }
            if (hud.IsMenuOpen() && hud.CurrentScreen() != rl::MenuScreen::PreMatchCarBuilder &&
                input.ConsumeMenuBack()) {
                hud.HandleBackPressed(in_active_match);
            }
            font.BeginFrame(1280, 720);
            const rl::MenuAction act = hud.UpdateAndDrawMenu(
                font, 1280, 720, input, settings, cfg, match, nullptr, 1.0f / 60.0f, nullptr);
            font.EndFrame();
            return act;
        };

        // Verify P2 gamepad button presses CANNOT drive global MenuHud navigation (P1-only lock)
        hud.OpenMainMenu();
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::MainHome);
        {
            const SDL_Event p2_down = make_cbtn(p2_inst, SDL_CONTROLLER_BUTTON_DPAD_DOWN);
            const SDL_Event p2_confirm = make_cbtn(p2_inst, SDL_CONTROLLER_BUTTON_A);
            input.BeginFrame();
            input.ProcessEvent(p2_down, settings.bindings);
            input.ProcessEvent(p2_confirm, settings.bindings);
            RL_ASSERT(!input.ConsumeMenuDown());
            RL_ASSERT(!input.ConsumeMenuConfirm());
            RL_ASSERT(input.ConsumePlayerMenuInput(1, 2).confirm);
        }

        // MainHome -> Options -> Controls -> Back -> MainHome via P1 gamepad
        const SDL_Event p1_down = make_cbtn(p1_inst, SDL_CONTROLLER_BUTTON_DPAD_DOWN);
        const SDL_Event p1_right = make_cbtn(p1_inst, SDL_CONTROLLER_BUTTON_DPAD_RIGHT);
        const SDL_Event p1_confirm = make_cbtn(p1_inst, SDL_CONTROLLER_BUTTON_A);
        const SDL_Event p1_back = make_cbtn(p1_inst, SDL_CONTROLLER_BUTTON_B);

        step_menu(&p1_down);    // row 1 = GARAGE
        step_menu(&p1_confirm); // open Garage
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::Garage);
        step_menu(&p1_back);    // Back -> MainHome
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::MainHome);

        step_menu(&p1_down);
        step_menu(&p1_down);
        step_menu(&p1_down);    // row 3 = OPTIONS
        step_menu(&p1_confirm); // open Options
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::Options);
        for (int k = 0; k < 9; ++k) {
            step_menu(&p1_down); // row 9 = CONTROLS & KEYBINDS
        }
        step_menu(&p1_confirm);
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::Controls);
        step_menu(&p1_back);    // Back -> Options
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::Options);
        step_menu(&p1_back);    // Back -> MainHome
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::MainHome);

        // MainHome -> PlayHub -> LocalPartySetup -> PreMatchCarBuilder -> StartMatch
        step_menu(&p1_confirm); // row 0 = PLAY -> PlayHub
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::PlayHub);
        RL_ASSERT(input.LastInputWasGamepad());

        step_menu(&p1_right);   // card 1 = LOCAL PARTY
        step_menu(&p1_confirm); // open LocalPartySetup
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::LocalPartySetup);

        // Move down past 4 core options + More Options to row 5 = BUILD CARS & PLAY
        for (int k = 0; k < 5; ++k) {
            step_menu(&p1_down);
        }
        step_menu(&p1_confirm);
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::PreMatchCarBuilder);

        // In PreMatchCarBuilder, BOTH P1 and P2 gamepads independently navigate to row 6 (READY) and confirm
        for (int k = 0; k < 6; ++k) {
            input.BeginFrame();
            input.ProcessEvent(p1_down, settings.bindings);
            input.ProcessEvent(make_cbtn(p2_inst, SDL_CONTROLLER_BUTTON_DPAD_DOWN), settings.bindings);
            font.BeginFrame(1280, 720);
            (void)hud.UpdateAndDrawMenu(font, 1280, 720, input, settings, cfg, match, nullptr, 1.0f / 60.0f, nullptr);
            font.EndFrame();
        }
        input.BeginFrame();
        input.ProcessEvent(p1_confirm, settings.bindings);
        input.ProcessEvent(make_cbtn(p2_inst, SDL_CONTROLLER_BUTTON_A), settings.bindings);
        font.BeginFrame(1280, 720);
        const rl::MenuAction start_act = hud.UpdateAndDrawMenu(
            font, 1280, 720, input, settings, cfg, match, nullptr, 1.0f / 60.0f, nullptr);
        font.EndFrame();
        RL_ASSERT_EQ(start_act, rl::MenuAction::StartMatch);

        // Active match -> PauseMenu -> RestartMatch
        hud.CloseMenu();
        match.phase = rl::MatchPhase::ActivePlay;
        hud.OpenPauseMenu();
        RL_ASSERT_EQ(hud.CurrentScreen(), rl::MenuScreen::PauseMenu);
        step_menu(&p1_down, true); // row 1 = RESTART MATCH
        const rl::MenuAction restart_act = step_menu(&p1_confirm, true);
        RL_ASSERT_EQ(restart_act, rl::MenuAction::RestartMatch);

        RL_ASSERT_EQ(rl::gl::GetError(), static_cast<GLenum>(GL_NO_ERROR));

        hud.ShutdownGL();
        font.ShutdownGL();
        input.Shutdown();
    }

    SDL_JoystickDetachVirtual(vidx1);
    SDL_JoystickDetachVirtual(vidx0);
    SDL_GL_DeleteContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
}

RL_TEST(Platform_DefaultResolutionScaleAndFboBypassBudget) {
    // 1. Default resolution_scale must unconditionally be 1.0f
    const rl::UserSettings defaults{};
    RL_ASSERT_EQ(defaults.resolution_scale, 1.0f);

    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::printf("  [skip] SDL_Init(SDL_INIT_VIDEO) unavailable in headless env: %s\n", SDL_GetError());
        return;
    }

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 0);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 0);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 0);

    constexpr int kWinW = 1280;
    constexpr int kWinH = 800;
    SDL_Window* win = SDL_CreateWindow("rl_res_scale_budget_test",
                                       SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
                                       kWinW, kWinH,
                                       SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (!win) {
        std::printf("  [skip] SDL_CreateWindow unavailable in headless env: %s\n", SDL_GetError());
        SDL_Quit();
        return;
    }

    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    if (!ctx) {
        std::printf("  [skip] OpenGL 3.3 Core context unavailable: %s\n", SDL_GetError());
        SDL_DestroyWindow(win);
        SDL_Quit();
        return;
    }

    SDL_GL_MakeCurrent(win, ctx);
    RL_ASSERT(rl::gl::LoadFunctions());

    rl::Renderer renderer;
    RL_ASSERT(renderer.Initialize(kWinW, kWinH, 1.00f));
    RL_ASSERT(renderer.IsReady());
    RL_ASSERT_EQ(renderer.FboWidth(), kWinW);
    RL_ASSERT_EQ(renderer.FboHeight(), kWinH);

    rl::PhysicsSnapshot snap{};
    snap.num_cars = 6;
    for (uint8_t i = 0; i < 6; ++i) {
        snap.cars[i].id = i;
        snap.cars[i].team = (i < 3) ? rl::Team::Blue : rl::Team::Orange;
        snap.cars[i].is_human = (i == 0);
        snap.cars[i].pos = {static_cast<float>((i % 3) - 1) * 420.0f,
                            (i < 3) ? -1200.0f : 1200.0f,
                            rl::cfg::CAR_RESTING_Z};
        snap.cars[i].vel = {0.0f, (i < 3) ? 1200.0f : -1200.0f, 0.0f};
        snap.cars[i].orient = rl::Quat::FromEuler(0.0f, (i < 3) ? 1.5707963f : -1.5707963f, 0.0f);
        snap.cars[i].boost = 75.0f;
    }
    snap.ball.pos = {0.0f, 0.0f, rl::cfg::BALL_RADIUS};
    snap.boost_pad_active_mask = 0x3FFFFFFFFULL;

    rl::MatchState match{};
    match.phase = rl::MatchPhase::ActivePlay;
    for (uint8_t i = 0; i < 6; ++i) {
        match.car_loadouts[i].body = static_cast<rl::CarBodyId>(i % rl::cosmetics::NUM_CAR_BODIES);
    }

    rl::Camera cam;
    cam.Reset(snap.cars[0].pos, snap.cars[0].orient, snap.ball.pos);

    // 2. 1.00f (FBO bypass) renders cleanly with <= 55 draw calls
    renderer.RenderScene(snap, match, cam, 1.0f);
    RL_ASSERT_EQ(rl::gl::GetError(), static_cast<GLenum>(GL_NO_ERROR));
    RL_ASSERT(renderer.LastFrameTelemetry().draw_calls <= 55u);

    // 3. 0.50f (FBO scaled) renders cleanly with <= 55 draw calls
    renderer.Resize(kWinW, kWinH, 0.50f);
    RL_ASSERT_EQ(renderer.FboWidth(), 640);
    RL_ASSERT_EQ(renderer.FboHeight(), 400);
    renderer.RenderScene(snap, match, cam, 1.5f);
    RL_ASSERT_EQ(rl::gl::GetError(), static_cast<GLenum>(GL_NO_ERROR));
    RL_ASSERT(renderer.LastFrameTelemetry().draw_calls <= 55u);

    // 4. 0.75f (FBO scaled) renders cleanly with <= 55 draw calls
    renderer.Resize(kWinW, kWinH, 0.75f);
    RL_ASSERT_EQ(renderer.FboWidth(), 960);
    RL_ASSERT_EQ(renderer.FboHeight(), 600);
    renderer.RenderScene(snap, match, cam, 2.0f);
    RL_ASSERT_EQ(rl::gl::GetError(), static_cast<GLenum>(GL_NO_ERROR));
    RL_ASSERT(renderer.LastFrameTelemetry().draw_calls <= 55u);

    // 5. Return to 1.00f (FBO bypass restored) renders cleanly with <= 55 draw calls
    renderer.Resize(kWinW, kWinH, 1.00f);
    RL_ASSERT_EQ(renderer.FboWidth(), kWinW);
    RL_ASSERT_EQ(renderer.FboHeight(), kWinH);
    renderer.RenderScene(snap, match, cam, 2.5f);
    RL_ASSERT_EQ(rl::gl::GetError(), static_cast<GLenum>(GL_NO_ERROR));
    RL_ASSERT(renderer.LastFrameTelemetry().draw_calls <= 55u);

    renderer.Shutdown();
    SDL_GL_DeleteContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
}

#include "net/lan_session.hpp"
#include <thread>
#include <chrono>

RL_TEST(Platform_LanSessionLoopbackHandshakeAndSnapshotSync) {
    // 1. Loadout pack/unpack round-trip
    rl::CarLoadout lo{};
    lo.body = rl::CarBodyId::Fennec;
    lo.blue_primary_idx = 3;
    lo.orange_primary_idx = 5;
    lo.accent_idx = 2;
    lo.finish = rl::PaintFinish::Anodized;
    lo.wheels = rl::WheelStyle::CyberBlade;
    lo.boost = rl::BoostStyle::DarkMatter;
    lo.trail = rl::TrailStyle::NeonCyan;
    lo.topper = rl::TopperStyle::Halo;
    lo.goal_explosion = rl::GoalExplosionStyle::Supernova;
    lo.decal_index = 2;
    uint8_t packed[12]{};
    rl::LanSession::PackLoadout(lo, packed);
    const rl::CarLoadout un = rl::LanSession::UnpackLoadout(packed);
    RL_ASSERT(un.body == lo.body);
    RL_ASSERT_EQ(un.blue_primary_idx, lo.blue_primary_idx);
    RL_ASSERT(un.wheels == lo.wheels);
    RL_ASSERT(un.boost == lo.boost);
    RL_ASSERT_EQ(un.decal_index, lo.decal_index);

    // 2. Real UDP loopback Host <-> Client handshake, input & snapshot sync
    rl::LanSession host;
    rl::LanSession client;
    constexpr uint16_t kTestPort = 27155;
    RL_ASSERT(host.StartHost(kTestPort));
    RL_ASSERT(client.ConnectToHost("127.0.0.1", kTestPort, lo));

    rl::LanHostSettings hcfg{};
    hcfg.mode = rl::GameMode::Soccar;
    hcfg.team_size = 2;
    hcfg.arena_theme = rl::ArenaTheme::FuturaGarden;
    hcfg.team_split = rl::LocalTeamSplit::Coop;
    hcfg.difficulty = rl::BotDifficulty::Gold;
    hcfg.in_match = false;

    for (int i = 0; i < 40 && !client.IsClientConnected(); ++i) {
        host.UpdateHost(1.0f / 60.0f, hcfg, rl::CarLoadout{});
        client.UpdateClient(1.0f / 60.0f, lo);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    RL_ASSERT(client.IsClientConnected());
    RL_ASSERT_EQ(host.HostTotalPlayers(), static_cast<uint8_t>(2));
    RL_ASSERT(host.GetGuestLoadout(1).body == rl::CarBodyId::Fennec);

    // 3. Client -> Host input delivery
    rl::CarInput cin{};
    cin.throttle = 0.85f;
    cin.steer = -0.5f;
    cin.boost = true;
    cin.jump = true;
    client.SendClientInput(cin, true, lo);
    for (int i = 0; i < 20; ++i) {
        host.UpdateHost(1.0f / 60.0f, hcfg, rl::CarLoadout{});
        if (host.GetGuestInput(1).boost) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    const rl::CarInput rx_in = host.GetGuestInput(1);
    RL_ASSERT(rx_in.boost && rx_in.jump);
    RL_ASSERT(std::fabs(rx_in.throttle - 0.85f) < 0.01f);
    RL_ASSERT(std::fabs(rx_in.steer + 0.5f) < 0.01f);
    RL_ASSERT(host.ConsumeGuestSkipReplay(1));

    // 4. Host -> Client authoritative snapshot sync
    hcfg.in_match = true;
    rl::PhysicsSnapshot snap{};
    snap.tick = 420;
    snap.ball.pos = {120.0f, -340.0f, 150.0f};
    snap.num_cars = 2;
    snap.cars[0].id = 0; snap.cars[0].team = rl::Team::Blue; snap.cars[0].pos = {0.0f, -1000.0f, 17.0f}; snap.cars[0].boost = 66.0f;
    snap.cars[1].id = 1; snap.cars[1].team = rl::Team::Blue; snap.cars[1].pos = {250.0f, -1200.0f, 17.0f}; snap.cars[1].boost = 88.5f;
    snap.cars[1].is_boosting = true;
    snap.boost_pad_active_mask = 0x15ULL;

    rl::MatchState ms{};
    ms.phase = rl::MatchPhase::ActivePlay;
    ms.blue_score = 3;
    ms.orange_score = 1;
    ms.time_remaining = 185.5f;
    ms.car_loadouts[1] = lo;

    rl::MatchConfig mcfg{};
    mcfg.mode = rl::GameMode::Soccar;
    mcfg.team_size = 2;
    mcfg.local_team_split = rl::LocalTeamSplit::Coop;
    std::array<uint8_t, rl::cfg::MAX_LOCAL_PLAYERS> hids{0, 1, 2, 3};

    host.BroadcastSnapshot(snap, ms, mcfg, rl::ArenaTheme::FuturaGarden, hids);
    for (int i = 0; i < 20 && !client.HasClientSnapshot(); ++i) {
        client.UpdateClient(1.0f / 60.0f, lo);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    RL_ASSERT(client.HasClientSnapshot());
    RL_ASSERT(client.IsClientInMatch());
    RL_ASSERT_EQ(client.ClientAssignedCarId(), static_cast<uint8_t>(1));
    RL_ASSERT_EQ(client.ClientMatchState().blue_score, 3);
    RL_ASSERT_EQ(client.ClientMatchState().orange_score, 1);
    const rl::PhysicsSnapshot csnap = client.GetInterpolatedClientSnapshot();
    RL_ASSERT_EQ(csnap.num_cars, static_cast<uint8_t>(2));
    RL_ASSERT(std::fabs(csnap.ball.pos.x - 120.0f) < 1.0f);
    RL_ASSERT(std::fabs(csnap.cars[1].boost - 88.5f) < 0.6f);
    RL_ASSERT(csnap.cars[1].is_boosting);

    client.Disconnect();
    host.Disconnect();
}
