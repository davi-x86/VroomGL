#pragma once

#include "core/constants.hpp"
#include "math/mat3.hpp"
#include "math/quat.hpp"
#include "math/vec3.hpp"

#include <array>
#include <cstdint>
#include <type_traits>

namespace rl {

enum class Team : uint8_t {
    Blue = 0,
    Orange = 1
};

enum class SplitScreenLayout : uint8_t {
    Horizontal = 0, // 2P: Top/Bottom; 3P: 1 Top wide + 2 Bottom; 4P: 2x2 grid
    Vertical = 1    // 2P: Left/Right; 3P: 2 Top + 1 Bottom wide; 4P: 2x2 grid
};

enum class LocalTeamSplit : uint8_t {
    Versus = 0, // Alternating Blue/Orange (e.g. 1v1, 2v2 split)
    Coop = 1    // All local players on Blue (overflow to Orange if > team_size)
};

// Viewport rectangle in top-left screen coordinates (pixels)
struct ViewportRect {
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;

    constexpr bool operator==(const ViewportRect&) const noexcept = default;
};

[[nodiscard]] inline std::array<ViewportRect, cfg::MAX_LOCAL_PLAYERS> ComputeSplitScreenViewports(
    int win_w, int win_h, uint8_t num_players, SplitScreenLayout layout) noexcept {
    std::array<ViewportRect, cfg::MAX_LOCAL_PLAYERS> vps{};
    const int w = (win_w > 1) ? win_w : 1;
    const int h = (win_h > 1) ? win_h : 1;
    const int hw = w / 2;
    const int hh = h / 2;
    const int rw = w - hw;
    const int bh = h - hh;

    if (num_players <= 1) {
        vps[0] = {0, 0, w, h};
    } else if (num_players == 2) {
        if (layout == SplitScreenLayout::Vertical) {
            vps[0] = {0, 0, hw, h};
            vps[1] = {hw, 0, rw, h};
        } else {
            vps[0] = {0, 0, w, hh};
            vps[1] = {0, hh, w, bh};
        }
    } else if (num_players == 3) {
        if (layout == SplitScreenLayout::Vertical) {
            // 2 Top + 1 Bottom wide
            vps[0] = {0, 0, hw, hh};
            vps[1] = {hw, 0, rw, hh};
            vps[2] = {0, hh, w, bh};
        } else {
            // 1 Top wide + 2 Bottom
            vps[0] = {0, 0, w, hh};
            vps[1] = {0, hh, hw, bh};
            vps[2] = {hw, hh, rw, bh};
        }
    } else {
        // 4P: 2x2 grid
        vps[0] = {0, 0, hw, hh};
        vps[1] = {hw, 0, rw, hh};
        vps[2] = {0, hh, hw, bh};
        vps[3] = {hw, hh, rw, bh};
    }
    return vps;
}

enum class GameMode : uint8_t {
    Soccar = 0,
    Heatseeker = 1,
    Rumble = 2,
    BeachBall = 3,
    FreePlay = 4,
    TrainingPack = 5
};

enum class TrainingPackCategory : uint8_t {
    Striker = 0,
    Goalie = 1,
    Aerial = 2,
    AirDribble = 3
};

enum class TrainingCommand : uint8_t {
    None = 0,
    ResetShot = 1,
    NextShot = 2,
    PrevShot = 3,
    RestartPack = 4
};

struct TrainingPackState {
    bool active = false;
    TrainingPackCategory category = TrainingPackCategory::Striker;
    uint8_t shot_index = 0;
    uint8_t shot_count = 0;
    uint8_t shots_completed = 0;
    uint32_t completed_mask = 0;
    float shot_timer = 0.0f;
    float shot_time_limit = 10.0f;
    float banner_timer = 0.0f;
    bool shot_succeeded = false;
    bool shot_failed = false;
    bool pack_finished = false;
    bool goalie_saved = false;
    float goalie_hold_timer = 0.0f;
    bool variance_enabled = false;
    uint32_t variance_seed = 1337u;
};

struct CameraSettings {
    float fov_deg = 110.0f;   // [60.0f, 120.0f], step 5.0f (or 1.0f fine)
    float distance = 270.0f;  // [100.0f, 400.0f], step 10.0f (uu)
    float height = 100.0f;    // [40.0f, 200.0f], step 10.0f (uu)
    float angle_deg = -4.0f;  // [-15.0f, 0.0f], step 1.0f (degrees)
    float stiffness = 0.50f;  // [0.0f, 1.0f], step 0.05f

    constexpr bool operator==(const CameraSettings&) const noexcept = default;
};

enum class PlayCalloutType : uint8_t {
    None = 0,
    FirstTouch = 1,
    AerialHit = 2,
    EpicSave = 3,
    Demolition = 4,
    ShotOnGoal = 5,
    Save = 6,
    Assist = 7,
    ClearBall = 8,
    CenterBall = 9,
    Goal = 10
};

enum class ControllerType : uint8_t {
    None = 0,
    Xbox = 1,
    PlayStation = 2,
    Nintendo = 3
};

enum class GamepadGlyph : uint8_t {
    South = 0,        // Xbox A / PS Cross / Nintendo B
    East = 1,         // Xbox B / PS Circle / Nintendo A
    West = 2,         // Xbox X / PS Square / Nintendo Y
    North = 3,        // Xbox Y / PS Triangle / Nintendo X
    LeftBumper = 4,   // LB / L1 / L
    RightBumper = 5,  // RB / R1 / R
    LeftTrigger = 6,  // LT / L2 / ZL
    RightTrigger = 7, // RT / R2 / ZR
    DPad = 8,
    Start = 9,
    Select = 10
};

struct PlayCalloutEvent {
    PlayCalloutType type = PlayCalloutType::None;
    uint8_t car_id = 0;
    Team team = Team::Blue;
    float ttl_sec = 0.0f;
    uint32_t tick = 0;
};

struct ScoreboardRow {
    uint8_t car_id = 0;
    Team team = Team::Blue;
    bool is_bot = true;
    std::array<char, 20> name{};
    int32_t goals = 0;
    int32_t shots = 0;
    int32_t saves = 0;
    int32_t demos = 0;
};

enum class TrainingBoostMode : uint8_t {
    Unlimited = 0,
    Standard = 1,
    AutoRefill = 2
};

enum class FreePlayCommand : uint8_t {
    None = 0,
    ResetBall = 1,
    TakePossession = 2,
    PassBall = 3,
    LaunchBall = 4,
    DefendShot = 5,
    RollToWall = 6,
    ToggleBotAutoPilot = 7
};

struct FreePlaySettings {
    TrainingBoostMode boost_mode = TrainingBoostMode::Unlimited;
    float boost_recharge_delay = 1.5f; // seconds (0.5 .. 3.0) when AutoRefill
    float game_speed = 1.0f;           // 0.50 .. 1.00
    bool disable_goal_reset = false;
    bool show_controls_hud = true;
    Team player_team = Team::Blue;
    bool bot_autopilot = false;
    bool show_hitbox = false;
    bool show_ball_trajectory = false;

    constexpr bool operator==(const FreePlaySettings&) const noexcept = default;
};

enum class BotDifficulty : uint8_t {
    Bronze = 0,
    Silver = 1,
    Gold = 2,
    Platinum = 3,
    Diamond = 4,
    Champion = 5,
    GrandChampion = 6,
    SSL = 7,
    NeuralPro = 8,
    Neural = 9
};

enum class RumbleItem : uint8_t {
    None = 0,
    Plunger = 1,
    GrapplingHook = 2,
    Haymaker = 3,
    Spikes = 4,
    Magnetizer = 5,
    Freeze = 6,
    Swapper = 7,
    Disruptor = 8,
    Boot = 9,
    PowerHitter = 10
};

enum class MatchPhase : uint8_t {
    MainMenu = 0,
    KickoffCountdown = 1,
    ActivePlay = 2,
    GoalScored = 3,
    ReplayPlayback = 4,
    OvertimeCountdown = 5,
    MatchOver = 6
};

enum class CarBodyId : uint8_t {
    Octane = 0,
    Fennec = 1,
    TakumiRXT = 2,
    Dominus = 3,
    Breakout = 4,
    Plank = 5
};

enum class PaintFinish : uint8_t {
    Glossy = 0,
    Matte = 1,
    Metallic = 2,
    Anodized = 3,
    Pearlescent = 4
};

enum class WheelStyle : uint8_t {
    Classic = 0,
    Sport5Spoke = 1,
    NeonRing = 2,
    GoldAlloy = 3,
    CyberBlade = 4,
    CrimsonRim = 5
};

enum class BoostStyle : uint8_t {
    Standard = 0,
    PlasmaBlue = 1,
    Emerald = 2,
    Inferno = 3,
    Rainbow = 4,
    Frost = 5,
    DarkMatter = 6
};

enum class TopperStyle : uint8_t {
    None = 0,
    Halo = 1,
    Crown = 2,
    DevilHorns = 3,
    TopHat = 4,
    Mohawk = 5
};

enum class GoalExplosionStyle : uint8_t {
    Classic = 0,
    Supernova = 1,
    Inferno = 2,
    Frostbite = 3,
    Rainbow = 4,
    Shockwave = 5
};

enum class ArenaTheme : uint8_t {
    FuturaGarden = 0,
    DFHStadium = 1,
    NeoTokyo = 2,
    UtopiaColiseum = 3
};

enum class TrailStyle : uint8_t {
    Classic = 0,
    NeonCyan = 1,
    SolarGold = 2,
    Crimson = 3,
    Rainbow = 4,
    VoidPurple = 5
};

struct CarLoadout {
    CarBodyId body = CarBodyId::Octane;
    uint8_t blue_primary_idx = 0;
    uint8_t orange_primary_idx = 0;
    uint8_t accent_idx = 0;
    PaintFinish finish = PaintFinish::Glossy;
    WheelStyle wheels = WheelStyle::Classic;
    BoostStyle boost = BoostStyle::Standard;
    TrailStyle trail = TrailStyle::Classic;
    TopperStyle topper = TopperStyle::None;
    GoalExplosionStyle goal_explosion = GoalExplosionStyle::Classic;
    int16_t decal_index = 0; // 0=None, 1..5=Built-in, 6+=Custom PNG/BMP from decals/custom/
    std::array<char, 48> custom_decal_name{};

    constexpr bool operator==(const CarLoadout&) const noexcept = default;
};

struct CarInput {
    float throttle = 0.0f;  // [-1, 1] (+ forward, - brake/reverse)
    float steer = 0.0f;     // [-1, 1] (+ right, - left)
    float pitch = 0.0f;     // [-1, 1] (+ nose up, - nose down)
    float yaw = 0.0f;       // [-1, 1] (+ nose right, - nose left)
    float roll = 0.0f;      // [-1, 1] (+ right wing down, - left wing down)
    bool jump = false;
    bool boost = false;
    bool handbrake = false;
    bool use_item = false;
};

struct WheelState {
    bool in_contact = false;
    Vec3 contact_point{};
    Vec3 contact_normal{};
    float suspension_compression = 0.0f;
};

struct CarHitboxSpec {
    Vec3 size{};
    Vec3 offset{};
};

// Exact RocketSim preset hitboxes & offsets (Octane shared by Fennec & Takumi RX-T)
[[nodiscard]] constexpr CarHitboxSpec GetCarHitbox(CarBodyId body) noexcept {
    switch (body) {
        case CarBodyId::Octane:
        case CarBodyId::Fennec:
        case CarBodyId::TakumiRXT:
            return {{cfg::CAR_HITBOX_X, cfg::CAR_HITBOX_Y, cfg::CAR_HITBOX_Z},
                    {cfg::CAR_HITBOX_OFFSET_X, 0.0f, cfg::CAR_HITBOX_OFFSET_Z}};
        case CarBodyId::Dominus:
            return {{127.927f, 83.280f, 31.300f}, {9.000f, 0.0f, 15.750f}};
        case CarBodyId::Breakout:
            return {{131.492f, 80.521f, 30.300f}, {12.500f, 0.0f, 11.750f}};
        case CarBodyId::Plank:
            return {{128.820f, 84.670f, 29.394f}, {9.00857f, 0.0f, 12.0942f}};
    }
    return {{cfg::CAR_HITBOX_X, cfg::CAR_HITBOX_Y, cfg::CAR_HITBOX_Z},
            {cfg::CAR_HITBOX_OFFSET_X, 0.0f, cfg::CAR_HITBOX_OFFSET_Z}};
}

struct CarState {
    uint8_t id = 0;
    Team team = Team::Blue;
    CarBodyId body = CarBodyId::Octane;
    bool is_human = false;
    bool is_demolished = false;

    Vec3 pos{};
    Vec3 vel{};
    Vec3 ang_vel{};
    Quat orient = Quat::Identity();

    float boost = cfg::CAR_BOOST_SPAWN;
    float demo_timer = 0.0f;
    float bump_cooldown_timer = 0.0f;
    float bump_air_timer = 0.0f;
    float ball_hit_extra_cooldown = 0.0f;
    int8_t last_bumped_car_id = -1;
    float supersonic_timer = 0.0f;
    bool is_supersonic = false;
    bool is_boosting = false;
    float boosting_timer = 0.0f;

    bool on_ground = true;
    uint8_t wheels_on_ground = 0;
    bool wheels_on_ball = false;
    std::array<WheelState, 4> wheels{};

    // Jump / flip state
    bool is_jumping = false;
    float jump_timer = 0.0f;
    bool has_jumped = false;
    bool has_double_jumped = false;
    bool has_flipped = false;
    float air_time_since_jump = 0.0f;
    float flip_timer = 0.0f;
    Vec3 flip_dir{};

    // World chassis contact & auto-flip recovery
    bool has_world_contact = false;
    Vec3 world_contact_normal{};
    bool is_auto_flipping = false;
    float auto_flip_timer = 0.0f;
    float auto_flip_torque_scale = 0.0f;
    float handbrake_val = 0.0f; // Analog powerslide [0, 1] (rise 5/s, fall 2/s)

    // Rumble modifier flags
    bool has_spikes = false;
    bool power_hitter_active = false;
    bool disruptor_active = false;
    Vec3 external_force{};

    // Match stats
    int32_t goals = 0;
    int32_t shots = 0;
    int32_t saves = 0;
    int32_t demos = 0;
};

struct BallState {
    Vec3 pos{0.0f, 0.0f, cfg::BALL_RADIUS};
    Vec3 vel{};
    Vec3 ang_vel{};
    Quat orient = Quat::Identity();
    Vec3 external_accel{};

    uint8_t last_touch_car_id = 0;
    Team last_touch_team = Team::Blue;
    bool has_been_touched = false;

    bool is_frozen = false;
    float frozen_timer = 0.0f;
    int8_t spiked_by_car_id = -1; // -1 if free
    bool is_beach_ball = false;
    bool is_exploded = false;     // true after goal explosion (disables ball collision & hides ball in replay)
};

struct StepEvents {
    struct BallTouchEvent {
        uint8_t car_id = 0;
        Team team = Team::Blue;
        Vec3 contact_point{};
        Vec3 normal{};
        float impulse_mag = 0.0f;
    };

    struct DemoEvent {
        uint8_t attacker_id = 0;
        uint8_t victim_id = 0;
        Vec3 pos{};
    };

    struct BoostPickupEvent {
        uint8_t car_id = 0;
        uint8_t pad_index = 0;
        bool is_large = false;
    };

    uint8_t num_ball_touches = 0;
    std::array<BallTouchEvent, 16> ball_touches{};

    bool ball_hit_backboard = false;
    Team backboard_side = Team::Blue;
    Vec3 backboard_hit_pos{};
    float backboard_hit_speed = 0.0f;

    uint8_t num_demos = 0;
    std::array<DemoEvent, cfg::MAX_CARS> demos{};

    uint8_t num_boost_pickups = 0;
    std::array<BoostPickupEvent, cfg::MAX_CARS * 2> boost_pickups{};

    bool goal_scored = false;
    Team scoring_team = Team::Blue;

    uint8_t num_callouts = 0;
    std::array<PlayCalloutEvent, 8> callouts{};
};

struct BoostPadState {
    Vec3 pos{};
    bool is_large = false;
    bool is_active = true;
    float cooldown_timer = 0.0f;
};

struct HeatseekerState {
    bool active = false;
    bool is_seeking = false; // False (white neutral ball) until first car touch
    Team target_team = Team::Orange;
    int32_t touch_count = 0;
    int32_t backboard_saves = 0;
    float current_target_speed = 0.0f;
    float intensity = 0.0f; // [0.0f..1.0f]
};

struct RumbleCarSlot {
    RumbleItem held_item = RumbleItem::None;
    float recharge_timer = cfg::RUMBLE_RECHARGE_SECONDS;
    bool item_active = false;
    float item_active_timer = 0.0f;
    int8_t target_car_id = -1;
    Vec3 hook_anchor{};
    RumbleItem active_item = RumbleItem::None;
    RumbleItem fx_item = RumbleItem::None;
    float fx_timer = 0.0f;
    float fx_duration = 0.40f;
    Vec3 fx_target_pos{};
    int8_t fx_target_car_id = -1;
};

struct RumbleState {
    std::array<RumbleCarSlot, cfg::MAX_CARS> slots{};
};

struct ArenaConfig {
    float extent_x = cfg::ARENA_EXTENT_X;
    float extent_y = cfg::ARENA_EXTENT_Y;
    float height_z = cfg::ARENA_HEIGHT_Z;
    float corner_bevel_sum = cfg::CORNER_BEVEL_SUM;
    float floor_wall_radius = cfg::FLOOR_WALL_RADIUS;
    float wall_ceiling_radius = cfg::WALL_CEILING_RADIUS;
    float corner_wall_radius = cfg::CORNER_WALL_RADIUS;
    float goal_half_width = cfg::GOAL_HALF_WIDTH;
    float goal_height = cfg::GOAL_HEIGHT;
    float goal_depth = cfg::GOAL_DEPTH;
    float goal_post_radius = cfg::GOAL_POST_RADIUS;
};

enum class MutatorGravity : uint8_t { Normal = 0, Low = 1, Heavy = 2 };
enum class MutatorBoost : uint8_t { Normal = 0, Unlimited = 1, AutoRecharge = 2 };
enum class MutatorBall : uint8_t { Normal = 0, SuperBouncy = 1, Heavy = 2 };
enum class MutatorGameSpeed : uint8_t { Normal = 0, Turbo = 1, SlowMo = 2 };

struct MutatorSettings {
    MutatorGravity gravity = MutatorGravity::Normal;
    MutatorBoost boost = MutatorBoost::Normal;
    MutatorBall ball = MutatorBall::Normal;
    MutatorGameSpeed speed = MutatorGameSpeed::Normal;

    constexpr bool operator==(const MutatorSettings&) const noexcept = default;
};

struct MatchConfig {
    GameMode mode = GameMode::Soccar;
    uint8_t team_size = 1; // 1, 2, or 3
    BotDifficulty bot_difficulty = BotDifficulty::Gold;
    uint32_t random_seed = 1337u;
    float match_duration_sec = cfg::SOCCAR_MATCH_SECONDS;
    FreePlaySettings freeplay{};
    MutatorSettings mutators{};
    TrainingPackCategory training_category = TrainingPackCategory::Striker;
    Team human_team = Team::Blue;
    uint8_t num_local_players = 1; // 1..4 local splitscreen human players
    LocalTeamSplit local_team_split = LocalTeamSplit::Versus;
    bool spectator_mode = false;
    bool separate_orange_difficulty = false;
    BotDifficulty orange_bot_difficulty = BotDifficulty::Gold;
};

struct MatchState {
    MatchPhase phase = MatchPhase::MainMenu;
    int32_t blue_score = 0;
    int32_t orange_score = 0;
    float time_remaining = cfg::SOCCAR_MATCH_SECONDS;
    float phase_timer = 0.0f;
    bool is_overtime = false;
    uint32_t tick_count = 0;
    uint8_t last_scoring_team = 0;
    int8_t last_scorer_car_id = -1;
    bool last_goal_was_own_goal = false;
    float last_goal_speed_kmh = 0.0f;
    float replay_duration_sec = 0.0f;
    uint8_t replay_skip_votes_mask = 0;
    uint8_t replay_skip_votes_needed = 1;
    std::array<int8_t, 2> last_touch_by_team{{-1, -1}};
    std::array<std::array<char, 20>, cfg::MAX_CARS> car_names{};
    std::array<CarLoadout, cfg::MAX_CARS> car_loadouts{};
    HeatseekerState heatseeker{};
    RumbleState rumble{};
    bool first_touch_awarded = false;
    uint8_t num_active_callouts = 0;
    std::array<PlayCalloutEvent, 6> active_callouts{};
    TrainingPackState training{};
    GameMode mode = GameMode::Soccar;
};

struct PhysicsSnapshot {
    uint32_t tick = 0;
    BallState ball{};
    uint8_t num_cars = 0;
    std::array<CarState, cfg::MAX_CARS> cars{};
    uint64_t boost_pad_active_mask = 0;
    HeatseekerState heatseeker{};
    RumbleState rumble{};
};

struct BallPredictionPoint {
    Vec3 pos{};
    Vec3 vel{};
    float time_offset = 0.0f;
};

struct BallPrediction {
    uint32_t valid_tick = 0;
    int32_t count = 0;
    std::array<BallPredictionPoint, cfg::BALL_PREDICTION_STEPS> points{};
    bool is_beach_ball = false;
    bool is_heatseeker = false;
    int16_t first_bounce_idx = -1;       // first arena surface bounce in points[]
    int16_t backboard_bounce_idx = -1;   // first backboard bounce in points[]
    int16_t goal_crossing_idx = -1;      // earliest point entering a goal mouth
    uint8_t goal_crossing_team = 0;      // Team (0=Blue, 1=Orange) that would score
};

// Keyboard/mouse control binding using SDL scancode and SDL mouse button IDs
// without pulling <SDL2/SDL.h> into simulation headers.
struct ControlBind {
    int32_t scancode = 0;     // SDL_Scancode (0 = unbound)
    int32_t mouse_button = 0; // SDL_BUTTON_LEFT=1, MIDDLE=2, RIGHT=3 (0 = unbound)

    constexpr bool operator==(const ControlBind&) const noexcept = default;
    [[nodiscard]] constexpr bool IsBound() const noexcept {
        return scancode != 0 || mouse_button != 0;
    }
};

struct InputBindings {
    // Default SDL2 scancodes: W=26, S=22, A=4, D=7, Q=20, E=8, Space=44,
    // LShift=225, C=6, F=9, Escape=41; mouse button 1 = Left Mouse Button.
    // Shared ground + air keys (W/S and A/D) are intentionally allowed.
    ControlBind throttle_fwd{26, 0};       // W
    ControlBind throttle_back{22, 0};      // S
    ControlBind steer_left{4, 0};          // A
    ControlBind steer_right{7, 0};         // D
    ControlBind pitch_up{22, 0};           // S (shared with throttle_back)
    ControlBind pitch_down{26, 0};         // W (shared with throttle_fwd)
    ControlBind roll_left{20, 0};          // Q
    ControlBind roll_right{8, 0};          // E
    ControlBind jump{44, 0};               // Space
    ControlBind boost{0, 1};               // Mouse Left
    ControlBind powerslide_airroll{225, 0}; // Left Shift
    ControlBind ball_cam{6, 0};            // C
    ControlBind use_item{9, 0};            // F
    ControlBind pause_menu{41, 0};         // Escape

    constexpr bool operator==(const InputBindings&) const noexcept = default;
};

struct UserSettings {
    InputBindings bindings{};
    float resolution_scale = 1.0f; // 0.5f, 0.75f, 1.0f
    bool vsync = true;
    float master_volume = 0.75f;
    GameMode last_mode = GameMode::Soccar;
    uint8_t last_team_size = 1;
    BotDifficulty last_difficulty = BotDifficulty::Gold;
    ArenaTheme arena_theme = ArenaTheme::FuturaGarden;
    CarLoadout loadout{};
    std::array<CarLoadout, cfg::MAX_LOCAL_PLAYERS> player_loadouts{};
    FreePlaySettings freeplay{};
    CameraSettings camera{};
    uint8_t local_players = 1; // 1..4
    SplitScreenLayout split_layout = SplitScreenLayout::Horizontal;
    LocalTeamSplit local_team_split = LocalTeamSplit::Versus;
    bool spectator_mode = false;
    BotDifficulty spectator_orange_difficulty = BotDifficulty::NeuralPro;
    MutatorSettings mutators{};
};

static_assert(std::is_trivially_copyable_v<ViewportRect>, "ViewportRect must be trivially copyable");

static_assert(std::is_trivially_copyable_v<TrainingPackState>, "TrainingPackState must be trivially copyable");
static_assert(std::is_trivially_copyable_v<CameraSettings>, "CameraSettings must be trivially copyable");
static_assert(std::is_trivially_copyable_v<PlayCalloutEvent>, "PlayCalloutEvent must be trivially copyable");
static_assert(std::is_trivially_copyable_v<ScoreboardRow>, "ScoreboardRow must be trivially copyable");
static_assert(std::is_trivially_copyable_v<FreePlaySettings>, "FreePlaySettings must be trivially copyable");

static_assert(std::is_trivially_copyable_v<CarLoadout>, "CarLoadout must be trivially copyable");

static_assert(std::is_trivially_copyable_v<CarInput>, "CarInput must be trivially copyable");
static_assert(std::is_trivially_copyable_v<WheelState>, "WheelState must be trivially copyable");
static_assert(std::is_trivially_copyable_v<CarState>, "CarState must be trivially copyable");
static_assert(std::is_trivially_copyable_v<BallState>, "BallState must be trivially copyable");
static_assert(std::is_trivially_copyable_v<StepEvents>, "StepEvents must be trivially copyable");
static_assert(std::is_trivially_copyable_v<BoostPadState>, "BoostPadState must be trivially copyable");
static_assert(std::is_trivially_copyable_v<HeatseekerState>, "HeatseekerState must be trivially copyable");
static_assert(std::is_trivially_copyable_v<RumbleCarSlot>, "RumbleCarSlot must be trivially copyable");
static_assert(std::is_trivially_copyable_v<RumbleState>, "RumbleState must be trivially copyable");
static_assert(std::is_trivially_copyable_v<ArenaConfig>, "ArenaConfig must be trivially copyable");
static_assert(std::is_trivially_copyable_v<MatchConfig>, "MatchConfig must be trivially copyable");
static_assert(std::is_trivially_copyable_v<MatchState>, "MatchState must be trivially copyable");
static_assert(std::is_trivially_copyable_v<PhysicsSnapshot>, "PhysicsSnapshot must be trivially copyable");
static_assert(std::is_trivially_copyable_v<BallPredictionPoint>, "BallPredictionPoint must be trivially copyable");
static_assert(std::is_trivially_copyable_v<BallPrediction>, "BallPrediction must be trivially copyable");
static_assert(std::is_trivially_copyable_v<ControlBind>, "ControlBind must be trivially copyable");
static_assert(std::is_trivially_copyable_v<InputBindings>, "InputBindings must be trivially copyable");
static_assert(std::is_trivially_copyable_v<UserSettings>, "UserSettings must be trivially copyable");

} // namespace rl
