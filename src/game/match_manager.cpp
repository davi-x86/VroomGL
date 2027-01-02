#include "game/match_manager.hpp"

#include "core/cosmetics.hpp"
#include "game/kickoffs.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rl {

namespace {

constexpr std::array<const char*, 24> kBotNamePool = {{
    "MAVERICK", "VORTEX",  "JESTER",  "STRIKER",
    "PHANTOM",  "COBRA",   "APEX",    "BLAZE",
    "FALCON",   "NOVA",    "REAPER",  "TITAN",
    "SPECTRE",  "KESTREL", "NITRO",   "BOLT",
    "ZEPHYR",   "RAPTOR",  "ORION",   "VIPER",
    "PULSE",    "DRIFTER", "LYNX",    "GOLIATH"
}};

inline void CopyCarName(std::array<char, 20>& dst, const char* src) noexcept {
    dst.fill('\0');
    if (!src) {
        return;
    }
    const size_t n = std::min(dst.size() - 1, std::strlen(src));
    std::memcpy(dst.data(), src, n);
    dst[n] = '\0';
}

} // namespace

MatchManager::MatchManager() {
    car_difficulties_.fill(BotDifficulty::Gold);
    state_.phase = MatchPhase::MainMenu;
}

MatchManager::~MatchManager() {
    player_recorder_.FlushToDisk();
}

void MatchManager::StartMatch(const MatchConfig& cfg) {
    config_ = cfg;
    config_.team_size = std::clamp<uint8_t>(cfg.team_size, 1, 3);
    const bool is_solo = (config_.mode == GameMode::FreePlay || config_.mode == GameMode::TrainingPack);
    if (config_.spectator_mode && !is_solo) {
        human_controlled_ = false;
    }
    num_local_players_ = (is_solo || !human_controlled_)
                             ? 1u
                             : std::clamp<uint8_t>(cfg.num_local_players, 1u,
                                                   static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
    config_.num_local_players = num_local_players_;

    if (!is_solo && num_local_players_ >= 2u) {
        uint8_t min_ts = 1u;
        if (config_.local_team_split == LocalTeamSplit::Coop) {
            min_ts = (num_local_players_ <= 3u) ? num_local_players_ : 2u;
        } else {
            min_ts = static_cast<uint8_t>((num_local_players_ + 1u) / 2u);
        }
        config_.team_size = std::clamp<uint8_t>(std::max(config_.team_size, min_ts), 1u, 3u);
    }

    car_difficulties_.fill(config_.bot_difficulty);
    if (config_.separate_orange_difficulty && !is_solo) {
        for (uint8_t i = config_.team_size; i < cfg::MAX_CARS; ++i) {
            car_difficulties_[i] = config_.orange_bot_difficulty;
        }
    }
    last_step_events_ = StepEvents{};
    stats_tracker_.Reset();
    state_ = MatchState{};
    state_.mode = config_.mode;

    MatchConfig world_cfg = config_;
    if (config_.mode == GameMode::TrainingPack) {
        world_cfg.mode = GameMode::FreePlay;
        world_cfg.team_size = 1;
        world_cfg.freeplay.player_team = Team::Blue;
        world_cfg.freeplay.boost_mode = TrainingBoostMode::Unlimited;
    }

    world_.Reset(world_cfg);
    human_car_ids_ = {0, 1, 2, 3};
    car_to_player_slot_.fill(-1);

    if (is_solo || num_local_players_ == 1u) {
        human_car_id_ = (!is_solo && config_.human_team == Team::Orange && config_.team_size < world_.NumCars())
                            ? config_.team_size
                            : 0;
        human_car_ids_[0] = human_car_id_;
        if (human_car_id_ < cfg::MAX_CARS) {
            car_to_player_slot_[human_car_id_] = 0;
        }
    } else {
        uint8_t blue_next = 0;
        uint8_t orange_next = config_.team_size;
        for (uint8_t p = 0; p < num_local_players_ && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
            const bool want_blue = (config_.local_team_split == LocalTeamSplit::Coop)
                                       ? (blue_next < config_.team_size)
                                       : ((p % 2u) == 0u);
            uint8_t assigned = 0;
            if (want_blue && blue_next < config_.team_size) {
                assigned = blue_next++;
            } else if (orange_next < world_.NumCars()) {
                assigned = orange_next++;
            } else if (blue_next < config_.team_size) {
                assigned = blue_next++;
            }
            human_car_ids_[p] = assigned;
            if (assigned < cfg::MAX_CARS) {
                car_to_player_slot_[assigned] = static_cast<int8_t>(p);
            }
        }
        human_car_id_ = human_car_ids_[0];
    }

    for (uint8_t i = 0; i < world_.NumCars(); ++i) {
        world_.MutableCar(i).is_human = (human_controlled_ && car_to_player_slot_[i] >= 0);
    }

    if (config_.mode == GameMode::FreePlay) {
        state_.phase = MatchPhase::ActivePlay;
        state_.time_remaining = 0.0f;
        AssignCarNames();
        AssignCarLoadouts();
        freeplay_boost_idle_timer_ = 0.0f;
        freeplay_goal_reset_timer_ = 0.0f;
        if (config_.freeplay.bot_autopilot) {
            (void)BotController::EnsureNeuralPolicyLoaded();
        }
        ResetFreePlayShot();
    } else if (config_.mode == GameMode::TrainingPack) {
        state_.phase = MatchPhase::ActivePlay;
        state_.time_remaining = 0.0f;
        AssignCarNames();
        AssignCarLoadouts();
        training_runner_.StartPack(config_.training_category, state_, world_);
    } else {
        soccar_.Reset(config_, state_);
        state_.first_touch_awarded = false;
        state_.num_active_callouts = 0;
        state_.active_callouts = {};
        AssignCarNames();
        AssignCarLoadouts();

        if (config_.mode == GameMode::Heatseeker) {
            heatseeker_.Reset(state_, config_.random_seed);
        } else {
            state_.heatseeker = HeatseekerState{};
        }

        if (config_.mode == GameMode::Rumble) {
            rumble_.Reset(config_, state_);
        } else {
            state_.rumble = RumbleState{};
        }

        if (config_.mode == GameMode::Heatseeker) {
            SetupHeatseekerKickoff(world_, config_.team_size);
            const Team first_serve = ((config_.random_seed ^ (config_.random_seed >> 3)) & 1u)
                                         ? Team::Orange
                                         : Team::Blue;
            heatseeker_.SetupSpawn(world_, first_serve);
        } else {
            SetupKickoff(world_, config_.team_size, soccar_.KickoffIndex());
        }
    }

    for (auto& bot : bots_) {
        bot.Reset();
    }
    const bool need_neural_ssl =
        (config_.bot_difficulty == BotDifficulty::Neural) ||
        (config_.separate_orange_difficulty && config_.orange_bot_difficulty == BotDifficulty::Neural);
    const bool need_neural_pro =
        (config_.bot_difficulty == BotDifficulty::NeuralPro) ||
        (config_.separate_orange_difficulty && config_.orange_bot_difficulty == BotDifficulty::NeuralPro);
    if (need_neural_ssl) {
        (void)BotController::LoadNeuralPolicy();
    }
    if (need_neural_pro) {
        (void)BotController::LoadNeuralProPolicy();
    }
    predictor_.Invalidate();
    predictor_.Update(world_, state_.heatseeker);
    if (human_controlled_) {
        player_recorder_.BeginSession(config_.mode, config_.team_size);
    } else {
        player_recorder_.FlushToDisk();
    }
}

void MatchManager::ResetToMainMenu() {
    player_recorder_.FlushToDisk();
    state_ = MatchState{};
    state_.phase = MatchPhase::MainMenu;
    last_step_events_ = StepEvents{};
    stats_tracker_.Reset();
    predictor_.Invalidate();
    for (auto& bot : bots_) {
        bot.Reset();
    }
}

void MatchManager::SetHumanControlled(bool human_plays) noexcept {
    human_controlled_ = human_plays;
    if (!human_controlled_) {
        player_recorder_.FlushToDisk();
    }
    for (uint8_t i = 0; i < world_.NumCars(); ++i) {
        world_.MutableCar(i).is_human = (human_plays && car_to_player_slot_[i] >= 0);
    }
    AssignCarNames();
    AssignCarLoadouts();
}

void MatchManager::SetHumanLoadout(const CarLoadout& loadout) noexcept {
    human_loadouts_[0] = loadout;
    if (human_controlled_ && human_car_id_ < cfg::MAX_CARS) {
        state_.car_loadouts[human_car_id_] = human_loadouts_[0];
        if (human_car_id_ < world_.NumCars()) {
            world_.MutableCar(human_car_id_).body = human_loadouts_[0].body;
        }
    }
}

void MatchManager::SetHumanLoadouts(const std::array<CarLoadout, cfg::MAX_LOCAL_PLAYERS>& loadouts) noexcept {
    human_loadouts_ = loadouts;
    if (!human_controlled_) {
        return;
    }
    for (uint8_t p = 0; p < num_local_players_ && p < cfg::MAX_LOCAL_PLAYERS; ++p) {
        const uint8_t cid = human_car_ids_[p];
        if (cid < cfg::MAX_CARS) {
            state_.car_loadouts[cid] = human_loadouts_[p];
            if (cid < world_.NumCars()) {
                world_.MutableCar(cid).body = human_loadouts_[p].body;
            }
        }
    }
}

void MatchManager::SetFreePlaySettings(const FreePlaySettings& fp) noexcept {
    const Team prev_team = config_.freeplay.player_team;
    const bool prev_autopilot = config_.freeplay.bot_autopilot;
    config_.freeplay = fp;
    if (config_.mode == GameMode::FreePlay && world_.NumCars() > 0) {
        CarState& car = world_.MutableCar(0);
        if (fp.player_team != prev_team) {
            car.team = fp.player_team;
        }
        if (fp.boost_mode == TrainingBoostMode::Unlimited) {
            car.boost = cfg::CAR_BOOST_MAX;
        }
        if (fp.bot_autopilot != prev_autopilot) {
            if (fp.bot_autopilot) {
                (void)BotController::EnsureNeuralPolicyLoaded();
                bots_[0].Reset();
                predictor_.Invalidate();
            }
            car.is_human = human_controlled_ && !fp.bot_autopilot;
        }
    }
}

void MatchManager::ResetFreePlayShot() noexcept {
    if (world_.NumCars() == 0) {
        return;
    }
    const bool is_blue = (config_.freeplay.player_team == Team::Blue);
    constexpr float kHalfPi = 1.5707963267948966f;

    BallState& ball = world_.MutableBall();
    ball = BallState{};
    ball.pos = Vec3{0.0f, 0.0f, cfg::BALL_RADIUS};

    CarState& car = world_.MutableCar(0);
    const int32_t keep_goals = car.goals;
    car = CarState{};
    car.id = 0;
    car.team = config_.freeplay.player_team;
    car.body = state_.car_loadouts[0].body;
    car.is_human = human_controlled_ && !config_.freeplay.bot_autopilot;
    car.goals = keep_goals;
    car.pos = Vec3{0.0f, is_blue ? -2048.0f : 2048.0f, cfg::CAR_RESTING_Z};
    car.orient = Quat::FromEuler(0.0f, is_blue ? kHalfPi : -kHalfPi, 0.0f);
    car.boost = (config_.freeplay.boost_mode == TrainingBoostMode::Unlimited)
                    ? cfg::CAR_BOOST_MAX
                    : cfg::CAR_BOOST_SPAWN;

    for (auto& pad : world_.MutableBoostPads()) {
        pad.is_active = true;
        pad.cooldown_timer = 0.0f;
    }

    bots_[0].Reset();
    freeplay_boost_idle_timer_ = 0.0f;
    freeplay_goal_reset_timer_ = 0.0f;
    state_.phase = MatchPhase::ActivePlay;
    state_.phase_timer = 0.0f;
    world_.SyncSnapshots();
    predictor_.Invalidate();
}

bool MatchManager::ExecuteFreePlayCommand(FreePlayCommand cmd) noexcept {
    if (config_.mode != GameMode::FreePlay || world_.NumCars() == 0 || cmd == FreePlayCommand::None) {
        return false;
    }

    if (cmd == FreePlayCommand::ToggleBotAutoPilot) {
        config_.freeplay.bot_autopilot = !config_.freeplay.bot_autopilot;
        if (config_.freeplay.bot_autopilot) {
            (void)BotController::EnsureNeuralPolicyLoaded();
            bots_[0].Reset();
            predictor_.Invalidate();
        }
        world_.MutableCar(0).is_human = human_controlled_ && !config_.freeplay.bot_autopilot;
        return true;
    }

    if (cmd == FreePlayCommand::ResetBall) {
        ResetFreePlayShot();
        return true;
    }

    const CarState& car = world_.GetCar(0);
    BallState& ball = world_.MutableBall();
    ball.is_frozen = false;
    ball.frozen_timer = 0.0f;
    ball.spiked_by_car_id = -1;
    ball.external_accel = Vec3::Zero();
    ball.ang_vel = Vec3::Zero();

    Vec3 fwd = car.orient.RotateVec(Vec3{1.0f, 0.0f, 0.0f});
    Vec3 flat_fwd{fwd.x, fwd.y, 0.0f};
    if (flat_fwd.LengthSq() < 1e-4f) {
        flat_fwd = (car.team == Team::Blue) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{0.0f, -1.0f, 0.0f};
    } else {
        flat_fwd = flat_fwd.Normalized();
    }

    auto clamp_ball_pos = [](Vec3 p) noexcept {
        p.x = std::clamp(p.x, -(cfg::ARENA_EXTENT_X - cfg::BALL_RADIUS - 80.0f),
                         cfg::ARENA_EXTENT_X - cfg::BALL_RADIUS - 80.0f);
        p.y = std::clamp(p.y, -(cfg::ARENA_EXTENT_Y - cfg::BALL_RADIUS - 80.0f),
                         cfg::ARENA_EXTENT_Y - cfg::BALL_RADIUS - 80.0f);
        p.z = std::clamp(p.z, cfg::BALL_RADIUS + 4.0f, cfg::ARENA_HEIGHT_Z - cfg::BALL_RADIUS - 80.0f);
        return p;
    };

    switch (cmd) {
    case FreePlayCommand::TakePossession: {
        // Place ball gently on top/front of car matching velocity for dribbling & flicks
        ball.pos = clamp_ball_pos(car.pos + flat_fwd * 42.0f + Vec3{0.0f, 0.0f, cfg::BALL_RADIUS + 54.0f});
        ball.vel = Vec3{car.vel.x, car.vel.y, std::max(0.0f, car.vel.z)} + Vec3{0.0f, 0.0f, 95.0f};
        break;
    }
    case FreePlayCommand::PassBall: {
        // Launch ball cleanly toward a lead point in front of the player's car
        const Vec3 target = clamp_ball_pos(car.pos + flat_fwd * 320.0f + car.vel * 0.45f + Vec3{0.0f, 0.0f, 180.0f});
        const Vec3 diff = target - ball.pos;
        const float flight = std::clamp(diff.Length() / 1650.0f, 0.35f, 1.15f);
        Vec3 v{
            diff.x / flight,
            diff.y / flight,
            (diff.z - 0.5f * cfg::GRAVITY_Z * flight * flight) / flight
        };
        const float spd = v.Length();
        if (spd > 2800.0f) {
            v = v * (2800.0f / spd);
        }
        ball.vel = v;
        break;
    }
    case FreePlayCommand::LaunchBall: {
        // Pop ball up in front of the car for fast aerials / air dribbles / flip resets
        if (Vec3::Distance(ball.pos, car.pos) > 950.0f) {
            ball.pos = clamp_ball_pos(car.pos + flat_fwd * 240.0f + Vec3{0.0f, 0.0f, cfg::BALL_RADIUS + 24.0f});
        }
        ball.vel = Vec3{car.vel.x * 0.45f + flat_fwd.x * 180.0f,
                        car.vel.y * 0.45f + flat_fwd.y * 180.0f,
                        920.0f};
        break;
    }
    case FreePlayCommand::DefendShot: {
        // Shoot ball toward the player's own net to practice saves
        const float own_goal_y = (car.team == Team::Blue) ? -cfg::ARENA_EXTENT_Y : cfg::ARENA_EXTENT_Y;
        const Vec3 goal_target{0.0f, own_goal_y, cfg::GOAL_HEIGHT * 0.58f};
        if (std::fabs(ball.pos.y - own_goal_y) < 1600.0f) {
            ball.pos = clamp_ball_pos(Vec3{
                std::clamp(car.pos.x * 0.4f, -1400.0f, 1400.0f),
                (car.team == Team::Blue) ? 600.0f : -600.0f,
                260.0f
            });
        }
        const Vec3 diff = goal_target - ball.pos;
        const float flight = std::clamp(diff.Length() / 2250.0f, 0.65f, 1.55f);
        Vec3 v{
            diff.x / flight,
            diff.y / flight,
            (diff.z - 0.5f * cfg::GRAVITY_Z * flight * flight) / flight
        };
        const float spd = v.Length();
        if (spd > 3200.0f) {
            v = v * (3200.0f / spd);
        }
        ball.vel = v;
        break;
    }
    case FreePlayCommand::RollToWall: {
        // Roll the ball cleanly toward & up the nearest side wall for wall-to-air / ceiling setups
        const float side_sign = (car.pos.x >= 0.0f) ? 1.0f : -1.0f;
        ball.pos = clamp_ball_pos(Vec3{
            side_sign * (cfg::ARENA_EXTENT_X - 1100.0f),
            std::clamp(car.pos.y, -2800.0f, 2800.0f),
            cfg::BALL_RADIUS + 8.0f
        });
        ball.vel = Vec3{side_sign * 1050.0f, flat_fwd.y * 220.0f, 120.0f};
        break;
    }
    case FreePlayCommand::ToggleBotAutoPilot:
    case FreePlayCommand::ResetBall:
    case FreePlayCommand::None:
        break;
    }

    if (state_.phase == MatchPhase::GoalScored) {
        state_.phase = MatchPhase::ActivePlay;
        freeplay_goal_reset_timer_ = 0.0f;
    }
    world_.SyncSnapshots();
    predictor_.Invalidate();
    return true;
}

bool MatchManager::ExecuteTrainingCommand(TrainingCommand cmd) noexcept {
    if (config_.mode != GameMode::TrainingPack ||
        world_.NumCars() == 0 ||
        cmd == TrainingCommand::None) {
        return false;
    }

    switch (cmd) {
    case TrainingCommand::ResetShot:
        training_runner_.ResetCurrentShot(state_, world_);
        break;
    case TrainingCommand::NextShot:
        training_runner_.NextShot(state_, world_);
        break;
    case TrainingCommand::PrevShot:
        training_runner_.PrevShot(state_, world_);
        break;
    case TrainingCommand::RestartPack:
        training_runner_.StartPack(state_.training.category, state_, world_);
        break;
    case TrainingCommand::None:
        return false;
    }

    last_step_events_ = StepEvents{};
    stats_tracker_.OnKickoffReset();
    world_.SyncSnapshots();
    predictor_.Invalidate();
    return true;
}

void MatchManager::AssignCarLoadouts() noexcept {
    uint32_t rng = ((config_.random_seed != 0u) ? config_.random_seed : 0x51A7F321u) ^ 0xBADC0FFEu;
    auto next_u32 = [&]() noexcept {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };

    for (uint8_t i = 0; i < cfg::MAX_CARS; ++i) {
        const int8_t pslot = car_to_player_slot_[i];
        if (human_controlled_ && pslot >= 0 && pslot < static_cast<int8_t>(num_local_players_)) {
            const CarLoadout& lo = human_loadouts_[static_cast<size_t>(pslot)];
            state_.car_loadouts[i] = lo;
            if (i < world_.NumCars()) {
                world_.MutableCar(i).body = lo.body;
            }
            continue;
        }
        CarLoadout lo{};
        lo.body = static_cast<CarBodyId>(next_u32() % cosmetics::NUM_CAR_BODIES);
        lo.blue_primary_idx = static_cast<uint8_t>(next_u32() % cosmetics::NUM_BLUE_COLORS);
        lo.orange_primary_idx = static_cast<uint8_t>(next_u32() % cosmetics::NUM_ORANGE_COLORS);
        lo.accent_idx = static_cast<uint8_t>(next_u32() % cosmetics::NUM_ACCENT_COLORS);
        lo.finish = static_cast<PaintFinish>(next_u32() % cosmetics::NUM_PAINT_FINISHES);
        lo.wheels = static_cast<WheelStyle>(next_u32() % cosmetics::NUM_WHEEL_STYLES);
        lo.boost = static_cast<BoostStyle>(next_u32() % cosmetics::NUM_BOOST_STYLES);
        // ~45% of bots wear a topper so the field looks lively without clutter
        lo.topper = ((next_u32() % 100u) < 45u)
                        ? static_cast<TopperStyle>(1u + (next_u32() % (cosmetics::NUM_TOPPER_STYLES - 1u)))
                        : TopperStyle::None;
        lo.goal_explosion = static_cast<GoalExplosionStyle>(next_u32() % cosmetics::NUM_GOAL_EXPLOSIONS);
        lo.decal_index = static_cast<int16_t>(next_u32() % cosmetics::NUM_BUILTIN_DECALS);
        state_.car_loadouts[i] = lo;
        if (i < world_.NumCars()) {
            world_.MutableCar(i).body = lo.body;
        }
    }
}

void MatchManager::AssignCarNames() noexcept {
    std::array<size_t, kBotNamePool.size()> order{};
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }

    // Deterministic Fisher-Yates shuffle based on match random_seed
    uint32_t rng = (config_.random_seed != 0u) ? config_.random_seed : 0x9E3779B9u;
    auto next_u32 = [&]() noexcept {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (size_t i = order.size() - 1; i > 0; --i) {
        const size_t j = static_cast<size_t>(next_u32() % static_cast<uint32_t>(i + 1));
        std::swap(order[i], order[j]);
    }

    size_t bot_pick = 0;
    static constexpr std::array<const char*, cfg::MAX_LOCAL_PLAYERS> kPlayerNames = {{"P1", "P2", "P3", "P4"}};
    for (uint8_t i = 0; i < cfg::MAX_CARS; ++i) {
        const int8_t pslot = car_to_player_slot_[i];
        if (human_controlled_ && pslot >= 0 && pslot < static_cast<int8_t>(num_local_players_)) {
            if (num_local_players_ == 1u) {
                CopyCarName(state_.car_names[i], "YOU");
            } else {
                CopyCarName(state_.car_names[i], kPlayerNames[static_cast<size_t>(pslot)]);
            }
        } else {
            CopyCarName(state_.car_names[i], kBotNamePool[order[bot_pick % order.size()]]);
            ++bot_pick;
        }
    }
}

bool MatchManager::SkipReplay() noexcept {
    if (soccar_.SkipReplay(state_)) {
        if (state_.phase == MatchPhase::MatchOver) {
            player_recorder_.FlushToDisk();
        } else {
            HandleKickoffReset();
        }
        return true;
    }
    return false;
}

bool MatchManager::CastReplaySkipVote(uint8_t player_idx) noexcept {
    if (state_.phase != MatchPhase::ReplayPlayback) {
        return false;
    }
    const uint8_t needed = std::max<uint8_t>(1u, std::min<uint8_t>(num_local_players_, cfg::MAX_LOCAL_PLAYERS));
    state_.replay_skip_votes_needed = needed;
    if (player_idx >= needed) {
        return false;
    }
    state_.replay_skip_votes_mask |= static_cast<uint8_t>(1u << player_idx);
    const uint8_t all_mask = static_cast<uint8_t>((1u << needed) - 1u);
    if ((state_.replay_skip_votes_mask & all_mask) == all_mask) {
        return SkipReplay();
    }
    return false;
}

void MatchManager::SetCarDifficulty(uint8_t car_index, BotDifficulty diff) noexcept {
    if (car_index < cfg::MAX_CARS) {
        car_difficulties_[car_index] = diff;
        if (diff == BotDifficulty::Neural) {
            (void)BotController::EnsureNeuralPolicyLoaded();
        } else if (diff == BotDifficulty::NeuralPro) {
            (void)BotController::EnsureNeuralProPolicyLoaded();
        }
    }
}

void MatchManager::HandleKickoffReset() noexcept {
    soccar_.OnKickoffStarted();
    state_.last_touch_by_team = {-1, -1};
    state_.first_touch_awarded = false;
    state_.num_active_callouts = 0;
    state_.active_callouts = {};
    stats_tracker_.OnKickoffReset();

    if (config_.mode == GameMode::Heatseeker) {
        SetupHeatseekerKickoff(world_, config_.team_size);
        heatseeker_.OnGoalReset(state_, world_);
        const Team conceding_team = (state_.last_scoring_team == static_cast<uint8_t>(Team::Blue))
            ? Team::Orange : Team::Blue;
        heatseeker_.SetupSpawn(world_, conceding_team);
    } else {
        SetupKickoff(world_, config_.team_size, soccar_.KickoffIndex());
        if (config_.mode == GameMode::Rumble) {
            rumble_.OnGoalReset(state_, world_);
        }
    }

    for (auto& bot : bots_) {
        bot.Reset();
    }
    const bool need_neural_ssl =
        (config_.bot_difficulty == BotDifficulty::Neural) ||
        (config_.separate_orange_difficulty && config_.orange_bot_difficulty == BotDifficulty::Neural);
    const bool need_neural_pro =
        (config_.bot_difficulty == BotDifficulty::NeuralPro) ||
        (config_.separate_orange_difficulty && config_.orange_bot_difficulty == BotDifficulty::NeuralPro);
    if (need_neural_ssl) {
        (void)BotController::LoadNeuralPolicy();
    }
    if (need_neural_pro) {
        (void)BotController::LoadNeuralProPolicy();
    }
    predictor_.Invalidate();
}

void MatchManager::Step(const CarInput& human_input) {
    std::array<CarInput, cfg::MAX_LOCAL_PLAYERS> inputs{};
    inputs[0] = human_input;
    StepMulti(inputs);
}

void MatchManager::StepMulti(const std::array<CarInput, cfg::MAX_LOCAL_PLAYERS>& human_inputs) {
    const CarInput& human_input = human_inputs[0];
    last_step_events_ = StepEvents{};

    if (state_.phase == MatchPhase::MainMenu || state_.phase == MatchPhase::MatchOver) {
        return;
    }

    ++state_.tick_count;

    if (state_.phase == MatchPhase::ReplayPlayback) {
        state_.replay_skip_votes_needed = std::max<uint8_t>(1u, std::min<uint8_t>(num_local_players_, cfg::MAX_LOCAL_PLAYERS));
        stats_tracker_.TickCallouts(state_, cfg::DT);
        const SoccarStepResult res = soccar_.Update(config_, state_, world_, cfg::DT);
        if (state_.phase == MatchPhase::MatchOver) {
            player_recorder_.FlushToDisk();
        }
        if (res.request_kickoff_reset) {
            HandleKickoffReset();
        }
        return;
    }

    if (config_.mode == GameMode::FreePlay) {
        // Free Play (Training): 1 car, no match timer, custom boost modes, optional goal reset & AI auto-pilot
        const FreePlaySettings& fp = config_.freeplay;
        if (fp.bot_autopilot) {
            predictor_.Update(world_, state_.heatseeker);
            frame_inputs_[0] = bots_[0].ComputeInput(
                0, world_, state_, predictor_.GetPrediction(), BotDifficulty::Neural);
        } else {
            frame_inputs_[0] = human_input;
        }
        if (human_controlled_ && !fp.bot_autopilot && state_.phase == MatchPhase::ActivePlay) {
            player_recorder_.RecordMatchTick(
                world_, state_, frame_inputs_, car_difficulties_, 0u, true, state_.tick_count);
        }
        world_.SetCarInput(0, frame_inputs_[0]);
        stats_tracker_.PreStep(world_);
        world_.Step(cfg::DT);

        CarState& car = world_.MutableCar(0);
        if (fp.boost_mode == TrainingBoostMode::Unlimited) {
            car.boost = cfg::CAR_BOOST_MAX;
            freeplay_boost_idle_timer_ = 0.0f;
        } else if (fp.boost_mode == TrainingBoostMode::AutoRefill) {
            if (frame_inputs_[0].boost && car.boost > 0.1f) {
                freeplay_boost_idle_timer_ = 0.0f;
            } else {
                freeplay_boost_idle_timer_ += cfg::DT;
                if (freeplay_boost_idle_timer_ >= fp.boost_recharge_delay && car.boost < cfg::CAR_BOOST_MAX) {
                    car.boost = std::min(cfg::CAR_BOOST_MAX, car.boost + 65.0f * cfg::DT);
                }
            }
        }

        last_step_events_ = world_.LastStepEvents();
        if (state_.phase == MatchPhase::ActivePlay) {
            stats_tracker_.PostStep(config_, state_, world_, last_step_events_, cfg::DT);
            if (last_step_events_.goal_scored) {
                state_.last_goal_speed_kmh = world_.GetBall().vel.Length() * 0.036f;
                state_.last_scoring_team = static_cast<uint8_t>(last_step_events_.scoring_team);
                state_.last_scorer_car_id = 0;
                state_.last_goal_was_own_goal = false;
                ++car.goals;
                if (last_step_events_.scoring_team == Team::Blue) ++state_.blue_score;
                else ++state_.orange_score;

                if (!fp.disable_goal_reset) {
                    state_.phase = MatchPhase::GoalScored;
                    freeplay_goal_reset_timer_ = 1.65f;
                    BallState& b = world_.MutableBall();
                    b.is_exploded = true;
                    b.vel = Vec3::Zero();
                    b.ang_vel = Vec3::Zero();
                    b.is_frozen = false;
                    b.frozen_timer = 0.0f;
                    b.spiked_by_car_id = -1;
                }
            }
            if (human_controlled_) {
                player_recorder_.OnPostStepEvents(last_step_events_, state_);
            }
        } else if (state_.phase == MatchPhase::GoalScored) {
            stats_tracker_.TickCallouts(state_, cfg::DT);
            freeplay_goal_reset_timer_ -= cfg::DT;
            if (freeplay_goal_reset_timer_ <= 0.0f) {
                ResetFreePlayShot();
            }
        } else {
            stats_tracker_.TickCallouts(state_, cfg::DT);
        }
        return;
    }

    if (config_.mode == GameMode::TrainingPack) {
        frame_inputs_[0] = human_input;
        world_.SetCarInput(0, frame_inputs_[0]);
        stats_tracker_.PreStep(world_);
        world_.Step(cfg::DT);

        if (world_.NumCars() > 0) {
            world_.MutableCar(0).boost = cfg::CAR_BOOST_MAX;
        }

        last_step_events_ = world_.LastStepEvents();
        if (state_.phase == MatchPhase::ActivePlay &&
            !state_.training.pack_finished &&
            state_.training.banner_timer <= 0.0f) {
            stats_tracker_.PostStep(config_, state_, world_, last_step_events_, cfg::DT);
        } else {
            stats_tracker_.TickCallouts(state_, cfg::DT);
        }

        training_runner_.Update(state_, world_, last_step_events_, cfg::DT);
        return;
    }

#if defined(GEKKO)
    // On Nintendo Wii (729 MHz PowerPC 750), scale prediction rate/horizon for 3v3 vs 1v1/2v2
    const uint32_t pred_stride = (world_.NumCars() >= 5u) ? 6u : 4u;
    const int32_t pred_steps = (world_.NumCars() >= 5u) ? 90 : 120;
    if ((state_.tick_count % pred_stride) == 0u ||
        last_step_events_.num_ball_touches > 0u ||
        predictor_.GetPrediction().count == 0) {
        predictor_.Update(world_, state_.heatseeker, pred_steps);
    }
#else
    predictor_.Update(world_, state_.heatseeker);
#endif
    const BallPrediction& pred = predictor_.GetPrediction();

    const uint8_t num_cars = world_.NumCars();
    const bool freeze_for_countdown =
        (state_.phase == MatchPhase::KickoffCountdown ||
         state_.phase == MatchPhase::OvertimeCountdown);

    for (uint8_t i = 0; i < num_cars; ++i) {
        if (freeze_for_countdown) {
            frame_inputs_[i] = CarInput{};
        } else {
            const int8_t pslot = car_to_player_slot_[i];
            if (human_controlled_ && pslot >= 0 && pslot < static_cast<int8_t>(num_local_players_)) {
                frame_inputs_[i] = human_inputs[static_cast<size_t>(pslot)];
            } else {
#if defined(GEKKO)
                // Staggered bot decisions on Wii (30 Hz in 1v1/2v2, 20 Hz = <=1 bot/tick in 3v3)
                const uint32_t ai_stride = (num_cars >= 5u) ? 6u : 4u;
                if (((state_.tick_count + i) % ai_stride) == 0u || state_.tick_count <= 2u) {
                    frame_inputs_[i] = bots_[i].ComputeInput(
                        i, world_, state_, pred, car_difficulties_[i]);
                }
#else
                frame_inputs_[i] = bots_[i].ComputeInput(
                    i, world_, state_, pred, car_difficulties_[i]);
#endif
            }

            if (world_.GetCar(i).disruptor_active) {
                frame_inputs_[i].throttle = 1.0f;
                frame_inputs_[i].boost = true;
            }
        }
    }

    if (config_.mode == GameMode::Rumble) {
        rumble_.PreStep(state_, world_, frame_inputs_, cfg::DT);
        world_.SetRumbleSnapshotState(state_.rumble);
    }
    if (config_.mode == GameMode::Heatseeker) {
        heatseeker_.PreStep(state_, world_);
    }

    for (uint8_t i = 0; i < num_cars; ++i) {
        world_.SetCarInput(i, frame_inputs_[i]);
    }
    if (human_controlled_ && state_.phase == MatchPhase::ActivePlay && config_.mode == GameMode::Soccar) {
        player_recorder_.RecordMatchTick(
            world_, state_, frame_inputs_, car_difficulties_, human_car_id_, true, state_.tick_count);
    }

    // Keep at most ~1.5s of post-goal celebration in the 8s replay buffer so
    // >= 6.5s pre-goal (>= 5.0s before the decisive shot) is always preserved.
    const bool allow_replay_rec =
        !(state_.phase == MatchPhase::GoalScored && state_.phase_timer <= 1.5f);
    world_.SetReplayRecordingEnabled(allow_replay_rec);

    stats_tracker_.PreStep(world_);
    world_.Step(cfg::DT);

    // Optional Match Mutators (#4)
    if (state_.phase == MatchPhase::ActivePlay) {
        const MutatorSettings& mut = config_.mutators;
        if (mut.gravity != MutatorGravity::Normal) {
            const float gz_delta = (mut.gravity == MutatorGravity::Low) ? 370.0f : -450.0f;
            world_.MutableBall().vel.z += gz_delta * cfg::DT;
            for (uint8_t i = 0; i < num_cars; ++i) {
                CarState& c = world_.MutableCar(i);
                if (!c.on_ground && !c.is_demolished) {
                    c.vel.z += gz_delta * cfg::DT;
                }
            }
        }
        if (mut.boost == MutatorBoost::Unlimited) {
            for (uint8_t i = 0; i < num_cars; ++i) {
                world_.MutableCar(i).boost = cfg::CAR_BOOST_MAX;
            }
        } else if (mut.boost == MutatorBoost::AutoRecharge) {
            for (uint8_t i = 0; i < num_cars; ++i) {
                CarState& c = world_.MutableCar(i);
                if (!c.is_boosting && c.boost < cfg::CAR_BOOST_MAX) {
                    c.boost = std::min(cfg::CAR_BOOST_MAX, c.boost + 22.0f * cfg::DT);
                }
            }
        }
        if (mut.ball == MutatorBall::SuperBouncy) {
            const Vec3& prev_v = world_.PreviousSnapshot().ball.vel;
            BallState& b = world_.MutableBall();
            if ((b.vel - prev_v).LengthSq() > 260.0f * 260.0f && b.vel.LengthSq() > 100.0f) {
                b.vel = (b.vel * 1.18f).ClampLength(cfg::BALL_MAX_SPEED);
            }
        } else if (mut.ball == MutatorBall::Heavy) {
            BallState& b = world_.MutableBall();
            b.vel.z -= 260.0f * cfg::DT;
            b.vel *= 0.997f;
        }
    }

    if (config_.mode == GameMode::Heatseeker) {
        heatseeker_.PostStep(state_, world_);
    }
    if (config_.mode == GameMode::Rumble) {
        rumble_.PostStep(state_, world_);
    }

    last_step_events_ = world_.LastStepEvents();
    if (state_.phase == MatchPhase::ActivePlay) {
        for (uint8_t t = 0; t < last_step_events_.num_ball_touches; ++t) {
            const auto& touch = last_step_events_.ball_touches[t];
            if (touch.car_id < num_cars) {
                state_.last_touch_by_team[static_cast<size_t>(touch.team)] =
                    static_cast<int8_t>(touch.car_id);
            }
        }
        // Also mirror ball's last touch (covers Rumble Spikes / Plunger / etc.)
        const BallState& ball = world_.GetBall();
        if (ball.has_been_touched && ball.last_touch_car_id < num_cars) {
            state_.last_touch_by_team[static_cast<size_t>(ball.last_touch_team)] =
                static_cast<int8_t>(ball.last_touch_car_id);
        }

        if (last_step_events_.goal_scored) {
            const size_t team_idx = static_cast<size_t>(last_step_events_.scoring_team);
            const int8_t credited = state_.last_touch_by_team[team_idx];
            state_.last_goal_speed_kmh = ball.vel.Length() * 0.036f;
            if (credited >= 0 && credited < static_cast<int8_t>(num_cars)) {
                state_.last_scorer_car_id = credited;
                state_.last_goal_was_own_goal = false;
                ++world_.MutableCar(static_cast<uint8_t>(credited)).goals;
            } else if (ball.has_been_touched && ball.last_touch_car_id < num_cars) {
                state_.last_scorer_car_id = static_cast<int8_t>(ball.last_touch_car_id);
                state_.last_goal_was_own_goal = true;
            } else {
                state_.last_scorer_car_id = -1;
                state_.last_goal_was_own_goal = false;
            }
        }

        stats_tracker_.PostStep(config_, state_, world_, last_step_events_, cfg::DT);
        if (human_controlled_ && config_.mode == GameMode::Soccar) {
            player_recorder_.OnPostStepEvents(last_step_events_, state_);
        }
    } else {
        stats_tracker_.TickCallouts(state_, cfg::DT);
    }

    const SoccarStepResult res = soccar_.Update(config_, state_, world_, cfg::DT);
    if (state_.phase == MatchPhase::GoalScored && !world_.GetBall().is_exploded) {
        BallState& b = world_.MutableBall();
        b.is_exploded = true;
        b.vel = Vec3::Zero();
        b.ang_vel = Vec3::Zero();
        b.is_frozen = false;
        b.frozen_timer = 0.0f;
        b.spiked_by_car_id = -1;
    }
    if (state_.phase == MatchPhase::MatchOver) {
        player_recorder_.FlushToDisk();
    }
    if (res.request_kickoff_reset) {
        HandleKickoffReset();
    }
}

void MatchManager::RunHeadlessSteps(int32_t num_steps, const CarInput& human_input) {
    for (int32_t i = 0; i < num_steps; ++i) {
        Step(human_input);
    }
}

PhysicsSnapshot MatchManager::GetRenderSnapshot(float alpha) const noexcept {
    const float clamped_alpha = std::clamp(alpha, 0.0f, 1.0f);

    if (state_.phase == MatchPhase::ReplayPlayback) {
        const ReplayRingBuffer& buf = world_.ReplayBuffer();
        const int32_t count = buf.Count();
        if (count > 0) {
            const int32_t idx0 = std::clamp(soccar_.ReplayCursor(), 0, count - 1);
            const int32_t max_end = std::clamp(soccar_.ReplayEnd() - 1, 0, count - 1);
            const int32_t idx1 = std::min(idx0 + 1, max_end);
            PhysicsSnapshot snap = PhysicsWorld::InterpolateSnapshot(
                buf.GetFrame(idx0), buf.GetFrame(idx1), clamped_alpha);
            snap.heatseeker = state_.heatseeker;
            return snap;
        }
    }

    if (state_.tick_count == 0) {
        PhysicsSnapshot snap = world_.CurrentSnapshot();
        snap.heatseeker = state_.heatseeker;
        return snap;
    }

    PhysicsSnapshot snap = PhysicsWorld::InterpolateSnapshot(
        world_.PreviousSnapshot(), world_.CurrentSnapshot(), clamped_alpha);
    snap.heatseeker = state_.heatseeker;
    return snap;
}

const StepEvents& MatchManager::LastStepEvents() const noexcept {
    return last_step_events_;
}

} // namespace rl
