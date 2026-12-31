#pragma once

#include "ai/ball_predictor.hpp"
#include "ai/bot_controller.hpp"
#include "core/constants.hpp"
#include "core/types.hpp"
#include "game/heatseeker_mode.hpp"
#include "game/match_stats.hpp"
#include "game/player_data_recorder.hpp"
#include "game/rumble_mode.hpp"
#include "game/soccar_mode.hpp"
#include "game/training_packs.hpp"
#include "physics/physics_world.hpp"

#include <array>
#include <cstdint>

namespace rl {

class MatchManager {
public:
    MatchManager();
    ~MatchManager();

    void StartMatch(const MatchConfig& cfg);
    void ResetToMainMenu();

    void Step(const CarInput& human_input);
    void StepMulti(const std::array<CarInput, cfg::MAX_LOCAL_PLAYERS>& human_inputs);
    void RunHeadlessSteps(int32_t num_steps, const CarInput& human_input = {});
    bool SkipReplay() noexcept;
    // Records a local player's vote to skip the replay. Returns true if all human players voted and replay skipped.
    bool CastReplaySkipVote(uint8_t player_idx) noexcept;

    void SetHumanControlled(bool human_plays) noexcept;
    void SetHumanLoadout(const CarLoadout& loadout) noexcept;
    void SetHumanLoadouts(const std::array<CarLoadout, cfg::MAX_LOCAL_PLAYERS>& loadouts) noexcept;
    void SetFreePlaySettings(const FreePlaySettings& fp) noexcept;
    bool ExecuteFreePlayCommand(FreePlayCommand cmd) noexcept;
    bool ExecuteTrainingCommand(TrainingCommand cmd) noexcept;
    void SetCarDifficulty(uint8_t car_index, BotDifficulty diff) noexcept;

    [[nodiscard]] const MatchConfig& Config() const noexcept { return config_; }
    [[nodiscard]] const MatchState& State() const noexcept { return state_; }
    [[nodiscard]] bool IsHumanControlled() const noexcept { return human_controlled_; }
    [[nodiscard]] uint8_t NumLocalPlayers() const noexcept { return num_local_players_; }
    [[nodiscard]] uint8_t HumanCarId(uint8_t player_idx = 0) const noexcept {
        return (player_idx < num_local_players_) ? human_car_ids_[player_idx] : human_car_id_;
    }
    [[nodiscard]] int8_t PlayerSlotForCar(uint8_t car_id) const noexcept {
        return (car_id < cfg::MAX_CARS) ? car_to_player_slot_[car_id] : -1;
    }
    [[nodiscard]] const PhysicsWorld& World() const noexcept { return world_; }
    [[nodiscard]] PhysicsWorld& MutableWorld() noexcept { return world_; }
    [[nodiscard]] const BallPrediction& Prediction() const noexcept {
        return predictor_.GetPrediction();
    }
    [[nodiscard]] const BallPrediction& RefreshPrediction() noexcept {
        predictor_.Update(world_, state_.heatseeker);
        return predictor_.GetPrediction();
    }
    [[nodiscard]] PhysicsSnapshot GetRenderSnapshot(float alpha) const noexcept;
    [[nodiscard]] const StepEvents& LastStepEvents() const noexcept;
    [[nodiscard]] const CarInput& LastCarInput(uint8_t car_id) const noexcept {
        return frame_inputs_[(car_id < cfg::MAX_CARS) ? car_id : 0u];
    }

private:
    void HandleKickoffReset() noexcept;
    void ResetFreePlayShot() noexcept;
    void AssignCarNames() noexcept;
    void AssignCarLoadouts() noexcept;

    MatchConfig config_{};
    MatchState state_{};
    PhysicsWorld world_{};
    BallPredictor predictor_{};
    std::array<BotController, cfg::MAX_CARS> bots_{};
    std::array<BotDifficulty, cfg::MAX_CARS> car_difficulties_{};
    std::array<CarInput, cfg::MAX_CARS> frame_inputs_{};
    std::array<CarLoadout, cfg::MAX_LOCAL_PLAYERS> human_loadouts_{};
    bool human_controlled_ = true;
    uint8_t human_car_id_ = 0;
    uint8_t num_local_players_ = 1;
    std::array<uint8_t, cfg::MAX_LOCAL_PLAYERS> human_car_ids_{0, 1, 2, 3};
    std::array<int8_t, cfg::MAX_CARS> car_to_player_slot_{-1, -1, -1, -1, -1, -1};
    float freeplay_boost_idle_timer_ = 0.0f;
    float freeplay_goal_reset_timer_ = 0.0f;

    SoccarMode soccar_{};
    HeatseekerMode heatseeker_{};
    RumbleMode rumble_{};
    StepEvents last_step_events_{};
    MatchStatsTracker stats_tracker_{};
    TrainingPackRunner training_runner_{};
    PlayerDataRecorder player_recorder_{};
};

} // namespace rl
