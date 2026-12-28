#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace rl {

struct SeasonTeam {
    std::array<char, 20> name{};
    bool is_player = false;
    int32_t wins = 0;
    int32_t losses = 0;
    int32_t goals_for = 0;
    int32_t goals_against = 0;
    int32_t points = 0;
};

struct SeasonFixture {
    uint8_t round = 0;
    uint8_t home_team = 0;
    uint8_t away_team = 1;
    bool played = false;
    int32_t home_score = 0;
    int32_t away_score = 0;
};

struct SeasonState {
    static constexpr uint8_t MAX_TEAMS = 8;
    static constexpr size_t MAX_FIXTURES = 28; // 8 teams single round-robin = 7 rounds * 4 matches

    bool active = false;
    bool completed = false;
    uint8_t num_teams = 6;       // 4, 6, or 8
    uint8_t team_size = 2;       // 1, 2, or 3
    uint8_t local_players = 1;   // 1..4 co-op on player's team
    BotDifficulty difficulty = BotDifficulty::Gold;
    ArenaTheme arena_theme = ArenaTheme::FuturaGarden;
    uint32_t seed = 2026u;
    uint8_t current_round = 0;
    uint8_t total_rounds = 5;
    uint8_t num_fixtures = 0;
    std::array<SeasonTeam, MAX_TEAMS> teams{};
    std::array<SeasonFixture, MAX_FIXTURES> fixtures{};
};

static_assert(std::is_trivially_copyable_v<SeasonTeam>, "SeasonTeam must be trivially copyable");
static_assert(std::is_trivially_copyable_v<SeasonFixture>, "SeasonFixture must be trivially copyable");
static_assert(std::is_trivially_copyable_v<SeasonState>, "SeasonState must be trivially copyable");

class SeasonManager {
public:
    [[nodiscard]] static SeasonState CreateSeason(uint8_t num_teams,
                                                  uint8_t team_size,
                                                  uint8_t local_players,
                                                  BotDifficulty difficulty,
                                                  ArenaTheme arena_theme,
                                                  uint32_t seed = 2026u) noexcept;

    [[nodiscard]] static const SeasonFixture* NextPlayerFixture(const SeasonState& s) noexcept;

    // Records the player's current-round fixture result, simulates all other fixtures in that round,
    // recomputes standings, and advances current_round / completed status.
    static bool RecordPlayerMatchResult(SeasonState& s,
                                        int32_t player_score,
                                        int32_t opponent_score) noexcept;

    static void RecomputeStandings(SeasonState& s) noexcept;

    [[nodiscard]] static std::array<uint8_t, SeasonState::MAX_TEAMS> SortedStandingsOrder(
        const SeasonState& s) noexcept;

    [[nodiscard]] static uint8_t PlayerRank(const SeasonState& s) noexcept;

    [[nodiscard]] static std::string Serialize(const SeasonState& s);
    static bool Deserialize(const std::string& text, SeasonState& out);
    static bool SaveToFile(const std::string& path, const SeasonState& s);
    static bool LoadFromFile(const std::string& path, SeasonState& out);
};

} // namespace rl
