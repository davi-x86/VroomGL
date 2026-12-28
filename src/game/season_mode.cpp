#include "game/season_mode.hpp"

#include "core/cosmetics.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>

namespace rl {

namespace {

constexpr std::array<const char*, SeasonState::MAX_TEAMS> kLeagueClubNames = {{
    "PLAYER CLUB",
    "CYCLONES",
    "BOMBERS",
    "DRAGONS",
    "SKYHAWKS",
    "MONARCHS",
    "EXPRESS",
    "FURY"
}};

void CopyClubName(std::array<char, 20>& dst, const char* src) noexcept {
    dst.fill('\0');
    if (!src) {
        return;
    }
    const size_t n = std::min(dst.size() - 1, std::strlen(src));
    std::memcpy(dst.data(), src, n);
    dst[n] = '\0';
}

uint32_t NextRng(uint32_t& state) noexcept {
    if (state == 0u) {
        state = 0x9E3779B9u;
    }
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

uint8_t NormalizeTeamCount(uint8_t n) noexcept {
    if (n <= 4u) return 4u;
    if (n <= 6u) return 6u;
    return 8u;
}

} // namespace

SeasonState SeasonManager::CreateSeason(uint8_t num_teams,
                                        uint8_t team_size,
                                        uint8_t local_players,
                                        BotDifficulty difficulty,
                                        ArenaTheme arena_theme,
                                        uint32_t seed) noexcept {
    SeasonState s{};
    s.active = true;
    s.completed = false;
    s.num_teams = NormalizeTeamCount(num_teams);
    s.local_players = std::clamp<uint8_t>(local_players, 1u, static_cast<uint8_t>(cfg::MAX_LOCAL_PLAYERS));
    const uint8_t min_ts = (s.local_players >= 2u)
                               ? ((s.local_players <= 3u) ? s.local_players : 2u)
                               : 1u;
    s.team_size = std::clamp<uint8_t>(std::max(team_size, min_ts), 1u, 3u);
    s.difficulty = difficulty;
    s.arena_theme = arena_theme;
    s.seed = (seed != 0u) ? seed : 2026u;
    s.current_round = 0;
    s.total_rounds = static_cast<uint8_t>(s.num_teams - 1u);

    for (uint8_t i = 0; i < s.num_teams; ++i) {
        CopyClubName(s.teams[i].name, kLeagueClubNames[i]);
        s.teams[i].is_player = (i == 0u);
    }

    // Circle-method single round-robin schedule
    std::array<uint8_t, SeasonState::MAX_TEAMS> rot{};
    for (uint8_t i = 0; i < s.num_teams; ++i) {
        rot[i] = i;
    }

    uint8_t f_idx = 0;
    const uint8_t half = static_cast<uint8_t>(s.num_teams / 2u);
    for (uint8_t r = 0; r < s.total_rounds; ++r) {
        for (uint8_t m = 0; m < half && f_idx < SeasonState::MAX_FIXTURES; ++m) {
            uint8_t a = rot[m];
            uint8_t b = rot[static_cast<size_t>(s.num_teams - 1u - m)];
            if (b == 0u) {
                std::swap(a, b); // Keep player club as home (Blue) for clarity
            }
            SeasonFixture& fx = s.fixtures[f_idx++];
            fx.round = r;
            fx.home_team = a;
            fx.away_team = b;
            fx.played = false;
            fx.home_score = 0;
            fx.away_score = 0;
        }
        // Rotate indices [1 .. num_teams - 1] clockwise
        const uint8_t last = rot[static_cast<size_t>(s.num_teams - 1u)];
        for (uint8_t i = static_cast<uint8_t>(s.num_teams - 1u); i > 1u; --i) {
            rot[i] = rot[static_cast<size_t>(i - 1u)];
        }
        rot[1] = last;
    }
    s.num_fixtures = f_idx;
    return s;
}

const SeasonFixture* SeasonManager::NextPlayerFixture(const SeasonState& s) noexcept {
    if (!s.active || s.completed) {
        return nullptr;
    }
    for (uint8_t i = 0; i < s.num_fixtures && i < SeasonState::MAX_FIXTURES; ++i) {
        const SeasonFixture& fx = s.fixtures[i];
        if (!fx.played && fx.round == s.current_round &&
            (fx.home_team == 0u || fx.away_team == 0u)) {
            return &fx;
        }
    }
    return nullptr;
}

bool SeasonManager::RecordPlayerMatchResult(SeasonState& s,
                                            int32_t player_score,
                                            int32_t opponent_score) noexcept {
    if (!s.active || s.completed) {
        return false;
    }

    // Guarantee decisive Rocket League overtime outcome if tied
    int32_t p_sc = std::max(0, player_score);
    int32_t o_sc = std::max(0, opponent_score);
    if (p_sc == o_sc) {
        ++p_sc;
    }

    bool found_player = false;
    uint32_t rng = s.seed ^ (static_cast<uint32_t>(s.current_round + 1u) * 0x45D9F3Bu);

    for (uint8_t i = 0; i < s.num_fixtures && i < SeasonState::MAX_FIXTURES; ++i) {
        SeasonFixture& fx = s.fixtures[i];
        if (fx.round != s.current_round || fx.played) {
            continue;
        }
        if (fx.home_team == 0u || fx.away_team == 0u) {
            fx.home_score = (fx.home_team == 0u) ? p_sc : o_sc;
            fx.away_score = (fx.away_team == 0u) ? p_sc : o_sc;
            fx.played = true;
            found_player = true;
        } else {
            // Deterministic AI-vs-AI simulation (realistic RL scores 0..5, no draws)
            int32_t hs = static_cast<int32_t>(NextRng(rng) % 6u);
            int32_t as = static_cast<int32_t>(NextRng(rng) % 6u);
            if (hs == as) {
                if ((NextRng(rng) & 1u) == 0u) ++hs;
                else ++as;
            }
            fx.home_score = hs;
            fx.away_score = as;
            fx.played = true;
        }
    }

    if (!found_player) {
        return false;
    }

    RecomputeStandings(s);
    if (s.current_round + 1u < s.total_rounds) {
        ++s.current_round;
    } else {
        s.current_round = s.total_rounds;
        s.completed = true;
    }
    return true;
}

void SeasonManager::RecomputeStandings(SeasonState& s) noexcept {
    for (uint8_t i = 0; i < s.num_teams && i < SeasonState::MAX_TEAMS; ++i) {
        s.teams[i].wins = 0;
        s.teams[i].losses = 0;
        s.teams[i].goals_for = 0;
        s.teams[i].goals_against = 0;
        s.teams[i].points = 0;
    }

    for (uint8_t i = 0; i < s.num_fixtures && i < SeasonState::MAX_FIXTURES; ++i) {
        const SeasonFixture& fx = s.fixtures[i];
        if (!fx.played || fx.home_team >= s.num_teams || fx.away_team >= s.num_teams) {
            continue;
        }
        SeasonTeam& h = s.teams[fx.home_team];
        SeasonTeam& a = s.teams[fx.away_team];
        h.goals_for += fx.home_score;
        h.goals_against += fx.away_score;
        a.goals_for += fx.away_score;
        a.goals_against += fx.home_score;
        if (fx.home_score >= fx.away_score) {
            ++h.wins;
            h.points += 3;
            ++a.losses;
        } else {
            ++a.wins;
            a.points += 3;
            ++h.losses;
        }
    }
}

std::array<uint8_t, SeasonState::MAX_TEAMS> SeasonManager::SortedStandingsOrder(
    const SeasonState& s) noexcept {
    std::array<uint8_t, SeasonState::MAX_TEAMS> order{};
    const uint8_t n = std::min<uint8_t>(s.num_teams, SeasonState::MAX_TEAMS);
    for (uint8_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.begin() + n, [&](uint8_t a_idx, uint8_t b_idx) {
        const SeasonTeam& a = s.teams[a_idx];
        const SeasonTeam& b = s.teams[b_idx];
        if (a.points != b.points) return a.points > b.points;
        const int32_t gd_a = a.goals_for - a.goals_against;
        const int32_t gd_b = b.goals_for - b.goals_against;
        if (gd_a != gd_b) return gd_a > gd_b;
        if (a.goals_for != b.goals_for) return a.goals_for > b.goals_for;
        if (a.wins != b.wins) return a.wins > b.wins;
        return a_idx < b_idx;
    });
    return order;
}

uint8_t SeasonManager::PlayerRank(const SeasonState& s) noexcept {
    const auto order = SortedStandingsOrder(s);
    const uint8_t n = std::min<uint8_t>(s.num_teams, SeasonState::MAX_TEAMS);
    for (uint8_t i = 0; i < n; ++i) {
        if (order[i] == 0u) {
            return static_cast<uint8_t>(i + 1u);
        }
    }
    return 1u;
}

std::string SeasonManager::Serialize(const SeasonState& s) {
    std::ostringstream oss;
    oss << "active=" << (s.active ? 1 : 0) << "\n"
        << "completed=" << (s.completed ? 1 : 0) << "\n"
        << "num_teams=" << static_cast<int>(s.num_teams) << "\n"
        << "team_size=" << static_cast<int>(s.team_size) << "\n"
        << "local_players=" << static_cast<int>(s.local_players) << "\n"
        << "difficulty=" << static_cast<int>(s.difficulty) << "\n"
        << "arena_theme=" << static_cast<int>(s.arena_theme) << "\n"
        << "seed=" << s.seed << "\n"
        << "current_round=" << static_cast<int>(s.current_round) << "\n"
        << "total_rounds=" << static_cast<int>(s.total_rounds) << "\n"
        << "num_fixtures=" << static_cast<int>(s.num_fixtures) << "\n";
    for (uint8_t i = 0; i < s.num_fixtures && i < SeasonState::MAX_FIXTURES; ++i) {
        const SeasonFixture& fx = s.fixtures[i];
        oss << "fx_" << static_cast<int>(i) << "="
            << static_cast<int>(fx.round) << ","
            << static_cast<int>(fx.home_team) << ","
            << static_cast<int>(fx.away_team) << ","
            << (fx.played ? 1 : 0) << ","
            << fx.home_score << ","
            << fx.away_score << "\n";
    }
    return oss.str();
}

bool SeasonManager::Deserialize(const std::string& text, SeasonState& out) {
    SeasonState s{};
    std::istringstream iss(text);
    std::string line;
    bool parsed_any = false;

    while (std::getline(iss, line)) {
        const auto eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string key = line.substr(0, eq);
        const std::string val = line.substr(eq + 1);
        try {
            if (key == "active") {
                s.active = (std::stoi(val) != 0);
                parsed_any = true;
            } else if (key == "completed") {
                s.completed = (std::stoi(val) != 0);
                parsed_any = true;
            } else if (key == "num_teams") {
                s.num_teams = NormalizeTeamCount(static_cast<uint8_t>(std::clamp(std::stoi(val), 4, 8)));
                parsed_any = true;
            } else if (key == "team_size") {
                s.team_size = static_cast<uint8_t>(std::clamp(std::stoi(val), 1, 3));
                parsed_any = true;
            } else if (key == "local_players") {
                s.local_players = static_cast<uint8_t>(std::clamp(std::stoi(val), 1, cfg::MAX_LOCAL_PLAYERS));
                parsed_any = true;
            } else if (key == "difficulty") {
                s.difficulty = static_cast<BotDifficulty>(
                    std::clamp(std::stoi(val), 0, static_cast<int>(BotDifficulty::Neural)));
                parsed_any = true;
            } else if (key == "arena_theme") {
                s.arena_theme = static_cast<ArenaTheme>(
                    std::clamp(std::stoi(val), 0, static_cast<int>(cosmetics::NUM_ARENA_THEMES) - 1));
                parsed_any = true;
            } else if (key == "seed") {
                s.seed = static_cast<uint32_t>(std::stoul(val));
                parsed_any = true;
            } else if (key == "current_round") {
                s.current_round = static_cast<uint8_t>(std::clamp(std::stoi(val), 0, 7));
                parsed_any = true;
            } else if (key == "total_rounds") {
                s.total_rounds = static_cast<uint8_t>(std::clamp(std::stoi(val), 1, 7));
                parsed_any = true;
            } else if (key == "num_fixtures") {
                s.num_fixtures = static_cast<uint8_t>(
                    std::clamp(std::stoi(val), 0, static_cast<int>(SeasonState::MAX_FIXTURES)));
                parsed_any = true;
            } else if (key.rfind("fx_", 0) == 0) {
                const size_t idx = static_cast<size_t>(std::stoul(key.substr(3)));
                if (idx < SeasonState::MAX_FIXTURES) {
                    std::istringstream fss(val);
                    std::string tok;
                    std::array<int, 6> parts{};
                    size_t pi = 0;
                    while (pi < 6 && std::getline(fss, tok, ',')) {
                        parts[pi++] = std::stoi(tok);
                    }
                    if (pi == 6) {
                        SeasonFixture& fx = s.fixtures[idx];
                        fx.round = static_cast<uint8_t>(std::clamp(parts[0], 0, 7));
                        fx.home_team = static_cast<uint8_t>(std::clamp(parts[1], 0, 7));
                        fx.away_team = static_cast<uint8_t>(std::clamp(parts[2], 0, 7));
                        fx.played = (parts[3] != 0);
                        fx.home_score = std::max(0, parts[4]);
                        fx.away_score = std::max(0, parts[5]);
                        parsed_any = true;
                    }
                }
            }
        } catch (...) {
            // Skip malformed line
        }
    }

    if (!parsed_any) {
        return false;
    }

    for (uint8_t i = 0; i < s.num_teams && i < SeasonState::MAX_TEAMS; ++i) {
        CopyClubName(s.teams[i].name, kLeagueClubNames[i]);
        s.teams[i].is_player = (i == 0u);
    }
    RecomputeStandings(s);
    out = s;
    return true;
}

bool SeasonManager::SaveToFile(const std::string& path, const SeasonState& s) {
    if (path.empty()) {
        return false;
    }
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    ofs << Serialize(s);
    ofs.flush();
    return ofs.good();
}

bool SeasonManager::LoadFromFile(const std::string& path, SeasonState& out) {
    if (path.empty()) {
        return false;
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return Deserialize(oss.str(), out);
}

} // namespace rl
