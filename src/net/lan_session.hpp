#pragma once

#include "core/constants.hpp"
#include "core/types.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace rl {

enum class LanRole : uint8_t {
    None = 0,
    Host = 1,
    Client = 2
};

struct LanDiscoveredHost {
    std::array<char, 40> ip{};
    std::array<char, 24> host_name{};
    uint16_t port = 27015;
    GameMode mode = GameMode::Soccar;
    uint8_t team_size = 2;
    ArenaTheme arena_theme = ArenaTheme::FuturaGarden;
    LocalTeamSplit team_split = LocalTeamSplit::Coop;
    BotDifficulty difficulty = BotDifficulty::Gold;
    uint8_t players_connected = 1;
    uint8_t max_players = 4;
    bool in_match = false;
    float age_sec = 0.0f;
};

struct LanLobbyPeer {
    bool connected = false;
    uint8_t player_slot = 0; // 1..3
    std::array<char, 20> name{};
    CarLoadout loadout{};
    CarInput latest_input{};
    bool skip_replay_edge = false;
    float time_since_packet = 0.0f;
    uint32_t last_input_seq = 0;
};

struct LanHostSettings {
    GameMode mode = GameMode::Soccar;
    uint8_t team_size = 2;
    ArenaTheme arena_theme = ArenaTheme::FuturaGarden;
    LocalTeamSplit team_split = LocalTeamSplit::Coop;
    BotDifficulty difficulty = BotDifficulty::Gold;
    bool in_match = false;
};

// Cross-platform (Linux / Windows / Android) non-blocking UDP LAN Co-op & Versus session.
// Zero external dependencies; fixed-size wire packets (<= 1000 bytes, no IP fragmentation).
class LanSession {
public:
    static constexpr uint16_t kDefaultGamePort = 27015;
    static constexpr uint16_t kDiscoveryPort = 27016;
    static constexpr size_t kMaxDiscoveredHosts = 8;
    static constexpr size_t kMaxRemotePeers = cfg::MAX_LOCAL_PLAYERS - 1; // 3 remote guests + 1 host = 4 total

    LanSession() noexcept;
    ~LanSession();

    LanSession(const LanSession&) = delete;
    LanSession& operator=(const LanSession&) = delete;

    // Lifecycle
    bool StartHost(uint16_t game_port = kDefaultGamePort) noexcept;
    bool StartClientDiscovery() noexcept;
    bool ConnectToHost(const char* ip_str, uint16_t game_port = kDefaultGamePort,
                       const CarLoadout& local_loadout = {}) noexcept;
    void Disconnect() noexcept;

    [[nodiscard]] LanRole Role() const noexcept { return role_; }
    [[nodiscard]] bool IsHosting() const noexcept { return role_ == LanRole::Host; }
    [[nodiscard]] bool IsClient() const noexcept { return role_ == LanRole::Client; }
    [[nodiscard]] bool IsClientConnected() const noexcept { return role_ == LanRole::Client && client_connected_; }
    [[nodiscard]] bool IsClientInMatch() const noexcept { return IsClientConnected() && client_host_in_match_; }

    // Host API
    void UpdateHost(float dt, const LanHostSettings& host_cfg, const CarLoadout& host_loadout) noexcept;
    void BroadcastSnapshot(const PhysicsSnapshot& snap,
                           const MatchState& match,
                           const MatchConfig& cfg,
                           ArenaTheme arena_theme,
                           const std::array<uint8_t, cfg::MAX_LOCAL_PLAYERS>& human_car_ids) noexcept;
    [[nodiscard]] uint8_t HostTotalPlayers() const noexcept;
    [[nodiscard]] const std::array<LanLobbyPeer, kMaxRemotePeers>& RemotePeers() const noexcept { return peers_; }
    [[nodiscard]] CarInput GetGuestInput(uint8_t player_slot) const noexcept;
    [[nodiscard]] bool ConsumeGuestSkipReplay(uint8_t player_slot) noexcept;
    [[nodiscard]] CarLoadout GetGuestLoadout(uint8_t player_slot) const noexcept;

    // Client API
    void UpdateClient(float dt, const CarLoadout& local_loadout) noexcept;
    void SendClientInput(const CarInput& input, bool skip_replay_edge, const CarLoadout& local_loadout) noexcept;
    [[nodiscard]] bool HasClientSnapshot() const noexcept { return client_has_snapshot_; }
    [[nodiscard]] PhysicsSnapshot GetInterpolatedClientSnapshot() const noexcept;
    [[nodiscard]] const MatchState& ClientMatchState() const noexcept { return client_match_state_; }
    [[nodiscard]] const MatchConfig& ClientMatchConfig() const noexcept { return client_match_config_; }
    [[nodiscard]] ArenaTheme ClientArenaTheme() const noexcept { return client_arena_theme_; }
    [[nodiscard]] uint8_t ClientAssignedCarId() const noexcept { return client_assigned_car_id_; }
    [[nodiscard]] uint8_t ClientPlayerSlot() const noexcept { return client_player_slot_; }
    [[nodiscard]] uint8_t ClientTotalPlayers() const noexcept { return client_total_players_; }
    [[nodiscard]] float ClientPingMs() const noexcept { return client_ping_ms_; }
    [[nodiscard]] const std::array<BoostPadState, cfg::NUM_BOOST_PADS>& ClientBoostPads() const noexcept {
        return client_boost_pads_;
    }

    // Discovery & Info
    [[nodiscard]] size_t DiscoveredHostCount() const noexcept { return discovered_count_; }
    [[nodiscard]] const std::array<LanDiscoveredHost, kMaxDiscoveredHosts>& DiscoveredHosts() const noexcept {
        return discovered_;
    }
    [[nodiscard]] const char* LocalIpString() const noexcept { return local_ip_.data(); }
    [[nodiscard]] const char* StatusText() const noexcept { return status_text_.data(); }
    [[nodiscard]] uint16_t GamePort() const noexcept { return game_port_; }

    // Pure helper for headless tests
    static void PackLoadout(const CarLoadout& src, uint8_t dst[12]) noexcept;
    static CarLoadout UnpackLoadout(const uint8_t src[12]) noexcept;

private:
    void CloseSockets() noexcept;
    void DetectLocalIp() noexcept;
    void SetStatus(const char* msg) noexcept;
    void SendBeacon(const LanHostSettings& host_cfg) noexcept;
    void PollDiscoveryBeacons() noexcept;
    void InitClientBoostPadPositions() noexcept;

    struct PeerEndpoint {
        uint32_t addr_be = 0; // IPv4 address in network byte order
        uint16_t port_be = 0; // UDP port in network byte order
        uint32_t nonce = 0;
    };

    LanRole role_ = LanRole::None;
    intptr_t game_sock_ = -1;
    intptr_t disc_sock_ = -1;
    uint16_t game_port_ = kDefaultGamePort;
    bool wsa_initialized_ = false;

    std::array<char, 40> local_ip_{};
    std::array<char, 96> status_text_{};

    // Host state
    std::array<LanLobbyPeer, kMaxRemotePeers> peers_{};
    std::array<PeerEndpoint, kMaxRemotePeers> peer_addrs_{};
    float beacon_timer_ = 0.0f;
    float snap_send_accum_ = 0.0f;
    uint32_t host_snap_seq_ = 0;

    // Client discovery state
    std::array<LanDiscoveredHost, kMaxDiscoveredHosts> discovered_{};
    size_t discovered_count_ = 0;

    // Client connection state
    bool client_connecting_ = false;
    bool client_connected_ = false;
    bool client_host_in_match_ = false;
    bool client_has_snapshot_ = false;
    uint32_t client_host_addr_be_ = 0;
    uint16_t client_host_port_be_ = 0;
    uint32_t client_nonce_ = 1;
    uint32_t client_input_seq_ = 0;
    uint32_t client_last_snap_seq_ = 0;
    uint8_t client_player_slot_ = 1;
    uint8_t client_assigned_car_id_ = 1;
    uint8_t client_total_players_ = 2;
    float client_hello_timer_ = 0.0f;
    float client_input_accum_ = 0.0f;
    float client_timeout_timer_ = 0.0f;
    float client_snap_interp_timer_ = 0.0f;
    float client_snap_interval_ = 1.0f / 60.0f;
    float client_ping_ms_ = 0.0f;

    PhysicsSnapshot client_prev_snap_{};
    PhysicsSnapshot client_curr_snap_{};
    MatchState client_match_state_{};
    MatchConfig client_match_config_{};
    ArenaTheme client_arena_theme_ = ArenaTheme::FuturaGarden;
    std::array<BoostPadState, cfg::NUM_BOOST_PADS> client_boost_pads_{};
};

} // namespace rl
