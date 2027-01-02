#include "net/lan_session.hpp"
#include "core/cosmetics.hpp"
#include "physics/boost_pads.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using SockLenT = int;
using RawSockT = SOCKET;
static constexpr RawSockT kInvalidSock = INVALID_SOCKET;
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SockLenT = socklen_t;
using RawSockT = int;
static constexpr RawSockT kInvalidSock = -1;
#endif

namespace rl {

namespace {

constexpr uint8_t kMagic[4] = {'V', 'R', 'L', 'N'};
constexpr uint8_t kProtoVersion = 1;

enum PacketType : uint8_t {
    kPktBeacon   = 1,
    kPktHello    = 2,
    kPktWelcome  = 3,
    kPktInput    = 4,
    kPktSnapshot = 5,
    kPktBye      = 6
};

#pragma pack(push, 1)

struct WireBeacon {
    uint8_t magic[4];
    uint8_t version;
    uint8_t type;
    uint16_t game_port;
    uint8_t mode;
    uint8_t team_size;
    uint8_t arena_theme;
    uint8_t team_split;
    uint8_t difficulty;
    uint8_t players_connected;
    uint8_t max_players;
    uint8_t in_match;
    char host_name[24];
};

struct WireHello {
    uint8_t magic[4];
    uint8_t version;
    uint8_t type;
    uint16_t reserved;
    uint32_t nonce;
    char player_name[20];
    uint8_t loadout[12];
};

struct WireWelcome {
    uint8_t magic[4];
    uint8_t version;
    uint8_t type;
    uint8_t accepted;
    uint8_t player_slot;
    uint8_t assigned_car_id;
    uint8_t total_players;
    uint8_t in_match;
    uint8_t mode;
    uint8_t team_size;
    uint8_t arena_theme;
    uint8_t team_split;
    uint8_t difficulty;
    uint32_t nonce;
};

struct WireInput {
    uint8_t magic[4];
    uint8_t version;
    uint8_t type;
    uint8_t player_slot;
    uint8_t flags; // bit0=jump, bit1=boost, bit2=handbrake, bit3=use_item, bit4=skip_replay
    uint32_t seq;
    uint32_t nonce;
    float throttle;
    float steer;
    float pitch;
    float yaw;
    float roll;
    uint8_t loadout[12];
};

struct WireCar {
    uint8_t id;
    uint8_t team;
    uint8_t flags; // bit0=on_ground, bit1=supersonic, bit2=demolished, bit3=jumped, bit4=dbl_jump, bit5=flipped, bit6=boosting, bit7=handbrake
    uint8_t boost_u8; // 0..200 (0.5 boost steps)
    float pos[3];
    float vel[3];
    float orient[4];
    float ang_vel[3];
    uint8_t goals;
    uint8_t shots;
    uint8_t saves;
    uint8_t demos;
    uint8_t rumble_item;
    uint8_t rumble_active;
    uint8_t body_id;
    uint8_t reserved;
    uint8_t loadout[12];
    char name[16];
};

struct WireSnapshot {
    uint8_t magic[4];
    uint8_t version;
    uint8_t type;
    uint8_t assigned_car_id;
    uint8_t player_slot;
    uint32_t seq;
    uint32_t tick;
    uint8_t mode;
    uint8_t team_size;
    uint8_t arena_theme;
    uint8_t team_split;
    uint8_t phase;
    uint8_t is_overtime;
    uint8_t last_scoring_team;
    int8_t last_scorer_car_id;
    uint8_t last_goal_own;
    uint8_t replay_skip_mask;
    uint8_t replay_skip_needed;
    uint8_t num_cars;
    int16_t blue_score;
    int16_t orange_score;
    float time_remaining;
    float phase_timer;
    float last_goal_speed_kmh;
    uint8_t hs_active;
    uint8_t hs_target_team;
    uint8_t total_players;
    uint8_t reserved;
    float hs_intensity;
    float ball_pos[3];
    float ball_vel[3];
    float ball_orient[4];
    float ball_ang_vel[3];
    uint8_t ball_last_team;
    int8_t ball_last_car;
    uint16_t ball_pad;
    uint64_t boost_pad_mask;
    WireCar cars[cfg::MAX_CARS];
};

struct WireBye {
    uint8_t magic[4];
    uint8_t version;
    uint8_t type;
    uint8_t player_slot;
    uint8_t reserved;
    uint32_t nonce;
};

#pragma pack(pop)

static_assert(sizeof(WireSnapshot) <= 1200, "WireSnapshot must fit in a single UDP MTU without fragmentation");

bool HasValidMagic(const uint8_t* buf, size_t len) noexcept {
    return len >= 6 &&
           buf[0] == kMagic[0] && buf[1] == kMagic[1] &&
           buf[2] == kMagic[2] && buf[3] == kMagic[3] &&
           buf[4] == kProtoVersion;
}

RawSockT ToRawSock(intptr_t s) noexcept {
    return static_cast<RawSockT>(s);
}

intptr_t FromRawSock(RawSockT s) noexcept {
    return (s == kInvalidSock) ? -1 : static_cast<intptr_t>(s);
}

void CloseRawSock(intptr_t& s) noexcept {
    if (s == -1) return;
#if defined(_WIN32)
    closesocket(ToRawSock(s));
#else
    close(ToRawSock(s));
#endif
    s = -1;
}

bool SetNonBlocking(RawSockT s) noexcept {
#if defined(_WIN32)
    u_long mode = 1;
    return ioctlsocket(s, FIONBIO, &mode) == 0;
#else
    int flags = fcntl(s, F_GETFL, 0);
    if (flags < 0) return false;
    return fcntl(s, F_SETFL, flags | O_NONBLOCK) == 0;
#endif
}

RawSockT CreateUdpSocket(uint16_t bind_port, bool enable_broadcast, bool reuse_addr) noexcept {
    RawSockT s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == kInvalidSock) {
        return kInvalidSock;
    }
    if (reuse_addr) {
        int opt = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#if defined(SO_REUSEPORT) && !defined(_WIN32)
        setsockopt(s, SOL_SOCKET, SO_REUSEPORT, reinterpret_cast<const char*>(&opt), sizeof(opt));
#endif
    }
    if (enable_broadcast) {
        int bcast = 1;
        setsockopt(s, SOL_SOCKET, SO_BROADCAST, reinterpret_cast<const char*>(&bcast), sizeof(bcast));
    }
    SetNonBlocking(s);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(bind_port);
    if (bind(s, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        intptr_t tmp = FromRawSock(s);
        CloseRawSock(tmp);
        return kInvalidSock;
    }
    return s;
}

void SendUdp(intptr_t sock, uint32_t addr_be, uint16_t port_be, const void* data, size_t len) noexcept {
    if (sock == -1 || !data || len == 0) return;
    sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_addr.s_addr = addr_be;
    dst.sin_port = port_be;
    (void)sendto(ToRawSock(sock),
                 reinterpret_cast<const char*>(data),
                 static_cast<int>(len),
                 0,
                 reinterpret_cast<const sockaddr*>(&dst),
                 sizeof(dst));
}

bool IsSeqNewer(uint32_t seq, uint32_t last) noexcept {
    return static_cast<int32_t>(seq - last) > 0;
}

} // namespace

LanSession::LanSession() noexcept {
    std::snprintf(local_ip_.data(), local_ip_.size(), "127.0.0.1");
    SetStatus("IDLE");
    InitClientBoostPadPositions();
#if defined(_WIN32)
    WSADATA wsa{};
    wsa_initialized_ = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
#else
    wsa_initialized_ = true;
#endif
}

LanSession::~LanSession() {
    Disconnect();
#if defined(_WIN32)
    if (wsa_initialized_) {
        WSACleanup();
        wsa_initialized_ = false;
    }
#endif
}

void LanSession::InitClientBoostPadPositions() noexcept {
    InitDefaultBoostPads(client_boost_pads_);
}

void LanSession::SetStatus(const char* msg) noexcept {
    if (!msg) msg = "";
    std::snprintf(status_text_.data(), status_text_.size(), "%s", msg);
}

void LanSession::CloseSockets() noexcept {
    CloseRawSock(game_sock_);
    CloseRawSock(disc_sock_);
}

void LanSession::DetectLocalIp() noexcept {
    std::snprintf(local_ip_.data(), local_ip_.size(), "127.0.0.1");
    // Fast UDP route trick: connect() a UDP socket to 8.8.8.8:53 (sends 0 packets) to get primary LAN IPv4
    RawSockT probe = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (probe != kInvalidSock) {
        sockaddr_in dst{};
        dst.sin_family = AF_INET;
        dst.sin_port = htons(53);
        inet_pton(AF_INET, "8.8.8.8", &dst.sin_addr);
        if (connect(probe, reinterpret_cast<const sockaddr*>(&dst), sizeof(dst)) == 0) {
            sockaddr_in local{};
            SockLenT len = sizeof(local);
            if (getsockname(probe, reinterpret_cast<sockaddr*>(&local), &len) == 0) {
                char buf[INET_ADDRSTRLEN]{};
                if (inet_ntop(AF_INET, &local.sin_addr, buf, sizeof(buf)) != nullptr &&
                    std::strcmp(buf, "0.0.0.0") != 0 && std::strcmp(buf, "127.0.0.1") != 0) {
                    std::snprintf(local_ip_.data(), local_ip_.size(), "%s", buf);
                    intptr_t tmp = FromRawSock(probe);
                    CloseRawSock(tmp);
                    return;
                }
            }
        }
        intptr_t tmp = FromRawSock(probe);
        CloseRawSock(tmp);
    }
#if !defined(_WIN32)
    // Fallback: iterate network interfaces for first private non-loopback IPv4 (works offline on Wi-Fi hotspots)
    ifaddrs* ifa = nullptr;
    if (getifaddrs(&ifa) == 0 && ifa != nullptr) {
        for (ifaddrs* cur = ifa; cur != nullptr; cur = cur->ifa_next) {
            if (!cur->ifa_addr || cur->ifa_addr->sa_family != AF_INET) continue;
            const auto* sin = reinterpret_cast<const sockaddr_in*>(cur->ifa_addr);
            char buf[INET_ADDRSTRLEN]{};
            if (inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf)) != nullptr) {
                if (std::strncmp(buf, "127.", 4) != 0 && std::strcmp(buf, "0.0.0.0") != 0) {
                    std::snprintf(local_ip_.data(), local_ip_.size(), "%s", buf);
                    break;
                }
            }
        }
        freeifaddrs(ifa);
    }
#endif
}

void LanSession::PackLoadout(const CarLoadout& src, uint8_t dst[12]) noexcept {
    dst[0]  = static_cast<uint8_t>(src.body);
    dst[1]  = src.blue_primary_idx;
    dst[2]  = src.orange_primary_idx;
    dst[3]  = src.accent_idx;
    dst[4]  = static_cast<uint8_t>(src.finish);
    dst[5]  = static_cast<uint8_t>(src.wheels);
    dst[6]  = static_cast<uint8_t>(src.boost);
    dst[7]  = static_cast<uint8_t>(src.trail);
    dst[8]  = static_cast<uint8_t>(src.topper);
    dst[9]  = static_cast<uint8_t>(src.goal_explosion);
    dst[10] = static_cast<uint8_t>(std::clamp<int>(src.decal_index, 0, 255));
    dst[11] = 0;
}

CarLoadout LanSession::UnpackLoadout(const uint8_t src[12]) noexcept {
    CarLoadout out{};
    out.body               = static_cast<CarBodyId>(src[0] % cosmetics::NUM_CAR_BODIES);
    out.blue_primary_idx   = src[1] % cosmetics::NUM_BLUE_COLORS;
    out.orange_primary_idx = src[2] % cosmetics::NUM_ORANGE_COLORS;
    out.accent_idx         = src[3] % cosmetics::NUM_ACCENT_COLORS;
    out.finish             = static_cast<PaintFinish>(src[4] % cosmetics::NUM_PAINT_FINISHES);
    out.wheels             = static_cast<WheelStyle>(src[5] % cosmetics::NUM_WHEEL_STYLES);
    out.boost              = static_cast<BoostStyle>(src[6] % cosmetics::NUM_BOOST_STYLES);
    out.trail              = static_cast<TrailStyle>(src[7] % cosmetics::NUM_TRAIL_STYLES);
    out.topper             = static_cast<TopperStyle>(src[8] % cosmetics::NUM_TOPPER_STYLES);
    out.goal_explosion     = static_cast<GoalExplosionStyle>(src[9] % cosmetics::NUM_GOAL_EXPLOSIONS);
    out.decal_index        = static_cast<int16_t>(src[10] % cosmetics::NUM_BUILTIN_DECALS);
    return out;
}

void LanSession::Disconnect() noexcept {
    if (role_ == LanRole::Client && client_connected_ && game_sock_ != -1) {
        WireBye bye{};
        std::memcpy(bye.magic, kMagic, 4);
        bye.version = kProtoVersion;
        bye.type = kPktBye;
        bye.player_slot = client_player_slot_;
        bye.nonce = client_nonce_;
        SendUdp(game_sock_, client_host_addr_be_, client_host_port_be_, &bye, sizeof(bye));
    }
    CloseSockets();
    role_ = LanRole::None;
    peers_ = {};
    peer_addrs_ = {};
    discovered_ = {};
    discovered_count_ = 0;
    client_connecting_ = false;
    client_connected_ = false;
    client_host_in_match_ = false;
    client_has_snapshot_ = false;
    client_host_addr_be_ = 0;
    client_host_port_be_ = 0;
    client_input_seq_ = 0;
    client_last_snap_seq_ = 0;
    host_snap_seq_ = 0;
    SetStatus("DISCONNECTED");
}

bool LanSession::StartHost(uint16_t game_port) noexcept {
    Disconnect();
    game_port_ = (game_port == 0) ? kDefaultGamePort : game_port;
    RawSockT gs = CreateUdpSocket(game_port_, true, true);
    if (gs == kInvalidSock) {
        SetStatus("FAILED TO BIND UDP PORT");
        return false;
    }
    game_sock_ = FromRawSock(gs);
    role_ = LanRole::Host;
    beacon_timer_ = 0.0f;
    snap_send_accum_ = 0.0f;
    host_snap_seq_ = 0;
    DetectLocalIp();
    char msg[96]{};
    std::snprintf(msg, sizeof(msg), "HOSTING ON %s:%u", local_ip_.data(), static_cast<unsigned>(game_port_));
    SetStatus(msg);
    return true;
}

bool LanSession::StartClientDiscovery() noexcept {
    Disconnect();
    RawSockT ds = CreateUdpSocket(kDiscoveryPort, true, true);
    RawSockT gs = CreateUdpSocket(0, false, false);
    if (gs == kInvalidSock) {
        intptr_t tmp = FromRawSock(ds);
        CloseRawSock(tmp);
        SetStatus("FAILED TO OPEN CLIENT SOCKET");
        return false;
    }
    disc_sock_ = FromRawSock(ds);
    game_sock_ = FromRawSock(gs);
    role_ = LanRole::Client;
    DetectLocalIp();
    SetStatus("SCANNING WI-FI FOR vroomGL HOSTS...");
    return true;
}

bool LanSession::ConnectToHost(const char* ip_str, uint16_t game_port, const CarLoadout& local_loadout) noexcept {
    if (!ip_str || ip_str[0] == '\0') {
        SetStatus("INVALID IP ADDRESS");
        return false;
    }
    in_addr parsed{};
    if (inet_pton(AF_INET, ip_str, &parsed) != 1) {
        SetStatus("INVALID IPv4 FORMAT");
        return false;
    }
    if (role_ != LanRole::Client || game_sock_ == -1) {
        if (!StartClientDiscovery()) {
            return false;
        }
    }
    client_host_addr_be_ = parsed.s_addr;
    client_host_port_be_ = htons(game_port == 0 ? kDefaultGamePort : game_port);
    client_nonce_ = (client_nonce_ * 1664525u + 1013904223u) | 1u;
    client_connecting_ = true;
    client_connected_ = false;
    client_host_in_match_ = false;
    client_has_snapshot_ = false;
    client_hello_timer_ = 0.0f;
    client_timeout_timer_ = 0.0f;
    client_input_seq_ = 0;
    client_last_snap_seq_ = 0;

    WireHello hello{};
    std::memcpy(hello.magic, kMagic, 4);
    hello.version = kProtoVersion;
    hello.type = kPktHello;
    hello.nonce = client_nonce_;
#if defined(__ANDROID__)
    std::snprintf(hello.player_name, sizeof(hello.player_name), "ANDROID");
#elif defined(_WIN32)
    std::snprintf(hello.player_name, sizeof(hello.player_name), "WIN PC");
#else
    std::snprintf(hello.player_name, sizeof(hello.player_name), "LINUX PC");
#endif
    PackLoadout(local_loadout, hello.loadout);
    SendUdp(game_sock_, client_host_addr_be_, client_host_port_be_, &hello, sizeof(hello));

    char msg[96]{};
    std::snprintf(msg, sizeof(msg), "CONNECTING TO %s:%u...", ip_str, static_cast<unsigned>(game_port));
    SetStatus(msg);
    return true;
}

void LanSession::SendBeacon(const LanHostSettings& host_cfg) noexcept {
    if (role_ != LanRole::Host || game_sock_ == -1) return;
    WireBeacon b{};
    std::memcpy(b.magic, kMagic, 4);
    b.version = kProtoVersion;
    b.type = kPktBeacon;
    b.game_port = game_port_;
    b.mode = static_cast<uint8_t>(host_cfg.mode);
    b.team_size = host_cfg.team_size;
    b.arena_theme = static_cast<uint8_t>(host_cfg.arena_theme);
    b.team_split = static_cast<uint8_t>(host_cfg.team_split);
    b.difficulty = static_cast<uint8_t>(host_cfg.difficulty);
    b.players_connected = HostTotalPlayers();
    b.max_players = cfg::MAX_LOCAL_PLAYERS;
    b.in_match = host_cfg.in_match ? 1u : 0u;
#if defined(__ANDROID__)
    std::snprintf(b.host_name, sizeof(b.host_name), "vroomGL ANDROID");
#elif defined(_WIN32)
    std::snprintf(b.host_name, sizeof(b.host_name), "vroomGL WIN");
#else
    std::snprintf(b.host_name, sizeof(b.host_name), "vroomGL HOST");
#endif
    SendUdp(game_sock_, htonl(INADDR_BROADCAST), htons(kDiscoveryPort), &b, sizeof(b));
}

void LanSession::PollDiscoveryBeacons() noexcept {
    if (disc_sock_ == -1) return;
    uint8_t buf[256]{};
    for (int iter = 0; iter < 16; ++iter) {
        sockaddr_in from{};
        SockLenT from_len = sizeof(from);
        const int n = static_cast<int>(recvfrom(ToRawSock(disc_sock_),
                                                reinterpret_cast<char*>(buf),
                                                sizeof(buf),
                                                0,
                                                reinterpret_cast<sockaddr*>(&from),
                                                &from_len));
        if (n < static_cast<int>(sizeof(WireBeacon))) {
            break;
        }
        if (!HasValidMagic(buf, static_cast<size_t>(n)) || buf[5] != kPktBeacon) {
            continue;
        }
        WireBeacon b{};
        std::memcpy(&b, buf, sizeof(b));

        char ip_str[INET_ADDRSTRLEN]{};
        if (inet_ntop(AF_INET, &from.sin_addr, ip_str, sizeof(ip_str)) == nullptr) {
            continue;
        }

        // Update existing or append
        size_t idx = discovered_count_;
        for (size_t i = 0; i < discovered_count_; ++i) {
            if (std::strcmp(discovered_[i].ip.data(), ip_str) == 0 && discovered_[i].port == b.game_port) {
                idx = i;
                break;
            }
        }
        if (idx >= kMaxDiscoveredHosts) {
            continue;
        }
        if (idx == discovered_count_) {
            ++discovered_count_;
        }
        auto& h = discovered_[idx];
        std::snprintf(h.ip.data(), h.ip.size(), "%s", ip_str);
        b.host_name[sizeof(b.host_name) - 1] = '\0';
        std::snprintf(h.host_name.data(), h.host_name.size(), "%s", b.host_name);
        h.port = b.game_port;
        h.mode = static_cast<GameMode>(b.mode);
        h.team_size = std::clamp<uint8_t>(b.team_size, 1u, 3u);
        h.arena_theme = static_cast<ArenaTheme>(b.arena_theme % cosmetics::NUM_ARENA_THEMES);
        h.team_split = (b.team_split == static_cast<uint8_t>(LocalTeamSplit::Coop))
                           ? LocalTeamSplit::Coop
                           : LocalTeamSplit::Versus;
        h.difficulty = static_cast<BotDifficulty>(std::min<uint8_t>(b.difficulty, static_cast<uint8_t>(BotDifficulty::Neural)));
        h.players_connected = b.players_connected;
        h.max_players = b.max_players;
        h.in_match = (b.in_match != 0);
        h.age_sec = 0.0f;
    }
}

uint8_t LanSession::HostTotalPlayers() const noexcept {
    uint8_t n = 1;
    for (const auto& p : peers_) {
        if (p.connected) ++n;
    }
    return n;
}

CarInput LanSession::GetGuestInput(uint8_t player_slot) const noexcept {
    if (player_slot < 1 || player_slot > kMaxRemotePeers) return CarInput{};
    const auto& p = peers_[player_slot - 1];
    return p.connected ? p.latest_input : CarInput{};
}

bool LanSession::ConsumeGuestSkipReplay(uint8_t player_slot) noexcept {
    if (player_slot < 1 || player_slot > kMaxRemotePeers) return false;
    auto& p = peers_[player_slot - 1];
    const bool v = p.connected && p.skip_replay_edge;
    p.skip_replay_edge = false;
    return v;
}

CarLoadout LanSession::GetGuestLoadout(uint8_t player_slot) const noexcept {
    if (player_slot < 1 || player_slot > kMaxRemotePeers) return CarLoadout{};
    return peers_[player_slot - 1].loadout;
}

void LanSession::UpdateHost(float dt, const LanHostSettings& host_cfg, const CarLoadout& /*host_loadout*/) noexcept {
    if (role_ != LanRole::Host || game_sock_ == -1) return;

    // 1. Broadcast LAN discovery beacon every 0.5s
    beacon_timer_ -= dt;
    if (beacon_timer_ <= 0.0f) {
        SendBeacon(host_cfg);
        beacon_timer_ = 0.5f;
    }

    // 2. Receive packets from clients (Hello, Input, Bye)
    uint8_t buf[512]{};
    for (int iter = 0; iter < 64; ++iter) {
        sockaddr_in from{};
        SockLenT from_len = sizeof(from);
        const int n = static_cast<int>(recvfrom(ToRawSock(game_sock_),
                                                reinterpret_cast<char*>(buf),
                                                sizeof(buf),
                                                0,
                                                reinterpret_cast<sockaddr*>(&from),
                                                &from_len));
        if (n <= 0) break;
        if (!HasValidMagic(buf, static_cast<size_t>(n))) continue;

        const uint8_t ptype = buf[5];
        if (ptype == kPktHello && n >= static_cast<int>(sizeof(WireHello))) {
            WireHello h{};
            std::memcpy(&h, buf, sizeof(h));
            // Find existing peer by endpoint+nonce or first free slot
            int slot_idx = -1;
            for (size_t i = 0; i < kMaxRemotePeers; ++i) {
                if (peers_[i].connected &&
                    peer_addrs_[i].addr_be == from.sin_addr.s_addr &&
                    peer_addrs_[i].port_be == from.sin_port) {
                    slot_idx = static_cast<int>(i);
                    break;
                }
            }
            if (slot_idx < 0) {
                for (size_t i = 0; i < kMaxRemotePeers; ++i) {
                    if (!peers_[i].connected) {
                        slot_idx = static_cast<int>(i);
                        break;
                    }
                }
            }

            WireWelcome w{};
            std::memcpy(w.magic, kMagic, 4);
            w.version = kProtoVersion;
            w.type = kPktWelcome;
            w.nonce = h.nonce;
            w.mode = static_cast<uint8_t>(host_cfg.mode);
            w.team_size = host_cfg.team_size;
            w.arena_theme = static_cast<uint8_t>(host_cfg.arena_theme);
            w.team_split = static_cast<uint8_t>(host_cfg.team_split);
            w.difficulty = static_cast<uint8_t>(host_cfg.difficulty);
            w.in_match = host_cfg.in_match ? 1u : 0u;

            if (slot_idx >= 0) {
                auto& p = peers_[static_cast<size_t>(slot_idx)];
                p.connected = true;
                p.player_slot = static_cast<uint8_t>(slot_idx + 1);
                h.player_name[sizeof(h.player_name) - 1] = '\0';
                std::snprintf(p.name.data(), p.name.size(), "%s", h.player_name);
                p.loadout = UnpackLoadout(h.loadout);
                p.time_since_packet = 0.0f;
                peer_addrs_[static_cast<size_t>(slot_idx)] = PeerEndpoint{
                    from.sin_addr.s_addr, from.sin_port, h.nonce
                };

                w.accepted = 1;
                w.player_slot = p.player_slot;
                w.assigned_car_id = p.player_slot;
                w.total_players = HostTotalPlayers();
            } else {
                w.accepted = 0;
            }
            SendUdp(game_sock_, from.sin_addr.s_addr, from.sin_port, &w, sizeof(w));
        } else if (ptype == kPktInput && n >= static_cast<int>(sizeof(WireInput))) {
            WireInput in{};
            std::memcpy(&in, buf, sizeof(in));
            if (in.player_slot >= 1 && in.player_slot <= kMaxRemotePeers) {
                const size_t idx = static_cast<size_t>(in.player_slot - 1);
                auto& p = peers_[idx];
                if (p.connected &&
                    peer_addrs_[idx].addr_be == from.sin_addr.s_addr &&
                    peer_addrs_[idx].nonce == in.nonce) {
                    p.time_since_packet = 0.0f;
                    if (IsSeqNewer(in.seq, p.last_input_seq) || p.last_input_seq == 0) {
                        p.last_input_seq = in.seq;
                        p.latest_input.throttle = std::clamp(in.throttle, -1.0f, 1.0f);
                        p.latest_input.steer    = std::clamp(in.steer, -1.0f, 1.0f);
                        p.latest_input.pitch    = std::clamp(in.pitch, -1.0f, 1.0f);
                        p.latest_input.yaw      = std::clamp(in.yaw, -1.0f, 1.0f);
                        p.latest_input.roll     = std::clamp(in.roll, -1.0f, 1.0f);
                        p.latest_input.jump     = (in.flags & 0x01u) != 0;
                        p.latest_input.boost    = (in.flags & 0x02u) != 0;
                        p.latest_input.handbrake = (in.flags & 0x04u) != 0;
                        p.latest_input.use_item = (in.flags & 0x08u) != 0;
                        if ((in.flags & 0x10u) != 0) {
                            p.skip_replay_edge = true;
                        }
                        p.loadout = UnpackLoadout(in.loadout);
                    }
                    // Keep lobby-state Welcome heartbeat flowing while waiting in lobby
                    if (!host_cfg.in_match) {
                        WireWelcome w{};
                        std::memcpy(w.magic, kMagic, 4);
                        w.version = kProtoVersion;
                        w.type = kPktWelcome;
                        w.accepted = 1;
                        w.player_slot = p.player_slot;
                        w.assigned_car_id = p.player_slot;
                        w.total_players = HostTotalPlayers();
                        w.in_match = 0;
                        w.mode = static_cast<uint8_t>(host_cfg.mode);
                        w.team_size = host_cfg.team_size;
                        w.arena_theme = static_cast<uint8_t>(host_cfg.arena_theme);
                        w.team_split = static_cast<uint8_t>(host_cfg.team_split);
                        w.difficulty = static_cast<uint8_t>(host_cfg.difficulty);
                        w.nonce = peer_addrs_[idx].nonce;
                        SendUdp(game_sock_, from.sin_addr.s_addr, from.sin_port, &w, sizeof(w));
                    }
                }
            }
        } else if (ptype == kPktBye && n >= static_cast<int>(sizeof(WireBye))) {
            WireBye bye{};
            std::memcpy(&bye, buf, sizeof(bye));
            if (bye.player_slot >= 1 && bye.player_slot <= kMaxRemotePeers) {
                const size_t idx = static_cast<size_t>(bye.player_slot - 1);
                if (peers_[idx].connected && peer_addrs_[idx].nonce == bye.nonce) {
                    peers_[idx] = LanLobbyPeer{};
                    peer_addrs_[idx] = PeerEndpoint{};
                }
            }
        }
    }

    // 3. Expire timed-out peers (5.5s silence)
    for (size_t i = 0; i < kMaxRemotePeers; ++i) {
        if (!peers_[i].connected) continue;
        peers_[i].time_since_packet += dt;
        if (peers_[i].time_since_packet > 5.5f) {
            peers_[i] = LanLobbyPeer{};
            peer_addrs_[i] = PeerEndpoint{};
        }
    }
}

void LanSession::BroadcastSnapshot(const PhysicsSnapshot& snap,
                                   const MatchState& match,
                                   const MatchConfig& cfg,
                                   ArenaTheme arena_theme,
                                   const std::array<uint8_t, cfg::MAX_LOCAL_PLAYERS>& human_car_ids) noexcept {
    if (role_ != LanRole::Host || game_sock_ == -1) return;

    bool any_peer = false;
    for (const auto& p : peers_) {
        if (p.connected) { any_peer = true; break; }
    }
    if (!any_peer) return;

    WireSnapshot ws{};
    std::memcpy(ws.magic, kMagic, 4);
    ws.version = kProtoVersion;
    ws.type = kPktSnapshot;
    ws.seq = ++host_snap_seq_;
    ws.tick = snap.tick;
    ws.mode = static_cast<uint8_t>(cfg.mode);
    ws.team_size = cfg.team_size;
    ws.arena_theme = static_cast<uint8_t>(arena_theme);
    ws.team_split = static_cast<uint8_t>(cfg.local_team_split);
    ws.phase = static_cast<uint8_t>(match.phase);
    ws.is_overtime = match.is_overtime ? 1u : 0u;
    ws.last_scoring_team = match.last_scoring_team;
    ws.last_scorer_car_id = match.last_scorer_car_id;
    ws.last_goal_own = match.last_goal_was_own_goal ? 1u : 0u;
    ws.replay_skip_mask = match.replay_skip_votes_mask;
    ws.replay_skip_needed = match.replay_skip_votes_needed;
    ws.num_cars = std::min<uint8_t>(snap.num_cars, cfg::MAX_CARS);
    ws.blue_score = static_cast<int16_t>(match.blue_score);
    ws.orange_score = static_cast<int16_t>(match.orange_score);
    ws.time_remaining = match.time_remaining;
    ws.phase_timer = match.phase_timer;
    ws.last_goal_speed_kmh = match.last_goal_speed_kmh;
    ws.hs_active = static_cast<uint8_t>((match.heatseeker.active ? 1u : 0u) |
                                        (match.heatseeker.is_seeking ? 2u : 0u));
    ws.hs_target_team = static_cast<uint8_t>(match.heatseeker.target_team);
    ws.total_players = HostTotalPlayers();
    ws.hs_intensity = match.heatseeker.intensity;

    ws.ball_pos[0] = snap.ball.pos.x; ws.ball_pos[1] = snap.ball.pos.y; ws.ball_pos[2] = snap.ball.pos.z;
    ws.ball_vel[0] = snap.ball.vel.x; ws.ball_vel[1] = snap.ball.vel.y; ws.ball_vel[2] = snap.ball.vel.z;
    ws.ball_orient[0] = snap.ball.orient.w; ws.ball_orient[1] = snap.ball.orient.x;
    ws.ball_orient[2] = snap.ball.orient.y; ws.ball_orient[3] = snap.ball.orient.z;
    ws.ball_ang_vel[0] = snap.ball.ang_vel.x; ws.ball_ang_vel[1] = snap.ball.ang_vel.y; ws.ball_ang_vel[2] = snap.ball.ang_vel.z;
    ws.ball_last_team = static_cast<uint8_t>(
        (static_cast<uint8_t>(snap.ball.last_touch_team) & 1u) |
        (snap.ball.is_exploded ? 2u : 0u));
    ws.ball_last_car = snap.ball.last_touch_car_id;
    ws.boost_pad_mask = snap.boost_pad_active_mask;

    for (uint8_t i = 0; i < ws.num_cars; ++i) {
        const CarState& c = snap.cars[i];
        WireCar& wc = ws.cars[i];
        wc.id = c.id;
        wc.team = static_cast<uint8_t>(c.team);
        wc.flags = (c.on_ground ? 0x01u : 0u) |
                   (c.is_supersonic ? 0x02u : 0u) |
                   (c.is_demolished ? 0x04u : 0u) |
                   (c.has_jumped ? 0x08u : 0u) |
                   (c.has_double_jumped ? 0x10u : 0u) |
                   (c.has_flipped ? 0x20u : 0u) |
                   (c.is_boosting ? 0x40u : 0u) |
                   (c.handbrake_val > 0.2f ? 0x80u : 0u);
        wc.boost_u8 = static_cast<uint8_t>(std::clamp(std::round(c.boost * 2.0f), 0.0f, 200.0f));
        wc.pos[0] = c.pos.x; wc.pos[1] = c.pos.y; wc.pos[2] = c.pos.z;
        wc.vel[0] = c.vel.x; wc.vel[1] = c.vel.y; wc.vel[2] = c.vel.z;
        wc.orient[0] = c.orient.w; wc.orient[1] = c.orient.x;
        wc.orient[2] = c.orient.y; wc.orient[3] = c.orient.z;
        wc.ang_vel[0] = c.ang_vel.x; wc.ang_vel[1] = c.ang_vel.y; wc.ang_vel[2] = c.ang_vel.z;
        wc.goals   = static_cast<uint8_t>(std::clamp(c.goals, 0, 255));
        wc.shots   = static_cast<uint8_t>(std::clamp(c.shots, 0, 255));
        wc.saves   = static_cast<uint8_t>(std::clamp(c.saves, 0, 255));
        wc.demos   = static_cast<uint8_t>(std::clamp(c.demos, 0, 255));
        wc.body_id = static_cast<uint8_t>(c.body);
        wc.rumble_item   = static_cast<uint8_t>(match.rumble.slots[i].held_item);
        wc.rumble_active = static_cast<uint8_t>(
            (match.rumble.slots[i].item_active ? 1u : 0u) |
            (static_cast<uint8_t>(match.rumble.slots[i].active_item) << 1));
        PackLoadout(match.car_loadouts[i], wc.loadout);
        std::snprintf(wc.name, sizeof(wc.name), "%s", match.car_names[i].data());
    }

    for (size_t i = 0; i < kMaxRemotePeers; ++i) {
        if (!peers_[i].connected) continue;
        const uint8_t slot = peers_[i].player_slot;
        ws.player_slot = slot;
        ws.assigned_car_id = (slot < cfg::MAX_LOCAL_PLAYERS) ? human_car_ids[slot] : slot;
        SendUdp(game_sock_, peer_addrs_[i].addr_be, peer_addrs_[i].port_be, &ws, sizeof(ws));
    }
}

void LanSession::UpdateClient(float dt, const CarLoadout& local_loadout) noexcept {
    if (role_ != LanRole::Client) return;

    // 1. Poll discovery beacons & expire stale hosts (> 3.0s)
    PollDiscoveryBeacons();
    for (size_t i = 0; i < discovered_count_; ) {
        discovered_[i].age_sec += dt;
        if (discovered_[i].age_sec > 3.0f) {
            for (size_t j = i + 1; j < discovered_count_; ++j) {
                discovered_[j - 1] = discovered_[j];
            }
            --discovered_count_;
        } else {
            ++i;
        }
    }

    if (game_sock_ == -1) return;

    // 2. Retry Hello while connecting
    if (client_connecting_ && !client_connected_) {
        client_hello_timer_ += dt;
        client_timeout_timer_ += dt;
        if (client_hello_timer_ >= 0.25f) {
            client_hello_timer_ = 0.0f;
            WireHello hello{};
            std::memcpy(hello.magic, kMagic, 4);
            hello.version = kProtoVersion;
            hello.type = kPktHello;
            hello.nonce = client_nonce_;
#if defined(__ANDROID__)
            std::snprintf(hello.player_name, sizeof(hello.player_name), "ANDROID");
#elif defined(_WIN32)
            std::snprintf(hello.player_name, sizeof(hello.player_name), "WIN PC");
#else
            std::snprintf(hello.player_name, sizeof(hello.player_name), "LINUX PC");
#endif
            PackLoadout(local_loadout, hello.loadout);
            SendUdp(game_sock_, client_host_addr_be_, client_host_port_be_, &hello, sizeof(hello));
        }
        if (client_timeout_timer_ > 5.0f) {
            client_connecting_ = false;
            SetStatus("HOST DID NOT RESPOND (CHECK WI-FI)");
        }
    }

    // 3. Keepalive input packet in lobby so host doesn't time us out
    if (client_connected_ && !client_host_in_match_) {
        client_input_accum_ += dt;
        if (client_input_accum_ >= 0.25f) {
            client_input_accum_ = 0.0f;
            SendClientInput(CarInput{}, false, local_loadout);
        }
    }

    // 4. Advance interpolation timer
    if (client_has_snapshot_) {
        client_snap_interp_timer_ += dt;
    }

    // 5. Drain incoming UDP packets (Welcome, Snapshot)
    uint8_t buf[1500]{};
    for (int iter = 0; iter < 64; ++iter) {
        sockaddr_in from{};
        SockLenT from_len = sizeof(from);
        const int n = static_cast<int>(recvfrom(ToRawSock(game_sock_),
                                                reinterpret_cast<char*>(buf),
                                                sizeof(buf),
                                                0,
                                                reinterpret_cast<sockaddr*>(&from),
                                                &from_len));
        if (n <= 0) break;
        if (!HasValidMagic(buf, static_cast<size_t>(n))) continue;

        const uint8_t ptype = buf[5];
        if (ptype == kPktWelcome && n >= static_cast<int>(sizeof(WireWelcome))) {
            WireWelcome w{};
            std::memcpy(&w, buf, sizeof(w));
            if (w.nonce != client_nonce_) continue;
            if (w.accepted) {
                client_connecting_ = false;
                client_connected_ = true;
                client_timeout_timer_ = 0.0f;
                client_player_slot_ = w.player_slot;
                client_assigned_car_id_ = w.assigned_car_id;
                client_total_players_ = std::max<uint8_t>(2u, w.total_players);
                client_host_in_match_ = (w.in_match != 0);
                client_match_config_.mode = static_cast<GameMode>(w.mode);
                client_match_config_.team_size = std::clamp<uint8_t>(w.team_size, 1u, 3u);
                client_match_config_.local_team_split =
                    (w.team_split == static_cast<uint8_t>(LocalTeamSplit::Coop))
                        ? LocalTeamSplit::Coop
                        : LocalTeamSplit::Versus;
                client_match_config_.bot_difficulty =
                    static_cast<BotDifficulty>(std::min<uint8_t>(w.difficulty, static_cast<uint8_t>(BotDifficulty::Neural)));
                client_arena_theme_ = static_cast<ArenaTheme>(w.arena_theme % cosmetics::NUM_ARENA_THEMES);

                char msg[96]{};
                std::snprintf(msg, sizeof(msg), "CONNECTED AS P%u (%s) - WAITING FOR HOST",
                              static_cast<unsigned>(client_player_slot_ + 1u),
                              client_match_config_.local_team_split == LocalTeamSplit::Coop ? "CO-OP" : "VERSUS");
                SetStatus(msg);
            } else {
                client_connecting_ = false;
                SetStatus("HOST LOBBY IS FULL (4/4)");
            }
        } else if (ptype == kPktSnapshot && n >= static_cast<int>(sizeof(WireSnapshot))) {
            WireSnapshot ws{};
            std::memcpy(&ws, buf, sizeof(ws));
            if (!IsSeqNewer(ws.seq, client_last_snap_seq_) && client_has_snapshot_) {
                continue;
            }
            client_last_snap_seq_ = ws.seq;
            client_connected_ = true;
            client_connecting_ = false;
            client_host_in_match_ = true;
            client_timeout_timer_ = 0.0f;
            client_player_slot_ = ws.player_slot;
            client_assigned_car_id_ = ws.assigned_car_id;
            client_total_players_ = std::max<uint8_t>(2u, ws.total_players);

            if (client_has_snapshot_) {
                client_prev_snap_ = client_curr_snap_;
                client_snap_interval_ = std::clamp(client_snap_interp_timer_, 1.0f / 120.0f, 0.08f);
                client_ping_ms_ = client_ping_ms_ * 0.85f + (client_snap_interval_ * 1000.0f) * 0.15f;
            }
            client_snap_interp_timer_ = 0.0f;

            // Unpack PhysicsSnapshot
            PhysicsSnapshot ns{};
            ns.tick = ws.tick;
            ns.ball.pos = {ws.ball_pos[0], ws.ball_pos[1], ws.ball_pos[2]};
            ns.ball.vel = {ws.ball_vel[0], ws.ball_vel[1], ws.ball_vel[2]};
            ns.ball.orient = Quat{ws.ball_orient[0], ws.ball_orient[1], ws.ball_orient[2], ws.ball_orient[3]}.Normalized();
            ns.ball.ang_vel = {ws.ball_ang_vel[0], ws.ball_ang_vel[1], ws.ball_ang_vel[2]};
            ns.ball.last_touch_team = static_cast<Team>(ws.ball_last_team & 1u);
            ns.ball.is_exploded = ((ws.ball_last_team & 2u) != 0u);
            ns.ball.last_touch_car_id = ws.ball_last_car;
            ns.boost_pad_active_mask = ws.boost_pad_mask;
            ns.num_cars = std::min<uint8_t>(ws.num_cars, cfg::MAX_CARS);
            ns.heatseeker.active = ((ws.hs_active & 1u) != 0u);
            ns.heatseeker.is_seeking = ((ws.hs_active & 2u) != 0u);
            ns.heatseeker.target_team = static_cast<Team>(ws.hs_target_team & 1u);
            ns.heatseeker.intensity = ws.hs_intensity;

            for (uint8_t i = 0; i < ns.num_cars; ++i) {
                const WireCar& wc = ws.cars[i];
                CarState& c = ns.cars[i];
                c.id = wc.id;
                c.team = static_cast<Team>(wc.team & 1u);
                c.on_ground        = (wc.flags & 0x01u) != 0;
                c.is_supersonic    = (wc.flags & 0x02u) != 0;
                c.is_demolished    = (wc.flags & 0x04u) != 0;
                c.has_jumped       = (wc.flags & 0x08u) != 0;
                c.has_double_jumped = (wc.flags & 0x10u) != 0;
                c.has_flipped      = (wc.flags & 0x20u) != 0;
                c.is_boosting      = (wc.flags & 0x40u) != 0;
                c.handbrake_val    = ((wc.flags & 0x80u) != 0) ? 1.0f : 0.0f;
                c.boost = static_cast<float>(wc.boost_u8) * 0.5f;
                c.pos = {wc.pos[0], wc.pos[1], wc.pos[2]};
                c.vel = {wc.vel[0], wc.vel[1], wc.vel[2]};
                c.orient = Quat{wc.orient[0], wc.orient[1], wc.orient[2], wc.orient[3]}.Normalized();
                c.ang_vel = {wc.ang_vel[0], wc.ang_vel[1], wc.ang_vel[2]};
                c.goals   = wc.goals;
                c.shots   = wc.shots;
                c.saves   = wc.saves;
                c.demos   = wc.demos;
                c.body    = static_cast<CarBodyId>(wc.body_id % cosmetics::NUM_CAR_BODIES);

                client_match_state_.car_loadouts[i] = UnpackLoadout(wc.loadout);
                std::snprintf(client_match_state_.car_names[i].data(),
                              client_match_state_.car_names[i].size(), "%s", wc.name);
                client_match_state_.rumble.slots[i].held_item = static_cast<RumbleItem>(wc.rumble_item);
                client_match_state_.rumble.slots[i].item_active = ((wc.rumble_active & 1u) != 0);
                client_match_state_.rumble.slots[i].active_item =
                    static_cast<RumbleItem>(std::min<uint8_t>(wc.rumble_active >> 1, 10u));
            }

            client_curr_snap_ = ns;
            if (!client_has_snapshot_) {
                client_prev_snap_ = ns;
                client_has_snapshot_ = true;
            }

            // Update boost pad active flags from bitmask
            for (size_t p = 0; p < cfg::NUM_BOOST_PADS; ++p) {
                client_boost_pads_[p].is_active = ((ws.boost_pad_mask >> p) & 1ULL) != 0;
            }

            // Unpack MatchState & MatchConfig
            client_match_config_.mode = static_cast<GameMode>(ws.mode);
            client_match_config_.team_size = std::clamp<uint8_t>(ws.team_size, 1u, 3u);
            client_match_config_.local_team_split =
                (ws.team_split == static_cast<uint8_t>(LocalTeamSplit::Coop))
                    ? LocalTeamSplit::Coop
                    : LocalTeamSplit::Versus;
            client_match_config_.num_local_players = 1;
            client_arena_theme_ = static_cast<ArenaTheme>(ws.arena_theme % cosmetics::NUM_ARENA_THEMES);

            client_match_state_.phase = static_cast<MatchPhase>(ws.phase);
            client_match_state_.mode = client_match_config_.mode;
            client_match_state_.blue_score = ws.blue_score;
            client_match_state_.orange_score = ws.orange_score;
            client_match_state_.time_remaining = ws.time_remaining;
            client_match_state_.phase_timer = ws.phase_timer;
            client_match_state_.is_overtime = (ws.is_overtime != 0);
            client_match_state_.tick_count = ws.tick;
            client_match_state_.last_scoring_team = ws.last_scoring_team;
            client_match_state_.last_scorer_car_id = ws.last_scorer_car_id;
            client_match_state_.last_goal_was_own_goal = (ws.last_goal_own != 0);
            client_match_state_.last_goal_speed_kmh = ws.last_goal_speed_kmh;
            client_match_state_.replay_skip_votes_mask = ws.replay_skip_mask;
            client_match_state_.replay_skip_votes_needed = std::max<uint8_t>(1u, ws.replay_skip_needed);
            client_match_state_.heatseeker = ns.heatseeker;
        }
    }

    // 6. Timeout if host disappeared while connected
    if (client_connected_) {
        client_timeout_timer_ += dt;
        if (client_timeout_timer_ > 5.0f) {
            client_connected_ = false;
            client_host_in_match_ = false;
            client_has_snapshot_ = false;
            SetStatus("LOST CONNECTION TO HOST");
        }
    }
}

void LanSession::SendClientInput(const CarInput& input, bool skip_replay_edge, const CarLoadout& local_loadout) noexcept {
    if (!IsClientConnected() || game_sock_ == -1) return;
    WireInput wi{};
    std::memcpy(wi.magic, kMagic, 4);
    wi.version = kProtoVersion;
    wi.type = kPktInput;
    wi.player_slot = client_player_slot_;
    wi.flags = (input.jump ? 0x01u : 0u) |
               (input.boost ? 0x02u : 0u) |
               (input.handbrake ? 0x04u : 0u) |
               (input.use_item ? 0x08u : 0u) |
               (skip_replay_edge ? 0x10u : 0u);
    wi.seq = ++client_input_seq_;
    wi.nonce = client_nonce_;
    wi.throttle = input.throttle;
    wi.steer = input.steer;
    wi.pitch = input.pitch;
    wi.yaw = input.yaw;
    wi.roll = input.roll;
    PackLoadout(local_loadout, wi.loadout);
    SendUdp(game_sock_, client_host_addr_be_, client_host_port_be_, &wi, sizeof(wi));
}

PhysicsSnapshot LanSession::GetInterpolatedClientSnapshot() const noexcept {
    if (!client_has_snapshot_) {
        return PhysicsSnapshot{};
    }
    const float alpha = std::clamp(client_snap_interp_timer_ / std::max(0.004f, client_snap_interval_), 0.0f, 1.0f);
    PhysicsSnapshot out = client_curr_snap_;
    // Avoid interpolating across teleports (kickoff reset / demo respawn / replay cut)
    auto lerp_v3 = [](const Vec3& a, const Vec3& b, float t) noexcept {
        return a + (b - a) * t;
    };
    const float ball_jump = (client_curr_snap_.ball.pos - client_prev_snap_.ball.pos).Length();
    if (ball_jump < 900.0f) {
        out.ball.pos = lerp_v3(client_prev_snap_.ball.pos, client_curr_snap_.ball.pos, alpha);
        out.ball.vel = lerp_v3(client_prev_snap_.ball.vel, client_curr_snap_.ball.vel, alpha);
        out.ball.orient = Quat::Slerp(client_prev_snap_.ball.orient, client_curr_snap_.ball.orient, alpha);
    }
    const uint8_t n = std::min(client_prev_snap_.num_cars, client_curr_snap_.num_cars);
    for (uint8_t i = 0; i < n; ++i) {
        const CarState& a = client_prev_snap_.cars[i];
        const CarState& b = client_curr_snap_.cars[i];
        if (!a.is_demolished && !b.is_demolished && (b.pos - a.pos).Length() < 700.0f) {
            out.cars[i].pos = lerp_v3(a.pos, b.pos, alpha);
            out.cars[i].vel = lerp_v3(a.vel, b.vel, alpha);
            out.cars[i].orient = Quat::Slerp(a.orient, b.orient, alpha);
        }
    }
    return out;
}

} // namespace rl
