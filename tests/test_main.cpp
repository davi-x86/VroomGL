#include "test_harness.hpp"

#include "core/constants.hpp"
#include "core/interfaces.hpp"
#include "core/types.hpp"
#include "math/mat3.hpp"
#include "math/quat.hpp"
#include "math/vec3.hpp"

#include <cstring>
#include <exception>
#include <iostream>
#include <string>

RL_TEST(M0_MathVec3Basics) {
    constexpr rl::Vec3 a{1.0f, 2.0f, 3.0f};
    constexpr rl::Vec3 b{4.0f, -5.0f, 6.0f};

    RL_ASSERT_NEAR(a.Dot(b), 12.0f, 1e-6f);
    RL_ASSERT((rl::Vec3::UnitX().Cross(rl::Vec3::UnitY()) == rl::Vec3::UnitZ()));
    RL_ASSERT((rl::Vec3::UnitY().Cross(rl::Vec3::UnitZ()) == rl::Vec3::UnitX()));
    RL_ASSERT((rl::Vec3::UnitZ().Cross(rl::Vec3::UnitX()) == rl::Vec3::UnitY()));

    const rl::Vec3 c = rl::Vec3{3.0f, 4.0f, 0.0f}.ClampLength(2.5f);
    RL_ASSERT_NEAR(c.Length(), 2.5f, 1e-5f);
    RL_ASSERT_NEAR(rl::Vec3::Lerp(a, b, 0.5f).x, 2.5f, 1e-6f);
}

RL_TEST(M0_MathMat3AndQuatConventions) {
    const rl::Mat3 id = rl::Mat3::Identity();
    RL_ASSERT((id.Forward() == rl::Vec3{1.0f, 0.0f, 0.0f}));
    RL_ASSERT((id.Left() == rl::Vec3{0.0f, 1.0f, 0.0f}));
    RL_ASSERT((id.Up() == rl::Vec3{0.0f, 0.0f, 1.0f}));
    RL_ASSERT((id.Right() == rl::Vec3{0.0f, -1.0f, 0.0f}));

    constexpr float kHalfPi = 1.57079632679f;

    // +yaw rotates around +Z: yaw = +pi/2 faces +Y (Orange goal)
    const rl::Quat q_yaw = rl::Quat::FromEuler(0.0f, kHalfPi, 0.0f);
    const rl::Vec3 f_yaw = q_yaw.RotateVec(rl::Vec3::UnitX());
    RL_ASSERT_NEAR(f_yaw.x, 0.0f, 1e-5f);
    RL_ASSERT_NEAR(f_yaw.y, 1.0f, 1e-5f);
    RL_ASSERT_NEAR(f_yaw.z, 0.0f, 1e-5f);

    // +pitch noses upward (+Z) around Car Right (-Y)
    const rl::Quat q_pitch = rl::Quat::FromEuler(0.5f, 0.0f, 0.0f);
    const rl::Vec3 f_pitch = q_pitch.RotateVec(rl::Vec3::UnitX());
    RL_ASSERT_NEAR(f_pitch.x, std::cos(0.5f), 1e-5f);
    RL_ASSERT_NEAR(f_pitch.y, 0.0f, 1e-5f);
    RL_ASSERT_NEAR(f_pitch.z, std::sin(0.5f), 1e-5f);

    // +roll tilts right wing (-Y) down (-Z) around Car Forward (+X)
    const rl::Quat q_roll = rl::Quat::FromEuler(0.0f, 0.0f, 0.5f);
    const rl::Vec3 r_roll = q_roll.ToMat3().Right();
    RL_ASSERT_NEAR(r_roll.x, 0.0f, 1e-5f);
    RL_ASSERT_NEAR(r_roll.y, -std::cos(0.5f), 1e-5f);
    RL_ASSERT_NEAR(r_roll.z, -std::sin(0.5f), 1e-5f);

    // Round-trip FromEuler -> ToEuler -> FromEuler
    const float pitch = 0.37f;
    const float yaw = -1.12f;
    const float roll = 0.84f;
    const rl::Quat q_comb = rl::Quat::FromEuler(pitch, yaw, roll);
    const rl::Vec3 euler = q_comb.ToEuler();
    RL_ASSERT_NEAR(euler.x, pitch, 1e-5f);
    RL_ASSERT_NEAR(euler.y, yaw, 1e-5f);
    RL_ASSERT_NEAR(euler.z, roll, 1e-5f);

    const rl::Mat3 m_comb = q_comb.ToMat3();
    const rl::Vec3 sample{1.2f, -3.4f, 0.7f};
    const rl::Vec3 r1 = q_comb.RotateVec(sample);
    const rl::Vec3 r2 = m_comb.Multiply(sample);
    RL_ASSERT_NEAR(r1.x, r2.x, 1e-5f);
    RL_ASSERT_NEAR(r1.y, r2.y, 1e-5f);
    RL_ASSERT_NEAR(r1.z, r2.z, 1e-5f);
}

RL_TEST(M0_CoreConstantsAndTypesContracts) {
    RL_ASSERT_EQ(rl::cfg::TICK_RATE, 120);
    RL_ASSERT_NEAR(rl::cfg::BALL_RADIUS, 92.75f, 1e-5f);
    RL_ASSERT_NEAR(rl::cfg::BALL_MAX_SPEED, 6000.0f, 1e-5f);
    RL_ASSERT_NEAR(rl::cfg::CAR_MAX_GROUND_SPEED, 1410.0f, 1e-5f);
    RL_ASSERT_NEAR(rl::cfg::CAR_MAX_SPEED, 2300.0f, 1e-5f);
    RL_ASSERT_NEAR(rl::cfg::FLIP_WINDOW_SECONDS, 1.25f, 1e-5f);
    RL_ASSERT_EQ(rl::cfg::NUM_BOOST_PADS, 34);
    RL_ASSERT_EQ(rl::cfg::REPLAY_BUFFER_FRAMES, 960);

    rl::UserSettings settings{};
    // Default W/S and A/D shared across ground & air controls are valid
    RL_ASSERT_EQ(settings.bindings.throttle_fwd.scancode, settings.bindings.pitch_down.scancode);
    RL_ASSERT_EQ(settings.bindings.throttle_back.scancode, settings.bindings.pitch_up.scancode);
    RL_ASSERT(settings.bindings.boost.IsBound());
    RL_ASSERT(settings.bindings.jump.IsBound());
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1 && argv[1] && argv[1][0] != '\0') ? argv[1] : nullptr;

    int total = 0;
    int passed = 0;
    int failed = 0;

    for (const rl::test::TestCase* tc = rl::test::RegistryHead(); tc != nullptr; tc = tc->next) {
        if (filter && std::string(tc->name).find(filter) == std::string::npos) {
            continue;
        }
        ++total;
        std::cout << "[ RUN      ] " << tc->name << "\n";
        try {
            tc->fn();
            ++passed;
            std::cout << "[       OK ] " << tc->name << "\n";
        } catch (const rl::test::TestFailure& err) {
            ++failed;
            std::cerr << "  " << err.message << "\n";
            std::cout << "[  FAILED  ] " << tc->name << "\n";
        } catch (const std::exception& ex) {
            ++failed;
            std::cerr << "  Unhandled std::exception: " << ex.what() << "\n";
            std::cout << "[  FAILED  ] " << tc->name << "\n";
        } catch (...) {
            ++failed;
            std::cerr << "  Unhandled unknown exception\n";
            std::cout << "[  FAILED  ] " << tc->name << "\n";
        }
    }

    std::cout << "[==========] " << total << " tests ran: "
              << passed << " passed, " << failed << " failed.\n";

    if (total == 0) {
        std::cerr << "No tests matched.\n";
        return 1;
    }
    return failed == 0 ? 0 : 1;
}
