#include "physics/collision.hpp"

#include "math/geometry.hpp"
#include "physics/ball_physics.hpp"

#include <algorithm>
#include <cmath>

namespace rl {

namespace {

// Exact RocketSim BALL_CAR_EXTRA_IMPULSE_FACTOR_CURVE
inline float EvalBallCarExtraImpulseFactor(float rel_speed) noexcept {
    if (rel_speed <= 500.0f) {
        return 0.65f;
    }
    if (rel_speed <= 2300.0f) {
        const float t = (rel_speed - 500.0f) / 1800.0f;
        return 0.65f + (0.55f - 0.65f) * t;
    }
    if (rel_speed <= 4600.0f) {
        const float t = (rel_speed - 2300.0f) / 2300.0f;
        return 0.55f + (0.30f - 0.55f) * t;
    }
    return 0.30f;
}

// Exact RocketSim BUMP_VEL_AMOUNT_GROUND_CURVE: (0, 5/6) -> (1400, 1100) -> (2200, 1530)
inline float EvalBumpVelGround(float speed_towards) noexcept {
    const float s = std::max(0.0f, speed_towards);
    constexpr float y0 = 5.0f / 6.0f;
    if (s <= 1400.0f) {
        return y0 + (1100.0f - y0) * (s / 1400.0f);
    }
    if (s <= 2200.0f) {
        return 1100.0f + (1530.0f - 1100.0f) * ((s - 1400.0f) / 800.0f);
    }
    return 1530.0f;
}

// Exact RocketSim BUMP_VEL_AMOUNT_AIR_CURVE: (0, 5/6) -> (1400, 1390) -> (2200, 1945)
inline float EvalBumpVelAir(float speed_towards) noexcept {
    const float s = std::max(0.0f, speed_towards);
    constexpr float y0 = 5.0f / 6.0f;
    if (s <= 1400.0f) {
        return y0 + (1390.0f - y0) * (s / 1400.0f);
    }
    if (s <= 2200.0f) {
        return 1390.0f + (1945.0f - 1390.0f) * ((s - 1400.0f) / 800.0f);
    }
    return 1945.0f;
}

// Exact RocketSim BUMP_UPWARD_VEL_AMOUNT_CURVE: (0, 2/6) -> (1400, 278) -> (2200, 417)
inline float EvalBumpUpwardVel(float speed_towards) noexcept {
    const float s = std::max(0.0f, speed_towards);
    constexpr float y0 = 2.0f / 6.0f;
    if (s <= 1400.0f) {
        return y0 + (278.0f - y0) * (s / 1400.0f);
    }
    if (s <= 2200.0f) {
        return 278.0f + (417.0f - 278.0f) * ((s - 1400.0f) / 800.0f);
    }
    return 417.0f;
}

} // namespace

bool ResolveCarArenaCollision(CarState& car, const Arena& arena) noexcept {
    if (car.is_demolished) {
        return false;
    }

    const OBB obb = MakeCarOBB(car);

    // 8 OBB corners + 6 face centers
    Vec3 best_normal{};
    float max_pen = 0.0f;
    Vec3 contact_sum = Vec3::Zero();
    int contact_count = 0;

    for (int sx = -1; sx <= 1; sx += 2) {
        for (int sy = -1; sy <= 1; sy += 2) {
            for (int sz = -1; sz <= 1; sz += 2) {
                const Vec3 local{
                    static_cast<float>(sx) * obb.half_extents.x,
                    static_cast<float>(sy) * obb.half_extents.y,
                    static_cast<float>(sz) * obb.half_extents.z
                };
                const Vec3 pt = obb.center + obb.orient.Multiply(local);
                Vec3 n{};
                float pen = 0.0f;
                if (arena.ClosestSurfacePoint(pt, 0.0f, n, pen)) {
                    contact_sum += pt;
                    ++contact_count;
                    if (pen > max_pen) {
                        max_pen = pen;
                        best_normal = n;
                    }
                }
            }
        }
    }

    for (int axis = 0; axis < 3; ++axis) {
        for (int sign = -1; sign <= 1; sign += 2) {
            Vec3 local = Vec3::Zero();
            local[axis] = static_cast<float>(sign) * obb.half_extents[axis];
            const Vec3 pt = obb.center + obb.orient.Multiply(local);
            Vec3 n{};
            float pen = 0.0f;
            if (arena.ClosestSurfacePoint(pt, 0.0f, n, pen)) {
                contact_sum += pt;
                ++contact_count;
                if (pen > max_pen) {
                    max_pen = pen;
                    best_normal = n;
                }
            }
        }
    }

    if (max_pen <= 0.0f) {
        return false;
    }

    car.has_world_contact = true;
    car.world_contact_normal = best_normal;

    car.pos += best_normal * max_pen;

    const float vn = car.vel.Dot(best_normal);
    if (vn < 0.0f) {
        // RocketSim CARWORLD_COLLISION_RESTITUTION = 0.3 on walls (0 on floor so landings don't rubber-bounce)
        const float e = (best_normal.z > 0.7f) ? 0.0f : ((-vn > 60.0f) ? 0.25f : 0.0f);
        const Vec3 impulse_n = best_normal * (-(1.0f + e) * vn);
        car.vel += impulse_n;

        // RocketSim CARWORLD_COLLISION_FRICTION = 0.3 wall chassis friction
        const Vec3 vt = car.vel - best_normal * car.vel.Dot(best_normal);
        const float vt_len = vt.Length();
        if (vt_len > 1e-3f) {
            const float friction_drop = std::min(vt_len, 0.22f * (-vn));
            car.vel -= (vt / vt_len) * friction_drop;
        }

        // Slight rotational torque from off-center wall impact
        const bool actively_flipping =
            car.is_auto_flipping || (car.has_flipped && car.flip_timer < cfg::FLIP_TORQUE_TIME);
        if (contact_count > 0 && !car.on_ground && !actively_flipping) {
            const Vec3 avg_pt = contact_sum / static_cast<float>(contact_count);
            const Vec3 r = avg_pt - car.pos;
            car.ang_vel += r.Cross(best_normal) * ((-vn) * 0.00018f);
            car.ang_vel = car.ang_vel.ClampLength(5.5f);
        }
    }

    car.vel = car.vel.ClampLength(cfg::CAR_MAX_SPEED);
    return true;
}

bool ResolveCarBallCollision(
    CarState& car,
    BallState& ball,
    StepEvents* events,
    bool record_event,
    Vec3* out_extra_ball_impulse) noexcept {
    if (car.is_demolished || ball.is_exploded || ball.spiked_by_car_id == static_cast<int8_t>(car.id)) {
        return false;
    }

    const float ball_radius = EffectiveBallRadius(ball);
    const OBB obb = MakeCarOBB(car);
    const ContactInfo ci = IntersectOBBSphere(obb, ball.pos, ball_radius);
    if (!ci.hit) {
        return false;
    }

    if (ball.is_frozen) {
        ball.is_frozen = false;
        ball.frozen_timer = 0.0f;
    }

    const float ball_mass = ball.is_beach_ball ? (cfg::BALL_MASS * 0.24f) : cfg::BALL_MASS;
    const float inv_m_ball = 1.0f / ball_mass;
    constexpr float inv_m_car = 1.0f / cfg::CAR_MASS;
    const float inv_m_sum = inv_m_ball + inv_m_car;

    ball.pos += ci.normal * (ci.penetration * (inv_m_ball / inv_m_sum));
    car.pos -= ci.normal * (ci.penetration * (inv_m_car / inv_m_sum));

    const Vec3 r_car = ci.point - car.pos;
    const Vec3 v_car_pt = car.vel + car.ang_vel.Cross(r_car);
    const Vec3 v_rel = ball.vel - v_car_pt;
    const Vec3 v_rel_center = ball.vel - car.vel;
    const float vn = v_rel.Dot(ci.normal);

    float impulse_mag = 0.0f;
    if (vn < 0.0f) {
        // Exact preset local-frame box inertia tensor: I = m * (b^2 + c^2) / 12
        const CarHitboxSpec hb = GetCarHitbox(car.body);
        const float kCarInvIx = 1.0f / (cfg::CAR_MASS * (hb.size.y * hb.size.y + hb.size.z * hb.size.z) / 12.0f);
        const float kCarInvIy = 1.0f / (cfg::CAR_MASS * (hb.size.x * hb.size.x + hb.size.z * hb.size.z) / 12.0f);
        const float kCarInvIz = 1.0f / (cfg::CAR_MASS * (hb.size.x * hb.size.x + hb.size.y * hb.size.y) / 12.0f);

        const bool air_recoil = !car.on_ground;
        float ang_term = 0.0f;
        Vec3 inv_i_rxn_world = Vec3::Zero();
        if (air_recoil) {
            const Vec3 rxn_world = r_car.Cross(ci.normal);
            const Vec3 rxn_local = car.orient.UnrotateVec(rxn_world);
            const Vec3 inv_i_rxn_local{
                rxn_local.x * kCarInvIx,
                rxn_local.y * kCarInvIy,
                rxn_local.z * kCarInvIz
            };
            inv_i_rxn_world = car.orient.RotateVec(inv_i_rxn_local);
            ang_term = inv_i_rxn_world.Cross(r_car).Dot(ci.normal);
        }

        // Exact RocketSim CARBALL_COLLISION_RESTITUTION = 0.0 (Beach Ball stays bouncy at 0.90)
        const float kRestitution = ball.is_beach_ball ? 0.90f : cfg::CAR_BALL_RESTITUTION;
        float j_n = -(1.0f + kRestitution) * vn / (inv_m_sum + ang_term);
        if (car.power_hitter_active) {
            j_n *= 1.6f;
        }
        impulse_mag = j_n;

        ball.vel += ci.normal * (j_n * inv_m_ball);
        car.vel -= ci.normal * (j_n * inv_m_car);

        // Subtle rigid-body angular recoil on aerial/off-center ball impacts (damped during active flips)
        if (air_recoil) {
            const bool active_flip = car.has_flipped && (car.flip_timer < cfg::FLIP_TORQUE_TIME);
            const float recoil_scale = active_flip ? 0.10f : 0.28f;
            const Vec3 delta_omega = (-inv_i_rxn_world * (j_n * recoil_scale)).ClampLength(1.5f);
            car.ang_vel = (car.ang_vel + delta_omega).ClampLength(5.5f);
        }

        // RocketSim directional Car-Ball extra hit impulse (cooldown >= 1 tick; applied post-solver
        // just like RocketSim's _velocityImpulseCache so contact friction never fights the shot!)
        if (record_event && car.ball_hit_extra_cooldown <= 0.0f) {
            constexpr float kMaxDeltaVel = 4600.0f;
            constexpr float kExtraZScale = 0.35f;
            constexpr float kExtraFwdScale = 0.65f;
            const float rel_speed = std::min(v_rel_center.Length(), kMaxDeltaVel);
            if (rel_speed > 20.0f) {
                const Vec3 rel_pos = ball.pos - car.pos;
                Vec3 hit_dir = Vec3{rel_pos.x, rel_pos.y, rel_pos.z * kExtraZScale}.NormalizedSafe(ci.normal);
                const Vec3 car_fwd = car.orient.RotateVec(Vec3::UnitX());
                const Vec3 fwd_adj = car_fwd * (hit_dir.Dot(car_fwd) * (1.0f - kExtraFwdScale));
                hit_dir = (hit_dir - fwd_adj).NormalizedSafe(hit_dir);
                const float mode_scale =
                    ball.is_beach_ball ? 0.45f : (car.power_hitter_active ? 1.35f : 1.0f);
                const float extra_factor = EvalBallCarExtraImpulseFactor(rel_speed) * mode_scale;
                const Vec3 extra_dv = hit_dir * (rel_speed * extra_factor);
                if (out_extra_ball_impulse != nullptr) {
                    *out_extra_ball_impulse += extra_dv;
                } else {
                    ball.vel += extra_dv;
                }
                impulse_mag += extra_dv.Length() * ball_mass;
                // RocketSim requires waiting at least 1 full tick before another extra impulse
                car.ball_hit_extra_cooldown = 2.0f * cfg::DT;
            }
        }

        // Exact RocketSim tangential friction & spin transfer (CARBALL_COLLISION_FRICTION = 2.0)
        const Vec3 r_ball = ci.point - ball.pos;
        const Vec3 v_t = v_rel - ci.normal * vn;
        const Vec3 v_surface = v_t + ball.ang_vel.Cross(r_ball);
        const float v_surf_len = v_surface.Length();
        if (v_surf_len > 1e-4f) {
            const float r_sq = ball_radius * ball_radius;
            const float ball_inertia = 0.4f * ball_mass * r_sq;
            const float eff_mass = 1.0f / (inv_m_ball + inv_m_car + r_sq / ball_inertia);
            const float j_stop = eff_mass * v_surf_len;
            const float fric = ball.is_beach_ball ? 0.55f : cfg::CAR_BALL_FRICTION;
            const float j_max = fric * std::max(j_n, ball_mass * std::fabs(cfg::GRAVITY_Z) * cfg::DT);
            const float j_t_mag = std::min(j_stop, j_max);
            const Vec3 j_t = (-v_surface / v_surf_len) * j_t_mag;
            ball.vel += j_t * inv_m_ball;
            ball.ang_vel += r_ball.Cross(j_t) / ball_inertia;
        }

        const float max_spd = ball.is_beach_ball ? kBeachBallMaxSpeed : cfg::BALL_MAX_SPEED;
        const float max_ang = ball.is_beach_ball ? kBeachBallMaxAngSpeed : cfg::BALL_MAX_ANG_SPEED;
        ball.vel = ball.vel.ClampLength(max_spd);
        ball.ang_vel = ball.ang_vel.ClampLength(max_ang);
        car.vel = car.vel.ClampLength(cfg::CAR_MAX_SPEED);
    }

    ball.last_touch_car_id = car.id;
    ball.last_touch_team = car.team;
    ball.has_been_touched = true;

    if (events != nullptr && record_event && events->num_ball_touches < events->ball_touches.size()) {
        events->ball_touches[events->num_ball_touches++] = StepEvents::BallTouchEvent{
            car.id,
            car.team,
            ci.point,
            ci.normal,
            impulse_mag
        };
    }

    return true;
}

bool ResolveCarCarCollision(
    CarState& a,
    CarState& b,
    BallState& ball,
    StepEvents* events) noexcept {
    if (a.is_demolished || b.is_demolished) {
        return false;
    }

    const OBB obb_a = MakeCarOBB(a);
    const OBB obb_b = MakeCarOBB(b);
    const ContactInfo ci = IntersectOBBOBB(obb_a, obb_b);
    if (!ci.hit) {
        return false;
    }

    // Exact RocketSim car-car bump & demolition evaluation (evaluated symmetrically before modifying vel)
    struct BumpEval {
        bool triggered = false;
        bool is_demo = false;
        Vec3 impulse{};
        float upward = 0.0f;
    };

    auto eval_bumper_hit = [&](const CarState& attacker, const OBB& att_obb,
                               const CarState& victim, const OBB& vic_obb,
                               const Vec3& att_out_normal) noexcept -> BumpEval {
        BumpEval out{};
        if (attacker.last_bumped_car_id == static_cast<int8_t>(victim.id) &&
            attacker.bump_cooldown_timer > 0.0f) {
            return out;
        }

        const Vec3 delta_pos = victim.pos - attacker.pos;
        const float vel_dot_delta = attacker.vel.Dot(delta_pos);
        if (vel_dot_delta <= 0.0f && !attacker.power_hitter_active) {
            return out;
        }

        const float att_spd = attacker.vel.Length();
        if (att_spd < 1e-3f && !attacker.power_hitter_active) {
            return out;
        }

        const Vec3 vel_dir = (att_spd > 1e-3f)
            ? (attacker.vel / att_spd)
            : attacker.orient.RotateVec(Vec3::UnitX());
        const Vec3 dir_to_victim = delta_pos.NormalizedSafe(vel_dir);

        const float speed_towards = attacker.vel.Dot(dir_to_victim);
        const float victim_away_speed = victim.vel.Dot(vel_dir);
        if (speed_towards <= victim_away_speed && !attacker.power_hitter_active) {
            return out;
        }

        // Check contact on attacker's front bumper (local_pt.x > BUMP_MIN_FORWARD_DIST = 64.5 uu,
        // or front-face contact normal aligned within 45 deg of attacker's nose)
        const Vec3 contact_on_att = ClosestPointOnOBB(vic_obb.center, att_obb);
        const Vec3 local_pt = attacker.orient.UnrotateVec(contact_on_att - attacker.pos);
        const Vec3 att_fwd = attacker.orient.RotateVec(Vec3::UnitX());
        const bool hit_with_bumper =
            (local_pt.x > cfg::CAR_BUMP_MIN_FORWARD_DIST) ||
            (att_out_normal.Dot(att_fwd) > 0.707f && delta_pos.Dot(att_fwd) > 0.0f);
        // Require moving within ~45 degrees of nose (cos 45 deg = 0.707) to prevent sideways-slide demos
        const bool forward_aligned = (vel_dir.Dot(att_fwd) > 0.707f);

        if (!attacker.power_hitter_active && (!hit_with_bumper || !forward_aligned)) {
            return out;
        }

        out.triggered = true;
        const bool enemy = (attacker.team != victim.team);
        out.is_demo = enemy && (attacker.power_hitter_active || attacker.is_supersonic);
        if (!out.is_demo) {
            const float eff_spd = std::max(0.0f, speed_towards);
            const float base_scale = victim.on_ground
                ? EvalBumpVelGround(eff_spd)
                : EvalBumpVelAir(eff_spd);
            const float up_scale = EvalBumpUpwardVel(eff_spd);
            const Vec3 hit_up = victim.on_ground
                ? victim.orient.RotateVec(Vec3::UnitZ())
                : Vec3::UnitZ();
            out.impulse = vel_dir * base_scale + hit_up * up_scale;
            out.upward = up_scale;
        }
        return out;
    };

    const BumpEval hit_ab = eval_bumper_hit(a, obb_a, b, obb_b, ci.normal);
    const BumpEval hit_ba = eval_bumper_hit(b, obb_b, a, obb_a, -ci.normal);

    auto apply_demo = [&](CarState& attacker, CarState& victim) {
        victim.is_demolished = true;
        victim.demo_timer = cfg::CAR_DEMO_RESPAWN_TIME;
        victim.bump_cooldown_timer = 0.0f;
        victim.bump_air_timer = 0.0f;
        victim.ball_hit_extra_cooldown = 0.0f;
        victim.last_bumped_car_id = -1;
        victim.vel = Vec3::Zero();
        victim.ang_vel = Vec3::Zero();
        victim.is_supersonic = false;
        victim.supersonic_timer = 0.0f;
        victim.is_boosting = false;
        victim.boosting_timer = 0.0f;
        victim.is_jumping = false;
        victim.external_force = Vec3::Zero();
        if (ball.spiked_by_car_id == static_cast<int8_t>(victim.id)) {
            ball.spiked_by_car_id = -1;
            victim.has_spikes = false;
        }
        ++attacker.demos;
        attacker.last_bumped_car_id = static_cast<int8_t>(victim.id);
        attacker.bump_cooldown_timer = cfg::CAR_BUMP_COOLDOWN_TIME;
        if (events != nullptr && events->num_demos < events->demos.size()) {
            events->demos[events->num_demos++] = StepEvents::DemoEvent{
                attacker.id,
                victim.id,
                victim.pos
            };
        }
    };

    if (hit_ab.is_demo || hit_ba.is_demo) {
        if (hit_ab.is_demo) {
            apply_demo(a, b);
        }
        if (hit_ba.is_demo) {
            apply_demo(b, a);
        }
        // Attacker passes cleanly through a single-sided demo without losing momentum
        return true;
    }

    // Physical OBB separation + low-restitution rigid body response (RocketSim CAR_CAR_RESTITUTION = 0.1)
    a.pos -= ci.normal * (0.5f * ci.penetration);
    b.pos += ci.normal * (0.5f * ci.penetration);

    const float vn = (b.vel - a.vel).Dot(ci.normal);
    if (vn < 0.0f) {
        const float j = -0.5f * (1.0f + cfg::CAR_CAR_RESTITUTION) * vn;
        a.vel -= ci.normal * j;
        b.vel += ci.normal * j;
    }

    // Apply RocketSim directional + upward bump impulse(s) and set 0.25s bump cooldown
    auto apply_bump = [](CarState& attacker, CarState& victim, const BumpEval& ev) noexcept {
        if (!ev.triggered || ev.is_demo) {
            return;
        }
        victim.vel += ev.impulse;
        if (ev.upward > 40.0f) {
            victim.on_ground = false;
            victim.wheels_on_ground = 0;
            // Suppress wheel ground-snap briefly so suspension/sticky forces don't kill the upward bump pop
            victim.bump_air_timer = std::max(victim.bump_air_timer, 0.10f);
        }
        // Mild off-center tumble spin on strong bumps
        const Vec3 lever = (victim.pos - attacker.pos);
        const Vec3 tumble = lever.Cross(ev.impulse) * 1.2e-6f;
        victim.ang_vel = (victim.ang_vel + tumble).ClampLength(5.5f);
        attacker.last_bumped_car_id = static_cast<int8_t>(victim.id);
        attacker.bump_cooldown_timer = cfg::CAR_BUMP_COOLDOWN_TIME;
    };

    apply_bump(a, b, hit_ab);
    apply_bump(b, a, hit_ba);

    a.vel = a.vel.ClampLength(cfg::CAR_MAX_SPEED);
    b.vel = b.vel.ClampLength(cfg::CAR_MAX_SPEED);
    return true;
}

void ResolveWorldCollisions(
    std::array<CarState, cfg::MAX_CARS>& cars,
    uint8_t num_cars,
    BallState& ball,
    const Arena& arena,
    StepEvents& events) noexcept {
    const uint8_t count = std::min<uint8_t>(num_cars, cfg::MAX_CARS);
    std::array<bool, cfg::MAX_CARS> recorded_touch{};
    Vec3 deferred_ball_extra_dv = Vec3::Zero();

    constexpr int kSolverIterations = 4;
    for (int iter = 0; iter < kSolverIterations; ++iter) {
        if (!ball.is_exploded) {
            for (uint8_t i = 0; i < count; ++i) {
                if (ResolveCarBallCollision(cars[i], ball, &events, !recorded_touch[i],
                                            &deferred_ball_extra_dv)) {
                    recorded_touch[i] = true;
                }
            }

            ResolveBallArenaCollision(ball, arena, &events);
        }

        for (uint8_t i = 0; i < count; ++i) {
            for (uint8_t j = static_cast<uint8_t>(i + 1); j < count; ++j) {
                ResolveCarCarCollision(cars[i], cars[j], ball, &events);
            }
        }

        for (uint8_t i = 0; i < count; ++i) {
            ResolveCarArenaCollision(cars[i], arena);
        }
    }

    // Apply deferred RocketSim extra ball-hit impulse after contact solver iterations finish
    if (!ball.is_exploded && deferred_ball_extra_dv.LengthSq() > 0.0f) {
        const float max_spd = ball.is_beach_ball ? kBeachBallMaxSpeed : cfg::BALL_MAX_SPEED;
        ball.vel = (ball.vel + deferred_ball_extra_dv).ClampLength(max_spd);
    }
}

} // namespace rl
