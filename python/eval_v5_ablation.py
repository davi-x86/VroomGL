#!/usr/bin/env python3
"""Phase 0A Zero-GPU V5 Ablation Suite (3x2 Matrix: Mask x Aerial-HB x Temperature).

Tests 6 variants of the existing V5 policy (artifacts/rl_policy_v5_best.bin):
  1. orig_t35     : no mask, aerial hb=1, temp=0.35 (current live baseline)
  2. orig_t00     : no mask, aerial hb=1, temp=0.00
  3. mask_hb1_t35 : masked,  aerial hb=1, temp=0.35
  4. mask_hb1_t00 : masked,  aerial hb=1, temp=0.00
  5. mask_hb0_t35 : masked,  aerial hb=0, temp=0.35
  6. mask_hb0_t00 : masked,  aerial hb=0, temp=0.00

Evaluation protocol (eliminates deterministic repetition & side bias):
  - H2H vs orig_t35: `num_pairs` (default 150 -> 300 games) distinct fair start states
    (50% jittered kickoffs + 50% symmetric open-play states), each played TWICE
    swapping Blue <-> Orange.
  - Scripted League: 100 games (25 Gold, 25 Plat, 25 Diamond, 25 GC) on unique states.
  - Reports Score = (W + 0.5*D)/N, W-D-L, GF-GA, avg_boost, ground_hb%, empty_bst%, avg_spd, air%, FT%.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

_PY_DIR = Path(__file__).resolve().parent
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

from rl_physics_bridge import (  # noqa: E402
    BOT_DIAMOND,
    BOT_GOLD,
    BOT_GRANDCHAMP,
    BOT_PLATINUM,
    MODE_SOCCAR,
    RLBallState,
    RLCarInput,
    RLCarState,
    RLStepEvents,
    RL_ACT_CHANNELS,
    RL_ACT_LOGITS_DIM_V2,
    RL_OBS_DIM_V3,
    load_library,
)


@dataclass(frozen=True)
class VariantSpec:
    name: str
    use_mask: bool
    use_v6_lut: bool  # False -> aerial hb=1, True -> aerial hb=0
    temperature: float


VARIANTS: Tuple[VariantSpec, ...] = (
    VariantSpec("orig_t35", False, False, 0.35),
    VariantSpec("orig_t00", False, False, 0.00),
    VariantSpec("mask_hb1_t35", True, False, 0.35),
    VariantSpec("mask_hb1_t00", True, False, 0.00),
    VariantSpec("mask_hb0_t35", True, True, 0.35),
    VariantSpec("mask_hb0_t00", True, True, 0.00),
)


def _quat_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def generate_start_states(num_pairs: int, seed: int = 20260) -> List[Dict]:
    """Generate `num_pairs` distinct, strictly Blue<->Orange symmetric start states."""
    rng = random.Random(seed)
    states: List[Dict] = []
    n_kickoffs = num_pairs // 2

    for idx in range(num_pairs):
        if idx < n_kickoffs:
            # Jittered kickoff: official kickoff + small symmetric perturbation so temp=0 never repeats
            states.append(
                {
                    "kind": "kickoff",
                    "kickoff_idx": idx % 5,
                    "dx": rng.uniform(-40.0, 40.0),
                    "dy": rng.uniform(-40.0, 40.0),
                    "dyaw": rng.uniform(-0.08, 0.08),
                    "bvx": rng.uniform(-25.0, 25.0),
                    "bvy": 0.0,
                    "seed": rng.randint(1, 0x7FFFFFFF),
                }
            )
        else:
            # Strictly symmetric open-play neutral state (R_z(pi) mirrored cars, ball on y=0 plane)
            bx = rng.uniform(-1800.0, 1800.0)
            bz = rng.uniform(93.0, 620.0)
            bvx = rng.uniform(-700.0, 700.0)
            bvz = rng.uniform(-120.0, 360.0)
            cx = rng.uniform(-2200.0, 2200.0)
            cy = rng.uniform(-3400.0, -700.0)
            yaw_to_ball = math.atan2(0.0 - cy, bx - cx)
            yaw = yaw_to_ball + rng.uniform(-0.85, 0.85)
            spd = rng.uniform(200.0, 1500.0)
            boost = rng.uniform(15.0, 100.0)
            states.append(
                {
                    "kind": "open",
                    "bx": bx,
                    "bz": bz,
                    "bvx": bvx,
                    "bvz": bvz,
                    "cx": cx,
                    "cy": cy,
                    "yaw": yaw,
                    "spd": spd,
                    "boost": boost,
                    "seed": rng.randint(1, 0x7FFFFFFF),
                }
            )
    return states


def _apply_start_state(lib, world, st: Dict) -> None:
    if st["kind"] == "kickoff":
        lib.rl_world_reset_kickoff(world, 1, int(st["kickoff_idx"]))
        c0 = RLCarState()
        c1 = RLCarState()
        lib.rl_world_get_car(world, 0, ctypes.byref(c0))
        lib.rl_world_get_car(world, 1, ctypes.byref(c1))
        # Apply symmetric R_z(pi) perturbation
        dx, dy, dyaw = st["dx"], st["dy"], st["dyaw"]
        c0.pos[0] += dx
        c0.pos[1] += dy
        c1.pos[0] -= dx
        c1.pos[1] -= dy
        yaw0 = math.atan2(2.0 * (c0.orient[3] * c0.orient[2]), 1.0 - 2.0 * (c0.orient[2] ** 2)) + dyaw
        yaw1 = yaw0 + math.pi
        q0 = _quat_from_yaw(yaw0)
        q1 = _quat_from_yaw(yaw1)
        for k in range(4):
            c0.orient[k] = q0[k]
            c1.orient[k] = q1[k]
        lib.rl_world_set_car(world, 0, ctypes.byref(c0))
        lib.rl_world_set_car(world, 1, ctypes.byref(c1))
        if abs(st["bvx"]) > 1e-3:
            b = RLBallState()
            lib.rl_world_get_ball(world, ctypes.byref(b))
            b.vel[0] = st["bvx"]
            lib.rl_world_set_ball(world, ctypes.byref(b))
    else:
        lib.rl_world_reset(world, 1, MODE_SOCCAR)
        b = RLBallState()
        lib.rl_world_get_ball(world, ctypes.byref(b))
        b.pos[0] = st["bx"]
        b.pos[1] = 0.0
        b.pos[2] = st["bz"]
        b.vel[0] = st["bvx"]
        b.vel[1] = 0.0
        b.vel[2] = st["bvz"]
        b.has_been_touched = 0
        lib.rl_world_set_ball(world, ctypes.byref(b))

        c0 = RLCarState()
        c1 = RLCarState()
        lib.rl_world_get_car(world, 0, ctypes.byref(c0))
        lib.rl_world_get_car(world, 1, ctypes.byref(c1))
        cx, cy, yaw, spd, boost = st["cx"], st["cy"], st["yaw"], st["spd"], st["boost"]
        q0 = _quat_from_yaw(yaw)
        q1 = _quat_from_yaw(yaw + math.pi)
        c0.pos[0], c0.pos[1], c0.pos[2] = cx, cy, 17.01
        c0.vel[0], c0.vel[1], c0.vel[2] = math.cos(yaw) * spd, math.sin(yaw) * spd, 0.0
        c0.boost = boost
        c0.on_ground = 1
        c0.wheels_on_ground = 4
        c1.pos[0], c1.pos[1], c1.pos[2] = -cx, -cy, 17.01
        c1.vel[0], c1.vel[1], c1.vel[2] = -math.cos(yaw) * spd, -math.sin(yaw) * spd, 0.0
        c1.boost = boost
        c1.on_ground = 1
        c1.wheels_on_ground = 4
        for k in range(4):
            c0.orient[k] = q0[k]
            c1.orient[k] = q1[k]
        lib.rl_world_set_car(world, 0, ctypes.byref(c0))
        lib.rl_world_set_car(world, 1, ctypes.byref(c1))


def _eval_worker(task: Tuple[str, VariantSpec, VariantSpec, List[Dict], int, int, int]) -> Dict:
    policy_path, cand, opp, states, max_steps, tick_skip, mode_flag = task
    # mode_flag == 0 -> H2H paired (2 games per state); mode_flag > 0 -> scripted difficulty
    lib = load_library()
    nn = lib.rl_nn_load(policy_path.encode("utf-8"))
    if not nn:
        raise RuntimeError(f"Failed to load policy {policy_path}")
    world = lib.rl_world_create(1, MODE_SOCCAR)
    if not world:
        lib.rl_nn_destroy(nn)
        raise RuntimeError("Failed to create RLWorld")

    obs_buf = (ctypes.c_float * RL_OBS_DIM_V3)()
    mask_buf = (ctypes.c_uint8 * RL_ACT_LOGITS_DIM_V2)()
    act_zero = (ctypes.c_float * RL_ACT_CHANNELS)()
    prev_act = [(ctypes.c_float * RL_ACT_CHANNELS)(), (ctypes.c_float * RL_ACT_CHANNELS)()]
    opp_prev_vel = [(ctypes.c_float * 3)(), (ctypes.c_float * 3)()]
    has_opp_vel = [False, False]
    null_float_p = ctypes.POINTER(ctypes.c_float)()
    null_u8_p = ctypes.POINTER(ctypes.c_uint8)()
    car_states = [RLCarState(), RLCarState()]
    ev = RLStepEvents()
    ci = RLCarInput()

    res = {
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "gf": 0,
        "ga": 0,
        "steps": 0,
        "ground_steps": 0,
        "ground_hb": 0,
        "empty_bst": 0,
        "air_steps": 0,
        "boost_sum": 0.0,
        "spd_sum": 0.0,
        "kickoffs": 0,
        "kickoff_ft": 0,
    }

    try:
        for st in states:
            sides = (0, 1) if mode_flag == 0 else (0,)
            for cand_slot in sides:
                _apply_start_state(lib, world, st)
                for s in (0, 1):
                    for k in range(8):
                        prev_act[s][k] = 0.0
                    has_opp_vel[s] = False
                rngs = [
                    ctypes.c_uint32((st["seed"] ^ (cand_slot * 0x9E3779B9) ^ 0x13579BDF) & 0xFFFFFFFF or 1),
                    ctypes.c_uint32((st["seed"] ^ (cand_slot * 0x85EBCA6B) ^ 0x2468ACE1) & 0xFFFFFFFF or 1),
                ]
                is_kickoff = (st["kind"] == "kickoff")
                ft_seen = False
                if is_kickoff:
                    res["kickoffs"] += 1

                goal_winner = -1  # 0=Blue, 1=Orange
                for step_idx in range(max_steps):
                    lib.rl_world_get_car(world, 0, ctypes.byref(car_states[0]))
                    lib.rl_world_get_car(world, 1, ctypes.byref(car_states[1]))

                    for slot in (0, 1):
                        if mode_flag > 0 and slot == 1:
                            # Scripted opponent
                            lib.rl_world_bot_input(world, 1, mode_flag, ctypes.byref(ci))
                            lib.rl_world_set_input(world, 1, ctypes.byref(ci))
                            continue

                        spec = cand if slot == cand_slot else opp
                        other = 1 - slot
                        ov_ptr = opp_prev_vel[slot] if has_opp_vel[slot] else null_float_p
                        lib.rl_world_build_obs88(world, slot, prev_act[slot], ov_ptr, obs_buf)

                        if car_states[other].is_demolished == 0:
                            opp_prev_vel[slot][0] = car_states[other].vel[0]
                            opp_prev_vel[slot][1] = car_states[other].vel[1]
                            opp_prev_vel[slot][2] = car_states[other].vel[2]
                            has_opp_vel[slot] = True
                        else:
                            has_opp_vel[slot] = False

                        if spec.use_mask:
                            pj = 1 if prev_act[slot][5] > 0.5 else 0
                            lib.rl_world_action_mask_90(world, slot, pj, mask_buf)
                            m_ptr = mask_buf
                        else:
                            m_ptr = null_u8_p

                        lib.rl_nn_eval_input_v3_masked(
                            nn,
                            obs_buf,
                            m_ptr,
                            1 if spec.use_v6_lut else 0,
                            float(spec.temperature),
                            ctypes.byref(rngs[slot]),
                            ctypes.byref(ci),
                            prev_act[slot],
                        )
                        lib.rl_world_set_input(world, slot, ctypes.byref(ci))

                        if slot == cand_slot:
                            cs = car_states[slot]
                            res["steps"] += 1
                            res["boost_sum"] += float(cs.boost)
                            spd = math.sqrt(cs.vel[0] ** 2 + cs.vel[1] ** 2 + cs.vel[2] ** 2) * 0.036
                            res["spd_sum"] += spd
                            if cs.on_ground:
                                res["ground_steps"] += 1
                                if ci.handbrake:
                                    res["ground_hb"] += 1
                            else:
                                res["air_steps"] += 1
                            if ci.boost and cs.boost < 1.0:
                                res["empty_bst"] += 1

                    # Step physics `tick_skip` ticks, checking goal/first-touch every tick
                    scored = False
                    for _ in range(tick_skip):
                        lib.rl_world_step(world, 1.0 / 120.0)
                        lib.rl_world_get_events(world, ctypes.byref(ev))
                        if is_kickoff and not ft_seen and ev.num_ball_touches > 0 and step_idx < 105:
                            ft_seen = True
                            if ev.last_touch_car_id == cand_slot:
                                res["kickoff_ft"] += 1
                        if ev.goal_scored:
                            goal_winner = int(ev.scoring_team)
                            scored = True
                            break
                    if scored:
                        break

                if goal_winner == -1:
                    res["draws"] += 1
                elif goal_winner == cand_slot:
                    res["wins"] += 1
                    res["gf"] += 1
                else:
                    res["losses"] += 1
                    res["ga"] += 1
    finally:
        lib.rl_world_destroy(world)
        lib.rl_nn_destroy(nn)

    return res


def _run_parallel(
    policy_path: str,
    cand: VariantSpec,
    opp: VariantSpec,
    states: List[Dict],
    max_steps: int,
    tick_skip: int,
    mode_flag: int,
    workers: int,
) -> Dict:
    chunks = [states[i::workers] for i in range(workers) if states[i::workers]]
    tasks = [(policy_path, cand, opp, ch, max_steps, tick_skip, mode_flag) for ch in chunks]
    agg = {
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "gf": 0,
        "ga": 0,
        "steps": 0,
        "ground_steps": 0,
        "ground_hb": 0,
        "empty_bst": 0,
        "air_steps": 0,
        "boost_sum": 0.0,
        "spd_sum": 0.0,
        "kickoffs": 0,
        "kickoff_ft": 0,
    }
    if workers <= 1:
        parts = [_eval_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_eval_worker, tasks))
    for p in parts:
        for k in agg:
            agg[k] += p[k]
    return agg


def _fmt_score(r: Dict) -> Tuple[float, str]:
    n = max(1, r["wins"] + r["draws"] + r["losses"])
    score = (r["wins"] + 0.5 * r["draws"]) / n
    return score, f"{100*score:5.1f}% ({r['wins']:3d}W-{r['draws']:3d}D-{r['losses']:3d}L)"


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 0A Zero-GPU V5 Ablation (3x2 Matrix)")
    ap.add_argument("--policy", type=str, default="artifacts/rl_policy_v5_best.bin")
    ap.add_argument("--pairs", type=int, default=150, help="H2H start-state pairs (x2 sides = 300 games)")
    ap.add_argument("--league-per-diff", type=int, default=25, help="Games per scripted tier (x4 = 100)")
    ap.add_argument("--max-sec", type=float, default=25.0, help="Max episode duration (seconds)")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    args = ap.parse_args()

    policy_path = str(Path(args.policy).resolve())
    if not Path(policy_path).is_file():
        print(f"Policy not found: {policy_path}", file=sys.stderr)
        return 1

    tick_skip = 4
    max_steps = int(round(args.max_sec * 120.0 / tick_skip))
    h2h_states = generate_start_states(args.pairs, seed=20260)
    league_tiers = (
        ("Gold", BOT_GOLD),
        ("Plat", BOT_PLATINUM),
        ("Dia", BOT_DIAMOND),
        ("GC", BOT_GRANDCHAMP),
    )
    league_states = {
        name: generate_start_states(args.league_per_diff, seed=30000 + i * 101)
        for i, (name, _) in enumerate(league_tiers)
    }

    baseline = VARIANTS[0]  # orig_t35
    print(
        f"[Phase 0A] Policy={Path(policy_path).name} | H2H={args.pairs*2} paired games ({args.pairs} states x2) | "
        f"League={args.league_per_diff*4} games | max={args.max_sec:.0f}s | workers={args.workers}",
        flush=True,
    )
    print("-" * 124, flush=True)
    print(
        f"{'Variant':13s} | {'H2H vs orig_t35':24s} | {'League (100g)':24s} | "
        f"{'Boost':5s} | {'GndHB':6s} | {'EmpBst':6s} | {'Spd':6s} | {'Air%':5s} | {'FT%':5s}",
        flush=True,
    )
    print("-" * 124, flush=True)

    t_all = time.perf_counter()
    results = []
    for var in VARIANTS:
        t0 = time.perf_counter()
        if var.name == baseline.name:
            h2h = _run_parallel(policy_path, var, baseline, h2h_states, max_steps, tick_skip, 0, args.workers)
        else:
            h2h = _run_parallel(policy_path, var, baseline, h2h_states, max_steps, tick_skip, 0, args.workers)

        lg_tot = {
            "wins": 0, "draws": 0, "losses": 0, "gf": 0, "ga": 0,
            "steps": 0, "ground_steps": 0, "ground_hb": 0, "empty_bst": 0,
            "air_steps": 0, "boost_sum": 0.0, "spd_sum": 0.0, "kickoffs": 0, "kickoff_ft": 0,
        }
        for tier_name, diff_id in league_tiers:
            tr = _run_parallel(
                policy_path, var, baseline, league_states[tier_name], max_steps, tick_skip, diff_id, args.workers
            )
            for k in lg_tot:
                lg_tot[k] += tr[k]

        h2h_sc, h2h_str = _fmt_score(h2h)
        lg_sc, lg_str = _fmt_score(lg_tot)
        st = max(1, h2h["steps"])
        gs = max(1, h2h["ground_steps"])
        ko = max(1, h2h["kickoffs"])
        avg_bst = h2h["boost_sum"] / st
        gnd_hb = 100.0 * h2h["ground_hb"] / gs
        emp_bst = 100.0 * h2h["empty_bst"] / st
        avg_spd = h2h["spd_sum"] / st
        air_pct = 100.0 * h2h["air_steps"] / st
        ft_pct = 100.0 * h2h["kickoff_ft"] / ko
        dt = time.perf_counter() - t0

        print(
            f"{var.name:13s} | {h2h_str:24s} | {lg_str:24s} | "
            f"{avg_bst:5.1f} | {gnd_hb:5.1f}% | {emp_bst:5.1f}% | {avg_spd:5.1f} | {air_pct:4.1f}% | {ft_pct:4.1f}%  ({dt:.1f}s)",
            flush=True,
        )
        results.append((var, h2h_sc, lg_sc, h2h, lg_tot))

    print("-" * 124, flush=True)
    best_var, best_h2h, best_lg, _, _ = max(results, key=lambda x: (x[1] + 0.5 * x[2]))
    print(
        f"[Phase 0A DONE in {time.perf_counter() - t_all:.1f}s] "
        f"Recommended V5_baseline: {best_var.name} (H2H={100*best_h2h:.1f}%, League={100*best_lg:.1f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
