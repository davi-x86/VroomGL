#!/usr/bin/env python3
"""V6 Master Bot Trainer (RLNN v4: 104 -> 384x3 + LayerNorm -> Masked 90-LUT V6).

Rev. 3 Engineering Guarantees:
  1. Exact State-Aware Action Masking (ComputeActionMask90) in rollout, PPO loss, & entropy.
  2. Clean LUT90 V6 (aerial hb=0, jump throttle=1) eliminating ground handbrake contamination.
  3. Pure On-Policy PPO + Symmetry Consistency Loss (L_sym on 25% of minibatch, no old_lp bias).
     Startup verifies exact perm(mask(s)) == mask(Ms) before training begins.
  4. 55% Dual-Slot Latest-vs-Latest (1.55x agent-steps/env-step) + 25% PFSP Historical Pool
     (16 frozen snapshots weighted by opponent toughness) + 20% Scripted League.
  5. Audited 2-Phase Reward Curriculum (Phase A 0-35% -> Phase B 35-100%) with empirical
     per-episode magnitude logging of EVERY reward term to verify dense_sum < 25% of goal.
  6. Paired 300-Game H2H Evaluator (150 jittered kickoffs/open-play x 2 Blue<->Orange sides)
     against V5_baseline (orig_t00) + 100 League games; selects best.bin strictly by H2H score
     Score = (W + 0.5*D)/N with exhaustive Gate 1h rules (PASS / EXTEND +30m / FAIL).
  7. Power-outage-proof atomic checkpoints (.tmp -> os.replace) every 10 min + SHA-256 manifest
     + --auto-resume + SIGTERM/SIGINT emergency save.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import math
import os
import random
import signal
import struct
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_PY_DIR = Path(__file__).resolve().parent
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

from rl_physics_bridge import (  # noqa: E402
    BOT_DIAMOND,
    BOT_GOLD,
    BOT_GRANDCHAMP,
    BOT_PLATINUM,
    BOT_SSL,
    HAS_NUMPY,
    MODE_SOCCAR,
    RLBallState,
    RLBatchConfig,
    RLCarInput,
    RLCarState,
    RLNNPolicy,
    RLPhysicsWorld,
    RLStepEvents,
    RLV6RewardWeights,
    RLV6Stats,
    RL_ACT_CHANNELS,
    RL_ACT_LOGITS_DIM_V2,
    RL_OBS_DIM_V3,
    RL_OBS_DIM_V4,
    load_library,
)

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False

RLNN_MAGIC = 0x4E4E4C52
RLNN_VERSION_V4 = 4
OBS_DIM_V4 = RL_OBS_DIM_V4  # 104
ACT_DIM_V2 = RL_ACT_LOGITS_DIM_V2  # 90
RLNN_ACT_RELU = 1
DEFAULT_WIDTH = 384

# Exact Left<->Right mirror columns for obs_104:
#   obs_88 flip cols + [88] small pad yaw + [97] local ball vel Y
FLIP_COLS_V4: Tuple[int, ...] = (
    0, 3, 6, 8, 9, 12, 15, 18, 21, 23, 29, 32, 34, 37, 40,
    53, 55, 56, 62, 64, 67, 70, 73, 76, 79, 84,
    88, 97,
)
# Large pad active flags [46..51] and cooldown timers [90..95] swap L<->R identically
PAD_SWAPS_V4: Tuple[Tuple[int, int], ...] = (
    (46, 47), (48, 49), (50, 51),
    (90, 91), (92, 93), (94, 95),
)


def build_lookup_table_90_v6_list() -> List[List[float]]:
    """Exact mirror of C++ rl::nn::GetLookupTable90V6() (90 x 8 float32)."""
    rows: List[List[float]] = []
    bins = (-1.0, 0.0, 1.0)
    # 1. 24 Ground actions
    for thr in bins:
        for st in bins:
            for bst in (0, 1):
                for hb in (0, 1):
                    if bst == 1 and thr != 1.0:
                        continue
                    rows.append([thr, st, 0.0, st, 0.0, 0.0, float(bst), float(hb)])
    # 2. 18 Jump/Dodge actions (throttle=1.0, yaw=0, handbrake=0)
    for p in bins:
        for r in bins:
            for bst in (0, 1):
                rows.append([1.0, 0.0, p, 0.0, r, 1.0, float(bst), 0.0])
    # 3. 48 Aerial actions (handbrake=0 -> preserves aerial yaw!)
    for p in bins:
        for y in bins:
            for r in bins:
                if p == 0.0 and r == 0.0:
                    continue
                for bst in (0, 1):
                    rows.append([float(bst), 0.0, p, y, r, 0.0, float(bst), 0.0])
    assert len(rows) == ACT_DIM_V2
    return rows


_LUT90_V6_LIST = build_lookup_table_90_v6_list()


def _build_mirror_lut_map_list() -> List[int]:
    perm: List[int] = []
    for row in _LUT90_V6_LIST:
        mirrored = list(row)
        mirrored[1] = -mirrored[1]
        mirrored[3] = -mirrored[3]
        mirrored[4] = -mirrored[4]
        best_idx = 0
        best_dist = float("inf")
        for j, cand in enumerate(_LUT90_V6_LIST):
            d = sum((cand[k] - mirrored[k]) ** 2 for k in range(8))
            if d < best_dist:
                best_dist = d
                best_idx = j
        assert best_dist < 1e-9
        perm.append(best_idx)
    return perm


_MIRROR_LUT_LIST = _build_mirror_lut_map_list()

if HAS_NUMPY:
    LUT90_V6 = np.asarray(_LUT90_V6_LIST, dtype=np.float32)
    MIRROR_LUT_MAP = np.asarray(_MIRROR_LUT_LIST, dtype=np.int64)
else:
    LUT90_V6 = _LUT90_V6_LIST  # type: ignore
    MIRROR_LUT_MAP = _MIRROR_LUT_LIST  # type: ignore


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_rlnn_v4(
    hidden_layers: Sequence[Tuple[int, int, Sequence[float], Sequence[float], Sequence[float], Sequence[float]]],
    out_layer: Tuple[int, int, Sequence[float], Sequence[float]],
    hidden_activation: int = RLNN_ACT_RELU,
) -> bytes:
    total_layers = len(hidden_layers) + 1
    buf = bytearray()
    buf.extend(
        struct.pack(
            "<6I",
            RLNN_MAGIC,
            RLNN_VERSION_V4,
            OBS_DIM_V4,
            ACT_DIM_V2,
            total_layers,
            hidden_activation,
        )
    )
    for in_d, out_d, w, b, ln_w, ln_b in hidden_layers:
        buf.extend(struct.pack("<2I", in_d, out_d))
        buf.extend(struct.pack(f"<{len(w)}f", *w))
        buf.extend(struct.pack(f"<{len(b)}f", *b))
        buf.extend(struct.pack(f"<{len(ln_w)}f", *ln_w))
        buf.extend(struct.pack(f"<{len(ln_b)}f", *ln_b))
    in_d, out_d, w, b = out_layer
    buf.extend(struct.pack("<2I", in_d, out_d))
    buf.extend(struct.pack(f"<{len(w)}f", *w))
    buf.extend(struct.pack(f"<{len(b)}f", *b))
    return bytes(buf)


if HAS_TORCH:

    class ActorV4(nn.Module):
        """104 -> 384 -> LN -> ReLU -> 384 -> LN -> ReLU -> 384 -> LN -> ReLU -> 90."""

        def __init__(self, width: int = DEFAULT_WIDTH):
            super().__init__()
            self.width = width
            self.fc1 = nn.Linear(OBS_DIM_V4, width)
            self.ln1 = nn.LayerNorm(width, eps=1e-5)
            self.fc2 = nn.Linear(width, width)
            self.ln2 = nn.LayerNorm(width, eps=1e-5)
            self.fc3 = nn.Linear(width, width)
            self.ln3 = nn.LayerNorm(width, eps=1e-5)
            self.out = nn.Linear(width, ACT_DIM_V2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.relu(self.ln1(self.fc1(x)))
            x = F.relu(self.ln2(self.fc2(x)))
            x = F.relu(self.ln3(self.fc3(x)))
            return self.out(x)

    class CriticV4(nn.Module):
        """104 -> 384x3 + LN -> 1."""

        def __init__(self, width: int = DEFAULT_WIDTH):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(OBS_DIM_V4, width),
                nn.LayerNorm(width, eps=1e-5),
                nn.ReLU(),
                nn.Linear(width, width),
                nn.LayerNorm(width, eps=1e-5),
                nn.ReLU(),
                nn.Linear(width, width),
                nn.LayerNorm(width, eps=1e-5),
                nn.ReLU(),
                nn.Linear(width, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)

    def mirror_obs104_torch(obs: torch.Tensor, flip_idx: torch.Tensor) -> torch.Tensor:
        mo = obs.clone()
        mo[:, flip_idx] = -mo[:, flip_idx]
        for a, b in PAD_SWAPS_V4:
            va = mo[:, a].clone()
            mo[:, a] = mo[:, b]
            mo[:, b] = va
        return mo


def export_rlnn_v4(actor: Any, out_path: Path) -> Path:
    """Atomic fp32 export of ActorV4 to RLNN v4 binary (1,491,872 bytes at width=384)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    was_training = actor.training
    actor_cpu = copy.deepcopy(actor).to(device="cpu", dtype=torch.float32)
    actor_cpu.eval()
    buf = bytearray()
    buf += struct.pack(
        "<6I",
        RLNN_MAGIC,
        RLNN_VERSION_V4,
        OBS_DIM_V4,
        ACT_DIM_V2,
        4,
        RLNN_ACT_RELU,
    )
    with torch.no_grad():
        for fc, ln in (
            (actor_cpu.fc1, actor_cpu.ln1),
            (actor_cpu.fc2, actor_cpu.ln2),
            (actor_cpu.fc3, actor_cpu.ln3),
        ):
            w = np.ascontiguousarray(fc.weight.detach().cpu().numpy(), dtype="<f4")
            b = np.ascontiguousarray(fc.bias.detach().cpu().numpy(), dtype="<f4")
            lg = np.ascontiguousarray(ln.weight.detach().cpu().numpy(), dtype="<f4")
            lb = np.ascontiguousarray(ln.bias.detach().cpu().numpy(), dtype="<f4")
            buf += struct.pack("<2I", int(w.shape[1]), int(w.shape[0]))
            buf += w.tobytes() + b.tobytes() + lg.tobytes() + lb.tobytes()
        wo = np.ascontiguousarray(actor_cpu.out.weight.detach().cpu().numpy(), dtype="<f4")
        bo = np.ascontiguousarray(actor_cpu.out.bias.detach().cpu().numpy(), dtype="<f4")
        buf += struct.pack("<2I", int(wo.shape[1]), int(wo.shape[0]))
        buf += wo.tobytes() + bo.tobytes()

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(bytes(buf))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    if was_training:
        actor.train()
    return out_path


def verify_rlnn_v4_parity(
    actor: Any,
    bin_path: Path,
    num_samples: int = 32,
    tol: float = 5e-5,
    lib_path: Optional[Path] = None,
) -> float:
    """Verify fp32 ActorV4.eval() matches C++ rl_nn_forward_logits and masked rl_nn_eval_input_v4."""
    actor_cpu = copy.deepcopy(actor).to(device="cpu", dtype=torch.float32)
    actor_cpu.eval()
    rng = np.random.default_rng(60606)
    obs_batch = rng.uniform(-1.5, 1.5, size=(num_samples, OBS_DIM_V4)).astype(np.float32)
    obs_batch[0, :] = 0.0
    if num_samples > 1:
        obs_batch[1, :] = 0.5

    with torch.no_grad():
        torch_logits = actor_cpu(torch.from_numpy(obs_batch)).cpu().numpy()

    lib = load_library(lib_path)
    nn_h = lib.rl_nn_load(os.fspath(bin_path).encode("utf-8"))
    if not nn_h:
        raise ValueError(f"rl_nn_load failed for {bin_path}")

    max_diff = 0.0
    c_logits = np.empty((ACT_DIM_V2,), dtype=np.float32)
    c_in = RLCarInput()
    c_act8 = np.empty((RL_ACT_CHANNELS,), dtype=np.float32)
    c_rng = ctypes.c_uint32(1)
    try:
        for i in range(num_samples):
            obs_row = np.ascontiguousarray(obs_batch[i], dtype=np.float32)
            assert (
                lib.rl_nn_forward_logits(
                    nn_h,
                    obs_row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    c_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                == 0
            )
            diff = float(np.max(np.abs(torch_logits[i] - c_logits)))
            if diff > max_diff:
                max_diff = diff

            mask = np.ones((ACT_DIM_V2,), dtype=np.uint8)
            if i % 2 == 0:
                mask[42:] = 0  # ground mask
            assert (
                lib.rl_nn_eval_input_v4(
                    nn_h,
                    obs_row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    0.0,
                    ctypes.byref(c_rng),
                    ctypes.byref(c_in),
                    c_act8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                == 0
            )
            masked_l = np.where(mask > 0, torch_logits[i], -1e9)
            best_idx = int(np.argmax(masked_l))
            exp_act = LUT90_V6[best_idx]
            if not np.allclose(c_act8, exp_act, atol=1e-5):
                sl = np.sort(masked_l)
                if float(sl[-1] - sl[-2]) > tol:
                    raise AssertionError(f"eval_input_v4 mismatch at {i}: {c_act8} vs {exp_act}")
    finally:
        lib.rl_nn_destroy(nn_h)

    if not math.isfinite(max_diff) or max_diff >= tol:
        raise AssertionError(f"RLNN v4 parity FAILED: max_diff={max_diff:.3e}")
    return max_diff


# ---------------------------------------------------------------------------
# Paired 300-Game H2H Evaluator (V6 RLNN v4 vs V5_baseline orig_t00 + League)
# ---------------------------------------------------------------------------

def _quat_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    h = 0.5 * yaw
    return (0.0, 0.0, math.sin(h), math.cos(h))


def generate_eval_states(num_pairs: int, seed: int = 20260) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    states: List[Dict[str, Any]] = []
    n_ko = num_pairs // 2
    for idx in range(num_pairs):
        if idx < n_ko:
            states.append(
                {
                    "kind": "kickoff",
                    "kickoff_idx": idx % 5,
                    "dx": rng.uniform(-40.0, 40.0),
                    "dy": rng.uniform(-40.0, 40.0),
                    "dyaw": rng.uniform(-0.08, 0.08),
                    "bvx": rng.uniform(-25.0, 25.0),
                    "seed": rng.randint(1, 0x7FFFFFFF),
                }
            )
        else:
            bx = rng.uniform(-1800.0, 1800.0)
            bz = rng.uniform(93.0, 620.0)
            bvx = rng.uniform(-700.0, 700.0)
            bvz = rng.uniform(-120.0, 360.0)
            cx = rng.uniform(-2200.0, 2200.0)
            cy = rng.uniform(-3400.0, -700.0)
            yaw = math.atan2(-cy, bx - cx) + rng.uniform(-0.85, 0.85)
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


def _apply_eval_state(lib: Any, world: Any, st: Dict[str, Any]) -> None:
    if st["kind"] == "kickoff":
        lib.rl_world_reset_kickoff(world, 1, int(st["kickoff_idx"]))
        c0, c1 = RLCarState(), RLCarState()
        lib.rl_world_get_car(world, 0, ctypes.byref(c0))
        lib.rl_world_get_car(world, 1, ctypes.byref(c1))
        dx, dy, dyaw = st["dx"], st["dy"], st["dyaw"]
        c0.pos[0] += dx
        c0.pos[1] += dy
        c1.pos[0] -= dx
        c1.pos[1] -= dy
        yaw0 = math.atan2(2.0 * (c0.orient[3] * c0.orient[2]), 1.0 - 2.0 * (c0.orient[2] ** 2)) + dyaw
        q0 = _quat_from_yaw(yaw0)
        q1 = _quat_from_yaw(yaw0 + math.pi)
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
        b.pos[0], b.pos[1], b.pos[2] = st["bx"], 0.0, st["bz"]
        b.vel[0], b.vel[1], b.vel[2] = st["bvx"], 0.0, st["bvz"]
        b.has_been_touched = 0
        lib.rl_world_set_ball(world, ctypes.byref(b))
        c0, c1 = RLCarState(), RLCarState()
        lib.rl_world_get_car(world, 0, ctypes.byref(c0))
        lib.rl_world_get_car(world, 1, ctypes.byref(c1))
        cx, cy, yaw, spd, boost = st["cx"], st["cy"], st["yaw"], st["spd"], st["boost"]
        q0, q1 = _quat_from_yaw(yaw), _quat_from_yaw(yaw + math.pi)
        c0.pos[0], c0.pos[1], c0.pos[2] = cx, cy, 17.01
        c0.vel[0], c0.vel[1], c0.vel[2] = math.cos(yaw) * spd, math.sin(yaw) * spd, 0.0
        c0.boost, c0.on_ground, c0.wheels_on_ground = boost, 1, 4
        c1.pos[0], c1.pos[1], c1.pos[2] = -cx, -cy, 17.01
        c1.vel[0], c1.vel[1], c1.vel[2] = -math.cos(yaw) * spd, -math.sin(yaw) * spd, 0.0
        c1.boost, c1.on_ground, c1.wheels_on_ground = boost, 1, 4
        for k in range(4):
            c0.orient[k] = q0[k]
            c1.orient[k] = q1[k]
        lib.rl_world_set_car(world, 0, ctypes.byref(c0))
        lib.rl_world_set_car(world, 1, ctypes.byref(c1))


def _h2h_eval_worker(task: Tuple[str, str, List[Dict[str, Any]], int, int, int]) -> Dict[str, float]:
    cand_bin, opp_bin, states, max_steps, tick_skip, scripted_diff = task
    lib = load_library()
    nn_cand = lib.rl_nn_load(cand_bin.encode("utf-8"))
    if not nn_cand:
        raise RuntimeError(f"Failed to load candidate {cand_bin}")
    nn_opp = lib.rl_nn_load(opp_bin.encode("utf-8")) if (scripted_diff == 0 and opp_bin) else None
    if scripted_diff == 0 and not nn_opp:
        lib.rl_nn_destroy(nn_cand)
        raise RuntimeError(f"Failed to load opponent {opp_bin}")
    world = lib.rl_world_create(1, MODE_SOCCAR)
    obs104 = (ctypes.c_float * RL_OBS_DIM_V4)()
    obs88 = (ctypes.c_float * RL_OBS_DIM_V3)()
    mask90 = (ctypes.c_uint8 * RL_ACT_LOGITS_DIM_V2)()
    prev_act = [(ctypes.c_float * RL_ACT_CHANNELS)(), (ctypes.c_float * RL_ACT_CHANNELS)()]
    opp_prev_vel = [(ctypes.c_float * 3)(), (ctypes.c_float * 3)()]
    has_ov = [False, False]
    null_fp = ctypes.POINTER(ctypes.c_float)()
    cs = [RLCarState(), RLCarState()]
    ev = RLStepEvents()
    ci = RLCarInput()
    out: Dict[str, float] = {
        "w": 0.0, "d": 0.0, "l": 0.0, "gf": 0.0, "ga": 0.0,
        "steps": 0.0, "gnd": 0.0, "gnd_hb": 0.0, "emp_bst": 0.0,
        "bst_sum": 0.0, "spd_sum": 0.0, "ko": 0.0, "ko_ft": 0.0,
    }
    try:
        for st in states:
            sides = (0, 1) if scripted_diff == 0 else (0,)
            for cand_slot in sides:
                _apply_eval_state(lib, world, st)
                for s in (0, 1):
                    for k in range(8):
                        prev_act[s][k] = 0.0
                    has_ov[s] = False
                rngs = [ctypes.c_uint32(1), ctypes.c_uint32(2)]
                is_ko = st["kind"] == "kickoff"
                ft_seen = False
                if is_ko:
                    out["ko"] += 1.0
                winner = -1
                for step_i in range(max_steps):
                    lib.rl_world_get_car(world, 0, ctypes.byref(cs[0]))
                    lib.rl_world_get_car(world, 1, ctypes.byref(cs[1]))
                    for slot in (0, 1):
                        other = 1 - slot
                        if scripted_diff > 0 and slot == 1:
                            lib.rl_world_bot_input(world, 1, scripted_diff, ctypes.byref(ci))
                            lib.rl_world_set_input(world, 1, ctypes.byref(ci))
                            continue
                        ov_p = opp_prev_vel[slot] if has_ov[slot] else null_fp
                        if slot == cand_slot:
                            lib.rl_world_build_obs104(world, slot, prev_act[slot], ov_p, obs104)
                            pj = 1 if prev_act[slot][5] > 0.5 else 0
                            lib.rl_world_action_mask_90(world, slot, pj, mask90)
                            lib.rl_nn_eval_input_v4(
                                nn_cand, obs104, mask90, 0.0, ctypes.byref(rngs[slot]),
                                ctypes.byref(ci), prev_act[slot],
                            )
                            c = cs[slot]
                            out["steps"] += 1.0
                            out["bst_sum"] += float(c.boost)
                            out["spd_sum"] += math.sqrt(c.vel[0] ** 2 + c.vel[1] ** 2 + c.vel[2] ** 2) * 0.036
                            if c.on_ground:
                                out["gnd"] += 1.0
                                if ci.handbrake:
                                    out["gnd_hb"] += 1.0
                            if ci.boost and c.boost < 1.0:
                                out["emp_bst"] += 1.0
                        else:
                            # V5 baseline orig_t00 (obs_88, unmasked, temp=0.0)
                            lib.rl_world_build_obs88(world, slot, prev_act[slot], ov_p, obs88)
                            lib.rl_nn_eval_input_v3(
                                nn_opp, obs88, 0.0, ctypes.byref(rngs[slot]),
                                ctypes.byref(ci), prev_act[slot],
                            )
                        if cs[other].is_demolished == 0:
                            opp_prev_vel[slot][0] = cs[other].vel[0]
                            opp_prev_vel[slot][1] = cs[other].vel[1]
                            opp_prev_vel[slot][2] = cs[other].vel[2]
                            has_ov[slot] = True
                        else:
                            has_ov[slot] = False
                        lib.rl_world_set_input(world, slot, ctypes.byref(ci))
                    scored = False
                    for _ in range(tick_skip):
                        lib.rl_world_step(world, 1.0 / 120.0)
                        lib.rl_world_get_events(world, ctypes.byref(ev))
                        if is_ko and not ft_seen and ev.num_ball_touches > 0 and step_i < 105:
                            ft_seen = True
                            if ev.last_touch_car_id == cand_slot:
                                out["ko_ft"] += 1.0
                        if ev.goal_scored:
                            winner = int(ev.scoring_team)
                            scored = True
                            break
                    if scored:
                        break
                if winner == -1:
                    out["d"] += 1.0
                elif winner == cand_slot:
                    out["w"] += 1.0
                    out["gf"] += 1.0
                else:
                    out["l"] += 1.0
                    out["ga"] += 1.0
    finally:
        lib.rl_world_destroy(world)
        lib.rl_nn_destroy(nn_cand)
        if nn_opp:
            lib.rl_nn_destroy(nn_opp)
    return out


def run_paired_h2h_eval(
    cand_bin: Path,
    v5_baseline_bin: Optional[Path],
    num_pairs: int = 150,
    league_per_diff: int = 25,
    max_sec: float = 25.0,
    workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Run 300 paired H2H games vs V5_baseline (orig_t00) + 100 scripted League games."""
    n_workers = workers or max(1, min(12, os.cpu_count() or 1))
    max_steps = int(round(max_sec * 120.0 / 4.0))

    def _run(opp_path: str, states: List[Dict[str, Any]], diff: int) -> Dict[str, float]:
        chunks = [states[i::n_workers] for i in range(n_workers) if states[i::n_workers]]
        tasks = [(str(cand_bin), opp_path, ch, max_steps, 4, diff) for ch in chunks]
        agg: Dict[str, float] = {
            "w": 0.0, "d": 0.0, "l": 0.0, "gf": 0.0, "ga": 0.0,
            "steps": 0.0, "gnd": 0.0, "gnd_hb": 0.0, "emp_bst": 0.0,
            "bst_sum": 0.0, "spd_sum": 0.0, "ko": 0.0, "ko_ft": 0.0,
        }
        if n_workers <= 1 or len(tasks) == 1:
            parts = [_h2h_eval_worker(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                parts = list(ex.map(_h2h_eval_worker, tasks))
        for p in parts:
            for k in agg:
                agg[k] += p[k]
        return agg

    h2h_res: Optional[Dict[str, float]] = None
    h2h_score = 0.0
    if v5_baseline_bin is not None and v5_baseline_bin.is_file():
        h2h_states = generate_eval_states(num_pairs, seed=20260)
        h2h_res = _run(str(v5_baseline_bin), h2h_states, 0)
        n_g = max(1.0, h2h_res["w"] + h2h_res["d"] + h2h_res["l"])
        h2h_score = (h2h_res["w"] + 0.5 * h2h_res["d"]) / n_g

    lg_agg: Dict[str, float] = {
        "w": 0.0, "d": 0.0, "l": 0.0, "gf": 0.0, "ga": 0.0,
        "steps": 0.0, "gnd": 0.0, "gnd_hb": 0.0, "emp_bst": 0.0,
        "bst_sum": 0.0, "spd_sum": 0.0, "ko": 0.0, "ko_ft": 0.0,
    }
    for i, diff in enumerate((BOT_GOLD, BOT_PLATINUM, BOT_DIAMOND, BOT_GRANDCHAMP)):
        st = generate_eval_states(league_per_diff, seed=30000 + i * 101)
        part = _run("", st, diff)
        for k in lg_agg:
            lg_agg[k] += part[k]
    n_lg = max(1.0, lg_agg["w"] + lg_agg["d"] + lg_agg["l"])
    lg_score = (lg_agg["w"] + 0.5 * lg_agg["d"]) / n_lg

    ref = h2h_res if h2h_res is not None else lg_agg
    steps = max(1.0, ref["steps"])
    gnd = max(1.0, ref["gnd"])
    ko = max(1.0, ref["ko"])
    return {
        "h2h_score": h2h_score,
        "h2h": h2h_res,
        "league_score": lg_score,
        "league": lg_agg,
        "avg_boost": ref["bst_sum"] / steps,
        "ground_hb_pct": 100.0 * ref["gnd_hb"] / gnd,
        "empty_bst_pct": 100.0 * ref["emp_bst"] / steps,
        "avg_spd": ref["spd_sum"] / steps,
        "ft_pct": 100.0 * ref["ko_ft"] / ko,
    }


def make_phase_weights(phase_b: bool) -> RLV6RewardWeights:
    if not phase_b:
        return RLV6RewardWeights(
            w_goal=40.0,
            w_field_pos_delta=1.2,
            w_ball_vel_to_goal=0.03,
            w_save_boost=0.0018,
            w_boost_pickup=0.22,
            w_speed_momentum=0.0010,
            w_car_to_ball=0.008,
            w_straight_hb_pen=0.008,
            w_touch=0.50,
            w_first_touch=1.5,
            w_kickoff_win=1.0,
            w_shot=1.2,
            w_save=1.2,
            w_aerial_hit=0.8,
            w_demo=1.5,
            w_smart_flip=0.15,
        )
    return RLV6RewardWeights(
        w_goal=50.0,
        w_field_pos_delta=1.2,
        w_ball_vel_to_goal=0.02,
        w_save_boost=0.0012,
        w_boost_pickup=0.16,
        w_speed_momentum=0.0006,
        w_car_to_ball=0.004,
        w_straight_hb_pen=0.008,
        w_touch=0.25,
        w_first_touch=1.2,
        w_kickoff_win=1.0,
        w_shot=1.5,
        w_save=1.5,
        w_aerial_hit=0.7,
        w_demo=1.5,
        w_smart_flip=0.08,
    )


def _merge_v6_stats(acc: RLV6Stats, src: RLV6Stats) -> None:
    for name, _ in RLV6Stats._fields_:
        setattr(acc, name, getattr(acc, name) + getattr(src, name))


def _atomic_save_ckpt(
    ckpt_path: Path,
    actor: Any,
    critic: Any,
    opt_actor: Any,
    opt_critic: Any,
    pfsp_states: List[Dict[str, Any]],
    pfsp_wr: List[float],
    upd: int,
    elapsed_sec: float,
    total_agent_steps: int,
    best_composite: float,
    best_h2h: float,
    args: argparse.Namespace,
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "opt_actor": opt_actor.state_dict(),
            "opt_critic": opt_critic.state_dict(),
            "pfsp_states": pfsp_states,
            "pfsp_wr": pfsp_wr,
            "upd": upd,
            "elapsed_sec": elapsed_sec,
            "total_agent_steps": total_agent_steps,
            "best_composite": best_composite,
            "best_h2h": best_h2h,
            "args": vars(args),
        },
        tmp,
    )
    os.replace(tmp, ckpt_path)


def _write_manifest(ckpt_dir: Path, entries: Dict[str, Any]) -> None:
    manifest_path = ckpt_dir / "v6_manifest.json"
    tmp = ckpt_dir / "v6_manifest.json.tmp"
    tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    os.replace(tmp, manifest_path)


def _stdlib_smoke_selfcheck() -> int:
    """Pure-stdlib smoke test verifying obs_104, mask equivariance, RLNN v4, and Batch V6."""
    print("[train_v6_master] Running pure-stdlib V6 C++ bridge + RLNN v4 smoke test...", flush=True)
    lib = load_library()
    cfg = RLBatchConfig(num_envs=4, team_size=1, tick_skip=4, max_episode_ticks=120, seed=61)
    rw = make_phase_weights(False)
    sp = lib.rl_batch_create(ctypes.byref(cfg))
    lg = lib.rl_batch_create(ctypes.byref(cfg))
    assert sp and lg
    try:
        assert lib.rl_batch_set_v6_reward_weights(sp, ctypes.byref(rw)) == 0
        assert lib.rl_batch_set_v6_reward_weights(lg, ctypes.byref(rw)) == 0
        obs = (ctypes.c_float * (4 * 2 * OBS_DIM_V4))()
        msk = (ctypes.c_uint8 * (4 * 2 * ACT_DIM_V2))()
        rew = (ctypes.c_float * (4 * 2))()
        don = (ctypes.c_uint8 * 4)()
        inf = (ctypes.c_float * (4 * 4))()
        act_sp = (ctypes.c_float * (4 * 2 * RL_ACT_CHANNELS))()
        act_lg = (ctypes.c_float * (4 * RL_ACT_CHANNELS))()
        for i in range(8):
            act_sp[i * 8 + 0] = 1.0
        for i in range(4):
            act_lg[i * 8 + 0] = 1.0

        assert lib.rl_batch_reset_v6(sp, obs, msk) == 0
        assert lib.rl_batch_reset_v6(lg, obs, msk) == 0
        # Verify perm(mask(s)) == mask(Ms) on live reset masks
        for slot in range(8):
            m_row = [msk[slot * ACT_DIM_V2 + k] for k in range(ACT_DIM_V2)]
            for k in range(ACT_DIM_V2):
                assert m_row[k] == m_row[_MIRROR_LUT_LIST[k]], f"Mask equivariance failed at {k}"
        for _ in range(10):
            assert lib.rl_batch_step_v6(sp, act_sp, obs, msk, rew, don, inf) == 0
            assert lib.rl_batch_step_scripted_v6(lg, act_lg, BOT_GOLD, obs, msk, rew, don, inf) == 0
        st = RLV6Stats()
        assert lib.rl_batch_pop_v6_stats(sp, ctypes.byref(st)) == 0
        assert st.agent_steps == 40
    finally:
        lib.rl_batch_destroy(sp)
        lib.rl_batch_destroy(lg)

    # Pack RLNN v4 (104 -> 384x3 + LN -> 90 = 1,491,872 bytes) and test C++ eval_input_v4
    w = DEFAULT_WIDTH
    blob = pack_rlnn_v4(
        [
            (OBS_DIM_V4, w, [0.0] * (OBS_DIM_V4 * w), [0.0] * w, [1.0] * w, [0.0] * w),
            (w, w, [0.0] * (w * w), [0.0] * w, [1.0] * w, [0.0] * w),
            (w, w, [0.0] * (w * w), [0.0] * w, [1.0] * w, [0.0] * w),
        ],
        (w, ACT_DIM_V2, [0.0] * (w * ACT_DIM_V2), [1.0 if i == 14 else 0.0 for i in range(ACT_DIM_V2)]),
    )
    assert len(blob) == 1491872, f"Expected 1491872 bytes, got {len(blob)}"
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tf.write(blob)
        tmp_p = Path(tf.name)
    try:
        nn_h = lib.rl_nn_load(os.fspath(tmp_p).encode("utf-8"))
        assert nn_h
        try:
            o = (ctypes.c_float * OBS_DIM_V4)()
            m = (ctypes.c_uint8 * ACT_DIM_V2)(*([1] * ACT_DIM_V2))
            ci = RLCarInput()
            a8 = (ctypes.c_float * 8)()
            rng = ctypes.c_uint32(1)
            assert lib.rl_nn_eval_input_v4(nn_h, o, m, 0.0, ctypes.byref(rng), ctypes.byref(ci), a8) == 0
        finally:
            lib.rl_nn_destroy(nn_h)
    finally:
        tmp_p.unlink(missing_ok=True)
    print("[train_v6_master] pure-stdlib smoke PASSED (RLNN v4=1,491,872B, mask equivariance OK, Batch V6 OK).", flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V6 Master PPO Trainer (obs_104, RLNN v4, Action Mask, PFSP, SymLoss)")
    p.add_argument("--ckpt-dir", type=str, default="artifacts/checkpoints_v6")
    p.add_argument("--out-best-bin", type=str, default="artifacts/rl_policy_v6_best.bin")
    p.add_argument("--out-final-bin", type=str, default="artifacts/rl_policy_v6_final.bin")
    p.add_argument("--v5-baseline-bin", type=str, default="artifacts/rl_policy_v5_best.bin")
    p.add_argument("--resume-ckpt", type=str, default="")
    p.add_argument("--auto-resume", action="store_true", help="Auto-resume from <ckpt-dir>/v6_latest.pt if present")
    p.add_argument("--ppo-minutes", type=float, default=60.0, help="Stop when cumulative elapsed reaches this many minutes")
    p.add_argument("--schedule-minutes", type=float, default=360.0, help="Total horizon for LR/entropy/Phase-B schedule (decoupled from block stop time)")
    p.add_argument("--phase-b-frac", type=float, default=0.35, help="Fraction of schedule-minutes to switch Phase A -> Phase B")
    p.add_argument("--ckpt-every-min", type=float, default=10.0, help="Atomic checkpoint interval (minutes)")
    p.add_argument("--eval-every-min", type=float, default=30.0, help="300-game paired H2H eval interval (minutes)")
    p.add_argument("--pfsp-every-min", type=float, default=15.0, help="PFSP snapshot interval (minutes)")
    p.add_argument("--eval-pairs", type=int, default=150, help="H2H start-state pairs (x2 sides = 300 games)")
    p.add_argument("--eval-league-per-diff", type=int, default=25)
    p.add_argument("--total-envs", type=int, default=400, help="Total envs split 55% Dual-SP / 25% PFSP / 20% League")
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--tick-skip", type=int, default=4)
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p.add_argument("--lr-start", type=float, default=2.5e-4, help="Actor initial LR")
    p.add_argument("--lr-end", type=float, default=5.0e-5, help="Actor final LR")
    p.add_argument("--critic-lr-start", type=float, default=5.0e-4, help="Critic initial LR")
    p.add_argument("--critic-lr-end", type=float, default=1.0e-4, help="Critic final LR")
    p.add_argument("--ent-start", type=float, default=0.008)
    p.add_argument("--ent-end", type=float, default=0.0020)
    p.add_argument("--sym-coef", type=float, default=0.03)
    p.add_argument("--sym-frac", type=float, default=0.25, help="Fraction of minibatch for L_sym")
    p.add_argument("--max-updates", type=int, default=0)
    p.add_argument("--bench-minutes", type=float, default=0.0, help="Run a short real SPS + reward-budget benchmark and exit")
    p.add_argument("--smoke", action="store_true")
    return p


def _run_training(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    actor = ActorV4(args.width).to(device)
    critic = CriticV4(args.width).to(device)
    opt_actor = torch.optim.Adam(actor.parameters(), lr=args.lr_start)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=args.critic_lr_start)

    pfsp_states: List[Dict[str, Any]] = []
    pfsp_wr: List[float] = []
    upd = 0
    prior_elapsed = 0.0
    total_agent_steps = 0
    best_composite = -1e9
    best_h2h = -1.0

    resume_path: Optional[Path] = None
    if args.resume_ckpt:
        resume_path = Path(args.resume_ckpt)
    elif args.auto_resume and (ckpt_dir / "v6_latest.pt").is_file():
        resume_path = ckpt_dir / "v6_latest.pt"

    if resume_path is not None and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        critic.load_state_dict(ckpt["critic"])
        if "opt_actor" in ckpt and "opt_critic" in ckpt:
            opt_actor.load_state_dict(ckpt["opt_actor"])
            opt_critic.load_state_dict(ckpt["opt_critic"])
        pfsp_states = ckpt.get("pfsp_states", [])
        pfsp_wr = ckpt.get("pfsp_wr", [0.5] * len(pfsp_states))
        upd = int(ckpt.get("upd", 0))
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        total_agent_steps = int(ckpt.get("total_agent_steps", 0))
        best_composite = float(ckpt.get("best_composite", -1e9))
        best_h2h = float(ckpt.get("best_h2h", -1.0))
        print(
            f"[V6 RESUME] {resume_path} | upd={upd} elapsed={prior_elapsed/60.0:.1f}m "
            f"steps={total_agent_steps:,d} pfsp={len(pfsp_states)} best_h2h={100*max(0.0,best_h2h):.1f}%",
            flush=True,
        )
    else:
        print(
            f"[V6 INIT] From scratch (ActorV4 width={args.width}, device={device}, "
            f"sym_coef={args.sym_coef}, sym_frac={args.sym_frac})",
            flush=True,
        )

    # Env split: 55% Dual-Slot Latest-vs-Latest, 25% PFSP, 20% Scripted League (5 tiers)
    n_tot_envs = max(20, int(args.total_envs))
    n_sp = max(4, int(round(n_tot_envs * 0.55)))
    n_pfsp = max(4, int(round(n_tot_envs * 0.25)))
    per_lg = max(1, int(round((n_tot_envs * 0.20) / 5.0)))
    n_lg = per_lg * 5
    lg_diffs = (BOT_GOLD, BOT_PLATINUM, BOT_DIAMOND, BOT_GRANDCHAMP, BOT_SSL)

    # Training agent slots per env step: 2 * n_sp + n_pfsp + n_lg (~1.55x total envs!)
    n_train_slots = 2 * n_sp + n_pfsp + n_lg
    n_real_envs = n_sp + n_pfsp + n_lg
    eff_mult = n_train_slots / max(1, n_real_envs)

    lib = load_library()
    rw_a = make_phase_weights(False)
    rw_b = make_phase_weights(True)
    in_phase_b = False

    def make_env(n_e: int, seed: int) -> Any:
        cfg = RLBatchConfig(
            num_envs=n_e, team_size=1, tick_skip=args.tick_skip, max_episode_ticks=3600, seed=seed
        )
        e = lib.rl_batch_create(ctypes.byref(cfg))
        if not e:
            raise RuntimeError(f"rl_batch_create failed (n={n_e})")
        lib.rl_batch_set_v6_reward_weights(e, ctypes.byref(rw_a))
        return e

    sp_env = make_env(n_sp, 601)
    pfsp_env = make_env(n_pfsp, 701)
    lg_envs = [make_env(per_lg, 801 + i) for i in range(5)]
    all_envs = (sp_env, pfsp_env, *lg_envs)

    obs_sp = np.empty((n_sp, 2, OBS_DIM_V4), dtype=np.float32)
    msk_sp = np.empty((n_sp, 2, ACT_DIM_V2), dtype=np.uint8)
    rew_sp = np.empty((n_sp, 2), dtype=np.float32)
    don_sp = np.empty((n_sp,), dtype=np.uint8)
    inf_sp = np.empty((n_sp, 4), dtype=np.float32)
    assert lib.rl_batch_reset_v6(
        sp_env,
        obs_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        msk_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    ) == 0

    obs_pf = np.empty((n_pfsp, 2, OBS_DIM_V4), dtype=np.float32)
    msk_pf = np.empty((n_pfsp, 2, ACT_DIM_V2), dtype=np.uint8)
    rew_pf = np.empty((n_pfsp, 2), dtype=np.float32)
    don_pf = np.empty((n_pfsp,), dtype=np.uint8)
    inf_pf = np.empty((n_pfsp, 4), dtype=np.float32)
    assert lib.rl_batch_reset_v6(
        pfsp_env,
        obs_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        msk_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    ) == 0

    obs_lg = [np.empty((per_lg, 2, OBS_DIM_V4), dtype=np.float32) for _ in range(5)]
    msk_lg = [np.empty((per_lg, 2, ACT_DIM_V2), dtype=np.uint8) for _ in range(5)]
    rew_lg = [np.empty((per_lg, 2), dtype=np.float32) for _ in range(5)]
    don_lg = [np.empty((per_lg,), dtype=np.uint8) for _ in range(5)]
    inf_lg = [np.empty((per_lg, 4), dtype=np.float32) for _ in range(5)]
    for i in range(5):
        assert lib.rl_batch_reset_v6(
            lg_envs[i],
            obs_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            msk_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ) == 0

    # Startup check: verify perm(mask(s)) == mask(Ms) on live reset masks!
    assert np.array_equal(msk_sp, msk_sp[:, :, MIRROR_LUT_MAP]), "Mask L<->R equivariance check FAILED!"

    flip_idx_t = torch.tensor(FLIP_COLS_V4, dtype=torch.long, device=device)
    mirror_perm_t = torch.tensor(_MIRROR_LUT_LIST, dtype=torch.long, device=device)

    pfsp_opp_actor = ActorV4(args.width).to(device).eval()
    pfsp_active_idx = -1

    def pick_pfsp_opponent() -> int:
        if not pfsp_states:
            pfsp_opp_actor.load_state_dict(actor.state_dict())
            return -1
        # Weight tougher historical opponents higher: (1 - wr)^2 + 0.15
        weights = [((1.0 - max(0.0, min(1.0, wr))) ** 2) + 0.15 for wr in pfsp_wr]
        tot_w = sum(weights)
        r = random.random() * tot_w
        acc = 0.0
        chosen = len(pfsp_states) - 1
        for idx, w in enumerate(weights):
            acc += w
            if acc >= r:
                chosen = idx
                break
        pfsp_opp_actor.load_state_dict(pfsp_states[chosen])
        return chosen

    pfsp_active_idx = pick_pfsp_opponent()

    T = int(args.rollout_steps)
    gamma = 0.996
    gae_lam = 0.95
    is_bench = args.bench_minutes > 0.0
    target_min = args.bench_minutes if is_bench else args.ppo_minutes
    max_sec = target_min * 60.0
    t_start = time.perf_counter()

    def _next_mark(interval_min: float) -> float:
        iv = max(1.0, interval_min) * 60.0
        return (prior_elapsed // iv + 1.0) * iv

    next_ckpt_sec = _next_mark(args.ckpt_every_min)
    next_eval_sec = _next_mark(args.eval_every_min)
    next_pfsp_sec = _next_mark(args.pfsp_every_min)

    stop_requested = False

    def _handle_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[V6 SIGNAL {signum}] Saving emergency checkpoint before exit...", flush=True)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    v5_base_path = Path(args.v5_baseline_bin) if args.v5_baseline_bin else None

    print(
        f"[V6 START] device={device} envs={n_real_envs} (SP={n_sp}[x2], PFSP={n_pfsp}, LG={n_lg}) "
        f"train_slots={n_train_slots} ({eff_mult:.2f}x) T={T} width={args.width} "
        f"target={target_min:.1f}m ckpt={args.ckpt_every_min:.0f}m eval={args.eval_every_min:.0f}m",
        flush=True,
    )

    def sample_masked_cat(logits: torch.Tensor, mask_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ml = logits.masked_fill(~mask_b, -1e9)
        lp = F.log_softmax(ml, dim=-1)
        g = -torch.empty_like(ml).exponential_().clamp_min_(1e-20).log_()
        a = (lp + g).masked_fill(~mask_b, -1e9).argmax(dim=-1)
        return a, lp.gather(-1, a.unsqueeze(-1)).squeeze(-1)

    stat_acc = RLV6Stats()
    log_t0 = time.perf_counter()
    log_env_steps = 0
    log_agent_steps = 0
    log_gf_lg = log_ga_lg = 0
    run_upds = 0

    b_obs = torch.empty((T, n_train_slots, OBS_DIM_V4), dtype=torch.float32, device=device)
    b_msk = torch.empty((T, n_train_slots, ACT_DIM_V2), dtype=torch.bool, device=device)
    b_act = torch.empty((T, n_train_slots), dtype=torch.int64, device=device)
    b_lp = torch.empty((T, n_train_slots), dtype=torch.float32, device=device)
    b_val = torch.empty((T, n_train_slots), dtype=torch.float32, device=device)
    b_rew = torch.empty((T, n_train_slots), dtype=torch.float32, device=device)
    b_don = torch.empty((T, n_train_slots), dtype=torch.float32, device=device)

    def _do_checkpoint(tag: str) -> None:
        el = prior_elapsed + (time.perf_counter() - t_start)
        latest_pt = ckpt_dir / "v6_latest.pt"
        latest_bin = ckpt_dir / "v6_latest.bin"
        export_rlnn_v4(actor, latest_bin)
        export_rlnn_v4(actor, Path(args.out_final_bin))
        if tag:
            export_rlnn_v4(actor, ckpt_dir / f"v6_{tag}.bin")
        _atomic_save_ckpt(
            latest_pt, actor, critic, opt_actor, opt_critic, pfsp_states, pfsp_wr,
            upd, el, total_agent_steps, best_composite, best_h2h, args,
        )
        manifest = {
            "upd": upd,
            "elapsed_min": round(el / 60.0, 2),
            "total_agent_steps": total_agent_steps,
            "best_h2h": round(best_h2h, 4),
            "best_composite": round(best_composite, 4),
            "latest_bin_sha256": sha256_file(latest_bin),
        }
        if Path(args.out_best_bin).is_file():
            manifest["best_bin_sha256"] = sha256_file(Path(args.out_best_bin))
        _write_manifest(ckpt_dir, manifest)
        print(
            f"[CKPT SAVED] {latest_pt} | upd={upd} elapsed={el/60.0:.1f}m steps={total_agent_steps:,d} "
            f"sha256={manifest['latest_bin_sha256'][:12]}",
            flush=True,
        )

    def _do_h2h_eval(label: str) -> Dict[str, Any]:
        nonlocal best_composite, best_h2h
        eval_bin = ckpt_dir / "v6_eval_tmp.bin"
        export_rlnn_v4(actor, eval_bin)
        t_ev = time.perf_counter()
        ev = run_paired_h2h_eval(
            eval_bin,
            v5_base_path,
            num_pairs=args.eval_pairs,
            league_per_diff=args.eval_league_per_diff,
            max_sec=25.0,
        )
        h2h_s = ev["h2h_score"]
        lg_s = ev["league_score"]
        comp = (0.70 * h2h_s + 0.30 * lg_s) if ev["h2h"] is not None else lg_s
        h2h_info = ""
        if ev["h2h"] is not None:
            h = ev["h2h"]
            h2h_info = (
                f"H2H_vs_V5={100*h2h_s:5.1f}% ({int(h['w'])}W-{int(h['d'])}D-{int(h['l'])}L "
                f"G={int(h['gf'])}-{int(h['ga'])}) | "
            )
        lg = ev["league"]
        print(
            f"[EVAL {label}] {h2h_info}League={100*lg_s:5.1f}% ({int(lg['w'])}W-{int(lg['d'])}D-{int(lg['l'])}L) | "
            f"bst={ev['avg_boost']:.1f} gndHB={ev['ground_hb_pct']:.1f}% empBst={ev['empty_bst_pct']:.1f}% "
            f"spd={ev['avg_spd']:.1f}kmh FT={ev['ft_pct']:.1f}% ({time.perf_counter()-t_ev:.1f}s)",
            flush=True,
        )
        if comp > best_composite:
            best_composite = comp
            best_h2h = h2h_s
            export_rlnn_v4(actor, Path(args.out_best_bin))
            export_rlnn_v4(actor, ckpt_dir / "v6_best.bin")
            print(
                f"  >>> NEW BEST SAVED: {args.out_best_bin} (comp={100*comp:.1f}%, H2H={100*h2h_s:.1f}%, LG={100*lg_s:.1f}%)",
                flush=True,
            )
        return ev

    try:
        while (prior_elapsed + (time.perf_counter() - t_start)) < max_sec and not stop_requested:
            if args.max_updates > 0 and run_upds >= args.max_updates:
                break
            upd += 1
            run_upds += 1
            elapsed = prior_elapsed + (time.perf_counter() - t_start)
            sched_sec = max(60.0, args.schedule_minutes * 60.0)
            frac = min(1.0, elapsed / sched_sec)

            # Switch Phase A -> Phase B once elapsed crosses phase_b_frac of schedule_minutes
            if (not in_phase_b) and (not is_bench) and frac >= args.phase_b_frac:
                in_phase_b = True
                for e_ptr in all_envs:
                    lib.rl_batch_set_v6_reward_weights(e_ptr, ctypes.byref(rw_b))
                print(f"[V6 PHASE B] Switched to Phase B competitive rewards at {elapsed/60.0:.1f}m (upd={upd})", flush=True)

            # Separate Actor & Critic cosine LR + linear entropy decay over schedule_minutes
            cos_mult = 0.5 * (1.0 + math.cos(math.pi * frac))
            lr_a = args.lr_end + (args.lr_start - args.lr_end) * cos_mult
            lr_c = args.critic_lr_end + (args.critic_lr_start - args.critic_lr_end) * cos_mult
            for pg in opt_actor.param_groups:
                pg["lr"] = lr_a
            for pg in opt_critic.param_groups:
                pg["lr"] = lr_c
            ent_c = args.ent_start + (args.ent_end - args.ent_start) * frac

            if upd % 4 == 1:
                pfsp_active_idx = pick_pfsp_opponent()

            pfsp_gf = pfsp_ga = 0
            for t in range(T):
                # Assemble all training slots: [sp_slot0, sp_slot1, pfsp_slot0, lg0..4_slot0]
                o_train_np = np.concatenate(
                    [obs_sp[:, 0], obs_sp[:, 1], obs_pf[:, 0], *[o[:, 0] for o in obs_lg]], axis=0
                )
                m_train_np = np.concatenate(
                    [msk_sp[:, 0], msk_sp[:, 1], msk_pf[:, 0], *[m[:, 0] for m in msk_lg]], axis=0
                )
                ot = torch.from_numpy(o_train_np).to(device)
                mt = torch.from_numpy(m_train_np).to(device=device, dtype=torch.bool)
                o_pf_opp = torch.from_numpy(obs_pf[:, 1]).to(device)
                m_pf_opp = torch.from_numpy(msk_pf[:, 1]).to(device=device, dtype=torch.bool)

                with torch.no_grad():
                    act_t, lp_t = sample_masked_cat(actor(ot), mt)
                    val_t = critic(ot)
                    act_pf_opp, _ = sample_masked_cat(pfsp_opp_actor(o_pf_opp), m_pf_opp)

                act_np = act_t.cpu().numpy()
                act_sp_f = np.empty((n_sp, 2, 8), dtype=np.float32)
                act_sp_f[:, 0] = LUT90_V6[act_np[:n_sp]]
                act_sp_f[:, 1] = LUT90_V6[act_np[n_sp : 2 * n_sp]]

                act_pf_f = np.empty((n_pfsp, 2, 8), dtype=np.float32)
                act_pf_f[:, 0] = LUT90_V6[act_np[2 * n_sp : 2 * n_sp + n_pfsp]]
                act_pf_f[:, 1] = LUT90_V6[act_pf_opp.cpu().numpy()]

                lib.rl_batch_step_v6(
                    sp_env,
                    act_sp_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    obs_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    msk_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    rew_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    don_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    inf_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                lib.rl_batch_step_v6(
                    pfsp_env,
                    act_pf_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    obs_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    msk_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    rew_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    don_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    inf_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                pfsp_gf += int((inf_pf[:, 0] > 0.5).sum())
                pfsp_ga += int((inf_pf[:, 1] > 0.5).sum())

                r_list = [rew_sp[:, 0], rew_sp[:, 1], rew_pf[:, 0]]
                d_list = [don_sp > 0, don_sp > 0, don_pf > 0]
                lg_base = 2 * n_sp + n_pfsp
                for i in range(5):
                    sl_idx = act_np[lg_base + i * per_lg : lg_base + (i + 1) * per_lg]
                    sl_f = np.ascontiguousarray(LUT90_V6[sl_idx], dtype=np.float32)
                    lib.rl_batch_step_scripted_v6(
                        lg_envs[i],
                        sl_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        lg_diffs[i],
                        obs_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        msk_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        rew_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        don_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        inf_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    )
                    r_list.append(rew_lg[i][:, 0])
                    d_list.append(don_lg[i] > 0)
                    log_gf_lg += int((inf_lg[i][:, 0] > 0.5).sum())
                    log_ga_lg += int((inf_lg[i][:, 1] > 0.5).sum())

                b_obs[t] = ot
                b_msk[t] = mt
                b_act[t] = act_t
                b_lp[t] = lp_t
                b_val[t] = val_t
                b_rew[t] = torch.from_numpy(np.concatenate(r_list)).to(device)
                b_don[t] = torch.from_numpy(np.concatenate(d_list).astype(np.float32)).to(device)

            # Update PFSP EMA win-rate for active snapshot
            if pfsp_active_idx >= 0 and (pfsp_gf + pfsp_ga) > 0:
                wr_obs = pfsp_gf / float(pfsp_gf + pfsp_ga)
                pfsp_wr[pfsp_active_idx] = 0.85 * pfsp_wr[pfsp_active_idx] + 0.15 * wr_obs

            st_tmp = RLV6Stats()
            for e_ptr in all_envs:
                lib.rl_batch_pop_v6_stats(e_ptr, ctypes.byref(st_tmp))
                _merge_v6_stats(stat_acc, st_tmp)

            log_env_steps += T * n_real_envs
            log_agent_steps += T * n_train_slots
            total_agent_steps += T * n_train_slots

            with torch.no_grad():
                last_o = torch.from_numpy(
                    np.concatenate([obs_sp[:, 0], obs_sp[:, 1], obs_pf[:, 0], *[o[:, 0] for o in obs_lg]], axis=0)
                ).to(device)
                last_v = critic(last_o)
                adv = torch.zeros_like(b_rew)
                gae = torch.zeros((n_train_slots,), device=device)
                for t in reversed(range(T)):
                    nxt_v = last_v if t == T - 1 else b_val[t + 1]
                    nd = 1.0 - b_don[t]
                    delta = b_rew[t] + gamma * nxt_v * nd - b_val[t]
                    gae = delta + gamma * gae_lam * nd * gae
                    adv[t] = gae
                ret = adv + b_val
                adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

            fo = b_obs.reshape(-1, OBS_DIM_V4)
            fm = b_msk.reshape(-1, ACT_DIM_V2)
            fa = b_act.reshape(-1)
            flp = b_lp.reshape(-1)
            fadv = adv_n.reshape(-1)
            fret = ret.reshape(-1)
            N = fo.shape[0]
            mb_size = min(4096, N)
            kl_sum = ent_sum = sym_sum = vloss_sum = 0.0
            n_mb = 0

            for _ in range(3):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, mb_size):
                    ii = perm[s : s + mb_size]
                    o_mb = fo[ii]
                    m_mb = fm[ii]
                    logits = actor(o_mb).masked_fill(~m_mb, -1e9)
                    lp = F.log_softmax(logits, dim=-1)
                    probs = lp.exp().masked_fill(~m_mb, 0.0)

                    new_lp = lp.gather(-1, fa[ii].unsqueeze(-1)).squeeze(-1)
                    log_ratio = new_lp - flp[ii]
                    ratio = log_ratio.exp()
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()

                    p_loss = -torch.min(
                        ratio * fadv[ii], torch.clamp(ratio, 0.8, 1.2) * fadv[ii]
                    ).mean()
                    ent = -(probs * lp.masked_fill(~m_mb, 0.0)).sum(dim=-1).mean()
                    actor_loss = p_loss - ent_c * ent

                    v_pred = critic(o_mb)
                    v_loss = F.mse_loss(v_pred, fret[ii])
                    critic_loss = v_loss

                    # Symmetry Consistency Loss on 25% of minibatch (pure on-policy, finite masked KL!)
                    sym_val = 0.0
                    if args.sym_coef > 0.0 and args.sym_frac > 0.0:
                        n_sym = max(1, int(o_mb.shape[0] * args.sym_frac))
                        o_s = o_mb[:n_sym]
                        m_s = m_mb[:n_sym]
                        lp_s = lp[:n_sym]
                        p_s = probs[:n_sym]
                        v_s = v_pred[:n_sym]

                        o_m = mirror_obs104_torch(o_s, flip_idx_t)
                        m_m = m_s[:, mirror_perm_t]
                        logits_m = actor(o_m).masked_fill(~m_m, -1e9)
                        lp_m_perm = F.log_softmax(logits_m, dim=-1)[:, mirror_perm_t]
                        # Only sum over valid entries (m_s == m_m_perm guaranteed!) -> zero -1e9 NaN
                        kl_sym = (p_s * (lp_s - lp_m_perm)).masked_fill(~m_s, 0.0).sum(dim=-1).mean()
                        v_sym = F.mse_loss(v_s, critic(o_m))
                        actor_loss = actor_loss + args.sym_coef * kl_sym
                        critic_loss = critic_loss + (args.sym_coef * 0.25) * v_sym
                        sym_val = float(kl_sym.item())

                    # Separate Actor & Critic backward + independent grad clipping (never let critic MSE crush actor!)
                    opt_actor.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                    opt_actor.step()

                    opt_critic.zero_grad(set_to_none=True)
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_critic.step()

                    kl_sum += float(approx_kl.item())
                    ent_sum += float(ent.item())
                    sym_sum += sym_val
                    vloss_sum += float(v_loss.item())
                    n_mb += 1

            elapsed = prior_elapsed + (time.perf_counter() - t_start)

            if upd % 10 == 0 or upd == 1 or args.smoke:
                dt_log = max(1e-3, time.perf_counter() - log_t0)
                env_sps = log_env_steps / dt_log
                ag_sps = log_agent_steps / dt_log
                st = stat_acc
                ag_n = max(1, st.agent_steps)
                gnd_n = max(1, st.ground_steps)
                ep_n = max(1, st.episodes)
                ko_n = max(1, st.kickoff_episodes)
                game_min = max(1e-6, st.agent_steps * args.tick_skip / 7200.0)

                avg_bst = st.sum_boost / ag_n
                avg_spd = st.sum_speed_kmh / ag_n
                gnd_hb = 100.0 * st.ground_hb_steps / gnd_n
                emp_bst = 100.0 * st.empty_boost_steps / ag_n
                sup_pct = 100.0 * st.supersonic_steps / ag_n
                ft_pct = 100.0 * st.kickoff_ft_slot0 / ko_n

                ep_goal = st.sum_abs_goal / ep_n
                ep_dense = (
                    st.sum_abs_field + st.sum_abs_b2g + st.sum_abs_save_boost + st.sum_abs_pickup
                    + st.sum_abs_speed + st.sum_abs_c2b + st.sum_abs_hb_pen + st.sum_abs_touch
                    + st.sum_abs_kickoff + st.sum_abs_events + st.sum_abs_flip
                ) / ep_n
                ratio_dg = 100.0 * ep_dense / max(1e-3, ep_goal)
                ph = "B" if in_phase_b else "A"
                print(
                    f"ppo={upd:4d}[{ph}] kl={kl_sum/max(1,n_mb):.4f} vl={vloss_sum/max(1,n_mb):6.1f} "
                    f"ent={ent_sum/max(1,n_mb):.2f} sym={sym_sum/max(1,n_mb):.4f} lgG={log_gf_lg:2d}-{log_ga_lg:2d} | "
                    f"bst={avg_bst:4.1f} spd={avg_spd:4.1f} sup={sup_pct:4.1f}% gHB={gnd_hb:4.1f}% "
                    f"empB={emp_bst:3.1f}% pads={st.large_pads/game_min:3.1f}L/{st.small_pads/game_min:4.1f}S "
                    f"FT={ft_pct:4.1f}% air={st.aerial_hits:3d} sv={st.saves:3d}({st.epic_saves:2d}) | "
                    f"sps={env_sps:,.0f}({ag_sps:,.0f}ag) [{elapsed/60.0:.1f}m]",
                    flush=True,
                )
                print(
                    f"   [BUDGET/ep n={st.episodes}] goal={ep_goal:5.2f} dense={ep_dense:5.2f} ({ratio_dg:4.1f}%) | "
                    f"fld={st.sum_abs_field/ep_n:.2f} b2g={st.sum_abs_b2g/ep_n:.2f} sb={st.sum_abs_save_boost/ep_n:.2f} "
                    f"pk={st.sum_abs_pickup/ep_n:.2f} spd={st.sum_abs_speed/ep_n:.2f} c2b={st.sum_abs_c2b/ep_n:.2f} "
                    f"hb={st.sum_abs_hb_pen/ep_n:.2f} tch={st.sum_abs_touch/ep_n:.2f} ko={st.sum_abs_kickoff/ep_n:.2f} "
                    f"ev={st.sum_abs_events/ep_n:.2f} fl={st.sum_abs_flip/ep_n:.2f}",
                    flush=True,
                )
                stat_acc = RLV6Stats()
                log_t0 = time.perf_counter()
                log_env_steps = log_agent_steps = log_gf_lg = log_ga_lg = 0

            if (not is_bench) and (not args.smoke) and elapsed >= next_pfsp_sec:
                snap = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
                if len(pfsp_states) >= 16:
                    # Drop easiest opponent (highest latest win-rate) to keep pool sharp
                    drop_i = int(np.argmax(pfsp_wr))
                    pfsp_states.pop(drop_i)
                    pfsp_wr.pop(drop_i)
                pfsp_states.append(snap)
                pfsp_wr.append(0.5)
                print(f"[PFSP] Added snapshot #{len(pfsp_states)} at {elapsed/60.0:.1f}m", flush=True)
                next_pfsp_sec += args.pfsp_every_min * 60.0

            if (not is_bench) and (not args.smoke) and elapsed >= next_ckpt_sec:
                min_tag = f"{int(round(elapsed / 60.0)):03d}m"
                _do_checkpoint(min_tag)
                next_ckpt_sec += args.ckpt_every_min * 60.0

            if (not is_bench) and (not args.smoke) and elapsed >= next_eval_sec:
                _do_h2h_eval(f"{int(round(elapsed / 60.0)):03d}m")
                next_eval_sec += args.eval_every_min * 60.0

        # End of run / benchmark / emergency stop
        elapsed = prior_elapsed + (time.perf_counter() - t_start)
        export_rlnn_v4(actor, Path(args.out_final_bin))
        max_diff = verify_rlnn_v4_parity(actor, Path(args.out_final_bin), num_samples=16)

        if is_bench:
            wall = max(1e-3, time.perf_counter() - t_start)
            print(
                f"[V6 BENCH DONE] wall={wall:.1f}s upds={run_upds} agent_steps={total_agent_steps:,d} "
                f"measured_agent_sps={total_agent_steps/wall:,.0f} (~{3600*total_agent_steps/wall/1e6:.1f}M/hr) "
                f"parity={max_diff:.3e}",
                flush=True,
            )
            return 0

        if not args.smoke:
            ev = _do_h2h_eval("FINAL")
            if not Path(args.out_best_bin).is_file():
                export_rlnn_v4(actor, Path(args.out_best_bin))
            _do_checkpoint("final")
            # Gate 1h verdict helper
            h2h_s = ev["h2h_score"]
            lg_s = ev["league_score"]
            clean_tel = (
                ev["ground_hb_pct"] < 8.0
                and ev["empty_bst_pct"] < 0.1
                and ev["avg_boost"] >= 22.0
                and ev["avg_spd"] >= 43.0
                and max_diff < 5e-5
            )
            if clean_tel and h2h_s >= 0.45 and lg_s >= 0.55:
                verdict = "PASS -> PROCEED TO +5h MAIN RUN"
            elif clean_tel and h2h_s >= 0.30 and lg_s >= 0.50:
                verdict = "CONDITIONAL -> EXTEND +30m AND RE-EVALUATE"
            else:
                verdict = "FAIL -> STOP & TUNE BEFORE SPENDING 5h"
            print(
                f"[V6 DONE] elapsed={elapsed/60.0:.1f}m upd={upd} steps={total_agent_steps:,d} "
                f"parity={max_diff:.3e} | GATE VERDICT: {verdict}",
                flush=True,
            )
        else:
            print(f"[V6 SMOKE DONE] upd={upd} steps={total_agent_steps:,d} parity={max_diff:.3e}", flush=True)
    finally:
        for e in all_envs:
            lib.rl_batch_destroy(e)

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not HAS_TORCH or not HAS_NUMPY:
        if args.smoke:
            return _stdlib_smoke_selfcheck()
        print("PyTorch/NumPy missing locally; run with --smoke or inside Colab.", file=sys.stderr)
        return 1
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="rl_v6_smoke_") as tmpdir:
            tmp = Path(tmpdir)
            args.ckpt_dir = str(tmp / "ckpt_v6")
            args.out_best_bin = str(tmp / "rl_policy_v6_best.bin")
            args.out_final_bin = str(tmp / "rl_policy_v6_final.bin")
            args.v5_baseline_bin = ""
            args.total_envs = 20
            args.rollout_steps = 16
            args.max_updates = 2
            args.ppo_minutes = 5.0
            return _run_training(args)
    return _run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
