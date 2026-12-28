#!/usr/bin/env python3
"""V4 RocketSim / GigaLearnCPP / Nexto Bot Trainer (RLNN v2: 64 -> 256x3 + LayerNorm -> 90-LUT).

Features:
  1. KBM-clean projection of all .rldata frames onto canonical 90-action LookupTable
     (masks pitch/yaw/roll when on_ground==1 && jump==0; handbrake=0 on all jump=1 rows!).
  2. Retroactive obs_64 reconstruction (prev_action_8 projected through 90-LUT, is_jumping,
     flip_time_rem, nearest active large boost pad yaw/dist) — 100% compatible with old .rldata!
  3. Exact Left<->Right mirror augmentation (doubles dataset).
  4. Weighted Human BC with explicit boost/jump/pad-pickup/goal-touch upweighting.
  5. Mixed-League + Open-Play PPO using C++ V4 API (25% KO / 45% Open / 15% Low-Boost / 15% Aerial,
     TouchVelChange + FlipBonus + Cooldown, Zero-Sum boost economy & closing speed).
  6. Exports RLNN v2 binary (~693 KB, 0 heap allocs in C++) with LayerNorm weights.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import ctypes
import lzma
import math
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

_PY_DIR = Path(__file__).resolve().parent
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_physics_bridge import (
    BOT_BRONZE,
    BOT_DIAMOND,
    BOT_GOLD,
    BOT_GRANDCHAMP,
    BOT_PLATINUM,
    BOT_SILVER,
    BOT_SSL,
    MODE_SOCCAR,
    RLBatchConfig,
    RLCarInput,
    RLPhysicsWorld,
    RL_ACT_CHANNELS,
    load_library,
)

RLNN_MAGIC = 0x4E4E4C52
RLNN_VERSION_V2 = 2
OBS_DIM_V2 = 64
ACT_DIM_V2 = 90
RLPD_MAGIC = 0x44504C52

LARGE_PAD_COORDS = np.array(
    [
        [-3072.0, -4096.0, 73.0],
        [3072.0, -4096.0, 73.0],
        [-3584.0, 0.0, 73.0],
        [3584.0, 0.0, 73.0],
        [-3072.0, 4096.0, 73.0],
        [3072.0, 4096.0, 73.0],
    ],
    dtype=np.float32,
)


def build_lookup_table_90() -> np.ndarray:
    """Exact mirror of C++ rl::nn::GetLookupTable90() (90 x 8 float32)."""
    rows = []
    bins = (-1.0, 0.0, 1.0)
    # 1. 24 Ground
    for thr in bins:
        for st in bins:
            for bst in (0, 1):
                for hb in (0, 1):
                    if bst == 1 and thr != 1.0:
                        continue
                    rows.append([thr, st, 0.0, st, 0.0, 0.0, float(bst), float(hb)])
    # 2. 18 Jump/Dodge (CRITICAL: handbrake=0, yaw=0 so StepCar uses roll!)
    for p in bins:
        for r in bins:
            for bst in (0, 1):
                thr = 1.0 if bst == 1 else 0.0
                rows.append([thr, 0.0, p, 0.0, r, 1.0, float(bst), 0.0])
    # 3. 48 Aerial
    for p in bins:
        for y in bins:
            for r in bins:
                if p == 0.0 and r == 0.0:
                    continue
                for bst in (0, 1):
                    hb = 1.0 if (p != 0.0 or y != 0.0 or r != 0.0) else 0.0
                    rows.append([float(bst), 0.0, p, y, r, 0.0, float(bst), hb])
    arr = np.asarray(rows, dtype=np.float32)
    assert arr.shape == (ACT_DIM_V2, 8), f"Expected (90,8), got {arr.shape}"
    return arr


LUT90 = build_lookup_table_90()


def project_actions_to_lut90(act_8: np.ndarray, on_ground: np.ndarray) -> np.ndarray:
    """KBM-clean projection of continuous (N, 8) actions onto 90-LUT indices (N,)."""
    n = act_8.shape[0]
    out_idx = np.empty((n,), dtype=np.int64)
    jmp = act_8[:, 5] > 0.5
    gnd = (on_ground > 0.5) & (~jmp)
    air = (~gnd) & (~jmp)

    def q3(x: np.ndarray, dz: float = 0.25) -> np.ndarray:
        return np.where(x >= dz, 1.0, np.where(x <= -dz, -1.0, 0.0))

    # 1. Ground rows [0..23]
    if np.any(gnd):
        g = np.zeros((int(np.sum(gnd)), 8), dtype=np.float32)
        g[:, 0] = q3(act_8[gnd, 0], 0.25)
        g[:, 1] = q3(act_8[gnd, 1], 0.20)
        g[:, 3] = g[:, 1]
        g[:, 6] = (act_8[gnd, 6] >= 0.5).astype(np.float32)
        g[:, 7] = (act_8[gnd, 7] >= 0.5).astype(np.float32)
        g[g[:, 6] > 0.5, 0] = np.where(g[g[:, 6] > 0.5, 0] < 0.0, g[g[:, 6] > 0.5, 0], 1.0)
        diff = ((g[:, None, [0, 1, 6, 7]] - LUT90[None, :24, [0, 1, 6, 7]]) ** 2).sum(axis=-1)
        out_idx[gnd] = np.argmin(diff, axis=-1)

    # 2. Jump/Dodge rows [24..41]
    if np.any(jmp):
        j = np.zeros((int(np.sum(jmp)), 8), dtype=np.float32)
        j[:, 2] = q3(act_8[jmp, 2], 0.30)
        r_raw = act_8[jmp, 4]
        y_raw = act_8[jmp, 3]
        use_r = np.where(np.abs(y_raw) >= np.abs(r_raw), y_raw, r_raw)
        j[:, 4] = q3(use_r, 0.30)
        j[:, 6] = (act_8[jmp, 6] >= 0.5).astype(np.float32)
        diff = ((j[:, None, [2, 4, 6]] - LUT90[None, 24:42, [2, 4, 6]]) ** 2).sum(axis=-1)
        out_idx[jmp] = 24 + np.argmin(diff, axis=-1)

    # 3. Aerial rows [42..89]
    if np.any(air):
        a = np.zeros((int(np.sum(air)), 8), dtype=np.float32)
        a[:, 2] = q3(act_8[air, 2], 0.25)
        a[:, 3] = q3(act_8[air, 3], 0.25)
        a[:, 4] = q3(act_8[air, 4], 0.25)
        a[:, 6] = (act_8[air, 6] >= 0.5).astype(np.float32)
        # If completely neutral in air, match closest neutral ground row (throttle=boost, steer=0)
        neutral = (a[:, 2] == 0.0) & (a[:, 3] == 0.0) & (a[:, 4] == 0.0)
        diff = ((a[:, None, [2, 3, 4, 6]] - LUT90[None, 42:, [2, 3, 4, 6]]) ** 2).sum(axis=-1)
        res = 42 + np.argmin(diff, axis=-1)
        if np.any(neutral):
            res[neutral] = np.where(a[neutral, 6] > 0.5, 16, 12)  # thr=1,st=0,bst=1 vs thr=0,st=0,bst=0
        out_idx[air] = res

    return out_idx


def _compute_nearest_large_pad_local(obs_52: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact offline reconstruction of obs_64[62..63] from obs_52."""
    car_pos = np.stack([obs_52[:, 9] * 4096.0, obs_52[:, 10] * 5120.0, obs_52[:, 11] * 2044.0], axis=-1)
    fwd = obs_52[:, 15:18]
    up = obs_52[:, 18:21]
    left = np.cross(up, fwd)
    pad_active = obs_52[:, 46:52] > 0.5  # (N, 6)

    # (N, 6, 3)
    delta = LARGE_PAD_COORDS[None, :, :] - car_pos[:, None, :]
    d2 = (delta ** 2).sum(axis=-1)
    d2_masked = np.where(pad_active, d2, 1e30)
    best_i = np.argmin(d2_masked, axis=-1)
    has_any = np.any(pad_active, axis=-1)

    n = obs_52.shape[0]
    best_delta = delta[np.arange(n), best_i]
    loc_x = (best_delta * fwd).sum(axis=-1)
    loc_y = (best_delta * left).sum(axis=-1)
    dist = np.linalg.norm(best_delta, axis=-1)

    yaw = np.where(has_any, np.arctan2(loc_y, loc_x) / math.pi, 0.0).astype(np.float32)
    dist_n = np.where(has_any, np.clip(dist / 6000.0, 0.0, 2.0), 2.0).astype(np.float32)
    return yaw, dist_n


def build_mirror_lut_map() -> np.ndarray:
    """Precompute exact Left<->Right mirror permutation over the 90-action LookupTable."""
    m = LUT90.copy()
    m[:, 1] = -m[:, 1]  # steer
    m[:, 3] = -m[:, 3]  # yaw
    m[:, 4] = -m[:, 4]  # roll
    perm = np.empty((ACT_DIM_V2,), dtype=np.int64)
    for i in range(ACT_DIM_V2):
        d = ((LUT90 - m[i]) ** 2).sum(axis=-1)
        perm[i] = int(np.argmin(d))
    return perm


MIRROR_LUT_MAP = build_mirror_lut_map()


def mirror_obs64_and_idx(obs64: np.ndarray, idx90: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mo = obs64.copy()
    flip_cols = (0, 3, 6, 8, 9, 12, 15, 18, 21, 23, 29, 32, 34, 37, 40, 53, 55, 56, 62)
    for c in flip_cols:
        mo[:, c] = -mo[:, c]
    mo[:, [46, 47]] = mo[:, [47, 46]]
    mo[:, [48, 49]] = mo[:, [49, 48]]
    mo[:, [50, 51]] = mo[:, [51, 50]]
    return mo, MIRROR_LUT_MAP[idx90]


def load_rldata_dir_v4(data_dir: Path, include_mirror: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    hdr_fmt = struct.Struct("<6I")
    rec_v1 = struct.Struct("<52f8f")
    rec_v2 = struct.Struct("<52f8fIHBBBbHf")

    obs_list, idx_list, wt_list = [], [], []
    for f in sorted(data_dir.glob("*.rldata")):
        raw = f.read_bytes()
        if len(raw) < 24:
            continue
        magic, ver, od, ad, stride, count = hdr_fmt.unpack_from(raw, 0)
        if magic != RLPD_MAGIC or od != 52 or ad != 8:
            continue

        if ver == 1:
            n = min(count, (len(raw) - 24) // rec_v1.size)
            if n <= 0:
                continue
            arr = np.frombuffer(raw, dtype="<f4", count=n * 60, offset=24).reshape(n, 60)
            obs52 = arr[:, :52].copy()
            act8 = arr[:, 52:60].copy()
            idx90 = project_actions_to_lut90(act8, obs52[:, 25])
            prev_act = np.zeros((n, 8), dtype=np.float32)
            prev_act[1:] = LUT90[idx90[:-1]]
            is_jmp = np.zeros((n,), dtype=np.float32)
            flip_rem = np.where(obs52[:, 25] > 0.5, 1.0, obs52[:, 26]).astype(np.float32)
            w = np.full((n,), 1.5, dtype=np.float32)
        elif ver == 2:
            n = min(count, (len(raw) - 24) // rec_v2.size)
            if n <= 0:
                continue
            obs52 = np.empty((n, 52), dtype=np.float32)
            act8 = np.empty((n, 8), dtype=np.float32)
            ticks = np.empty((n,), dtype=np.uint32)
            car_ids = np.empty((n,), dtype=np.uint8)
            segs = np.empty((n,), dtype=np.uint16)
            flags = np.empty((n,), dtype=np.uint8)
            outcomes = np.empty((n,), dtype=np.int8)
            for i in range(n):
                v = rec_v2.unpack_from(raw, 24 + i * rec_v2.size)
                obs52[i] = v[:52]
                act8[i] = v[52:60]
                ticks[i] = v[60]
                segs[i] = v[61]
                car_ids[i] = v[62]
                flags[i] = v[63]
                outcomes[i] = v[65]

            idx90 = project_actions_to_lut90(act8, obs52[:, 25])
            prev_act = np.zeros((n, 8), dtype=np.float32)
            is_jmp = np.zeros((n,), dtype=np.float32)
            flip_rem = np.where(obs52[:, 25] > 0.5, 1.0, obs52[:, 26]).astype(np.float32)

            last_for_key = {}
            for i in range(n):
                key = (int(segs[i]), int(car_ids[i]))
                if key in last_for_key:
                    pi, pt, air_t, j_hold = last_for_key[key]
                    dt_ticks = int(ticks[i]) - pt
                    if 0 < dt_ticks <= 8:
                        prev_act[i] = LUT90[idx90[pi]]
                        if obs52[i, 25] > 0.5:
                            air_t = 0.0
                            j_hold = 0.0
                        else:
                            dt_s = dt_ticks / 120.0
                            if act8[pi, 5] > 0.5 and j_hold < 0.20:
                                j_hold = min(0.20, j_hold + dt_s)
                                is_jmp[i] = 1.0
                            else:
                                air_t += dt_s
                        flip_rem[i] = 1.0 if obs52[i, 25] > 0.5 else (
                            max(0.0, 1.0 - air_t / 1.25) if obs52[i, 26] > 0.5 else 0.0
                        )
                    else:
                        air_t = 0.0
                        j_hold = 0.0
                else:
                    air_t = 0.0
                    j_hold = 0.0
                last_for_key[key] = (i, int(ticks[i]), air_t, j_hold)

            is_hum = (flags & 1) != 0
            touched = (flags & 4) != 0
            picked_pad = (flags & 8) != 0
            w = np.where(
                is_hum,
                np.where(outcomes > 0, 3.0, np.where(outcomes < 0, 0.5, 1.6)),
                np.where(outcomes > 0, 1.1, np.where(outcomes < 0, 0.2, 0.5)),
            ).astype(np.float32)
            w *= np.where(touched, 2.2, 1.0)
            w *= np.where(picked_pad, 2.0, 1.0)
            w *= np.where(act8[:, 5] > 0.5, 2.5, 1.0)  # preserve human flips!
            w *= np.where(act8[:, 6] > 0.5, 1.4, 1.0)  # preserve human boost!
        else:
            continue

        pad_yaw, pad_dist = _compute_nearest_large_pad_local(obs52)
        obs64 = np.concatenate(
            [obs52, prev_act, is_jmp[:, None], flip_rem[:, None], pad_yaw[:, None], pad_dist[:, None]],
            axis=-1,
        ).astype(np.float32)
        obs_list.append(obs64)
        idx_list.append(idx90)
        wt_list.append(w)

    obs_all = np.concatenate(obs_list, axis=0)
    idx_all = np.concatenate(idx_list, axis=0)
    wt_all = np.concatenate(wt_list, axis=0)
    if include_mirror:
        mo, mi = mirror_obs64_and_idx(obs_all, idx_all)
        obs_all = np.concatenate([obs_all, mo], axis=0)
        idx_all = np.concatenate([idx_all, mi], axis=0)
        wt_all = np.concatenate([wt_all, wt_all], axis=0)
    wt_all = wt_all / max(1e-6, float(np.mean(wt_all)))
    return obs_all, idx_all, wt_all


def pack_v4_dataset(data_dir: Path, out_xz: Path) -> None:
    """Pack (obs_64, idx_90, w) compactly into .rld2.xz for fast Colab upload."""
    t0 = time.perf_counter()
    obs_all, idx_all, wt_all = load_rldata_dir_v4(data_dir, include_mirror=False)
    n = obs_all.shape[0]
    q = np.clip(np.round(obs_all.T * 500.0), -30000, 30000).astype("<i2")
    qd = np.empty_like(q)
    qd[:, 0] = q[:, 0]
    qd[:, 1:] = q[:, 1:] - q[:, :-1]
    payload = (
        struct.pack("<4sI", b"RLD2", n)
        + qd.tobytes()
        + idx_all.astype(np.uint8).tobytes()
        + wt_all.astype("<f2").tobytes()
    )
    out_xz.write_bytes(lzma.compress(payload, preset=6))
    print(f"[pack_v4] {n:,} samples -> {out_xz} ({out_xz.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s")


def load_v4_packed(packed_path: Path, include_mirror: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_b = packed_path.read_bytes()
    raw = lzma.decompress(raw_b) if raw_b[:6] == b"\xfd7zXZ\x00" else raw_b
    magic, n = struct.unpack_from("<4sI", raw, 0)
    assert magic == b"RLD2", f"Bad magic {magic!r}"
    off = 8
    qd = np.frombuffer(raw, dtype="<i2", count=n * OBS_DIM_V2, offset=off).reshape(OBS_DIM_V2, n).astype(np.int32)
    obs_all = (np.cumsum(qd, axis=1).T.astype(np.float32)) * (1.0 / 500.0)
    off += n * OBS_DIM_V2 * 2
    idx_all = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off).astype(np.int64, copy=True)
    off += n
    wt_all = np.frombuffer(raw, dtype="<f2", count=n, offset=off).astype(np.float32, copy=True)
    if include_mirror:
        mo, mi = mirror_obs64_and_idx(obs_all, idx_all)
        obs_all = np.concatenate([obs_all, mo], axis=0)
        idx_all = np.concatenate([idx_all, mi], axis=0)
        wt_all = np.concatenate([wt_all, wt_all], axis=0)
    wt_all = wt_all / max(1e-6, float(np.mean(wt_all)))
    return obs_all, idx_all, wt_all


class ActorV2(nn.Module):
    """64 -> 256 -> LN -> ReLU -> 256 -> LN -> ReLU -> 256 -> LN -> ReLU -> 90."""
    def __init__(self, width: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(OBS_DIM_V2, width)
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


class CriticV2(nn.Module):
    def __init__(self, width: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM_V2, width), nn.LayerNorm(width, eps=1e-5), nn.ReLU(),
            nn.Linear(width, width), nn.LayerNorm(width, eps=1e-5), nn.ReLU(),
            nn.Linear(width, width), nn.LayerNorm(width, eps=1e-5), nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class RLV4RewardWeights(ctypes.Structure):
    _fields_ = [
        ("w_shot", ctypes.c_float),
        ("w_save", ctypes.c_float),
        ("w_aerial_hit", ctypes.c_float),
        ("w_first_touch", ctypes.c_float),
        ("w_field_pos_delta", ctypes.c_float),
        ("w_danger_zone", ctypes.c_float),
        ("w_smart_flip", ctypes.c_float),
    ]


class RLV4Stats(ctypes.Structure):
    _fields_ = [
        ("shots", ctypes.c_uint32),
        ("saves", ctypes.c_uint32),
        ("epic_saves", ctypes.c_uint32),
        ("aerial_hits", ctypes.c_uint32),
        ("first_touches", ctypes.c_uint32),
        ("demos", ctypes.c_uint32),
        ("boost_pickups", ctypes.c_uint32),
        ("goals_blue", ctypes.c_uint32),
        ("goals_orange", ctypes.c_uint32),
        ("smart_flips", ctypes.c_uint32),
    ]


def export_rlnn_v2(actor: ActorV2, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += struct.pack("<6I", RLNN_MAGIC, RLNN_VERSION_V2, OBS_DIM_V2, ACT_DIM_V2, 4, 1)  # 4 layers, ReLU
    for fc, ln in ((actor.fc1, actor.ln1), (actor.fc2, actor.ln2), (actor.fc3, actor.ln3)):
        w = fc.weight.detach().cpu().to(torch.float32).contiguous().numpy()
        b = fc.bias.detach().cpu().to(torch.float32).contiguous().numpy()
        lg = ln.weight.detach().cpu().to(torch.float32).contiguous().numpy()
        lb = ln.bias.detach().cpu().to(torch.float32).contiguous().numpy()
        buf += struct.pack("<2I", w.shape[1], w.shape[0])
        buf += w.tobytes() + b.tobytes() + lg.tobytes() + lb.tobytes()
    wo = actor.out.weight.detach().cpu().to(torch.float32).contiguous().numpy()
    bo = actor.out.bias.detach().cpu().to(torch.float32).contiguous().numpy()
    buf += struct.pack("<2I", wo.shape[1], wo.shape[0])
    buf += wo.tobytes() + bo.tobytes()
    out_path.write_bytes(bytes(buf))


def load_rlnn_v2_into_actor(in_path: Path, actor: ActorV2) -> None:
    raw = in_path.read_bytes()
    magic, ver, od, ad, n_layers, act_id = struct.unpack_from("<6I", raw, 0)
    if magic != RLNN_MAGIC or ver != RLNN_VERSION_V2 or od != OBS_DIM_V2 or ad != ACT_DIM_V2 or n_layers != 4:
        raise ValueError(
            f"Incompatible RLNN v2 file {in_path}: magic={hex(magic)} ver={ver} od={od} ad={ad} layers={n_layers}"
        )
    off = 24
    with torch.no_grad():
        for fc, ln in ((actor.fc1, actor.ln1), (actor.fc2, actor.ln2), (actor.fc3, actor.ln3)):
            in_d, out_d = struct.unpack_from("<2I", raw, off)
            off += 8
            if in_d != fc.in_features or out_d != fc.out_features:
                raise ValueError(f"Layer shape mismatch: file=({in_d},{out_d}) actor=({fc.in_features},{fc.out_features})")
            w = np.frombuffer(raw, dtype="<f4", count=out_d * in_d, offset=off).reshape(out_d, in_d)
            off += out_d * in_d * 4
            b = np.frombuffer(raw, dtype="<f4", count=out_d, offset=off)
            off += out_d * 4
            lg = np.frombuffer(raw, dtype="<f4", count=out_d, offset=off)
            off += out_d * 4
            lb = np.frombuffer(raw, dtype="<f4", count=out_d, offset=off)
            off += out_d * 4
            fc.weight.copy_(torch.from_numpy(w.copy()))
            fc.bias.copy_(torch.from_numpy(b.copy()))
            ln.weight.copy_(torch.from_numpy(lg.copy()))
            ln.bias.copy_(torch.from_numpy(lb.copy()))
        in_d, out_d = struct.unpack_from("<2I", raw, off)
        off += 8
        if in_d != actor.out.in_features or out_d != actor.out.out_features:
            raise ValueError(f"Output shape mismatch: file=({in_d},{out_d})")
        wo = np.frombuffer(raw, dtype="<f4", count=out_d * in_d, offset=off).reshape(out_d, in_d)
        off += out_d * in_d * 4
        bo = np.frombuffer(raw, dtype="<f4", count=out_d, offset=off)
        off += out_d * 4
        actor.out.weight.copy_(torch.from_numpy(wo.copy()))
        actor.out.bias.copy_(torch.from_numpy(bo.copy()))


def save_full_ckpt(
    ckpt_path: Path,
    actor: ActorV2,
    critic: CriticV2,
    opt_ppo: torch.optim.Optimizer,
    upd: int,
    elapsed_sec: float,
    best_rew: float,
    args: argparse.Namespace,
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "opt_ppo": opt_ppo.state_dict(),
            "upd": upd,
            "elapsed_sec": elapsed_sec,
            "best_rew": best_rew,
            "args": vars(args),
        },
        tmp,
    )
    tmp.replace(ckpt_path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pack-only", action="store_true")
    p.add_argument("--data-dir", type=str, default="build/replays/player_data")
    p.add_argument("--packed-file", type=str, default="")
    p.add_argument("--out-packed", type=str, default="build/replays/player_data_v4.rld2.xz")
    p.add_argument("--load-actor-bin", type=str, default="", help="Start PPO from existing RLNN v2 .bin (e.g. V4.1)")
    p.add_argument("--resume-ckpt", type=str, default="", help="Resume full PPO checkpoint (.pt)")
    p.add_argument("--critic-warmup", type=int, default=15, help="PPO updates to train only Critic when loading actor bin")
    p.add_argument("--anchor-decay-updates", type=int, default=30, help="Decay KL anchor to 0.0 over this many updates (0 = no anchor)")
    p.add_argument("--ckpt-dir", type=str, default="artifacts/checkpoints_v4_2")
    p.add_argument("--ckpt-every-min", type=float, default=15.0)
    p.add_argument("--num-selfplay-envs", type=int, default=192)
    p.add_argument("--bc-epochs", type=int, default=45)
    p.add_argument("--ppo-minutes", type=float, default=120.0)
    p.add_argument("--ppo-lr", type=float, default=1.2e-4)
    p.add_argument("--tick-skip", type=int, default=4)
    p.add_argument("--w-goal", type=float, default=25.0)
    p.add_argument("--w-ball-vel-to-goal", type=float, default=0.14)
    p.add_argument("--w-touch", type=float, default=3.0)
    p.add_argument("--w-car-to-ball", type=float, default=0.025)
    p.add_argument("--w-boost-pickup", type=float, default=0.08)
    p.add_argument("--w-demo", type=float, default=2.0)
    # V4.2 zero-sum match indicator & potential weights
    p.add_argument("--w-shot", type=float, default=1.5)
    p.add_argument("--w-save", type=float, default=1.1)
    p.add_argument("--w-aerial-hit", type=float, default=0.25)
    p.add_argument("--w-first-touch", type=float, default=0.6)
    p.add_argument("--w-field-pos-delta", type=float, default=1.2)
    p.add_argument("--w-danger-zone", type=float, default=0.0)
    p.add_argument("--w-smart-flip", type=float, default=0.45)
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--bc-kl-coef", type=float, default=0.04)
    p.add_argument("--out-best-bin", type=str, default="artifacts/rl_policy_v4_2_best.bin")
    p.add_argument("--out-final-bin", type=str, default="artifacts/rl_policy_v4_2_final.bin")
    p.add_argument("--out-bc-bin", type=str, default="artifacts/rl_policy_v4_bc.bin")
    args = p.parse_args()

    if args.pack_only:
        pack_v4_dataset(Path(args.data_dir), Path(args.out_packed))
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = ActorV2(256).to(device)
    critic = CriticV2(256).to(device)
    opt_ppo = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.ppo_lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=3e-4)

    upd = 0
    prior_elapsed = 0.0
    best_rew = -1e9
    bc_anchor: Optional[ActorV2] = None
    skip_warmup = False

    if args.resume_ckpt:
        ckpt = torch.load(Path(args.resume_ckpt), map_location=device, weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        critic.load_state_dict(ckpt["critic"])
        opt_ppo.load_state_dict(ckpt["opt_ppo"])
        upd = int(ckpt.get("upd", 0))
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        best_rew = float(ckpt.get("best_rew", -1e9))
        skip_warmup = True
        print(
            f"[V4.2 RESUME] {args.resume_ckpt} | upd={upd} prior_elapsed={prior_elapsed/60.0:.1f}m best_rew={best_rew:+.4f}",
            flush=True,
        )
    elif args.load_actor_bin:
        load_rlnn_v2_into_actor(Path(args.load_actor_bin), actor)
        export_rlnn_v2(actor, Path(args.out_bc_bin))
        if args.bc_kl_coef > 0.0 and args.anchor_decay_updates > 0:
            bc_anchor = copy.deepcopy(actor).eval()
            for param in bc_anchor.parameters():
                param.requires_grad_(False)
        print(
            f"[V4.2 INIT] Loaded actor from {args.load_actor_bin} | critic_warmup={args.critic_warmup} "
            f"anchor_decay_updates={args.anchor_decay_updates} (no permanent anchor!)",
            flush=True,
        )
    else:
        obs_np, idx_np, wt_np = (
            load_v4_packed(Path(args.packed_file), include_mirror=True)
            if args.packed_file
            else load_rldata_dir_v4(Path(args.data_dir), include_mirror=True)
        )
        print(
            f"[V4 BC] Loaded {len(obs_np):,} samples (w/ L/R mirror) | "
            f"jump_rate={100*np.mean(LUT90[idx_np,5]>0.5):.1f}% boost_rate={100*np.mean(LUT90[idx_np,6]>0.5):.1f}%",
            flush=True,
        )
        obs_t = torch.from_numpy(obs_np).to(device)
        idx_t = torch.from_numpy(idx_np).to(device)
        wt_t = torch.from_numpy(wt_np).to(device)

        opt_bc = torch.optim.AdamW(actor.parameters(), lr=1.5e-3, weight_decay=2e-4)
        sched_bc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bc, T_max=args.bc_epochs, eta_min=5e-5)
        t0 = time.perf_counter()
        for ep in range(1, args.bc_epochs + 1):
            perm = torch.randperm(len(obs_np), device=device)
            tot_l = tot_acc = 0.0
            nb = 0
            for s in range(0, len(obs_np), 2048):
                ii = perm[s : s + 2048]
                logits = actor(obs_t[ii] + 0.004 * torch.randn_like(obs_t[ii]))
                per_l = F.cross_entropy(logits, idx_t[ii], reduction="none", label_smoothing=0.01)
                loss = (per_l * wt_t[ii]).mean()
                opt_bc.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                opt_bc.step()
                tot_l += float(loss.item())
                tot_acc += float((logits.argmax(dim=-1) == idx_t[ii]).float().mean().item())
                nb += 1
            sched_bc.step()
            if ep in (1, 15, 30, args.bc_epochs):
                print(f"  [BC ep={ep:2d}/{args.bc_epochs} {time.perf_counter()-t0:4.1f}s] loss={tot_l/nb:.3f} acc={100*tot_acc/nb:.1f}%", flush=True)

        export_rlnn_v2(actor, Path(args.out_bc_bin))
        if args.bc_kl_coef > 0.0:
            bc_anchor = copy.deepcopy(actor).eval()
            for param in bc_anchor.parameters():
                param.requires_grad_(False)
        del obs_t, idx_t, wt_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.ppo_minutes <= 0:
        return 0

    # Bind C++ V4 / V4.2 API
    lib = load_library()
    lib.rl_batch_set_v4_reward_weights.argtypes = [ctypes.c_void_p, ctypes.POINTER(RLV4RewardWeights)]
    lib.rl_batch_set_v4_reward_weights.restype = ctypes.c_int32
    lib.rl_batch_pop_v4_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(RLV4Stats)]
    lib.rl_batch_pop_v4_stats.restype = ctypes.c_int32
    lib.rl_batch_reset_v4.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.rl_batch_reset_v4.restype = ctypes.c_int32
    lib.rl_batch_step_v4.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
    ]
    lib.rl_batch_step_v4.restype = ctypes.c_int32
    lib.rl_batch_step_scripted_v4.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
    ]
    lib.rl_batch_step_scripted_v4.restype = ctypes.c_int32

    rw_v42 = RLV4RewardWeights(
        w_shot=args.w_shot,
        w_save=args.w_save,
        w_aerial_hit=args.w_aerial_hit,
        w_first_touch=args.w_first_touch,
        w_field_pos_delta=args.w_field_pos_delta,
        w_danger_zone=args.w_danger_zone,
        w_smart_flip=args.w_smart_flip,
    )

    def make_env(n_env: int, seed: int):
        cfg = RLBatchConfig(
            num_envs=n_env, team_size=1, tick_skip=args.tick_skip, max_episode_ticks=3600, seed=seed,
            w_goal=args.w_goal, w_ball_vel_to_goal=args.w_ball_vel_to_goal, w_touch=args.w_touch,
            w_car_to_ball=args.w_car_to_ball, w_demo=args.w_demo, w_boost_pickup=args.w_boost_pickup,
        )
        env = lib.rl_batch_create(ctypes.byref(cfg))
        lib.rl_batch_set_v4_reward_weights(env, ctypes.byref(rw_v42))
        return env

    n_sp = int(args.num_selfplay_envs)
    n_lg = 64
    sp_env = make_env(n_sp, 404)
    lg_diffs = (BOT_GOLD, BOT_PLATINUM, BOT_DIAMOND, BOT_GRANDCHAMP)
    lg_envs = [make_env(16, 500 + i) for i in range(4)]

    obs_sp = np.empty((n_sp, 2, OBS_DIM_V2), dtype=np.float32)
    rew_sp = np.empty((n_sp, 2), dtype=np.float32)
    don_sp = np.empty((n_sp,), dtype=np.uint8)
    inf_sp = np.empty((n_sp, 4), dtype=np.float32)
    lib.rl_batch_reset_v4(sp_env, obs_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    obs_lg = [np.empty((16, 2, OBS_DIM_V2), dtype=np.float32) for _ in range(4)]
    rew_lg = [np.empty((16, 2), dtype=np.float32) for _ in range(4)]
    don_lg = [np.empty((16,), dtype=np.uint8) for _ in range(4)]
    inf_lg = [np.empty((16, 4), dtype=np.float32) for _ in range(4)]
    for i in range(4):
        lib.rl_batch_reset_v4(lg_envs[i], obs_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    n_tot = n_sp + n_lg
    T = 128
    gamma = 0.996
    gae_lam = 0.95
    t_start = time.perf_counter()
    max_sec = args.ppo_minutes * 60.0
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    next_ckpt_sec = (prior_elapsed // (args.ckpt_every_min * 60.0) + 1.0) * (args.ckpt_every_min * 60.0)
    print(
        f"[V4.2 PPO START] device={device} sp={n_sp} lg={n_lg} total_envs={n_tot} tick_skip={args.tick_skip} "
        f"target={args.ppo_minutes:.0f}m ckpt_every={args.ckpt_every_min:.0f}m | "
        f"w_shot={args.w_shot} w_save={args.w_save} w_air={args.w_aerial_hit} "
        f"w_ft={args.w_first_touch} w_pos={args.w_field_pos_delta} w_dz={args.w_danger_zone} "
        f"w_flip={args.w_smart_flip} w_demo={args.w_demo} w_pad={args.w_boost_pickup}",
        flush=True,
    )

    def sample_cat(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        lp = F.log_softmax(logits, dim=-1)
        g = -torch.empty_like(logits).exponential_().log_()
        a = (lp + g).argmax(dim=-1)
        return a, lp.gather(-1, a.unsqueeze(-1)).squeeze(-1)

    stat_acc = RLV4Stats()
    stat_steps = 0
    log_t0 = time.perf_counter()
    log_steps = 0
    log_gf_lg = log_ga_lg = 0

    while (prior_elapsed + (time.perf_counter() - t_start)) < max_sec:
        upd += 1
        elapsed = prior_elapsed + (time.perf_counter() - t_start)
        frac = min(1.0, elapsed / max_sec)
        ent_c = args.ent_coef * (1.0 - 0.65 * frac)
        in_warmup = (not skip_warmup) and bool(args.load_actor_bin) and (upd <= args.critic_warmup)

        # Anchor decays smoothly to 0.0 when anchor_decay_updates > 0 (no permanent anchor on V4.1!)
        if bc_anchor is None or args.bc_kl_coef <= 0.0:
            kl_c = 0.0
        elif args.anchor_decay_updates > 0:
            if upd <= args.anchor_decay_updates:
                kl_c = args.bc_kl_coef * (1.0 - float(upd) / float(args.anchor_decay_updates))
            else:
                kl_c = 0.0
        else:
            kl_c = args.bc_kl_coef

        b_obs = torch.empty((T, n_tot, OBS_DIM_V2), dtype=torch.float32, device=device)
        b_act = torch.empty((T, n_tot), dtype=torch.int64, device=device)
        b_lp = torch.empty((T, n_tot), dtype=torch.float32, device=device)
        b_val = torch.empty((T, n_tot), dtype=torch.float32, device=device)
        b_rew = torch.empty((T, n_tot), dtype=torch.float32, device=device)
        b_don = torch.empty((T, n_tot), dtype=torch.float32, device=device)

        gf_lg = ga_lg = pickups_sum = flip_sum = boost_sum = 0
        for t in range(T):
            o_s0 = np.concatenate([obs_sp[:, 0], *[o[:, 0] for o in obs_lg]], axis=0)
            o_s1 = obs_sp[:, 1]
            ot0 = torch.from_numpy(o_s0).to(device)
            ot1 = torch.from_numpy(o_s1).to(device)
            with torch.no_grad():
                a0, lp0 = sample_cat(actor(ot0))
                v0 = critic(ot0)
                a1, _ = sample_cat(actor(ot1))
            act_sp_np = np.empty((n_sp, 2, 8), dtype=np.float32)
            act_sp_np[:, 0] = LUT90[a0[:n_sp].cpu().numpy()]
            act_sp_np[:, 1] = LUT90[a1.cpu().numpy()]
            flip_sum += int((act_sp_np[:, 0, 5] > 0.5).sum())
            boost_sum += int((act_sp_np[:, 0, 6] > 0.5).sum())

            lib.rl_batch_step_v4(
                sp_env, act_sp_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                obs_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                rew_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                don_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                inf_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            a_lg_np = LUT90[a0[n_sp:].cpu().numpy()]
            r_all = [rew_sp[:, 0]]
            d_all = [don_sp > 0]
            pickups_sum += int(inf_sp[:, 3].sum())
            for i in range(4):
                sl = a_lg_np[i * 16 : (i + 1) * 16]
                lib.rl_batch_step_scripted_v4(
                    lg_envs[i], sl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), lg_diffs[i],
                    obs_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rew_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    don_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    inf_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                r_all.append(rew_lg[i][:, 0])
                d_all.append(don_lg[i] > 0)
                gf_lg += int((inf_lg[i][:, 0] > 0.5).sum())
                ga_lg += int((inf_lg[i][:, 1] > 0.5).sum())
                pickups_sum += int(inf_lg[i][:, 3].sum())

            b_obs[t] = ot0; b_act[t] = a0; b_lp[t] = lp0; b_val[t] = v0
            b_rew[t] = torch.from_numpy(np.concatenate(r_all)).to(device)
            b_don[t] = torch.from_numpy(np.concatenate(d_all).astype(np.float32)).to(device)

        # Pop C++ indicator stats across all envs
        st_tmp = RLV4Stats()
        for e_ptr in (sp_env, *lg_envs):
            lib.rl_batch_pop_v4_stats(e_ptr, ctypes.byref(st_tmp))
            stat_acc.shots += st_tmp.shots
            stat_acc.saves += st_tmp.saves
            stat_acc.epic_saves += st_tmp.epic_saves
            stat_acc.aerial_hits += st_tmp.aerial_hits
            stat_acc.first_touches += st_tmp.first_touches
            stat_acc.demos += st_tmp.demos
            stat_acc.boost_pickups += st_tmp.boost_pickups
            stat_acc.goals_blue += st_tmp.goals_blue
            stat_acc.goals_orange += st_tmp.goals_orange
            stat_acc.smart_flips += st_tmp.smart_flips
        stat_steps += T * n_tot
        log_steps += T * n_tot
        log_gf_lg += gf_lg
        log_ga_lg += ga_lg

        with torch.no_grad():
            last_o = torch.from_numpy(np.concatenate([obs_sp[:, 0], *[o[:, 0] for o in obs_lg]], axis=0)).to(device)
            last_v = critic(last_o)
            adv = torch.zeros_like(b_rew)
            gae = torch.zeros((n_tot,), device=device)
            for t in reversed(range(T)):
                nxt_v = last_v if t == T - 1 else b_val[t + 1]
                nd = 1.0 - b_don[t]
                delta = b_rew[t] + gamma * nxt_v * nd - b_val[t]
                gae = delta + gamma * gae_lam * nd * gae
                adv[t] = gae
            ret = adv + b_val
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

        fo = b_obs.reshape(-1, OBS_DIM_V2)
        fa = b_act.reshape(-1)
        flp = b_lp.reshape(-1)
        fadv = adv_n.reshape(-1)
        fret = ret.reshape(-1)
        N = fo.shape[0]
        kl_sum = 0.0
        kl_batches = 0

        for _ in range(3):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, 4096):
                ii = perm[s : s + 4096]
                if in_warmup:
                    v_loss = F.mse_loss(critic(fo[ii]), fret[ii])
                    opt_critic.zero_grad(set_to_none=True)
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                    opt_critic.step()
                    continue

                logits = actor(fo[ii])
                lp = F.log_softmax(logits, dim=-1)
                new_lp = lp.gather(-1, fa[ii].unsqueeze(-1)).squeeze(-1)
                log_ratio = new_lp - flp[ii]
                ratio = log_ratio.exp()
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                kl_sum += float(approx_kl.item())
                kl_batches += 1

                p_loss = -torch.min(ratio * fadv[ii], torch.clamp(ratio, 0.8, 1.2) * fadv[ii]).mean()
                v_loss = F.mse_loss(critic(fo[ii]), fret[ii])
                ent = -(lp.exp() * lp).sum(dim=-1).mean()
                loss = p_loss + 0.5 * v_loss - ent_c * ent
                if kl_c > 0.0 and bc_anchor is not None:
                    with torch.no_grad():
                        bc_lp = F.log_softmax(bc_anchor(fo[ii]), dim=-1)
                    kl_bc = (lp.exp() * (lp - bc_lp)).sum(dim=-1).mean()
                    loss = loss + kl_c * kl_bc

                opt_ppo.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                opt_ppo.step()

        mean_r = float(b_rew.mean().item())
        elapsed = prior_elapsed + (time.perf_counter() - t_start)

        if upd % 10 == 0 or upd == 1 or upd == args.critic_warmup:
            mins = elapsed / 60.0
            dt_log = max(1e-3, time.perf_counter() - log_t0)
            sps = log_steps / dt_log
            # 1 env-step = tick_skip ticks at 120 Hz -> game_minutes = stat_steps * tick_skip / (120 * 60)
            game_min = max(1e-6, stat_steps * args.tick_skip / 7200.0)
            pads_pm = stat_acc.boost_pickups / game_min
            avg_kl = (kl_sum / kl_batches) if kl_batches > 0 else 0.0
            tag = " [WARMUP]" if in_warmup else ""
            print(
                f"ppo={upd:4d}{tag} rew={mean_r:+.4f} kl={avg_kl:.4f} leagueG={log_gf_lg:2d}-{log_ga_lg:2d} "
                f"shots={stat_acc.shots:3d} saves={stat_acc.saves:3d}(epic={stat_acc.epic_saves:2d}) "
                f"demos={stat_acc.demos:2d} air={stat_acc.aerial_hits:3d} ft={stat_acc.first_touches:3d} "
                f"sflip={stat_acc.smart_flips:3d} "
                f"pads/m={pads_pm:4.1f} jmp%={100*flip_sum/(T*n_sp):.1f}% bst%={100*boost_sum/(T*n_sp):.1f}% "
                f"sps={sps:,.0f} [{mins:.1f}m]",
                flush=True,
            )
            stat_acc = RLV4Stats()
            stat_steps = 0
            log_t0 = time.perf_counter()
            log_steps = 0
            log_gf_lg = log_ga_lg = 0

            if (not in_warmup) and (mean_r > best_rew or upd % 50 == 0):
                if mean_r > best_rew:
                    best_rew = mean_r
                    export_rlnn_v2(actor, Path(args.out_best_bin))
                export_rlnn_v2(actor, Path(args.out_final_bin))

        # Full periodic checkpoint every ckpt_every_min (Actor + Critic + Adam + upd + elapsed)
        if elapsed >= next_ckpt_sec:
            min_tag = int(round(next_ckpt_sec / 60.0))
            ckpt_pt = ckpt_dir / f"v4_2_{min_tag:03d}m.pt"
            ckpt_bin = ckpt_dir / f"v4_2_{min_tag:03d}m.bin"
            latest_pt = ckpt_dir / "v4_2_latest.pt"
            export_rlnn_v2(actor, ckpt_bin)
            save_full_ckpt(ckpt_pt, actor, critic, opt_ppo, upd, elapsed, best_rew, args)
            save_full_ckpt(latest_pt, actor, critic, opt_ppo, upd, elapsed, best_rew, args)
            print(f"[CKPT SAVED] {ckpt_pt} & {ckpt_bin} (elapsed={elapsed/60.0:.1f}m, upd={upd})", flush=True)
            next_ckpt_sec += args.ckpt_every_min * 60.0

    elapsed = prior_elapsed + (time.perf_counter() - t_start)
    export_rlnn_v2(actor, Path(args.out_final_bin))
    save_full_ckpt(ckpt_dir / "v4_2_final.pt", actor, critic, opt_ppo, upd, elapsed, best_rew, args)
    for e in [sp_env, *lg_envs]:
        lib.rl_batch_destroy(e)
    print(f"[V4.2 DONE] elapsed={elapsed/60.0:.1f}m upd={upd} best={args.out_best_bin} final={args.out_final_bin}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
