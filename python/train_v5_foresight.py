#!/usr/bin/env python3
"""V5 Foresight Bot Trainer (RLNN v3: 88 -> 256x3 + LayerNorm -> 90-LUT).

Features:
  1. obs_88: V4 obs_64 + 3 future BallPrediction states (+0.5s/+1.0s/+1.5s) +
     first_bounce + goal_crossing_signed + opp_dv + opp_time_to_ball_diff.
  2. Exact V4.3 -> V5 warm-start (copies fc1[:, :64], zeroes fc1[:, 64:],
     copies fc1.bias, ln1..ln3, fc2, fc3, out) with startup parity check < 1e-5,
     plus --from-scratch, --load-actor-bin, and --resume-ckpt support.
  3. V5 C++ curriculum (30% aerial w/ safe goal-front spawns, 2x low-boost pad
     reward when boost < 35, multithreaded RLBatchEnv stepping).
  4. Auto-benchmark for --num-selfplay-envs=0 (tests 192,256,384 and picks best sps).
  5. Pure-stdlib --smoke mode when torch/numpy are not installed locally.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import math
import os
import struct
import sys
import tempfile
import time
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
    HAS_NUMPY,
    MODE_SOCCAR,
    RLBatchConfig,
    RLCarInput,
    RLNNPolicy,
    RLPhysicsWorld,
    RLV4RewardWeights,
    RLV4Stats,
    RL_ACT_CHANNELS,
    RL_ACT_LOGITS_DIM_V2,
    RL_OBS_DIM_V2,
    RL_OBS_DIM_V3,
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
RLNN_VERSION_V2 = 2
RLNN_VERSION_V3 = 3
OBS_DIM_V2 = RL_OBS_DIM_V2  # 64
OBS_DIM_V3 = RL_OBS_DIM_V3  # 88
ACT_DIM_V2 = RL_ACT_LOGITS_DIM_V2  # 90
RLNN_ACT_RELU = 1

FLIP_COLS_V3: Tuple[int, ...] = (
    0,
    3,
    6,
    8,
    9,
    12,
    15,
    18,
    21,
    23,
    29,
    32,
    34,
    37,
    40,
    53,
    55,
    56,
    62,
    64,
    67,
    70,
    73,
    76,
    79,
    84,
)
PAD_SWAPS_V3: Tuple[Tuple[int, int], ...] = ((46, 47), (48, 49), (50, 51))


def build_lookup_table_90_list() -> List[List[float]]:
    """Exact mirror of C++ rl::nn::GetLookupTable90() (90 x 8 float32)."""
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
    # 2. 18 Jump/Dodge actions (handbrake=0, yaw=0)
    for p in bins:
        for r in bins:
            for bst in (0, 1):
                thr = 1.0 if bst == 1 else 0.0
                rows.append([thr, 0.0, p, 0.0, r, 1.0, float(bst), 0.0])
    # 3. 48 Aerial actions
    for p in bins:
        for y in bins:
            for r in bins:
                if p == 0.0 and r == 0.0:
                    continue
                for bst in (0, 1):
                    hb = 1.0 if (p != 0.0 or y != 0.0 or r != 0.0) else 0.0
                    rows.append([float(bst), 0.0, p, y, r, 0.0, float(bst), hb])
    assert len(rows) == ACT_DIM_V2, f"Expected {ACT_DIM_V2} rows, got {len(rows)}"
    return rows


_LUT90_LIST = build_lookup_table_90_list()


def _build_mirror_lut_map_list() -> List[int]:
    perm: List[int] = []
    for row in _LUT90_LIST:
        mirrored = list(row)
        mirrored[1] = -mirrored[1]  # steer
        mirrored[3] = -mirrored[3]  # yaw
        mirrored[4] = -mirrored[4]  # roll
        best_idx = 0
        best_dist = float("inf")
        for j, cand in enumerate(_LUT90_LIST):
            d = sum((cand[k] - mirrored[k]) ** 2 for k in range(8))
            if d < best_dist:
                best_dist = d
                best_idx = j
        perm.append(best_idx)
    return perm


_MIRROR_LUT_LIST = _build_mirror_lut_map_list()

if HAS_NUMPY:
    LUT90 = np.asarray(_LUT90_LIST, dtype=np.float32)
    MIRROR_LUT_MAP = np.asarray(_MIRROR_LUT_LIST, dtype=np.int64)
else:
    LUT90 = _LUT90_LIST  # type: ignore
    MIRROR_LUT_MAP = _MIRROR_LUT_LIST  # type: ignore


def mirror_obs88_and_idx(obs88: Any, idx90: Any) -> Tuple[Any, Any]:
    """Exact Left<->Right mirror for obs_88 and 90-LUT action index."""
    if HAS_NUMPY and isinstance(obs88, np.ndarray):
        mo = obs88.copy()
        if mo.ndim == 1:
            if mo.shape[0] != OBS_DIM_V3:
                raise ValueError(f"Expected {OBS_DIM_V3} floats, got {mo.shape[0]}")
            for c in FLIP_COLS_V3:
                mo[c] = -mo[c]
            for a, b in PAD_SWAPS_V3:
                mo[a], mo[b] = mo[b], mo[a]
            return mo, int(MIRROR_LUT_MAP[int(idx90)])
        if mo.ndim == 2 and mo.shape[1] == OBS_DIM_V3:
            for c in FLIP_COLS_V3:
                mo[:, c] = -mo[:, c]
            for a, b in PAD_SWAPS_V3:
                mo[:, [a, b]] = mo[:, [b, a]]
            return mo, MIRROR_LUT_MAP[idx90]
        raise ValueError(f"Unsupported obs88 shape: {mo.shape}")

    # Pure-Python fallback (1D sequence or 2D list of rows)
    if obs88 and isinstance(obs88[0], (int, float)):
        if len(obs88) != OBS_DIM_V3:
            raise ValueError(f"Expected {OBS_DIM_V3} floats, got {len(obs88)}")
        mo_row = [float(v) for v in obs88]
        for c in FLIP_COLS_V3:
            mo_row[c] = -mo_row[c]
        for a, b in PAD_SWAPS_V3:
            mo_row[a], mo_row[b] = mo_row[b], mo_row[a]
        return mo_row, _MIRROR_LUT_LIST[int(idx90)]

    mo_rows: List[List[float]] = []
    for row in obs88:
        if len(row) != OBS_DIM_V3:
            raise ValueError(f"Expected {OBS_DIM_V3} floats, got {len(row)}")
        mr = [float(v) for v in row]
        for c in FLIP_COLS_V3:
            mr[c] = -mr[c]
        for a, b in PAD_SWAPS_V3:
            mr[a], mr[b] = mr[b], mr[a]
        mo_rows.append(mr)
    if isinstance(idx90, int):
        return mo_rows, _MIRROR_LUT_LIST[idx90]
    return mo_rows, [_MIRROR_LUT_LIST[int(i)] for i in idx90]


def pack_rlnn_v3(
    hidden_layers: Sequence[Tuple[int, int, Sequence[float], Sequence[float], Sequence[float], Sequence[float]]],
    out_layer: Tuple[int, int, Sequence[float], Sequence[float]],
    hidden_activation: int = RLNN_ACT_RELU,
) -> bytes:
    """Serialize 4-layer (3 hidden + LN, 1 out) network into RLNN v3 little-endian bytes."""
    total_layers = len(hidden_layers) + 1
    buf = bytearray()
    buf.extend(
        struct.pack(
            "<6I",
            RLNN_MAGIC,
            RLNN_VERSION_V3,
            OBS_DIM_V3,
            ACT_DIM_V2,
            total_layers,
            hidden_activation,
        )
    )
    for in_d, out_d, w, b, ln_w, ln_b in hidden_layers:
        if len(w) != in_d * out_d:
            raise ValueError(f"Expected {in_d * out_d} weights, got {len(w)}")
        if len(b) != out_d or len(ln_w) != out_d or len(ln_b) != out_d:
            raise ValueError(f"Expected bias/LN vectors of length {out_d}")
        buf.extend(struct.pack("<2I", in_d, out_d))
        buf.extend(struct.pack(f"<{len(w)}f", *w))
        buf.extend(struct.pack(f"<{len(b)}f", *b))
        buf.extend(struct.pack(f"<{len(ln_w)}f", *ln_w))
        buf.extend(struct.pack(f"<{len(ln_b)}f", *ln_b))

    in_d, out_d, w, b = out_layer
    if len(w) != in_d * out_d or len(b) != out_d:
        raise ValueError("Output layer shape mismatch")
    buf.extend(struct.pack("<2I", in_d, out_d))
    buf.extend(struct.pack(f"<{len(w)}f", *w))
    buf.extend(struct.pack(f"<{len(b)}f", *b))
    return bytes(buf)


if HAS_TORCH:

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

    class ActorV3(nn.Module):
        """88 -> 256 -> LN -> ReLU -> 256 -> LN -> ReLU -> 256 -> LN -> ReLU -> 90."""

        def __init__(self, width: int = 256):
            super().__init__()
            self.fc1 = nn.Linear(OBS_DIM_V3, width)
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

    class CriticV3(nn.Module):
        """88 -> 256x3 + LN -> 1."""

        def __init__(self, width: int = 256):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(OBS_DIM_V3, width),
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


def export_rlnn_v3(actor: Any, out_path: Path) -> Path:
    """Export ActorV3 fp32 model.eval() weights to RLNN v3 binary (716,192 bytes)."""
    if not HAS_TORCH or not HAS_NUMPY:
        raise RuntimeError("PyTorch and NumPy are required for export_rlnn_v3")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    was_training = actor.training
    actor_cpu = copy.deepcopy(actor).to(device="cpu", dtype=torch.float32)
    actor_cpu.eval()
    buf = bytearray()
    buf += struct.pack(
        "<6I",
        RLNN_MAGIC,
        RLNN_VERSION_V3,
        OBS_DIM_V3,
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
    tmp_path.write_bytes(bytes(buf))
    os.replace(tmp_path, out_path)
    if was_training:
        actor.train()
    return out_path


def _load_rlnn_common(
    in_path: Path,
    actor: Any,
    expected_version: int,
    expected_obs_dim: int,
    warmstart_from_v2: bool = False,
) -> None:
    if not HAS_TORCH or not HAS_NUMPY:
        raise RuntimeError("PyTorch and NumPy are required to load RLNN binaries")
    raw = Path(in_path).read_bytes()
    if len(raw) < 24:
        raise ValueError(f"RLNN file too small: {in_path}")
    magic, ver, od, ad, n_layers, act_id = struct.unpack_from("<6I", raw, 0)
    if (
        magic != RLNN_MAGIC
        or ver != expected_version
        or od != expected_obs_dim
        or ad != ACT_DIM_V2
        or n_layers != 4
        or act_id != RLNN_ACT_RELU
    ):
        raise ValueError(
            f"Incompatible RLNN v{expected_version} file {in_path}: "
            f"magic={hex(magic)} ver={ver} od={od} ad={ad} layers={n_layers} act={act_id}"
        )

    off = 24
    with torch.no_grad():
        for layer_idx, (fc, ln) in enumerate(
            ((actor.fc1, actor.ln1), (actor.fc2, actor.ln2), (actor.fc3, actor.ln3))
        ):
            in_d, out_d = struct.unpack_from("<2I", raw, off)
            off += 8
            exp_in = OBS_DIM_V2 if (warmstart_from_v2 and layer_idx == 0) else fc.in_features
            if in_d != exp_in or out_d != fc.out_features:
                raise ValueError(
                    f"Layer {layer_idx} shape mismatch in {in_path}: "
                    f"file=({in_d},{out_d}) expected=({exp_in},{fc.out_features})"
                )
            w = np.frombuffer(raw, dtype="<f4", count=out_d * in_d, offset=off).reshape(
                out_d, in_d
            )
            off += out_d * in_d * 4
            b = np.frombuffer(raw, dtype="<f4", count=out_d, offset=off)
            off += out_d * 4
            lg = np.frombuffer(raw, dtype="<f4", count=out_d, offset=off)
            off += out_d * 4
            lb = np.frombuffer(raw, dtype="<f4", count=out_d, offset=off)
            off += out_d * 4

            if warmstart_from_v2 and layer_idx == 0:
                fc.weight.zero_()
                fc.weight[:, :OBS_DIM_V2].copy_(torch.from_numpy(w.copy()))
            else:
                fc.weight.copy_(torch.from_numpy(w.copy()))
            fc.bias.copy_(torch.from_numpy(b.copy()))
            ln.weight.copy_(torch.from_numpy(lg.copy()))
            ln.bias.copy_(torch.from_numpy(lb.copy()))

        in_d, out_d = struct.unpack_from("<2I", raw, off)
        off += 8
        if in_d != actor.out.in_features or out_d != actor.out.out_features:
            raise ValueError(
                f"Output shape mismatch in {in_path}: file=({in_d},{out_d}) "
                f"actor=({actor.out.in_features},{actor.out.out_features})"
            )
        wo = np.frombuffer(raw, dtype="<f4", count=out_d * in_d, offset=off).reshape(
            out_d, in_d
        )
        off += out_d * in_d * 4
        bo = np.frombuffer(raw, dtype="<f4", count=out_d, offset=off)
        off += out_d * 4
        actor.out.weight.copy_(torch.from_numpy(wo.copy()))
        actor.out.bias.copy_(torch.from_numpy(bo.copy()))


def load_rlnn_v2_warmstart_into_actor_v3(v2_path: Path, actor_v3: Any) -> None:
    """Load RLNN v2 (64-dim) into ActorV3 (88-dim) by zero-padding columns [64..87]."""
    _load_rlnn_common(
        v2_path,
        actor_v3,
        expected_version=RLNN_VERSION_V2,
        expected_obs_dim=OBS_DIM_V2,
        warmstart_from_v2=True,
    )


def load_rlnn_v3_into_actor_v3(v3_path: Path, actor_v3: Any) -> None:
    """Load RLNN v3 (88-dim) directly into ActorV3."""
    _load_rlnn_common(
        v3_path,
        actor_v3,
        expected_version=RLNN_VERSION_V3,
        expected_obs_dim=OBS_DIM_V3,
        warmstart_from_v2=False,
    )


def load_rlnn_into_actor_v3(path: Path, actor_v3: Any) -> int:
    """Load either RLNN v2 (warm-start) or RLNN v3 binary into ActorV3."""
    raw = Path(path).read_bytes()
    if len(raw) < 24:
        raise ValueError(f"RLNN file too small: {path}")
    magic, ver = struct.unpack_from("<2I", raw, 0)
    if magic != RLNN_MAGIC:
        raise ValueError(f"Bad RLNN magic {hex(magic)} in {path}")
    if ver == RLNN_VERSION_V2:
        load_rlnn_v2_warmstart_into_actor_v3(path, actor_v3)
        return RLNN_VERSION_V2
    if ver == RLNN_VERSION_V3:
        load_rlnn_v3_into_actor_v3(path, actor_v3)
        return RLNN_VERSION_V3
    raise ValueError(f"Unsupported RLNN version {ver} for ActorV3 in {path}")


def verify_warmstart_parity(
    v2_path: Path,
    actor_v3: Any,
    num_samples: int = 32,
    tol: float = 1e-5,
) -> float:
    """Verify ActorV3(obs_88) matches ActorV2(obs_88[:64]) within tol (< 1e-5)."""
    if not HAS_TORCH or not HAS_NUMPY:
        raise RuntimeError("PyTorch and NumPy are required for verify_warmstart_parity")

    width = int(actor_v3.fc1.out_features)
    actor_v2 = ActorV2(width)
    _load_rlnn_common(
        v2_path,
        actor_v2,
        expected_version=RLNN_VERSION_V2,
        expected_obs_dim=OBS_DIM_V2,
        warmstart_from_v2=False,
    )
    actor_v2.eval()
    actor_v3_cpu = copy.deepcopy(actor_v3).to(device="cpu", dtype=torch.float32)
    actor_v3_cpu.eval()

    rng = np.random.default_rng(2026)
    obs_88 = rng.uniform(-2.0, 2.0, size=(num_samples, OBS_DIM_V3)).astype(np.float32)
    # Explicitly ensure non-zero foresight slots [64..87] and mixed zero/non-zero cases
    obs_88[:, OBS_DIM_V2:] = rng.uniform(0.25, 2.0, size=(num_samples, OBS_DIM_V3 - OBS_DIM_V2)).astype(
        np.float32
    )
    obs_88[0, :OBS_DIM_V2] = 0.0
    if num_samples > 1:
        obs_88[1, :OBS_DIM_V2] = 0.5

    with torch.no_grad():
        logits_v3 = actor_v3_cpu(torch.from_numpy(obs_88)).cpu().numpy()
        logits_v2 = actor_v2(torch.from_numpy(obs_88[:, :OBS_DIM_V2])).cpu().numpy()

    max_diff = float(np.max(np.abs(logits_v3 - logits_v2)))
    if not math.isfinite(max_diff) or max_diff >= tol:
        raise AssertionError(
            f"Warm-start parity check FAILED: max_diff={max_diff:.6e} (tol={tol:.1e})"
        )
    return max_diff


def verify_rlnn_v3_parity(
    actor: Any,
    bin_path: Path,
    num_samples: int = 32,
    tol: float = 1e-5,
    lib_path: Optional[Path] = None,
) -> float:
    """Verify fp32 ActorV3.eval() matches C++ rl_nn_forward_logits and rl_nn_eval_input_v3."""
    if not HAS_TORCH or not HAS_NUMPY:
        raise RuntimeError("PyTorch and NumPy are required for verify_rlnn_v3_parity")

    actor_cpu = copy.deepcopy(actor).to(device="cpu", dtype=torch.float32)
    actor_cpu.eval()

    rng = np.random.default_rng(54321)
    obs_batch = rng.uniform(-1.5, 1.5, size=(num_samples, OBS_DIM_V3)).astype(np.float32)
    obs_batch[0, :] = 0.0
    if num_samples > 1:
        obs_batch[1, :] = 0.5

    with torch.no_grad():
        torch_logits = actor_cpu(torch.from_numpy(obs_batch)).cpu().numpy()

    lib = load_library(lib_path)
    encoded = os.fspath(bin_path).encode("utf-8")
    nn_handle = lib.rl_nn_load(encoded)
    if not nn_handle:
        raise ValueError(f"rl_nn_load failed for {bin_path}")

    max_diff = 0.0
    c_logits = np.empty((ACT_DIM_V2,), dtype=np.float32)
    c_in = RLCarInput()
    c_act8 = np.empty((RL_ACT_CHANNELS,), dtype=np.float32)
    c_rng = ctypes.c_uint32(1)
    try:
        for i in range(num_samples):
            obs_row = np.ascontiguousarray(obs_batch[i], dtype=np.float32)
            rc = lib.rl_nn_forward_logits(
                nn_handle,
                obs_row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                c_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError(f"rl_nn_forward_logits failed at sample {i}")
            diff = float(np.max(np.abs(torch_logits[i] - c_logits)))
            if diff > max_diff:
                max_diff = diff

            rc2 = lib.rl_nn_eval_input_v3(
                nn_handle,
                obs_row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                0.0,
                ctypes.byref(c_rng),
                ctypes.byref(c_in),
                c_act8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc2 != 0:
                raise RuntimeError(f"rl_nn_eval_input_v3 failed at sample {i}")
            best_idx = int(np.argmax(torch_logits[i]))
            exp_act = LUT90[best_idx]
            if not np.allclose(c_act8, exp_act, atol=1e-5):
                sorted_logits = np.sort(torch_logits[i])
                if float(sorted_logits[-1] - sorted_logits[-2]) > tol:
                    raise AssertionError(
                        f"eval_input_v3 mismatch at sample {i}: {c_act8} vs {exp_act}"
                    )
    finally:
        lib.rl_nn_destroy(nn_handle)

    if not math.isfinite(max_diff) or max_diff >= tol:
        raise AssertionError(
            f"RLNN v3 parity check FAILED: max_diff={max_diff:.6e} (tol={tol:.1e})"
        )
    return max_diff


def save_full_ckpt(
    ckpt_path: Path,
    actor: Any,
    critic: Any,
    opt_ppo: Any,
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


def auto_benchmark_selfplay_envs(
    candidates: Sequence[int],
    actor: Any,
    critic: Any,
    device: Any,
    lib: Any,
    make_env_fn: Callable[[int, int], Any],
    bench_steps: int = 16,
) -> int:
    """Benchmark candidate self-play env counts and pick the highest sps."""
    best_envs = candidates[0]
    best_sps = -1.0

    for n_cand in candidates:
        env = make_env_fn(n_cand, 900 + int(n_cand))
        obs_b = np.empty((n_cand, 2, OBS_DIM_V3), dtype=np.float32)
        rew_b = np.empty((n_cand, 2), dtype=np.float32)
        don_b = np.empty((n_cand,), dtype=np.uint8)
        inf_b = np.empty((n_cand, 4), dtype=np.float32)
        act_b = np.empty((n_cand, 2, 8), dtype=np.float32)
        try:
            rc = lib.rl_batch_reset_v5(
                env, obs_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
            if rc != 0:
                raise RuntimeError(f"rl_batch_reset_v5 failed during benchmark (n={n_cand})")

            def _one_step() -> None:
                ot0 = torch.from_numpy(obs_b[:, 0]).to(device)
                ot1 = torch.from_numpy(obs_b[:, 1]).to(device)
                with torch.no_grad():
                    l0 = actor(ot0)
                    _ = critic(ot0)
                    l1 = actor(ot1)
                    a0 = l0.argmax(dim=-1).cpu().numpy()
                    a1 = l1.argmax(dim=-1).cpu().numpy()
                act_b[:, 0] = LUT90[a0]
                act_b[:, 1] = LUT90[a1]
                lib.rl_batch_step_v5(
                    env,
                    act_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    obs_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rew_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    don_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    inf_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )

            for _ in range(4):
                _one_step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(bench_steps):
                _one_step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = max(1e-6, time.perf_counter() - t0)
            sps = (bench_steps * n_cand) / dt
            print(
                f"[V5 BENCH] selfplay_envs={n_cand} sps={sps:,.0f} ({dt:.2f}s for {bench_steps} steps)",
                flush=True,
            )
            if sps > best_sps:
                best_sps = sps
                best_envs = n_cand
        finally:
            lib.rl_batch_destroy(env)

    print(
        f"[V5 BENCH] Selected num_selfplay_envs={best_envs} (best sps={best_sps:,.0f})",
        flush=True,
    )
    return int(best_envs)


def _stdlib_smoke_selfcheck() -> int:
    """Pure-stdlib smoke self-check when torch or numpy is absent."""
    missing = []
    if not HAS_NUMPY:
        missing.append("numpy")
    if not HAS_TORCH:
        missing.append("torch")
    print(
        f"[train_v5_foresight] Info: {', '.join(missing)} not installed locally; "
        "running pure-stdlib V5 bridge + obs_88 + RLNN v3 parity self-check.",
        flush=True,
    )

    lib = load_library()
    cfg = RLBatchConfig(
        num_envs=4,
        team_size=1,
        tick_skip=4,
        max_episode_ticks=160,
        seed=17,
    )
    rw = RLV4RewardWeights()
    sp_env = lib.rl_batch_create(ctypes.byref(cfg))
    assert sp_env, "rl_batch_create failed for selfplay env"
    lg_env = lib.rl_batch_create(ctypes.byref(cfg))
    assert lg_env, "rl_batch_create failed for scripted env"
    try:
        assert lib.rl_batch_set_v4_reward_weights(sp_env, ctypes.byref(rw)) == 0
        assert lib.rl_batch_set_v4_reward_weights(lg_env, ctypes.byref(rw)) == 0

        obs_buf = (ctypes.c_float * (4 * 2 * OBS_DIM_V3))()
        rew_buf = (ctypes.c_float * (4 * 2))()
        don_buf = (ctypes.c_uint8 * 4)()
        inf_buf = (ctypes.c_float * (4 * 4))()
        act_sp = (ctypes.c_float * (4 * 2 * RL_ACT_CHANNELS))()
        act_s0 = (ctypes.c_float * (4 * RL_ACT_CHANNELS))()
        for i in range(4 * 2):
            act_sp[i * 8 + 0] = 1.0
            act_sp[i * 8 + 6] = 1.0
        for i in range(4):
            act_s0[i * 8 + 0] = 1.0
            act_s0[i * 8 + 6] = 1.0

        assert lib.rl_batch_reset_v5(sp_env, obs_buf) == 0
        assert lib.rl_batch_reset_v5(lg_env, obs_buf) == 0
        for _ in range(5):
            assert (
                lib.rl_batch_step_v5(sp_env, act_sp, obs_buf, rew_buf, don_buf, inf_buf)
                == 0
            )
            assert (
                lib.rl_batch_step_scripted_v5(
                    lg_env, act_s0, BOT_GOLD, obs_buf, rew_buf, don_buf, inf_buf
                )
                == 0
            )
        for v in obs_buf:
            assert math.isfinite(v), f"Non-finite V5 obs value: {v}"
    finally:
        lib.rl_batch_destroy(sp_env)
        lib.rl_batch_destroy(lg_env)

    # Single-world obs64 + obs88 + mirror check
    with RLPhysicsWorld(1, MODE_SOCCAR) as w:
        w.reset_kickoff(1, 0)
        pa = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        obs64 = w.build_obs64(0, prev_act_8=pa)
        obs88 = w.build_obs88(0, prev_act_8=pa, opp_prev_vel_3=[0.0, 0.0, 0.0])
        assert len(obs64) == OBS_DIM_V2
        assert len(obs88) == OBS_DIM_V3
        for i in range(OBS_DIM_V2):
            assert abs(obs88[i] - obs64[i]) < 1e-6, f"obs88[{i}] != obs64[{i}]"
        for v in obs88:
            assert math.isfinite(v), f"Non-finite obs88 value: {v}"

        m_obs88, m_idx = mirror_obs88_and_idx(list(obs88), 16)
        assert len(m_obs88) == OBS_DIM_V3
        assert 0 <= m_idx < ACT_DIM_V2

    # Construct deterministic RLNN v3 (88 -> 256x3 + LN -> 90, 716192 bytes) and verify C++ eval_input_v3
    def _ln_identity(n: int) -> Tuple[List[float], List[float]]:
        return [1.0] * n, [0.0] * n

    w1 = [0.01 * (((i % 7) - 3)) for i in range(256 * OBS_DIM_V3)]
    b1 = [0.0] * 256
    ln1_w, ln1_b = _ln_identity(256)
    w2 = [0.005 * (((i % 5) - 2)) for i in range(256 * 256)]
    b2 = [0.0] * 256
    ln2_w, ln2_b = _ln_identity(256)
    w3 = [0.005 * (((i % 5) - 2)) for i in range(256 * 256)]
    b3 = [0.0] * 256
    ln3_w, ln3_b = _ln_identity(256)
    wo = [0.01 * (((i % 5) - 2)) for i in range(ACT_DIM_V2 * 256)]
    bo = [0.0] * ACT_DIM_V2
    bo[16] = 1.0  # throttle=1, boost=1 bias

    blob = pack_rlnn_v3(
        [
            (OBS_DIM_V3, 256, w1, b1, ln1_w, ln1_b),
            (256, 256, w2, b2, ln2_w, ln2_b),
            (256, 256, w3, b3, ln3_w, ln3_b),
        ],
        (256, ACT_DIM_V2, wo, bo),
    )
    assert len(blob) == 716192, f"Unexpected RLNN v3 blob size: {len(blob)}"

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tf.write(blob)
        tmp_path = Path(tf.name)
    try:
        with RLNNPolicy(tmp_path) as pol:
            ci = pol.eval_input_v3(obs88, temperature=0.0, rng_state=1)
            assert math.isfinite(ci.throttle) and math.isfinite(ci.steer)
            # Confirm strict version guard rejects v2 eval on v3 policy
            rejected = False
            try:
                pol.eval_input_v2(obs64, temperature=0.0, rng_state=1)
            except ValueError:
                rejected = True
            assert rejected, "Expected eval_input_v2 on RLNN v3 policy to raise ValueError"
    finally:
        tmp_path.unlink(missing_ok=True)

    print(
        "[train_v5_foresight] pure-stdlib smoke self-check PASSED "
        "(RLNN v3 size=716192B, obs_88/V5 batch/eval_input_v3 OK).",
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="V5 Foresight PPO Trainer (obs_88, RLNN v3, aerial curriculum)."
    )
    p.add_argument(
        "--warmstart-v2-bin",
        type=str,
        default="artifacts/rl_policy_v4_3_best.bin",
        help="Default V4.3 RLNN v2 .bin to warm-start from",
    )
    p.add_argument(
        "--from-scratch",
        action="store_true",
        help="Initialize ActorV3 randomly and skip warm-start / BC anchor",
    )
    p.add_argument(
        "--load-actor-bin",
        type=str,
        default="",
        help="Start PPO from existing RLNN v2 or v3 .bin",
    )
    p.add_argument(
        "--resume-ckpt",
        type=str,
        default="",
        help="Resume full PPO checkpoint (.pt)",
    )
    p.add_argument(
        "--critic-warmup",
        type=int,
        default=15,
        help="PPO updates to train only Critic when loading/warm-starting actor bin",
    )
    p.add_argument(
        "--anchor-decay-updates",
        type=int,
        default=30,
        help="Decay KL anchor to 0.0 over this many updates (0 = no anchor)",
    )
    p.add_argument("--ckpt-dir", type=str, default="artifacts/checkpoints_v5")
    p.add_argument("--ckpt-every-min", type=float, default=15.0)
    p.add_argument(
        "--num-selfplay-envs",
        type=int,
        default=0,
        help="Number of self-play envs (0 = auto-benchmark --auto-bench-envs)",
    )
    p.add_argument(
        "--auto-bench-envs",
        type=str,
        default="192,256,384",
        help="Comma-separated self-play env counts to benchmark when --num-selfplay-envs=0",
    )
    p.add_argument(
        "--num-league-envs",
        type=int,
        default=64,
        help="Total scripted league envs across 4 difficulties (Gold/Plat/Dia/GC)",
    )
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--ppo-minutes", type=float, default=75.0)
    p.add_argument(
        "--max-updates",
        type=int,
        default=0,
        help="Optional max PPO updates cap (0 = time-budgeted via --ppo-minutes)",
    )
    p.add_argument("--ppo-lr", type=float, default=1.2e-4)
    p.add_argument("--tick-skip", type=int, default=4)
    p.add_argument("--w-goal", type=float, default=25.0)
    p.add_argument("--w-ball-vel-to-goal", type=float, default=0.14)
    p.add_argument("--w-touch", type=float, default=3.0)
    p.add_argument("--w-car-to-ball", type=float, default=0.025)
    p.add_argument("--w-boost-pickup", type=float, default=0.08)
    p.add_argument("--w-demo", type=float, default=2.0)
    p.add_argument("--w-shot", type=float, default=1.5)
    p.add_argument("--w-save", type=float, default=1.1)
    p.add_argument("--w-aerial-hit", type=float, default=0.25)
    p.add_argument("--w-first-touch", type=float, default=0.6)
    p.add_argument("--w-field-pos-delta", type=float, default=1.2)
    p.add_argument("--w-danger-zone", type=float, default=0.0)
    p.add_argument("--w-smart-flip", type=float, default=0.45)
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--bc-kl-coef", type=float, default=0.04)
    p.add_argument("--out-best-bin", type=str, default="artifacts/rl_policy_v5_best.bin")
    p.add_argument("--out-final-bin", type=str, default="artifacts/rl_policy_v5_final.bin")
    p.add_argument("--out-bc-bin", type=str, default="artifacts/rl_policy_v5_init.bin")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke test (stdlib check if torch/numpy absent, else 2-update temp PPO)",
    )
    return p


def _run_training(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = ActorV3(256).to(device)
    critic = CriticV3(256).to(device)
    opt_ppo = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()), lr=args.ppo_lr
    )
    opt_critic = torch.optim.Adam(critic.parameters(), lr=3e-4)

    upd = 0
    prior_elapsed = 0.0
    best_rew = -1e9
    bc_anchor: Optional[ActorV3] = None
    skip_warmup = False
    use_warmup = False

    # Precedence: --resume-ckpt > --load-actor-bin > --from-scratch > --warmstart-v2-bin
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
            f"[V5 RESUME] {args.resume_ckpt} | upd={upd} "
            f"prior_elapsed={prior_elapsed/60.0:.1f}m best_rew={best_rew:+.4f}",
            flush=True,
        )
    elif args.load_actor_bin:
        actor_path = Path(args.load_actor_bin)
        loaded_ver = load_rlnn_into_actor_v3(actor_path, actor)
        if loaded_ver == RLNN_VERSION_V2:
            parity_diff = verify_warmstart_parity(actor_path, actor)
            print(f"[V5 INIT] Warm-start parity PASSED: max_diff={parity_diff:.3e} (< 1e-5)", flush=True)
        export_rlnn_v3(actor, Path(args.out_bc_bin))
        if args.bc_kl_coef > 0.0 and args.anchor_decay_updates > 0:
            bc_anchor = copy.deepcopy(actor).eval()
            for param in bc_anchor.parameters():
                param.requires_grad_(False)
        use_warmup = True
        print(
            f"[V5 INIT] Loaded actor v{loaded_ver} from {actor_path} | "
            f"critic_warmup={args.critic_warmup} anchor_decay_updates={args.anchor_decay_updates}",
            flush=True,
        )
    elif args.from_scratch:
        export_rlnn_v3(actor, Path(args.out_bc_bin))
        print("[V5 INIT] From scratch (random ActorV3 init, no BC/KL anchor)", flush=True)
    else:
        ws_path = Path(args.warmstart_v2_bin)
        if not ws_path.is_file():
            raise FileNotFoundError(
                f"Warm-start V2 binary not found: {ws_path}. Pass --from-scratch or --load-actor-bin."
            )
        load_rlnn_v2_warmstart_into_actor_v3(ws_path, actor)
        parity_diff = verify_warmstart_parity(ws_path, actor)
        export_rlnn_v3(actor, Path(args.out_bc_bin))
        if args.bc_kl_coef > 0.0 and args.anchor_decay_updates > 0:
            bc_anchor = copy.deepcopy(actor).eval()
            for param in bc_anchor.parameters():
                param.requires_grad_(False)
        use_warmup = True
        print(
            f"[V5 INIT] Warm-started from {ws_path} (parity max_diff={parity_diff:.3e} < 1e-5) | "
            f"critic_warmup={args.critic_warmup} anchor_decay_updates={args.anchor_decay_updates}",
            flush=True,
        )

    if args.ppo_minutes <= 0:
        return 0

    lib = load_library()
    rw_v5 = RLV4RewardWeights(
        w_shot=args.w_shot,
        w_save=args.w_save,
        w_aerial_hit=args.w_aerial_hit,
        w_first_touch=args.w_first_touch,
        w_field_pos_delta=args.w_field_pos_delta,
        w_danger_zone=args.w_danger_zone,
        w_smart_flip=args.w_smart_flip,
    )

    def make_env(n_env: int, seed: int) -> Any:
        cfg = RLBatchConfig(
            num_envs=n_env,
            team_size=1,
            tick_skip=args.tick_skip,
            max_episode_ticks=3600,
            seed=seed,
            w_goal=args.w_goal,
            w_ball_vel_to_goal=args.w_ball_vel_to_goal,
            w_touch=args.w_touch,
            w_car_to_ball=args.w_car_to_ball,
            w_demo=args.w_demo,
            w_boost_pickup=args.w_boost_pickup,
        )
        env = lib.rl_batch_create(ctypes.byref(cfg))
        if not env:
            raise RuntimeError(f"rl_batch_create failed for n_env={n_env}")
        lib.rl_batch_set_v4_reward_weights(env, ctypes.byref(rw_v5))
        return env

    if int(args.num_selfplay_envs) <= 0:
        bench_candidates = [
            int(tok.strip())
            for tok in str(args.auto_bench_envs).split(",")
            if tok.strip()
        ]
        if not bench_candidates:
            bench_candidates = [192, 256, 384]
        n_sp = auto_benchmark_selfplay_envs(
            bench_candidates, actor, critic, device, lib, make_env
        )
    else:
        n_sp = int(args.num_selfplay_envs)

    per_diff = max(1, int(args.num_league_envs) // 4)
    n_lg = per_diff * 4

    sp_env = make_env(n_sp, 404)
    lg_diffs = (BOT_GOLD, BOT_PLATINUM, BOT_DIAMOND, BOT_GRANDCHAMP)
    lg_envs = [make_env(per_diff, 500 + i) for i in range(4)]

    obs_sp = np.empty((n_sp, 2, OBS_DIM_V3), dtype=np.float32)
    rew_sp = np.empty((n_sp, 2), dtype=np.float32)
    don_sp = np.empty((n_sp,), dtype=np.uint8)
    inf_sp = np.empty((n_sp, 4), dtype=np.float32)
    if lib.rl_batch_reset_v5(sp_env, obs_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) != 0:
        raise RuntimeError("rl_batch_reset_v5 failed on sp_env")

    obs_lg = [np.empty((per_diff, 2, OBS_DIM_V3), dtype=np.float32) for _ in range(4)]
    rew_lg = [np.empty((per_diff, 2), dtype=np.float32) for _ in range(4)]
    don_lg = [np.empty((per_diff,), dtype=np.uint8) for _ in range(4)]
    inf_lg = [np.empty((per_diff, 4), dtype=np.float32) for _ in range(4)]
    for i in range(4):
        if lib.rl_batch_reset_v5(
            lg_envs[i], obs_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ) != 0:
            raise RuntimeError(f"rl_batch_reset_v5 failed on lg_envs[{i}]")

    n_tot = n_sp + n_lg
    T = int(args.rollout_steps)
    gamma = 0.996
    gae_lam = 0.95
    t_start = time.perf_counter()
    max_sec = args.ppo_minutes * 60.0
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    next_ckpt_sec = (prior_elapsed // (args.ckpt_every_min * 60.0) + 1.0) * (
        args.ckpt_every_min * 60.0
    )

    print(
        f"[V5 PPO START] device={device} sp={n_sp} lg={n_lg} (per_diff={per_diff}) total_envs={n_tot} "
        f"T={T} tick_skip={args.tick_skip} target={args.ppo_minutes:.0f}m ckpt_every={args.ckpt_every_min:.0f}m | "
        f"w_shot={args.w_shot} w_save={args.w_save} w_air={args.w_aerial_hit} "
        f"w_ft={args.w_first_touch} w_pos={args.w_field_pos_delta} w_dz={args.w_danger_zone} "
        f"w_flip={args.w_smart_flip} w_demo={args.w_demo} w_pad={args.w_boost_pickup}",
        flush=True,
    )

    def sample_cat(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        lp = F.log_softmax(logits, dim=-1)
        g = -torch.empty_like(logits).exponential_().clamp_min_(1e-20).log_()
        a = (lp + g).argmax(dim=-1)
        return a, lp.gather(-1, a.unsqueeze(-1)).squeeze(-1)

    stat_acc = RLV4Stats()
    stat_steps = 0
    log_t0 = time.perf_counter()
    log_steps = 0
    log_gf_lg = log_ga_lg = 0
    run_upds = 0

    try:
        while (prior_elapsed + (time.perf_counter() - t_start)) < max_sec:
            if args.max_updates > 0 and run_upds >= args.max_updates:
                break
            upd += 1
            run_upds += 1
            elapsed = prior_elapsed + (time.perf_counter() - t_start)
            frac = min(1.0, elapsed / max_sec)
            ent_c = args.ent_coef * (1.0 - 0.65 * frac)
            in_warmup = (not skip_warmup) and use_warmup and (upd <= args.critic_warmup)

            if bc_anchor is None or args.bc_kl_coef <= 0.0:
                kl_c = 0.0
            elif args.anchor_decay_updates > 0:
                if upd <= args.anchor_decay_updates:
                    kl_c = args.bc_kl_coef * (1.0 - float(upd) / float(args.anchor_decay_updates))
                else:
                    kl_c = 0.0
            else:
                kl_c = args.bc_kl_coef

            b_obs = torch.empty((T, n_tot, OBS_DIM_V3), dtype=torch.float32, device=device)
            b_act = torch.empty((T, n_tot), dtype=torch.int64, device=device)
            b_lp = torch.empty((T, n_tot), dtype=torch.float32, device=device)
            b_val = torch.empty((T, n_tot), dtype=torch.float32, device=device)
            b_rew = torch.empty((T, n_tot), dtype=torch.float32, device=device)
            b_don = torch.empty((T, n_tot), dtype=torch.float32, device=device)

            gf_lg = ga_lg = flip_sum = boost_sum = 0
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

                lib.rl_batch_step_v5(
                    sp_env,
                    act_sp_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    obs_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rew_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    don_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    inf_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                a_lg_np = LUT90[a0[n_sp:].cpu().numpy()]
                r_all = [rew_sp[:, 0]]
                d_all = [don_sp > 0]
                for i in range(4):
                    sl = a_lg_np[i * per_diff : (i + 1) * per_diff]
                    lib.rl_batch_step_scripted_v5(
                        lg_envs[i],
                        sl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        lg_diffs[i],
                        obs_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        rew_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        don_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        inf_lg[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    )
                    r_all.append(rew_lg[i][:, 0])
                    d_all.append(don_lg[i] > 0)
                    gf_lg += int((inf_lg[i][:, 0] > 0.5).sum())
                    ga_lg += int((inf_lg[i][:, 1] > 0.5).sum())

                b_obs[t] = ot0
                b_act[t] = a0
                b_lp[t] = lp0
                b_val[t] = v0
                b_rew[t] = torch.from_numpy(np.concatenate(r_all)).to(device)
                b_don[t] = torch.from_numpy(np.concatenate(d_all).astype(np.float32)).to(device)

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
                last_o = torch.from_numpy(
                    np.concatenate([obs_sp[:, 0], *[o[:, 0] for o in obs_lg]], axis=0)
                ).to(device)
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

            fo = b_obs.reshape(-1, OBS_DIM_V3)
            fa = b_act.reshape(-1)
            flp = b_lp.reshape(-1)
            fadv = adv_n.reshape(-1)
            fret = ret.reshape(-1)
            N = fo.shape[0]
            mb_size = min(4096, N)
            kl_sum = 0.0
            kl_batches = 0

            for _ in range(3):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, mb_size):
                    ii = perm[s : s + mb_size]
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

                    p_loss = -torch.min(
                        ratio * fadv[ii], torch.clamp(ratio, 0.8, 1.2) * fadv[ii]
                    ).mean()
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
                    nn.utils.clip_grad_norm_(
                        list(actor.parameters()) + list(critic.parameters()), 0.5
                    )
                    opt_ppo.step()

            mean_r = float(b_rew.mean().item())
            elapsed = prior_elapsed + (time.perf_counter() - t_start)

            if upd % 10 == 0 or upd == 1 or upd == args.critic_warmup or args.smoke:
                mins = elapsed / 60.0
                dt_log = max(1e-3, time.perf_counter() - log_t0)
                sps = log_steps / dt_log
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
                        export_rlnn_v3(actor, Path(args.out_best_bin))
                    export_rlnn_v3(actor, Path(args.out_final_bin))

            if elapsed >= next_ckpt_sec:
                min_tag = int(round(next_ckpt_sec / 60.0))
                ckpt_pt = ckpt_dir / f"v5_{min_tag:03d}m.pt"
                ckpt_bin = ckpt_dir / f"v5_{min_tag:03d}m.bin"
                latest_pt = ckpt_dir / "v5_latest.pt"
                export_rlnn_v3(actor, ckpt_bin)
                save_full_ckpt(ckpt_pt, actor, critic, opt_ppo, upd, elapsed, best_rew, args)
                save_full_ckpt(latest_pt, actor, critic, opt_ppo, upd, elapsed, best_rew, args)
                print(
                    f"[CKPT SAVED] {ckpt_pt} & {ckpt_bin} (elapsed={elapsed/60.0:.1f}m, upd={upd})",
                    flush=True,
                )
                next_ckpt_sec += args.ckpt_every_min * 60.0

        elapsed = prior_elapsed + (time.perf_counter() - t_start)
        export_rlnn_v3(actor, Path(args.out_final_bin))
        if not Path(args.out_best_bin).is_file():
            export_rlnn_v3(actor, Path(args.out_best_bin))
        save_full_ckpt(ckpt_dir / "v5_final.pt", actor, critic, opt_ppo, upd, elapsed, best_rew, args)
        save_full_ckpt(ckpt_dir / "v5_latest.pt", actor, critic, opt_ppo, upd, elapsed, best_rew, args)
        max_diff = verify_rlnn_v3_parity(actor, Path(args.out_final_bin), num_samples=16)
        print(
            f"[V5 DONE] elapsed={elapsed/60.0:.1f}m upd={upd} "
            f"best={args.out_best_bin} final={args.out_final_bin} parity={max_diff:.3e}",
            flush=True,
        )
    finally:
        for e in (sp_env, *lg_envs):
            lib.rl_batch_destroy(e)

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not HAS_TORCH or not HAS_NUMPY:
        if args.smoke:
            return _stdlib_smoke_selfcheck()
        missing = [
            name
            for name, ok in (("numpy", HAS_NUMPY), ("torch", HAS_TORCH))
            if not ok
        ]
        print(
            f"[train_v5_foresight] Cannot run PyTorch PPO training: missing {', '.join(missing)}. "
            "Run with --smoke for a pure-stdlib V5 bridge/RLNN check, or run inside Google Colab.",
            file=sys.stderr,
        )
        return 1

    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="rl_v5_smoke_") as tmpdir:
            tmp = Path(tmpdir)
            args.from_scratch = True
            args.resume_ckpt = ""
            args.load_actor_bin = ""
            args.num_selfplay_envs = 8
            args.num_league_envs = 4
            args.rollout_steps = 16
            args.max_updates = 2
            args.ppo_minutes = 5.0
            args.ckpt_dir = str(tmp / "ckpt_v5")
            args.out_best_bin = str(tmp / "rl_policy_v5_best.bin")
            args.out_final_bin = str(tmp / "rl_policy_v5_final.bin")
            args.out_bc_bin = str(tmp / "rl_policy_v5_init.bin")
            return _run_training(args)

    return _run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
