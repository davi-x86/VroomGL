#!/usr/bin/env python3
"""Outcome-Weighted Imitation Learning (RLPD v1/v2 Match Data + L/R Mirror Augmentation)
-> Critic Warmup -> Mixed-League PPO + Self-Play trainer for Car-Local obs_52.
"""

from __future__ import annotations

import argparse
import copy
import lzma
import math
import os
import random
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
    RLNNPolicy,
    RLPhysicsWorld,
    RL_ACT_CHANNELS,
    RL_OBS_DIM,
)
from train_bc_ppo import (
    ActorCritic256,
    eval_policy_vs_scripted,
    export_rlnn_v1,
    quantize_actions_np,
    run_league_ppo,
    verify_rlnn_parity,
    _format_eval_results,
)

RLPD_MAGIC = 0x44504C52


def mirror_obs_and_actions(
    obs: np.ndarray, act: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Left<->Right arena mirror augmentation for Car-Local obs_52 and act_8."""
    mo = obs.copy()
    ma = act.copy()
    # Flip global X coordinates and car-local Y/yaw/roll components
    flip_obs_cols = (0, 3, 6, 8, 9, 12, 15, 18, 21, 23, 29, 32, 34, 37, 40)
    for c in flip_obs_cols:
        mo[:, c] = -mo[:, c]
    # Swap left/right boost pads: (46,47), (48,49), (50,51)
    mo[:, [46, 47]] = mo[:, [47, 46]]
    mo[:, [48, 49]] = mo[:, [49, 48]]
    mo[:, [50, 51]] = mo[:, [51, 50]]
    # Flip steer (1), yaw (3), roll (4)
    ma[:, 1] = -ma[:, 1]
    ma[:, 3] = -ma[:, 3]
    ma[:, 4] = -ma[:, 4]
    return mo, ma


def mirror_obs_and_act_idx(
    obs: np.ndarray, act_idx: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Left<->Right arena mirror augmentation for Car-Local obs_52 and quantized act_idx_8."""
    mo = obs.copy()
    mi = act_idx.copy()
    flip_obs_cols = (0, 3, 6, 8, 9, 12, 15, 18, 21, 23, 29, 32, 34, 37, 40)
    for c in flip_obs_cols:
        mo[:, c] = -mo[:, c]
    mo[:, [46, 47]] = mo[:, [47, 46]]
    mo[:, [48, 49]] = mo[:, [49, 48]]
    mo[:, [50, 51]] = mo[:, [51, 50]]
    # Ternary channels {0, 1, 2} mirror via (2 - idx) for steer (1), yaw (3), roll (4)
    mi[:, 1] = 2 - mi[:, 1]
    mi[:, 3] = 2 - mi[:, 3]
    mi[:, 4] = 2 - mi[:, 4]
    return mo, mi


def load_rlpk_xz(
    packed_path: Path, *, include_mirror: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load compact RLPK/RLD1 archive (raw or .xz) into (obs_f32, act_idx_i64, weights_f32)."""
    raw_bytes = packed_path.read_bytes()
    raw = lzma.decompress(raw_bytes) if raw_bytes[:6] == b"\xfd7zXZ\x00" else raw_bytes
    magic, n = struct.unpack_from("<4sI", raw, 0)
    if n <= 0:
        raise ValueError(f"Invalid packed archive count: {packed_path}")
    off = 8
    if magic == b"RLPK":
        obs_cols = np.frombuffer(raw, dtype="<f2", count=n * 52, offset=off).reshape(52, n)
        obs_all = obs_cols.T.astype(np.float32, copy=True)
        off += n * 52 * 2
        tgt_idx = np.frombuffer(raw, dtype=np.uint8, count=n * 8, offset=off).reshape(n, 8).astype(np.int64, copy=True)
        off += n * 8
        wt_all = np.frombuffer(raw, dtype="<f2", count=n, offset=off).astype(np.float32, copy=True)
    elif magic == b"RLD1":
        q_deltas = np.frombuffer(raw, dtype="<i2", count=n * 52, offset=off).reshape(52, n).astype(np.int32)
        obs_all = (np.cumsum(q_deltas, axis=1).T.astype(np.float32)) * (1.0 / 500.0)
        off += n * 52 * 2
        a_deltas = np.frombuffer(raw, dtype=np.uint8, count=n * 8, offset=off).reshape(8, n).astype(np.int32)
        tgt_idx = (np.cumsum(a_deltas, axis=1) & 0xFF).T.astype(np.int64, copy=True)
        off += n * 8
        wt_all = np.frombuffer(raw, dtype="<f2", count=n, offset=off).astype(np.float32, copy=True)
    else:
        raise ValueError(f"Unknown magic {magic!r} in {packed_path}")

    if include_mirror:
        m_obs, m_idx = mirror_obs_and_act_idx(obs_all, tgt_idx)
        obs_all = np.concatenate([obs_all, m_obs], axis=0)
        tgt_idx = np.concatenate([tgt_idx, m_idx], axis=0)
        wt_all = np.concatenate([wt_all, wt_all], axis=0)

    wt_all = wt_all / max(1e-6, float(np.mean(wt_all)))
    return obs_all, tgt_idx, wt_all


def load_match_data_dir(
    data_dir: Path, *, include_mirror: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load all RLPD v1/v2/v3 .rldata files into (obs_f32, act_idx_i64, sample_weights_f32)."""
    hdr_fmt = struct.Struct("<6I")
    rec_v1 = struct.Struct("<52f8f")
    rec_v2 = struct.Struct("<52f8fIHBBBbHf")
    rec_v3_size = 320

    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    wt_list: List[np.ndarray] = []

    files = sorted(data_dir.glob("*.rldata"))
    if not files:
        raise FileNotFoundError(f"No .rldata files in {data_dir}")

    for f in files:
        raw = f.read_bytes()
        if len(raw) < 24:
            continue
        magic, ver, obs_d, act_d, stride, count = hdr_fmt.unpack_from(raw, 0)
        if magic != RLPD_MAGIC or obs_d != RL_OBS_DIM or act_d != RL_ACT_CHANNELS:
            continue

        if ver == 1:
            n = min(count, (len(raw) - 24) // rec_v1.size)
            if n <= 0:
                continue
            arr = np.frombuffer(raw, dtype="<f4", count=n * 60, offset=24).reshape(n, 60)
            obs = arr[:, :52].copy()
            act = arr[:, 52:60].copy()
            w = np.full((n,), 1.5, dtype=np.float32)
        elif ver in (2, 3):
            rec_sz = rec_v2.size if ver == 2 else rec_v3_size
            n = min(count, (len(raw) - 24) // rec_sz)
            if n <= 0:
                continue
            obs = np.empty((n, 52), dtype=np.float32)
            act = np.empty((n, 8), dtype=np.float32)
            w = np.ones((n,), dtype=np.float32)
            for i in range(n):
                vals = rec_v2.unpack_from(raw, 24 + i * rec_sz)
                obs[i] = vals[:52]
                act[i] = vals[52:60]
                flags = vals[63]
                outcome = vals[65]
                is_human = bool(flags & 1)
                touched = bool(flags & 4)
                if is_human:
                    base_w = 3.0 if outcome > 0 else (0.40 if outcome < 0 else 1.5)
                else:
                    base_w = 1.0 if outcome > 0 else (0.15 if outcome < 0 else 0.45)
                if touched:
                    base_w *= 2.0
                # Upweight active kickoff & close-ball strike frames
                if obs[i, 7] < 0.25:
                    base_w *= 1.35
                w[i] = base_w
        else:
            continue

        obs_list.append(obs)
        act_list.append(act)
        wt_list.append(w)

    obs_all = np.concatenate(obs_list, axis=0)
    act_all = np.concatenate(act_list, axis=0)
    wt_all = np.concatenate(wt_list, axis=0)

    if include_mirror:
        m_obs, m_act = mirror_obs_and_actions(obs_all, act_all)
        obs_all = np.concatenate([obs_all, m_obs], axis=0)
        act_all = np.concatenate([act_all, m_act], axis=0)
        wt_all = np.concatenate([wt_all, wt_all], axis=0)

    # Normalize weights to mean 1.0
    wt_all = wt_all / max(1e-6, float(np.mean(wt_all)))
    tgt_idx = quantize_actions_np(act_all)
    return obs_all, tgt_idx, wt_all


def weighted_bc_loss(
    logits: torch.Tensor,
    target_idx: torch.Tensor,
    sample_weights: torch.Tensor,
    jump_pos_weight: float = 2.0,
) -> Tuple[torch.Tensor, float, float, float]:
    """Outcome-weighted 8-head cross-entropy with calibrated jump positive class weight."""
    l3 = logits[:, :15].reshape(-1, 5, 3)
    l2 = logits[:, 15:].reshape(-1, 3, 2)
    t3 = target_idx[:, :5]
    t2 = target_idx[:, 5:]

    # 5 ternary axes
    per_s_3 = F.cross_entropy(
        l3.reshape(-1, 3), t3.reshape(-1), reduction="none", label_smoothing=0.01
    ).reshape(-1, 5).sum(dim=-1)

    # 3 binary buttons (jump=0, boost=1, handbrake=2)
    jump_cw = torch.tensor([1.0, jump_pos_weight], dtype=logits.dtype, device=logits.device)
    l_jump = F.cross_entropy(l2[:, 0, :], t2[:, 0], weight=jump_cw, reduction="none")
    l_boost = F.cross_entropy(l2[:, 1, :], t2[:, 1], reduction="none", label_smoothing=0.01)
    l_hb = F.cross_entropy(l2[:, 2, :], t2[:, 2], reduction="none", label_smoothing=0.01)

    total_per_sample = per_s_3 + l_jump + l_boost + l_hb
    loss = (total_per_sample * sample_weights).mean()

    with torch.no_grad():
        p3 = l3.argmax(dim=-1)
        p2 = l2.argmax(dim=-1)
        all_c = torch.cat([p3 == t3, p2 == t2], dim=-1)
        head_acc = float(all_c.float().mean().item())
        exact_acc = float(all_c.all(dim=-1).float().mean().item())
        jmp_pos = (t2[:, 0] == 1)
        jmp_rec = float((p2[jmp_pos, 0] == 1).float().mean().item()) if jmp_pos.any() else 0.0
    return loss, head_acc, exact_acc, jmp_rec


def kickoff_check(bin_path: Path) -> str:
    dists = []
    tp = tn = bst = jmp = hb = 0
    with RLNNPolicy(bin_path) as pol, RLPhysicsWorld(1, MODE_SOCCAR) as w:
        for k in range(5):
            w.reset_kickoff(1, k)
            md = 1e9
            for _ in range(360):
                obs = w.build_obs(0)
                inp = pol.eval_input(obs)
                w.set_input(0, inp)
                w.step()
                tp += int(inp.throttle > 0)
                tn += int(inp.throttle < 0)
                bst += int(inp.boost)
                jmp += int(inp.jump)
                hb += int(inp.handbrake)
                d = float(obs[7]) * 6000.0
                if d < md:
                    md = d
            dists.append(int(md))
    return f"KO_dist={dists} thr(+/-)={tp}/{tn} boost={bst}/1800 jump={jmp} hb={hb}"


def main() -> int:
    p = argparse.ArgumentParser(description="Train Car-Local RLNN from human Match Data + League PPO.")
    p.add_argument("--data-dir", type=str, default="")
    p.add_argument("--packed-file", type=str, default="")
    p.add_argument("--actor-width", type=int, default=256)
    p.add_argument("--bc-epochs", type=int, default=40)
    p.add_argument("--bc-lr", type=float, default=1.5e-3)
    p.add_argument("--jump-pos-weight", type=float, default=2.0)
    p.add_argument("--tick-skip", type=int, default=4)
    p.add_argument("--max-episode-ticks", type=int, default=3600)
    p.add_argument("--critic-warmup", type=int, default=15)
    p.add_argument("--ppo-updates", type=int, default=600)
    p.add_argument("--ppo-minutes", type=float, default=10.0)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--ppo-lr", type=float, default=8e-5)
    p.add_argument("--ppo-lr-end", type=float, default=2e-5)
    p.add_argument("--ent-coef", type=float, default=0.001)
    p.add_argument("--ent-coef-end", type=float, default=0.0002)
    p.add_argument("--bc-kl-coef", type=float, default=0.025)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--w-goal", type=float, default=20.0)
    p.add_argument("--w-ball-vel-to-goal", type=float, default=0.08)
    p.add_argument("--w-touch", type=float, default=0.30)
    p.add_argument("--w-car-to-ball", type=float, default=0.012)
    p.add_argument("--w-boost-pickup", type=float, default=0.06)
    p.add_argument("--log-interval", type=int, default=15)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-bc-bin", type=str, default="artifacts/rl_policy_human_bc.bin")
    p.add_argument("--out-bin", type=str, default="artifacts/rl_policy_human_ppo.bin")
    p.add_argument("--out-best-bin", type=str, default="artifacts/rl_policy_human_best.bin")
    p.add_argument("--out-ckpt", type=str, default="artifacts/human_ppo_checkpoint.pt")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.packed_file:
        obs_np, tgt_np, wt_np = load_rlpk_xz(Path(args.packed_file), include_mirror=True)
        src_label = args.packed_file
    elif args.data_dir:
        obs_np, tgt_np, wt_np = load_match_data_dir(Path(args.data_dir), include_mirror=True)
        src_label = args.data_dir
    else:
        raise ValueError("Provide either --packed-file or --data-dir")
    n_total = obs_np.shape[0]
    print(
        f"[PlayerData BC] Loaded {n_total:,d} augmented samples (with L/R mirror) from {src_label} | "
        f"jump=1 rate={100.0*np.mean(tgt_np[:,5]==1):.1f}% boost=1 rate={100.0*np.mean(tgt_np[:,6]==1):.1f}%",
        flush=True,
    )

    agent = ActorCritic256(actor_width=args.actor_width, critic_width=256).to(device=device)
    obs_gpu = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
    tgt_gpu = torch.from_numpy(tgt_np).to(device=device, dtype=torch.int64)
    wt_gpu = torch.from_numpy(wt_np).to(device=device, dtype=torch.float32)

    opt = torch.optim.AdamW(agent.actor.parameters(), lr=args.bc_lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.bc_epochs, eta_min=5e-5)
    batch_size = 2048

    eval_opps = [("Gold", BOT_GOLD), ("Plat", BOT_PLATINUM), ("Diamond", BOT_DIAMOND), ("GC", BOT_GRANDCHAMP)]
    out_bc = Path(args.out_bc_bin)
    best_bc_score = -1e9
    best_bc_state = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}

    t0 = time.perf_counter()
    for ep in range(1, args.bc_epochs + 1):
        agent.actor.train()
        perm = torch.randperm(n_total, device=device)
        el = eh = ee = ej = 0.0
        nb = 0
        for s in range(0, n_total, batch_size):
            idx = perm[s : s + batch_size]
            # Tiny Gaussian obs jitter (sigma=0.005) prevents brittle memorization
            noisy_obs = obs_gpu[idx] + 0.005 * torch.randn_like(obs_gpu[idx])
            logits = agent.actor(noisy_obs)
            loss, hacc, eacc, jrec = weighted_bc_loss(
                logits, tgt_gpu[idx], wt_gpu[idx], jump_pos_weight=args.jump_pos_weight
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.0)
            opt.step()
            el += float(loss.item()); eh += hacc; ee += eacc; ej += jrec; nb += 1
        sched.step()

        if ep in (10, 20, 30, args.bc_epochs):
            export_rlnn_v1(agent.actor, out_bc)
            ev = eval_policy_vs_scripted(out_bc, eval_opps, episodes_per_opp=10, max_ticks=3600, decision_skip=1)
            ev_str, sc = _format_eval_results(ev)
            ko_str = kickoff_check(out_bc)
            mk = ""
            if sc > best_bc_score:
                best_bc_score = sc
                best_bc_state = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
                mk = " *BEST*"
            print(
                f"  [HumanBC ep={ep:2d}/{args.bc_epochs} {time.perf_counter()-t0:4.1f}s] "
                f"loss={el/nb:.3f} hAcc={100*eh/nb:.1f}% exact={100*ee/nb:.1f}% jmpRec={100*ej/nb:.1f}%\n"
                f"    EVAL@120Hz: {ev_str}{mk}\n"
                f"    {ko_str}",
                flush=True,
            )

    del obs_gpu, tgt_gpu, wt_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    agent.actor.load_state_dict(best_bc_state)
    export_rlnn_v1(agent.actor, out_bc)
    parity = verify_rlnn_parity(agent.actor, out_bc, tol=5e-5)
    print(f"[HumanBC DONE] saved {out_bc} (score={best_bc_score:+.1f}, parity={parity:.3e})", flush=True)

    if args.ppo_minutes > 0.0 and args.ppo_updates > 0:
        run_league_ppo(agent, device, args, best_bc_score)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
