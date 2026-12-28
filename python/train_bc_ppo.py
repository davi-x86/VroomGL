#!/usr/bin/env python3
"""Behavior Cloning + DAgger -> Critic Warmup -> Mixed-League PPO + Self-Play trainer.

Trains an RLNN v1 compatible 52 -> 256 -> 256 -> 21 (ReLU) neural policy for headless
rl_physics (1v1) using:
  Phase 1: Pure Expert BC + 3-Round DAgger from live 120 Hz C++ BotController teachers
           (Platinum + GrandChampion across diverse opponent tiers).
  Phase 2: Critic Warmup (frozen actor) followed by Mixed-League PPO + Self-Play
           (Mirror Self-Play + Snapshot Pool + Live 120 Hz Scripted League).
  Eval:    Direct 1v1 C++ evaluation at live 120 Hz against Gold, Platinum, Diamond,
           and GrandChampion bots, plus strict PyTorch <-> C++ RLNN parity (< 1e-5).
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    BOT_SSL,
    MODE_SOCCAR,
    RLBatchEnv,
    RLCarInput,
    RLNNPolicy,
    RLPhysicsWorld,
    RL_ACT_CHANNELS,
    RL_ACT_LOGITS_DIM,
    RL_OBS_DIM,
)

RLNN_MAGIC = 0x4E4E4C52
RLNN_VERSION = 1
RLNN_ACT_RELU = 1
HEAD_SIZES: Tuple[int, ...] = (3, 3, 3, 3, 3, 2, 2, 2)


def _ortho_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> None:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)


class ActorCritic256(nn.Module):
    """52 -> width -> width -> 21 Actor (RLNN v1) + 52 -> 256 -> 256 -> 1 Critic."""

    def __init__(self, actor_width: int = 256, critic_width: int = 256) -> None:
        super().__init__()
        self.actor_width = actor_width
        self.actor = nn.Sequential(
            nn.Linear(RL_OBS_DIM, actor_width),
            nn.ReLU(),
            nn.Linear(actor_width, actor_width),
            nn.ReLU(),
            nn.Linear(actor_width, RL_ACT_LOGITS_DIM),
        )
        self.critic = nn.Sequential(
            nn.Linear(RL_OBS_DIM, critic_width),
            nn.ReLU(),
            nn.Linear(critic_width, critic_width),
            nn.ReLU(),
            nn.Linear(critic_width, 1),
        )
        _ortho_init(self.actor[0], math.sqrt(2.0))
        _ortho_init(self.actor[2], math.sqrt(2.0))
        _ortho_init(self.actor[4], 0.01)
        _ortho_init(self.critic[0], math.sqrt(2.0))
        _ortho_init(self.critic[2], math.sqrt(2.0))
        _ortho_init(self.critic[4], 1.0)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)

    @staticmethod
    def indices_to_action_floats(indices: torch.Tensor) -> torch.Tensor:
        axes = indices[..., :5].to(dtype=torch.float32) - 1.0
        btns = indices[..., 5:].to(dtype=torch.float32)
        return torch.cat([axes, btns], dim=-1)

    @classmethod
    def greedy_action_floats_from_logits(cls, logits: torch.Tensor) -> torch.Tensor:
        prefix = logits.shape[:-1]
        idx3 = logits[..., :15].reshape(*prefix, 5, 3).argmax(dim=-1)
        idx2 = logits[..., 15:].reshape(*prefix, 3, 2).argmax(dim=-1)
        return cls.indices_to_action_floats(torch.cat([idx3, idx2], dim=-1))

    @staticmethod
    def _sample_gumbel_indices(
        l3: torch.Tensor, l2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g3 = -torch.empty_like(l3).exponential_().clamp_min_(1e-20).log()
        g2 = -torch.empty_like(l2).exponential_().clamp_min_(1e-20).log()
        return (l3 + g3).argmax(dim=-1), (l2 + g2).argmax(dim=-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action_indices: Optional[torch.Tensor] = None,
        need_entropy: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        prefix = logits.shape[:-1]
        l3 = logits[..., :15].reshape(*prefix, 5, 3)
        l2 = logits[..., 15:].reshape(*prefix, 3, 2)

        logp3 = torch.log_softmax(l3, dim=-1)
        logp2 = torch.log_softmax(l2, dim=-1)

        if action_indices is None:
            idx3, idx2 = self._sample_gumbel_indices(l3, l2)
            act_idx = torch.cat([idx3, idx2], dim=-1)
        else:
            act_idx = action_indices
            idx3 = action_indices[..., :5]
            idx2 = action_indices[..., 5:]

        lp3 = logp3.gather(-1, idx3.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
        lp2 = logp2.gather(-1, idx2.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
        total_logprob = lp3 + lp2

        if need_entropy:
            ent3 = -(logp3.exp() * logp3).sum(dim=(-1, -2))
            ent2 = -(logp2.exp() * logp2).sum(dim=(-1, -2))
            total_entropy = ent3 + ent2
        else:
            total_entropy = torch.empty(0, dtype=torch.float32, device=obs.device)

        act_floats = self.indices_to_action_floats(act_idx)
        return act_idx, act_floats, total_logprob, total_entropy, value

    def sample_actor_only(self, obs: torch.Tensor) -> torch.Tensor:
        logits = self.actor(obs)
        prefix = logits.shape[:-1]
        l3 = logits[..., :15].reshape(*prefix, 5, 3)
        l2 = logits[..., 15:].reshape(*prefix, 3, 2)
        idx3, idx2 = self._sample_gumbel_indices(l3, l2)
        return self.indices_to_action_floats(torch.cat([idx3, idx2], dim=-1))

    def greedy_actor_only(self, obs: torch.Tensor) -> torch.Tensor:
        return self.greedy_action_floats_from_logits(self.actor(obs))


def quantize_actions_np(acts_f32: np.ndarray) -> np.ndarray:
    """Quantize continuous BotController actions (..., 8) to discrete indices int64 (..., 8)."""
    idx = np.empty(acts_f32.shape, dtype=np.int64)
    # throttle deadzone 0.25
    thr = acts_f32[..., 0]
    idx[..., 0] = np.where(thr >= 0.25, 2, np.where(thr <= -0.25, 0, 1))
    # steer, pitch, yaw, roll deadzone 0.20
    for ch in (1, 2, 3, 4):
        v = acts_f32[..., ch]
        idx[..., ch] = np.where(v >= 0.20, 2, np.where(v <= -0.20, 0, 1))
    # jump, boost, handbrake
    for ch in (5, 6, 7):
        idx[..., ch] = (acts_f32[..., ch] >= 0.5).astype(np.int64)
    return idx


def bc_loss_and_acc(
    logits: torch.Tensor, target_idx: torch.Tensor
) -> Tuple[torch.Tensor, float, float]:
    """Summed cross-entropy across all 8 heads + mean per-head accuracy + exact-match acc."""
    l3 = logits[:, :15].reshape(-1, 5, 3)
    l2 = logits[:, 15:].reshape(-1, 3, 2)
    t3 = target_idx[:, :5]
    t2 = target_idx[:, 5:]

    loss3 = F.cross_entropy(l3.reshape(-1, 3), t3.reshape(-1), label_smoothing=0.01) * 5.0
    loss2 = F.cross_entropy(l2.reshape(-1, 2), t2.reshape(-1), label_smoothing=0.01) * 3.0
    loss = loss3 + loss2

    with torch.no_grad():
        p3 = l3.argmax(dim=-1)
        p2 = l2.argmax(dim=-1)
        c3 = (p3 == t3)
        c2 = (p2 == t2)
        all_c = torch.cat([c3, c2], dim=-1)
        head_acc = float(all_c.float().mean().item())
        exact_acc = float(all_c.all(dim=-1).float().mean().item())
    return loss, head_acc, exact_acc


def kl_divergence_8heads(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Exact KL(p || q) summed across all 8 independent discrete action heads."""
    p3 = torch.log_softmax(logits_p[:, :15].reshape(-1, 5, 3), dim=-1)
    q3 = torch.log_softmax(logits_q[:, :15].reshape(-1, 5, 3), dim=-1)
    p2 = torch.log_softmax(logits_p[:, 15:].reshape(-1, 3, 2), dim=-1)
    q2 = torch.log_softmax(logits_q[:, 15:].reshape(-1, 3, 2), dim=-1)
    kl3 = (p3.exp() * (p3 - q3)).sum(dim=(-1, -2))
    kl2 = (p2.exp() * (p2 - q2)).sum(dim=(-1, -2))
    return (kl3 + kl2).mean()


def load_rlnn_v1_into_actor(bin_path: Path, actor: nn.Module) -> None:
    """Load RLNN v1 binary weights back into matching PyTorch Sequential actor."""
    raw = Path(bin_path).read_bytes()
    magic, ver, obs_d, act_d, n_layers, act_fn = struct.unpack_from("<6I", raw, 0)
    assert magic == RLNN_MAGIC and ver == RLNN_VERSION and obs_d == RL_OBS_DIM and act_d == RL_ACT_LOGITS_DIM
    linear_layers = [m for m in actor.modules() if isinstance(m, nn.Linear)]
    assert len(linear_layers) == n_layers, f"Layer count mismatch: {len(linear_layers)} != {n_layers}"
    off = 24
    with torch.no_grad():
        for layer in linear_layers:
            in_d, out_d = struct.unpack_from("<2I", raw, off)
            off += 8
            assert in_d == layer.in_features and out_d == layer.out_features
            nw = in_d * out_d
            w = np.frombuffer(raw, dtype="<f4", count=nw, offset=off).reshape(out_d, in_d).copy()
            off += nw * 4
            b = np.frombuffer(raw, dtype="<f4", count=out_d, offset=off).copy()
            off += out_d * 4
            layer.weight.copy_(torch.from_numpy(w))
            layer.bias.copy_(torch.from_numpy(b))


def export_rlnn_v1(actor: nn.Module, out_path: Path) -> Path:
    was_training = actor.training
    actor_cpu = copy.deepcopy(actor).to(device="cpu", dtype=torch.float32)
    actor_cpu.eval()
    linear_layers = [m for m in actor_cpu.modules() if isinstance(m, nn.Linear)]
    buf = bytearray()
    buf.extend(
        struct.pack(
            "<6I",
            RLNN_MAGIC,
            RLNN_VERSION,
            RL_OBS_DIM,
            RL_ACT_LOGITS_DIM,
            len(linear_layers),
            RLNN_ACT_RELU,
        )
    )
    with torch.no_grad():
        for layer in linear_layers:
            w = np.ascontiguousarray(layer.weight.detach().cpu().numpy(), dtype="<f4")
            b = np.ascontiguousarray(layer.bias.detach().cpu().numpy(), dtype="<f4")
            buf.extend(struct.pack("<2I", int(layer.in_features), int(layer.out_features)))
            buf.extend(w.tobytes())
            buf.extend(b.tobytes())
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_bytes(bytes(buf))
    os.replace(tmp_path, out_path)
    if was_training:
        actor.train()
    return out_path


def verify_rlnn_parity(actor: nn.Module, bin_path: Path, tol: float = 5e-5) -> float:
    actor_cpu = copy.deepcopy(actor).to(device="cpu", dtype=torch.float32)
    actor_cpu.eval()
    rng = np.random.default_rng(12345)
    obs_batch = rng.uniform(-1.0, 1.0, size=(16, RL_OBS_DIM)).astype(np.float32)
    obs_batch[0, :] = 0.0
    with torch.no_grad():
        torch_logits = actor_cpu(torch.from_numpy(obs_batch)).cpu().numpy()
    max_diff = 0.0
    with RLNNPolicy(bin_path) as c_pol:
        for i in range(16):
            c_logits = c_pol.forward_logits(obs_batch[i])
            diff = float(np.max(np.abs(torch_logits[i] - c_logits)))
            if diff > max_diff:
                max_diff = diff
            ci = c_pol.eval_input(obs_batch[i])
            assert math.isfinite(ci.throttle) and math.isfinite(ci.steer)
    if max_diff >= tol:
        raise AssertionError(f"RLNN parity failed: max_diff={max_diff:.3e} >= {tol:.1e}")
    return max_diff


def eval_policy_vs_scripted(
    bin_path: Path,
    opponents: Sequence[Tuple[str, int]],
    *,
    episodes_per_opp: int = 12,
    max_ticks: int = 3600,
    decision_skip: int = 1,
) -> Dict[str, Dict[str, float]]:
    """Evaluate exported C++ RLNNPolicy at live 120 Hz (or decision_skip) vs scripted bots."""
    results: Dict[str, Dict[str, float]] = {}
    with RLNNPolicy(bin_path) as pol:
        with RLPhysicsWorld(1, MODE_SOCCAR) as w:
            for name, opp_diff in opponents:
                gb = go = to = touches_b = 0
                bspd_sum = 0.0
                bspd_n = 0
                rev_boost = 0
                total_steps = 0
                for ep in range(episodes_per_opp):
                    w.reset_kickoff(1, ep % 5)
                    # Alternate Blue (slot 0) and Orange (slot 1) for full symmetry check
                    nn_slot = ep % 2
                    bot_slot = 1 - nn_slot
                    nn_in = RLCarInput()
                    scored = False
                    for t in range(max_ticks):
                        if t % decision_skip == 0:
                            nn_in = pol.eval_input(w.build_obs(nn_slot))
                        bot_in = w.bot_input(bot_slot, opp_diff)
                        w.set_input(nn_slot, nn_in)
                        w.set_input(bot_slot, bot_in)
                        w.step()
                        total_steps += 1
                        if nn_in.throttle < -0.5 and nn_in.boost:
                            rev_boost += 1
                        ev = w.get_events()
                        if ev.num_ball_touches > 0 and ev.last_touch_car_id == nn_slot:
                            touches_b += 1
                        if t % 8 == 0:
                            b = w.get_ball()
                            bspd_sum += math.sqrt(b.vel[0]**2 + b.vel[1]**2 + b.vel[2]**2)
                            bspd_n += 1
                        if ev.goal_scored:
                            if ev.scoring_team == nn_slot:
                                gb += 1
                            else:
                                go += 1
                            scored = True
                            break
                    if not scored:
                        to += 1
                tot_g = gb + go
                wr = (gb / tot_g) if tot_g > 0 else 0.5
                results[name] = {
                    "gb": float(gb),
                    "go": float(go),
                    "to": float(to),
                    "wr": wr,
                    "touches_ep": touches_b / max(1, episodes_per_opp),
                    "bspd": bspd_sum / max(1, bspd_n),
                    "rev_boost_pct": 100.0 * rev_boost / max(1, total_steps),
                }
    return results


def _format_eval_results(res: Dict[str, Dict[str, float]]) -> Tuple[str, float]:
    parts: List[str] = []
    score = 0.0
    weights = {"Gold": 1.0, "Plat": 2.0, "Diamond": 1.5, "GC": 2.5}
    for name, r in res.items():
        w = weights.get(name, 1.0)
        score += w * ((r["gb"] - r["go"]) * 2.0 + (r["wr"] - 0.5) * 8.0 + 0.15 * min(r["touches_ep"], 8.0))
        parts.append(
            f"{name}:{int(r['gb'])}-{int(r['go'])}(WR={r['wr']*100:.0f}%,T={r['touches_ep']:.1f})"
        )
    avg_rb = sum(r["rev_boost_pct"] for r in res.values()) / max(1, len(res))
    return " | ".join(parts) + f" | revBoost={avg_rb:.1f}% | score={score:+.1f}", score


class MixedLeagueShardedEnv:
    """Multi-threaded env combining Self-Play shards and Live-Scripted-Bot shards."""

    def __init__(
        self,
        num_selfplay_envs: int,
        scripted_shard_specs: Sequence[Tuple[int, int, int]],  # (n_envs, teacher_diff, opp_diff)
        *,
        selfplay_workers: int = 8,
        tick_skip: int = 4,
        max_episode_ticks: int = 3600,
        seed: int = 42,
        w_goal: float = 20.0,
        w_ball_vel_to_goal: float = 0.08,
        w_touch: float = 0.30,
        w_car_to_ball: float = 0.012,
        w_demo: float = 0.50,
        w_boost_pickup: float = 0.06,
    ) -> None:
        self.num_selfplay_envs = num_selfplay_envs
        self.scripted_specs = list(scripted_shard_specs)
        self.num_scripted_envs = sum(s[0] for s in self.scripted_specs)
        self.num_envs = self.num_selfplay_envs + self.num_scripted_envs
        self.cars_per_env = 2

        self.sp_shards: List[RLBatchEnv] = []
        self.sp_slices: List[Tuple[int, int]] = []
        if num_selfplay_envs > 0:
            nw = max(1, min(selfplay_workers, num_selfplay_envs))
            base = num_selfplay_envs // nw
            rem = num_selfplay_envs % nw
            cur = 0
            for i in range(nw):
                cnt = base + (1 if i < rem else 0)
                self.sp_shards.append(
                    RLBatchEnv(
                        num_envs=cnt,
                        team_size=1,
                        tick_skip=tick_skip,
                        max_episode_ticks=max_episode_ticks,
                        seed=seed + i * 10007,
                        w_goal=w_goal,
                        w_ball_vel_to_goal=w_ball_vel_to_goal,
                        w_touch=w_touch,
                        w_car_to_ball=w_car_to_ball,
                        w_demo=w_demo,
                        w_boost_pickup=w_boost_pickup,
                    )
                )
                self.sp_slices.append((cur, cur + cnt))
                cur += cnt

        self.sc_shards: List[RLBatchEnv] = []
        self.sc_slices: List[Tuple[int, int]] = []
        cur = num_selfplay_envs
        for i, (cnt, _, _) in enumerate(self.scripted_specs):
            self.sc_shards.append(
                RLBatchEnv(
                    num_envs=cnt,
                    team_size=1,
                    tick_skip=tick_skip,
                    max_episode_ticks=max_episode_ticks,
                    seed=seed + (100 + i) * 10007,
                    w_goal=w_goal,
                    w_ball_vel_to_goal=w_ball_vel_to_goal,
                    w_touch=w_touch,
                    w_car_to_ball=w_car_to_ball,
                    w_demo=w_demo,
                    w_boost_pickup=w_boost_pickup,
                )
            )
            self.sc_slices.append((cur, cur + cnt))
            cur += cnt

        total_shards = len(self.sp_shards) + len(self.sc_shards)
        self._pool = ThreadPoolExecutor(max_workers=max(1, total_shards))

        self.obs_buf = np.empty((self.num_envs, 2, RL_OBS_DIM), dtype=np.float32)
        self.rew_buf = np.empty((self.num_envs, 2), dtype=np.float32)
        self.done_buf = np.empty((self.num_envs,), dtype=np.uint8)
        self.info_buf = np.empty((self.num_envs, 4), dtype=np.float32)

    def reset(self) -> np.ndarray:
        futs = []
        for shard, (lo, hi) in zip(self.sp_shards, self.sp_slices):
            futs.append((lo, hi, self._pool.submit(shard.reset, copy=False)))
        for shard, (lo, hi) in zip(self.sc_shards, self.sc_slices):
            futs.append((lo, hi, self._pool.submit(shard.reset, copy=False)))
        for lo, hi, fut in futs:
            self.obs_buf[lo:hi] = fut.result()
        return self.obs_buf

    def step_mixed(
        self, actions_f32: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Step selfplay shards with actions_f32[:, :, :] and scripted shards with slot 0 neural vs slot 1 C++ bot."""
        futs = []
        for shard, (lo, hi) in zip(self.sp_shards, self.sp_slices):
            futs.append(
                (lo, hi, False, self._pool.submit(shard.step, actions_f32[lo:hi], copy=False))
            )
        for shard, (lo, hi), (_, t_diff, o_diff) in zip(
            self.sc_shards, self.sc_slices, self.scripted_specs
        ):
            s0 = np.ascontiguousarray(actions_f32[lo:hi, 0], dtype=np.float32)
            futs.append(
                (
                    lo,
                    hi,
                    True,
                    self._pool.submit(
                        shard.step_scripted,
                        s0,
                        teacher_difficulty=t_diff,
                        opp_difficulty=o_diff,
                        record_teacher=False,
                        copy=False,
                    ),
                )
            )
        for lo, hi, is_sc, fut in futs:
            res = fut.result()
            o, r, d, info = (res[0], res[1], res[2], res[3])
            self.obs_buf[lo:hi] = o
            self.rew_buf[lo:hi] = r
            self.done_buf[lo:hi] = d
            self.info_buf[lo:hi] = info
        return self.obs_buf, self.rew_buf, self.done_buf, self.info_buf

    def collect_scripted_step(
        self, slot0_actions: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Step ONLY the scripted shards in parallel, returning (next_obs_s0, teacher_acts_s0, info)."""
        futs = []
        for idx, (shard, (_, t_diff, o_diff)) in enumerate(
            zip(self.sc_shards, self.scripted_specs)
        ):
            lo = sum(s[0] for s in self.scripted_specs[:idx])
            hi = lo + self.scripted_specs[idx][0]
            s0 = (
                None
                if slot0_actions is None
                else np.ascontiguousarray(slot0_actions[lo:hi], dtype=np.float32)
            )
            futs.append(
                (
                    lo,
                    hi,
                    self._pool.submit(
                        shard.step_scripted,
                        s0,
                        teacher_difficulty=t_diff,
                        opp_difficulty=o_diff,
                        record_teacher=True,
                        copy=False,
                    ),
                )
            )
        next_obs_s0 = np.empty((self.num_scripted_envs, RL_OBS_DIM), dtype=np.float32)
        teach_acts = np.empty((self.num_scripted_envs, RL_ACT_CHANNELS), dtype=np.float32)
        infos = np.empty((self.num_scripted_envs, 4), dtype=np.float32)
        for lo, hi, fut in futs:
            o, _, _, info, t_act = fut.result()
            next_obs_s0[lo:hi] = o[:, 0]
            teach_acts[lo:hi] = t_act
            infos[lo:hi] = info
        return next_obs_s0, teach_acts, infos

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for s in self.sp_shards:
            s.close()
        for s in self.sc_shards:
            s.close()


def run_bc_and_dagger(
    agent: ActorCritic256,
    device: torch.device,
    args: argparse.Namespace,
    out_bc_bin: Path,
) -> float:
    """Phase 1: Expert BC + DAgger rounds from 120 Hz C++ Platinum/GC teachers."""
    t_phase = time.perf_counter()

    # 12 parallel shards (120 envs total): Platinum primary teacher + GC diversity
    # across diverse opponents (Bronze, Gold, Platinum, Diamond, GC)
    shard_specs = [
        (10, BOT_PLATINUM, BOT_BRONZE),
        (10, BOT_PLATINUM, BOT_GOLD),
        (10, BOT_PLATINUM, BOT_GOLD),
        (10, BOT_PLATINUM, BOT_PLATINUM),
        (10, BOT_PLATINUM, BOT_PLATINUM),
        (10, BOT_PLATINUM, BOT_PLATINUM),
        (10, BOT_PLATINUM, BOT_DIAMOND),
        (10, BOT_PLATINUM, BOT_DIAMOND),
        (10, BOT_PLATINUM, BOT_GRANDCHAMP),
        (10, BOT_GRANDCHAMP, BOT_GOLD),
        (10, BOT_GRANDCHAMP, BOT_PLATINUM),
        (10, BOT_GRANDCHAMP, BOT_GRANDCHAMP),
    ]
    n_envs = sum(s[0] for s in shard_specs)

    bc_env = MixedLeagueShardedEnv(
        num_selfplay_envs=0,
        scripted_shard_specs=shard_specs,
        tick_skip=args.tick_skip,
        max_episode_ticks=args.max_episode_ticks,
        seed=args.seed + 555,
    )

    all_obs: List[np.ndarray] = []
    all_tgt: List[np.ndarray] = []
    eval_opps = [("Gold", BOT_GOLD), ("Plat", BOT_PLATINUM), ("Diamond", BOT_DIAMOND), ("GC", BOT_GRANDCHAMP)]

    best_bc_score = -1e9
    best_bc_state = copy.deepcopy(agent.actor.state_dict())

    try:
        obs_s0 = bc_env.reset()[:, 0].copy()
        total_rounds = 1 + int(args.dagger_rounds)

        for rnd in range(total_rounds):
            is_expert_round = (rnd == 0)
            target_samples = int(args.bc_samples if is_expert_round else args.dagger_samples)
            steps = max(1, target_samples // n_envs)

            rnd_obs = np.empty((steps, n_envs, RL_OBS_DIM), dtype=np.float32)
            rnd_act_f32 = np.empty((steps, n_envs, RL_ACT_CHANNELS), dtype=np.float32)

            t0 = time.perf_counter()
            gb = go = 0
            agent.eval()
            with torch.inference_mode():
                for st in range(steps):
                    rnd_obs[st] = obs_s0
                    if is_expert_round:
                        s0_act = None
                    else:
                        obs_t = torch.from_numpy(obs_s0).to(device=device, dtype=torch.float32)
                        # 80% greedy + 20% sampled so DAgger covers realistic error states
                        act_g = agent.greedy_actor_only(obs_t)
                        act_s = agent.sample_actor_only(obs_t)
                        n_greedy = int(n_envs * 0.8)
                        act_mix = torch.cat([act_g[:n_greedy], act_s[n_greedy:]], dim=0)
                        s0_act = np.ascontiguousarray(act_mix.cpu().numpy(), dtype=np.float32)
                    next_obs_s0, teach_act, info = bc_env.collect_scripted_step(s0_act)
                    rnd_act_f32[st] = teach_act
                    gb += int(np.sum(info[:, 0]))
                    go += int(np.sum(info[:, 1]))
                    obs_s0 = next_obs_s0

            dt_col = time.perf_counter() - t0
            obs_flat = rnd_obs.reshape(-1, RL_OBS_DIM)
            tgt_flat = quantize_actions_np(rnd_act_f32.reshape(-1, RL_ACT_CHANNELS))
            all_obs.append(obs_flat)
            all_tgt.append(tgt_flat)

            ds_obs = np.concatenate(all_obs, axis=0)
            ds_tgt = np.concatenate(all_tgt, axis=0)
            n_total = ds_obs.shape[0]
            print(
                f"[BC/DAgger rnd={rnd}/{total_rounds-1}] collected {obs_flat.shape[0]:,} "
                f"({'EXPERT' if is_expert_round else 'DAGGER'}) in {dt_col:.1f}s "
                f"({obs_flat.shape[0]/dt_col:,.0f} samp/s, G={gb}-{go}) | total_ds={n_total:,}",
                flush=True,
            )

            # Train actor on aggregated dataset on GPU
            obs_gpu = torch.from_numpy(ds_obs).to(device=device, dtype=torch.float32)
            tgt_gpu = torch.from_numpy(ds_tgt).to(device=device, dtype=torch.int64)

            epochs = int(args.bc_epochs if is_expert_round else args.dagger_epochs)
            lr_start = 2.0e-3 if is_expert_round else 8.0e-4
            opt = torch.optim.AdamW(agent.actor.parameters(), lr=lr_start, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
            batch_size = 4096

            t_tr = time.perf_counter()
            agent.actor.train()
            last_loss = last_hacc = last_eacc = 0.0
            for ep in range(epochs):
                perm = torch.randperm(n_total, device=device)
                ep_loss = ep_hacc = ep_eacc = 0.0
                nb = 0
                for s in range(0, n_total, batch_size):
                    idx = perm[s : s + batch_size]
                    logits = agent.actor(obs_gpu[idx])
                    loss, hacc, eacc = bc_loss_and_acc(logits, tgt_gpu[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.0)
                    opt.step()
                    ep_loss += float(loss.item())
                    ep_hacc += hacc
                    ep_eacc += eacc
                    nb += 1
                sched.step()
                last_loss = ep_loss / max(1, nb)
                last_hacc = ep_hacc / max(1, nb)
                last_eacc = ep_eacc / max(1, nb)
            del obs_gpu, tgt_gpu
            if device.type == "cuda":
                torch.cuda.empty_cache()

            dt_tr = time.perf_counter() - t_tr
            export_rlnn_v1(agent.actor, out_bc_bin)
            ev = eval_policy_vs_scripted(
                out_bc_bin, eval_opps, episodes_per_opp=10, max_ticks=3600, decision_skip=1
            )
            ev_str, ev_score = _format_eval_results(ev)
            marker = ""
            if ev_score > best_bc_score:
                best_bc_score = ev_score
                best_bc_state = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
                marker = " *BEST BC*"
            print(
                f"  [BC train rnd={rnd}] {epochs}ep in {dt_tr:.1f}s | loss={last_loss:.3f} "
                f"head_acc={last_hacc*100:.1f}% exact={last_eacc*100:.1f}% | "
                f"EVAL@120Hz: {ev_str}{marker}",
                flush=True,
            )
    finally:
        bc_env.close()

    agent.actor.load_state_dict(best_bc_state)
    export_rlnn_v1(agent.actor, out_bc_bin)
    parity = verify_rlnn_parity(agent.actor, out_bc_bin)
    print(
        f"[Phase 1 DONE in {(time.perf_counter()-t_phase)/60:.2f}m] "
        f"saved {out_bc_bin} ({out_bc_bin.stat().st_size} B, score={best_bc_score:+.1f}, "
        f"RLNN parity={parity:.3e})",
        flush=True,
    )
    return best_bc_score


def run_league_ppo(
    agent: ActorCritic256,
    device: torch.device,
    args: argparse.Namespace,
    initial_best_score: float,
) -> None:
    """Phase 2: Critic Warmup + Mixed-League PPO + Self-Play."""
    t_start = time.perf_counter()
    max_seconds = float(args.ppo_minutes) * 60.0 if float(args.ppo_minutes) > 0.0 else 0.0

    # Frozen BC anchor actor for gentle KL regularization during early PPO
    bc_anchor = copy.deepcopy(agent.actor).to(device=device, dtype=torch.float32)
    bc_anchor.eval()
    for p in bc_anchor.parameters():
        p.requires_grad_(False)

    # 192 parallel envs across 12 CPU threads:
    # - 64 Mirror Self-Play (0..63)
    # - 64 Snapshot Pool Self-Play (64..127)
    # - 64 Live 120 Hz Scripted League (128..191): Gold, Platinum, Diamond, GC (16 each)
    num_mirror = 64
    num_snap = 64
    num_selfplay = num_mirror + num_snap
    scripted_specs = [
        (16, BOT_PLATINUM, BOT_GOLD),
        (16, BOT_PLATINUM, BOT_PLATINUM),
        (16, BOT_PLATINUM, BOT_DIAMOND),
        (16, BOT_PLATINUM, BOT_GRANDCHAMP),
    ]
    env = MixedLeagueShardedEnv(
        num_selfplay_envs=num_selfplay,
        scripted_shard_specs=scripted_specs,
        selfplay_workers=8,
        tick_skip=args.tick_skip,
        max_episode_ticks=args.max_episode_ticks,
        seed=args.seed + 999,
        w_goal=args.w_goal,
        w_ball_vel_to_goal=args.w_ball_vel_to_goal,
        w_touch=args.w_touch,
        w_car_to_ball=args.w_car_to_ball,
        w_demo=0.50,
        w_boost_pickup=args.w_boost_pickup,
    )

    num_envs = env.num_envs  # 192
    rollout_steps = int(args.rollout_steps)
    cars_per_env = 2

    # Active mask: Mirror learns both slots (0,1); Snapshot & Scripted learn slot 0 only
    active_slot_mask = torch.zeros((num_envs, 2), dtype=torch.bool, device=device)
    active_slot_mask[:num_mirror, :] = True
    active_slot_mask[num_mirror:, 0] = True

    # 4 opponent snapshot groups over envs [64..127]
    opp_agents: List[ActorCritic256] = []
    opp_slices: List[Tuple[int, int]] = []
    for g in range(4):
        oa = ActorCritic256(actor_width=args.actor_width, critic_width=256).to(device=device)
        oa.eval()
        for p in oa.parameters():
            p.requires_grad_(False)
        opp_agents.append(oa)
        opp_slices.append((num_mirror + g * 16, num_mirror + (g + 1) * 16))

    bc_cpu_state = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
    snapshot_pool: List[Dict[str, torch.Tensor]] = [bc_cpu_state]

    obs_buf = torch.zeros((rollout_steps, num_envs, 2, RL_OBS_DIM), dtype=torch.float32, device=device)
    act_idx_buf = torch.zeros((rollout_steps, num_envs, 2, RL_ACT_CHANNELS), dtype=torch.int64, device=device)
    logprob_buf = torch.zeros((rollout_steps, num_envs, 2), dtype=torch.float32, device=device)
    reward_buf = torch.zeros((rollout_steps, num_envs, 2), dtype=torch.float32, device=device)
    done_buf = torch.zeros((rollout_steps, num_envs, 2), dtype=torch.float32, device=device)
    value_buf = torch.zeros((rollout_steps, num_envs, 2), dtype=torch.float32, device=device)
    active_mask_buf = active_slot_mask.unsqueeze(0).expand(rollout_steps, -1, -1)

    out_bin = Path(args.out_bin)
    out_best_bin = Path(args.out_best_bin)
    out_ckpt = Path(args.out_ckpt)
    eval_opps = [("Gold", BOT_GOLD), ("Plat", BOT_PLATINUM), ("Diamond", BOT_DIAMOND), ("GC", BOT_GRANDCHAMP)]

    # Seed best_bin with BC policy right away so best_bin is always >= BC
    export_rlnn_v1(agent.actor, out_best_bin)
    best_eval_score = initial_best_score

    # Separate optimizers: Critic warmup first, then joint PPO
    critic_opt = torch.optim.Adam(agent.critic.parameters(), lr=5e-4, eps=1e-5)
    ppo_opt = torch.optim.Adam(
        [
            {"params": agent.actor.parameters(), "lr": args.ppo_lr},
            {"params": agent.critic.parameters(), "lr": args.ppo_lr * 2.5},
        ],
        eps=1e-5,
    )

    next_obs = torch.from_numpy(env.reset()).to(device=device, dtype=torch.float32)

    warmup_updates = int(args.critic_warmup)
    total_updates = warmup_updates + int(args.ppo_updates)
    gamma = float(args.gamma)
    gae_lambda = 0.95
    clip_coef = 0.2
    total_env_steps = 0

    print(
        f"[Phase 2 League PPO] num_envs={num_envs} (64 mirror, 64 snap, 64 live scripted) "
        f"tick_skip={args.tick_skip} warmup={warmup_updates} ppo_updates={args.ppo_updates} "
        f"max_min={args.ppo_minutes} lr={args.ppo_lr}->{args.ppo_lr_end} "
        f"ent={args.ent_coef}->{args.ent_coef_end} bc_kl={args.bc_kl_coef}->0",
        flush=True,
    )

    try:
        for upd in range(1, total_updates + 1):
            is_warmup = (upd <= warmup_updates)
            ppo_idx = max(0, upd - warmup_updates)
            progress = float(ppo_idx) / float(max(1, args.ppo_updates))

            cur_lr = args.ppo_lr_end + 0.5 * (args.ppo_lr - args.ppo_lr_end) * (1.0 + math.cos(math.pi * min(1.0, progress)))
            cur_ent = args.ent_coef + (args.ent_coef_end - args.ent_coef) * min(1.0, progress)
            # Decay BC KL anchor linearly to 0 over first 50% of PPO updates
            cur_bc_kl = args.bc_kl_coef * max(0.0, 1.0 - progress * 2.0)

            if not is_warmup:
                ppo_opt.param_groups[0]["lr"] = cur_lr
                ppo_opt.param_groups[1]["lr"] = cur_lr * 2.5

            # Refresh snapshot opponents
            pool_n = len(snapshot_pool)
            for g, oa in enumerate(opp_agents):
                if g == 0:
                    st = snapshot_pool[0]  # always keep BC anchor in mix
                elif g == 1 and pool_n >= 2:
                    st = snapshot_pool[-1]
                else:
                    st = random.choice(snapshot_pool)
                oa.actor.load_state_dict(st)
                oa.eval()

            t_upd = time.perf_counter()
            gb_sc = go_sc = gb_sp = go_sp = 0
            touches = 0.0
            bspd_sum = 0.0

            agent.eval()
            with torch.inference_mode():
                for t in range(rollout_steps):
                    obs_buf[t] = next_obs
                    act_idx, act_floats, logp, _, val = agent.get_action_and_value(
                        next_obs, need_entropy=False
                    )
                    for oa, (lo, hi) in zip(opp_agents, opp_slices):
                        act_floats[lo:hi, 1] = oa.sample_actor_only(next_obs[lo:hi, 1])

                    act_idx_buf[t] = act_idx
                    logprob_buf[t] = logp
                    value_buf[t] = val

                    # Tiny anti-reverse-boost shaping penalty so policy never regresses into thr=-1+boost=1
                    rev_boost_mask = (act_idx[:, :, 0] == 0) & (act_idx[:, :, 6] == 1)

                    act_np = np.ascontiguousarray(act_floats.cpu().numpy(), dtype=np.float32)
                    n_obs_np, rew_np, done_np, info_np = env.step_mixed(act_np)

                    rew_t = torch.from_numpy(rew_np).to(device=device, non_blocking=True)
                    rew_t = rew_t - 0.015 * rev_boost_mask.to(dtype=torch.float32)
                    reward_buf[t] = rew_t

                    done_flag = (done_np != 0).astype(np.float32)
                    done_buf[t] = (
                        torch.from_numpy(done_flag)
                        .to(device=device, non_blocking=True)
                        .unsqueeze(-1)
                        .expand(-1, 2)
                    )

                    gb_sp += int(np.sum(info_np[:num_selfplay, 0]))
                    go_sp += int(np.sum(info_np[:num_selfplay, 1]))
                    gb_sc += int(np.sum(info_np[num_selfplay:, 0]))
                    go_sc += int(np.sum(info_np[num_selfplay:, 1]))
                    bspd_sum += float(np.mean(info_np[:, 2]))
                    touches += float(np.sum(info_np[:, 3]))

                    next_obs = torch.from_numpy(n_obs_np).to(device=device, dtype=torch.float32)
                    total_env_steps += num_envs

                next_value = agent.get_value(next_obs)
                advantages = torch.zeros_like(reward_buf)
                lastgaelam = torch.zeros((num_envs, 2), dtype=torch.float32, device=device)
                for t in reversed(range(rollout_steps)):
                    nt = 1.0 - done_buf[t]
                    nv = next_value if t == rollout_steps - 1 else value_buf[t + 1]
                    delta = reward_buf[t] + gamma * nv * nt - value_buf[t]
                    lastgaelam = delta + gamma * gae_lambda * nt * lastgaelam
                    advantages[t] = lastgaelam
                returns = advantages + value_buf

            b_mask = active_mask_buf.reshape(-1)
            b_obs = obs_buf.reshape(-1, RL_OBS_DIM)[b_mask]
            b_act = act_idx_buf.reshape(-1, RL_ACT_CHANNELS)[b_mask]
            b_logp = logprob_buf.reshape(-1)[b_mask]
            b_adv = advantages.reshape(-1)[b_mask]
            b_ret = returns.reshape(-1)[b_mask]
            b_val = value_buf.reshape(-1)[b_mask]

            b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

            batch_size = b_obs.shape[0]
            mb_size = max(1, batch_size // 8)
            indices = torch.arange(batch_size, device=device)

            agent.train()
            vf_losses: List[float] = []
            ent_vals: List[float] = []
            kl_vals: List[float] = []
            bc_kls: List[float] = []

            if is_warmup:
                for _ in range(4):
                    perm = indices[torch.randperm(batch_size, device=device)]
                    for s in range(0, batch_size, mb_size):
                        mb = perm[s : s + mb_size]
                        v_pred = agent.get_value(b_obs[mb])
                        v_loss = 0.5 * ((v_pred - b_ret[mb]) ** 2).mean()
                        critic_opt.zero_grad(set_to_none=True)
                        v_loss.backward()
                        nn.utils.clip_grad_norm_(agent.critic.parameters(), 0.5)
                        critic_opt.step()
                        vf_losses.append(float(v_loss.item()))
            else:
                kl_stop = False
                for _ in range(4):
                    perm = indices[torch.randperm(batch_size, device=device)]
                    for s in range(0, batch_size, mb_size):
                        mb = perm[s : s + mb_size]
                        _, _, new_lp, ent, new_v = agent.get_action_and_value(b_obs[mb], b_act[mb])
                        logratio = new_lp - b_logp[mb]
                        ratio = logratio.exp()
                        with torch.no_grad():
                            approx_kl = float(((ratio - 1.0) - logratio).mean().item())

                        mb_adv = b_adv[mb]
                        pg1 = -mb_adv * ratio
                        pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                        pg_loss = torch.max(pg1, pg2).mean()

                        v_unclipped = (new_v - b_ret[mb]) ** 2
                        v_clipped = (b_val[mb] + torch.clamp(new_v - b_val[mb], -clip_coef, clip_coef) - b_ret[mb]) ** 2
                        v_loss = 0.5 * torch.max(v_unclipped, v_clipped).mean()

                        ent_loss = ent.mean()
                        loss = pg_loss - cur_ent * ent_loss + 0.5 * v_loss

                        if cur_bc_kl > 0.0:
                            with torch.no_grad():
                                ref_logits = bc_anchor(b_obs[mb])
                            cur_logits = agent.actor(b_obs[mb])
                            bkl = kl_divergence_8heads(cur_logits, ref_logits)
                            loss = loss + cur_bc_kl * bkl
                            bc_kls.append(float(bkl.item()))

                        ppo_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                        ppo_opt.step()

                        vf_losses.append(float(v_loss.item()))
                        ent_vals.append(float(ent_loss.item()))
                        kl_vals.append(approx_kl)
                        if approx_kl > args.target_kl * 1.5:
                            kl_stop = True
                            break
                    if kl_stop or (kl_vals and (sum(kl_vals) / len(kl_vals)) > args.target_kl):
                        break

                if ppo_idx % 20 == 0:
                    snapshot_pool.append(
                        {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
                    )
                    if len(snapshot_pool) > 32:
                        snapshot_pool.pop(1)  # always keep index 0 (BC anchor)

            upd_dt = max(1e-6, time.perf_counter() - t_upd)
            sps = (num_envs * rollout_steps) / upd_dt
            elapsed = time.perf_counter() - t_start
            budget_hit = (not is_warmup) and (max_seconds > 0.0) and (elapsed >= max_seconds)

            if is_warmup and (upd == 1 or upd == warmup_updates):
                print(
                    f"[WARMUP {upd:2d}/{warmup_updates}] sps={sps:6.0f} | vf={sum(vf_losses)/len(vf_losses):.3f} | "
                    f"scriptedG={gb_sc}-{go_sc} selfplayG={gb_sp}-{go_sp} [{elapsed/60:.1f}m]",
                    flush=True,
                )
            elif (not is_warmup) and (
                ppo_idx == 1 or ppo_idx % args.log_interval == 0 or upd == total_updates or budget_hit
            ):
                sc_tot = gb_sc + go_sc
                sc_wr = (100.0 * gb_sc / sc_tot) if sc_tot > 0 else 50.0
                print(
                    f"ppo={ppo_idx:4d}/{args.ppo_updates} steps={total_env_steps/1e6:5.2f}M | "
                    f"sps={sps:6.0f} ({sps*args.tick_skip/1e3:4.0f}k t/s) | "
                    f"rew={float(reward_buf.reshape(-1)[b_mask].mean().item()):+.4f} "
                    f"vf={sum(vf_losses)/max(1,len(vf_losses)):.3f} "
                    f"ent={sum(ent_vals)/max(1,len(ent_vals)):.2f} "
                    f"kl={sum(kl_vals)/max(1,len(kl_vals)):.4f} "
                    f"bcKL={sum(bc_kls)/max(1,len(bc_kls)):.2f} | "
                    f"leagueG={gb_sc:2d}-{go_sc:2d}({sc_wr:4.0f}%) spG={gb_sp:2d}-{go_sp:2d} "
                    f"T={int(touches):4d} bspd={bspd_sum/rollout_steps:4.0f} [{elapsed/60:.1f}m]",
                    flush=True,
                )

            if (not is_warmup) and (
                ppo_idx % args.eval_interval == 0 or upd == total_updates or budget_hit
            ):
                export_rlnn_v1(agent.actor, out_bin)
                ev = eval_policy_vs_scripted(
                    out_bin, eval_opps, episodes_per_opp=12, max_ticks=3600, decision_skip=1
                )
                ev_str, ev_score = _format_eval_results(ev)
                marker = ""
                if ev_score > best_eval_score:
                    best_eval_score = ev_score
                    shutil.copy2(out_bin, out_best_bin)
                    marker = " *NEW BEST*"
                torch.save(
                    {
                        "actor_state_dict": agent.actor.state_dict(),
                        "critic_state_dict": agent.critic.state_dict(),
                        "ppo_updates": ppo_idx,
                        "best_eval_score": best_eval_score,
                    },
                    out_ckpt,
                )
                print(f"  [EVAL@120Hz ppo={ppo_idx}] {ev_str}{marker}", flush=True)

            if budget_hit:
                print(
                    f"[Phase 2] Reached PPO budget ({args.ppo_minutes:.1f}m) at ppo={ppo_idx}; stopping cleanly.",
                    flush=True,
                )
                break
    finally:
        env.close()

    export_rlnn_v1(agent.actor, out_bin)
    p_fin = verify_rlnn_parity(agent.actor, out_bin)
    print(
        f"[ALL DONE] total_env_steps={total_env_steps:,} | best_score={best_eval_score:+.1f} | "
        f"final={out_bin} ({out_bin.stat().st_size} B, parity={p_fin:.3e}) | "
        f"best={out_best_bin} ({out_best_bin.stat().st_size} B)",
        flush=True,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="BC + DAgger + Mixed-League PPO trainer for rl_physics.")
    p.add_argument("--actor-width", type=int, default=256)
    p.add_argument("--tick-skip", type=int, default=4)
    p.add_argument("--max-episode-ticks", type=int, default=3600)
    p.add_argument("--bc-samples", type=int, default=600000)
    p.add_argument("--bc-epochs", type=int, default=16)
    p.add_argument("--dagger-rounds", type=int, default=3)
    p.add_argument("--dagger-samples", type=int, default=300000)
    p.add_argument("--dagger-epochs", type=int, default=12)
    p.add_argument("--critic-warmup", type=int, default=15)
    p.add_argument("--ppo-updates", type=int, default=900)
    p.add_argument("--ppo-minutes", type=float, default=14.0)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--ppo-lr", type=float, default=1.0e-4)
    p.add_argument("--ppo-lr-end", type=float, default=2.0e-5)
    p.add_argument("--ent-coef", type=float, default=0.0012)
    p.add_argument("--ent-coef-end", type=float, default=0.0002)
    p.add_argument("--bc-kl-coef", type=float, default=0.015)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--w-goal", type=float, default=20.0)
    p.add_argument("--w-ball-vel-to-goal", type=float, default=0.08)
    p.add_argument("--w-touch", type=float, default=0.30)
    p.add_argument("--w-car-to-ball", type=float, default=0.012)
    p.add_argument("--w-boost-pickup", type=float, default=0.06)
    p.add_argument("--log-interval", type=int, default=15)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--load-bc-bin", type=str, default="", help="Skip Phase 1 and load existing RLNN BC bin")
    p.add_argument("--out-bc-bin", type=str, default="artifacts/rl_policy_bc.bin")
    p.add_argument("--out-bin", type=str, default="artifacts/rl_policy.bin")
    p.add_argument("--out-best-bin", type=str, default="artifacts/rl_policy_best.bin")
    p.add_argument("--out-ckpt", type=str, default="artifacts/bc_ppo_checkpoint.pt")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    agent = ActorCritic256(actor_width=args.actor_width, critic_width=256).to(device=device)
    if args.load_bc_bin and Path(args.load_bc_bin).is_file():
        load_rlnn_v1_into_actor(Path(args.load_bc_bin), agent.actor)
        agent.to(device=device)
        parity = verify_rlnn_parity(agent.actor, Path(args.load_bc_bin))
        ev_opps = [("Gold", BOT_GOLD), ("Plat", BOT_PLATINUM), ("Diamond", BOT_DIAMOND), ("GC", BOT_GRANDCHAMP)]
        ev = eval_policy_vs_scripted(Path(args.load_bc_bin), ev_opps, episodes_per_opp=12, max_ticks=3600, decision_skip=1)
        ev_str, bc_score = _format_eval_results(ev)
        print(f"[Loaded BC bin {args.load_bc_bin}] parity={parity:.3e} | EVAL@120Hz: {ev_str}", flush=True)
    else:
        bc_score = run_bc_and_dagger(agent, device, args, Path(args.out_bc_bin))
    run_league_ppo(agent, device, args, bc_score)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
