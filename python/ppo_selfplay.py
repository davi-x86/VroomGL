"""GPU-ready PPO + Self-Play trainer for headless rl_physics (1v1).

Features:
- Multi-threaded sharded RLBatchEnv stepping (releases GIL in ctypes C calls)
- Actor (52->128->128->21, ReLU) 100% compatible with C++ RLNN v1 binary format
- Wider Critic (52->256->256->1, ReLU) for sharper GAE value estimates
- Diverse multi-snapshot self-play pool (50% mirror + 50% multi-opponent snapshots)
- Cosine LR schedule, linear entropy annealing, KL early-stopping, grad clipping
- Periodic greedy-argmax evaluation (matching C++ NNPolicy::Evaluate), periodic
  checkpointing + optional Google Drive sync, and resume support
- Exports fp32 model.eval() weights to compact RLNN v1 binary format and verifies
  numerical parity (max_abs_diff < 1e-5) against C++ rl_nn_load / rl_nn_forward_logits.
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
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from rl_physics_bridge import (  # noqa: E402
    HAS_NUMPY,
    RLBatchEnv,
    RLNNPolicy,
    RL_ACT_CHANNELS,
    RL_ACT_LOGITS_DIM,
    RL_OBS_DIM,
)

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    HAS_TORCH = False

RLNN_MAGIC = 0x4E4E4C52
RLNN_VERSION = 1
RLNN_ACT_IDENTITY = 0
RLNN_ACT_RELU = 1
RLNN_ACT_TANH = 2

HEAD_SIZES: Tuple[int, ...] = (3, 3, 3, 3, 3, 2, 2, 2)


def pack_rlnn_v1(
    layers: Sequence[Tuple[int, int, Sequence[float], Sequence[float]]],
    hidden_activation: int = RLNN_ACT_RELU,
) -> bytes:
    """Serialize linear layers into RLNN v1 little-endian bytes (pure stdlib)."""
    buf = bytearray()
    buf.extend(
        struct.pack(
            "<6I",
            RLNN_MAGIC,
            RLNN_VERSION,
            RL_OBS_DIM,
            RL_ACT_LOGITS_DIM,
            len(layers),
            hidden_activation,
        )
    )
    for in_dim, out_dim, weights, bias in layers:
        if len(weights) != in_dim * out_dim:
            raise ValueError(f"Expected {in_dim * out_dim} weights, got {len(weights)}")
        if len(bias) != out_dim:
            raise ValueError(f"Expected {out_dim} biases, got {len(bias)}")
        buf.extend(struct.pack("<2I", in_dim, out_dim))
        buf.extend(struct.pack(f"<{len(weights)}f", *weights))
        buf.extend(struct.pack(f"<{len(bias)}f", *bias))
    return bytes(buf)


class ShardedRLBatchEnv:
    """Parallel multi-threaded wrapper over N independent RLBatchEnv shards.

    Because ctypes.CDLL releases the Python GIL during C physics execution and
    PhysicsWorld has zero mutable global state, stepping shards in a thread pool
    scales linearly across host CPU cores while exposing the same numpy interface.
    """

    def __init__(
        self,
        num_envs: int,
        num_workers: int = 0,
        *,
        team_size: int = 1,
        tick_skip: int = 8,
        max_episode_ticks: int = 3600,
        seed: int = 0,
        w_goal: float = 12.0,
        w_ball_vel_to_goal: float = 0.06,
        w_touch: float = 0.28,
        w_car_to_ball: float = 0.012,
        w_demo: float = 0.50,
        w_boost_pickup: float = 0.08,
        lib_path: Optional[Path] = None,
    ) -> None:
        if not HAS_NUMPY:
            raise RuntimeError("ShardedRLBatchEnv requires numpy")

        self.num_envs = int(num_envs)
        self.cars_per_env = int(team_size) * 2
        if num_workers <= 0:
            cpu_cnt = os.cpu_count() or 1
            num_workers = min(max(1, cpu_cnt), 8, self.num_envs)
        self.num_workers = max(1, min(int(num_workers), self.num_envs))

        # Partition num_envs cleanly across shards
        base = self.num_envs // self.num_workers
        rem = self.num_envs % self.num_workers
        self._slices: List[Tuple[int, int]] = []
        self._envs: List[RLBatchEnv] = []
        offset = 0
        for i in range(self.num_workers):
            count = base + (1 if i < rem else 0)
            self._slices.append((offset, offset + count))
            self._envs.append(
                RLBatchEnv(
                    num_envs=count,
                    team_size=team_size,
                    tick_skip=tick_skip,
                    max_episode_ticks=max_episode_ticks,
                    seed=seed + i * 10007,
                    w_goal=w_goal,
                    w_ball_vel_to_goal=w_ball_vel_to_goal,
                    w_touch=w_touch,
                    w_car_to_ball=w_car_to_ball,
                    w_demo=w_demo,
                    w_boost_pickup=w_boost_pickup,
                    lib_path=lib_path,
                )
            )
            offset += count

        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self.num_workers)
            if self.num_workers > 1
            else None
        )

        # Pre-allocated contiguous aggregation buffers
        self.obs_buf = np.empty(
            (self.num_envs, self.cars_per_env, RL_OBS_DIM), dtype=np.float32
        )
        self.rew_buf = np.empty((self.num_envs, self.cars_per_env), dtype=np.float32)
        self.done_buf = np.empty((self.num_envs,), dtype=np.uint8)
        self.info_buf = np.empty((self.num_envs, 4), dtype=np.float32)

    def __enter__(self) -> "ShardedRLBatchEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_pool", None) is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for env in getattr(self, "_envs", []):
            env.close()
        self._envs = []

    def reset(self) -> Any:
        if self.num_workers == 1:
            obs = self._envs[0].reset(copy=False)
            np.copyto(self.obs_buf, obs)
            return self.obs_buf

        assert self._pool is not None
        futs = [self._pool.submit(e.reset_into) for e in self._envs]
        for fut, (lo, hi) in zip(futs, self._slices):
            self.obs_buf[lo:hi] = fut.result()
        return self.obs_buf

    def step(self, actions_np: Any) -> Tuple[Any, Any, Any, Any]:
        if self.num_workers == 1:
            obs, rew, done, info = self._envs[0].step(actions_np, copy=False)
            return obs, rew, done, info

        assert self._pool is not None
        futs = [
            self._pool.submit(
                env.step_into,
                np.ascontiguousarray(actions_np[lo:hi], dtype=np.float32),
                True,
            )
            for env, (lo, hi) in zip(self._envs, self._slices)
        ]
        for fut, (lo, hi) in zip(futs, self._slices):
            obs_s, rew_s, done_s, info_s = fut.result()
            self.obs_buf[lo:hi] = obs_s
            self.rew_buf[lo:hi] = rew_s
            self.done_buf[lo:hi] = done_s
            self.info_buf[lo:hi] = info_s
        return self.obs_buf, self.rew_buf, self.done_buf, self.info_buf


if HAS_TORCH:

    def _ortho_init(layer: nn.Linear, gain: float) -> None:
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0.0)

    class ActorCritic(nn.Module):
        """Actor (52->128->128->21 ReLU, RLNN v1 compatible) + Critic (52->256->256->1 ReLU)."""

        def __init__(self, critic_width: int = 256) -> None:
            super().__init__()
            self.actor = nn.Sequential(
                nn.Linear(RL_OBS_DIM, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, RL_ACT_LOGITS_DIM),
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
            """Map discrete head indices (..., 8) to RLBatchEnv float32 actions (..., 8)."""
            axes = indices[..., :5].to(dtype=torch.float32) - 1.0
            btns = indices[..., 5:].to(dtype=torch.float32)
            return torch.cat([axes, btns], dim=-1)

        @classmethod
        def greedy_action_floats_from_logits(cls, logits: torch.Tensor) -> torch.Tensor:
            """Exact PyTorch equivalent of C++ NNPolicy::DecodeLogits (greedy argmax)."""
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
            """Fast vectorized sampling for frozen snapshot opponent."""
            logits = self.actor(obs)
            prefix = logits.shape[:-1]
            l3 = logits[..., :15].reshape(*prefix, 5, 3)
            l2 = logits[..., 15:].reshape(*prefix, 3, 2)
            idx3, idx2 = self._sample_gumbel_indices(l3, l2)
            return self.indices_to_action_floats(torch.cat([idx3, idx2], dim=-1))

        def greedy_actor_only(self, obs: torch.Tensor) -> torch.Tensor:
            """Deterministic greedy action floats matching C++ NNPolicy::Evaluate."""
            return self.greedy_action_floats_from_logits(self.actor(obs))


def export_rlnn_v1(actor: Any, out_path: Path) -> Path:
    """Export PyTorch actor sequential MLP in fp32 model.eval() to RLNN v1 binary."""
    if not HAS_TORCH or not HAS_NUMPY:
        raise RuntimeError("PyTorch and NumPy are required for export_rlnn_v1")

    was_training = actor.training
    actor_cpu = copy.deepcopy(actor).to(device="cpu", dtype=torch.float32)
    actor_cpu.eval()

    linear_layers = [m for m in actor_cpu.modules() if isinstance(m, nn.Linear)]
    if not linear_layers:
        raise ValueError("Actor has no nn.Linear layers")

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
            in_dim = int(layer.in_features)
            out_dim = int(layer.out_features)
            buf.extend(struct.pack("<2I", in_dim, out_dim))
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


def verify_rlnn_parity(
    actor: Any,
    bin_path: Path,
    num_samples: int = 16,
    tol: float = 1e-5,
    lib_path: Optional[Path] = None,
) -> float:
    """Verify fp32 actor.eval() logits match C++ rl_nn_load + rl_nn_forward_logits."""
    if not HAS_TORCH or not HAS_NUMPY:
        raise RuntimeError("PyTorch and NumPy are required for verify_rlnn_parity")

    actor_cpu = copy.deepcopy(actor).to(device="cpu", dtype=torch.float32)
    actor_cpu.eval()

    rng = np.random.default_rng(12345)
    obs_batch = rng.uniform(-1.0, 1.0, size=(num_samples, RL_OBS_DIM)).astype(np.float32)
    obs_batch[0, :] = 0.0
    if num_samples > 1:
        obs_batch[1, :] = 0.5

    with torch.no_grad():
        torch_logits = actor_cpu(torch.from_numpy(obs_batch)).cpu().numpy()

    max_abs_diff = 0.0
    with RLNNPolicy(bin_path, lib_path=lib_path) as c_policy:
        for i in range(num_samples):
            c_logits = c_policy.forward_logits(obs_batch[i])
            diff = float(np.max(np.abs(torch_logits[i] - c_logits)))
            if diff > max_abs_diff:
                max_abs_diff = diff

            car_in = c_policy.eval_input(obs_batch[i])
            if not all(
                math.isfinite(getattr(car_in, f))
                for f in ("throttle", "steer", "pitch", "yaw", "roll")
            ):
                raise AssertionError("Non-finite RLCarInput returned by rl_nn_eval_input")

    if max_abs_diff >= tol:
        raise AssertionError(
            f"RLNN parity failed: max_abs_diff={max_abs_diff:.6e} >= tol={tol:.1e}"
        )
    return max_abs_diff


def evaluate_greedy_vs_opponent(
    agent: Any,
    opp_actor_state: Dict[str, Any],
    device: "torch.device",
    *,
    num_envs: int = 16,
    eval_steps: int = 360,
    tick_skip: int = 8,
    max_episode_ticks: int = 3600,
    seed: int = 7777,
    opponent_stochastic: bool = False,
) -> Dict[str, float]:
    """Run deterministic greedy argmax evaluation (matching C++ NNPolicy::Evaluate)."""
    opp = ActorCritic().to(device=device, dtype=torch.float32)
    opp.actor.load_state_dict(opp_actor_state)
    opp.eval()

    was_training = agent.training
    agent.eval()

    goals_blue = 0
    goals_orange = 0
    total_touches = 0.0
    ball_speed_sum = 0.0
    episodes = 0

    with RLBatchEnv(
        num_envs=num_envs,
        team_size=1,
        tick_skip=tick_skip,
        max_episode_ticks=max_episode_ticks,
        seed=seed,
    ) as eval_env:
        obs_np = eval_env.reset(copy=False)
        with torch.inference_mode():
            for _ in range(eval_steps):
                obs_t = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
                blue_act = agent.greedy_actor_only(obs_t[:, 0])
                if opponent_stochastic:
                    orange_act = opp.sample_actor_only(obs_t[:, 1])
                else:
                    orange_act = opp.greedy_actor_only(obs_t[:, 1])
                acts = torch.stack([blue_act, orange_act], dim=1)
                acts_np = np.ascontiguousarray(acts.cpu().numpy(), dtype=np.float32)
                obs_np, _, done_np, info_np = eval_env.step(acts_np, copy=False)
                goals_blue += int(np.sum(info_np[:, 0]))
                goals_orange += int(np.sum(info_np[:, 1]))
                ball_speed_sum += float(np.mean(info_np[:, 2]))
                total_touches += float(np.sum(info_np[:, 3]))
                episodes += int(np.sum(done_np != 0))

    if was_training:
        agent.train()

    total_goals = goals_blue + goals_orange
    winrate = (goals_blue / total_goals) if total_goals > 0 else 0.5
    avg_ball_speed = ball_speed_sum / max(1, eval_steps)
    goal_diff = float(goals_blue - goals_orange)
    return {
        "goals_blue": float(goals_blue),
        "goals_orange": float(goals_orange),
        "goal_diff": goal_diff,
        "winrate": winrate,
        "touches": total_touches,
        "avg_ball_speed": avg_ball_speed,
        "episodes": float(episodes),
    }


def _resolve_device(requested: str) -> "torch.device":
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _cosine_schedule(start: float, end: float, progress: float) -> float:
    p = min(1.0, max(0.0, progress))
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * p))


def _linear_schedule(start: float, end: float, progress: float) -> float:
    p = min(1.0, max(0.0, progress))
    return start + (end - start) * p


def _sync_to_drive(files: Sequence[Path], drive_dir: Optional[Path]) -> None:
    if drive_dir is None:
        return
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        for src in files:
            if src.is_file():
                dst = drive_dir / src.name
                tmp = drive_dir / (src.name + ".tmp")
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
    except OSError as exc:
        print(f"[ppo_selfplay] warning: Drive sync failed: {exc}", flush=True)


def _save_checkpoint(
    out_ckpt: Path,
    agent: Any,
    optimizer: Any,
    update: int,
    total_env_steps: int,
    total_goals_blue: int,
    total_goals_orange: int,
    best_eval_score: float,
    snapshot_pool: List[Dict[str, Any]],
) -> None:
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = out_ckpt.with_suffix(out_ckpt.suffix + ".tmp")
    torch.save(
        {
            "actor_state_dict": agent.actor.state_dict(),
            "critic_state_dict": agent.critic.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "updates": update,
            "total_env_steps": total_env_steps,
            "total_goals_blue": total_goals_blue,
            "total_goals_orange": total_goals_orange,
            "best_eval_score": best_eval_score,
            "snapshot_pool_size": len(snapshot_pool),
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, out_ckpt)


def train_ppo_selfplay(args: argparse.Namespace) -> Dict[str, Any]:
    device = _resolve_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    num_envs = int(args.num_envs)
    rollout_steps = int(args.rollout_steps)
    tick_skip = int(args.tick_skip)
    max_episode_ticks = int(args.max_episode_ticks)
    num_updates = int(args.updates)
    cars_per_env = 2

    num_mirror = max(1, num_envs // 2) if num_envs > 1 else 1
    num_snap = num_envs - num_mirror

    env = ShardedRLBatchEnv(
        num_envs=num_envs,
        num_workers=int(args.env_workers),
        team_size=1,
        tick_skip=tick_skip,
        max_episode_ticks=max_episode_ticks,
        seed=args.seed,
        w_goal=float(args.w_goal),
        w_ball_vel_to_goal=float(args.w_ball_vel_to_goal),
        w_touch=float(args.w_touch),
        w_car_to_ball=float(args.w_car_to_ball),
        w_demo=float(args.w_demo),
        w_boost_pickup=float(args.w_boost_pickup),
    )

    agent = ActorCritic().to(device=device, dtype=torch.float32)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    # Keep initial untrained actor as fixed benchmark baseline
    init_actor_state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()
    }

    start_update = 1
    total_env_steps = 0
    total_goals_blue = 0
    total_goals_orange = 0
    best_eval_score = -1e9

    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        agent.actor.load_state_dict(ckpt["actor_state_dict"])
        try:
            agent.critic.load_state_dict(ckpt["critic_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except RuntimeError:
            print("[ppo_selfplay] Loaded actor from resume ckpt (critic shape changed; fresh critic).", flush=True)
        start_update = int(ckpt.get("updates", 0)) + 1
        total_env_steps = int(ckpt.get("total_env_steps", 0))
        total_goals_blue = int(ckpt.get("total_goals_blue", 0))
        total_goals_orange = int(ckpt.get("total_goals_orange", 0))
        best_eval_score = float(ckpt.get("best_eval_score", -1e9))
        print(
            f"[ppo_selfplay] Resumed from {args.resume} at update={start_update} "
            f"(prev_steps={total_env_steps:,})",
            flush=True,
        )

    # Multiple diverse frozen opponent slots for lower-variance self-play
    num_opp_groups = min(4, num_snap) if num_snap > 0 else 0
    opp_agents: List[ActorCritic] = []
    opp_slices: List[Tuple[int, int]] = []
    if num_opp_groups > 0:
        g_base = num_snap // num_opp_groups
        g_rem = num_snap % num_opp_groups
        cur = num_mirror
        for g in range(num_opp_groups):
            cnt = g_base + (1 if g < g_rem else 0)
            opp_slices.append((cur, cur + cnt))
            oa = ActorCritic().to(device=device, dtype=torch.float32)
            oa.eval()
            for p in oa.parameters():
                p.requires_grad_(False)
            opp_agents.append(oa)
            cur += cnt

    # Diverse snapshot pool: index 0 is always initial baseline, plus anchor milestones
    snapshot_pool: List[Dict[str, torch.Tensor]] = [
        init_actor_state,
        {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()},
    ]
    anchor_indices = {0}
    max_snapshots = int(args.max_snapshots)

    # Active mask per (env, car_slot): True for learning slots, False for snapshot opponents
    active_slot_mask = torch.ones(
        (num_envs, cars_per_env), dtype=torch.bool, device=device
    )
    if num_snap > 0:
        active_slot_mask[num_mirror:, 1] = False

    # Rollout storage on target device
    obs_buf = torch.zeros(
        (rollout_steps, num_envs, cars_per_env, RL_OBS_DIM),
        dtype=torch.float32,
        device=device,
    )
    act_idx_buf = torch.zeros(
        (rollout_steps, num_envs, cars_per_env, RL_ACT_CHANNELS),
        dtype=torch.int64,
        device=device,
    )
    logprob_buf = torch.zeros(
        (rollout_steps, num_envs, cars_per_env), dtype=torch.float32, device=device
    )
    reward_buf = torch.zeros(
        (rollout_steps, num_envs, cars_per_env), dtype=torch.float32, device=device
    )
    done_buf = torch.zeros(
        (rollout_steps, num_envs, cars_per_env), dtype=torch.float32, device=device
    )
    value_buf = torch.zeros(
        (rollout_steps, num_envs, cars_per_env), dtype=torch.float32, device=device
    )
    active_mask_buf = active_slot_mask.unsqueeze(0).expand(rollout_steps, -1, -1)

    next_obs_np = env.reset()
    next_obs = torch.from_numpy(next_obs_np).to(device=device, dtype=torch.float32)

    gamma = float(args.gamma)
    gae_lambda = float(args.gae_lambda)
    clip_coef = float(args.clip_coef)
    vf_coef = float(args.vf_coef)
    max_grad_norm = float(args.max_grad_norm)
    target_kl = float(args.target_kl)

    out_bin = Path(args.out_bin)
    out_best_bin = Path(args.out_best_bin) if args.out_best_bin else out_bin.with_name("rl_policy_best.bin")
    out_ckpt = Path(args.out_ckpt)

    drive_dir: Optional[Path] = None
    if args.drive_dir:
        drive_dir = Path(args.drive_dir)
    elif Path("/content/drive/MyDrive").is_dir():
        drive_dir = Path("/content/drive/MyDrive/rl_physics_checkpoints")

    train_start = time.perf_counter()
    max_seconds = float(args.max_minutes) * 60.0 if float(args.max_minutes) > 0.0 else 0.0

    print(
        f"[ppo_selfplay] device={device} num_envs={num_envs} (mirror={num_mirror}, "
        f"snapshot={num_snap}, opp_groups={num_opp_groups}) env_workers={env.num_workers} "
        f"rollout_steps={rollout_steps} tick_skip={tick_skip} "
        f"max_episode_ticks={max_episode_ticks} updates={num_updates} "
        f"lr={args.lr}->{args.lr_end} ent={args.ent_coef}->{args.ent_coef_end} "
        f"rewards=(goal={args.w_goal},b2g={args.w_ball_vel_to_goal},"
        f"touch={args.w_touch},c2b={args.w_car_to_ball},boost={args.w_boost_pickup})",
        flush=True,
    )
    if drive_dir is not None:
        print(f"[ppo_selfplay] Drive checkpoint sync enabled -> {drive_dir}", flush=True)

    last_metrics: Dict[str, float] = {}
    final_update = start_update - 1
    best_actor_state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()
    }
    eval_anchor_state: Dict[str, torch.Tensor] = init_actor_state

    log_interval = max(1, int(args.log_interval))
    save_interval = max(1, int(args.save_interval))
    eval_interval = max(1, int(args.eval_interval))

    # Rolling window stats for cleaner logging over intervals
    win_goals_b = 0
    win_goals_o = 0
    win_snap_b = 0
    win_snap_o = 0
    win_touches = 0.0
    win_ball_spd = 0.0
    win_episodes = 0
    win_updates = 0

    for update in range(start_update, num_updates + 1):
        upd_start = time.perf_counter()
        progress = float(update - 1) / float(max(1, num_updates - 1))
        cur_lr = _cosine_schedule(args.lr, args.lr_end, progress)
        cur_ent_coef = _linear_schedule(args.ent_coef, args.ent_coef_end, progress)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # Assign diverse snapshots to opponent groups:
        # group 0 prefers recent half of pool (strongest challenge); others sample full pool
        if num_opp_groups > 0:
            pool_n = len(snapshot_pool)
            for g, oa in enumerate(opp_agents):
                if g == 0 and pool_n >= 4:
                    snap_state = random.choice(snapshot_pool[pool_n // 2 :])
                elif g == 1 and pool_n >= 2:
                    snap_state = snapshot_pool[-1]  # always test against latest snapshot
                else:
                    snap_state = random.choice(snapshot_pool)
                oa.actor.load_state_dict(snap_state)
                oa.eval()

        upd_goals_blue = 0
        upd_goals_orange = 0
        upd_snap_blue = 0
        upd_snap_orange = 0
        upd_touches = 0.0
        upd_ball_spd = 0.0
        upd_episodes = 0

        agent.eval()
        with torch.inference_mode():
            for t in range(rollout_steps):
                obs_buf[t] = next_obs

                act_idx, act_floats, logp, _, val = agent.get_action_and_value(
                    next_obs, need_entropy=False
                )

                if num_opp_groups > 0:
                    act_floats = act_floats.clone()
                    for oa, (lo, hi) in zip(opp_agents, opp_slices):
                        opp_obs = next_obs[lo:hi, 1]
                        act_floats[lo:hi, 1] = oa.sample_actor_only(opp_obs)

                act_idx_buf[t] = act_idx
                logprob_buf[t] = logp
                value_buf[t] = val

                act_np = np.ascontiguousarray(
                    act_floats.cpu().numpy(), dtype=np.float32
                )
                n_obs_np, rew_np, done_np, info_np = env.step(act_np)

                reward_buf[t].copy_(
                    torch.from_numpy(rew_np), non_blocking=(device.type == "cuda")
                )
                done_flag = (done_np != 0).astype(np.float32)
                done_t = torch.from_numpy(done_flag).to(
                    device=device, non_blocking=(device.type == "cuda")
                ).unsqueeze(-1)
                done_buf[t] = done_t.expand(-1, cars_per_env)

                gb = int(np.sum(info_np[:, 0]))
                go = int(np.sum(info_np[:, 1]))
                upd_goals_blue += gb
                upd_goals_orange += go
                if num_snap > 0:
                    upd_snap_blue += int(np.sum(info_np[num_mirror:, 0]))
                    upd_snap_orange += int(np.sum(info_np[num_mirror:, 1]))
                upd_ball_spd += float(np.mean(info_np[:, 2]))
                upd_touches += float(np.sum(info_np[:, 3]))
                upd_episodes += int(np.sum(done_np != 0))

                next_obs = torch.from_numpy(n_obs_np).to(
                    device=device, dtype=torch.float32
                )
                total_env_steps += num_envs

            # Per-(env, car_slot) GAE with strict nonterminal masking across auto-resets
            next_value = agent.get_value(next_obs)
            advantages = torch.zeros_like(reward_buf)
            lastgaelam = torch.zeros(
                (num_envs, cars_per_env), dtype=torch.float32, device=device
            )
            for t in reversed(range(rollout_steps)):
                nonterminal = 1.0 - done_buf[t]
                next_val = next_value if t == rollout_steps - 1 else value_buf[t + 1]
                delta = reward_buf[t] + gamma * next_val * nonterminal - value_buf[t]
                lastgaelam = delta + gamma * gae_lambda * nonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + value_buf

        # Flatten and select ONLY active learning slots (exclude snapshot opponent slots)
        b_mask = active_mask_buf.reshape(-1)
        b_obs = obs_buf.reshape(-1, RL_OBS_DIM)[b_mask]
        b_act_idx = act_idx_buf.reshape(-1, RL_ACT_CHANNELS)[b_mask]
        b_logprobs = logprob_buf.reshape(-1)[b_mask]
        b_advantages = advantages.reshape(-1)[b_mask]
        b_returns = returns.reshape(-1)[b_mask]
        b_values = value_buf.reshape(-1)[b_mask]

        # Normalize advantages exclusively over active learning transitions
        adv_mean = b_advantages.mean()
        adv_std = b_advantages.std(unbiased=False)
        b_advantages = (b_advantages - adv_mean) / (adv_std + 1e-8)

        batch_size = b_obs.shape[0]
        minibatch_size = max(1, batch_size // max(1, args.minibatches))
        indices = torch.arange(batch_size, device=device)

        agent.train()
        pg_losses: List[float] = []
        v_losses: List[float] = []
        entropies: List[float] = []
        approx_kls: List[float] = []
        clipfracs: List[float] = []

        kl_triggered = False
        for _ in range(args.epochs):
            perm = indices[torch.randperm(batch_size, device=device)]
            for start in range(0, batch_size, minibatch_size):
                mb_idx = perm[start : start + minibatch_size]
                _, _, new_logprob, entropy, new_value = agent.get_action_and_value(
                    b_obs[mb_idx], b_act_idx[mb_idx]
                )
                logratio = new_logprob - b_logprobs[mb_idx]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                    clipfrac = float(
                        ((ratio - 1.0).abs() > clip_coef).float().mean().item()
                    )

                mb_adv = b_advantages[mb_idx]
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss_unclipped = (new_value - b_returns[mb_idx]) ** 2
                v_clipped = b_values[mb_idx] + torch.clamp(
                    new_value - b_values[mb_idx], -clip_coef, clip_coef
                )
                v_loss_clipped = (v_clipped - b_returns[mb_idx]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                ent_loss = entropy.mean()
                loss = pg_loss - cur_ent_coef * ent_loss + vf_coef * v_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                entropies.append(float(ent_loss.item()))
                approx_kls.append(approx_kl)
                clipfracs.append(clipfrac)

                if target_kl > 0.0 and approx_kl > target_kl * 1.5:
                    kl_triggered = True
                    break
            if kl_triggered or (target_kl > 0.0 and approx_kls and (sum(approx_kls) / len(approx_kls)) > target_kl):
                break

        if update % max(1, args.snapshot_interval) == 0:
            snap_copy = {
                k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()
            }
            snapshot_pool.append(snap_copy)
            # Stratified retention: keep anchor index 0 + periodic milestones, evict oldest non-anchor
            if len(snapshot_pool) > max_snapshots:
                evict_idx = next(
                    (i for i in range(1, len(snapshot_pool)) if i not in anchor_indices),
                    1,
                )
                snapshot_pool.pop(evict_idx)
                anchor_indices = {
                    (idx - 1 if idx > evict_idx else idx) for idx in anchor_indices
                }

        total_goals_blue += upd_goals_blue
        total_goals_orange += upd_goals_orange
        win_goals_b += upd_goals_blue
        win_goals_o += upd_goals_orange
        win_snap_b += upd_snap_blue
        win_snap_o += upd_snap_orange
        win_touches += upd_touches
        win_ball_spd += upd_ball_spd / max(1, rollout_steps)
        win_episodes += upd_episodes
        win_updates += 1
        final_update = update

        upd_dt = max(1e-6, time.perf_counter() - upd_start)
        env_sps = (num_envs * rollout_steps) / upd_dt
        tick_sps = env_sps * tick_skip

        active_rew = float(reward_buf.reshape(-1)[b_mask].mean().item())
        mean_pg = sum(pg_losses) / max(1, len(pg_losses))
        mean_vf = sum(v_losses) / max(1, len(v_losses))
        mean_ent = sum(entropies) / max(1, len(entropies))
        mean_kl = sum(approx_kls) / max(1, len(approx_kls))
        mean_clip = sum(clipfracs) / max(1, len(clipfracs))
        upd_avg_ball_spd = upd_ball_spd / max(1, rollout_steps)
        snap_tot = win_snap_b + win_snap_o
        snap_wr = (win_snap_b / snap_tot) if snap_tot > 0 else 0.5

        last_metrics = {
            "update": float(update),
            "total_env_steps": float(total_env_steps),
            "env_sps": env_sps,
            "tick_sps": tick_sps,
            "mean_reward": active_rew,
            "pg_loss": mean_pg,
            "v_loss": mean_vf,
            "entropy": mean_ent,
            "approx_kl": mean_kl,
            "clipfrac": mean_clip,
            "lr": cur_lr,
            "goals_blue": float(upd_goals_blue),
            "goals_orange": float(upd_goals_orange),
            "snap_winrate": snap_wr,
            "avg_ball_speed": upd_avg_ball_spd,
            "touches": upd_touches,
            "episodes": float(upd_episodes),
        }

        elapsed_now = time.perf_counter() - train_start
        time_budget_hit = max_seconds > 0.0 and elapsed_now >= max_seconds

        if (
            update == start_update
            or update == num_updates
            or update % log_interval == 0
            or time_budget_hit
        ):
            avg_spd_win = win_ball_spd / max(1, win_updates)
            print(
                f"upd={update:4d}/{num_updates} steps={total_env_steps/1e6:5.2f}M "
                f"| sps={env_sps:7.0f} ({tick_sps/1e3:5.0f}k t/s) "
                f"| rew={active_rew:+.4f} vf={mean_vf:.3f} ent={mean_ent:.2f} "
                f"kl={mean_kl:.4f} clip={mean_clip:.2f} lr={cur_lr:.1e} "
                f"| goals(B/O)={win_goals_b}/{win_goals_o} "
                f"snapWR={snap_wr*100:4.1f}%({win_snap_b}/{win_snap_o}) "
                f"touch={int(win_touches)} bspd={avg_spd_win:5.0f} eps={win_episodes} "
                f"[{elapsed_now/60:.1f}m]",
                flush=True,
            )
            win_goals_b = 0
            win_goals_o = 0
            win_snap_b = 0
            win_snap_o = 0
            win_touches = 0.0
            win_ball_spd = 0.0
            win_episodes = 0
            win_updates = 0

        # Periodic greedy evaluation (matching C++ NNPolicy::Evaluate)
        if not args.no_eval and (
            update % eval_interval == 0 or update == num_updates or time_budget_hit
        ):
            ev_rand = evaluate_greedy_vs_opponent(
                agent,
                init_actor_state,
                device,
                num_envs=min(16, max(4, num_envs // 4)),
                eval_steps=300,
                tick_skip=tick_skip,
                max_episode_ticks=max_episode_ticks,
                seed=7777,
            )
            ev_anch = evaluate_greedy_vs_opponent(
                agent,
                eval_anchor_state,
                device,
                num_envs=min(16, max(4, num_envs // 4)),
                eval_steps=300,
                tick_skip=tick_skip,
                max_episode_ticks=max_episode_ticks,
                seed=8888,
            )
            # Composite score: prioritize beating anchor + dominating baseline + active play
            eval_score = (
                2.0 * ev_anch["goal_diff"]
                + 1.0 * ev_rand["goal_diff"]
                + 0.02 * ev_rand["touches"]
                + 0.002 * ev_rand["avg_ball_speed"]
            )
            is_best = eval_score > best_eval_score
            if is_best:
                best_eval_score = eval_score
                best_actor_state = {
                    k: v.detach().cpu().clone()
                    for k, v in agent.actor.state_dict().items()
                }
                export_rlnn_v1(agent.actor, out_best_bin)
                # Advance anchor when decisively beating previous anchor so bar keeps rising
                if ev_anch["goal_diff"] >= 4.0 and ev_anch["winrate"] >= 0.65:
                    eval_anchor_state = best_actor_state
            print(
                f"  [EVAL upd={update}] greedy vs init: G={int(ev_rand['goals_blue'])}-{int(ev_rand['goals_orange'])} "
                f"WR={ev_rand['winrate']*100:.0f}% T={int(ev_rand['touches'])} bspd={ev_rand['avg_ball_speed']:.0f} "
                f"| vs anchor: G={int(ev_anch['goals_blue'])}-{int(ev_anch['goals_orange'])} "
                f"WR={ev_anch['winrate']*100:.0f}% | score={eval_score:+.2f}"
                + (" *NEW BEST*" if is_best else ""),
                flush=True,
            )

        # Periodic checkpoint & RLNN binary export so progress is never lost
        if update % save_interval == 0 or update == num_updates or time_budget_hit:
            export_rlnn_v1(agent.actor, out_bin)
            _save_checkpoint(
                out_ckpt,
                agent,
                optimizer,
                update,
                total_env_steps,
                total_goals_blue,
                total_goals_orange,
                best_eval_score,
                snapshot_pool,
            )
            _sync_to_drive([out_bin, out_best_bin, out_ckpt], drive_dir)
            print(
                f"  [CKPT upd={update}] saved {out_bin} ({out_bin.stat().st_size}B) & {out_ckpt}",
                flush=True,
            )

        if time_budget_hit:
            print(
                f"[ppo_selfplay] Reached wall-clock budget ({args.max_minutes:.1f} min) "
                f"at update={update}; stopping cleanly.",
                flush=True,
            )
            break

    env.close()

    # Final save & strict fp32 C++ RLNN parity verification
    export_rlnn_v1(agent.actor, out_bin)
    if not out_best_bin.is_file():
        export_rlnn_v1(agent.actor, out_best_bin)
    _save_checkpoint(
        out_ckpt,
        agent,
        optimizer,
        final_update,
        total_env_steps,
        total_goals_blue,
        total_goals_orange,
        best_eval_score,
        snapshot_pool,
    )
    max_abs_diff = verify_rlnn_parity(agent.actor, out_bin)
    _sync_to_drive([out_bin, out_best_bin, out_ckpt], drive_dir)
    elapsed = time.perf_counter() - train_start

    print(
        f"[ppo_selfplay] finished {final_update} updates ({total_env_steps:,} env_steps, "
        f"{total_env_steps * tick_skip:,} physics_ticks) in {elapsed:.1f}s ({elapsed/60:.2f}m) "
        f"| saved ckpt={out_ckpt} | saved bin={out_bin} ({out_bin.stat().st_size} bytes) "
        f"| best_bin={out_best_bin} | RLNN parity max_abs_diff={max_abs_diff:.3e} (< 1e-5 OK)",
        flush=True,
    )
    last_metrics["max_abs_diff"] = max_abs_diff
    last_metrics["elapsed_sec"] = elapsed
    last_metrics["best_eval_score"] = best_eval_score
    return last_metrics


def _stdlib_smoke_selfcheck() -> int:
    """Pure-stdlib smoke self-check when torch or numpy is not installed."""
    missing = []
    if not HAS_NUMPY:
        missing.append("numpy")
    if not HAS_TORCH:
        missing.append("torch")
    print(
        f"[ppo_selfplay] Info: {', '.join(missing)} not installed locally; "
        "running pure-stdlib RLBatchEnv + RLNN v1 binary parity self-check.",
        flush=True,
    )

    with RLBatchEnv(
        num_envs=4, team_size=1, tick_skip=8, max_episode_ticks=160, seed=7
    ) as env:
        obs = env.reset()
        assert len(obs) == 4 and len(obs[0]) == 2 and len(obs[0][0]) == RL_OBS_DIM
        acts = [
            [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] for _ in range(2)]
            for _ in range(4)
        ]
        for _ in range(5):
            obs, rew, done, info = env.step(acts)
            assert len(rew) == 4 and len(done) == 4 and len(info) == 4

    # Construct a 3-layer (52->128->128->21) RLNN v1 network in pure stdlib and verify C++ parity
    w0 = [0.02 * ((i % 7) - 3) for i in range(128 * RL_OBS_DIM)]
    b0 = [0.01 * (o % 3) for o in range(128)]
    w1 = [0.015 * ((i % 5) - 2) for i in range(128 * 128)]
    b1 = [0.01 * (o % 4) for o in range(128)]
    w2 = [0.03 * ((i % 5) - 2) for i in range(RL_ACT_LOGITS_DIM * 128)]
    b2 = [0.05 if o in (2, 4, 6, 16, 18) else 0.0 for o in range(RL_ACT_LOGITS_DIM)]
    blob = pack_rlnn_v1(
        [(RL_OBS_DIM, 128, w0, b0), (128, 128, w1, b1), (128, RL_ACT_LOGITS_DIM, w2, b2)],
        hidden_activation=RLNN_ACT_RELU,
    )
    assert len(blob) == 104068, f"Unexpected RLNN v1 blob size: {len(blob)}"

    test_obs = [0.05 * ((i % 5) - 2) for i in range(RL_OBS_DIM)]
    h0 = [
        max(0.0, b0[o] + sum(w0[o * RL_OBS_DIM + i] * test_obs[i] for i in range(RL_OBS_DIM)))
        for o in range(128)
    ]
    h1 = [
        max(0.0, b1[o] + sum(w1[o * 128 + i] * h0[i] for i in range(128)))
        for o in range(128)
    ]
    ref_logits = [
        b2[o] + sum(w2[o * 128 + i] * h1[i] for i in range(128))
        for o in range(RL_ACT_LOGITS_DIM)
    ]

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tf.write(blob)
        tmp_path = Path(tf.name)
    try:
        with RLNNPolicy(tmp_path) as policy:
            c_logits = policy.forward_logits(test_obs)
            max_diff = max(abs(a - b) for a, b in zip(ref_logits, c_logits))
            assert max_diff < 1e-5, f"max_diff={max_diff}"
            car_in = policy.eval_input(test_obs)
            assert math.isfinite(car_in.throttle)
    finally:
        tmp_path.unlink(missing_ok=True)

    print(
        f"[ppo_selfplay] pure-stdlib smoke self-check PASSED "
        f"(52->128->128->21 size=104068B, RLNN max_diff={max_diff:.3e}).",
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PPO + 1v1 Self-Play trainer for headless rl_physics."
    )
    p.add_argument("--updates", type=int, default=1500, help="Number of PPO updates")
    p.add_argument("--num-envs", type=int, default=128, help="Parallel environments")
    p.add_argument(
        "--env-workers",
        type=int,
        default=0,
        help="Sharded RLBatchEnv worker threads (0 = auto up to 8)",
    )
    p.add_argument("--rollout-steps", type=int, default=128, help="Steps per rollout")
    p.add_argument("--tick-skip", type=int, default=8, help="Physics ticks per step")
    p.add_argument(
        "--max-episode-ticks",
        type=int,
        default=3600,
        help="Max physics ticks per episode",
    )
    p.add_argument("--lr", type=float, default=3e-4, help="Initial Adam learning rate")
    p.add_argument("--lr-end", type=float, default=5e-5, help="Final cosine learning rate")
    p.add_argument("--gamma", type=float, default=0.992, help="Discount factor")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    p.add_argument("--clip-coef", type=float, default=0.2, help="PPO clip coefficient")
    p.add_argument("--ent-coef", type=float, default=0.015, help="Initial entropy coefficient")
    p.add_argument("--ent-coef-end", type=float, default=0.003, help="Final entropy coefficient")
    p.add_argument("--vf-coef", type=float, default=0.5, help="Value loss coefficient")
    p.add_argument("--max-grad-norm", type=float, default=0.5, help="Gradient clipping norm")
    p.add_argument("--target-kl", type=float, default=0.04, help="KL early-stop threshold (0=off)")
    p.add_argument("--epochs", type=int, default=4, help="PPO epochs per update")
    p.add_argument("--minibatches", type=int, default=8, help="Minibatches per epoch")
    p.add_argument(
        "--snapshot-interval",
        type=int,
        default=15,
        help="Updates between adding actor snapshot to pool",
    )
    p.add_argument("--max-snapshots", type=int, default=48, help="Max opponent snapshot pool size")
    p.add_argument("--w-goal", type=float, default=12.0, help="Goal reward weight")
    p.add_argument("--w-ball-vel-to-goal", type=float, default=0.06, help="Ball vel toward goal weight")
    p.add_argument("--w-touch", type=float, default=0.28, help="Ball touch reward weight")
    p.add_argument("--w-car-to-ball", type=float, default=0.012, help="Car vel toward ball weight")
    p.add_argument("--w-demo", type=float, default=0.50, help="Demo reward weight")
    p.add_argument("--w-boost-pickup", type=float, default=0.08, help="Boost pickup reward weight")
    p.add_argument("--log-interval", type=int, default=25, help="Updates between metric logs")
    p.add_argument("--save-interval", type=int, default=100, help="Updates between checkpoint saves")
    p.add_argument("--eval-interval", type=int, default=100, help="Updates between greedy evals")
    p.add_argument("--no-eval", action="store_true", help="Disable periodic greedy eval")
    p.add_argument(
        "--max-minutes",
        type=float,
        default=0.0,
        help="Optional wall-clock budget in minutes (0 = run all updates)",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument(
        "--out-bin",
        type=str,
        default="artifacts/rl_policy.bin",
        help="Output RLNN v1 binary path",
    )
    p.add_argument(
        "--out-best-bin",
        type=str,
        default="artifacts/rl_policy_best.bin",
        help="Output best greedy-eval RLNN v1 binary path",
    )
    p.add_argument(
        "--out-ckpt",
        type=str,
        default="artifacts/ppo_checkpoint.pt",
        help="Output PyTorch checkpoint path",
    )
    p.add_argument(
        "--resume",
        type=str,
        default="",
        help="Optional checkpoint path to resume training from",
    )
    p.add_argument(
        "--drive-dir",
        type=str,
        default="",
        help="Optional directory to mirror checkpoints (auto-detects Colab Drive)",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Torch device",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast short smoke check (falls back to stdlib check if torch is absent)",
    )
    return p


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
            f"[ppo_selfplay] Cannot run PyTorch PPO training: missing {', '.join(missing)}. "
            "Run with --smoke for a pure-stdlib bridge/RLNN check, or run inside Google Colab.",
            file=sys.stderr,
        )
        return 1

    if args.smoke:
        args.updates = min(args.updates, 2)
        args.num_envs = min(args.num_envs, 8)
        args.rollout_steps = min(args.rollout_steps, 32)
        args.env_workers = 1
        args.log_interval = 1
        args.save_interval = 2
        args.eval_interval = 2
        if args.out_bin == "artifacts/rl_policy.bin":
            args.out_bin = "artifacts/smoke_rl_policy.bin"
        if args.out_best_bin == "artifacts/rl_policy_best.bin":
            args.out_best_bin = "artifacts/smoke_rl_policy_best.bin"
        if args.out_ckpt == "artifacts/ppo_checkpoint.pt":
            args.out_ckpt = "artifacts/smoke_ppo_checkpoint.pt"

    train_ppo_selfplay(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
