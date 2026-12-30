"""Headless ctypes Python bridge for librl_physics_c.so.

Supports pure Python 3 stdlib (ctypes arrays / lists) when numpy is absent,
and zero-copy C-contiguous numpy.ndarray fast paths when numpy is installed.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Tuple, Union

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

RL_OBS_DIM = 52
RL_OBS_DIM_V2 = 64
RL_OBS_DIM_V3 = 88
RL_OBS_DIM_V4 = 104
RL_ACT_CHANNELS = 8
RL_ACT_LOGITS_DIM = 21
RL_ACT_LOGITS_DIM_V2 = 90
RL_MAX_CARS = 6
RL_NUM_LARGE_PADS = 6
RL_TICK_RATE = 120

MODE_SOCCAR = 0
MODE_FREEPLAY = 4

BOT_BRONZE = 0
BOT_SILVER = 1
BOT_GOLD = 2
BOT_PLATINUM = 3
BOT_DIAMOND = 4
BOT_CHAMPION = 5
BOT_GRANDCHAMP = 6
BOT_SSL = 7
BOT_NEURAL = 8


class RLCarInput(ctypes.Structure):
    _fields_ = [
        ("throttle", ctypes.c_float),
        ("steer", ctypes.c_float),
        ("pitch", ctypes.c_float),
        ("yaw", ctypes.c_float),
        ("roll", ctypes.c_float),
        ("jump", ctypes.c_uint8),
        ("boost", ctypes.c_uint8),
        ("handbrake", ctypes.c_uint8),
        ("use_item", ctypes.c_uint8),
    ]


class RLCarState(ctypes.Structure):
    _fields_ = [
        ("pos", ctypes.c_float * 3),
        ("vel", ctypes.c_float * 3),
        ("ang_vel", ctypes.c_float * 3),
        ("orient", ctypes.c_float * 4),
        ("boost", ctypes.c_float),
        ("handbrake_val", ctypes.c_float),
        ("air_time_since_jump", ctypes.c_float),
        ("flip_timer", ctypes.c_float),
        ("demo_timer", ctypes.c_float),
        ("id", ctypes.c_uint8),
        ("team", ctypes.c_uint8),
        ("on_ground", ctypes.c_uint8),
        ("wheels_on_ground", ctypes.c_uint8),
        ("wheels_on_ball", ctypes.c_uint8),
        ("is_supersonic", ctypes.c_uint8),
        ("is_jumping", ctypes.c_uint8),
        ("has_jumped", ctypes.c_uint8),
        ("has_double_jumped", ctypes.c_uint8),
        ("has_flipped", ctypes.c_uint8),
        ("has_world_contact", ctypes.c_uint8),
        ("is_demolished", ctypes.c_uint8),
    ]


class RLBallState(ctypes.Structure):
    _fields_ = [
        ("pos", ctypes.c_float * 3),
        ("vel", ctypes.c_float * 3),
        ("ang_vel", ctypes.c_float * 3),
        ("orient", ctypes.c_float * 4),
        ("last_touch_car_id", ctypes.c_uint8),
        ("last_touch_team", ctypes.c_uint8),
        ("has_been_touched", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


class RLStepEvents(ctypes.Structure):
    _fields_ = [
        ("num_ball_touches", ctypes.c_uint8),
        ("num_demos", ctypes.c_uint8),
        ("num_boost_pickups", ctypes.c_uint8),
        ("goal_scored", ctypes.c_uint8),
        ("scoring_team", ctypes.c_uint8),
        ("last_touch_car_id", ctypes.c_uint8),
        ("last_touch_team", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("max_ball_impulse", ctypes.c_float),
    ]


class RLBatchConfig(ctypes.Structure):
    _fields_ = [
        ("num_envs", ctypes.c_uint32),
        ("team_size", ctypes.c_uint32),
        ("tick_skip", ctypes.c_uint32),
        ("max_episode_ticks", ctypes.c_uint32),
        ("seed", ctypes.c_uint32),
        ("w_goal", ctypes.c_float),
        ("w_ball_vel_to_goal", ctypes.c_float),
        ("w_touch", ctypes.c_float),
        ("w_car_to_ball", ctypes.c_float),
        ("w_demo", ctypes.c_float),
        ("w_boost_pickup", ctypes.c_float),
    ]

    def __init__(
        self,
        num_envs: int = 64,
        team_size: int = 1,
        tick_skip: int = 8,
        max_episode_ticks: int = 3600,
        seed: int = 0,
        w_goal: float = 10.0,
        w_ball_vel_to_goal: float = 0.02,
        w_touch: float = 0.15,
        w_car_to_ball: float = 0.005,
        w_demo: float = 0.50,
        w_boost_pickup: float = 0.05,
    ) -> None:
        super().__init__(
            num_envs=num_envs,
            team_size=team_size,
            tick_skip=tick_skip,
            max_episode_ticks=max_episode_ticks,
            seed=seed,
            w_goal=w_goal,
            w_ball_vel_to_goal=w_ball_vel_to_goal,
            w_touch=w_touch,
            w_car_to_ball=w_car_to_ball,
            w_demo=w_demo,
            w_boost_pickup=w_boost_pickup,
        )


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

    def __init__(
        self,
        w_shot: float = 1.5,
        w_save: float = 1.1,
        w_aerial_hit: float = 0.25,
        w_first_touch: float = 0.6,
        w_field_pos_delta: float = 1.2,
        w_danger_zone: float = 0.0,
        w_smart_flip: float = 0.45,
    ) -> None:
        super().__init__(
            w_shot=w_shot,
            w_save=w_save,
            w_aerial_hit=w_aerial_hit,
            w_first_touch=w_first_touch,
            w_field_pos_delta=w_field_pos_delta,
            w_danger_zone=w_danger_zone,
            w_smart_flip=w_smart_flip,
        )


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


class RLV6RewardWeights(ctypes.Structure):
    _fields_ = [
        ("w_goal", ctypes.c_float),
        ("w_field_pos_delta", ctypes.c_float),
        ("w_ball_vel_to_goal", ctypes.c_float),
        ("w_save_boost", ctypes.c_float),
        ("w_boost_pickup", ctypes.c_float),
        ("w_speed_momentum", ctypes.c_float),
        ("w_car_to_ball", ctypes.c_float),
        ("w_straight_hb_pen", ctypes.c_float),
        ("w_touch", ctypes.c_float),
        ("w_first_touch", ctypes.c_float),
        ("w_kickoff_win", ctypes.c_float),
        ("w_shot", ctypes.c_float),
        ("w_save", ctypes.c_float),
        ("w_aerial_hit", ctypes.c_float),
        ("w_demo", ctypes.c_float),
        ("w_smart_flip", ctypes.c_float),
    ]

    def __init__(
        self,
        w_goal: float = 40.0,
        w_field_pos_delta: float = 1.2,
        w_ball_vel_to_goal: float = 0.05,
        w_save_boost: float = 0.0015,
        w_boost_pickup: float = 0.20,
        w_speed_momentum: float = 0.0010,
        w_car_to_ball: float = 0.008,
        w_straight_hb_pen: float = 0.002,
        w_touch: float = 0.50,
        w_first_touch: float = 1.5,
        w_kickoff_win: float = 1.0,
        w_shot: float = 1.2,
        w_save: float = 1.2,
        w_aerial_hit: float = 0.8,
        w_demo: float = 1.5,
        w_smart_flip: float = 0.15,
    ) -> None:
        super().__init__(
            w_goal=w_goal,
            w_field_pos_delta=w_field_pos_delta,
            w_ball_vel_to_goal=w_ball_vel_to_goal,
            w_save_boost=w_save_boost,
            w_boost_pickup=w_boost_pickup,
            w_speed_momentum=w_speed_momentum,
            w_car_to_ball=w_car_to_ball,
            w_straight_hb_pen=w_straight_hb_pen,
            w_touch=w_touch,
            w_first_touch=w_first_touch,
            w_kickoff_win=w_kickoff_win,
            w_shot=w_shot,
            w_save=w_save,
            w_aerial_hit=w_aerial_hit,
            w_demo=w_demo,
            w_smart_flip=w_smart_flip,
        )


class RLV6Stats(ctypes.Structure):
    _fields_ = [
        ("episodes", ctypes.c_uint32),
        ("goals_blue", ctypes.c_uint32),
        ("goals_orange", ctypes.c_uint32),
        ("shots", ctypes.c_uint32),
        ("saves", ctypes.c_uint32),
        ("epic_saves", ctypes.c_uint32),
        ("aerial_hits", ctypes.c_uint32),
        ("first_touches", ctypes.c_uint32),
        ("kickoff_wins", ctypes.c_uint32),
        ("demos", ctypes.c_uint32),
        ("large_pads", ctypes.c_uint32),
        ("small_pads", ctypes.c_uint32),
        ("smart_flips", ctypes.c_uint32),
        ("agent_steps", ctypes.c_uint32),
        ("ground_steps", ctypes.c_uint32),
        ("ground_hb_steps", ctypes.c_uint32),
        ("empty_boost_steps", ctypes.c_uint32),
        ("supersonic_steps", ctypes.c_uint32),
        ("air_steps", ctypes.c_uint32),
        ("kickoff_episodes", ctypes.c_uint32),
        ("kickoff_ft_slot0", ctypes.c_uint32),
        ("sum_boost", ctypes.c_float),
        ("sum_speed_kmh", ctypes.c_float),
        ("sum_abs_goal", ctypes.c_float),
        ("sum_abs_field", ctypes.c_float),
        ("sum_abs_b2g", ctypes.c_float),
        ("sum_abs_save_boost", ctypes.c_float),
        ("sum_abs_pickup", ctypes.c_float),
        ("sum_abs_speed", ctypes.c_float),
        ("sum_abs_c2b", ctypes.c_float),
        ("sum_abs_hb_pen", ctypes.c_float),
        ("sum_abs_touch", ctypes.c_float),
        ("sum_abs_kickoff", ctypes.c_float),
        ("sum_abs_events", ctypes.c_float),
        ("sum_abs_flip", ctypes.c_float),
    ]


def find_library_path(explicit_path: Optional[Union[str, Path]] = None) -> Path:
    """Discover librl_physics_c.so via env var, build dirs, or repo root."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))

    env_lib = os.environ.get("RL_PHYSICS_LIB")
    if env_lib:
        candidates.append(Path(env_lib))

    repo_root = Path(__file__).resolve().parent.parent
    cwd = Path.cwd()
    rel_names = (
        Path("build/librl_physics_c.so"),
        Path("build/linux/librl_physics_c.so"),
        Path("build-headless/librl_physics_c.so"),
        Path("librl_physics_c.so"),
    )
    for base in (cwd, repo_root):
        for rel in rel_names:
            candidates.append(base / rel)

    seen: set[Path] = set()
    checked: list[str] = []
    for cand in candidates:
        resolved = cand.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        checked.append(str(resolved))
        if resolved.is_file():
            return resolved

    raise FileNotFoundError(
        "Could not locate librl_physics_c.so. Checked: " + ", ".join(checked)
    )


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def load_library(lib_path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:
    """Load librl_physics_c.so and configure ctypes signatures."""
    resolved = find_library_path(lib_path)
    cached = _LIB_CACHE.get(resolved)
    if cached is not None:
        return cached

    lib = ctypes.CDLL(str(resolved))
    c_void_p = ctypes.c_void_p
    c_float = ctypes.c_float
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_uint8 = ctypes.c_uint8
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_uint64_p = ctypes.POINTER(ctypes.c_uint64)
    c_int32 = ctypes.c_int32
    c_char_p = ctypes.c_char_p

    # Single-World API
    lib.rl_world_create.argtypes = [c_uint8, c_uint8]
    lib.rl_world_create.restype = c_void_p

    lib.rl_world_destroy.argtypes = [c_void_p]
    lib.rl_world_destroy.restype = None

    lib.rl_world_reset.argtypes = [c_void_p, c_uint8, c_uint8]
    lib.rl_world_reset.restype = None

    lib.rl_world_reset_kickoff.argtypes = [c_void_p, c_uint8, c_uint32]
    lib.rl_world_reset_kickoff.restype = None

    lib.rl_world_set_input.argtypes = [c_void_p, c_uint8, ctypes.POINTER(RLCarInput)]
    lib.rl_world_set_input.restype = c_int32

    lib.rl_world_step.argtypes = [c_void_p, c_float]
    lib.rl_world_step.restype = None

    lib.rl_world_step_n.argtypes = [c_void_p, c_int32]
    lib.rl_world_step_n.restype = None

    lib.rl_world_num_cars.argtypes = [c_void_p]
    lib.rl_world_num_cars.restype = c_uint8

    lib.rl_world_tick_count.argtypes = [c_void_p]
    lib.rl_world_tick_count.restype = c_uint32

    lib.rl_world_state_hash.argtypes = [c_void_p]
    lib.rl_world_state_hash.restype = c_uint64

    lib.rl_world_get_car.argtypes = [c_void_p, c_uint8, ctypes.POINTER(RLCarState)]
    lib.rl_world_get_car.restype = c_int32

    lib.rl_world_set_car.argtypes = [c_void_p, c_uint8, ctypes.POINTER(RLCarState)]
    lib.rl_world_set_car.restype = c_int32

    lib.rl_world_get_ball.argtypes = [c_void_p, ctypes.POINTER(RLBallState)]
    lib.rl_world_get_ball.restype = c_int32

    lib.rl_world_set_ball.argtypes = [c_void_p, ctypes.POINTER(RLBallState)]
    lib.rl_world_set_ball.restype = c_int32

    lib.rl_world_get_events.argtypes = [c_void_p, ctypes.POINTER(RLStepEvents)]
    lib.rl_world_get_events.restype = c_int32

    lib.rl_world_get_boost_pads_mask.argtypes = [c_void_p, c_uint64_p]
    lib.rl_world_get_boost_pads_mask.restype = c_int32

    lib.rl_world_build_obs.argtypes = [c_void_p, c_uint8, c_float_p]
    lib.rl_world_build_obs.restype = c_int32

    lib.rl_world_bot_input.argtypes = [c_void_p, c_uint8, c_uint8, ctypes.POINTER(RLCarInput)]
    lib.rl_world_bot_input.restype = c_int32

    # Batched Vectorized RL API
    lib.rl_batch_create.argtypes = [ctypes.POINTER(RLBatchConfig)]
    lib.rl_batch_create.restype = c_void_p

    lib.rl_batch_destroy.argtypes = [c_void_p]
    lib.rl_batch_destroy.restype = None

    lib.rl_batch_num_envs.argtypes = [c_void_p]
    lib.rl_batch_num_envs.restype = c_uint32

    lib.rl_batch_cars_per_env.argtypes = [c_void_p]
    lib.rl_batch_cars_per_env.restype = c_uint32

    lib.rl_batch_reset.argtypes = [c_void_p, c_float_p]
    lib.rl_batch_reset.restype = c_int32

    lib.rl_batch_step.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_uint8_p,
        c_float_p,
    ]
    lib.rl_batch_step.restype = c_int32

    lib.rl_batch_bot_actions.argtypes = [c_void_p, c_uint8, c_uint8, c_float_p]
    lib.rl_batch_bot_actions.restype = c_int32

    lib.rl_batch_step_scripted.argtypes = [
        c_void_p,
        c_float_p,
        c_uint8,
        c_uint8,
        c_float_p,
        c_float_p,
        c_float_p,
        c_uint8_p,
        c_float_p,
    ]
    lib.rl_batch_step_scripted.restype = c_int32

    # Compact Pure-C++ NN Inference API
    lib.rl_nn_load.argtypes = [c_char_p]
    lib.rl_nn_load.restype = c_void_p

    lib.rl_nn_destroy.argtypes = [c_void_p]
    lib.rl_nn_destroy.restype = None

    lib.rl_nn_forward_logits.argtypes = [c_void_p, c_float_p, c_float_p]
    lib.rl_nn_forward_logits.restype = c_int32

    lib.rl_nn_eval_input.argtypes = [c_void_p, c_float_p, ctypes.POINTER(RLCarInput)]
    lib.rl_nn_eval_input.restype = c_int32

    # V4 / V5 APIs
    lib.rl_world_build_obs64.argtypes = [c_void_p, c_uint8, c_float_p, c_float_p]
    lib.rl_world_build_obs64.restype = c_int32

    lib.rl_world_build_obs88.argtypes = [c_void_p, c_uint8, c_float_p, c_float_p, c_float_p]
    lib.rl_world_build_obs88.restype = c_int32

    lib.rl_get_lookup_table_90.argtypes = [c_float_p]
    lib.rl_get_lookup_table_90.restype = None

    lib.rl_batch_set_v4_reward_weights.argtypes = [c_void_p, ctypes.POINTER(RLV4RewardWeights)]
    lib.rl_batch_set_v4_reward_weights.restype = c_int32

    lib.rl_batch_pop_v4_stats.argtypes = [c_void_p, ctypes.POINTER(RLV4Stats)]
    lib.rl_batch_pop_v4_stats.restype = c_int32

    lib.rl_batch_reset_v4.argtypes = [c_void_p, c_float_p]
    lib.rl_batch_reset_v4.restype = c_int32

    lib.rl_batch_step_v4.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_uint8_p,
        c_float_p,
    ]
    lib.rl_batch_step_v4.restype = c_int32

    lib.rl_batch_step_scripted_v4.argtypes = [
        c_void_p,
        c_float_p,
        c_uint8,
        c_float_p,
        c_float_p,
        c_uint8_p,
        c_float_p,
    ]
    lib.rl_batch_step_scripted_v4.restype = c_int32

    lib.rl_batch_reset_v5.argtypes = [c_void_p, c_float_p]
    lib.rl_batch_reset_v5.restype = c_int32

    lib.rl_batch_step_v5.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_uint8_p,
        c_float_p,
    ]
    lib.rl_batch_step_v5.restype = c_int32

    lib.rl_batch_step_scripted_v5.argtypes = [
        c_void_p,
        c_float_p,
        c_uint8,
        c_float_p,
        c_float_p,
        c_uint8_p,
        c_float_p,
    ]
    lib.rl_batch_step_scripted_v5.restype = c_int32

    lib.rl_nn_eval_input_v2.argtypes = [
        c_void_p,
        c_float_p,
        c_float,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(RLCarInput),
        c_float_p,
    ]
    lib.rl_nn_eval_input_v2.restype = c_int32

    lib.rl_nn_eval_input_v3.argtypes = [
        c_void_p,
        c_float_p,
        c_float,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(RLCarInput),
        c_float_p,
    ]
    lib.rl_nn_eval_input_v3.restype = c_int32

    lib.rl_get_lookup_table_90_v6.argtypes = [c_float_p]
    lib.rl_get_lookup_table_90_v6.restype = None

    lib.rl_world_action_mask_90.argtypes = [
        c_void_p,
        c_uint8,
        c_uint8,
        c_uint8_p,
    ]
    lib.rl_world_action_mask_90.restype = c_int32

    lib.rl_nn_eval_input_v3_masked.argtypes = [
        c_void_p,
        c_float_p,
        c_uint8_p,
        c_uint8,
        c_float,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(RLCarInput),
        c_float_p,
    ]
    lib.rl_nn_eval_input_v3_masked.restype = c_int32

    lib.rl_world_build_obs104.argtypes = [
        c_void_p,
        c_uint8,
        c_float_p,
        c_float_p,
        c_float_p,
    ]
    lib.rl_world_build_obs104.restype = c_int32

    lib.rl_batch_set_v6_reward_weights.argtypes = [
        c_void_p,
        ctypes.POINTER(RLV6RewardWeights),
    ]
    lib.rl_batch_set_v6_reward_weights.restype = c_int32

    lib.rl_batch_pop_v6_stats.argtypes = [
        c_void_p,
        ctypes.POINTER(RLV6Stats),
    ]
    lib.rl_batch_pop_v6_stats.restype = c_int32

    lib.rl_batch_reset_v6.argtypes = [c_void_p, c_float_p, c_uint8_p]
    lib.rl_batch_reset_v6.restype = c_int32

    lib.rl_batch_step_v6.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
        c_uint8_p,
        c_float_p,
        c_uint8_p,
        c_float_p,
    ]
    lib.rl_batch_step_v6.restype = c_int32

    lib.rl_batch_step_scripted_v6.argtypes = [
        c_void_p,
        c_float_p,
        c_uint8,
        c_float_p,
        c_uint8_p,
        c_float_p,
        c_uint8_p,
        c_float_p,
    ]
    lib.rl_batch_step_scripted_v6.restype = c_int32

    lib.rl_nn_eval_input_v4.argtypes = [
        c_void_p,
        c_float_p,
        c_uint8_p,
        c_float,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(RLCarInput),
        c_float_p,
    ]
    lib.rl_nn_eval_input_v4.restype = c_int32

    _LIB_CACHE[resolved] = lib
    return lib


def _obs_to_float_ptr(
    obs: Any,
    fallback_buf: Optional[ctypes.Array[ctypes.c_float]] = None,
    dim: int = RL_OBS_DIM,
) -> Tuple[Any, Any]:
    """Return (ctypes float*, backing_keepalive) for a dim-float observation."""
    if HAS_NUMPY and isinstance(obs, np.ndarray):
        arr = np.ascontiguousarray(obs, dtype=np.float32)
        if arr.size != dim:
            raise ValueError(f"Expected {dim} floats, got {arr.size}")
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arr

    if isinstance(obs, ctypes.Array) and obs._type_ is ctypes.c_float and len(obs) == dim:
        return ctypes.cast(obs, ctypes.POINTER(ctypes.c_float)), obs

    buf = fallback_buf if fallback_buf is not None else (ctypes.c_float * dim)()
    if len(buf) != dim:
        raise ValueError(f"Fallback buffer length {len(buf)} does not match expected {dim}")
    if len(obs) != dim:
        raise ValueError(f"Expected {dim} floats, got {len(obs)}")
    for i, v in enumerate(obs):
        buf[i] = float(v)
    return ctypes.cast(buf, ctypes.POINTER(ctypes.c_float)), buf


def _opt_vec_to_float_ptr(
    vec: Optional[Sequence[float]],
    fallback_buf: ctypes.Array[ctypes.c_float],
    dim: int,
) -> Tuple[Any, Any]:
    if vec is None:
        return ctypes.POINTER(ctypes.c_float)(), None
    return _obs_to_float_ptr(vec, fallback_buf, dim=dim)


class RLPhysicsWorld:
    """High-level wrapper around a single C RLWorld* instance."""

    def __init__(
        self,
        team_size: int = 1,
        mode: int = MODE_SOCCAR,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self._lib = load_library(lib_path)
        self._handle = self._lib.rl_world_create(int(team_size), int(mode))
        if not self._handle:
            raise RuntimeError("rl_world_create failed")
        self._obs_buf = (ctypes.c_float * RL_OBS_DIM)()
        self._obs64_buf = (ctypes.c_float * RL_OBS_DIM_V2)()
        self._obs88_buf = (ctypes.c_float * RL_OBS_DIM_V3)()
        self._prev_act_buf = (ctypes.c_float * RL_ACT_CHANNELS)()
        self._opp_prev_vel_buf = (ctypes.c_float * 3)()

    def __enter__(self) -> "RLPhysicsWorld":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.rl_world_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _require_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("RLPhysicsWorld has been closed")
        return self._handle

    def reset(self, team_size: int = 1, mode: int = MODE_SOCCAR) -> None:
        self._lib.rl_world_reset(self._require_handle(), int(team_size), int(mode))

    def reset_kickoff(self, team_size: int = 1, kickoff_index: int = 0) -> None:
        self._lib.rl_world_reset_kickoff(
            self._require_handle(), int(team_size), int(kickoff_index)
        )

    def set_input(self, car_index: int, car_input: RLCarInput) -> None:
        rc = self._lib.rl_world_set_input(
            self._require_handle(), int(car_index), ctypes.byref(car_input)
        )
        if rc != 0:
            raise IndexError(f"rl_world_set_input failed for car_index={car_index}")

    def step(self, dt: float = 1.0 / RL_TICK_RATE) -> None:
        self._lib.rl_world_step(self._require_handle(), float(dt))

    def step_n(self, n_ticks: int) -> None:
        self._lib.rl_world_step_n(self._require_handle(), int(n_ticks))

    def num_cars(self) -> int:
        return int(self._lib.rl_world_num_cars(self._require_handle()))

    def tick_count(self) -> int:
        return int(self._lib.rl_world_tick_count(self._require_handle()))

    def state_hash(self) -> int:
        return int(self._lib.rl_world_state_hash(self._require_handle()))

    def get_car(self, car_index: int) -> RLCarState:
        out = RLCarState()
        rc = self._lib.rl_world_get_car(
            self._require_handle(), int(car_index), ctypes.byref(out)
        )
        if rc != 0:
            raise IndexError(f"rl_world_get_car failed for car_index={car_index}")
        return out

    def set_car(self, car_index: int, car_state: RLCarState) -> None:
        rc = self._lib.rl_world_set_car(
            self._require_handle(), int(car_index), ctypes.byref(car_state)
        )
        if rc != 0:
            raise IndexError(f"rl_world_set_car failed for car_index={car_index}")

    def get_ball(self) -> RLBallState:
        out = RLBallState()
        rc = self._lib.rl_world_get_ball(self._require_handle(), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError("rl_world_get_ball failed")
        return out

    def set_ball(self, ball_state: RLBallState) -> None:
        rc = self._lib.rl_world_set_ball(self._require_handle(), ctypes.byref(ball_state))
        if rc != 0:
            raise RuntimeError("rl_world_set_ball failed")

    def get_events(self) -> RLStepEvents:
        out = RLStepEvents()
        rc = self._lib.rl_world_get_events(self._require_handle(), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError("rl_world_get_events failed")
        return out

    def get_boost_pads_mask(self) -> int:
        mask = ctypes.c_uint64(0)
        rc = self._lib.rl_world_get_boost_pads_mask(
            self._require_handle(), ctypes.byref(mask)
        )
        if rc != 0:
            raise RuntimeError("rl_world_get_boost_pads_mask failed")
        return int(mask.value)

    def build_obs(self, car_index: int) -> Any:
        h = self._require_handle()
        if HAS_NUMPY:
            out = np.empty((RL_OBS_DIM,), dtype=np.float32)
            rc = self._lib.rl_world_build_obs(
                h, int(car_index), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
            if rc != 0:
                raise IndexError(f"rl_world_build_obs failed for car_index={car_index}")
            return out
        rc = self._lib.rl_world_build_obs(
            h, int(car_index), ctypes.cast(self._obs_buf, ctypes.POINTER(ctypes.c_float))
        )
        if rc != 0:
            raise IndexError(f"rl_world_build_obs failed for car_index={car_index}")
        return [float(self._obs_buf[i]) for i in range(RL_OBS_DIM)]

    def build_obs64(
        self,
        car_index: int,
        prev_act_8: Optional[Sequence[float]] = None,
    ) -> Any:
        h = self._require_handle()
        pa_ptr, _pa_keepalive = _opt_vec_to_float_ptr(
            prev_act_8, self._prev_act_buf, RL_ACT_CHANNELS
        )
        if HAS_NUMPY:
            out = np.empty((RL_OBS_DIM_V2,), dtype=np.float32)
            rc = self._lib.rl_world_build_obs64(
                h,
                int(car_index),
                pa_ptr,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise IndexError(f"rl_world_build_obs64 failed for car_index={car_index}")
            return out
        rc = self._lib.rl_world_build_obs64(
            h,
            int(car_index),
            pa_ptr,
            ctypes.cast(self._obs64_buf, ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise IndexError(f"rl_world_build_obs64 failed for car_index={car_index}")
        return [float(self._obs64_buf[i]) for i in range(RL_OBS_DIM_V2)]

    def build_obs88(
        self,
        car_index: int,
        prev_act_8: Optional[Sequence[float]] = None,
        opp_prev_vel_3: Optional[Sequence[float]] = None,
    ) -> Any:
        h = self._require_handle()
        pa_ptr, _pa_keepalive = _opt_vec_to_float_ptr(
            prev_act_8, self._prev_act_buf, RL_ACT_CHANNELS
        )
        ov_ptr, _ov_keepalive = _opt_vec_to_float_ptr(
            opp_prev_vel_3, self._opp_prev_vel_buf, 3
        )
        if HAS_NUMPY:
            out = np.empty((RL_OBS_DIM_V3,), dtype=np.float32)
            rc = self._lib.rl_world_build_obs88(
                h,
                int(car_index),
                pa_ptr,
                ov_ptr,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise IndexError(f"rl_world_build_obs88 failed for car_index={car_index}")
            return out
        rc = self._lib.rl_world_build_obs88(
            h,
            int(car_index),
            pa_ptr,
            ov_ptr,
            ctypes.cast(self._obs88_buf, ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise IndexError(f"rl_world_build_obs88 failed for car_index={car_index}")
        return [float(self._obs88_buf[i]) for i in range(RL_OBS_DIM_V3)]

    def bot_input(self, car_index: int, difficulty: int = BOT_SSL) -> RLCarInput:
        out = RLCarInput()
        rc = self._lib.rl_world_bot_input(
            self._require_handle(), int(car_index), int(difficulty), ctypes.byref(out)
        )
        if rc != 0:
            raise IndexError(f"rl_world_bot_input failed for car_index={car_index}")
        return out


class RLBatchEnv:
    """Vectorized batched RL environment wrapper over RLBatchEnv*.

    When numpy is installed, pre-allocates C-contiguous float32/uint8 arrays and
    passes zero-copy pointers directly to C. Without numpy, uses pre-allocated
    ctypes arrays and returns nested Python lists.
    """

    def __init__(
        self,
        config: Optional[RLBatchConfig] = None,
        *,
        num_envs: int = 64,
        team_size: int = 1,
        tick_skip: int = 8,
        max_episode_ticks: int = 3600,
        seed: int = 0,
        w_goal: float = 10.0,
        w_ball_vel_to_goal: float = 0.02,
        w_touch: float = 0.15,
        w_car_to_ball: float = 0.005,
        w_demo: float = 0.50,
        w_boost_pickup: float = 0.05,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self._lib = load_library(lib_path)
        self.config = (
            config
            if config is not None
            else RLBatchConfig(
                num_envs=num_envs,
                team_size=team_size,
                tick_skip=tick_skip,
                max_episode_ticks=max_episode_ticks,
                seed=seed,
                w_goal=w_goal,
                w_ball_vel_to_goal=w_ball_vel_to_goal,
                w_touch=w_touch,
                w_car_to_ball=w_car_to_ball,
                w_demo=w_demo,
                w_boost_pickup=w_boost_pickup,
            )
        )
        self._handle = self._lib.rl_batch_create(ctypes.byref(self.config))
        if not self._handle:
            raise ValueError("rl_batch_create failed (invalid RLBatchConfig)")

        self.num_envs = int(self._lib.rl_batch_num_envs(self._handle))
        self.cars_per_env = int(self._lib.rl_batch_cars_per_env(self._handle))

        self._obs_len = self.num_envs * self.cars_per_env * RL_OBS_DIM
        self._act_len = self.num_envs * self.cars_per_env * RL_ACT_CHANNELS
        self._rew_len = self.num_envs * self.cars_per_env
        self._info_len = self.num_envs * 4

        if HAS_NUMPY:
            self.obs_buf = np.empty(
                (self.num_envs, self.cars_per_env, RL_OBS_DIM), dtype=np.float32
            )
            self.act_buf = np.zeros(
                (self.num_envs, self.cars_per_env, RL_ACT_CHANNELS), dtype=np.float32
            )
            self.rew_buf = np.empty(
                (self.num_envs, self.cars_per_env), dtype=np.float32
            )
            self.done_buf = np.empty((self.num_envs,), dtype=np.uint8)
            self.info_buf = np.empty((self.num_envs, 4), dtype=np.float32)

            self._obs_ptr = self.obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self._act_ptr = self.act_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self._rew_ptr = self.rew_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self._done_ptr = self.done_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            self._info_ptr = self.info_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            self.obs_buf = (ctypes.c_float * self._obs_len)()
            self.act_buf = (ctypes.c_float * self._act_len)()
            self.rew_buf = (ctypes.c_float * self._rew_len)()
            self.done_buf = (ctypes.c_uint8 * self.num_envs)()
            self.info_buf = (ctypes.c_float * self._info_len)()

            self._obs_ptr = ctypes.cast(self.obs_buf, ctypes.POINTER(ctypes.c_float))
            self._act_ptr = ctypes.cast(self.act_buf, ctypes.POINTER(ctypes.c_float))
            self._rew_ptr = ctypes.cast(self.rew_buf, ctypes.POINTER(ctypes.c_float))
            self._done_ptr = ctypes.cast(self.done_buf, ctypes.POINTER(ctypes.c_uint8))
            self._info_ptr = ctypes.cast(self.info_buf, ctypes.POINTER(ctypes.c_float))

    def __enter__(self) -> "RLBatchEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.rl_batch_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _require_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("RLBatchEnv has been closed")
        return self._handle

    def _prepare_actions_ptr(self, actions: Any) -> Tuple[Any, Any]:
        if HAS_NUMPY and isinstance(actions, np.ndarray):
            arr = np.ascontiguousarray(actions, dtype=np.float32)
            if arr.size != self._act_len:
                raise ValueError(
                    f"Expected {self._act_len} action floats, got {arr.size}"
                )
            return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arr

        if (
            isinstance(actions, ctypes.Array)
            and actions._type_ is ctypes.c_float
            and len(actions) == self._act_len
        ):
            return ctypes.cast(actions, ctypes.POINTER(ctypes.c_float)), actions

        # Flatten nested sequences into pre-allocated act_buf
        flat: list[float] = []
        self._flatten_floats(actions, flat)
        if len(flat) != self._act_len:
            raise ValueError(
                f"Expected {self._act_len} action floats, got {len(flat)}"
            )
        if HAS_NUMPY:
            self.act_buf.reshape(-1)[:] = flat
            return self._act_ptr, self.act_buf
        for i, v in enumerate(flat):
            self.act_buf[i] = v
        return self._act_ptr, self.act_buf

    @staticmethod
    def _flatten_floats(item: Any, out: list[float]) -> None:
        if isinstance(item, (int, float)):
            out.append(float(item))
            return
        for sub in item:
            if isinstance(sub, (int, float)):
                out.append(float(sub))
            else:
                RLBatchEnv._flatten_floats(sub, out)

    def reset_into(self) -> Any:
        """Reset all envs directly into self.obs_buf (zero-copy)."""
        rc = self._lib.rl_batch_reset(self._require_handle(), self._obs_ptr)
        if rc != 0:
            raise RuntimeError("rl_batch_reset failed")
        return self.obs_buf

    def step_into(self, actions: Any, include_info: bool = True) -> Tuple[Any, Any, Any, Any]:
        """Step all envs directly into pre-allocated buffers (zero-copy)."""
        act_ptr, _keepalive = self._prepare_actions_ptr(actions)
        info_ptr = self._info_ptr if include_info else ctypes.POINTER(ctypes.c_float)()
        rc = self._lib.rl_batch_step(
            self._require_handle(),
            act_ptr,
            self._obs_ptr,
            self._rew_ptr,
            self._done_ptr,
            info_ptr,
        )
        if rc != 0:
            raise RuntimeError("rl_batch_step failed")
        return self.obs_buf, self.rew_buf, self.done_buf, (self.info_buf if include_info else None)

    def reset(self, *, copy: bool = True) -> Any:
        self.reset_into()
        if HAS_NUMPY:
            return self.obs_buf.copy() if copy else self.obs_buf
        return self._obs_to_nested_list()

    def step(
        self, actions: Any, *, copy: bool = True, include_info: bool = True
    ) -> Tuple[Any, Any, Any, Any]:
        self.step_into(actions, include_info=include_info)
        if HAS_NUMPY:
            if copy:
                return (
                    self.obs_buf.copy(),
                    self.rew_buf.copy(),
                    self.done_buf.copy(),
                    self.info_buf.copy() if include_info else None,
                )
            return (
                self.obs_buf,
                self.rew_buf,
                self.done_buf,
                self.info_buf if include_info else None,
            )
        return (
            self._obs_to_nested_list(),
            self._rew_to_nested_list(),
            [int(self.done_buf[e]) for e in range(self.num_envs)],
            self._info_to_nested_list() if include_info else None,
        )

    def bot_actions(self, car_slot: int = 0xFF, difficulty: int = BOT_SSL) -> Any:
        """Compute C++ BotController actions for car_slot (or 0xFF for all slots)."""
        h = self._require_handle()
        all_slots = (int(car_slot) == 0xFF)
        if HAS_NUMPY:
            shape = (
                (self.num_envs, self.cars_per_env, RL_ACT_CHANNELS)
                if all_slots
                else (self.num_envs, RL_ACT_CHANNELS)
            )
            out = np.empty(shape, dtype=np.float32)
            rc = self._lib.rl_batch_bot_actions(
                h, int(car_slot), int(difficulty), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
            if rc != 0:
                raise RuntimeError(f"rl_batch_bot_actions failed for car_slot={car_slot}")
            return out
        count = self._act_len if all_slots else (self.num_envs * RL_ACT_CHANNELS)
        buf = (ctypes.c_float * count)()
        rc = self._lib.rl_batch_bot_actions(
            h, int(car_slot), int(difficulty), ctypes.cast(buf, ctypes.POINTER(ctypes.c_float))
        )
        if rc != 0:
            raise RuntimeError(f"rl_batch_bot_actions failed for car_slot={car_slot}")
        return list(buf)

    def step_scripted(
        self,
        slot0_actions: Optional[Any],
        *,
        teacher_difficulty: int = BOT_PLATINUM,
        opp_difficulty: int = BOT_PLATINUM,
        record_teacher: bool = False,
        copy: bool = True,
    ) -> Tuple[Any, Any, Any, Any, Optional[Any]]:
        """1v1 step with live 120Hz C++ BotController on slot 1 (and slot 0 if slot0_actions is None)."""
        h = self._require_handle()
        if not HAS_NUMPY:
            raise RuntimeError("step_scripted requires numpy")
        if slot0_actions is not None:
            s0 = np.ascontiguousarray(slot0_actions, dtype=np.float32)
            if s0.shape != (self.num_envs, RL_ACT_CHANNELS):
                raise ValueError(f"Expected ({self.num_envs}, {RL_ACT_CHANNELS}), got {s0.shape}")
            s0_ptr = s0.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            s0 = None
            s0_ptr = ctypes.POINTER(ctypes.c_float)()

        if record_teacher:
            teach_buf = np.empty((self.num_envs, RL_ACT_CHANNELS), dtype=np.float32)
            teach_ptr = teach_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            teach_buf = None
            teach_ptr = ctypes.POINTER(ctypes.c_float)()

        rc = self._lib.rl_batch_step_scripted(
            h,
            s0_ptr,
            int(teacher_difficulty),
            int(opp_difficulty),
            teach_ptr,
            self._obs_ptr,
            self._rew_ptr,
            self._done_ptr,
            self._info_ptr,
        )
        if rc != 0:
            raise RuntimeError("rl_batch_step_scripted failed")

        if copy:
            return (
                self.obs_buf.copy(),
                self.rew_buf.copy(),
                self.done_buf.copy(),
                self.info_buf.copy(),
                teach_buf,
            )
        return self.obs_buf, self.rew_buf, self.done_buf, self.info_buf, teach_buf

    def _obs_to_nested_list(self) -> list[list[list[float]]]:
        raw = list(self.obs_buf)
        envs: list[list[list[float]]] = []
        idx = 0
        for _ in range(self.num_envs):
            cars: list[list[float]] = []
            for _ in range(self.cars_per_env):
                cars.append(raw[idx : idx + RL_OBS_DIM])
                idx += RL_OBS_DIM
            envs.append(cars)
        return envs

    def _rew_to_nested_list(self) -> list[list[float]]:
        raw = list(self.rew_buf)
        envs: list[list[float]] = []
        idx = 0
        for _ in range(self.num_envs):
            envs.append(raw[idx : idx + self.cars_per_env])
            idx += self.cars_per_env
        return envs

    def _info_to_nested_list(self) -> list[list[float]]:
        raw = list(self.info_buf)
        return [raw[e * 4 : e * 4 + 4] for e in range(self.num_envs)]


class RLNNPolicy:
    """Wrapper around C RLNNHandle* for RLNN v1/v2/v3 binary policy inference."""

    def __init__(
        self,
        path: Union[str, Path],
        lib_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self._lib = load_library(lib_path)
        encoded = os.fspath(path).encode("utf-8")
        self._handle = self._lib.rl_nn_load(encoded)
        if not self._handle:
            raise ValueError(f"rl_nn_load failed for path: {path}")
        self._obs_buf = (ctypes.c_float * RL_OBS_DIM)()
        self._obs64_buf = (ctypes.c_float * RL_OBS_DIM_V2)()
        self._obs88_buf = (ctypes.c_float * RL_OBS_DIM_V3)()
        self._logits_buf = (ctypes.c_float * RL_ACT_LOGITS_DIM)()

    def __enter__(self) -> "RLNNPolicy":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.rl_nn_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _require_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("RLNNPolicy has been closed")
        return self._handle

    def forward_logits(self, obs_52: Any) -> Any:
        h = self._require_handle()
        obs_ptr, _keepalive = _obs_to_float_ptr(obs_52, self._obs_buf)
        if HAS_NUMPY:
            out = np.empty((RL_ACT_LOGITS_DIM,), dtype=np.float32)
            rc = self._lib.rl_nn_forward_logits(
                h, obs_ptr, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
            if rc != 0:
                raise ValueError("rl_nn_forward_logits failed (invalid or non-finite obs)")
            return out
        rc = self._lib.rl_nn_forward_logits(
            h, obs_ptr, ctypes.cast(self._logits_buf, ctypes.POINTER(ctypes.c_float))
        )
        if rc != 0:
            raise ValueError("rl_nn_forward_logits failed (invalid or non-finite obs)")
        return [float(self._logits_buf[i]) for i in range(RL_ACT_LOGITS_DIM)]

    def eval_input(self, obs_52: Any) -> RLCarInput:
        h = self._require_handle()
        obs_ptr, _keepalive = _obs_to_float_ptr(obs_52, self._obs_buf)
        out = RLCarInput()
        rc = self._lib.rl_nn_eval_input(h, obs_ptr, ctypes.byref(out))
        if rc != 0:
            raise ValueError("rl_nn_eval_input failed (invalid or non-finite obs)")
        return out

    def eval_input_v2(
        self,
        obs_64: Any,
        temperature: float = 0.0,
        rng_state: int = 0,
    ) -> RLCarInput:
        h = self._require_handle()
        obs_ptr, _keepalive = _obs_to_float_ptr(
            obs_64, self._obs64_buf, dim=RL_OBS_DIM_V2
        )
        rng = ctypes.c_uint32(int(rng_state) & 0xFFFFFFFF)
        out = RLCarInput()
        rc = self._lib.rl_nn_eval_input_v2(
            h,
            obs_ptr,
            float(temperature),
            ctypes.byref(rng),
            ctypes.byref(out),
            ctypes.POINTER(ctypes.c_float)(),
        )
        if rc != 0:
            raise ValueError("rl_nn_eval_input_v2 failed (invalid policy version or obs)")
        return out

    def eval_input_v3(
        self,
        obs_88: Any,
        temperature: float = 0.0,
        rng_state: int = 0,
    ) -> RLCarInput:
        h = self._require_handle()
        obs_ptr, _keepalive = _obs_to_float_ptr(
            obs_88, self._obs88_buf, dim=RL_OBS_DIM_V3
        )
        rng = ctypes.c_uint32(int(rng_state) & 0xFFFFFFFF)
        out = RLCarInput()
        rc = self._lib.rl_nn_eval_input_v3(
            h,
            obs_ptr,
            float(temperature),
            ctypes.byref(rng),
            ctypes.byref(out),
            ctypes.POINTER(ctypes.c_float)(),
        )
        if rc != 0:
            raise ValueError("rl_nn_eval_input_v3 failed (invalid policy version or obs)")
        return out

    def eval_input_v3_masked(
        self,
        obs_88: Any,
        mask_90: Optional[Any] = None,
        use_v6_lut: bool = False,
        temperature: float = 0.0,
        rng_state: int = 0,
    ) -> Tuple[RLCarInput, int, List[float]]:
        h = self._require_handle()
        obs_ptr, _keepalive = _obs_to_float_ptr(
            obs_88, self._obs88_buf, dim=RL_OBS_DIM_V3
        )
        if mask_90 is None:
            mask_ptr = ctypes.POINTER(ctypes.c_uint8)()
            _mask_keep = None
        else:
            if HAS_NUMPY and isinstance(mask_90, np.ndarray):
                m_arr = np.ascontiguousarray(mask_90, dtype=np.uint8)
                mask_ptr = m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                _mask_keep = m_arr
            else:
                m_buf = (ctypes.c_uint8 * RL_ACT_LOGITS_DIM_V2)(*(int(x) for x in mask_90))
                mask_ptr = m_buf
                _mask_keep = m_buf
        rng = ctypes.c_uint32(int(rng_state) & 0xFFFFFFFF)
        out = RLCarInput()
        act8 = (ctypes.c_float * RL_ACT_CHANNELS)()
        rc = self._lib.rl_nn_eval_input_v3_masked(
            h,
            obs_ptr,
            mask_ptr,
            1 if use_v6_lut else 0,
            float(temperature),
            ctypes.byref(rng),
            ctypes.byref(out),
            act8,
        )
        if rc != 0:
            raise ValueError("rl_nn_eval_input_v3_masked failed (invalid policy version or obs)")
        return out, int(rng.value), [float(act8[i]) for i in range(RL_ACT_CHANNELS)]


__all__ = [
    "BOT_BRONZE",
    "BOT_CHAMPION",
    "BOT_DIAMOND",
    "BOT_GOLD",
    "BOT_GRANDCHAMP",
    "BOT_NEURAL",
    "BOT_PLATINUM",
    "BOT_SILVER",
    "BOT_SSL",
    "HAS_NUMPY",
    "MODE_FREEPLAY",
    "MODE_SOCCAR",
    "RLBallState",
    "RLBatchConfig",
    "RLBatchEnv",
    "RLCarInput",
    "RLCarState",
    "RLNNPolicy",
    "RLPhysicsWorld",
    "RLStepEvents",
    "RLV4RewardWeights",
    "RLV4Stats",
    "RL_ACT_CHANNELS",
    "RL_ACT_LOGITS_DIM",
    "RL_ACT_LOGITS_DIM_V2",
    "RL_MAX_CARS",
    "RL_NUM_LARGE_PADS",
    "RL_OBS_DIM",
    "RL_OBS_DIM_V2",
    "RL_OBS_DIM_V3",
    "RL_OBS_DIM_V4",
    "RLV6RewardWeights",
    "RLV6Stats",
    "RL_TICK_RATE",
    "find_library_path",
    "load_library",
]
