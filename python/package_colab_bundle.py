#!/usr/bin/env python3
"""Package headless rl_physics C++ & Python sources into a self-contained Colab notebook.

Emits pure ASCII base64-encoded tar.gz payload inside colab/rl_physics_ppo_selfplay.ipynb,
supports --emit-cells-json for colab-proxy-mcp cell population, and --verify for
full end-to-end bundle extraction, g++ compilation, and smoke testing.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent

GXX_COMPILE_CMD = [
    "g++",
    "-O3",
    "-std=c++20",
    "-fPIC",
    "-shared",
    "-Isrc",
    "src/physics/arena.cpp",
    "src/physics/boost_pads.cpp",
    "src/physics/ball_physics.cpp",
    "src/physics/car_physics.cpp",
    "src/physics/collision.cpp",
    "src/physics/replay_buffer.cpp",
    "src/physics/physics_world.cpp",
    "src/ai/ball_predictor.cpp",
    "src/ai/pid_controllers.cpp",
    "src/ai/mechanics.cpp",
    "src/ai/tactics.cpp",
    "src/ai/bot_controller.cpp",
    "src/game/kickoffs.cpp",
    "src/bridge/rl_nn_policy.cpp",
    "src/bridge/rl_physics_c.cpp",
    "-lm",
    "-pthread",
    "-o",
    "librl_physics_c.so",
]


def collect_bundle_files(repo_root: Path = REPO_ROOT) -> List[Path]:
    """Return deterministic sorted list of relative paths for the headless Colab bundle."""
    files: List[Path] = []
    for rel_dir in ("src/core", "src/math", "src/physics", "src/ai", "src/bridge"):
        dir_path = repo_root / rel_dir
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Missing required directory: {dir_path}")
        for entry in sorted(dir_path.iterdir()):
            if entry.is_file():
                files.append(entry.relative_to(repo_root))

    explicit_files = (
        Path("src/game/kickoffs.hpp"),
        Path("src/game/kickoffs.cpp"),
        Path("python/rl_physics_bridge.py"),
        Path("python/ppo_selfplay.py"),
        Path("python/train_bc_ppo.py"),
        Path("python/train_player_data.py"),
        Path("python/train_v4_rocketsim.py"),
        Path("python/train_v5_foresight.py"),
        Path("python/train_v6_master.py"),
        Path("python/eval_v5_ablation.py"),
        Path("python/analyze_match_v3.py"),
        Path("python/inspect_player_data.py"),
        Path("python/eval_policy.py"),
        Path("artifacts/rl_policy_v4_3_best.bin"),
        Path("artifacts/rl_policy_v5_best.bin"),
        Path("tests/test_bridge.py"),
    )
    for rel in explicit_files:
        full = repo_root / rel
        if not full.is_file():
            raise FileNotFoundError(f"Missing required file: {full}")
        files.append(rel)

    # Deduplicate & sort deterministically
    return sorted(set(files), key=lambda p: p.as_posix())


def build_tar_gz_b64(repo_root: Path = REPO_ROOT) -> str:
    """Create deterministic compressed tar.gz of headless bundle and return pure ASCII base64."""
    files = collect_bundle_files(repo_root)
    raw_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=raw_buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            for rel in files:
                src = repo_root / rel
                data = src.read_bytes()
                ti = tarfile.TarInfo(name=rel.as_posix())
                ti.size = len(data)
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = "root"
                ti.gname = "root"
                ti.mode = 0o755 if rel.suffix in (".py", ".sh") else 0o644
                tf.addfile(ti, io.BytesIO(data))
    b64_str = base64.b64encode(raw_buf.getvalue()).decode("ascii")
    # Ensure pure ASCII
    b64_str.encode("ascii")
    return b64_str


def _wrap_b64_literal(b64_str: str, width: int = 100) -> str:
    lines = [b64_str[i : i + width] for i in range(0, len(b64_str), width)]
    return "\n".join(lines)


def build_colab_cells(b64_str: str) -> List[Dict[str, str]]:
    """Construct the 5 modular pure-Python Colab code cells (pure ASCII)."""
    wrapped_b64 = _wrap_b64_literal(b64_str, width=100)
    compile_cmd_repr = repr(GXX_COMPILE_CMD)

    cell1 = """# Cell 1: GPU/CUDA, CPU cores, Python (torch, numpy), and g++ environment check
import os
import platform
import shutil
import subprocess
import sys

print("Python:", sys.version.replace("\\n", " "))
print("Platform:", platform.platform(), "| CPU cores:", os.cpu_count())

cuda_ok = False
dev_name = "cpu"
for pkg in ("numpy", "torch"):
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "unknown")
        extra = ""
        if pkg == "torch":
            cuda_ok = bool(mod.cuda.is_available())
            dev_name = mod.cuda.get_device_name(0) if cuda_ok else "cpu"
            extra = f" | cuda_available={cuda_ok} | device={dev_name}"
        print(f"{pkg}: {ver}{extra}")
    except ImportError as exc:
        print(f"{pkg}: NOT INSTALLED ({exc})")

if shutil.which("nvidia-smi"):
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and res.stdout.strip():
        print("nvidia-smi:", res.stdout.strip())
else:
    print("nvidia-smi: NOT FOUND (no GPU attached!)")

gxx = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True)
print("g++:", gxx.stdout.splitlines()[0])

if not cuda_ok:
    print("WARNING: CUDA GPU NOT AVAILABLE! Switch Colab runtime to GPU (T4/L4/A100) before training.")
"""

    cell2 = f"""# Cell 2: Extract rl_physics headless bundle into rl_colab_ws/ and compile librl_physics_c.so
import base64
import io
import os
import subprocess
import tarfile
from pathlib import Path

BUNDLE_B64 = \"\"\"
{wrapped_b64}
\"\"\"

WS = Path("/content/rl_colab_ws") if Path("/content").is_dir() else (Path.cwd() / "rl_colab_ws")
WS.mkdir(parents=True, exist_ok=True)

payload = base64.b64decode("".join(BUNDLE_B64.split()))
with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tf:
    tf.extractall(path=WS)

compile_cmd = {compile_cmd_repr}
print("Compiling librl_physics_c.so in", WS)
proc = subprocess.run(compile_cmd, cwd=WS, capture_output=True, text=True)
if proc.stdout:
    print(proc.stdout)
if proc.stderr:
    print(proc.stderr)
if proc.returncode != 0:
    raise RuntimeError(f"g++ compilation failed with exit code {{proc.returncode}}")

so_path = (WS / "librl_physics_c.so").resolve()
os.environ["RL_PHYSICS_LIB"] = str(so_path)
print(f"Built {{so_path}} ({{so_path.stat().st_size}} bytes)")
"""

    cell3 = """# Cell 3: Run headless bridge smoke tests & throughput benchmark
import os
import subprocess
import sys
from pathlib import Path

WS = Path("/content/rl_colab_ws") if Path("/content").is_dir() else (Path.cwd() / "rl_colab_ws")
env = os.environ.copy()
env["RL_PHYSICS_LIB"] = str((WS / "librl_physics_c.so").resolve())

proc = subprocess.Popen(
    [sys.executable, "-u", "tests/test_bridge.py"],
    cwd=WS,
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"tests/test_bridge.py failed with exit code {rc}")
"""

    cell4 = """# Cell 4: Heavy GPU PPO training run (V5 Foresight default, or v1 via RL_COLAB_TRAINER=v1)
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

WS = Path("/content/rl_colab_ws") if Path("/content").is_dir() else (Path.cwd() / "rl_colab_ws")
env = os.environ.copy()
env["RL_PHYSICS_LIB"] = str((WS / "librl_physics_c.so").resolve())

cuda_ok = torch.cuda.is_available()
if not cuda_ok and os.environ.get("RL_ALLOW_CPU", "0") != "1":
    raise RuntimeError(
        "CUDA GPU is NOT available! Switch Colab Runtime -> Change runtime type -> GPU (T4/L4/A100), "
        "or set RL_ALLOW_CPU=1 to override."
    )

trainer = os.environ.get("RL_COLAB_TRAINER", "v5").strip().lower()
gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"

if trainer == "v5":
    selfplay_envs = os.environ.get("RL_V5_SELFPLAY_ENVS", "0")
    ppo_minutes = os.environ.get("RL_PPO_MAX_MINUTES", "75")
    ckpt_every_min = os.environ.get("RL_CKPT_EVERY_MIN", "15")
    print(
        f"Detected GPU: {gpu_name} (cpu_cores={os.cpu_count()}) | trainer=v5 -> "
        f"selfplay_envs={selfplay_envs}, ppo_minutes={ppo_minutes}, ckpt_every_min={ckpt_every_min}",
        flush=True,
    )
    cmd = [
        sys.executable,
        "-u",
        "python/train_v5_foresight.py",
        "--num-selfplay-envs", selfplay_envs,
        "--ppo-minutes", ppo_minutes,
        "--ckpt-every-min", ckpt_every_min,
        "--tick-skip", "4",
        "--ckpt-dir", "artifacts/checkpoints_v5",
        "--out-best-bin", "artifacts/rl_policy_v5_best.bin",
        "--out-final-bin", "artifacts/rl_policy_v5_final.bin",
        "--out-bc-bin", "artifacts/rl_policy_v5_init.bin",
    ]
    ws_v2 = WS / "artifacts" / "rl_policy_v4_3_best.bin"
    if ws_v2.is_file():
        cmd.extend(["--warmstart-v2-bin", "artifacts/rl_policy_v4_3_best.bin"])
    else:
        cmd.append("--from-scratch")

    resume_ckpt = WS / "artifacts" / "checkpoints_v5" / "v5_latest.pt"
    if os.environ.get("RL_PPO_RESUME", "0") == "1" and resume_ckpt.is_file():
        cmd.extend(["--resume-ckpt", str(resume_ckpt)])

    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=WS,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"python/train_v5_foresight.py failed with exit code {rc}")

    drive_dir = Path("/content/drive/MyDrive/rl_physics_checkpoints_v5")
    if Path("/content/drive/MyDrive").is_dir():
        drive_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("rl_policy_v5_best.bin", "rl_policy_v5_final.bin", "rl_policy_v5_init.bin"):
            src = WS / "artifacts" / fname
            if src.is_file():
                shutil.copy2(src, drive_dir / fname)
                print("Copied to Drive:", drive_dir / fname)
        ckpt_src_dir = WS / "artifacts" / "checkpoints_v5"
        if ckpt_src_dir.is_dir():
            ckpt_dst_dir = drive_dir / "checkpoints_v5"
            ckpt_dst_dir.mkdir(parents=True, exist_ok=True)
            for item in sorted(ckpt_src_dir.iterdir()):
                if item.is_file() and not item.name.endswith(".tmp"):
                    shutil.copy2(item, ckpt_dst_dir / item.name)
                    print("Copied to Drive:", ckpt_dst_dir / item.name)
    else:
        print("Google Drive not mounted at /content/drive/MyDrive; artifacts kept in", WS / "artifacts")
else:
    gpu_upper = gpu_name.upper()
    if "A100" in gpu_upper or "H100" in gpu_upper:
        default_envs, default_steps, default_updates = "256", "128", "1800"
    elif "L4" in gpu_upper or "V100" in gpu_upper:
        default_envs, default_steps, default_updates = "128", "128", "2000"
    else:
        default_envs, default_steps, default_updates = "128", "128", "1500"

    updates = os.environ.get("RL_PPO_UPDATES", default_updates)
    num_envs = os.environ.get("RL_PPO_NUM_ENVS", default_envs)
    rollout_steps = os.environ.get("RL_PPO_ROLLOUT_STEPS", default_steps)
    max_minutes = os.environ.get("RL_PPO_MAX_MINUTES", "0")
    log_interval = os.environ.get("RL_PPO_LOG_INTERVAL", "50")
    save_interval = os.environ.get("RL_PPO_SAVE_INTERVAL", "100")
    eval_interval = os.environ.get("RL_PPO_EVAL_INTERVAL", "100")

    print(
        f"Detected GPU: {gpu_name} (cpu_cores={os.cpu_count()}) | trainer={trainer} -> "
        f"num_envs={num_envs}, rollout_steps={rollout_steps}, updates={updates}, max_minutes={max_minutes}",
        flush=True,
    )

    cmd = [
        sys.executable,
        "-u",
        "python/ppo_selfplay.py",
        "--updates", updates,
        "--num-envs", num_envs,
        "--rollout-steps", rollout_steps,
        "--tick-skip", "8",
        "--max-episode-ticks", "3600",
        "--log-interval", log_interval,
        "--save-interval", save_interval,
        "--eval-interval", eval_interval,
        "--max-minutes", max_minutes,
        "--out-bin", "artifacts/rl_policy.bin",
        "--out-best-bin", "artifacts/rl_policy_best.bin",
        "--out-ckpt", "artifacts/ppo_checkpoint.pt",
    ]
    resume_ckpt = WS / "artifacts" / "ppo_checkpoint.pt"
    if os.environ.get("RL_PPO_RESUME", "0") == "1" and resume_ckpt.is_file():
        cmd.extend(["--resume", str(resume_ckpt)])

    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=WS,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"python/ppo_selfplay.py failed with exit code {rc}")

    drive_dir = Path("/content/drive/MyDrive/rl_physics_checkpoints")
    if Path("/content/drive/MyDrive").is_dir():
        drive_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("rl_policy.bin", "rl_policy_best.bin", "ppo_checkpoint.pt"):
            src = WS / "artifacts" / fname
            if src.is_file():
                shutil.copy2(src, drive_dir / fname)
                print("Copied to Drive:", drive_dir / fname)
    else:
        print("Google Drive not mounted at /content/drive/MyDrive; artifacts kept in", WS / "artifacts")
"""

    cell5 = """# Cell 5: fp32 PyTorch vs C++ RLNNPolicy parity check, kickoff smoke & base64 export
import base64
import os
import subprocess
import sys
from pathlib import Path

import torch

WS = Path("/content/rl_colab_ws") if Path("/content").is_dir() else (Path.cwd() / "rl_colab_ws")
os.environ["RL_PHYSICS_LIB"] = str((WS / "librl_physics_c.so").resolve())
if str(WS / "python") not in sys.path:
    sys.path.insert(0, str(WS / "python"))

from rl_physics_bridge import RLNNPolicy, RLPhysicsWorld

trainer = os.environ.get("RL_COLAB_TRAINER", "v5").strip().lower()

if trainer == "v5":
    from train_v5_foresight import ActorV3, verify_rlnn_v3_parity

    ckpt_path = WS / "artifacts" / "checkpoints_v5" / "v5_latest.pt"
    if not ckpt_path.is_file():
        ckpt_path = WS / "artifacts" / "checkpoints_v5" / "v5_final.pt"
    best_bin_path = WS / "artifacts" / "rl_policy_v5_best.bin"
    final_bin_path = WS / "artifacts" / "rl_policy_v5_final.bin"
    parity_bin_path = final_bin_path if final_bin_path.is_file() else best_bin_path
    export_path = best_bin_path if best_bin_path.is_file() else final_bin_path

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = ActorV3(256)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    max_abs_diff = verify_rlnn_v3_parity(
        actor,
        parity_bin_path,
        num_samples=32,
        tol=1e-5,
        lib_path=WS / "librl_physics_c.so",
    )
    print(f"V5 RLNN v3 parity check PASSED ({parity_bin_path.name}): max_abs_diff={max_abs_diff:.6e} (< 1e-5)")

    with RLPhysicsWorld(1, 0, lib_path=WS / "librl_physics_c.so") as w:
        w.reset_kickoff(1, 0)
        obs88 = w.build_obs88(0)
        with RLNNPolicy(export_path, lib_path=WS / "librl_physics_c.so") as pol:
            ci = pol.eval_input_v3(obs88, temperature=0.0, rng_state=1)
            print(
                f"V5 kickoff greedy action: throttle={ci.throttle:.1f} steer={ci.steer:.1f} "
                f"jump={ci.jump} boost={ci.boost} handbrake={ci.handbrake}"
            )
else:
    from ppo_selfplay import ActorCritic, verify_rlnn_parity

    ckpt_path = WS / "artifacts" / "ppo_checkpoint.pt"
    bin_path = WS / "artifacts" / "rl_policy.bin"
    best_bin_path = WS / "artifacts" / "rl_policy_best.bin"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    agent = ActorCritic()
    agent.actor.load_state_dict(ckpt["actor_state_dict"])
    agent.eval()

    max_abs_diff = verify_rlnn_parity(
        agent.actor,
        bin_path,
        num_samples=32,
        tol=1e-5,
        lib_path=WS / "librl_physics_c.so",
    )
    print(f"Parity check PASSED: max_abs_diff={max_abs_diff:.6e} (< 1e-5)")

    eval_cmd = [
        sys.executable,
        "-u",
        "python/eval_policy.py",
        "--policy",
        str(bin_path),
        "--episodes",
        "25",
    ]
    if best_bin_path.is_file():
        eval_cmd.extend(["--opponent", str(best_bin_path)])
    subprocess.run(eval_cmd, cwd=WS, env=os.environ.copy(), check=True)

    with RLPhysicsWorld(1, 0, lib_path=WS / "librl_physics_c.so") as w:
        w.reset_kickoff(1, 0)
        obs0 = w.build_obs(0)
        with RLNNPolicy(bin_path, lib_path=WS / "librl_physics_c.so") as pol:
            ci = pol.eval_input(obs0)
            print(
                f"Kickoff greedy action: throttle={ci.throttle:.1f} steer={ci.steer:.1f} "
                f"jump={ci.jump} boost={ci.boost} handbrake={ci.handbrake}"
            )

    export_path = bin_path

bin_b64 = base64.b64encode(export_path.read_bytes()).decode("ascii")
print(f"Exporting {export_path.name} ({export_path.stat().st_size} bytes)")
print("===RLNN_BIN_B64_START===")
print(bin_b64)
print("===RLNN_BIN_B64_END===")
"""

    cells = [
        {"cell_type": "code", "source": cell1},
        {"cell_type": "code", "source": cell2},
        {"cell_type": "code", "source": cell3},
        {"cell_type": "code", "source": cell4},
        {"cell_type": "code", "source": cell5},
    ]
    for idx, c in enumerate(cells):
        c["source"].encode("ascii")
        if not c["source"].strip():
            raise ValueError(f"Empty cell {idx}")
    return cells


def build_nbformat4(cells: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    """Convert cell dicts into a valid nbformat 4.5 notebook dictionary."""
    nb_cells = []
    for idx, c in enumerate(cells):
        src_lines = c["source"].splitlines(keepends=True)
        nb_cells.append(
            {
                "cell_type": c["cell_type"],
                "id": f"rl-physics-cell-{idx + 1}",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": src_lines,
            }
        )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
            "accelerator": "GPU",
        },
        "cells": nb_cells,
    }


def validate_notebook_json(ipynb_path: Path) -> List[Dict[str, str]]:
    """Validate nbformat 4 structure and pure ASCII cell sources."""
    raw = ipynb_path.read_text(encoding="ascii")
    nb = json.loads(raw)
    if nb.get("nbformat") != 4:
        raise ValueError(f"Expected nbformat == 4, got {nb.get('nbformat')}")
    cells = nb.get("cells")
    if not isinstance(cells, list) or len(cells) != 5:
        raise ValueError(f"Expected 5 cells, got {len(cells) if isinstance(cells, list) else type(cells)}")
    out: List[Dict[str, str]] = []
    for i, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            raise ValueError(f"Cell {i} is not code")
        src = "".join(cell.get("source", []))
        src.encode("ascii")
        out.append({"cell_type": "code", "source": src})
    return out


def verify_bundle_end_to_end(ipynb_path: Path) -> None:
    """Validate notebook JSON, extract Cell 2 bundle into temp dir, compile with g++, and run tests/test_bridge.py."""
    cells = validate_notebook_json(ipynb_path)
    cell2_src = cells[1]["source"]

    m = re.search(r'BUNDLE_B64\s*=\s*"""\s*(.*?)\s*"""', cell2_src, re.DOTALL)
    if not m:
        raise RuntimeError("Could not locate BUNDLE_B64 in Cell 2")
    b64_clean = "".join(m.group(1).split())
    b64_clean.encode("ascii")
    payload = base64.b64decode(b64_clean)

    with tempfile.TemporaryDirectory(prefix="rl_colab_verify_") as tmp:
        ws = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tf:
            tf.extractall(path=ws)

        print(f"[verify] Extracted bundle ({len(payload)} bytes tar.gz) to {ws}")
        compile_res = subprocess.run(
            GXX_COMPILE_CMD, cwd=ws, capture_output=True, text=True
        )
        if compile_res.returncode != 0:
            raise RuntimeError(
                f"g++ compile failed:\nSTDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}"
            )
        so_path = ws / "librl_physics_c.so"
        if not so_path.is_file():
            raise RuntimeError("librl_physics_c.so was not produced")
        print(f"[verify] Compiled {so_path} ({so_path.stat().st_size} bytes)")

        env = os.environ.copy()
        env["RL_PHYSICS_LIB"] = str(so_path)
        test_res = subprocess.run(
            [sys.executable, "tests/test_bridge.py"],
            cwd=ws,
            env=env,
            capture_output=True,
            text=True,
        )
        print(test_res.stdout, end="")
        if test_res.stderr:
            print(test_res.stderr, end="", file=sys.stderr)
        if test_res.returncode != 0:
            raise RuntimeError(f"tests/test_bridge.py failed with {test_res.returncode}")

        # Also verify ppo_selfplay.py --smoke works inside extracted bundle
        ppo_res = subprocess.run(
            [sys.executable, "python/ppo_selfplay.py", "--smoke"],
            cwd=ws,
            env=env,
            capture_output=True,
            text=True,
        )
        print(ppo_res.stdout, end="")
        if ppo_res.stderr:
            print(ppo_res.stderr, end="", file=sys.stderr)
        if ppo_res.returncode != 0:
            raise RuntimeError(f"python/ppo_selfplay.py --smoke failed with {ppo_res.returncode}")

        # Verify train_v5_foresight.py --smoke works inside extracted bundle
        v5_res = subprocess.run(
            [sys.executable, "python/train_v5_foresight.py", "--smoke"],
            cwd=ws,
            env=env,
            capture_output=True,
            text=True,
        )
        print(v5_res.stdout, end="")
        if v5_res.stderr:
            print(v5_res.stderr, end="", file=sys.stderr)
        if v5_res.returncode != 0:
            raise RuntimeError(f"python/train_v5_foresight.py --smoke failed with {v5_res.returncode}")

    print("[verify] ALL BUNDLE CHECKS PASSED")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate self-contained Colab notebook & verify headless bundle."
    )
    parser.add_argument(
        "--out-ipynb",
        type=Path,
        default=REPO_ROOT / "colab" / "rl_physics_ppo_selfplay.ipynb",
        help="Output .ipynb path",
    )
    parser.add_argument(
        "--emit-cells-json",
        type=Path,
        default=None,
        help="Optional path to write list of {cell_type, source} JSON dicts",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Validate .ipynb, extract bundle in temp dir, compile with g++, and run tests/test_bridge.py",
    )
    args = parser.parse_args(argv)

    b64_str = build_tar_gz_b64(REPO_ROOT)
    cells = build_colab_cells(b64_str)
    nb = build_nbformat4(cells)

    args.out_ipynb.parent.mkdir(parents=True, exist_ok=True)
    args.out_ipynb.write_text(
        json.dumps(nb, indent=2, ensure_ascii=True) + "\n", encoding="ascii"
    )
    print(
        f"[package_colab_bundle] Wrote {args.out_ipynb} "
        f"({args.out_ipynb.stat().st_size} bytes, b64_len={len(b64_str)})"
    )

    if args.emit_cells_json is not None:
        args.emit_cells_json.parent.mkdir(parents=True, exist_ok=True)
        args.emit_cells_json.write_text(
            json.dumps(cells, indent=2, ensure_ascii=True) + "\n", encoding="ascii"
        )
        print(f"[package_colab_bundle] Wrote cells JSON to {args.emit_cells_json}")

    if args.verify:
        verify_bundle_end_to_end(args.out_ipynb)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
