#!/usr/bin/env python3
"""
VroomGX — Dolphin Wii MEM1 Crash & Stack Trace Inspector.

Automatically locates a running Dolphin process, reads its emulated Wii MEM1
(24 MB shared memory mapping), inspects both the libogc exception stack
(`s_excptStack`) and main thread stack (`s_mainStack`), and symbolizes all
PowerPC return addresses against `wii/vroomgx.elf` using devkitPPC addr2line.
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

DEVKITPPC_IMAGE = "devkitpro/devkitppc:latest"
PPC_NM = "/opt/devkitpro/devkitPPC/bin/powerpc-eabi-nm"
PPC_ADDR2LINE = "/opt/devkitpro/devkitPPC/bin/powerpc-eabi-addr2line"


def find_dolphin_pid() -> int | None:
    best_pid: int | None = None
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode("latin1", "replace")
        except OSError:
            continue
        if "dolphin-emu" in cmdline and "bwrap" not in cmdline and "/bin/sh" not in cmdline:
            best_pid = pid
    return best_pid


def find_dolphin_mem1_fd(pid: int) -> Path | None:
    fd_dir = Path(f"/proc/{pid}/fd")
    try:
        for fd in fd_dir.iterdir():
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if "/dev/shm/dolphin-emu" in target:
                return fd
    except OSError:
        return None
    return None


def docker_prefix(use_sudo: bool) -> list[str]:
    return (["sudo", "docker"] if use_sudo else ["docker"]) + ["run", "--rm"]


def load_elf_symbols(elf_path: Path, use_sudo: bool) -> tuple[dict[str, int], int, int]:
    work_dir = elf_path.parent.resolve()
    cmd = docker_prefix(use_sudo) + [
        "-v", f"{work_dir}:/work:ro",
        "-w", "/work",
        DEVKITPPC_IMAGE,
        PPC_NM, "-n", elf_path.name,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    syms: dict[str, int] = {}
    text_lo = 0x80004000
    text_hi = 0x80200000
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            addr = int(parts[0], 16)
        except ValueError:
            continue
        sym_type, name = parts[1], parts[2]
        if name in {"s_excptStack", "s_mainStack", "_start", "__text_start", "_etext", "__etext"}:
            syms[name] = addr
        if sym_type in {"T", "t"} and 0x80003000 <= addr <= 0x817FFFFF:
            if name == "_start":
                text_lo = addr
    if "_etext" in syms:
        text_hi = syms["_etext"]
    elif "__etext" in syms:
        text_hi = syms["__etext"]
    return syms, text_lo, text_hi


def extract_stack_addrs(mem1: bytes, base_va: int, size: int, text_lo: int, text_hi: int, limit: int) -> list[tuple[int, int]]:
    start = base_va - 0x80000000
    if start < 0 or start + size > len(mem1):
        return []
    chunk = mem1[start:start + size]
    found: list[tuple[int, int]] = []
    for off in range(size - 4, -1, -4):
        val = struct.unpack(">I", chunk[off:off + 4])[0]
        if text_lo <= val <= text_hi and (val & 3) == 0:
            found.append((base_va + off, val))
            if len(found) >= limit:
                break
    return found


def symbolize(elf_path: Path, addrs: list[int], use_sudo: bool) -> dict[int, tuple[str, str]]:
    if not addrs:
        return {}
    unique = list(dict.fromkeys(addrs))
    work_dir = elf_path.parent.resolve()
    cmd = docker_prefix(use_sudo) + [
        "-v", f"{work_dir}:/work:ro",
        "-w", "/work",
        DEVKITPPC_IMAGE,
        PPC_ADDR2LINE, "-f", "-C", "-e", elf_path.name,
    ] + [hex(a) for a in unique]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = res.stdout.splitlines()
    out: dict[int, tuple[str, str]] = {}
    for idx, addr in enumerate(unique):
        fn = lines[idx * 2] if idx * 2 < len(lines) else "??"
        loc = lines[idx * 2 + 1] if idx * 2 + 1 < len(lines) else "??:?"
        out[addr] = (fn, loc)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Dolphin Wii MEM1 for VroomGX crashes & stack traces.")
    parser.add_argument("--elf", default="wii/vroomgx.elf", help="Path to vroomgx.elf (default: wii/vroomgx.elf)")
    parser.add_argument("--pid", type=int, default=None, help="Explicit Dolphin PID (auto-detected if omitted)")
    parser.add_argument("--limit", type=int, default=24, help="Max return addresses per stack (default: 24)")
    parser.add_argument("--no-sudo", action="store_true", help="Invoke docker without sudo")
    args = parser.parse_args()

    elf_path = Path(args.elf)
    if not elf_path.is_file():
        print(f"[ERROR] ELF not found: {elf_path}", file=sys.stderr)
        return 1

    pid = args.pid or find_dolphin_pid()
    if pid is None:
        print("[ERROR] No running dolphin-emu process found.", file=sys.stderr)
        return 1

    mem_fd = find_dolphin_mem1_fd(pid)
    if mem_fd is None:
        print(f"[ERROR] Could not locate Dolphin MEM1 shm fd under /proc/{pid}/fd.", file=sys.stderr)
        return 1

    print(f"[INFO] Dolphin PID={pid}  MEM1={mem_fd}  ELF={elf_path}")
    use_sudo = not args.no_sudo

    syms, text_lo, text_hi = load_elf_symbols(elf_path, use_sudo)
    exc_va = syms.get("s_excptStack")
    main_va = syms.get("s_mainStack")
    print(f"[INFO] .text=[{hex(text_lo)}..{hex(text_hi)}]  s_excptStack={hex(exc_va) if exc_va else 'N/A'}  s_mainStack={hex(main_va) if main_va else 'N/A'}")

    with open(mem_fd, "rb") as f:
        mem1 = f.read(24 * 1024 * 1024)

    # Check for any live formatted exception text in MEM1 (skipping .rodata format strings)
    hits = []
    for m in re.finditer(rb"Exception \([A-Z]{2,8}\)[^\x00]{0,120}|SRR0\s*=\s*[0-9A-Fa-f]+[^\n\x00]{0,80}", mem1):
        va = 0x80000000 + m.start()
        txt = m.group(0).decode("latin1", "replace").strip()
        if "%s" not in txt:
            hits.append((va, txt))
    if hits:
        print("\n=== Exception Text in MEM1 ===")
        for va, txt in hits[:10]:
            print(f"  {hex(va)}: {txt}")

    exc_entries = extract_stack_addrs(mem1, exc_va, 0x4000, text_lo, text_hi, args.limit) if exc_va else []
    main_entries = extract_stack_addrs(mem1, main_va + 0x1E000, 0x2000, text_lo, text_hi, args.limit) if main_va else []

    all_addrs = [a for _, a in exc_entries] + [a for _, a in main_entries]
    sym_map = symbolize(elf_path, all_addrs, use_sudo)

    def dump_stack(title: str, entries: list[tuple[int, int]]) -> None:
        print(f"\n=== {title} ===")
        if not entries:
            print("  (no .text return addresses found)")
            return
        for stack_loc, pc in entries:
            fn, loc = sym_map.get(pc, ("??", "??:?"))
            print(f"  [{hex(stack_loc)}] {hex(pc)}  {fn}")
            if loc != "??:?":
                print(f"      at {loc}")

    dump_stack("Exception / IRQ Stack (s_excptStack)", exc_entries)
    dump_stack("Main Thread Stack (s_mainStack top 8KB)", main_entries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
