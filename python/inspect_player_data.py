#!/usr/bin/env python3
"""Inspect recorded RLPD v1 (human-only) and v2 (full match: human + bots + outcomes) files."""

from __future__ import annotations

import pathlib
import struct
import sys

RLPD_MAGIC = 0x44504C52


def inspect_dir(data_dir: pathlib.Path = pathlib.Path("replays/player_data")) -> int:
    if not data_dir.is_dir():
        print(f"No match data directory yet: {data_dir}")
        return 0
    files = sorted(data_dir.glob("*.rldata"))
    if not files:
        print(f"No .rldata files found in {data_dir}")
        return 0

    hdr_fmt = struct.Struct("<6I")
    rec_v1 = struct.Struct("<52f8f")
    rec_v2 = struct.Struct("<52f8fIHBBBbHf")

    tot_n = tot_hum = tot_bot = tot_pos = tot_neg = tot_touches = 0
    for f in files:
        raw = f.read_bytes()
        if len(raw) < 24:
            continue
        magic, ver, obs_d, act_d, stride, count = hdr_fmt.unpack_from(raw, 0)
        if magic != RLPD_MAGIC or obs_d != 52 or act_d != 8:
            print(f"  [SKIP] {f.name}: invalid header")
            continue
        if ver == 1:
            n = min(count, (len(raw) - 24) // rec_v1.size)
            tot_n += n
            tot_hum += n
            print(f"  [v1] {f.name:42s} | {n:6,d} human samples (~{n/30.0:5.1f}s)")
        elif ver == 2:
            n = min(count, (len(raw) - 24) // rec_v2.size)
            hum = bot = pos = neg = tch = jmp = bst = 0
            for i in range(n):
                vals = rec_v2.unpack_from(raw, 24 + i * rec_v2.size)
                act = vals[52:60]
                flags = vals[63]
                outcome = vals[65]
                if flags & 1:
                    hum += 1
                    if act[5] >= 0.5:
                        jmp += 1
                    if act[6] >= 0.5:
                        bst += 1
                else:
                    bot += 1
                if flags & 4:
                    tch += 1
                if outcome > 0:
                    pos += 1
                elif outcome < 0:
                    neg += 1
            tot_n += n
            tot_hum += hum
            tot_bot += bot
            tot_pos += pos
            tot_neg += neg
            tot_touches += tch
            print(
                f"  [v2] {f.name:42s} | {n:6,d} samples (hum={hum:5,d} bot={bot:5,d}) | "
                f"goals(+/-)={pos}/{neg} touches={tch} | hum_boost={100*bst/max(1,hum):4.1f}% hum_jump={100*jmp/max(1,hum):4.1f}%"
            )

    print(
        f"\nTOTAL: {len(files)} files | {tot_n:,d} samples (human={tot_hum:,d}, bot={tot_bot:,d}) | "
        f"goal_labeled (+{tot_pos:,d} / -{tot_neg:,d}) | touches={tot_touches:,d}"
    )
    return 0


if __name__ == "__main__":
    d = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("replays/player_data")
    raise SystemExit(inspect_dir(d))
