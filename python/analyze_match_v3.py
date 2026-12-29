#!/usr/bin/env python3
"""Detailed RLPD v3 Match Analyzer & V5-Baseline Scorecard.

Compares Human vs Bot telemetry from any recorded RLPD v3 match (md_*.rldata)
against the V5 8-2 baseline (md_20261229_124235_soccar_1v1.rldata) and prints
goal-by-goal breakdown + target pass/fail indicators.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import struct
import sys
from typing import Dict, Tuple

RLPD_MAGIC = 0x44504C52
HDR_FMT = struct.Struct("<6I")
REC_V3 = struct.Struct("<52f8fIHBBBbHfQfI3f5f2h4Bb5BbB")
assert REC_V3.size == 320


def analyze_v3(path: pathlib.Path) -> int:
    raw = path.read_bytes()
    if len(raw) < 24:
        print(f"File too small: {path}", file=sys.stderr)
        return 1
    magic, ver, od, ad, stride, count = HDR_FMT.unpack_from(raw, 0)
    if magic != RLPD_MAGIC or ver != 3 or od != 52 or ad != 8:
        print(f"Expected RLPD v3 (got ver={ver}, obs={od}, act={ad}): {path}", file=sys.stderr)
        return 1

    n_rec = min(count, (len(raw) - 24) // REC_V3.size)
    stats: Dict[str, Dict] = {}
    for k in ("H", "B"):
        stats[k] = {
            "n": 0,
            "gnd": 0,
            "gnd_hb": 0,
            "air": 0,
            "spd": 0.0,
            "max_spd": 0.0,
            "supersonic": 0,
            "boost_sum": 0.0,
            "bst_hold": 0,
            "bst_empty": 0,
            "hb_hold": 0,
            "tch": 0,
            "imp": 0.0,
            "max_imp": 0.0,
            "big": 0,
            "sm": 0,
            "b_amt": 0,
            "neural": 0,
            "ft": 0,
            "air_hit": 0,
            "esv": 0,
            "dm": 0,
            "diff": set(),
            "last": (0, 0, 0, 0, 0, 0),
        }

    segs: Dict[int, Dict] = {}
    spin_sum = 0.0
    spin_max = 0.0

    for i in range(n_rec):
        v = REC_V3.unpack_from(raw, 24 + i * REC_V3.size)
        obs = v[:52]
        act = v[52:60]
        tick, seg, cid, flags, diff, outcome, flags2, imp = v[60:68]
        (
            _pads_mask,
            time_rem,
            callout,
            bav0,
            bav1,
            bav2,
            g_spd,
            car_spd,
            _air_t,
            _bb_spd,
            _hb_val,
            blue_s,
            orange_s,
            demos,
            shots,
            saves,
            goals,
            _lt_cid,
            _phase,
            tch_w,
            b_amt,
            _tsz,
            _mode,
            sc_cid,
            _,
        ) = v[68:]

        k = "H" if (flags & 1) else "B"
        s = stats[k]
        s["n"] += 1
        s["diff"].add(diff)
        s["spd"] += car_spd
        if car_spd > s["max_spd"]:
            s["max_spd"] = car_spd
        bst_val = obs[24] * 100.0
        s["boost_sum"] += bst_val
        on_g = bool(flags2 & 8)
        if on_g:
            s["gnd"] += 1
            if act[7] >= 0.5:
                s["gnd_hb"] += 1
        else:
            s["air"] += 1
        if act[6] >= 0.5:
            s["bst_hold"] += 1
            if bst_val < 1.0:
                s["bst_empty"] += 1
        if act[7] >= 0.5:
            s["hb_hold"] += 1
        if flags2 & 4:
            s["supersonic"] += 1
        if flags & 4:
            s["tch"] += max(1, tch_w)
            s["imp"] += imp
            if imp > s["max_imp"]:
                s["max_imp"] = imp
        if flags & 16:
            s["big"] += 1
        elif flags & 8:
            s["sm"] += 1
        s["b_amt"] += b_amt
        if flags2 & 1024:
            s["neural"] += 1
        if callout & 2:
            s["ft"] += 1
        if callout & 4:
            s["air_hit"] += 1
        if callout & 8:
            s["esv"] += 1
        if callout & 16:
            s["dm"] += 1
        s["last"] = (goals, shots, saves, demos, blue_s, orange_s)

        sp = math.sqrt(bav0 * bav0 + bav1 * bav1 + bav2 * bav2)
        spin_sum += sp
        if sp > spin_max:
            spin_max = sp

        if seg not in segs:
            segs[seg] = {
                "t0": tick,
                "t1": tick,
                "tr0": time_rem,
                "tr1": time_rem,
                "g_spd": g_spd,
                "og": bool(flags2 & 128),
                "out_H": 0,
                "tch_H": 0,
                "tch_B": 0,
                "ft": None,
            }
        sg = segs[seg]
        sg["t1"] = tick
        sg["tr1"] = time_rem
        if g_spd > 0:
            sg["g_spd"] = g_spd
        if flags2 & 128:
            sg["og"] = True
        if k == "H" and outcome != 0:
            sg["out_H"] = outcome
        if flags & 4:
            if k == "H":
                sg["tch_H"] += max(1, tch_w)
            else:
                sg["tch_B"] += max(1, tch_w)
        if (callout & 2) and sg["ft"] is None:
            sg["ft"] = k

    h, b = stats["H"], stats["B"]
    hn, bn = max(1, h["n"]), max(1, b["n"])
    hg, bg = max(1, h["gnd"]), max(1, b["gnd"])
    hl, bl = h["last"], b["last"]

    print(f"=== RLPD v3 Match Report: {path.name} ({n_rec:,d} samples) ===")
    print(f"Score: Blue {hl[4]} - {hl[5]} Orange | Ball Spin avg={spin_sum/max(1,n_rec):.2f} max={spin_max:.2f} rad/s\n")
    print(f"{'Metric':24s} | {'Human':14s} | {'Bot':14s} | {'V5 Baseline':12s} | {'Target'}")
    print("-" * 86)

    b_bst = b["boost_sum"] / bn
    b_gnd_hb = 100.0 * b["gnd_hb"] / bg
    b_emp_bst = 100.0 * b["bst_empty"] / bn
    b_spd = b["spd"] / bn
    b_sup = 100.0 * b["supersonic"] / bn
    b_air = 100.0 * b["air"] / bn
    tot_ft = max(1, h["ft"] + b["ft"])
    b_ft_pct = 100.0 * b["ft"] / tot_ft

    rows: Tuple[Tuple[str, str, str, str, str], ...] = (
        ("G / S / Sv / D", f"{hl[0]}/{hl[1]}/{hl[2]}/{hl[3]}", f"{bl[0]}/{bl[1]}/{bl[2]}/{bl[3]}", "2/3/2/0", "Competitive"),
        ("Avg Speed (km/h)", f"{h['spd']/hn:5.1f}", f"{b_spd:5.1f}", "37.0", ">= 47.0"),
        ("Supersonic %", f"{100*h['supersonic']/hn:5.1f}%", f"{b_sup:5.1f}%", "3.1%", ">= 10.0%"),
        ("Avg Boost", f"{h['boost_sum']/hn:5.1f}", f"{b_bst:5.1f}", "7.2", ">= 32.0"),
        ("Pads (Large / Small)", f"{h['big']}L / {h['sm']}S", f"{b['big']}L / {b['sm']}S", "4L / 37S", ">= 12L / 40S"),
        ("Ground Handbrake %", f"{100*h['gnd_hb']/hg:5.1f}%", f"{b_gnd_hb:5.1f}%", "46.1%", "< 8.0%"),
        ("Empty Boost Hold %", f"{100*h['bst_empty']/hn:5.1f}%", f"{b_emp_bst:5.1f}%", "29.5%", "== 0.0%"),
        ("Air Time %", f"{100*h['air']/hn:5.1f}%", f"{b_air:5.1f}%", "19.1%", "24-35%"),
        ("Kickoff First Touch", f"{h['ft']}/{tot_ft}", f"{b['ft']}/{tot_ft} ({b_ft_pct:.0f}%)", "0/11 (0%)", ">= 35%"),
        ("Touches (max imp)", f"{h['tch']} ({h['max_imp']/1000:.0f}k)", f"{b['tch']} ({b['max_imp']/1000:.0f}k)", "37 (148k)", ">= 45"),
        ("Callouts AIR/ESV/DM", f"{h['air_hit']}/{h['esv']}/{h['dm']}", f"{b['air_hit']}/{b['esv']}/{b['dm']}", "0/1/0", "AIR >= 1"),
    )
    for label, hv, bv, v5v, tgt in rows:
        print(f"{label:24s} | {hv:14s} | {bv:14s} | {v5v:12s} | {tgt}")

    print("\n--- Segments (Kickoff -> Goal) ---")
    for sid in sorted(segs):
        sg = segs[sid]
        dur = (sg["t1"] - sg["t0"]) / 120.0
        who = "HUMAN" if sg["out_H"] > 0 else ("BOT" if sg["out_H"] < 0 else "END")
        og = " (OG)" if sg["og"] else ""
        print(
            f"  Seg {sid:2d} | {dur:5.1f}s ({sg['tr0']:5.1f}->{sg['tr1']:5.1f}s) | "
            f"goal={who:5s}{og:5s} {sg['g_spd']:4.0f} km/h | FT={str(sg['ft']):4s} | "
            f"tch H={sg['tch_H']:2d} B={sg['tch_B']:2d}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze RLPD v3 match telemetry vs V5 baseline.")
    ap.add_argument(
        "file",
        nargs="?",
        default="",
        help="Path to .rldata file (default: latest v3 in build/linux/replays/player_data)",
    )
    args = ap.parse_args()
    if args.file:
        target = pathlib.Path(args.file)
    else:
        d = pathlib.Path("build/linux/replays/player_data")
        cands = sorted(d.glob("md_*.rldata"), key=lambda p: p.stat().st_mtime, reverse=True)
        target = None
        for c in cands:
            raw = c.read_bytes()
            if len(raw) >= 24 and HDR_FMT.unpack_from(raw, 0)[1] == 3:
                target = c
                break
        if target is None:
            print(f"No RLPD v3 files found in {d}", file=sys.stderr)
            return 1
    return analyze_v3(target)


if __name__ == "__main__":
    raise SystemExit(main())
