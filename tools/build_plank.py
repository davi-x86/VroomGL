#!/usr/bin/env python3
"""
Parametric low-poly 3D automotive sculptor for the Rocket League Plank (Batmobile / Mantis stealth hypercar).
Ultra-wide, ultra-low futuristic stealth wedge:
  - Twin split nose prongs framing a recessed central F1 front wing & glowing xenon DRL blades
  - Broad razor-flat stealth fuselage spanning over 9-segment circular wheel arches (R=14.35, wheels R=12.5)
  - Narrow central fighter-jet canopy (Z_roof=29.8 — lowest profile in the game!)
  - Oversized central rear jet-turbine exhaust cannon + twin flanking crimson LED bars
  - Iconic twin swept vertical stealth bat-fins on the rear quarters (wing UV band)
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from car_sculpt_common import (
    ARCH_R, FRONT_AXLE_X, REAR_AXLE_X, WELL_INNER_Y, WHEEL_Z,
    MeshBuilder, clamp, lerp, smoothstep, wheel_arch_cutout,
)


def deck_z(x):
    # Ultra-low stealth plank height (Z ~ 14 at front deck -> 20.5 at rear deck)
    if x >= 20.0:
        return lerp(13.5, 18.8, smoothstep(52.0, 20.0, x))
    return lerp(18.8, 21.4, smoothstep(20.0, -52.0, x))


def belt_z(x):
    base = lerp(14.5, 22.8, smoothstep(52.0, -44.0, x))
    fb = 4.6 * math.exp(-((x - FRONT_AXLE_X) / 14.5) ** 2)
    rb = 3.2 * math.exp(-((x - REAR_AXLE_X) / 15.5) ** 2)
    tail_d = -1.8 * smoothstep(-46.0, -52.5, x)
    return base + fb + rb + tail_d


def half_w(x):
    # Ultra-wide armored stealth stance (up to 41.2 uu!)
    waist = 38.6
    ff = 2.6 * math.exp(-((x - FRONT_AXLE_X) / 15.0) ** 2)
    rf = 2.8 * math.exp(-((x - REAR_AXLE_X) / 16.5) ** 2)
    tail_t = -3.8 * smoothstep(-44.0, -52.5, x)
    return waist + ff + rf + tail_t


def shoulder_w(x):
    return half_w(x) - 3.6


def lower_z(x):
    if x < -45.0:
        return lerp(4.6, 8.6, smoothstep(-45.0, -52.5, x))
    return 4.6


def build_plank(obj_path, mtl_path):
    m = MeshBuilder("Plank")

    arch_angles = [0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5, 180.0]
    front_arch_xs = [FRONT_AXLE_X + ARCH_R * math.cos(math.radians(a)) for a in arch_angles]
    rear_arch_xs  = [REAR_AXLE_X  + ARCH_R * math.cos(math.radians(a)) for a in arch_angles]

    # Main armored fuselage runs from X = +52.5 (front fork crotch) back to X = -52.5
    stations_x = (
        [52.5]
        + front_arch_xs
        + [16.5, 8.0, 0.0, -8.0, -15.5]
        + rear_arch_xs
        + [-52.5]
    )

    xs = []
    for x in sorted(stations_x, reverse=True):
        if not xs or abs(x - xs[-1]) > 0.30:
            xs.append(x)

    rows = []
    in_fa, in_ra = [], []

    for x in xs:
        ym = half_w(x)
        ys = shoulder_w(x)
        zc = deck_z(x)
        zb = belt_z(x)
        zl = lower_z(x)

        fa_z = wheel_arch_cutout(x, FRONT_AXLE_X, ARCH_R, WHEEL_Z)
        ra_z = wheel_arch_cutout(x, REAR_AXLE_X, ARCH_R, WHEEL_Z)
        is_f = abs(x - FRONT_AXLE_X) <= ARCH_R + 0.15
        is_r = abs(x - REAR_AXLE_X) <= ARCH_R + 0.15
        in_fa.append(is_f)
        in_ra.append(is_r)

        az = max(zl, fa_z) if fa_z is not None else (max(zl, ra_z) if ra_z is not None else None)
        if az is not None:
            zb = max(zb, az + 1.75)
            z_flare = max(az + 0.85, lerp(zb, az, 0.42))
            z_lip = az
            y_lip = ym - 0.50
        else:
            z_flare = lerp(zb, zl, 0.42)
            z_lip = zl
            y_lip = ym - 1.6

        zr1 = lerp(zc, zb, 0.25)
        zr2 = lerp(zc, zb, 0.72)
        if az is not None:
            zr1 = max(zr1, az + 0.45)
            zr2 = max(zr2, az + 0.95)

        p0 = (x, 0.0,          zc)
        p1 = (x, ys * 0.40,    zr1)
        p2 = (x, ys * 0.78,    zr2)
        p3 = (x, ys,           zb)
        p4 = (x, ym,           z_flare)
        p5 = (x, y_lip,        z_lip)
        p6 = (x, WELL_INNER_Y, z_lip if az is not None else max(4.4, zl - 0.3))
        rows.append((p0, p1, p2, p3, p4, p5, p6))

    for i in range(len(xs) - 1):
        a, b = rows[i], rows[i + 1]
        m.add_quad_sym(a[0], a[1], b[1], b[0], "paint", sg=1, out_hint=(0.0, 0.05, 1.0))
        m.add_quad_sym(a[1], a[2], b[2], b[1], "paint", sg=1, out_hint=(0.0, 0.25, 0.95))
        m.add_quad_sym(a[2], a[3], b[3], b[2], "paint", sg=1, out_hint=(0.0, 0.55, 0.80))
        m.add_quad_sym(a[3], a[4], b[4], b[3], "paint", sg=2, out_hint=(0.0, 0.92, 0.30))
        m.add_quad_sym(a[4], a[5], b[5], b[4], "paint", sg=2, out_hint=(0.0, 0.96, -0.05))
        span_arch = (in_fa[i] and in_fa[i + 1]) or (in_ra[i] and in_ra[i + 1])
        m.add_quad_sym(a[5], a[6], b[6], b[5], "wheelwell" if span_arch else "trim",
                       sg=3, out_hint=(0.0, 0.0, -1.0))

    m.add_wheel_well_backplate(FRONT_AXLE_X, x_min=-52.0, x_max=52.5)
    m.add_wheel_well_backplate(REAR_AXLE_X,  x_min=-52.0, x_max=52.5)

    for x0, x1 in ((52.0, 22.0), (22.0, -18.0), (-18.0, -49.0)):
        m.add_quad((x0, WELL_INNER_Y, 4.5), (x0, -WELL_INNER_Y, 4.5),
                   (x1, -WELL_INNER_Y, 4.5), (x1, WELL_INNER_Y, 4.5),
                   "trim", sg=5, out_hint=(0.0, 0.0, -1.0))

    # =========================================================================
    # 2. ICONIC SPLIT BATMOBILE FRONT NOSE PRONGS + CENTRAL F1 FRONT WING!
    # =========================================================================
    # Close central front bulkhead at X = 52.5
    front = rows[0]
    for k in range(4):
        m.add_quad_sym(front[k], (52.5, front[k][1], 4.8), (52.5, front[k + 1][1], 4.8), front[k + 1],
                       "trim", sg=6, out_hint=(1.0, 0.0, 0.0))

    # Sculpted Twin Armored Front Nose Prongs extending forward from X = +52.5 to X = +75.0!
    # Cleanly forward of front wheel arch (X >= 52.5 -> >14.5 uu ahead of X=38 axle!)
    pr_sections = [
        # (x, y_in, y_out, z_bot, z_top_in, z_top_out)
        (52.5, 13.0, 39.0, 4.8, 15.8, 16.8),
        (60.0, 15.5, 37.0, 4.6, 13.8, 14.2),
        (68.0, 18.0, 33.5, 4.4, 11.4, 11.6),
        (75.0, 20.5, 29.0, 4.6,  8.8,  8.8),
    ]
    for k in range(len(pr_sections) - 1):
        a, b = pr_sections[k], pr_sections[k + 1]
        # Top painted prong deck
        m.add_quad_sym((a[0], a[1], a[4]), (a[0], a[2], a[5]), (b[0], b[2], b[5]), (b[0], b[1], b[4]),
                       "paint", sg=10, out_hint=(0.2, 0.0, 1.0))
        # Outer stealth cheek
        m.add_quad_sym((a[0], a[2], a[5]), (a[0], a[2], a[3]), (b[0], b[2], b[3]), (b[0], b[2], b[5]),
                       "paint", sg=11, out_hint=(0.1, 1.0, 0.0))
        # Inner canyon wall facing the center F1 wing
        m.add_quad_sym((a[0], a[1], a[3]), (a[0], a[1], a[4]), (b[0], b[1], b[4]), (b[0], b[1], b[3]),
                       "trim", sg=12, out_hint=(0.1, -1.0, 0.0))
        # Bottom of prong
        m.add_quad_sym((a[0], a[2], a[3]), (a[0], a[1], a[3]), (b[0], b[1], b[3]), (b[0], b[2], b[3]),
                       "trim", sg=12, out_hint=(0.0, 0.0, -1.0))
    # Cap front tips of prongs + glowing razor xenon DRL headlight blades on tips!
    tip = pr_sections[-1]
    m.add_quad_sym((tip[0], tip[1], tip[4]), (tip[0], tip[1], tip[3]),
                   (tip[0], tip[2], tip[3]), (tip[0], tip[2], tip[5]),
                   "paint", sg=13, out_hint=(1.0, 0.0, 0.0))
    # Glowing xenon LED headlight slits mounted cleanly atop nose prongs!
    m.add_quad_sym((74.2, 20.8, 9.6), (74.2, 28.4, 9.6), (65.0, 32.8, 12.8), (65.5, 18.8, 12.8),
                   "headlight", sg=14, out_hint=(0.35, 0.0, 0.92))

    # Central F1-Style Carbon Front Wing bridging the twin nose prongs!
    fw_b = [(58.0, -18.5, 4.4), (71.5, -20.5, 4.2), (71.5, 20.5, 4.2), (58.0, 18.5, 4.4)]
    fw_t = [(58.5, -18.5, 6.4), (71.0, -20.5, 5.4), (71.0, 20.5, 5.4), (58.5, 18.5, 6.4)]
    m.add_tapered_prism(fw_b, fw_t, "trim", "trim", "trim", sg=15)
    # Central stealth intake spine connecting front wing to bulkhead
    m.add_box((57.0, 0.0, 9.5), (5.5, 7.5, 3.6), "trim", sg=16)

    # Stealth armored side rocker skirts
    for x0, x1 in ((22.2, 10.0), (10.0, -4.0), (-4.0, -18.2)):
        y0, y1 = half_w(x0) + 0.4, half_w(x1) + 0.4
        m.add_quad_sym((x0, y0 - 0.3, 7.4), (x0, y0, 3.8), (x1, y1, 3.8), (x1, y1 - 0.3, 7.4),
                       "trim", sg=17, out_hint=(0.0, 1.0, 0.0))

    # =========================================================================
    # 3. NARROW FIGHTER-JET STEALTH CANOPY (Z_ROOF = 29.8 — LOWEST IN GAME!)
    # =========================================================================
    cowl_s = (26.0, 17.5, 18.5)
    c_bot  = (-24.0, 18.5, 21.0)
    deck_s = (-40.0, 16.0, 22.0)

    rf_c = (  7.0,  0.0, 29.2)
    rf_m = (  6.5,  7.5, 28.8)
    rf_s = (  6.0, 12.8, 27.6)

    rm_c = ( -6.0,  0.0, 29.8)
    rm_m = ( -6.0,  7.8, 29.3)
    rm_s = ( -6.0, 13.0, 28.0)

    rr_c = (-19.0,  0.0, 29.0)
    rr_m = (-19.0,  7.2, 28.5)
    rr_s = (-18.5, 12.2, 27.2)

    # Narrow stealth canopy spine (painted roof strip)
    m.add_quad_sym(rf_c, rf_m, rm_m, rm_c, "paint", sg=20, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rf_m, rf_s, rm_s, rm_m, "paint", sg=20, out_hint=(0.0, 0.2, 1.0))
    m.add_quad_sym(rm_c, rm_m, rr_m, rr_c, "paint", sg=20, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rm_m, rm_s, rr_s, rr_m, "paint", sg=20, out_hint=(0.0, 0.2, 1.0))

    # Fighter-jet wrap-around tinted canopy glass!
    ws_cb = (31.0,  0.0, 17.8)
    ws_mb = (29.0, 10.5, 18.0)
    ws_ct = ( 7.2,  0.0, 29.0)
    ws_mt = ( 6.8,  7.2, 28.6)
    m.add_quad_sym(ws_cb, ws_mb, ws_mt, ws_ct, "glass", sg=22, out_hint=(0.45, 0.1, 0.88))
    m.add_quad_sym(ws_mb, cowl_s, rf_s, ws_mt, "glass", sg=22, out_hint=(0.40, 0.45, 0.80))

    # Side canopy glass
    m.add_quad_sym(cowl_s, c_bot, rr_s, rf_s, "glass", sg=23, out_hint=(0.0, 0.88, 0.48))
    # Rear stealth spine sloping down to central jet turbine
    m.add_quad_sym(rr_c, rr_s, deck_s, (-42.0, 0.0, 21.5), "paint", sg=20, out_hint=(-0.35, 0.2, 0.90))
    m.add_quad_sym(c_bot, deck_s, rr_s, c_bot, "paint", sg=20, out_hint=(-0.2, 0.9, 0.4))
    m.add_tri_sym(c_bot, deck_s, rr_s, "paint", sg=20, out_hint=(-0.2, 0.9, 0.4))

    # =========================================================================
    # 4. CENTRAL JET-TURBINE EXHAUST CANNON, REAR LED BARS & TWIN BAT-FINS!
    # =========================================================================
    tail = rows[-1]  # X = -52.5
    t_top = [(-52.8, 0.0, 20.0), (-52.8, tail[1][1], 20.0), (-52.8, tail[2][1], 20.0), (-52.6, tail[3][1], 20.0)]
    t_bot = [(-52.8, 0.0,  9.5), (-52.8, tail[1][1],  9.5), (-52.8, tail[2][1],  9.5), (-52.8, tail[4][1] - 1.0, 9.5)]
    for k in range(3):
        m.add_quad_sym(tail[k], tail[k + 1], t_top[k + 1], t_top[k], "paint", sg=30, out_hint=(-1.0, 0.1, 0.05))
        m.add_quad_sym(t_top[k], t_top[k + 1], t_bot[k + 1], t_bot[k], "wheelwell", sg=31, out_hint=(-1.0, 0.1, 0.0))
    m.add_quad_sym(tail[3], tail[4], t_bot[3], t_top[3], "paint", sg=30, out_hint=(-0.8, 0.6, 0.0))
    m.add_tri_sym(tail[4], tail[5], t_bot[3], "paint", sg=30, out_hint=(-0.7, 0.7, 0.0))

    # Massive Central Afterburner Jet-Turbine Exhaust Cannon (16-sided!)
    m.add_cylinder_x(x0=-55.8, x1=-46.0, cy=0.0, cz=14.6, r0=6.8, r1=7.6,
                     segs=16, mat="nozzle", sg=35, cap_x0=True, cap_x1=False, mat_cap="exhaust_inner")
    m.add_cylinder_x(x0=-55.9, x1=-51.5, cy=0.0, cz=14.6, r0=5.2, r1=5.2,
                     segs=16, mat="exhaust_inner", sg=36, cap_x0=True, cap_x1=False, mat_cap="exhaust_inner")

    # Twin flanking razor crimson LED taillight bars on left & right of jet turbine!
    m.add_quad_sym((-53.2, 11.5, 18.8), (-53.2, 31.8, 18.8), (-53.2, 31.8, 16.4), (-53.2, 11.5, 16.4),
                   "taillight", sg=32, out_hint=(-1.0, 0.0, 0.0))

    # Rear lower carbon diffuser
    m.add_quad((-52.4, WELL_INNER_Y, 9.5), (-52.4, -WELL_INNER_Y, 9.5),
               (-49.0, -WELL_INNER_Y, 4.5), (-49.0, WELL_INNER_Y, 4.5),
               "trim", sg=33, out_hint=(-0.85, 0.0, -0.5))

    # ICONIC TWIN SWEPT VERTICAL STEALTH BAT-FINS ON REAR QUARTERS (WING UV BAND!)
    fin_out = [
        (-28.0, 34.8, 25.6),
        (-52.8, 34.8, 24.4),
        (-55.8, 36.2, 34.6),
        (-42.5, 35.6, 31.8),
    ]
    fin_in = [(p[0], p[1] - 2.0, p[2]) for p in fin_out]
    m.add_quad_sym(fin_out[0], fin_out[3], fin_out[2], fin_out[1], "wing", sg=41, out_hint=(0.0, 1.0, 0.0))
    m.add_quad_sym(fin_in[0],  fin_in[1],  fin_in[2],  fin_in[3],  "wing", sg=42, out_hint=(0.0, -1.0, 0.0))
    for k in range(4):
        kn = (k + 1) % 4
        m.add_quad_sym(fin_out[k], fin_out[kn], fin_in[kn], fin_in[k], "trim", sg=43)

    violations, min_d = m.verify_wheel_clearance()
    print(f"[build_plank] Wheel clearance check: violations={violations}, min_dist={min_d:.3f} uu")
    tris, verts = m.export_obj(obj_path, mtl_path, crease_deg=38.0)
    print(f"[build_plank] Exported {obj_path}: {tris} triangles, {verts} unique positions")
    return tris, verts


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_plank(
        os.path.join(root, "assets", "models", "plank.obj"),
        os.path.join(root, "assets", "models", "plank.mtl"),
    )
