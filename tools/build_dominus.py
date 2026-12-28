#!/usr/bin/env python3
"""
Parametric low-poly 3D automotive sculptor for the Rocket League Dominus.
Iconic long, low-slung American muscle car (Pontiac GTO / Dodge Charger silhouette):
  - Long wide flat hood with gleaming chrome supercharger / V8 blower intake scoop
  - Squared muscle grille with quad glowing headlights & chrome front/rear bumpers
  - Coke-bottle muscle hips over 9-segment circular wheel arches (R=14.35, wheels R=12.5)
  - Low rear-set fastback muscle greenhouse (Z_roof=34.4) with muscular C-pillars
  - Wide ducktail rear spoiler, quad red muscle taillights & quad chrome exhaust tips
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from car_sculpt_common import (
    ARCH_R, FRONT_AXLE_X, REAR_AXLE_X, WELL_INNER_Y, WHEEL_Z,
    MeshBuilder, clamp, lerp, smoothstep, wheel_arch_cutout,
)


def hood_z(x):
    # Long, flat, low-slung muscle hood from X=+74.0 (Z=19.8) back to cowl (+14, Z=23.2)
    if x >= 14.0:
        t = clamp((74.0 - x) / (74.0 - 14.0), 0.0, 1.0)
        return 19.8 + 3.4 * (t ** 0.90)
    elif x >= -36.0:
        return lerp(23.2, 24.4, clamp((14.0 - x) / 50.0, 0.0, 1.0))
    else:
        return lerp(24.4, 22.8, clamp((-36.0 - x) / 16.5, 0.0, 1.0))


def belt_z(x):
    if x >= 66.0:
        return lerp(19.6, 23.0, clamp((74.0 - x) / 8.0, 0.0, 1.0))
    base = lerp(23.0, 24.6, smoothstep(66.0, -44.0, x))
    # Subtle coke-bottle kick-up over rear muscle quarter
    fb = 1.6 * math.exp(-((x - FRONT_AXLE_X) / 14.0) ** 2)
    rb = 2.2 * math.exp(-((x - REAR_AXLE_X) / 15.5) ** 2)
    tail_drop = -1.6 * smoothstep(-46.0, -52.5, x)
    return base + fb + rb + tail_drop


def half_w(x):
    # Broad squared muscle stance front-to-back with subtle coke-bottle waist
    if x > 62.0:
        t = clamp((x - 62.0) / 12.0, 0.0, 1.0)
        return lerp(39.4, 36.8, t ** 1.6)
    waist = 37.2
    front_f = 2.6 * math.exp(-((x - FRONT_AXLE_X) / 16.0) ** 2)
    rear_f  = 3.8 * math.exp(-((x - REAR_AXLE_X) / 17.0) ** 2)
    tail_t  = -2.4 * smoothstep(-46.0, -52.5, x)
    return waist + front_f + rear_f + tail_t


def shoulder_w(x):
    return half_w(x) - lerp(2.0, 2.8, smoothstep(72.0, -50.0, x))


def lower_z(x):
    if x > 62.0:
        return lerp(5.2, 6.4, smoothstep(62.0, 74.0, x))
    if x < -46.0:
        return lerp(5.4, 9.0, smoothstep(-46.0, -52.5, x))
    return 5.2


def build_dominus(obj_path, mtl_path):
    m = MeshBuilder("Dominus")

    arch_angles = [0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5, 180.0]
    front_arch_xs = [FRONT_AXLE_X + ARCH_R * math.cos(math.radians(a)) for a in arch_angles]
    rear_arch_xs  = [REAR_AXLE_X  + ARCH_R * math.cos(math.radians(a)) for a in arch_angles]

    stations_x = (
        [74.0, 70.0, 65.0, 58.5]
        + front_arch_xs
        + [16.0, 8.0, 0.0, -8.0, -15.5]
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
        zc = hood_z(x)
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
            zb = max(zb, az + 1.80)
            z_flare = max(az + 0.90, lerp(zb, az, 0.40))
            z_lip = az
            y_lip = ym - 0.50
        else:
            z_flare = lerp(zb, zl, 0.40)
            z_lip = zl
            y_lip = ym - 1.4

        # Subtle sculpted muscle center hood crease
        crease = 0.60 * smoothstep(72.0, 55.0, x) * smoothstep(12.0, 22.0, x)
        zr1 = lerp(zc, zb, 0.28) + crease * 0.65
        zr2 = lerp(zc, zb, 0.74)
        if az is not None:
            zr1 = max(zr1, az + 0.45)
            zr2 = max(zr2, az + 0.95)

        p0 = (x, 0.0,          zc + crease)
        p1 = (x, ys * 0.40,    zr1)
        p2 = (x, ys * 0.78,    zr2)
        p3 = (x, ys,           zb)
        p4 = (x, ym,           z_flare)
        p5 = (x, y_lip,        z_lip)
        p6 = (x, WELL_INNER_Y, z_lip if az is not None else max(4.8, zl - 0.3))
        rows.append((p0, p1, p2, p3, p4, p5, p6))

    for i in range(len(xs) - 1):
        a, b = rows[i], rows[i + 1]
        m.add_quad_sym(a[0], a[1], b[1], b[0], "paint", sg=1, out_hint=(0.0, 0.05, 1.0))
        m.add_quad_sym(a[1], a[2], b[2], b[1], "paint", sg=1, out_hint=(0.0, 0.25, 0.95))
        m.add_quad_sym(a[2], a[3], b[3], b[2], "paint", sg=1, out_hint=(0.0, 0.55, 0.80))
        m.add_quad_sym(a[3], a[4], b[4], b[3], "paint", sg=2, out_hint=(0.0, 0.92, 0.30))
        m.add_quad_sym(a[4], a[5], b[5], b[4], "paint", sg=2, out_hint=(0.0, 0.98, -0.05))
        span_arch = (in_fa[i] and in_fa[i + 1]) or (in_ra[i] and in_ra[i + 1])
        m.add_quad_sym(a[5], a[6], b[6], b[5], "wheelwell" if span_arch else "trim",
                       sg=3, out_hint=(0.0, 0.0, -1.0))

    m.add_wheel_well_backplate(FRONT_AXLE_X, x_min=-52.0, x_max=73.0)
    m.add_wheel_well_backplate(REAR_AXLE_X,  x_min=-52.0, x_max=73.0)

    for x0, x1 in ((72.5, 52.0), (52.0, 22.0), (22.0, -18.0), (-18.0, -49.0)):
        m.add_quad((x0, WELL_INNER_Y, 4.9), (x0, -WELL_INNER_Y, 4.9),
                   (x1, -WELL_INNER_Y, 4.9), (x1, WELL_INNER_Y, 4.9),
                   "trim", sg=5, out_hint=(0.0, 0.0, -1.0))

    # =========================================================================
    # 2. MUSCLE FRONT GRILLE, QUAD HEADLIGHTS, CHROME BUMPER & HOOD BLOWER
    # =========================================================================
    nose = rows[0]  # X = 74.0
    n_mid = [(74.4, p[1], 13.0) for p in nose[:5]]
    n_bot = [(73.8, p[1],  6.2) for p in nose[:5]]
    n_mid[3] = (73.6, nose[3][1], 13.0)
    n_mid[4] = (72.6, nose[4][1], 12.6)
    n_bot[3] = (73.0, nose[3][1],  6.2)
    n_bot[4] = (72.0, nose[4][1],  6.2)
    for k in range(4):
        m.add_quad_sym(nose[k], n_mid[k], n_mid[k + 1], nose[k + 1], "paint", sg=6, out_hint=(1.0, 0.15, 0.05))
        m.add_quad_sym(n_mid[k], n_bot[k], n_bot[k + 1], n_mid[k + 1], "paint", sg=6, out_hint=(1.0, 0.15, -0.05))
    m.add_tri_sym(nose[4], n_bot[4], nose[5], "paint", sg=6, out_hint=(0.75, 0.65, 0.0))
    m.add_quad_sym(n_bot[0], (72.5, 0.0, 4.9), (72.5, WELL_INNER_Y, 4.9), n_bot[3],
                   "trim", sg=5, out_hint=(0.0, 0.0, -1.0))

    # Full-width dark muscle front grille recess (Z = 12.6 .. 19.0)
    m.add_quad_sym((74.6, 0.0, 18.8), (74.6, 0.0, 12.8), (74.1, 34.0, 12.8), (74.1, 34.0, 18.8),
                   "wheelwell", sg=10, out_hint=(1.0, 0.05, 0.0))
    # Chrome center split divider + horizontal bar (classic GTO/Charger split grille!)
    m.add_box((74.8, 0.0, 15.8), (0.5, 1.0, 3.1), "chrome", sg=11)
    m.add_box((74.7, 0.0, 15.8), (0.4, 33.5, 0.35), "chrome", sg=11)

    # Quad glowing muscle headlights (2 per side!)
    m.add_quad_sym((74.85, 18.5, 18.0), (74.85, 18.5, 14.0), (74.65, 24.5, 14.0), (74.65, 24.5, 18.0),
                   "headlight", sg=12, out_hint=(1.0, 0.05, 0.0))
    m.add_quad_sym((74.65, 26.2, 18.0), (74.65, 26.2, 14.0), (74.35, 32.8, 14.0), (74.35, 32.8, 18.0),
                   "headlight", sg=12, out_hint=(1.0, 0.1, 0.0))

    # Gleaming Chrome Front Muscle Bumper + dark lower chin spoiler
    m.add_box((74.6, 0.0, 9.6), (1.4, 36.2, 1.45), "chrome", sg=13)
    m.add_box((73.8, 0.0, 5.2), (1.6, 35.0, 1.1), "trim", sg=14)

    # ICONIC DOMINUS CHROME SUPERCHARGER / V8 HOOD BLOWER!
    hz_f, hz_r = hood_z(53.0), hood_z(30.0)
    # Dark manifold base emerging cleanly out of hood
    bl_b = [(30.0, -9.2, hz_r - 0.2), (53.0, -8.8, hz_f - 0.2), (53.0, 8.8, hz_f - 0.2), (30.0, 9.2, hz_r - 0.2)]
    bl_m = [(32.0, -8.4, hz_r + 3.0), (52.0, -8.0, hz_f + 3.2), (52.0, 8.0, hz_f + 3.2), (32.0, 8.4, hz_r + 3.0)]
    m.add_tapered_prism(bl_b, bl_m, "chrome", "chrome", "chrome", sg=15, include_bot=False)
    # Upper Bug-Catcher Chrome Scoop + triple red/dark butterfly intakes!
    sc_b = [(33.5, -7.8, hz_r + 2.8), (54.5, -7.6, hz_f + 3.0), (54.5, 7.6, hz_f + 3.0), (33.5, 7.8, hz_r + 2.8)]
    sc_t = [(35.0, -6.8, hz_r + 5.8), (55.5, -7.2, hz_f + 6.6), (55.5, 7.2, hz_f + 6.6), (35.0, 6.8, hz_r + 5.8)]
    m.add_tapered_prism(sc_b, sc_t, "chrome", "chrome", "chrome", sg=16, include_bot=False)
    # Dark recessed triple butterfly intake mouth facing +X
    m.add_quad((55.7, -6.4, hz_f + 3.4), (55.7, 6.4, hz_f + 3.4),
               (55.7,  6.2, hz_f + 6.2), (55.7, -6.2, hz_f + 6.2),
               "wheelwell", sg=17, out_hint=(1.0, 0.0, 0.0))
    # Subtle glowing red butterfly flaps inside intake (muscle car detail!)
    for by in (-4.0, 0.0, 4.0):
        m.add_quad((55.85, by - 1.3, hz_f + 3.9), (55.85, by + 1.3, hz_f + 3.9),
                   (55.85, by + 1.3, hz_f + 5.7), (55.85, by - 1.3, hz_f + 5.7),
                   "taillight", sg=18, out_hint=(1.0, 0.0, 0.0))

    # Clean chrome rocker trim strip along lower doors
    sk_xs = [22.2, 11.0, 0.0, -10.0, -18.2]
    for k in range(len(sk_xs) - 1):
        x0, x1 = sk_xs[k], sk_xs[k + 1]
        y0, y1 = half_w(x0) + 0.35, half_w(x1) + 0.35
        m.add_quad_sym((x0, y0 - 0.2, 6.6), (x0, y0, 4.2), (x1, y1, 4.2), (x1, y1 - 0.2, 6.6),
                       "trim", sg=19, out_hint=(0.0, 1.0, 0.0))

    # =========================================================================
    # 3. LOW, REAR-SET MUSCLE FASTBACK GREENHOUSE (Z_ROOF = 34.4!)
    # =========================================================================
    cowl_s = (14.5, 31.4, 23.0)
    deck_s = (-39.5, 29.8, 25.8)
    deck_m = (-41.5, 15.5, 25.0)
    deck_c = (-42.0,  0.0, 24.6)

    rf_c = ( -1.5,  0.0, 33.8)
    rf_m = ( -2.0, 13.0, 33.4)
    rf_s = ( -2.5, 23.2, 32.4)

    rm_c = (-12.0,  0.0, 34.4)
    rm_m = (-12.0, 13.2, 33.9)
    rm_s = (-12.0, 23.4, 32.9)

    rr_c = (-23.0,  0.0, 33.8)
    rr_m = (-23.0, 12.8, 33.4)
    rr_s = (-22.5, 22.8, 32.4)

    m.add_quad_sym(rf_c, rf_m, rm_m, rm_c, "paint", sg=20, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rf_m, rf_s, rm_s, rm_m, "paint", sg=20, out_hint=(0.0, 0.15, 1.0))
    m.add_quad_sym(rm_c, rm_m, rr_m, rr_c, "paint", sg=20, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rm_m, rm_s, rr_s, rr_m, "paint", sg=20, out_hint=(0.0, 0.15, 1.0))

    ap_bi = (16.0, 27.2, 23.0)
    ap_ti = (-1.8, 20.2, 32.8)
    m.add_quad_sym(cowl_s, ap_bi, ap_ti, rf_s, "paint", sg=21, out_hint=(0.6, 0.65, 0.5))

    ws_cb = (18.5,  0.0, 23.1)
    ws_mb = (17.2, 14.5, 23.1)
    ws_ct = (-1.3,  0.0, 33.6)
    ws_mt = (-1.6, 12.2, 33.2)
    m.add_quad_sym(ws_cb, ws_mb, ws_mt, ws_ct, "glass", sg=22, out_hint=(0.55, 0.08, 0.82))
    m.add_quad_sym(ws_mb, ap_bi, ap_ti, ws_mt, "glass", sg=22, out_hint=(0.52, 0.30, 0.78))

    rail_f = ( -3.0, 24.4, 31.4)
    rail_m = (-12.0, 24.6, 31.8)
    rail_r = (-22.6, 24.0, 31.2)
    m.add_quad_sym(rf_s, rail_f, rail_m, rm_s, "paint", sg=21, out_hint=(0.0, 0.85, 0.5))
    m.add_quad_sym(rm_s, rail_m, rail_r, rr_s, "paint", sg=21, out_hint=(0.0, 0.85, 0.5))

    bt_f, bt_r = (-10.0, 24.8, 31.6), (-12.8, 24.8, 31.6)
    bb_f, bb_r = ( -6.5, 32.2, 23.5), ( -9.8, 32.2, 23.6)
    m.add_quad_sym(cowl_s, bb_f, bt_f, rail_f, "glass", sg=23, out_hint=(0.05, 0.88, 0.45))
    m.add_quad_sym(bb_f, bb_r, bt_r, bt_f, "trim", sg=24, out_hint=(0.0, 0.88, 0.45))

    c_win_bot = (-22.5, 31.6, 24.4)
    m.add_quad_sym(bb_r, c_win_bot, rail_r, bt_r, "glass", sg=23, out_hint=(-0.05, 0.88, 0.45))

    # Thick muscular Charger/Mustang Fastback C-pillars
    cp_ri = (-38.8, 21.0, 25.8)
    cp_ti = (-22.8, 18.2, 32.8)
    m.add_quad_sym(c_win_bot, deck_s, cp_ri, rail_r, "paint", sg=20, out_hint=(-0.35, 0.85, 0.45))
    m.add_quad_sym(rail_r, cp_ri, cp_ti, rr_s,       "paint", sg=20, out_hint=(-0.55, 0.45, 0.70))

    rw_ct = (-23.1,  0.0, 33.6)
    rw_mt = (-23.0, 11.4, 33.2)
    rw_cb = (-40.5,  0.0, 24.6)
    rw_mb = (-39.8, 12.2, 24.9)
    m.add_quad_sym(rw_ct, rw_mt, rw_mb, rw_cb, "glass", sg=25, out_hint=(-0.48, 0.0, 0.88))
    m.add_quad_sym(rw_mt, cp_ti, cp_ri, rw_mb, "glass", sg=25, out_hint=(-0.48, 0.25, 0.84))

    m.add_quad_sym(rw_cb, rw_mb, deck_m, deck_c, "paint", sg=20, out_hint=(-0.2, 0.0, 1.0))
    m.add_quad_sym(rw_mb, cp_ri, deck_s, deck_m, "paint", sg=20, out_hint=(-0.2, 0.2, 1.0))

    # Sleek muscle side mirrors
    mir_b = [( 8.2, 34.4, 24.0), (12.8, 34.6, 24.2), (12.2, 39.2, 24.6), ( 8.0, 39.0, 24.4)]
    mir_t = [( 8.5, 34.6, 26.2), (12.5, 34.8, 26.0), (12.0, 38.8, 26.4), ( 8.3, 38.6, 26.4)]
    m.add_tapered_prism_sym(mir_b, mir_t, "paint", "paint", "paint", sg=29)

    # =========================================================================
    # 4. SQUARED MUSCLE REAR, WIDE QUAD TAILLIGHTS, CHROME BUMPER & QUAD EXHAUST
    # =========================================================================
    tail = rows[-1]  # X = -52.5
    tl_top_z = 21.8
    tl_bot_z = 14.8
    rear_low_z = 9.5

    t_top = [(-52.8, 0.0, tl_top_z), (-52.8, tail[1][1], tl_top_z), (-52.8, tail[2][1], tl_top_z), (-52.6, tail[3][1], tl_top_z)]
    t_bot = [(-52.8, 0.0, tl_bot_z), (-52.8, tail[1][1], tl_bot_z), (-52.8, tail[2][1], tl_bot_z), (-52.6, tail[3][1], tl_bot_z)]
    t_bum = [(-52.8, 0.0, rear_low_z), (-52.8, tail[1][1], rear_low_z), (-52.8, tail[2][1], rear_low_z), (-52.8, tail[4][1] - 1.0, rear_low_z)]

    for k in range(3):
        m.add_quad_sym(tail[k], tail[k + 1], t_top[k + 1], t_top[k], "paint", sg=30, out_hint=(-1.0, 0.1, 0.05))
        m.add_quad_sym(t_top[k], t_top[k + 1], t_bot[k + 1], t_bot[k], "wheelwell", sg=31, out_hint=(-1.0, 0.1, 0.0))
        m.add_quad_sym(t_bot[k], t_bot[k + 1], t_bum[k + 1], t_bum[k], "paint", sg=30, out_hint=(-1.0, 0.1, -0.05))
    m.add_quad_sym(tail[3], tail[4], t_bum[3], t_top[3], "paint", sg=30, out_hint=(-0.8, 0.6, 0.0))
    m.add_tri_sym(tail[4], tail[5], t_bum[3], "paint", sg=30, out_hint=(-0.7, 0.7, 0.0))

    # Wide Charger-style segmented crimson LED taillights!
    m.add_quad_sym((-53.15,  9.5, 20.6), (-53.15, 20.2, 20.6), (-53.15, 20.2, 16.4), (-53.15,  9.5, 16.4),
                   "taillight", sg=32, out_hint=(-1.0, 0.0, 0.0))
    m.add_quad_sym((-53.15, 22.0, 20.6), (-53.15, 32.6, 20.6), (-53.15, 32.6, 16.4), (-53.15, 22.0, 16.4),
                   "taillight", sg=32, out_hint=(-1.0, 0.0, 0.0))

    # Gleaming Chrome Rear Muscle Bumper
    m.add_box((-53.0, 0.0, 11.4), (1.3, 34.8, 1.35), "chrome", sg=33)

    # Lower rear valence
    m.add_quad((-52.4, WELL_INNER_Y, 9.6), (-52.4, -WELL_INNER_Y, 9.6),
               (-49.0, -WELL_INNER_Y, 4.9), (-49.0, WELL_INNER_Y, 4.9),
               "trim", sg=34, out_hint=(-0.85, 0.0, -0.5))

    # Quad Chrome Muscle Exhaust Tips (2 pairs!)
    for ey in (14.5, 20.5, -14.5, -20.5):
        m.add_cylinder_x(x0=-54.6, x1=-50.0, cy=ey, cz=7.4, r0=2.15, r1=2.05,
                         segs=10, mat="chrome", sg=35, cap_x0=True, cap_x1=False, mat_cap="exhaust_inner")

    # =========================================================================
    # 5. WIDE MUSCLE DUCKTAIL SPOILER (WING)
    # =========================================================================
    wing_ys = [0.0, 12.0, 24.0, 34.8]
    w_rings = []
    for wy in wing_ys:
        t = wy / 34.8
        le = (-45.0, wy, 23.4 - 0.4 * t)
        uc = (-51.2, wy, 28.4 - 0.2 * t)
        te = (-54.2, wy, 28.2 - 0.2 * t)
        lb = (-52.4, wy, 22.8 - 0.4 * t)
        w_rings.append((le, uc, te, lb))
    for k in range(len(w_rings) - 1):
        r0, r1 = w_rings[k], w_rings[k + 1]
        m.add_quad_sym(r0[0], r1[0], r1[1], r0[1], "wing", sg=41, out_hint=(0.55, 0.0, 0.82))
        m.add_quad_sym(r0[1], r1[1], r1[2], r0[2], "wing", sg=41, out_hint=(0.0, 0.0, 1.0))
        m.add_quad_sym(r0[2], r1[2], r1[3], r0[3], "wing", sg=41, out_hint=(-0.9, 0.0, -0.3))
    r_end = w_rings[-1]
    m.add_quad_sym(r_end[0], r_end[3], r_end[2], r_end[1], "wing", sg=42, out_hint=(0.0, 1.0, 0.0))

    violations, min_d = m.verify_wheel_clearance()
    print(f"[build_dominus] Wheel clearance check: violations={violations}, min_dist={min_d:.3f} uu")
    tris, verts = m.export_obj(obj_path, mtl_path, crease_deg=38.0)
    print(f"[build_dominus] Exported {obj_path}: {tris} triangles, {verts} unique positions")
    return tris, verts


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_dominus(
        os.path.join(root, "assets", "models", "dominus.obj"),
        os.path.join(root, "assets", "models", "dominus.mtl"),
    )
