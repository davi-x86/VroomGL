#!/usr/bin/env python3
"""
Parametric low-poly 3D automotive sculptor for the Rocket League Fennec.
Iconic boxy 80s/90s rally hot-hatch (Lancia Delta Integrale / Golf GTI Rallye silhouette):
  - Squared-off rally nose with slatted black grille, twin rectangular xenon headlights & fog pods
  - Raised central rally hood bulge + hood intake scoop
  - Iconic boxy flared widebody fenders over 9-segment circular wheel arches (R=14.35, wheels R=12.5)
  - Long tall hatchback greenhouse with painted A/B/C pillars & 3-pane side glass
  - Integrated roof-edge hatch wing spoiler, rectangular glowing LED taillights & twin exhausts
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
    if x >= 26.0:
        t = clamp((71.5 - x) / (71.5 - 26.0), 0.0, 1.0)
        # Boxy rally hood: fairly high squared nose (19.6) rising smoothly to cowl (24.6)
        return 19.6 + 5.0 * (t ** 0.85)
    return lerp(24.6, 25.4, clamp((26.0 - x) / 76.0, 0.0, 1.0))


def belt_z(x):
    if x >= 62.0:
        return lerp(19.2, 24.4, clamp((71.5 - x) / 9.5, 0.0, 1.0))
    base = lerp(24.4, 25.8, smoothstep(62.0, -46.0, x))
    # Subtle boxy rally arch shoulder rise
    fb = 1.6 * math.exp(-((x - FRONT_AXLE_X) / 14.0) ** 2)
    rb = 1.6 * math.exp(-((x - REAR_AXLE_X) / 14.5) ** 2)
    return base + fb + rb


def half_w(x):
    # Broad squared nose + chunky Delta Integrale box-flares over front & rear arches
    if x > 56.0:
        t = clamp((x - 56.0) / 15.5, 0.0, 1.0)
        return lerp(39.4, 34.4, t ** 1.8)
    waist = 36.2
    front_box = 4.6 * math.exp(-((x - FRONT_AXLE_X) / 15.0) ** 4)
    rear_box  = 5.2 * math.exp(-((x - REAR_AXLE_X) / 16.0) ** 4)
    rear_tuck = -2.8 * smoothstep(-44.0, -50.5, x)
    return waist + front_box + rear_box + rear_tuck


def shoulder_w(x):
    return half_w(x) - lerp(2.2, 2.8, smoothstep(70.0, -48.0, x))


def lower_z(x):
    if x > 60.0:
        return lerp(5.4, 6.4, smoothstep(60.0, 71.5, x))
    if x < -45.0:
        return lerp(5.8, 9.2, smoothstep(-45.0, -50.5, x))
    return 5.4


def build_fennec(obj_path, mtl_path):
    m = MeshBuilder("Fennec")

    arch_angles = [0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5, 180.0]
    front_arch_xs = [FRONT_AXLE_X + ARCH_R * math.cos(math.radians(a)) for a in arch_angles]
    rear_arch_xs  = [REAR_AXLE_X  + ARCH_R * math.cos(math.radians(a)) for a in arch_angles]

    stations_x = (
        [71.5, 68.0, 63.0, 58.0]
        + front_arch_xs
        + [16.5, 8.0, 0.0, -8.0, -15.0]
        + rear_arch_xs
        + [-50.5]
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
            zb = max(zb, az + 1.85)
            z_flare = max(az + 0.95, lerp(zb, az, 0.35))
            z_lip = az
            y_lip = ym - 0.50
        else:
            z_flare = lerp(zb, zl, 0.38)
            z_lip = zl
            y_lip = ym - 1.2

        # Rally power-bulge on center of hood
        bulge = 1.05 * smoothstep(69.0, 56.0, x) * smoothstep(23.0, 32.0, x)
        zr1 = zc + bulge * 0.95
        zr2 = lerp(zc, zb, 0.78)
        if az is not None:
            zr1 = max(zr1, az + 0.45)
            zr2 = max(zr2, az + 0.95)

        p0 = (x, 0.0,          zc + bulge)
        p1 = (x, ys * 0.42,    zr1)
        p2 = (x, ys * 0.80,    zr2)
        p3 = (x, ys,           zb)
        p4 = (x, ym,           z_flare)
        p5 = (x, y_lip,        z_lip)
        p6 = (x, WELL_INNER_Y, z_lip if az is not None else max(4.8, zl - 0.3))
        rows.append((p0, p1, p2, p3, p4, p5, p6))

    # Stitch continuous boxy rally skin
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

    m.add_wheel_well_backplate(FRONT_AXLE_X, x_min=-50.0, x_max=70.5)
    m.add_wheel_well_backplate(REAR_AXLE_X,  x_min=-50.0, x_max=70.5)

    # Flat underbody belly pan
    for x0, x1 in ((70.0, 52.0), (52.0, 22.0), (22.0, -18.0), (-18.0, -47.0)):
        m.add_quad((x0, WELL_INNER_Y, 4.9), (x0, -WELL_INNER_Y, 4.9),
                   (x1, -WELL_INNER_Y, 4.9), (x1, WELL_INNER_Y, 4.9),
                   "trim", sg=5, out_hint=(0.0, 0.0, -1.0))

    # =========================================================================
    # 2. SQUARED RALLY FRONT FASCIA, SLATTED GRILLE, RECTANGULAR HEADLIGHTS & BUMPER
    # =========================================================================
    nose = rows[0]  # X = 71.5
    # Upper grille zone (Z = 19.6 .. 13.6) and lower bumper zone (13.6 .. 6.2)
    n_mid = [(72.2, p[1], 13.4) for p in nose[:5]]
    n_bot = [(71.8, p[1],  6.2) for p in nose[:5]]
    # Slight corner rounding on outer nose columns
    n_mid[3] = (71.4, nose[3][1], 13.4)
    n_mid[4] = (70.2, nose[4][1], 13.2)
    n_bot[3] = (71.0, nose[3][1],  6.2)
    n_bot[4] = (69.8, nose[4][1],  6.2)

    for k in range(4):
        m.add_quad_sym(nose[k], n_mid[k], n_mid[k + 1], nose[k + 1], "paint", sg=6, out_hint=(1.0, 0.2, 0.05))
        m.add_quad_sym(n_mid[k], n_bot[k], n_bot[k + 1], n_mid[k + 1], "paint", sg=6, out_hint=(1.0, 0.2, -0.05))
    m.add_tri_sym(nose[4], n_bot[4], nose[5], "paint", sg=6, out_hint=(0.75, 0.65, 0.0))
    m.add_quad_sym(n_bot[0], (70.0, 0.0, 4.9), (70.0, WELL_INNER_Y, 4.9), n_bot[3],
                   "trim", sg=5, out_hint=(0.0, 0.0, -1.0))

    # Iconic Fennec full-width black front rally grille strip (Z = 14.0 .. 19.0)
    m.add_quad_sym((72.5, 0.0, 18.8), (72.5, 0.0, 14.2), (72.1, 31.8, 14.2), (72.1, 31.8, 18.8),
                   "wheelwell", sg=10, out_hint=(1.0, 0.05, 0.0))
    # Horizontal grille slats across center
    for gz in (17.6, 16.4, 15.2):
        m.add_box((72.6, 0.0, gz), (0.4, 18.0, 0.30), "trim", sg=11)

    # Iconic rectangular twin xenon headlights nestled cleanly at outer grille corners!
    m.add_quad_sym((72.75, 19.0, 18.4), (72.75, 19.0, 14.7), (72.45, 31.0, 14.7), (72.45, 31.0, 18.4),
                   "headlight", sg=12, out_hint=(1.0, 0.1, 0.0))
    # Subtle vertical divider inside each dual-lamp rally cluster
    m.add_box((72.7, 25.0, 16.55), (0.28, 0.45, 1.9), "trim", sg=11)
    m.add_box((72.7, -25.0, 16.55), (0.28, 0.45, 1.9), "trim", sg=11)

    # Lower bumper intercooler opening + rally fog light pods + carbon front lip
    m.add_quad_sym((72.35, 0.0, 11.4), (72.35, 0.0, 6.8), (72.0, 16.5, 6.8), (72.0, 16.5, 11.4),
                   "wheelwell", sg=10, out_hint=(1.0, 0.0, 0.0))
    m.add_quad_sym((72.2, 20.5, 11.0), (72.2, 20.5, 8.0), (71.6, 28.0, 8.0), (71.6, 28.0, 11.0),
                   "wheelwell", sg=10, out_hint=(0.95, 0.2, 0.0))
    m.add_quad_sym((72.35, 21.8, 10.4), (72.35, 21.8, 8.6), (71.85, 26.8, 8.6), (71.85, 26.8, 10.4),
                   "headlight", sg=12, out_hint=(0.95, 0.2, 0.0))
    # Chunky black lower rally bumper lip
    m.add_box((71.9, 0.0, 5.2), (1.8, 33.5, 1.15), "trim", sg=13)

    # Rally Hood Scoop / Louver vent on raised hood bulge
    m.add_quad((52.0, -9.0, hood_z(52.0) + 1.5), (52.0, 9.0, hood_z(52.0) + 1.5),
               (39.0, 10.0, hood_z(39.0) + 1.5), (39.0, -10.0, hood_z(39.0) + 1.5),
               "wheelwell", sg=14, out_hint=(0.1, 0.0, 1.0))
    for sx in (49.0, 45.2, 41.5):
        sz = hood_z(sx) + 1.78
        m.add_quad((sx + 0.9, -8.5, sz - 0.1), (sx + 0.9, 8.5, sz - 0.1),
                   (sx - 0.9, 8.5, sz + 0.25), (sx - 0.9, -8.5, sz + 0.25),
                   "trim", sg=14, out_hint=(0.2, 0.0, 1.0))

    # =========================================================================
    # 3. CHUNKY RALLY SIDE SKIRTS
    # =========================================================================
    sk_xs = [22.2, 11.0, 0.0, -10.0, -18.2]
    for k in range(len(sk_xs) - 1):
        x0, x1 = sk_xs[k], sk_xs[k + 1]
        y0, y1 = half_w(x0) + 0.3, half_w(x1) + 0.3
        m.add_quad_sym((x0, y0 - 0.3, 7.2), (x0, y0, 4.1), (x1, y1, 4.1), (x1, y1 - 0.3, 7.2),
                       "trim", sg=17, out_hint=(0.0, 1.0, 0.0))
        m.add_quad_sym((x0, y0 - 0.3, 7.2), (x1, y1 - 0.3, 7.2),
                       (x1, y1 - 3.2, 7.4), (x0, y0 - 3.2, 7.4),
                       "trim", sg=17, out_hint=(0.0, 0.0, 1.0))
        m.add_quad_sym((x0, y0, 4.1), (x0, y0 - 3.5, 4.1), (x1, y1 - 3.5, 4.1), (x1, y1, 4.1),
                       "trim", sg=17, out_hint=(0.0, 0.0, -1.0))

    # =========================================================================
    # 4. ICONIC TALL BOXY HATCHBACK GREENHOUSE (EXTENDS ALL THE WAY TO REAR!)
    # =========================================================================
    # Fennec roof runs long and tall from X=+11 back to X=-38, Z=38.6!
    cowl_s = (26.0, 32.8, 24.4)
    b_bot  = ( 2.5, 33.4, 24.8)
    c_bot  = (-20.0, 33.4, 25.4)
    d_bot  = (-46.5, 31.6, 25.8)

    rf_c = ( 10.5,  0.0, 38.2)
    rf_m = ( 10.0, 14.5, 37.8)
    rf_s = (  9.5, 25.6, 36.8)

    rm_c = (-12.5,  0.0, 38.7)
    rm_m = (-12.5, 14.8, 38.3)
    rm_s = (-12.5, 25.8, 37.3)

    rr_c = (-36.5,  0.0, 38.2)
    rr_m = (-36.5, 14.5, 37.8)
    rr_s = (-36.0, 25.2, 36.8)

    # Crowned rally hatch roof (long, flat-ish, crisp)
    m.add_quad_sym(rf_c, rf_m, rm_m, rm_c, "paint", sg=20, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rf_m, rf_s, rm_s, rm_m, "paint", sg=20, out_hint=(0.0, 0.15, 1.0))
    m.add_quad_sym(rm_c, rm_m, rr_m, rr_c, "paint", sg=20, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rm_m, rm_s, rr_s, rr_m, "paint", sg=20, out_hint=(0.0, 0.15, 1.0))

    # Painted A-pillars + curved upright rally windshield
    ap_bi = (27.2, 28.6, 24.4)
    ap_ti = (10.2, 22.4, 37.2)
    m.add_quad_sym(cowl_s, ap_bi, ap_ti, rf_s, "paint", sg=21, out_hint=(0.65, 0.65, 0.4))

    ws_cb = (28.5,  0.0, 24.4)
    ws_mb = (27.8, 15.2, 24.4)
    ws_ct = (10.7,  0.0, 38.0)
    ws_mt = (10.4, 13.8, 37.6)
    m.add_quad_sym(ws_cb, ws_mb, ws_mt, ws_ct, "glass", sg=22, out_hint=(0.75, 0.08, 0.65))
    m.add_quad_sym(ws_mb, ap_bi, ap_ti, ws_mt, "glass", sg=22, out_hint=(0.72, 0.30, 0.62))

    # Painted roof side rail above all 3 side windows
    rail_f = (  8.8, 26.8, 35.6)
    rail_m = (-12.5, 27.0, 36.0)
    rail_r = (-35.6, 26.4, 35.5)
    m.add_quad_sym(rf_s, rail_f, rail_m, rm_s, "paint", sg=21, out_hint=(0.0, 0.88, 0.45))
    m.add_quad_sym(rm_s, rail_m, rail_r, rr_s, "paint", sg=21, out_hint=(0.0, 0.88, 0.45))

    # 3-pane hot-hatch side windows + B-pillar + thick boxy painted C/D-pillar!
    b_tf = (  0.5, 27.2, 35.8)
    b_tr = ( -2.8, 27.2, 35.8)
    b_bf = (  4.0, 33.4, 24.8)
    b_br = (  0.2, 33.4, 24.9)
    # Front side glass
    m.add_quad_sym(cowl_s, b_bf, b_tf, rail_f, "glass", sg=23, out_hint=(0.05, 0.9, 0.4))
    # Dark B-pillar
    m.add_quad_sym(b_bf, b_br, b_tr, b_tf, "trim", sg=24, out_hint=(0.0, 0.9, 0.4))

    c_tf = (-20.0, 27.0, 35.8)
    c_tr = (-23.2, 27.0, 35.7)
    c_bf = (-17.5, 33.4, 25.3)
    c_br = (-21.0, 33.4, 25.4)
    # Middle rear-door glass
    m.add_quad_sym(b_br, c_bf, c_tf, b_tr, "glass", sg=23, out_hint=(0.0, 0.9, 0.4))
    # Dark C-pillar divider
    m.add_quad_sym(c_bf, c_br, c_tr, c_tf, "trim", sg=24, out_hint=(0.0, 0.9, 0.4))

    # Rear quarter hatch glass + iconic thick painted D-pillar!
    dp_bot_f = (-38.5, 32.2, 26.2)
    m.add_quad_sym(c_br, dp_bot_f, rail_r, c_tr, "glass", sg=23, out_hint=(-0.05, 0.9, 0.4))

    # Thick boxy Fennec D-pillar wrapping around rear hatch corner
    dp_ri = (-47.2, 24.8, 25.6)
    dp_ti = (-36.5, 20.6, 37.4)
    m.add_quad_sym(dp_bot_f, d_bot, dp_ri, rail_r, "paint", sg=20, out_hint=(-0.35, 0.85, 0.35))
    m.add_quad_sym(rail_r, dp_ri, dp_ti, rr_s,     "paint", sg=20, out_hint=(-0.65, 0.45, 0.60))

    # Steep rally hatchback rear window
    rw_ct = (-36.7,  0.0, 38.0)
    rw_mt = (-36.6, 12.5, 37.6)
    rw_cb = (-47.8,  0.0, 25.4)
    rw_mb = (-47.5, 13.5, 25.5)
    m.add_quad_sym(rw_ct, rw_mt, rw_mb, rw_cb, "glass", sg=25, out_hint=(-0.78, 0.0, 0.62))
    m.add_quad_sym(rw_mt, dp_ti, dp_ri, rw_mb, "glass", sg=25, out_hint=(-0.75, 0.22, 0.60))

    # Hatch rear shelf connecting rear glass to tail
    m.add_quad_sym(rw_cb, rw_mb, (-50.5, 14.0, 24.4), (-50.5, 0.0, 24.4), "paint", sg=20, out_hint=(-0.3, 0.0, 0.95))
    m.add_quad_sym(rw_mb, dp_ri, (-50.5, 28.0, 24.4), (-50.5, 14.0, 24.4), "paint", sg=20, out_hint=(-0.3, 0.2, 0.95))

    # =========================================================================
    # 5. BOXY RALLY SIDE MIRRORS
    # =========================================================================
    mir_b = [(19.5, 34.4, 25.6), (23.8, 34.6, 25.6), (23.4, 39.2, 26.0), (19.5, 39.0, 26.0)]
    mir_t = [(19.7, 34.6, 28.2), (23.6, 34.8, 28.0), (23.2, 39.0, 28.4), (19.7, 38.8, 28.4)]
    m.add_tapered_prism_sym(mir_b, mir_t, "paint", "paint", "paint", sg=29)
    m.add_quad_sym((23.0, 32.8, 25.2), (20.2, 33.0, 25.2), (20.2, 35.0, 26.2), (22.8, 35.0, 26.2),
                   "trim", sg=28, out_hint=(0.0, 0.0, 1.0))

    # =========================================================================
    # 6. REAR TAILGATE, RECTANGULAR LED TAILLIGHTS, DIFFUSER & TWIN EXHAUSTS
    # =========================================================================
    tail = rows[-1]  # X = -50.5
    tl_top_z = 23.0
    tl_bot_z = 16.5
    rear_low_z = 10.0

    t_top = [(-50.8, 0.0, tl_top_z), (-50.8, tail[1][1], tl_top_z), (-50.8, tail[2][1], tl_top_z), (-50.6, tail[3][1], tl_top_z)]
    t_bot = [(-50.8, 0.0, tl_bot_z), (-50.8, tail[1][1], tl_bot_z), (-50.8, tail[2][1], tl_bot_z), (-50.6, tail[3][1], tl_bot_z)]
    t_bum = [(-50.8, 0.0, rear_low_z), (-50.8, tail[1][1], rear_low_z), (-50.8, tail[2][1], rear_low_z), (-50.8, tail[4][1] - 1.0, rear_low_z)]

    for k in range(3):
        m.add_quad_sym(tail[k], tail[k + 1], t_top[k + 1], t_top[k], "paint", sg=30, out_hint=(-1.0, 0.1, 0.05))
        m.add_quad_sym(t_top[k], t_top[k + 1], t_bot[k + 1], t_bot[k], "paint", sg=30, out_hint=(-1.0, 0.1, 0.0))
        m.add_quad_sym(t_bot[k], t_bot[k + 1], t_bum[k + 1], t_bum[k], "paint", sg=30, out_hint=(-1.0, 0.1, -0.05))
    m.add_quad_sym(tail[3], tail[4], t_bum[3], t_top[3], "paint", sg=30, out_hint=(-0.8, 0.6, 0.0))
    m.add_tri_sym(tail[4], tail[5], t_bum[3], "paint", sg=30, out_hint=(-0.7, 0.7, 0.0))

    # Recessed dark center hatch trim panel + bold rectangular Fennec red LED taillights!
    m.add_quad_sym((-51.1, 0.0, 21.8), (-51.1, 31.5, 21.8), (-51.1, 31.5, 17.5), (-51.1, 0.0, 17.5),
                   "wheelwell", sg=31, out_hint=(-1.0, 0.0, 0.0))
    m.add_quad_sym((-51.45, 15.5, 21.5), (-51.45, 30.8, 21.5), (-51.45, 30.8, 17.9), (-51.45, 15.5, 17.9),
                   "taillight", sg=32, out_hint=(-1.0, 0.0, 0.0))
    # Subtle red horizontal connector bar across center hatch
    m.add_quad_sym((-51.35, 0.0, 20.1), (-51.35, 15.5, 20.1), (-51.35, 15.5, 19.3), (-51.35, 0.0, 19.3),
                   "taillight", sg=32, out_hint=(-1.0, 0.0, 0.0))

    # Chunky black rear rally bumper + diffuser strakes
    dif_t = [(-51.0, 0.0, 10.4), (-51.0, WELL_INNER_Y, 10.4)]
    dif_b = [(-49.6, 0.0,  4.9), (-49.6, WELL_INNER_Y,  4.9)]
    m.add_quad_sym(dif_t[0], dif_t[1], dif_b[1], dif_b[0], "trim", sg=33, out_hint=(-0.95, 0.0, -0.3))
    m.add_quad_sym(dif_b[0], dif_b[1], (-47.0, WELL_INNER_Y, 4.9), (-47.0, 0.0, 4.9),
                   "trim", sg=33, out_hint=(0.0, 0.0, -1.0))

    for fy in (4.5, 10.5, -4.5, -10.5):
        fb = [(-51.6, fy - 0.5, 5.1), (-47.5, fy - 0.5, 4.9), (-47.5, fy + 0.5, 4.9), (-51.6, fy + 0.5, 5.1)]
        ft = [(-51.2, fy - 0.45, 10.0), (-48.2, fy - 0.45, 10.0), (-48.2, fy + 0.45, 10.0), (-51.2, fy + 0.45, 10.0)]
        m.add_tapered_prism(fb, ft, "trim", "trim", "trim", sg=34)

    # Twin rally exhausts
    for ey in (17.2, -17.2):
        m.add_cylinder_x(x0=-52.6, x1=-48.5, cy=ey, cz=7.8, r0=2.85, r1=2.75,
                         segs=12, mat="nozzle", sg=35, cap_x0=True, cap_x1=False, mat_cap="exhaust_inner")
        m.add_cylinder_x(x0=-52.7, x1=-50.6, cy=ey, cz=7.8, r0=2.10, r1=2.10,
                         segs=12, mat="exhaust_inner", sg=36, cap_x0=True, cap_x1=False, mat_cap="exhaust_inner")

    # =========================================================================
    # 7. INTEGRATED FENNEC ROOF-EDGE RALLY HATCH SPOILER (WING)
    # =========================================================================
    wing_ys = [0.0, 10.0, 20.0, 26.8]
    w_rings = []
    for wy in wing_ys:
        le = (-35.5, wy, 37.6)
        uc = (-41.5, wy, 39.2)
        te = (-47.2, wy, 39.6)
        lb = (-41.0, wy, 37.4)
        w_rings.append((le, uc, te, lb))
    for k in range(len(w_rings) - 1):
        r0, r1 = w_rings[k], w_rings[k + 1]
        m.add_quad_sym(r0[0], r1[0], r1[1], r0[1], "wing", sg=41, out_hint=(0.1, 0.0, 1.0))
        m.add_quad_sym(r0[1], r1[1], r1[2], r0[2], "wing", sg=41, out_hint=(-0.05, 0.0, 1.0))
        m.add_quad_sym(r0[0], r0[3], r1[3], r1[0], "wing", sg=41, out_hint=(0.05, 0.0, -1.0))
        m.add_quad_sym(r0[3], r0[2], r1[2], r1[3], "wing", sg=41, out_hint=(-0.1, 0.0, -1.0))
    # Cap wing sides flush with roof rails
    r_end = w_rings[-1]
    m.add_quad_sym(r_end[0], r_end[3], r_end[2], r_end[1], "wing", sg=42, out_hint=(0.0, 1.0, 0.0))

    violations, min_d = m.verify_wheel_clearance()
    print(f"[build_fennec] Wheel clearance check: violations={violations}, min_dist={min_d:.3f} uu")
    tris, verts = m.export_obj(obj_path, mtl_path, crease_deg=38.0)
    print(f"[build_fennec] Exported {obj_path}: {tris} triangles, {verts} unique positions")
    return tris, verts


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_fennec(
        os.path.join(root, "assets", "models", "fennec.obj"),
        os.path.join(root, "assets", "models", "fennec.mtl"),
    )
