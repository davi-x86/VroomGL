#!/usr/bin/env python3
"""
Parametric low-poly 3D automotive sculptor for the Rocket League Breakout.
Ultra-sleek 80s/90s wedge supercar (Lamborghini Countach / Ferrari Testarossa silhouette):
  - Razor-low pointed wedge nose (Z=10.5 -> 21.5) with recessed pop-up/flush xenon slit lamps
  - Dramatic Testarossa-style side strake air intakes feeding wide muscular rear haunches
  - Ultra-low fighter-jet wedge cockpit (Z_roof=32.4) with slatted rear engine cover louvers
  - Full-width dark rear mesh grille with glowing red LED bar, twin center exhausts & low wide wing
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
    # Classic wedge slope from razor-low nose tip (+74.5, Z=10.6) smoothly up to windshield (+28, Z=21.2)
    if x >= 28.0:
        t = clamp((74.5 - x) / (74.5 - 28.0), 0.0, 1.0)
        return 10.6 + 10.6 * (t ** 0.92)
    elif x >= -36.0:
        return lerp(21.2, 24.6, clamp((28.0 - x) / 64.0, 0.0, 1.0))
    else:
        return lerp(24.6, 23.2, clamp((-36.0 - x) / 16.5, 0.0, 1.0))


def belt_z(x):
    if x >= 58.0:
        t = clamp((74.5 - x) / 16.5, 0.0, 1.0)
        return lerp(10.4, 21.8, t ** 0.85)
    base = lerp(21.8, 25.4, smoothstep(58.0, -44.0, x))
    fb = 2.8 * math.exp(-((x - FRONT_AXLE_X) / 14.5) ** 2)
    rb = 2.0 * math.exp(-((x - REAR_AXLE_X) / 15.5) ** 2)
    tail_tuck = -1.6 * smoothstep(-46.0, -52.5, x)
    return base + fb + rb + tail_tuck


def half_w(x):
    # Dramatic tapered wedge nose expanding into ultra-wide Testarossa rear quarters!
    if x > 54.0:
        t = clamp((x - 54.0) / 20.5, 0.0, 1.0)
        return lerp(38.0, 26.5, t ** 1.35)
    # Continuously widens from front (+54) toward rear widebody (-34)
    base = lerp(35.8, 39.2, smoothstep(54.0, -28.0, x))
    ff = 3.2 * math.exp(-((x - FRONT_AXLE_X) / 14.0) ** 2)
    rf = 3.2 * math.exp(-((x - REAR_AXLE_X) / 16.0) ** 2)
    tail_t = -2.6 * smoothstep(-45.0, -52.5, x)
    return base + ff + rf + tail_t


def shoulder_w(x):
    return half_w(x) - lerp(2.8, 4.0, smoothstep(70.0, -48.0, x))


def lower_z(x):
    if x > 58.0:
        return lerp(4.8, 5.6, smoothstep(58.0, 74.5, x))
    if x < -45.0:
        return lerp(5.0, 9.2, smoothstep(-45.0, -52.5, x))
    return 4.8


def hood_surf_z(x, abs_y):
    ys = shoulder_w(x)
    zc = hood_z(x)
    zb = belt_z(x)
    t = clamp(abs_y / max(ys, 1.0), 0.0, 1.0)
    return lerp(zc, zb, t ** 1.15)


def build_breakout(obj_path, mtl_path):
    m = MeshBuilder("Breakout")

    arch_angles = [0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5, 180.0]
    front_arch_xs = [FRONT_AXLE_X + ARCH_R * math.cos(math.radians(a)) for a in arch_angles]
    rear_arch_xs  = [REAR_AXLE_X  + ARCH_R * math.cos(math.radians(a)) for a in arch_angles]

    stations_x = (
        [74.5, 70.0, 64.5, 58.5]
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
            zb = max(zb, az + 1.75)
            z_flare = max(az + 0.85, lerp(zb, az, 0.42))
            z_lip = az
            y_lip = ym - 0.50
        else:
            z_flare = lerp(zb, zl, 0.42)
            z_lip = zl
            y_lip = ym - 1.8

        zr1 = lerp(zc, zb, 0.32)
        zr2 = lerp(zc, zb, 0.74)
        if az is not None:
            zr1 = max(zr1, az + 0.45)
            zr2 = max(zr2, az + 0.95)

        p0 = (x, 0.0,          zc)
        p1 = (x, ys * 0.40,    zr1)
        p2 = (x, ys * 0.78,    zr2)
        p3 = (x, ys,           zb)
        p4 = (x, ym,           z_flare)
        p5 = (x, y_lip,        z_lip)
        p6 = (x, WELL_INNER_Y, z_lip if az is not None else max(4.5, zl - 0.3))
        rows.append((p0, p1, p2, p3, p4, p5, p6))

    for i in range(len(xs) - 1):
        a, b = rows[i], rows[i + 1]
        m.add_quad_sym(a[0], a[1], b[1], b[0], "paint", sg=1, out_hint=(0.0, 0.05, 1.0))
        m.add_quad_sym(a[1], a[2], b[2], b[1], "paint", sg=1, out_hint=(0.0, 0.25, 0.95))
        m.add_quad_sym(a[2], a[3], b[3], b[2], "paint", sg=1, out_hint=(0.0, 0.55, 0.80))
        m.add_quad_sym(a[3], a[4], b[4], b[3], "paint", sg=2, out_hint=(0.0, 0.90, 0.35))
        m.add_quad_sym(a[4], a[5], b[5], b[4], "paint", sg=2, out_hint=(0.0, 0.96, -0.05))
        span_arch = (in_fa[i] and in_fa[i + 1]) or (in_ra[i] and in_ra[i + 1])
        m.add_quad_sym(a[5], a[6], b[6], b[5], "wheelwell" if span_arch else "trim",
                       sg=3, out_hint=(0.0, 0.0, -1.0))

    m.add_wheel_well_backplate(FRONT_AXLE_X, x_min=-52.0, x_max=73.0)
    m.add_wheel_well_backplate(REAR_AXLE_X,  x_min=-52.0, x_max=73.0)

    for x0, x1 in ((73.0, 52.0), (52.0, 22.0), (22.0, -18.0), (-18.0, -49.0)):
        m.add_quad((x0, WELL_INNER_Y, 4.6), (x0, -WELL_INNER_Y, 4.6),
                   (x1, -WELL_INNER_Y, 4.6), (x1, WELL_INNER_Y, 4.6),
                   "trim", sg=5, out_hint=(0.0, 0.0, -1.0))

    # =========================================================================
    # 2. RAZOR WEDGE NOSE, SLIT XENON HEADLIGHTS & FRONT SPLITTER
    # =========================================================================
    nose = rows[0]  # X = 74.5
    n_bot = [(74.0 - 0.5 * k, p[1], 5.2) for k, p in enumerate(nose[:5])]
    for k in range(4):
        m.add_quad_sym(nose[k], n_bot[k], n_bot[k + 1], nose[k + 1], "paint", sg=6, out_hint=(1.0, 0.2, 0.0))
    m.add_tri_sym(nose[4], n_bot[4], nose[5], "paint", sg=6, out_hint=(0.75, 0.65, 0.0))
    m.add_quad_sym(n_bot[0], (73.0, 0.0, 4.6), (73.0, WELL_INNER_Y, 4.6), n_bot[3],
                   "trim", sg=5, out_hint=(0.0, 0.0, -1.0))

    # Low black air-dam grille & sharp chin splitter
    m.add_quad_sym((74.6, 0.0, 9.2), (74.6, 0.0, 5.8), (73.6, 22.0, 5.8), (73.6, 22.0, 9.2),
                   "wheelwell", sg=10, out_hint=(1.0, 0.05, 0.0))
    m.add_box((74.0, 0.0, 4.4), (2.0, 27.0, 0.9), "trim", sg=11)

    # Razor-thin exotic wedge xenon headlamps on the sleek sloped front corners!
    def hpt(x, y, dz=0.0):
        return (x, y, hood_surf_z(x, y) + dz)

    hl_b = [hpt(72.5, 13.5, 0.55), hpt(70.0, 24.5, 0.55), hpt(62.5, 27.5, 0.65), hpt(66.5, 16.5, 0.65)]
    hl_l = [hpt(72.3, 14.5, 0.90), hpt(70.0, 23.8, 0.90), hpt(63.8, 26.5, 0.98), hpt(67.2, 17.2, 0.98)]
    m.add_quad_sym(hl_b[0], hl_b[1], hl_b[2], hl_b[3], "wheelwell", sg=12, out_hint=(0.55, 0.25, 0.80))
    m.add_quad_sym(hl_l[0], hl_l[1], hl_l[2], hl_l[3], "headlight", sg=13, out_hint=(0.55, 0.25, 0.80))

    # =========================================================================
    # 3. ICONIC TESTAROSSA SIDE STRAKES & LOW SIDE SKIRTS
    # =========================================================================
    sk_xs = [22.2, 11.0, 0.0, -10.0, -18.2]
    for k in range(len(sk_xs) - 1):
        x0, x1 = sk_xs[k], sk_xs[k + 1]
        y0, y1 = half_w(x0) + 0.35, half_w(x1) + 0.35
        m.add_quad_sym((x0, y0 - 0.3, 6.8), (x0, y0, 3.8), (x1, y1, 3.8), (x1, y1 - 0.3, 6.8),
                       "trim", sg=17, out_hint=(0.0, 1.0, 0.0))

    # Bold recessed Testarossa side intake duct with 3 horizontal painted strakes!
    sc_f_y = half_w(6.0) + 0.4
    sc_r_y = half_w(-17.0) + 0.7
    m.add_quad_sym(( 6.0, sc_f_y, 17.6), ( 7.0, sc_f_y, 9.2),
                   (-17.0, sc_r_y, 9.6), (-17.5, sc_r_y, 19.2),
                   "wheelwell", sg=18, out_hint=(0.1, 1.0, 0.0))
    for sz in (11.8, 14.4, 17.0):
        m.add_quad_sym(( 6.2, sc_f_y + 0.45, sz + 0.45), ( 6.4, sc_f_y + 0.45, sz - 0.45),
                       (-17.2, sc_r_y + 0.55, sz + 0.35), (-17.3, sc_r_y + 0.55, sz + 1.25),
                       "paint", sg=19, out_hint=(0.1, 1.0, 0.0))

    # =========================================================================
    # 4. ULTRA-LOW FIGHTER-JET WEDGE COCKPIT (Z_ROOF = 32.4) + ENGINE LOUVERS
    # =========================================================================
    cowl_s = (26.0, 29.0, 21.8)
    deck_s = (-38.0, 28.5, 25.8)

    rf_c = (  4.0,  0.0, 31.8)
    rf_m = (  3.5, 11.2, 31.4)
    rf_s = (  2.8, 19.6, 30.5)

    rm_c = ( -7.5,  0.0, 32.4)
    rm_m = ( -7.5, 11.4, 32.0)
    rm_s = ( -7.5, 19.8, 31.0)

    rr_c = (-19.0,  0.0, 31.8)
    rr_m = (-19.0, 11.0, 31.4)
    rr_s = (-18.5, 19.2, 30.4)

    m.add_quad_sym(rf_c, rf_m, rm_m, rm_c, "paint", sg=20, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rf_m, rf_s, rm_s, rm_m, "paint", sg=20, out_hint=(0.0, 0.15, 1.0))
    m.add_quad_sym(rm_c, rm_m, rr_m, rr_c, "paint", sg=20, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rm_m, rm_s, rr_s, rr_m, "paint", sg=20, out_hint=(0.0, 0.15, 1.0))

    # Sleek raked supercar windshield + slim A-pillars
    ap_bi = (27.5, 25.4, 21.6)
    ap_ti = ( 3.4, 17.2, 30.8)
    m.add_quad_sym(cowl_s, ap_bi, ap_ti, rf_s, "paint", sg=21, out_hint=(0.55, 0.65, 0.55))

    ws_cb = (30.5,  0.0, 21.2)
    ws_mb = (29.2, 13.5, 21.4)
    ws_ct = ( 4.2,  0.0, 31.6)
    ws_mt = ( 3.8, 10.6, 31.2)
    m.add_quad_sym(ws_cb, ws_mb, ws_mt, ws_ct, "glass", sg=22, out_hint=(0.45, 0.08, 0.88))
    m.add_quad_sym(ws_mb, ap_bi, ap_ti, ws_mt, "glass", sg=22, out_hint=(0.42, 0.30, 0.85))

    rail_f = (  2.2, 20.6, 29.6)
    rail_m = ( -7.5, 20.8, 30.0)
    rail_r = (-18.6, 20.2, 29.5)
    m.add_quad_sym(rf_s, rail_f, rail_m, rm_s, "paint", sg=21, out_hint=(0.0, 0.85, 0.5))
    m.add_quad_sym(rm_s, rail_m, rail_r, rr_s, "paint", sg=21, out_hint=(0.0, 0.85, 0.5))

    # Wedge side glass + sweeping flying-buttress C-pillars
    c_bot = (-16.0, 30.6, 24.4)
    m.add_quad_sym(cowl_s, c_bot, rail_r, rail_f, "glass", sg=23, out_hint=(0.05, 0.88, 0.45))

    cp_ri = (-44.0, 20.2, 25.0)
    cp_ti = (-19.0, 15.8, 30.8)
    m.add_quad_sym(c_bot, deck_s, cp_ri, rail_r, "paint", sg=20, out_hint=(-0.3, 0.85, 0.45))
    m.add_quad_sym(rail_r, cp_ri, cp_ti, rr_s,   "paint", sg=20, out_hint=(-0.4, 0.45, 0.80))

    # Dark mid-engine louvered rear deck between flying buttresses (Lamborghini Countach / Diablo signature!)
    m.add_quad_sym((-19.2, 0.0, 31.6), cp_ti, cp_ri, (-44.5, 0.0, 24.6),
                   "wheelwell", sg=25, out_hint=(-0.3, 0.0, 0.95))
    # 4 crisp horizontal painted engine louvers!
    for lx in (-23.0, -28.0, -33.0, -38.0):
        t = clamp((-19.2 - lx) / (-19.2 - (-44.5)), 0.0, 1.0)
        lz = lerp(31.6, 24.6, t) + 0.55
        ly = lerp(15.2, 19.2, t)
        m.add_quad((lx + 1.4, -ly, lz - 0.1), (lx + 1.4, ly, lz - 0.1),
                   (lx - 1.4,  ly, lz + 0.45), (lx - 1.4, -ly, lz + 0.45),
                   "trim", sg=26, out_hint=(-0.25, 0.0, 0.96))

    # Sleek wedge wing mirrors
    mir_b = [(16.5, 33.4, 22.4), (20.8, 33.6, 22.4), (20.2, 38.0, 22.8), (16.4, 37.8, 22.8)]
    mir_t = [(16.7, 33.6, 24.4), (20.6, 33.8, 24.2), (20.0, 37.6, 24.6), (16.6, 37.4, 24.6)]
    m.add_tapered_prism_sym(mir_b, mir_t, "paint", "paint", "paint", sg=29)

    # =========================================================================
    # 5. WIDE EXOTIC REAR FASCIA, FULL-WIDTH LED TAIL, DIFFUSER & TWIN CENTER EXHAUST
    # =========================================================================
    tail = rows[-1]  # X = -52.5
    t_top = [(-52.8, 0.0, 21.8), (-52.8, tail[1][1], 21.8), (-52.8, tail[2][1], 21.8), (-52.6, tail[3][1], 21.8)]
    t_bot = [(-52.8, 0.0, 15.0), (-52.8, tail[1][1], 15.0), (-52.8, tail[2][1], 15.0), (-52.6, tail[3][1], 15.0)]
    t_bum = [(-52.8, 0.0,  9.5), (-52.8, tail[1][1],  9.5), (-52.8, tail[2][1],  9.5), (-52.8, tail[4][1] - 1.0, 9.5)]

    for k in range(3):
        m.add_quad_sym(tail[k], tail[k + 1], t_top[k + 1], t_top[k], "paint", sg=30, out_hint=(-1.0, 0.1, 0.05))
        m.add_quad_sym(t_top[k], t_top[k + 1], t_bot[k + 1], t_bot[k], "wheelwell", sg=31, out_hint=(-1.0, 0.1, 0.0))
        m.add_quad_sym(t_bot[k], t_bot[k + 1], t_bum[k + 1], t_bum[k], "paint", sg=30, out_hint=(-1.0, 0.1, -0.05))
    m.add_quad_sym(tail[3], tail[4], t_bum[3], t_top[3], "paint", sg=30, out_hint=(-0.8, 0.6, 0.0))
    m.add_tri_sym(tail[4], tail[5], t_bum[3], "paint", sg=30, out_hint=(-0.7, 0.7, 0.0))

    # Full-width glowing exotic crimson LED lightbar across dark rear grille
    m.add_quad_sym((-53.15, 0.0, 20.2), (-53.15, 32.8, 20.2), (-53.15, 32.8, 17.2), (-53.15, 0.0, 17.2),
                   "taillight", sg=32, out_hint=(-1.0, 0.0, 0.0))

    # Supercar carbon rear diffuser + 4 strakes + twin center chrome exhaust cannons!
    m.add_quad((-52.4, WELL_INNER_Y, 9.6), (-52.4, -WELL_INNER_Y, 9.6),
               (-49.0, -WELL_INNER_Y, 4.6), (-49.0, WELL_INNER_Y, 4.6),
               "trim", sg=33, out_hint=(-0.85, 0.0, -0.5))
    for fy in (12.5, 18.5, -12.5, -18.5):
        fb = [(-53.2, fy - 0.5, 4.8), (-48.5, fy - 0.5, 4.6), (-48.5, fy + 0.5, 4.6), (-53.2, fy + 0.5, 4.8)]
        ft = [(-52.6, fy - 0.45, 9.6), (-49.2, fy - 0.45, 9.6), (-49.2, fy + 0.45, 9.6), (-52.6, fy + 0.45, 9.6)]
        m.add_tapered_prism(fb, ft, "trim", "trim", "trim", sg=34)

    for ey in (5.2, -5.2):
        m.add_cylinder_x(x0=-54.6, x1=-50.0, cy=ey, cz=7.6, r0=2.85, r1=2.75,
                         segs=12, mat="nozzle", sg=35, cap_x0=True, cap_x1=False, mat_cap="exhaust_inner")
        m.add_cylinder_x(x0=-54.7, x1=-52.4, cy=ey, cz=7.6, r0=2.10, r1=2.10,
                         segs=12, mat="exhaust_inner", sg=36, cap_x0=True, cap_x1=False, mat_cap="exhaust_inner")

    # =========================================================================
    # 6. LOW WIDE COUNTACH-STYLE REAR WING (WING)
    # =========================================================================
    for sy in (21.5, -21.5):
        sb = [(-50.0, sy - 1.1, 23.0), (-43.0, sy - 1.1, 23.6), (-43.0, sy + 1.1, 23.6), (-50.0, sy + 1.1, 23.0)]
        st = [(-51.5, sy - 0.9, 29.8), (-44.5, sy - 0.9, 29.4), (-44.5, sy + 0.9, 29.4), (-51.5, sy + 0.9, 29.8)]
        m.add_tapered_prism(sb, st, "trim", "trim", "trim", sg=40, include_bot=False)

    wing_ys = [0.0, 12.0, 24.0, 36.5]
    w_rings = []
    for wy in wing_ys:
        le = (-43.5, wy, 29.4)
        uc = (-48.5, wy, 30.8)
        te = (-53.8, wy, 31.2)
        lb = (-48.5, wy, 29.2)
        w_rings.append((le, uc, te, lb))
    for k in range(len(w_rings) - 1):
        r0, r1 = w_rings[k], w_rings[k + 1]
        m.add_quad_sym(r0[0], r1[0], r1[1], r0[1], "wing", sg=41, out_hint=(0.1, 0.0, 1.0))
        m.add_quad_sym(r0[1], r1[1], r1[2], r0[2], "wing", sg=41, out_hint=(-0.05, 0.0, 1.0))
        m.add_quad_sym(r0[0], r0[3], r1[3], r1[0], "wing", sg=41, out_hint=(0.05, 0.0, -1.0))
        m.add_quad_sym(r0[3], r0[2], r1[2], r1[3], "wing", sg=41, out_hint=(-0.1, 0.0, -1.0))

    ep_out = [(-43.0, 37.6, 27.6), (-54.2, 37.6, 28.4), (-54.5, 37.6, 32.4), (-44.8, 37.6, 31.6)]
    ep_in  = [(p[0], p[1] - 1.2, p[2]) for p in ep_out]
    m.add_quad_sym(ep_out[0], ep_out[3], ep_out[2], ep_out[1], "wing", sg=42, out_hint=(0.0, 1.0, 0.0))
    m.add_quad_sym(ep_in[0],  ep_in[1],  ep_in[2],  ep_in[3],  "trim", sg=43, out_hint=(0.0, -1.0, 0.0))
    for k in range(4):
        kn = (k + 1) % 4
        m.add_quad_sym(ep_out[k], ep_out[kn], ep_in[kn], ep_in[k], "trim", sg=43)

    violations, min_d = m.verify_wheel_clearance()
    print(f"[build_breakout] Wheel clearance check: violations={violations}, min_dist={min_d:.3f} uu")
    tris, verts = m.export_obj(obj_path, mtl_path, crease_deg=38.0)
    print(f"[build_breakout] Exported {obj_path}: {tris} triangles, {verts} unique positions")
    return tris, verts


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_breakout(
        os.path.join(root, "assets", "models", "breakout.obj"),
        os.path.join(root, "assets", "models", "breakout.mtl"),
    )
