#!/usr/bin/env python3
"""
Parametric low-poly 3D automotive sculptor for the Rocket League Octane (v2 - Authentic Buggy/Hot-Rod).
Faithful to the real Rocket League Octane anatomy:
  - Short, blunt, rugged RC-buggy nose (X <= +60, right in line with front tires!) + bash skid plate
  - Fully open-wheel front stance with dual tubular A-arms, steering tie-rods & angled chrome shocks
  - Exposed mechanical dark lower chassis + chrome side exhaust headers below tapered painted body
  - Compact sculpted painted buggy shell with crisp V-creased hood & floating angular rear fender flares
  - Authentic staggered wheel clearance: Front R=12.5 (Z=10.5), Rear R=14.5 (Z=12.5, wide hot-rod stance!)
  - Compact high buggy greenhouse (Z_roof=38.6) with raked windshield, painted A/C pillars & rear roll-cage
  - Exposed rear V8 engine block, twin oversized rocket boost thrusters & tall swept Octane RC wing
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from car_sculpt_common import (
    FRONT_AXLE_X, REAR_AXLE_X, WHEEL_Z,
    MeshBuilder, clamp, lerp, smoothstep, wheel_arch_cutout,
)


def hood_z(x):
    """Compact steep Octane wedge: short blunt nose (+58.5, Z=14.2) -> cowl (+24, Z=25.2) -> high rear deck."""
    if x >= 24.0:
        t = clamp((58.5 - x) / (58.5 - 24.0), 0.0, 1.0)
        return 14.2 + 11.0 * (t ** 0.82)
    elif x >= -24.0:
        return lerp(25.2, 27.2, clamp((24.0 - x) / 48.0, 0.0, 1.0))
    else:
        return lerp(27.2, 24.5, clamp((-24.0 - x) / 25.0, 0.0, 1.0))


def upper_body_w(x):
    """
    Signature Rocket League Octane painted buggy shell planform:
    - Narrow tapered nose cone (|Y|=11.5..18.5) between the fully exposed front tires (X=+58.5..+22)
    - Compact tapered mid-body cockpit waist (|Y|=28.5 -> 25.5) with mechanical guts exposed below!
    - Tapers cleanly inward at the rear tail (|Y|=21.5) leaving the huge rear tires semi-exposed!
    """
    if x >= 24.0:
        t = clamp((x - 24.0) / (58.5 - 24.0), 0.0, 1.0)
        return lerp(19.5, 11.8, t ** 1.1)
    elif x >= 8.0:
        return lerp(19.5, 29.0, smoothstep(24.0, 8.0, x))
    elif x >= -20.0:
        return lerp(29.0, 27.0, smoothstep(8.0, -20.0, x))
    else:
        return lerp(27.0, 21.8, smoothstep(-20.0, -49.0, x))


def lower_shell_z(x):
    """Painted upper shell rides high above the exposed dark chassis & side headers (hot-rod rake!)."""
    if x >= 24.0:
        return lerp(10.8, 9.2, smoothstep(24.0, 58.5, x))
    elif x >= -20.0:
        return lerp(10.8, 12.6, smoothstep(24.0, -20.0, x))
    else:
        return lerp(12.6, 17.5, smoothstep(-20.0, -49.0, x))


def build_octane(obj_path, mtl_path):
    m = MeshBuilder("Octane")

    # =========================================================================
    # 1. COMPACT PAINTED RC-BUGGY UPPER SHELL (short nose, high hot-rod rake!)
    # =========================================================================
    xs = [58.5, 53.0, 46.0, 38.0, 30.0, 24.0, 18.0, 11.0, 4.0, -4.0, -12.0, -20.0, -28.0, -36.0, -43.0, -49.0]

    rows = []
    for x in xs:
        ym = upper_body_w(x)
        ys = max(7.0, ym - lerp(2.2, 3.6, smoothstep(56.0, -30.0, x)))
        zc = hood_z(x)
        zl = lower_shell_z(x)
        zb = zc - lerp(1.6, 2.2, smoothstep(58.5, 10.0, x))
        if x < -18.0:
            zb = max(zb, 24.0)

        # Crisp Octane V-hood center ridge + rounded buggy sides
        ridge = 0.85 * smoothstep(58.5, 36.0, x) * smoothstep(18.0, 28.0, x)
        p0 = (x, 0.0,        zc + ridge)
        p1 = (x, ys * 0.45,  lerp(zc, zb, 0.35) + ridge * 0.4)
        p2 = (x, ys,         zb)
        p3 = (x, ym,         lerp(zb, zl, 0.48))
        p4 = (x, ym - 1.8,   zl)
        p5 = (x, max(6.0, ym - 6.5), zl - 0.8)
        rows.append((p0, p1, p2, p3, p4, p5))

    for i in range(len(xs) - 1):
        a, b = rows[i], rows[i + 1]
        m.add_quad_sym(a[0], a[1], b[1], b[0], "paint", sg=1, out_hint=(0.0, 0.05, 1.0))
        m.add_quad_sym(a[1], a[2], b[2], b[1], "paint", sg=1, out_hint=(0.0, 0.40, 0.90))
        m.add_quad_sym(a[2], a[3], b[3], b[2], "paint", sg=1, out_hint=(0.0, 0.90, 0.35))
        m.add_quad_sym(a[3], a[4], b[4], b[3], "paint", sg=1, out_hint=(0.0, 0.92, -0.25))
        m.add_quad_sym(a[4], a[5], b[5], b[4], "trim",  sg=2, out_hint=(0.0, 0.0, -1.0))

    # =========================================================================
    # 2. EXPOSED DARK MECHANICAL LOWER CHASSIS TUB + CHROME SIDE HEADERS!
    # =========================================================================
    # Rugged dark off-road lower frame running underneath the painted shell (X = +57 .. -48)
    tub_xs = [56.5, 42.0, 22.0, 4.0, -16.0, -34.0, -48.0]
    tub_rows = []
    for x in tub_xs:
        if x >= 22.0:
            tw = lerp(17.5, 10.5, clamp((x - 22.0) / 34.5, 0.0, 1.0))
            tz_b = lerp(5.4, 7.0, clamp((x - 22.0) / 34.5, 0.0, 1.0))
        elif x >= -16.0:
            tw = lerp(22.5, 22.0, clamp((22.0 - x) / 38.0, 0.0, 1.0))
            tz_b = 5.2
        else:
            tw = lerp(21.5, 18.0, clamp((-16.0 - x) / 32.0, 0.0, 1.0))
            tz_b = lerp(5.2, 8.2, clamp((-16.0 - x) / 32.0, 0.0, 1.0))
        tz_t = lower_shell_z(x) + 0.8
        tub_rows.append((x, tw, tz_b, tz_t))

    for i in range(len(tub_rows) - 1):
        xa, wa, zba, zta = tub_rows[i]
        xb, wb, zbb, ztb = tub_rows[i + 1]
        # Side mechanical frame wall
        m.add_quad_sym((xa, wa, zta), (xa, wa, zba), (xb, wb, zbb), (xb, wb, ztb),
                       "trim", sg=4, out_hint=(0.0, 1.0, 0.0))
        # Bottom skid floor pan
        m.add_quad((xa, wa, zba), (xa, -wa, zba), (xb, -wb, zbb), (xb, wb, zbb),
                   "wheelwell", sg=5, out_hint=(0.0, 0.0, -1.0))

    # Signature Octane Exposed Chrome Side Exhaust Headers / Mechanical Pipes along sills!
    m.add_tube_sym(( 16.0, 24.2, 8.2), (-16.0, 24.0, 9.2), 1.55, 1.65, segs=8, mat="chrome", sg=6)
    m.add_tube_sym(( 12.0, 25.0, 11.2), (-14.0, 24.8, 12.0), 1.15, 1.20, segs=8, mat="nozzle", sg=6)
    # Side rocker guard rails protecting the exposed pipes
    m.add_tube_sym(( 19.5, 27.2, 6.6), (-17.5, 27.0, 7.2), 1.35, 1.35, segs=8, mat="trim", sg=7)

    # =========================================================================
    # 3. BLUNT OCTANE NOSE, SKID PLATE, DUAL HEADLIGHTS & FRONT SUSPENSION!
    # =========================================================================
    nose = rows[0]  # X = 58.5 (short, right in front of the front tires!)
    n_bot = [(59.4, p[1] * 0.90, 7.6) for p in nose[:5]]
    for k in range(4):
        m.add_quad_sym(nose[k], n_bot[k], n_bot[k + 1], nose[k + 1], "paint", sg=8, out_hint=(1.0, 0.2, 0.0))

    # Rugged front bash bumper + angled silver/dark skid plate under nose
    m.add_box((59.6, 0.0, 7.4), (2.2, 14.5, 1.8), "trim", sg=9)
    m.add_quad((60.8, -11.5, 8.2), (60.8, 11.5, 8.2), (55.5, 12.5, 5.2), (55.5, -12.5, 5.2),
               "nozzle", sg=10, out_hint=(0.6, 0.0, -0.8))
    # Short tubular bumper side bars curving back toward front suspension
    m.add_tube_sym((60.4, 13.0, 7.6), (55.0, 18.8, 8.4), 1.35, 1.15, segs=8, mat="trim", sg=11)

    # Recessed front grille + iconic Octane dual headlights on nose shoulders!
    m.add_quad_sym((59.8, 0.0, 12.6), (59.8, 0.0, 9.2), (59.2, 9.2, 9.2), (59.2, 9.2, 12.6),
                   "wheelwell", sg=12, out_hint=(1.0, 0.0, 0.0))
    # Twin recessed buggy headlamp pods mounted on nose cheeks (X = 53..47)
    m.add_quad_sym((55.8, 10.5, 14.8), (54.0, 15.8, 14.0), (47.5, 17.6, 17.6), (50.5, 12.0, 17.8),
                   "wheelwell", sg=12, out_hint=(0.75, 0.45, 0.50))
    m.add_quad_sym((56.2, 11.2, 15.0), (54.6, 15.4, 14.4), (48.8, 17.0, 17.4), (51.2, 12.6, 17.6),
                   "headlight", sg=13, out_hint=(0.75, 0.45, 0.50))

    # Fully Exposed Open-Wheel Front Suspension: Dual Wishbones + Chrome Coilover Shocks!
    # Connects narrow front chassis (|Y|~13..15) out to front wheel hub (X=38, |Y|=25.0, Z=10.5)
    m.add_tube_sym((45.0, 13.5, 8.2),  (38.0, 25.2, 8.8),  1.25, 1.10, segs=8, mat="trim", sg=14)
    m.add_tube_sym((31.0, 15.5, 8.2),  (38.0, 25.2, 8.8),  1.25, 1.10, segs=8, mat="trim", sg=14)
    m.add_tube_sym((43.8, 13.2, 13.2), (38.0, 25.2, 12.4), 1.05, 0.95, segs=8, mat="trim", sg=14)
    m.add_tube_sym((32.2, 15.2, 13.2), (38.0, 25.2, 12.4), 1.05, 0.95, segs=8, mat="trim", sg=14)
    # Angled chrome coilover shock absorber towers (super visible in 3/4 front & top views!)
    m.add_tube_sym((38.0, 13.8, 21.8), (38.0, 24.0, 9.6), 1.45, 1.25, segs=8, mat="chrome", sg=15)
    # Dark shock tower mount bracket
    m.add_box((38.0, 13.8, 20.6), (2.4, 1.8, 2.2), "trim", sg=14)
    m.add_box((38.0, -13.8, 20.6), (2.4, 1.8, 2.2), "trim", sg=14)

    # =========================================================================
    # 4. FLOATING ANGULAR REAR BUGGY FENDERS (CLEAR OF HUGE R=14.5 REAR TIRES!)
    # =========================================================================
    # Rear tire: center (-34.0, +/-31.8, 12.5), R=14.5 -> outer top Z=27.0, Y in [25.6..38.0]
    # Iconic Octane angled floating rear overfender arch wrapping cleanly above R_arch=16.4!
    REAR_Z = 12.5
    REAR_ARCH_R = 16.4
    fender_angles = [18.0, 42.0, 68.0, 95.0, 122.0, 148.0, 168.0]
    f_inner, f_outer, f_lip = [], [], []
    for a in fender_angles:
        rad = math.radians(a)
        fx = REAR_AXLE_X + REAR_ARCH_R * math.cos(rad)
        fz = REAR_Z + REAR_ARCH_R * math.sin(rad)
        # Inner edge meets painted rear quarter seamlessly; outer edge flares out over huge rear tire!
        iy = upper_body_w(fx) - 1.5
        f_inner.append((fx, iy,      fz + 0.6))
        f_outer.append((fx, 39.2,    fz + 0.3))
        f_lip.append(  (fx, 40.4,    fz - 1.8))

    for k in range(len(fender_angles) - 1):
        # Top painted floating fender arch
        m.add_quad_sym(f_inner[k], f_outer[k], f_outer[k + 1], f_inner[k + 1],
                       "paint", sg=18, out_hint=(0.0, 0.25, 0.96))
        # Outer angled fender lip
        m.add_quad_sym(f_outer[k], f_lip[k], f_lip[k + 1], f_outer[k + 1],
                       "paint", sg=19, out_hint=(0.0, 0.95, 0.25))
        # Dark underside of floating fender (watertight when viewed from below!)
        m.add_quad_sym(f_inner[k], f_lip[k + 1], f_lip[k], f_inner[k], "wheelwell", sg=20)
        m.add_quad_sym(f_inner[k], f_inner[k + 1], f_lip[k + 1], f_lip[k],
                       "wheelwell", sg=20, out_hint=(0.0, -0.1, -1.0))

    # Rear suspension lower axle link connecting chassis to huge rear hub (-34, +/-25.6, 12.5)
    m.add_tube_sym((-34.0, 18.0, 11.5), (-34.0, 26.2, 12.2), 1.5, 1.35, segs=8, mat="trim", sg=14)
    m.add_tube_sym((-26.0, 19.5, 10.0), (-34.0, 26.2, 11.8), 1.2, 1.10, segs=8, mat="trim", sg=14)

    # Compact side air scoop intake mounted neatly ahead of the floating rear fender!
    m.add_quad_sym((-8.0, 28.4, 21.8), (-7.0, 28.4, 14.5), (-18.5, 29.5, 15.0), (-19.0, 29.5, 23.0),
                   "wheelwell", sg=16, out_hint=(0.25, 0.95, 0.0))

    # =========================================================================
    # 5. COMPACT HIGH OCTANE BUGGY GREENHOUSE (Z_ROOF = 38.6, CLEAN CROWNED TOP)
    # =========================================================================
    cowl_s = (22.5, 20.6, 24.6)
    c_bot  = (-16.0, 24.4, 26.2)

    # Compact, sporty, tapered buggy cabin roof (shorter & tighter than street cars!)
    rf_c = (  7.0,  0.0, 38.0)
    rf_m = (  6.6,  9.2, 37.5)
    rf_s = (  5.8, 16.2, 36.2)

    rm_c = ( -5.5,  0.0, 38.6)
    rm_m = ( -5.5,  9.6, 38.0)
    rm_s = ( -5.5, 16.8, 36.7)

    rr_c = (-17.0,  0.0, 37.6)
    rr_m = (-17.0,  9.0, 37.0)
    rr_s = (-16.5, 15.8, 35.8)

    m.add_quad_sym(rf_c, rf_m, rm_m, rm_c, "paint", sg=21, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rf_m, rf_s, rm_s, rm_m, "paint", sg=21, out_hint=(0.0, 0.2, 1.0))
    m.add_quad_sym(rm_c, rm_m, rr_m, rr_c, "paint", sg=21, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rm_m, rm_s, rr_s, rr_m, "paint", sg=21, out_hint=(0.0, 0.2, 1.0))

    # Painted A-pillars + steeply raked buggy windshield
    ap_bi = (24.0, 17.0, 24.8)
    ap_ti = ( 6.4, 13.6, 36.6)
    m.add_quad_sym(cowl_s, ap_bi, ap_ti, rf_s, "paint", sg=22, out_hint=(0.68, 0.60, 0.45))

    ws_cb = (26.2,  0.0, 25.0)
    ws_mb = (25.0,  9.8, 24.9)
    ws_ct = ( 7.2,  0.0, 37.8)
    ws_mt = ( 6.8,  8.6, 37.4)
    m.add_quad_sym(ws_cb, ws_mb, ws_mt, ws_ct, "glass", sg=23, out_hint=(0.68, 0.08, 0.72))
    m.add_quad_sym(ws_mb, ap_bi, ap_ti, ws_mt, "glass", sg=23, out_hint=(0.65, 0.30, 0.68))

    # Painted roof side rails
    rail_f = (  5.2, 17.4, 35.0)
    rail_m = ( -5.5, 17.8, 35.4)
    rail_r = (-16.8, 17.0, 34.6)
    m.add_quad_sym(rf_s, rail_f, rail_m, rm_s, "paint", sg=22, out_hint=(0.0, 0.85, 0.5))
    m.add_quad_sym(rm_s, rail_m, rail_r, rr_s, "paint", sg=22, out_hint=(0.0, 0.85, 0.5))

    # Side windows + slim B-pillar + thick painted C-pillar
    bt_f, bt_r = (-2.2, 18.0, 35.2), (-5.0, 18.0, 35.2)
    bb_f, bb_r = ( 2.0, 24.8, 25.2), (-1.2, 24.8, 25.4)
    m.add_quad_sym(cowl_s, bb_f, bt_f, rail_f, "glass", sg=24, out_hint=(0.05, 0.88, 0.45))
    m.add_quad_sym(bb_f, bb_r, bt_r, bt_f, "trim", sg=25, out_hint=(0.0, 0.88, 0.45))
    m.add_quad_sym(bb_r, c_bot, rail_r, bt_r, "glass", sg=24, out_hint=(-0.05, 0.88, 0.45))

    # Rear cab bulkhead + exposed tubular buggy roll-cage bars sloping to rear deck!
    cp_ri = (-26.5, 16.5, 26.8)
    cp_ti = (-16.8, 12.8, 36.4)
    m.add_quad_sym(c_bot, (-28.0, 23.0, 26.4), cp_ri, rail_r, "paint", sg=21, out_hint=(-0.4, 0.8, 0.45))
    m.add_quad_sym(rail_r, cp_ri, cp_ti, rr_s, "paint", sg=21, out_hint=(-0.6, 0.4, 0.7))
    m.add_quad_sym((-17.2, 0.0, 37.4), cp_ti, cp_ri, (-27.0, 0.0, 26.8),
                   "glass", sg=26, out_hint=(-0.72, 0.0, 0.68))

    # Exposed dark roll-cage support bars framing the rear engine bay!
    m.add_tube_sym((-16.5, 14.5, 36.0), (-41.0, 14.0, 26.2), 1.15, 1.15, segs=8, mat="trim", sg=27)

    # =========================================================================
    # 6. EXPOSED REAR V8 ENGINE, TWIN OVERSIZED ROCKET THRUSTERS & TAIL
    # =========================================================================
    # Detailed exposed rear engine block & chrome dual intake manifold (X = -27 .. -46)
    eng_b = [(-46.5, -12.5, 23.8), (-26.5, -13.0, 26.2), (-26.5, 13.0, 26.2), (-46.5, 12.5, 23.8)]
    eng_t = [(-45.5,  -9.5, 28.4), (-28.5, -10.0, 30.2), (-28.5, 10.0, 30.2), (-45.5,  9.5, 28.4)]
    m.add_tapered_prism(eng_b, eng_t, "trim", "trim", "trim", sg=28, include_bot=False)
    for vy in (5.6, -5.6):
        m.add_box((-37.0, vy, 29.8), (6.5, 2.4, 1.5), "chrome", sg=29)
    # Central dark supercharger pulley / air cleaner cover
    m.add_box((-36.0, 0.0, 30.4), (5.2, 2.2, 1.2), "nozzle", sg=29)

    # Rear fascia closeout
    tail = rows[-1]  # X = -49.0
    t_bot = [(-49.2, p[1], 16.5) for p in tail[:4]]
    t_low = [(-48.6, min(p[1], 18.0), 8.4) for p in tail[:4]]
    for k in range(3):
        m.add_quad_sym(tail[k], tail[k + 1], t_bot[k + 1], t_bot[k], "paint", sg=30, out_hint=(-1.0, 0.1, 0.05))
        m.add_quad_sym(t_bot[k], t_bot[k + 1], t_low[k + 1], t_low[k], "trim", sg=31, out_hint=(-1.0, 0.1, -0.05))

    # Sleek red Octane rear LED taillight strips right above the twin rocket thrusters!
    m.add_quad_sym((-49.6, 5.5, 22.8), (-49.6, 19.8, 22.8), (-49.6, 19.8, 20.6), (-49.6, 5.5, 20.6),
                   "taillight", sg=32, out_hint=(-1.0, 0.0, 0.0))

    # Signature Octane Oversized Twin Rocket Boost Thrusters!
    for ny in (9.5, -9.5):
        m.add_cylinder_x(x0=-53.4, x1=-45.5, cy=ny, cz=14.6, r0=4.7, r1=4.2,
                         segs=12, mat="nozzle", sg=35, cap_x0=True, cap_x1=False, mat_cap="exhaust_inner")
        m.add_cylinder_x(x0=-53.5, x1=-50.5, cy=ny, cz=14.6, r0=3.6, r1=3.6,
                         segs=12, mat="exhaust_inner", sg=36, cap_x0=True, cap_x1=False, mat_cap="exhaust_inner")

    # =========================================================================
    # 7. ICONIC TALL OCTANE RC-BUGGY WING (HIGH SWEPT MAINPLANE + BIG ENDPLATES!)
    # =========================================================================
    for sy in (15.5, -15.5):
        sb = [(-47.0, sy - 1.1, 24.0), (-39.0, sy - 1.1, 25.0), (-39.0, sy + 1.1, 25.0), (-47.0, sy + 1.1, 24.0)]
        st = [(-51.5, sy - 0.9, 37.8), (-43.0, sy - 0.9, 36.6), (-43.0, sy + 0.9, 36.6), (-51.5, sy + 0.9, 37.8)]
        m.add_tapered_prism(sb, st, "trim", "trim", "trim", sg=40, include_bot=False)

    wing_ys = [0.0, 11.5, 23.0, 35.5]
    w_rings = []
    for wy in wing_ys:
        t = wy / 35.5
        cx = -46.8 - 1.4 * (t ** 1.5)
        cz = 37.8 + 0.6 * (t ** 1.5)
        le = (cx + 7.6, wy, cz - 0.6)
        uc = (cx + 1.0, wy, cz + 1.2)
        te = (cx - 7.6, wy, cz + 2.1)
        lb = (cx + 0.2, wy, cz - 0.8)
        w_rings.append((le, uc, te, lb))

    for k in range(len(w_rings) - 1):
        r0, r1 = w_rings[k], w_rings[k + 1]
        m.add_quad_sym(r0[0], r1[0], r1[1], r0[1], "wing", sg=41, out_hint=(0.15, 0.0, 1.0))
        m.add_quad_sym(r0[1], r1[1], r1[2], r0[2], "wing", sg=41, out_hint=(-0.05, 0.0, 1.0))
        m.add_quad_sym(r0[0], r0[3], r1[3], r1[0], "wing", sg=41, out_hint=(0.15, 0.0, -1.0))
        m.add_quad_sym(r0[3], r0[2], r1[2], r1[3], "wing", sg=41, out_hint=(-0.1, 0.0, -1.0))

    # Signature oversized trapezoidal RC-buggy wing endplates!
    ep_out = [(-38.8, 36.8, 34.4), (-55.4, 36.8, 36.2), (-56.4, 36.8, 41.6), (-42.2, 36.8, 40.2)]
    ep_in  = [(p[0], p[1] - 1.3, p[2]) for p in ep_out]
    m.add_quad_sym(ep_out[0], ep_out[3], ep_out[2], ep_out[1], "wing", sg=42, out_hint=(0.0, 1.0, 0.0))
    m.add_quad_sym(ep_in[0],  ep_in[1],  ep_in[2],  ep_in[3],  "trim", sg=43, out_hint=(0.0, -1.0, 0.0))
    for k in range(4):
        kn = (k + 1) % 4
        m.add_quad_sym(ep_out[k], ep_out[kn], ep_in[kn], ep_in[k], "trim", sg=43)

    tris, verts = m.export_obj(obj_path, mtl_path, crease_deg=38.0)
    print(f"[build_octane] Exported {obj_path}: {tris} triangles, {verts} unique positions")
    return tris, verts


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_octane(
        os.path.join(root, "assets", "models", "octane.obj"),
        os.path.join(root, "assets", "models", "octane.mtl"),
    )
