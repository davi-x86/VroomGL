#!/usr/bin/env python3
"""
Parametric low-poly 3D automotive sculptor for the Rocket League Takumi RX-T (v4 - Authentic RL Scale).
Generates Wavefront OBJ + MTL in assets/models/takumi_rxt.{obj,mtl} matched 1:1 to
Rocket League's authentic Octane/Takumi proportions and R=12.5 uu wheels:
  - Hitbox envelope: 118.0 x 84.2 x 36.2 uu (X in [-45.1, +72.9], |Y| <= 42.1, Z in [2.7, 38.8])
  - Authentic wheels: front (+38.0, +/-30.5, 10.5), rear (-34.0, +/-30.5, 10.5), R=12.5, W=10.5
  - Sleek low-slung JDM widebody coupe stance (hood Z~23, roof peak Z=37.8, GT wing Z=35..38.8)
  - 9-segment circular wheel arches (R=14.3) tightly fitted over R=12.5 wheels
  - Watertight recessed dark wheel-well liners + full underbody belly pan
  - Surface-anchored swept JDM xenon headlights + louvered hood vents + intercooler grille + splitter
  - Fastback coupe greenhouse with painted A/C pillars, dark B-pillar, crowned roof & tinted glass
  - Full-width glowing crimson RX-T LED taillight bar, 4-fin carbon diffuser, F1 brake light, twin exhausts
  - Crease-angle auto-smooth normals (38 deg) + clean 4-quadrant decal UV atlas
"""

import math
import os
from collections import defaultdict

# ---------------------------------------------------------------------------
# Vector math helpers
# ---------------------------------------------------------------------------

def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

def vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )

def vlen(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])

def vnorm(a, fallback=(0.0, 0.0, 1.0)):
    l = vlen(a)
    if l < 1e-9:
        return fallback
    return (a[0] / l, a[1] / l, a[2] / l)

def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)

def lerp(a, b, t):
    return a + (b - a) * t

def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Materials & Mesh Builder
# ---------------------------------------------------------------------------

MATERIALS = {
    "paint":         (1.00, 1.00, 1.00),
    "wing":          (1.00, 1.00, 1.00),
    "trim":          (0.11, 0.12, 0.15),
    "wheelwell":     (0.05, 0.06, 0.08),
    "glass":         (0.07, 0.11, 0.17),
    "headlight":     (0.88, 0.96, 1.00),
    "taillight":     (0.98, 0.14, 0.18),
    "nozzle":        (0.66, 0.72, 0.78),
    "exhaust_inner": (0.04, 0.04, 0.05),
}


class MeshBuilder:
    def __init__(self):
        self.verts = []
        self.vert_map = {}
        self.tris = []

    def add_vert(self, p):
        key = (round(p[0] * 50.0), round(p[1] * 50.0), round(p[2] * 50.0))
        idx = self.vert_map.get(key)
        if idx is None:
            idx = len(self.verts)
            self.verts.append((float(p[0]), float(p[1]), float(p[2])))
            self.vert_map[key] = idx
        return idx

    def add_tri(self, p0, p1, p2, mat="paint", sg=0, out_hint=None):
        e1 = vsub(p1, p0)
        e2 = vsub(p2, p0)
        n = vcross(e1, e2)
        if vlen(n) < 1e-6:
            return
        if out_hint is not None and vdot(n, out_hint) < 0.0:
            p1, p2 = p2, p1
        i0 = self.add_vert(p0)
        i1 = self.add_vert(p1)
        i2 = self.add_vert(p2)
        if i0 == i1 or i1 == i2 or i2 == i0:
            return
        self.tris.append((i0, i1, i2, mat, sg))

    def add_quad(self, p0, p1, p2, p3, mat="paint", sg=0, out_hint=None):
        d02 = vlen(vsub(p2, p0))
        d13 = vlen(vsub(p3, p1))
        if d02 <= d13:
            self.add_tri(p0, p1, p2, mat, sg, out_hint)
            self.add_tri(p0, p2, p3, mat, sg, out_hint)
        else:
            self.add_tri(p0, p1, p3, mat, sg, out_hint)
            self.add_tri(p1, p2, p3, mat, sg, out_hint)

    def add_tri_sym(self, p0, p1, p2, mat="paint", sg=0, out_hint=None):
        self.add_tri(p0, p1, p2, mat, sg, out_hint)
        mp0 = (p0[0], -p0[1], p0[2])
        mp1 = (p1[0], -p1[1], p1[2])
        mp2 = (p2[0], -p2[1], p2[2])
        mhint = None if out_hint is None else (out_hint[0], -out_hint[1], out_hint[2])
        self.add_tri(mp0, mp2, mp1, mat, sg, mhint)

    def add_quad_sym(self, p0, p1, p2, p3, mat="paint", sg=0, out_hint=None):
        self.add_quad(p0, p1, p2, p3, mat, sg, out_hint)
        mp0 = (p0[0], -p0[1], p0[2])
        mp1 = (p1[0], -p1[1], p1[2])
        mp2 = (p2[0], -p2[1], p2[2])
        mp3 = (p3[0], -p3[1], p3[2])
        mhint = None if out_hint is None else (out_hint[0], -out_hint[1], out_hint[2])
        self.add_quad(mp0, mp3, mp2, mp1, mat, sg, mhint)

    def add_box(self, c, h, mat="trim", sg=99):
        x0, x1 = c[0] - h[0], c[0] + h[0]
        y0, y1 = c[1] - h[1], c[1] + h[1]
        z0, z1 = c[2] - h[2], c[2] + h[2]
        self.add_quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), mat, sg, (0, 0, 1))
        self.add_quad((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0), mat, sg, (0, 0, -1))
        self.add_quad((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), mat, sg, (1, 0, 0))
        self.add_quad((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), mat, sg, (-1, 0, 0))
        self.add_quad((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1), mat, sg, (0, 1, 0))
        self.add_quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), mat, sg, (0, -1, 0))

    def add_tapered_prism(self, bot, top, mat_side="trim", mat_top="trim", mat_bot="trim", sg=99,
                          include_bot=True, include_top=True):
        if include_top:
            self.add_quad(top[0], top[1], top[2], top[3], mat_top, sg, (0, 0, 1))
        if include_bot:
            self.add_quad(bot[0], bot[3], bot[2], bot[1], mat_bot, sg, (0, 0, -1))
        for k in range(4):
            kn = (k + 1) % 4
            self.add_quad(bot[k], bot[kn], top[kn], top[k], mat_side, sg)

    def add_cylinder_x(self, x0, x1, cy, cz, r0, r1, segs, mat="nozzle", sg=50,
                       cap_x0=False, cap_x1=False, mat_cap="exhaust_inner",
                       tilt_z=0.0, tilt_y=0.0):
        ring0 = []
        ring1 = []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            ca, sa = math.cos(a), math.sin(a)
            ring0.append((x0, cy + ca * r0, cz + sa * r0))
            ring1.append((x1, cy + tilt_y + ca * r1, cz + tilt_z + sa * r1))
        for i in range(segs):
            inext = (i + 1) % segs
            p00, p01 = ring0[i], ring0[inext]
            p10, p11 = ring1[i], ring1[inext]
            mid_y = 0.25 * (p00[1] + p01[1] + p10[1] + p11[1]) - cy
            mid_z = 0.25 * (p00[2] + p01[2] + p10[2] + p11[2]) - cz
            self.add_quad(p00, p10, p11, p01, mat, sg, (0.0, mid_y, mid_z))
        if cap_x0:
            c0 = (x0, cy, cz)
            for i in range(segs):
                inext = (i + 1) % segs
                self.add_tri(c0, ring0[inext], ring0[i], mat_cap, sg + 1, (-1.0, 0.0, 0.0))
        if cap_x1:
            c1 = (x1, cy + tilt_y, cz + tilt_z)
            for i in range(segs):
                inext = (i + 1) % segs
                self.add_tri(c1, ring1[i], ring1[inext], mat_cap, sg + 1, (1.0, 0.0, 0.0))

    def compute_uv(self, pos, fn, mat):
        kMinX, kMaxX = -56.0, 78.0
        kMinY, kMaxY = -44.0, 44.0
        kMinZ, kMaxZ = 2.0, 46.0

        def norm01(val, lo, hi):
            return clamp((val - lo) / (hi - lo), 0.0, 1.0)

        if mat == "wing":
            ty = 1.0 - norm01(pos[1], kMinY, kMaxY)
            tx = 1.0 - norm01(pos[0], -56.0, -24.0)
            return (0.53 + ty * 0.44, 0.35 + tx * 0.12)

        ax, ay, az = abs(fn[0]), abs(fn[1]), abs(fn[2])
        if az >= ax and az >= ay:
            if fn[2] < 0.0:
                return None
            ty = 1.0 - norm01(pos[1], kMinY, kMaxY)
            tx = 1.0 - norm01(pos[0], kMinX, kMaxX)
            return (0.03 + ty * 0.44, 0.03 + tx * 0.44)
        elif ay >= ax:
            tz = 1.0 - norm01(pos[2], kMinZ, kMaxZ)
            if fn[1] > 0.0:
                tx = norm01(pos[0], kMinX, kMaxX)
                return (0.03 + tx * 0.44, 0.53 + tz * 0.44)
            else:
                tx = 1.0 - norm01(pos[0], kMinX, kMaxX)
                return (0.53 + tx * 0.44, 0.53 + tz * 0.44)
        else:
            tz = 1.0 - norm01(pos[2], kMinZ, kMaxZ)
            if fn[0] > 0.0:
                ty = norm01(pos[1], kMinY, kMaxY)
                return (0.53 + ty * 0.44, 0.03 + tz * 0.13)
            else:
                ty = 1.0 - norm01(pos[1], kMinY, kMaxY)
                return (0.53 + ty * 0.44, 0.19 + tz * 0.13)

    def verify_wheel_clearance(self, axles=(38.0, -34.0), wz=10.5, y_band=(24.5, 36.5), min_r=13.6):
        violations = 0
        min_found = 999.0
        for ti, (i0, i1, i2, mat, sg) in enumerate(self.tris):
            pts = (self.verts[i0], self.verts[i1], self.verts[i2])
            for p in pts:
                if y_band[0] <= abs(p[1]) <= y_band[1]:
                    for cx in axles:
                        d = math.hypot(p[0] - cx, p[2] - wz)
                        min_found = min(min_found, d)
                        if d < min_r:
                            violations += 1
                            if violations <= 5:
                                print(f"  [clearance-v] mat={mat} p={p} cx={cx} d={d:.3f}")
            for e in range(3):
                a, b = pts[e], pts[(e + 1) % 3]
                mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]))
                if any(y_band[0] <= abs(q[1]) <= y_band[1] for q in (a, b, mid)):
                    for t in (0.25, 0.50, 0.75):
                        q = (lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t))
                        if y_band[0] <= abs(q[1]) <= y_band[1]:
                            for cx in axles:
                                d = math.hypot(q[0] - cx, q[2] - wz)
                                min_found = min(min_found, d)
                                if d < min_r:
                                    violations += 1
                                    if violations <= 5:
                                        print(f"  [clearance-e] mat={mat} q={q} cx={cx} d={d:.3f}")
        return violations, min_found

    def export_obj(self, obj_path, mtl_path, crease_deg=38.0):
        cos_crease = math.cos(math.radians(crease_deg))

        face_normals = []
        face_areas = []
        vert_tris = defaultdict(list)
        for ti, (i0, i1, i2, mat, sg) in enumerate(self.tris):
            p0, p1, p2 = self.verts[i0], self.verts[i1], self.verts[i2]
            c = vcross(vsub(p1, p0), vsub(p2, p0))
            area = 0.5 * vlen(c)
            fn = vnorm(c)
            face_normals.append(fn)
            face_areas.append(area)
            vert_tris[i0].append(ti)
            vert_tris[i1].append(ti)
            vert_tris[i2].append(ti)

        vn_list = []
        vn_map = {}
        vt_list = []
        vt_map = {}

        def intern_vn(n):
            key = (round(n[0] * 10000.0), round(n[1] * 10000.0), round(n[2] * 10000.0))
            idx = vn_map.get(key)
            if idx is None:
                idx = len(vn_list)
                vn_list.append(n)
                vn_map[key] = idx
            return idx

        def intern_vt(u, v_topdown):
            v_obj = 1.0 - v_topdown
            key = (round(u * 10000.0), round(v_obj * 10000.0))
            idx = vt_map.get(key)
            if idx is None:
                idx = len(vt_list)
                vt_list.append((u, v_obj))
                vt_map[key] = idx
            return idx

        mat_faces = defaultdict(list)
        for ti, (i0, i1, i2, mat, sg) in enumerate(self.tris):
            fn = face_normals[ti]
            tri_corners = []
            for vi in (i0, i1, i2):
                acc = [0.0, 0.0, 0.0]
                for other_ti in vert_tris[vi]:
                    _, _, _, omat, osg = self.tris[other_ti]
                    if omat != mat or osg != sg:
                        continue
                    ofn = face_normals[other_ti]
                    if vdot(fn, ofn) >= cos_crease:
                        w = face_areas[other_ti]
                        acc[0] += ofn[0] * w
                        acc[1] += ofn[1] * w
                        acc[2] += ofn[2] * w
                sn = vnorm((acc[0], acc[1], acc[2]), fn)
                if vdot(sn, fn) <= 0.12:
                    sn = fn
                vn_idx = intern_vn(sn)

                vt_idx = -1
                if mat in ("paint", "wing"):
                    uv = self.compute_uv(self.verts[vi], fn, mat)
                    if uv is not None:
                        vt_idx = intern_vt(uv[0], uv[1])

                tri_corners.append((vi, vt_idx, vn_idx))
            mat_faces[mat].append(tri_corners)

        os.makedirs(os.path.dirname(mtl_path), exist_ok=True)
        with open(mtl_path, "w", encoding="utf-8") as fm:
            fm.write("# Rocket League Clone - Takumi RX-T Material Library\n")
            for mname, (r, g, b) in MATERIALS.items():
                fm.write(f"\nnewmtl {mname}\n")
                fm.write(f"Kd {r:.4f} {g:.4f} {b:.4f}\n")
                fm.write("Ka 0.0500 0.0500 0.0500\n")
                if mname in ("paint", "wing", "glass"):
                    fm.write("Ks 0.8500 0.8500 0.8500\nNs 96.0\n")
                else:
                    fm.write("Ks 0.2500 0.2500 0.2500\nNs 24.0\n")

        mtl_basename = os.path.basename(mtl_path)
        with open(obj_path, "w", encoding="utf-8") as fo:
            fo.write("# Rocket League Clone - Takumi RX-T Low-Poly 3D Car Model (Authentic RL Scale)\n")
            fo.write(f"# Triangles: {len(self.tris)} | Unique Positions: {len(self.verts)}\n")
            fo.write(f"mtllib {mtl_basename}\n")
            fo.write("o Takumi_RXT\n\n")
            for x, y, z in self.verts:
                fo.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
            fo.write("\n")
            for u, v in vt_list:
                fo.write(f"vt {u:.5f} {v:.5f}\n")
            fo.write("\n")
            for nx, ny, nz in vn_list:
                fo.write(f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n")
            fo.write("\n")
            for mname in MATERIALS.keys():
                faces = mat_faces.get(mname)
                if not faces:
                    continue
                fo.write(f"g takumi_{mname}\n")
                fo.write(f"usemtl {mname}\n")
                for tri in faces:
                    parts = []
                    for vi, vti, vni in tri:
                        if vti >= 0:
                            parts.append(f"{vi + 1}/{vti + 1}/{vni + 1}")
                        else:
                            parts.append(f"{vi + 1}//{vni + 1}")
                    fo.write("f " + " ".join(parts) + "\n")
                fo.write("\n")

        return len(self.tris), len(self.verts)


# ---------------------------------------------------------------------------
# Authentic Rocket League Takumi RX-T Surface Curves (v4)
# ---------------------------------------------------------------------------

def hood_deck_z(x):
    """Low, sleek JDM coupe centerline matching Rocket League Takumi RX-T height."""
    if x >= 22.0:
        t = clamp((71.5 - x) / (71.5 - 22.0), 0.0, 1.0)
        return 15.2 + 9.2 * (1.0 - (1.0 - t) ** 1.72)
    elif x >= -34.0:
        t = clamp((22.0 - x) / 56.0, 0.0, 1.0)
        return lerp(24.4, 25.4, t)
    else:
        t = clamp((-34.0 - x) / 17.8, 0.0, 1.0)
        return lerp(25.4, 23.6, t ** 1.15)


def beltline_z(x):
    """Low, taut widebody JDM shoulder line hugging R=12.5 wheels."""
    if x >= 55.0:
        t = clamp((71.5 - x) / 16.5, 0.0, 1.0)
        return lerp(14.8, 23.8, t ** 0.78)
    base = lerp(23.8, 25.4, smoothstep(55.0, -40.0, x))
    front_brow = 2.6 * math.exp(-((x - 38.0) / 14.5) ** 2)
    rear_brow  = 2.6 * math.exp(-((x + 34.0) / 16.0) ** 2)
    tail_tuck  = -1.8 * smoothstep(-43.0, -51.8, x)
    return base + front_brow + rear_brow + tail_tuck


def body_half_width(x):
    """Widebody hourglass planform Y(x) covering |Y| = 35.75 outer tires cleanly."""
    if x > 54.0:
        t = clamp((x - 54.0) / 17.5, 0.0, 1.0)
        return lerp(39.4, 29.8, t ** 1.55)
    waist = 36.2
    front_flare = 4.6 * math.exp(-((x - 38.0) / 14.5) ** 2)
    rear_flare  = 5.6 * math.exp(-((x + 33.5) / 17.0) ** 2)
    tail_taper  = -5.2 * smoothstep(-40.0, -51.8, x)
    return waist + front_flare + rear_flare + tail_taper


def shoulder_half_width(x):
    return body_half_width(x) - lerp(3.4, 4.4, smoothstep(68.0, -45.0, x))


def lower_body_z(x):
    if x > 56.0:
        return lerp(5.0, 6.2, smoothstep(56.0, 71.5, x))
    if x < -45.0:
        return lerp(5.4, 10.6, smoothstep(-45.0, -51.8, x))
    return 5.0


def hood_surface_z(x, abs_y):
    y_sh = shoulder_half_width(x)
    z_cen = hood_deck_z(x)
    z_blt = beltline_z(x)
    hood_dome = 0.65 * smoothstep(71.5, 42.0, x) * smoothstep(18.0, 32.0, x)
    z0 = z_cen + hood_dome * 0.55
    z1 = lerp(z_cen, z_blt, 0.28) + hood_dome
    z2 = lerp(z_cen, z_blt, 0.72) + hood_dome * 0.35
    z3 = z_blt
    t = clamp(abs_y / max(y_sh, 1.0), 0.0, 1.0)
    if t <= 0.38:
        return lerp(z0, z1, t / 0.38)
    elif t <= 0.76:
        return lerp(z1, z2, (t - 0.38) / 0.38)
    else:
        return lerp(z2, z3, (t - 0.76) / 0.24)


def side_surface_y(x, z):
    y_max = body_half_width(x)
    y_sh = shoulder_half_width(x)
    z_blt = beltline_z(x)
    z_low = lower_body_z(x)
    z_flare = lerp(z_blt, z_low, 0.42)
    y_lip = y_max - 2.3
    if z >= z_flare:
        t = clamp((z - z_flare) / max(z_blt - z_flare, 0.1), 0.0, 1.0)
        return lerp(y_max, y_sh, t)
    else:
        t = clamp((z_flare - z) / max(z_flare - z_low, 0.1), 0.0, 1.0)
        return lerp(y_max, y_lip, t)


def wheel_arch_cutout(x, cx, r_arch, cz):
    dx = x - cx
    if abs(dx) >= r_arch - 0.01:
        return None
    return cz + math.sqrt(max(0.0, r_arch * r_arch - dx * dx))


# ---------------------------------------------------------------------------
# Build the Takumi RX-T v4 Model
# ---------------------------------------------------------------------------

def build_takumi_rxt(obj_path, mtl_path):
    m = MeshBuilder()

    # Authentic Rocket League wheel stance:
    # Front axle X=+38.0, Rear axle X=-34.0, |Y|=30.5, Z=10.5, R=12.5, W=10.5
    FRONT_AXLE_X = 38.0
    REAR_AXLE_X  = -34.0
    WHEEL_Z      = 10.5
    ARCH_R       = 14.35   # Crisp lowered coilover gap (~1.85 uu over R=12.5 tire, >= 14.0 at midpoints!)
    WELL_INNER_Y = 23.8    # Inside 24.5 test band, watertight behind tire inner sidewall (25.25)

    # =========================================================================
    # 1. UNIFIED SCULPTED WIDEBODY SKIN (9-segment circular wheel arches!)
    # =========================================================================
    arch_angles = [0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5, 180.0]

    front_arch_xs = [FRONT_AXLE_X + ARCH_R * math.cos(math.radians(a)) for a in arch_angles]
    rear_arch_xs  = [REAR_AXLE_X  + ARCH_R * math.cos(math.radians(a)) for a in arch_angles]

    stations_x = (
        [71.5, 68.5, 64.5, 60.0, 56.0]
        + front_arch_xs
        + [16.5, 8.5, 0.5, -7.5, -14.5]
        + rear_arch_xs
        + [-51.8]
    )

    xs = []
    for x in sorted(stations_x, reverse=True):
        if not xs or abs(x - xs[-1]) > 0.30:
            xs.append(x)

    rows = []
    in_front_arch = []
    in_rear_arch = []

    for x in xs:
        y_max = body_half_width(x)
        y_sh  = shoulder_half_width(x)
        z_cen = hood_deck_z(x)
        z_blt = beltline_z(x)
        z_low = lower_body_z(x)

        fa_z = wheel_arch_cutout(x, FRONT_AXLE_X, ARCH_R, WHEEL_Z)
        ra_z = wheel_arch_cutout(x, REAR_AXLE_X, ARCH_R, WHEEL_Z)
        is_fa = abs(x - FRONT_AXLE_X) <= ARCH_R + 0.15
        is_ra = abs(x - REAR_AXLE_X) <= ARCH_R + 0.15
        in_front_arch.append(is_fa)
        in_rear_arch.append(is_ra)

        arch_z = None
        if fa_z is not None:
            arch_z = max(z_low, fa_z)
        elif ra_z is not None:
            arch_z = max(z_low, ra_z)

        if arch_z is not None:
            z_blt = max(z_blt, arch_z + 1.85)
            z_flare = max(arch_z + 0.90, lerp(z_blt, arch_z, 0.45))
            z_lip = arch_z
            y_lip = y_max - 0.55
        else:
            z_flare = lerp(z_blt, z_low, 0.42)
            z_lip = z_low
            y_lip = y_max - 1.7

        hood_dome = 0.65 * smoothstep(71.5, 42.0, x) * smoothstep(18.0, 32.0, x)
        z_r1 = lerp(z_cen, z_blt, 0.28) + hood_dome
        z_r2 = lerp(z_cen, z_blt, 0.72) + hood_dome * 0.35

        if arch_z is not None:
            z_r1 = max(z_r1, arch_z + 0.45)
            z_r2 = max(z_r2, arch_z + 0.95)
            z_blt = max(z_blt, arch_z + 1.85)

        if not is_fa and not is_ra and -17.5 < x < 21.5:
            y_lip = y_max - 2.3

        p0 = (x, 0.0,          z_cen + hood_dome * 0.55)
        p1 = (x, y_sh * 0.38,  z_r1)
        p2 = (x, y_sh * 0.76,  z_r2)
        p3 = (x, y_sh,         z_blt)
        p4 = (x, y_max,        z_flare)
        p5 = (x, y_lip,        z_lip)
        p6 = (x, WELL_INNER_Y, z_lip if arch_z is not None else max(4.6, z_low - 0.3))

        rows.append((p0, p1, p2, p3, p4, p5, p6))

    for i in range(len(xs) - 1):
        a = rows[i]
        b = rows[i + 1]
        m.add_quad_sym(a[0], a[1], b[1], b[0], "paint", sg=1, out_hint=(0.0, 0.05, 1.0))
        m.add_quad_sym(a[1], a[2], b[2], b[1], "paint", sg=1, out_hint=(0.0, 0.22, 0.95))
        m.add_quad_sym(a[2], a[3], b[3], b[2], "paint", sg=1, out_hint=(0.0, 0.52, 0.82))
        m.add_quad_sym(a[3], a[4], b[4], b[3], "paint", sg=1, out_hint=(0.0, 0.88, 0.40))
        m.add_quad_sym(a[4], a[5], b[5], b[4], "paint", sg=1, out_hint=(0.0, 0.96, -0.08))

        span_arch = (in_front_arch[i] and in_front_arch[i + 1]) or (in_rear_arch[i] and in_rear_arch[i + 1])
        if span_arch:
            m.add_quad_sym(a[5], a[6], b[6], b[5], "wheelwell", sg=2, out_hint=(0.0, 0.0, -1.0))
        else:
            m.add_quad_sym(a[5], a[6], b[6], b[5], "trim", sg=3, out_hint=(0.0, 0.0, -1.0))

    # Watertight dark wheel-well inner backplates at |Y| = WELL_INNER_Y
    def add_wheel_well_backplate(axle_x):
        center_pt = (axle_x, WELL_INNER_Y, WHEEL_Z - 5.2)
        arc_pts = []
        for deg in arch_angles:
            rad = math.radians(deg)
            ax = clamp(axle_x + ARCH_R * math.cos(rad), -51.2, 70.0)
            az = max(4.6, WHEEL_Z + ARCH_R * math.sin(rad))
            arc_pts.append((ax, WELL_INNER_Y, az))
        for k in range(len(arc_pts) - 1):
            m.add_tri_sym(center_pt, arc_pts[k + 1], arc_pts[k], "wheelwell", sg=4, out_hint=(0.0, 1.0, 0.0))

    add_wheel_well_backplate(FRONT_AXLE_X)
    add_wheel_well_backplate(REAR_AXLE_X)

    # Full flat underbody belly pan (within |Y| <= WELL_INNER_Y = 23.8)
    belly_xs = [70.0, 52.0, 22.0, -18.0, -47.0]
    for i in range(len(belly_xs) - 1):
        x0, x1 = belly_xs[i], belly_xs[i + 1]
        z0 = 4.8 if x0 > 55.0 else (5.0 if x0 < -42.0 else 4.5)
        z1 = 4.8 if x1 > 55.0 else (5.0 if x1 < -42.0 else 4.5)
        m.add_quad(
            (x0,  WELL_INNER_Y, z0),
            (x0, -WELL_INNER_Y, z0),
            (x1, -WELL_INNER_Y, z1),
            (x1,  WELL_INNER_Y, z1),
            "trim", sg=5, out_hint=(0.0, 0.0, -1.0)
        )

    # =========================================================================
    # 2. FRONT BUMPER, INTERCOOLER GRILLE, SPLITTER, CANARDS & XENON HEADLIGHTS
    # =========================================================================
    nose = rows[0]  # X = 71.5
    nose_mid = [
        (72.3, 0.0,        11.2),
        (71.7, nose[1][1], 11.2),
        (70.5, nose[2][1], 11.2),
        (68.8, nose[3][1], 11.2),
        (67.2, nose[4][1], 10.6),
    ]
    nose_bot = [
        (71.4, 0.0,        5.0),
        (70.8, nose[1][1], 5.0),
        (69.6, nose[2][1], 5.0),
        (67.8, nose[3][1], 5.0),
        (66.2, nose[4][1], 5.0),
    ]
    for k in range(4):
        m.add_quad_sym(nose[k], nose_mid[k], nose_mid[k + 1], nose[k + 1], "paint", sg=1, out_hint=(0.95, 0.2, 0.25))
        m.add_quad_sym(nose_mid[k], nose_bot[k], nose_bot[k + 1], nose_mid[k + 1], "paint", sg=6, out_hint=(0.95, 0.25, -0.05))
    m.add_tri_sym(nose[4], nose_bot[4], nose[5], "paint", sg=6, out_hint=(0.75, 0.65, 0.0))
    m.add_quad_sym(nose_bot[0], (70.0, 0.0, 4.8), (70.0, WELL_INNER_Y, 4.8), nose_bot[3],
                   "trim", sg=5, out_hint=(0.0, 0.0, -1.0))

    # Wide hexagonal JDM Intercooler Grille + twin horizontal aero louvers
    gr_t = [(72.7, 0.0, 10.6), (72.0, 14.5, 10.3)]
    gr_b = [(72.1, 0.0,  5.5), (71.4, 17.8,  5.5)]
    m.add_quad_sym(gr_t[0], gr_b[0], gr_b[1], gr_t[1], "wheelwell", sg=10, out_hint=(1.0, 0.0, 0.0))
    m.add_box((72.5, 0.0, 8.8), (0.50, 14.8, 0.40), "trim", sg=11)
    m.add_box((72.3, 0.0, 7.0), (0.50, 16.0, 0.40), "trim", sg=11)

    # Outer Front Cheek Brake Ducts
    ck_in  = [(70.8, 19.2, 10.3), (70.3, 20.4, 5.8)]
    ck_out = [(68.2, 28.4, 10.5), (67.8, 28.8, 6.0)]
    m.add_quad_sym(ck_in[0], ck_in[1], ck_out[1], ck_out[0], "wheelwell", sg=10, out_hint=(0.88, 0.45, 0.0))

    # Carbon Front Chin Splitter (cleanly ahead of front arch X >= 53.5)
    sp_bot = [
        (74.4, 0.0,  3.6),
        (73.6, 19.5, 3.6),
        (70.6, 32.0, 3.8),
        (62.2, 38.2, 4.0),
        (54.2, 39.0, 4.0),
    ]
    sp_top = [(p[0] - 0.35, p[1], p[2] + 1.35) for p in sp_bot]
    sp_in  = [(max(53.5, p[0] - 4.8), max(0.0, p[1] - 4.0), p[2] + 1.35) for p in sp_bot]
    for k in range(len(sp_bot) - 1):
        m.add_quad_sym(sp_top[k], sp_bot[k], sp_bot[k + 1], sp_top[k + 1], "trim", sg=12, out_hint=(0.8, 0.4, 0.0))
        m.add_quad_sym(sp_in[k], sp_top[k], sp_top[k + 1], sp_in[k + 1], "trim", sg=12, out_hint=(0.0, 0.0, 1.0))
        m.add_quad_sym(sp_bot[k], sp_in[k], sp_in[k + 1], sp_bot[k + 1], "trim", sg=12, out_hint=(0.0, 0.0, -1.0))

    # Upturned carbon splitter side winglets / dive planes
    wl_out = [(63.5, 39.2, 4.4), (54.8, 39.8, 4.4), (55.3, 40.6, 9.2), (62.0, 39.8, 8.2)]
    wl_in  = [(p[0], p[1] - 1.0, p[2]) for p in wl_out]
    m.add_quad_sym(wl_out[0], wl_out[1], wl_out[2], wl_out[3], "trim", sg=13, out_hint=(0.0, 1.0, 0.0))
    m.add_quad_sym(wl_in[0],  wl_in[3],  wl_in[2],  wl_in[1],  "trim", sg=13, out_hint=(0.0, -1.0, 0.0))
    m.add_quad_sym(wl_out[3], wl_out[2], wl_in[2],  wl_in[3],  "trim", sg=13, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(wl_out[0], wl_out[3], wl_in[3],  wl_in[0],  "trim", sg=13, out_hint=(1.0, 0.0, 0.0))

    # Swept-Back JDM Xenon Headlights anchored directly onto hood_surface_z
    def hood_pt(x, y, dz=0.0, dx=0.0, dy=0.0):
        return (x + dx, y + dy, hood_surface_z(x, y) + dz)

    hl_bez = [
        (71.4, 15.8, 13.8),
        (68.2, 28.8, 14.0),
        hood_pt(56.0, 32.8, dz=0.80, dy=1.0),
        hood_pt(63.2, 20.2, dz=0.85, dx=0.5),
    ]
    hl_lns = [
        (71.9, 17.0, 14.2),
        (68.8, 27.8, 14.4),
        hood_pt(57.5, 31.8, dz=1.20, dy=1.1),
        hood_pt(64.0, 20.8, dz=1.25, dx=0.6),
    ]
    m.add_quad_sym(hl_bez[0], hl_bez[1], hl_bez[2], hl_bez[3], "wheelwell", sg=14, out_hint=(0.68, 0.35, 0.65))
    m.add_quad_sym(hl_lns[0], hl_lns[1], hl_lns[2], hl_lns[3], "headlight", sg=15, out_hint=(0.68, 0.35, 0.65))

    # Center nose emblem badge
    m.add_quad((72.2, -2.5, 13.6), (72.2, 2.5, 13.6), (71.6, 1.9, 15.6), (71.6, -1.9, 15.6),
               "trim", sg=11, out_hint=(0.9, 0.0, 0.4))

    # Twin Louvered Hood Cooling Vents anchored cleanly above convex hood curvature
    for side_s in (1.0, -1.0):
        vy_in, vy_out = 7.5, 16.5
        vx_f, vx_r = 52.0, 38.0
        p_fi = (vx_f, side_s * vy_in,  hood_surface_z(vx_f, vy_in)  + 0.78)
        p_fo = (vx_f, side_s * vy_out, hood_surface_z(vx_f, vy_out) + 0.78)
        p_ro = (vx_r, side_s * vy_out, hood_surface_z(vx_r, vy_out) + 0.78)
        p_ri = (vx_r, side_s * vy_in,  hood_surface_z(vx_r, vy_in)  + 0.78)
        m.add_quad(p_fi, p_fo, p_ro, p_ri, "wheelwell", sg=16, out_hint=(0.2, 0.0, 1.0))
        for slat_x in (49.4, 45.0, 40.6):
            si0 = (slat_x + 0.9, side_s * (vy_in + 0.4),  hood_surface_z(slat_x + 0.9, vy_in + 0.4)  + 0.92)
            so0 = (slat_x + 0.9, side_s * (vy_out - 0.4), hood_surface_z(slat_x + 0.9, vy_out - 0.4) + 0.92)
            so1 = (slat_x - 1.0, side_s * (vy_out - 0.4), hood_surface_z(slat_x - 1.0, vy_out - 0.4) + 1.18)
            si1 = (slat_x - 1.0, side_s * (vy_in + 0.4),  hood_surface_z(slat_x - 1.0, vy_in + 0.4)  + 1.18)
            m.add_quad(si0, so0, so1, si1, "trim", sg=16, out_hint=(0.3, 0.0, 1.0))

    # =========================================================================
    # 3. CARBON SIDE SKIRTS & CLEAN 3D SIDE AERO SCOOPS
    # =========================================================================
    # Side skirts span strictly between front arch (23.6) and rear arch (-19.6)
    sk_xs = [22.2, 12.0, 2.0, -8.0, -18.2]
    sk_out_bot = [(x, body_half_width(x) + 0.5, 3.8) for x in sk_xs]
    sk_out_top = [(x, body_half_width(x) - 0.3, 6.5) for x in sk_xs]
    sk_in_bot  = [(x, body_half_width(x) - 4.0, 3.8) for x in sk_xs]
    for k in range(len(sk_xs) - 1):
        m.add_quad_sym(sk_out_top[k], sk_out_bot[k], sk_out_bot[k + 1], sk_out_top[k + 1],
                       "trim", sg=17, out_hint=(0.0, 1.0, 0.0))
        m.add_quad_sym(sk_out_top[k], sk_out_top[k + 1],
                       (sk_xs[k + 1], body_half_width(sk_xs[k + 1]) - 3.4, 6.7),
                       (sk_xs[k],     body_half_width(sk_xs[k]) - 3.4,     6.7),
                       "trim", sg=17, out_hint=(0.0, 0.0, 1.0))
        m.add_quad_sym(sk_out_bot[k], sk_in_bot[k], sk_in_bot[k + 1], sk_out_bot[k + 1],
                       "trim", sg=17, out_hint=(0.0, 0.0, -1.0))

    # Clean 3D Side Brake-Cooling Scoop ahead of rear widebody haunch
    def door_pt(x, z, dy=0.0):
        return (x, side_surface_y(x, z) + dy, z)

    sc_p0 = door_pt(-3.5,  18.5, dy=0.55)
    sc_p1 = door_pt(-2.0,  10.2, dy=0.55)
    sc_p2 = door_pt(-14.5, 10.6, dy=0.85)
    sc_p3 = door_pt(-15.5, 19.6, dy=0.85)
    m.add_quad_sym(sc_p0, sc_p1, sc_p2, sc_p3, "wheelwell", sg=18, out_hint=(0.15, 1.0, 0.0))
    bl_f_t = door_pt(-2.8,  15.1, dy=0.85)
    bl_f_b = door_pt(-2.6,  13.6, dy=0.85)
    bl_r_b = door_pt(-15.0, 14.3, dy=1.25)
    bl_r_t = door_pt(-15.1, 15.8, dy=1.25)
    m.add_quad_sym(bl_f_t, bl_f_b, bl_r_b, bl_r_t, "paint", sg=19, out_hint=(0.15, 1.0, 0.0))
    m.add_quad_sym(sc_p3, sc_p2,
                   door_pt(-14.5, 10.6, dy=-0.1), door_pt(-15.5, 19.6, dy=-0.1),
                   "trim", sg=18, out_hint=(-1.0, 0.2, 0.0))

    # =========================================================================
    # 4. SLEEK FASTBACK COUPE GREENHOUSE (ROOF PEAK Z=37.8 MATCHING RL HITBOX!)
    # =========================================================================
    cowl_s   = (20.0, 29.8, 24.0)
    deck_s   = (-39.0, 27.6, 26.8)
    deck_m   = (-41.0, 15.0, 25.8)
    deck_c   = (-41.5,  0.0, 25.4)

    rf_c     = ( 4.5,  0.0, 37.0)
    rf_m     = ( 4.0, 12.2, 36.4)
    rf_s     = ( 3.0, 20.6, 35.1)

    rm_c     = (-7.0,  0.0, 37.8)
    rm_m     = (-7.0, 12.4, 37.1)
    rm_s     = (-7.0, 21.0, 35.7)

    rr_c     = (-19.0,  0.0, 36.8)
    rr_m     = (-19.0, 12.0, 36.2)
    rr_s     = (-18.5, 20.4, 34.8)

    m.add_quad_sym(rf_c, rf_m, rm_m, rm_c, "paint", sg=20, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rf_m, rf_s, rm_s, rm_m, "paint", sg=20, out_hint=(0.0, 0.2, 1.0))
    m.add_quad_sym(rm_c, rm_m, rr_m, rr_c, "paint", sg=20, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(rm_m, rm_s, rr_s, rr_m, "paint", sg=20, out_hint=(0.0, 0.2, 1.0))

    ap_bot_in = (21.6, 25.8, 24.0)
    ap_top_in = ( 3.8, 17.8, 35.5)
    m.add_quad_sym(cowl_s, ap_bot_in, ap_top_in, rf_s, "paint", sg=21, out_hint=(0.6, 0.7, 0.5))

    ws_c_bot = (24.5,  0.0, 24.0)
    ws_m_bot = (23.0, 13.8, 24.0)
    ws_c_top = ( 4.7,  0.0, 36.8)
    ws_m_top = ( 4.2, 11.4, 36.3)
    m.add_quad_sym(ws_c_bot, ws_m_bot, ws_m_top, ws_c_top, "glass", sg=22, out_hint=(0.65, 0.1, 0.75))
    m.add_quad_sym(ws_m_bot, ap_bot_in, ap_top_in, ws_m_top, "glass", sg=22, out_hint=(0.60, 0.35, 0.72))

    rail_f = ( 2.2, 21.8, 33.9)
    rail_m = (-7.0, 22.2, 34.4)
    rail_r = (-18.8, 21.8, 33.5)
    m.add_quad_sym(rf_s, rail_f, rail_m, rm_s, "paint", sg=21, out_hint=(0.0, 0.85, 0.55))
    m.add_quad_sym(rm_s, rail_m, rail_r, rr_s, "paint", sg=21, out_hint=(0.0, 0.85, 0.55))

    b_top_f = (-5.5, 22.4, 34.2)
    b_top_r = (-8.5, 22.4, 34.1)
    b_bot_f = (-2.0, 31.2, 24.5)
    b_bot_r = (-5.5, 31.2, 24.6)
    m.add_quad_sym(cowl_s, b_bot_f, b_top_f, rail_f, "glass", sg=23, out_hint=(0.05, 0.88, 0.45))
    m.add_quad_sym(b_bot_f, b_bot_r, b_top_r, b_top_f, "trim", sg=24, out_hint=(0.0, 0.88, 0.45))

    c_win_bot = (-20.5, 30.6, 25.4)
    m.add_quad_sym(b_bot_r, c_win_bot, rail_r, b_top_r, "glass", sg=23, out_hint=(-0.05, 0.88, 0.45))

    cp_rear_in = (-38.2, 19.6, 26.8)
    cp_top_in  = (-19.0, 16.4, 35.6)
    m.add_quad_sym(c_win_bot, deck_s, cp_rear_in, rail_r, "paint", sg=20, out_hint=(-0.35, 0.85, 0.45))
    m.add_quad_sym(rail_r, cp_rear_in, cp_top_in, rr_s,   "paint", sg=20, out_hint=(-0.55, 0.45, 0.70))

    rw_c_top = (-19.1,  0.0, 36.6)
    rw_m_top = (-19.0, 10.6, 36.1)
    rw_c_bot = (-39.8,  0.0, 25.6)
    rw_m_bot = (-39.0, 11.6, 25.9)
    m.add_quad_sym(rw_c_top, rw_m_top, rw_m_bot, rw_c_bot, "glass", sg=25, out_hint=(-0.55, 0.0, 0.82))
    m.add_quad_sym(rw_m_top, cp_top_in, cp_rear_in, rw_m_bot, "glass", sg=25, out_hint=(-0.55, 0.25, 0.80))

    m.add_quad_sym(rw_c_bot, rw_m_bot, deck_m, deck_c, "paint", sg=20, out_hint=(-0.2, 0.0, 1.0))
    m.add_quad_sym(rw_m_bot, cp_rear_in, deck_s, deck_m, "paint", sg=20, out_hint=(-0.2, 0.2, 1.0))

    # =========================================================================
    # 5. AERODYNAMIC SIDE MIRRORS
    # =========================================================================
    m.add_quad_sym((16.5, 31.6, 24.8), (13.2, 32.0, 24.8), (13.4, 35.8, 26.4), (16.0, 35.5, 26.4),
                   "trim", sg=28, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym((16.5, 31.6, 24.0), (16.0, 35.5, 25.6), (13.4, 35.8, 25.6), (13.2, 32.0, 24.0),
                   "trim", sg=28, out_hint=(0.0, 0.0, -1.0))
    mir_bot = [(12.2, 34.8, 25.6), (17.2, 35.2, 25.8), (16.6, 40.2, 26.2), (12.0, 40.0, 26.0)]
    mir_top = [(12.5, 35.0, 28.0), (16.8, 35.4, 27.8), (16.2, 39.8, 28.2), (12.3, 39.6, 28.2)]
    m.add_tapered_prism(mir_bot, mir_top, "paint", "paint", "paint", sg=29)
    mir_bot_r = [(p[0], -p[1], p[2]) for p in (mir_bot[0], mir_bot[3], mir_bot[2], mir_bot[1])]
    mir_top_r = [(p[0], -p[1], p[2]) for p in (mir_top[0], mir_top[3], mir_top[2], mir_top[1])]
    m.add_tapered_prism(mir_bot_r, mir_top_r, "paint", "paint", "paint", sg=29)

    # =========================================================================
    # 6. REAR FASCIA, GLOWING RX-T LED TAILLIGHT BAR, DIFFUSER & TWIN EXHAUSTS
    # =========================================================================
    tail = rows[-1]  # X = -51.8 (authentic coupe rear overhang behind X=-34.0 axle!)
    tl_top_z = 22.8
    tl_bot_z = 17.8
    rear_low_z = 10.8

    t_bay_top = [(-52.2, 0.0, tl_top_z), (-52.2, tail[1][1], tl_top_z), (-52.2, tail[2][1], tl_top_z), (-52.2, tail[3][1], tl_top_z - 0.2)]
    t_bay_bot = [(-52.2, 0.0, tl_bot_z), (-52.2, tail[1][1], tl_bot_z), (-52.2, tail[2][1], tl_bot_z), (-52.2, tail[3][1], tl_bot_z + 0.2)]
    t_bum_bot = [(-52.2, 0.0, rear_low_z), (-52.2, tail[1][1], rear_low_z), (-52.2, tail[2][1], rear_low_z), (-52.4, tail[4][1] - 1.2, rear_low_z)]

    for k in range(3):
        m.add_quad_sym(tail[k], tail[k + 1], t_bay_top[k + 1], t_bay_top[k], "paint", sg=30, out_hint=(-1.0, 0.1, 0.1))
    for k in range(3):
        m.add_quad_sym(t_bay_top[k], t_bay_top[k + 1], t_bay_bot[k + 1], t_bay_bot[k], "wheelwell", sg=31, out_hint=(-1.0, 0.15, 0.0))
    for k in range(3):
        m.add_quad_sym(t_bay_bot[k], t_bay_bot[k + 1], t_bum_bot[k + 1], t_bum_bot[k], "paint", sg=30, out_hint=(-1.0, 0.15, -0.1))
    m.add_quad_sym(tail[3], tail[4], t_bum_bot[3], t_bay_top[3], "paint", sg=30, out_hint=(-0.8, 0.6, 0.0))
    m.add_tri_sym(tail[4], tail[5], t_bum_bot[3], "paint", sg=30, out_hint=(-0.7, 0.7, 0.0))

    # Vivid Full-Width RX-T Crimson LED Taillight Bar (proud 0.45 uu across full rear!)
    led_c_t = (-52.65,  0.0, 21.3)
    led_c_b = (-52.65,  0.0, 19.3)
    led_m_t = (-52.65, 17.0, 21.3)
    led_m_b = (-52.65, 17.0, 19.3)
    led_o_t = (-52.60, 29.8, 22.0)
    led_o_b = (-52.60, 29.8, 18.7)
    m.add_quad_sym(led_c_t, led_m_t, led_m_b, led_c_b, "taillight", sg=32, out_hint=(-1.0, 0.0, 0.0))
    m.add_quad_sym(led_m_t, led_o_t, led_o_b, led_m_b, "taillight", sg=32, out_hint=(-1.0, 0.05, 0.0))
    m.add_quad_sym(led_c_t, (-52.2, 0.0, 21.3), (-52.2, 17.0, 21.3), led_m_t, "taillight", sg=32, out_hint=(0.0, 0.0, 1.0))
    m.add_quad_sym(led_c_b, led_m_b, (-52.2, 17.0, 19.3), (-52.2, 0.0, 19.3), "taillight", sg=32, out_hint=(0.0, 0.0, -1.0))

    # Carbon Rear Diffuser + F1-style center brake light + 4 vertical aero strakes
    dif_top = [(-51.8, 0.0, 11.0), (-51.8, WELL_INNER_Y, 11.0)]
    dif_bot = [(-50.0, 0.0,  4.8), (-50.0, WELL_INNER_Y,  4.8)]
    m.add_quad_sym(dif_top[0], dif_top[1], dif_bot[1], dif_bot[0], "trim", sg=33, out_hint=(-0.9, 0.0, -0.4))
    m.add_quad_sym(dif_bot[0], dif_bot[1], (-47.0, WELL_INNER_Y, 5.0), (-47.0, 0.0, 5.0),
                   "trim", sg=33, out_hint=(0.0, 0.0, -1.0))

    m.add_quad((-52.0, -1.9, 8.8), (-52.0, 1.9, 8.8), (-51.6, 1.9, 6.4), (-51.6, -1.9, 6.4),
               "taillight", sg=32, out_hint=(-1.0, 0.0, 0.0))

    for fy in (4.6, 10.8, -4.6, -10.8):
        fb = [(-52.6, fy - 0.55, 5.0), (-47.8, fy - 0.55, 4.6), (-47.8, fy + 0.55, 4.6), (-52.6, fy + 0.55, 5.0)]
        ft = [(-52.0, fy - 0.45, 10.6), (-48.6, fy - 0.45, 10.6), (-48.6, fy + 0.45, 10.6), (-52.0, fy + 0.45, 10.6)]
        m.add_tapered_prism(fb, ft, "trim", "trim", "trim", sg=34)

    # Twin Big-Bore 12-Sided Titanium/Chrome Exhaust Tips
    for ey in (17.5, -17.5):
        m.add_cylinder_x(x0=-53.4, x1=-49.0, cy=ey, cz=8.0, r0=2.95, r1=2.80,
                         segs=12, mat="nozzle", sg=35, cap_x0=True, cap_x1=False,
                         mat_cap="exhaust_inner", tilt_z=-0.4)
        m.add_cylinder_x(x0=-53.5, x1=-51.4, cy=ey, cz=8.0, r0=2.20, r1=2.20,
                         segs=12, mat="exhaust_inner", sg=36, cap_x0=True, cap_x1=False,
                         mat_cap="exhaust_inner", tilt_z=-0.2)

    # =========================================================================
    # 7. ICONIC TAKUMI RX-T HIGH GT REAR WING (aligned with Z=37.8 coupe roof!)
    # =========================================================================
    for sy in (17.5, -17.5):
        sb = [(-48.5, sy - 1.0, 23.6), (-40.5, sy - 1.0, 24.4), (-40.5, sy + 1.0, 24.4), (-48.5, sy + 1.0, 23.6)]
        st = [(-51.2, sy - 0.85, 35.0), (-43.8, sy - 0.85, 34.2), (-43.8, sy + 0.85, 34.2), (-51.2, sy + 0.85, 35.0)]
        m.add_tapered_prism(sb, st, "trim", "trim", "trim", sg=40, include_bot=False)

    wing_ys = [0.0, 10.0, 20.0, 30.0, 38.8]
    wing_rings = []
    for wy in wing_ys:
        t = wy / 38.8
        sweep_x = -1.8 * (t ** 1.6)
        dihedral_z = 0.7 * (t ** 1.8)
        chord_scale = lerp(1.0, 0.88, t ** 1.4)
        cx = -46.2 + sweep_x
        cz = 35.2 + dihedral_z
        le = (cx + 6.4 * chord_scale, wy, cz - 0.50)
        uc = (cx + 1.1 * chord_scale, wy, cz + 1.15)
        te = (cx - 6.2 * chord_scale, wy, cz + 1.65)
        lb = (cx + 0.4 * chord_scale, wy, cz - 0.65)
        wing_rings.append((le, uc, te, lb))

    for k in range(len(wing_rings) - 1):
        r0, r1 = wing_rings[k], wing_rings[k + 1]
        m.add_quad_sym(r0[0], r1[0], r1[1], r0[1], "wing", sg=41, out_hint=(0.15, 0.0, 1.0))
        m.add_quad_sym(r0[1], r1[1], r1[2], r0[2], "wing", sg=41, out_hint=(-0.05, 0.0, 1.0))
        m.add_quad_sym(r0[0], r0[3], r1[3], r1[0], "wing", sg=41, out_hint=(0.15, 0.0, -1.0))
        m.add_quad_sym(r0[3], r0[2], r1[2], r1[3], "wing", sg=41, out_hint=(-0.1, 0.0, -1.0))

    ep_out = [
        (-40.5, 40.0, 33.4),
        (-53.8, 40.0, 34.8),
        (-54.0, 40.0, 38.8),
        (-43.8, 40.0, 37.8),
    ]
    ep_in = [(p[0], p[1] - 1.2, p[2]) for p in ep_out]
    m.add_quad_sym(ep_out[0], ep_out[3], ep_out[2], ep_out[1], "wing", sg=42, out_hint=(0.0, 1.0, 0.0))
    m.add_quad_sym(ep_in[0],  ep_in[1],  ep_in[2],  ep_in[3],  "trim", sg=43, out_hint=(0.0, -1.0, 0.0))
    for k in range(4):
        kn = (k + 1) % 4
        m.add_quad_sym(ep_out[k], ep_out[kn], ep_in[kn], ep_in[k], "trim", sg=43)

    violations, min_d = m.verify_wheel_clearance(axles=(FRONT_AXLE_X, REAR_AXLE_X),
                                                 wz=WHEEL_Z, y_band=(24.5, 36.5), min_r=13.6)
    print(f"[build_takumi_rxt] Wheel clearance check: violations={violations}, min_dist={min_d:.3f} uu")
    tris, verts = m.export_obj(obj_path, mtl_path, crease_deg=38.0)
    print(f"[build_takumi_rxt] Exported {obj_path}: {tris} triangles, {verts} unique positions")
    return tris, verts


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_obj = os.path.join(root, "assets", "models", "takumi_rxt.obj")
    out_mtl = os.path.join(root, "assets", "models", "takumi_rxt.mtl")
    build_takumi_rxt(out_obj, out_mtl)
