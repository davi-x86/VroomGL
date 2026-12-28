#!/usr/bin/env python3
"""
Shared low-poly 3D automotive sculpting primitives for Rocket League car models.
Exports Blender-compatible Wavefront .obj + .mtl with:
  - Vertex welding + symmetric L/R mirroring
  - Crease-angle auto-smooth normals (38 deg) with guaranteed outward winding
  - Clean 4-quadrant decal UV atlas matching DecalManager (standard OBJ bottom-up vt)
  - Wheel-arch clearance verification for authentic R=12.5 uu wheels
"""

import math
import os
from collections import defaultdict

# Authentic Rocket League wheel stance (matches renderer.cpp & takumi_preview.cpp)
FRONT_AXLE_X = 38.0
REAR_AXLE_X  = -34.0
WHEEL_Y      = 30.5
WHEEL_Z      = 10.5
WHEEL_RADIUS = 12.5
WHEEL_WIDTH  = 10.5
ARCH_R       = 14.35
WELL_INNER_Y = 23.8

MATERIALS = {
    "paint":         (1.00, 1.00, 1.00),
    "wing":          (1.00, 1.00, 1.00),
    "trim":          (0.11, 0.12, 0.15),
    "wheelwell":     (0.05, 0.06, 0.08),
    "glass":         (0.07, 0.11, 0.17),
    "headlight":     (0.88, 0.96, 1.00),
    "taillight":     (0.98, 0.14, 0.18),
    "nozzle":        (0.58, 0.63, 0.70),
    "chrome":        (0.62, 0.66, 0.72),
    "exhaust_inner": (0.04, 0.04, 0.05),
}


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


def wheel_arch_cutout(x, cx, r_arch=ARCH_R, cz=WHEEL_Z):
    dx = x - cx
    if abs(dx) >= r_arch - 0.01:
        return None
    return cz + math.sqrt(max(0.0, r_arch * r_arch - dx * dx))


class MeshBuilder:
    def __init__(self, name="Car"):
        self.name = name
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

    def add_tapered_prism_sym(self, bot, top, mat_side="trim", mat_top="trim", mat_bot="trim", sg=99,
                              include_bot=True, include_top=True):
        self.add_tapered_prism(bot, top, mat_side, mat_top, mat_bot, sg, include_bot, include_top)
        bot_r = [(p[0], -p[1], p[2]) for p in (bot[0], bot[3], bot[2], bot[1])]
        top_r = [(p[0], -p[1], p[2]) for p in (top[0], top[3], top[2], top[1])]
        self.add_tapered_prism(bot_r, top_r, mat_side, mat_top, mat_bot, sg, include_bot, include_top)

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

    def add_tube(self, p0, p1, r0, r1, segs=8, mat="trim", sg=60):
        """Adds an oriented cylindrical strut/arm between arbitrary 3D points p0 and p1."""
        axis = vnorm(vsub(p1, p0))
        ref = (0.0, 0.0, 1.0) if abs(axis[2]) < 0.9 else (1.0, 0.0, 0.0)
        u = vnorm(vcross(axis, ref))
        v = vnorm(vcross(axis, u))
        ring0, ring1 = [], []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            ca, sa = math.cos(a), math.sin(a)
            d = (u[0] * ca + v[0] * sa, u[1] * ca + v[1] * sa, u[2] * ca + v[2] * sa)
            ring0.append((p0[0] + d[0] * r0, p0[1] + d[1] * r0, p0[2] + d[2] * r0))
            ring1.append((p1[0] + d[0] * r1, p1[1] + d[1] * r1, p1[2] + d[2] * r1))
        for i in range(segs):
            inext = (i + 1) % segs
            mid = (
                0.25 * (ring0[i][0] + ring0[inext][0] + ring1[i][0] + ring1[inext][0]) - 0.5 * (p0[0] + p1[0]),
                0.25 * (ring0[i][1] + ring0[inext][1] + ring1[i][1] + ring1[inext][1]) - 0.5 * (p0[1] + p1[1]),
                0.25 * (ring0[i][2] + ring0[inext][2] + ring1[i][2] + ring1[inext][2]) - 0.5 * (p0[2] + p1[2]),
            )
            self.add_quad(ring0[i], ring1[i], ring1[inext], ring0[inext], mat, sg, mid)

    def add_tube_sym(self, p0, p1, r0, r1, segs=8, mat="trim", sg=60):
        self.add_tube(p0, p1, r0, r1, segs, mat, sg)
        self.add_tube((p0[0], -p0[1], p0[2]), (p1[0], -p1[1], p1[2]), r0, r1, segs, mat, sg)

    def add_wheel_well_backplate(self, axle_x, well_inner_y=WELL_INNER_Y, arch_r=ARCH_R,
                                 wheel_z=WHEEL_Z, x_min=-53.0, x_max=72.0):
        angles = [0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5, 180.0]
        center_pt = (axle_x, well_inner_y, wheel_z - 5.2)
        arc_pts = []
        for deg in angles:
            rad = math.radians(deg)
            ax = clamp(axle_x + arch_r * math.cos(rad), x_min, x_max)
            az = max(4.4, wheel_z + arch_r * math.sin(rad))
            arc_pts.append((ax, well_inner_y, az))
        for k in range(len(arc_pts) - 1):
            self.add_tri_sym(center_pt, arc_pts[k + 1], arc_pts[k], "wheelwell", sg=4, out_hint=(0.0, 1.0, 0.0))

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

    def verify_wheel_clearance(self, axles=(FRONT_AXLE_X, REAR_AXLE_X), wz=WHEEL_Z,
                               y_band=(24.5, 36.5), min_r=13.5, ignore_mats=()):
        violations = 0
        min_found = 999.0
        for ti, (i0, i1, i2, mat, sg) in enumerate(self.tris):
            if mat in ignore_mats:
                continue
            pts = (self.verts[i0], self.verts[i1], self.verts[i2])
            for p in pts:
                if y_band[0] <= abs(p[1]) <= y_band[1]:
                    for cx in axles:
                        d = math.hypot(p[0] - cx, p[2] - wz)
                        min_found = min(min_found, d)
                        if d < min_r:
                            violations += 1
                            if violations <= 5:
                                print(f"  [clearance-v] {self.name} mat={mat} p={p} cx={cx} d={d:.3f}")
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
                                        print(f"  [clearance-e] {self.name} mat={mat} q={q} cx={cx} d={d:.3f}")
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
            fm.write(f"# Rocket League Clone - {self.name} Material Library\n")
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
            fo.write(f"# Rocket League Clone - {self.name} Low-Poly 3D Car Model\n")
            fo.write(f"# Triangles: {len(self.tris)} | Unique Positions: {len(self.verts)}\n")
            fo.write(f"mtllib {mtl_basename}\n")
            fo.write(f"o {self.name}\n\n")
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
                fo.write(f"g {self.name.lower()}_{mname}\n")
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
