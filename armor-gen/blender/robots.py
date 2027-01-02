"""Ground robots for render_armor.py, built from plain shapes: no downloaded models or textures.

Robot frame: origin on the ground under the chassis centre, +x chassis forward, +y left, +z up, metres and radians.
Every design returns four mounts, one per side. A mount's +x is the panel's outward normal. All random choices come
from the rng given to `build`, so a scene depends only on its seed and index.

Limits kept here (ARC Building Specifications 2027 V1.0): four panels at right angles, tilted about 15 degrees up (S106),
lower edges at most 0.10 m apart (S110) and at most 0.40 m high (S111), bumpers past every panel (S112-S113), only the
support frame touches a panel (S114), nothing of the robot in front of a panel within 105 degrees of its lower, 120 of
its upper and 145 of its side edges (S115), and 0.60 m wide, 0.80 m with long
arms out, 0.80 m high at most.
"""
import math
import random

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

PANEL_W, PANEL_H, PANEL_BACK = 0.141, 0.130, 0.020  # the module's outer size and its depth behind the front surface
SIDES = ('front', 'left', 'back', 'right')
TAU = 2 * math.pi


def at(x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0):
    return Matrix.Translation((x, y, z)) @ Matrix.Rotation(rz, 4, 'Z') @ Matrix.Rotation(ry, 4, 'Y') @ Matrix.Rotation(rx, 4, 'X')


XZ = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # a polygon drawn in x and z, thickness along -y
YZ = Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # a polygon drawn in y and z, thickness along +x
ALONG = {'x': Matrix.Rotation(math.pi / 2, 4, 'Y'), 'y': Matrix.Rotation(-math.pi / 2, 4, 'X'), 'z': Matrix.Identity(4)}


# --- Materials: one fixed pool, the same in every process -------------------
def worn(name, colour, rough, metal=0.0, wear=0.25, scale=14.0, spec=0.5, coat=0.0):
    """A surface with blotches, scuffs and uneven gloss in object space."""
    m = bpy.data.materials.new(f'bot-{name}')
    m.use_nodes = m.use_fake_user = True
    nd, lk = m.node_tree.nodes, m.node_tree.links
    bs = nd.get('Principled BSDF')
    bs.inputs['Metallic'].default_value, bs.inputs['Specular IOR Level'].default_value, bs.inputs['Coat Weight'].default_value = metal, spec, coat
    where = nd.new('ShaderNodeTexCoord')
    noise = nd.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value, noise.inputs['Detail'].default_value, noise.inputs['Roughness'].default_value = scale, 6, 0.7
    lk.new(where.outputs['Object'], noise.inputs['Vector'])
    ramp = nd.new('ShaderNodeValToRGB')
    e = ramp.color_ramp.elements
    light = tuple(min(0.9, c + (0.5 - 0.35 * c) * wear * 0.6) for c in colour)
    e[0].position, e[0].color = 0.28, (*(c * (1 - wear * 0.6) for c in colour), 1)
    e[1].position, e[1].color = 0.76, (*light, 1)
    for pos in (0.42, 0.64):
        e.new(pos).color = (*colour, 1)
    lk.new(noise.outputs['Fac'], ramp.inputs['Fac'])
    lk.new(ramp.outputs['Color'], bs.inputs['Base Color'])
    gloss = nd.new('ShaderNodeMapRange')
    gloss.inputs['To Min'].default_value, gloss.inputs['To Max'].default_value = max(0.05, rough - 0.15), min(1.0, rough + 0.2)
    lk.new(noise.outputs['Fac'], gloss.inputs['Value'])
    lk.new(gloss.outputs['Result'], bs.inputs['Roughness'])
    return m


def weave(name, a, b, scale):
    m = worn(name, a, 0.35, coat=0.4)
    nd, lk = m.node_tree.nodes, m.node_tree.links
    chk = nd.new('ShaderNodeTexChecker')
    chk.inputs['Scale'].default_value, chk.inputs['Color1'].default_value, chk.inputs['Color2'].default_value = scale, (*a, 1), (*b, 1)
    lk.new(next(n for n in nd if n.type == 'TEX_COORD').outputs['Object'], chk.inputs['Vector'])
    lk.new(chk.outputs['Color'], nd.get('Principled BSDF').inputs['Base Color'])
    return m


POOL = {}


def materials():
    if POOL:
        return POOL
    POOL.update(
        plate=[weave('carbon', (0.012, 0.012, 0.013), (0.035, 0.035, 0.037), 260), worn('black-fr4', (0.018, 0.018, 0.02), 0.4),
               worn('alu-plate', (0.52, 0.53, 0.55), 0.38, 0.75), worn('green-fr4', (0.16, 0.30, 0.16), 0.45, wear=0.15), worn('grey-plate', (0.20, 0.21, 0.22), 0.5)],
        shell=[worn('pla-black', (0.022, 0.022, 0.024), 0.55), worn('pla-white', (0.70, 0.70, 0.68), 0.5, wear=0.12), worn('pla-grey', (0.30, 0.31, 0.33), 0.55),
               worn('pla-dark', (0.07, 0.075, 0.085), 0.5), worn('pla-sand', (0.44, 0.38, 0.28), 0.6), worn('pla-olive', (0.13, 0.15, 0.08), 0.6)],
        bright=[worn('orange', (0.75, 0.24, 0.02), 0.5), worn('yellow', (0.75, 0.52, 0.03), 0.5), worn('green', (0.06, 0.38, 0.12), 0.5), worn('purple', (0.17, 0.05, 0.28), 0.5)],
        metal=[worn('rail-silver', (0.62, 0.63, 0.65), 0.32, 0.85, 0.15, 30), worn('rail-black', (0.025, 0.025, 0.028), 0.35, 0.5, 0.3, 30), worn('steel', (0.38, 0.38, 0.39), 0.3, 0.9, 0.3, 30)],
        rubber=[worn('rubber', (0.018, 0.018, 0.018), 0.85, wear=0.35), worn('grey-rubber', (0.10, 0.10, 0.105), 0.8)],
        foam=[worn('foam-black', (0.02, 0.02, 0.022), 0.95), worn('foam-grey', (0.16, 0.16, 0.17), 0.95), worn('foam-white', (0.66, 0.66, 0.63), 0.9), worn('foam-yellow', (0.68, 0.50, 0.05), 0.85)],
        dark=[worn('dark', (0.010, 0.010, 0.011), 0.6)],
        glass=[worn('glass', (0.004, 0.004, 0.006), 0.08, wear=0.05, spec=0.8, coat=0.8)],
        battery=[worn('battery-black', (0.03, 0.03, 0.033), 0.45), worn('battery-grey', (0.26, 0.27, 0.28), 0.5), worn('battery-yellow', (0.62, 0.45, 0.04), 0.5)],
        wire=[worn('w-black', (0.014, 0.014, 0.015), 0.5), worn('w-black2', (0.03, 0.03, 0.03), 0.6), worn('w-red', (0.45, 0.02, 0.015), 0.45), worn('w-yellow', (0.68, 0.50, 0.03), 0.45),
              worn('w-white', (0.62, 0.62, 0.6), 0.5), worn('w-blue', (0.03, 0.10, 0.42), 0.45)],
        paper=[worn('paper', (0.76, 0.76, 0.73), 0.6, wear=0.08), worn('tape-silver', (0.5, 0.5, 0.5), 0.35, 0.4)],
        team=[[worn(f'team-blue-{i}', c, 0.45) for i, c in enumerate(((0.015, 0.06, 0.34), (0.03, 0.13, 0.50), (0.01, 0.025, 0.13)))],
              [worn(f'team-red-{i}', c, 0.45) for i, c in enumerate(((0.36, 0.02, 0.015), (0.52, 0.045, 0.03), (0.15, 0.012, 0.012)))]])
    return POOL


# --- Geometry ---------------------------------------------------------------
class Part:
    """One mesh object that collects shapes; `here` places the next ones."""

    def __init__(self, name, parent, where=None):
        self.name, self.parent, self.where, self.roll = name, parent, where or Matrix.Identity(4), None
        self.v, self.f, self.mi, self.smooth, self.mats, self.here = [], [], [], [], [], Matrix.Identity(4)

    def raw(self, verts, faces, mat, m=None, smooth=()):
        m = self.here @ m if m else self.here
        if mat not in self.mats:
            self.mats.append(mat)
        base, k = len(self.v), self.mats.index(mat)
        self.v += [m @ Vector(p) for p in verts]
        self.f += [tuple(base + i for i in f) for f in faces]
        self.mi += [k] * len(faces)
        self.smooth += [i in smooth for i in range(len(faces))] if smooth != 'all' else [True] * len(faces)

    def loft(self, rings, mat, m=None, smooth=False, caps=True):
        """Skin between rings of equally many points, each counter-clockwise seen from above."""
        n = len(rings[0])
        faces = [(r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i) for r in range(len(rings) - 1) for i in range(n)]
        sides = len(faces)
        if caps:
            faces += [tuple(reversed(range(n))), tuple((len(rings) - 1) * n + i for i in range(n))]
        self.raw([p for ring in rings for p in ring], faces, mat, m, range(sides) if smooth else ())

    def prism(self, poly, h, mat, m=None, bevel=0.0):
        """Polygon in x and y (counter-clockwise, star-shaped about its mean if bevelled), from z 0 to h."""
        if bevel:
            cx, cy = sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)
            small = [(x - (x - cx) * bevel / max(0.02, math.hypot(x - cx, y - cy)), y - (y - cy) * bevel / max(0.02, math.hypot(x - cx, y - cy))) for x, y in poly]
            rings = [(small, 0), (poly, bevel), (poly, h - bevel), (small, h)]
        else:
            rings = [(poly, 0), (poly, h)]
        self.loft([[(x, y, z) for x, y in p] for p, z in rings], mat, m)

    def box(self, c, size, mat, m=None, bevel=None):
        x, y, z = (q / 2 for q in size)
        b = min(0.004, 0.18 * min(size)) if bevel is None else bevel
        ring = [(x - b, -y), (x, -y + b), (x, y - b), (x - b, y), (-x + b, y), (-x, y - b), (-x, -y + b), (-x + b, -y)]
        inner = [(max(-x + b, min(x - b, u)), max(-y + b, min(y - b, w))) for u, w in ring]
        self.loft([[(u, w, zz) for u, w in r] for r, zz in ((inner, -z), (ring, -z + b), (ring, z - b), (inner, z))], mat, (m or Matrix.Identity(4)) @ Matrix.Translation(c))

    def cyl(self, c, r, h, mat, axis='z', n=20, r2=None, bevel=True, m=None):
        """Centred cylinder or cone frustum (r at the axis' start)."""
        r2 = r if r2 is None else r2
        b = min(0.003, 0.15 * min(r, r2, h)) if bevel else 0.0
        rings = [(r - b, -h / 2), (r, -h / 2 + b), (r2, h / 2 - b), (r2 - b, h / 2)] if b else [(r, -h / 2), (r2, h / 2)]
        self.loft([[(q * math.cos(TAU * i / n), q * math.sin(TAU * i / n), z) for i in range(n)] for q, z in rings], mat,
                  (m or Matrix.Identity(4)) @ Matrix.Translation(c) @ ALONG[axis], smooth=True)

    def ring(self, c, r, hole, h, mat, axis='z', n=28, m=None):
        """A flat ring or a tube with an open bore."""
        pts = [[(q * math.cos(TAU * i / n), q * math.sin(TAU * i / n), z) for i in range(n)] for q, z in ((hole, -h / 2), (r, -h / 2), (r, h / 2), (hole, h / 2), (hole, -h / 2))]
        self.loft(pts, mat, (m or Matrix.Identity(4)) @ Matrix.Translation(c) @ ALONG[axis], smooth=True, caps=False)

    def dome(self, c, r, mat, n=16):
        self.loft([[(r * math.cos(t) * math.cos(TAU * i / n), r * math.cos(t) * math.sin(TAU * i / n), r * math.sin(t)) for i in range(n)] for t in (0, 0.35, 0.7, 1.05, 1.4)], mat, Matrix.Translation(c), smooth=True)

    def tube(self, pts, r, mat, n=6):
        """A cable or bent pipe through the points."""
        pts = [Vector(p) for p in pts]
        fine = []
        for i in range(len(pts) - 1):
            p0, p1, p2, p3 = pts[max(0, i - 1)], pts[i], pts[i + 1], pts[min(len(pts) - 1, i + 2)]
            fine += [0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3) for t in (0, 0.25, 0.5, 0.75)]
        fine.append(pts[-1])
        rings = []
        for i, q in enumerate(fine):
            d = (fine[min(i + 1, len(fine) - 1)] - fine[max(0, i - 1)]).normalized()
            u = d.cross(Vector((0.31, 0.17, 0.93))).normalized()
            w = d.cross(u)
            rings.append([tuple(q + (u * math.cos(TAU * k / n) + w * math.sin(TAU * k / n)) * r) for k in range(n)])
        self.loft(rings, mat, smooth=True)

    def beam(self, a, b, mat, size=0.02, slot=None):
        """A square extrusion from a to b with a dark slot down each side."""
        a, b = Vector(a), Vector(b)
        d = b - a
        m = Matrix.Translation((a + b) / 2) @ d.to_track_quat('X', 'Z').to_matrix().to_4x4()
        self.box((0, 0, 0), (d.length, size, size), mat, m, bevel=0.0012)
        if slot:
            for s in (-1, 1):
                self.box((0, s * size / 2, 0), (d.length * 0.998, 0.0012, size * 0.3), slot, m, bevel=0)
                self.box((0, 0, s * size / 2), (d.length * 0.998, size * 0.3, 0.0012), slot, m, bevel=0)

    def done(self):
        me = bpy.data.meshes.new(self.name)
        me.from_pydata(self.v, [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set('material_index', self.mi)
        me.polygons.foreach_set('use_smooth', self.smooth)
        me.update()
        o = bpy.data.objects.new(self.name, me)
        bpy.context.collection.objects.link(o)
        o.parent, o.matrix_basis, o['dynamic'] = self.parent, self.where, True
        if self.roll:
            o['roll'] = self.roll
        return o


class Kit:
    """One robot in the making: its parts, colours, mounts and random stream."""

    def __init__(self, root, rng, color, lit, lamp):
        self.root, self.rng, self.color, self.lit, self.lamp = root, rng, color, lit, lamp
        p = materials()
        self.pool = p
        team = rng.random()
        self.body = rng.choice(p['team'][color]) if team < 0.28 else rng.choice(p['bright']) if team < 0.36 else rng.choice(p['shell'])
        self.trim = rng.choice(p['team'][color]) if rng.random() < 0.35 else rng.choice(p['shell'] + p['plate'])
        self.plate, self.metal = rng.choice(p['plate'][:2] + p['plate']), rng.choice(p['metal'])
        self.rail = rng.choice(p['metal'][:2])
        self.rubber, self.foam, self.dark, self.glass = rng.choice(p['rubber']), rng.choice(p['foam']), p['dark'][0], p['glass'][0]
        self.chassis, self.parts, self.mounts = Part('bot-chassis', root), [], []
        self.parts.append(self.chassis)
        self.tilt = -rng.gauss(math.radians(15), math.radians(0.7))
        # The two panel pairs of a robot differ: one may sit on longer arms, and the side pair higher or lower.
        self.arms = [0.0, 0.0]
        if rng.random() < 0.35:
            self.arms[rng.randrange(2)] = rng.uniform(0.01, 0.08)
        rise = rng.gauss(0, 0.003) if rng.random() < 0.5 else rng.choice((-1, 1)) * rng.uniform(0.01, 0.09)
        self.lifts = (max(0.0, -rise), max(0.0, rise))  # front and back, sides
        self.yaw = self.pitch = None

    u = property(lambda self: self.rng.uniform)

    def slot(self):
        return self.dark if self.rail is not self.pool['metal'][1] else self.pool['metal'][2]

    def part(self, name, parent=None, where=None):
        self.parts.append(Part(name, parent or self.root, where))
        return self.parts[-1]

    def joint(self, name, parent, where):
        o = bpy.data.objects.new(name, None)
        bpy.context.collection.objects.link(o)
        o.parent, o.matrix_basis, o['dynamic'] = parent, where, True
        return o

    # Panels --------------------------------------------------------------
    def mount(self, i, out, z, gap, bumper=True, width=None, yaw=None, style=None):
        """Panel i (front, left, back, right) centred `out` from the robot's axis, `gap` in front of the body."""
        rng, c = self.rng, self.chassis
        yaw = i * math.pi / 2 if yaw is None else yaw
        tilt = self.tilt + max(-0.035, min(0.035, rng.gauss(0, math.radians(1.0))))
        out, z = out + rng.gauss(0, 0.001), z + rng.gauss(0, 0.001)  # build errors: opposite panels match to a few mm
        self.mounts.append(dict(side=SIDES[i], xyz=(out * math.cos(yaw), out * math.sin(yaw), z), rpy=(0.0, tilt, yaw)))
        kept, c.here = c.here, at(rz=yaw)
        # The official support: a plate behind the module, two ribs and a foot on the body.
        frame = self.pool['dark'][0] if rng.random() < 0.6 else self.pool['metal'][1]
        m = at(out, 0, z, ry=tilt)
        c.box((-PANEL_BACK - 0.003, 0, -0.004), (0.005, 0.105, 0.085), frame, m)
        back = out - PANEL_BACK - 0.005
        for s in (-1, 1):
            c.prism([(out - gap - 0.004, z - 0.05), (back + 0.008, z - 0.046), (back - 0.006, z + 0.030), (out - gap - 0.004, z + 0.005)], 0.004, frame, at(y=s * 0.032 + 0.002) @ XZ)
        c.box((out - gap / 2 - 0.014, 0, z - 0.049), (gap - 0.018, 0.085, 0.006), frame)
        c.tube([(back - 0.006, 0.02, z - 0.02), (out - gap * 0.75, 0.035, z + 0.01), (out - gap - 0.01, 0.03, z + 0.012)], 0.0025, self.pool['wire'][0])
        if bumper:
            self.bumper(out, z, gap, width or rng.uniform(0.16, 0.34), style)
        c.here = kept

    def bumper(self, out, z, gap, w, style=None):
        """A guard under the panel that meets a wall before the panel's lower edge does."""
        rng, c = self.rng, self.chassis
        style = style or rng.choice(('bar', 'bar', 'foam', 'tube', 'rollers', 'wedge'))
        low = z - PANEL_H / 2 - 0.004
        nose = out + PANEL_H / 2 * math.sin(-self.tilt) + rng.uniform(0.008, 0.02)
        h = min(rng.uniform(0.018, 0.035), max(0.014, low - 0.03))
        zc, root = low - h / 2 - 0.002, out - gap - 0.01
        for s in (-1, 1):
            c.box(((root + nose) / 2 - 0.01, s * w * 0.3, zc), (nose - root, 0.016, h * 0.7), self.rail)
        if style == 'bar':
            c.beam((nose - 0.012, -w / 2, zc), (nose - 0.012, w / 2, zc), self.rail, min(0.02, h), self.slot())
        elif style == 'foam':
            c.box((nose - 0.020, 0, zc), (0.012, w * 0.96, h * 0.8), self.plate)
            c.box((nose - 0.008, 0, zc), (0.018, w, h), self.foam, bevel=0.005)
        elif style == 'tube':
            r = min(0.011, h / 2)
            c.tube([(root, -w / 2, zc), (nose - 0.05, -w / 2, zc), (nose - r, -w / 2 + 0.035, zc), (nose - r, w / 2 - 0.035, zc), (nose - 0.05, w / 2, zc), (root, w / 2, zc)], r, self.rng.choice((self.metal, self.foam)), 8)
        elif style == 'rollers':
            c.box((nose - 0.03, 0, zc), (0.024, w, 0.006), self.plate)
            for s in (-1, 1):
                c.cyl((nose - 0.014, s * (w / 2 - 0.012), zc), 0.014, min(0.02, h), self.rubber)
        else:
            c.prism([(nose - 0.06, -w / 2), (nose - 0.012, -w / 2), (nose, -w / 2 + 0.02), (nose, w / 2 - 0.02), (nose - 0.012, w / 2), (nose - 0.06, w / 2)], h, self.trim, at(z=zc - h / 2), 0.002)

    # Running gear ----------------------------------------------------------
    def wheel(self, x, y, r, w, kind, heading=0.0, motor=True):
        """A wheel on the ground at x, y whose axle points along y when heading is 0; +y is outboard for y > 0."""
        rng, where = self.rng, self.chassis.here @ at(x, y, r, rz=heading)
        c = self.part('bot-wheel', where=where)
        c.roll = [1, r, 1.0, 0.0]  # axle along its own y, radius, and the direction on the ground in which it grips
        turn = rng.uniform(0, TAU)
        side = 1 if (Matrix.Rotation(heading, 3, 'Z') @ Vector((0, 1, 0))).dot(Vector((x, y, 0))) > 0 else -1
        if kind == 'mecanum':
            n, rr = 12, r * 0.2
            for s in (-1, 1):
                c.cyl((0, s * w * 0.46, 0), r * 0.80, 0.003, self.metal, 'y', 24)
            c.cyl((0, 0, 0), r * 0.42, w * 0.9, self.dark, 'y', 16)
            lean = math.pi / 4 * (1 if x * y > 0 else -1)
            c.roll[2:] = math.sin(lean), math.cos(lean)  # along the axis of the roller that touches the ground
            for i in range(n):
                m = Matrix.Rotation(turn + TAU * i / n, 4, 'Y') @ Matrix.Translation((0, 0, r - rr * 1.02)) @ Matrix.Rotation(lean, 4, 'Z') @ ALONG['y']
                L = w * 0.62
                c.loft([[(q * math.cos(TAU * k / 8), q * math.sin(TAU * k / 8), z) for k in range(8)] for q, z in ((rr * 0.62, -L), (rr, -L * 0.35), (rr, L * 0.35), (rr * 0.62, L))], self.rubber, m, smooth=True)
        elif kind == 'omni':
            for row, s in enumerate((-1, 1)):
                c.cyl((0, s * w * 0.26, 0), r * 0.78, w * 0.16, self.metal if rng.random() < 0.7 else self.trim, 'y', 20)
                for i in range(8):
                    m = Matrix.Rotation(turn + TAU * (i + row / 2) / 8, 4, 'Y') @ Matrix.Translation((0, s * w * 0.26, r * 0.84)) @ ALONG['x']
                    L = r * 0.31
                    c.loft([[(q * math.cos(TAU * k / 8), q * math.sin(TAU * k / 8), z) for k in range(8)] for q, z in ((r * 0.09, -L), (r * 0.158, 0), (r * 0.09, L))], self.rubber, m, smooth=True)
        else:
            c.cyl((0, 0, 0), r, w, self.rubber, 'y', 28)
            for s in (-1, 1):
                c.cyl((0, s * w * 0.5, 0), r * 0.68, 0.004, self.trim if rng.random() < 0.3 else self.metal, 'y', 20)
        c.cyl((0, side * w * 0.56, 0), r * 0.24, w * 0.18, self.metal, 'y', 12)
        for i in range(5):
            t = turn + TAU * i / 5
            c.cyl((r * 0.38 * math.cos(t), side * w * 0.52, r * 0.38 * math.sin(t)), 0.0035, 0.006, self.dark, 'y', 6, bevel=False)
        if motor:
            self.chassis.cyl((0, -side * (w / 2 + 0.032), 0), min(0.024, r * 0.5), 0.06, self.dark, 'y', 16, m=at(x, y, r, rz=heading))

    def fender(self, x, y, r, w, reach=1.0, skirt=0.0, mat=None):
        """A curved cover over a wheel, with an optional skirt plate on its outer side."""
        c, mat = self.chassis, mat or self.trim
        a0, a1, n = -0.15 * reach, math.pi + 0.15 * reach, 9
        ro, ri = r + 0.014, r + 0.010
        outer = [(ro * math.cos(a0 + (a1 - a0) * i / n), ro * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]
        inner = [(ri * math.cos(a0 + (a1 - a0) * i / n), ri * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]
        m = at(x, y + w / 2 + 0.004, r) @ XZ
        for i in range(n):
            c.prism([inner[i], outer[i], outer[i + 1], inner[i + 1]], w + 0.008, mat, m)
        if skirt:
            s = 1 if y > 0 else -1
            edge = [(px, pz) for px, pz in outer if pz > r * (1 - 2 * skirt)]
            c.prism([(edge[0][0], r * (1 - 2 * skirt))] + edge + [(edge[-1][0], r * (1 - 2 * skirt))], 0.003, mat, at(x, y + s * (w / 2 + 0.006) + 0.0015, r) @ XZ)

    # Small things ------------------------------------------------------------
    def bolts(self, part, pts, normal='z', r=0.0035):
        for p in pts:
            part.cyl(p, r, 0.003, self.pool['metal'][2], normal, 6, bevel=False)

    def cables(self, part, box, n):
        """Loose wiring inside a box (x0, y0, z0, x1, y1, z1)."""
        for _ in range(n):
            pts = [tuple(self.u(box[k], box[k + 3]) for k in range(3)) for _ in range(self.rng.randint(3, 5))]
            part.tube(pts, self.u(0.0015, 0.004), self.rng.choice(self.pool['wire']))

    def electronics(self, part, x, y, z, dx, dy):
        """Boards, modules and a battery on a deck of half size dx, dy."""
        for _ in range(self.rng.randint(2, 5)):
            s = (self.u(0.03, 0.09), self.u(0.03, 0.07), self.u(0.008, 0.035))
            q = (x + self.u(-1, 1) * max(0.0, dx - s[0] / 2), y + self.u(-1, 1) * max(0.0, dy - s[1] / 2), z + s[2] / 2)
            part.box(q, s, self.rng.choice([self.dark, self.dark, self.pool['plate'][3], self.metal, self.pool['shell'][0]]))
            if self.rng.random() < 0.4:
                lamp = self.rng.choice(self.small_lamps)
                part.cyl((q[0], q[1], q[2] + s[2] / 2 + 0.001), 0.002, 0.002, lamp, n=8, bevel=False)

    def battery(self, part, c, turn=0.0):
        m = at(*c, rz=turn)
        mat = self.rng.choice(self.pool['battery'])
        part.box((0, 0, 0), (0.135, 0.07, 0.065), mat, m, bevel=0.006)
        part.box((0.071, 0, 0.005), (0.008, 0.05, 0.04), self.dark, m)
        part.box((0, 0.0355, 0), (0.07, 0.001, 0.035), self.rng.choice(self.pool['paper'] + [self.trim]), m, bevel=0)

    def decal(self, part, m, w, h):
        """A sticker in the local x-y plane facing +z: a label with grey lines, a stripe or a plain disc. Never a number."""
        rng, kind = self.rng, self.rng.choice(('label', 'label', 'stripe', 'disc'))
        paper = rng.choice(self.pool['paper'] + [self.trim])
        if kind == 'disc':
            part.cyl((0, 0, 0.0005), min(w, h) / 2, 0.001, paper, n=20, bevel=False, m=m)
            return
        part.box((0, 0, 0.0005), (w, h if kind == 'label' else h * 0.35, 0.001), paper, m, bevel=0)
        if kind == 'label':
            for i in range(rng.randint(1, 3)):
                part.box((rng.uniform(-0.1, 0.1) * w, h * (0.25 - 0.25 * i), 0.0012), (w * rng.uniform(0.4, 0.75), h * 0.1, 0.0008), self.dark, m, bevel=0)

    def holes(self, part, m, w, h, n):
        """Lightening holes drawn as dark insets on a plate, in the local x-y plane."""
        for i in range(n):
            x = (i + 0.5) / n * w - w / 2
            r = min(w / n, h) * 0.36
            part.cyl((x, 0, 0.0004), r, 0.0012, self.dark, n=(6, 16, 3)[self.hole], bevel=False, m=m)

    def lidar(self, part, c):
        x, y, z = c
        if self.rng.random() < 0.5:  # a dome scanner
            part.box((x, y, z + 0.014), (0.064, 0.064, 0.028), self.metal, bevel=0.006)
            part.dome((x, y, z + 0.028), 0.027, self.glass)
        else:  # a spinning puck
            part.cyl((x, y, z + 0.012), 0.038, 0.024, self.dark)
            part.cyl((x, y, z + 0.034), 0.035, 0.018, self.glass)
            part.cyl((x, y, z + 0.046), 0.036, 0.006, self.dark)

    def camera(self, part, m):
        """A camera looking along +x: a wide stereo bar or a small cube with a lens."""
        if self.rng.random() < 0.5:
            part.box((0, 0, 0), (0.022, 0.09, 0.024), self.metal, m, bevel=0.006)
            for y in (-0.032, -0.01, 0.022):
                part.cyl((0.0115, y, 0), 0.006, 0.002, self.glass, 'x', 12, m=m)
        else:
            part.box((0, 0, 0), (0.03, 0.03, 0.03), self.dark, m)
            part.cyl((0.027, 0, 0), 0.013, 0.026, self.dark, 'x', 16, m=m)
            part.cyl((0.041, 0, 0), 0.010, 0.002, self.glass, 'x', 16, m=m)

    def indicator(self, part, c, w, turn=0.0):
        """The referee's Light Indicator: a level bar in a dark housing, lit in the team colour."""
        m = at(*c, rz=turn)
        part.box((0, 0, 0), (0.026, w, 0.022), self.dark, m)
        full = self.rng.uniform(0.35, 1.0) if self.lit else 1.0
        part.box((0, -w * 0.46 * (1 - full), 0.0035), (0.0275, w * 0.92 * full, 0.009), self.lamp, m, bevel=0.001)
        part.box((0, 0, -0.026), (0.016, 0.02, 0.03), self.dark, m)

    def referee(self, part, x, y, z, turn=0.0):
        """Main controller with its small screen, and the power box."""
        m = at(x, y, z, rz=turn)
        part.box((0, 0, 0.02), (0.03, 0.095, 0.06), self.dark, m, bevel=0.005)
        part.box((0.0155, 0, 0.024), (0.001, 0.055, 0.032), self.screen if self.lit else self.glass, m, bevel=0)

    # Turrets -----------------------------------------------------------------
    def turret(self, x, z, big=1.0, kind=None, bore=0.0105, barrel=None, hopper=None, ring=None, lift=0.0, dip=0.22):
        """Yaw ring, yoke and a pitching launcher; returns the yaw and pitch parts. z is the deck's top."""
        rng = self.rng
        kind = kind or rng.choice(('plates', 'fork', 'shell', 'box'))
        ring = ring or rng.uniform(0.055, 0.085) * big
        c = self.chassis
        c.ring((x, 0, z + 0.008), ring + 0.012, ring * 0.5, 0.016, self.metal)
        if lift:
            c.cyl((x, 0, z + lift / 2), ring * 0.8, lift, self.plate)
        base = z + 0.018 + lift
        self.yaw = self.joint('bot-yaw', self.root, at(x, 0, base, rz=rng.uniform(-math.pi, math.pi)))
        y = self.part('bot-turret', self.yaw)
        w, h = rng.uniform(0.075, 0.10) * big, rng.uniform(0.075, 0.115) * big
        y.cyl((0, 0, 0.005), ring, 0.010, self.plate)
        y.box((0, 0, 0.014), (ring * 1.9, w * 2 + 0.012, 0.008), self.plate)
        for s in (-1, 1):
            arm = [(-0.055 * big, 0), (0.05 * big, 0), (0.028 * big, h + 0.018), (-0.028 * big, h + 0.018)] if kind != 'fork' else [(-0.022, 0), (0.022, 0), (0.018, h + 0.016), (-0.018, h + 0.016)]
            y.prism(arm, 0.006, self.plate if kind != 'shell' else self.body, at(y=s * w + 0.003, z=0.016) @ XZ)
        y.cyl((0, w + 0.022, h + 0.014), 0.026 * big, 0.036, self.dark, 'y')  # pitch motor
        y.cyl((0, -w - 0.008, h + 0.014), 0.014 * big, 0.012, self.metal, 'y')
        pivot = h + 0.014
        self.pitch = self.joint('bot-pitch', self.yaw, at(0, 0, pivot, ry=rng.uniform(-0.35, dip)))
        g = self.part('bot-launcher', self.pitch)
        gw, gl, gh = w * 1.55, rng.uniform(0.13, 0.19) * big, rng.uniform(0.045, 0.07) * big
        L = barrel or rng.uniform(0.10, 0.19)
        if kind in ('plates', 'fork'):
            for s in (-1, 1):
                g.prism([(-gl * 0.55, -gh * 0.5), (gl * 0.45, -gh * 0.5), (gl * 0.55, 0), (gl * 0.35, gh * 0.55), (-gl * 0.35, gh * 0.6)], 0.004, self.plate, at(y=s * gw * 0.42 + 0.002) @ XZ)
            g.box((-gl * 0.1, 0, -gh * 0.1), (gl * 0.7, gw * 0.7, gh * 0.6), self.dark)
        elif kind == 'shell':
            g.loft([[(px * q, py * q, pz) for px, py in ((gl * 0.62, -gw * 0.18), (gl * 0.62, gw * 0.18), (gl * 0.2, gw * 0.5), (-gl * 0.55, gw * 0.5), (-gl * 0.55, -gw * 0.5), (gl * 0.2, -gw * 0.5))]
                    for q, pz in ((0.85, -gh * 0.6), (1.0, -gh * 0.1), (0.95, gh * 0.4), (0.7, gh * 0.75))], self.body)
        else:
            g.box((0, 0, 0), (gl, gw * 0.9, gh), self.body)
            g.box((gl * 0.1, 0, gh * 0.5 + 0.006), (gl * 0.6, gw * 0.5, 0.012), self.trim)
        fx, fr = gl * 0.5, 0.027 * big  # friction wheels
        for s in (-1, 1):
            g.cyl((fx, s * (fr + bore * 0.6), 0), fr, 0.026 * big, self.dark)
            g.cyl((fx, s * (fr + bore * 0.6), 0.026 * big), fr * 0.7, 0.026 * big, self.metal)
        g.ring((fx + L / 2, 0, 0), bore + 0.0035, bore, L, rng.choice((self.metal, self.dark, self.plate)), 'x')
        g.cyl((fx + L / 2, 0, 0), bore, L * 0.9, self.dark, 'x', 12, bevel=False)
        # Speed monitor: a collar around the muzzle with small team-colour lights, which are no panel.
        mx, mr = fx + L * rng.uniform(0.62, 0.92), bore + 0.016
        g.box((mx, 0, 0), (0.045, mr * 2, mr * 2), self.dark, bevel=0.006)
        if rng.random() < 0.75:
            for s in (-1, 1):
                g.box((mx, s * mr, 0), (0.034, 0.002, 0.005), self.lamp, bevel=0)
        hopper = hopper or rng.choice(('top', 'top', 'back', 'none'))
        if hopper == 'top':
            tw, tl, th = gw * rng.uniform(0.9, 1.35), gl * rng.uniform(0.75, 1.05), rng.uniform(0.05, 0.10) * big
            zb = gh * 0.6
            g.loft([[(sx * tl * q / 2 - 0.02, sy * tw * q / 2, zb + pz) for sx, sy in ((1, -1), (1, 1), (-1, 1), (-1, -1))] for q, pz in ((0.55, 0), (1, th * 0.5), (1, th))], rng.choice((self.body, self.trim)))
            g.box((-0.02, 0, zb + th + 0.003), (tl * 1.03, tw * 1.03, 0.006), self.plate)
        elif hopper == 'back':
            g.box((-gl * 0.75, 0, gh * 0.25), (gl * 0.5, gw * 1.1, gh * 1.5), rng.choice((self.body, self.trim)))
        else:
            g.tube([(-gl * 0.3, 0, -gh * 0.4), (-gl * 0.6, 0.01, -gh * 0.9), (-gl * 0.35, 0, -h * 0.7)], 0.016 * big, self.dark, 10)
        cz = gh * 0.6 + 0.018 if hopper != 'top' else -gh * 0.5 - 0.02
        self.camera(g, at(gl * 0.32, 0 if hopper != 'top' else gw * 0.3, cz))
        g.box((gl * 0.25, -gw * 0.5 - 0.016, 0), (0.05, 0.028, 0.034), self.dark)  # video transmitter or a small light
        if rng.random() < 0.45:  # cheek armour
            for s in (-1, 1):
                y.prism([(-0.07 * big, 0.01), (0.07 * big, 0.02), (0.085 * big, h * 0.7), (0.03 * big, h * 1.15), (-0.06 * big, h)], 0.003, self.body, at(y=s * (w + 0.045) + 0.0015) @ XZ)
                y.box((0, s * (w + 0.022), 0.02), (0.03, 0.046, 0.006), self.metal)
        # Behind the launcher: computer, controller, indicator, antennas.
        bx = -ring - rng.uniform(0.01, 0.03)
        y.box((bx, 0, 0.045), (0.035, w * 1.7, 0.07), rng.choice((self.dark, self.body)))
        y.box((bx + 0.03, 0, 0.012), (0.06, w, 0.012), self.plate)
        if rng.random() < 0.6:
            self.referee(y, bx - 0.032, 0, 0.03, math.pi)
        self.tail = (bx, w, h)
        if rng.random() < 0.5:
            for s in rng.sample((-1, 1), rng.randint(1, 2)):
                y.cyl((bx, s * w * 0.75, 0.08 + 0.06), 0.004, 0.12, self.dark, n=8)
        self.cables(y, (bx, -w, 0.02, 0.0, w, h), rng.randint(1, 4))
        g.tube([(-gl * 0.3, gw * 0.45, 0), (-gl * 0.7, gw * 0.5, -gh * 0.6), (-gl * 0.4, gw * 0.45, -h * 0.8)], 0.004, self.pool['wire'][0])
        return y, g

    def mast(self, part, x, y, z, h, w, turn=0.0):
        """A post that carries the Light Indicator clear of the turret."""
        part.beam((x, y, z), (x, y, z + h), self.rail, 0.016, self.slot())
        self.indicator(part, (x, y, z + h + 0.036), w, turn)


def octagon(x, y, cut):
    return [(x - cut, -y), (x, -y + cut), (x, y - cut), (x - cut, y), (-x + cut, y), (-x, y - cut), (-x, -y + cut), (-x + cut, -y)]


# --- Designs ------------------------------------------------------------------
def four_wheels(k, wb, tr, r, w, kind, fenders=None, skirt=0.0, heading=0.0):
    for sx in (-1, 1):
        for sy in (-1, 1):
            k.wheel(sx * wb / 2, sy * tr / 2, r, w, kind, heading * sx * sy)
            if fenders:
                k.fender(sx * wb / 2, sy * tr / 2, r, w, fenders, skirt)


def box_mounts(k, hx, hy, z, gap, free=True, **kw):
    """Panels on the four faces of a body of half size hx, hy. `free`: nothing around them limits longer arms."""
    for i in range(4):
        half = hx if i % 2 == 0 else hy
        g = (gap[i % 2] if isinstance(gap, tuple) else gap) + (k.arms[i % 2] if free else 0.0)
        k.mount(i, half + g, z + k.lifts[i % 2], g, **kw)


def rail_frame(k, x, y, z0, z1, size, mid=True):
    """Two rectangles of extrusion joined by corner posts."""
    c, a, b = k.chassis, x - size / 2, y - size / 2
    for z in (z0, z1):
        for s in (-1, 1):
            c.beam((-x, s * b, z), (x, s * b, z), k.rail, size, k.slot())
            c.beam((s * a, -b + size / 2, z), (s * a, b - size / 2, z), k.rail, size, k.slot())
    for sx in (-1, 1):
        for sy in (-1, 1):
            c.beam((sx * a, sy * b, z0 + size / 2), (sx * a, sy * b, z1 - size / 2), k.rail, size, k.slot())
            for z, d in ((z0 + size / 2, 1), (z1 - size / 2, -1)):
                c.prism([(0, 0), (0.028, 0), (0, 0.028 * d)] if d > 0 else [(0, 0), (0, 0.028 * d), (0.028, 0)], size * 0.8, k.metal, at(sx * (a - size / 2), sy * b - size * 0.4, z, rz=0 if sx < 0 else math.pi) @ Matrix.Translation((0, size * (0.8 if sx < 0 else 0), 0)) @ XZ)


def d_rail(k):
    """Standard robot on an open extrusion frame, mecanum wheels outside, everything inside on show."""
    r, w = k.u(0.068, 0.080), k.u(0.040, 0.050)
    size, x, y = k.rng.choice((0.02, 0.02, 0.03)), k.u(0.190, 0.212), k.u(0.145, 0.170)
    z0 = r + k.u(-0.005, 0.02)
    z1 = z0 + k.u(0.075, 0.13)
    rail_frame(k, x, y, z0, z1, size)
    c = k.chassis
    c.prism(octagon(x, y, 0.02), 0.004, k.plate, at(z=z1 + size / 2))
    c.prism(octagon(x - size, y - size, 0.01), 0.003, k.plate, at(z=z0 - size / 2 - 0.003))
    k.battery(c, (-x * 0.5, k.u(-0.04, 0.04), z0 + 0.033), math.pi / 2)
    k.electronics(c, x * 0.3, 0, z0 - size / 2, x * 0.45, y * 0.7)
    k.cables(c, (-x * 0.8, -y * 0.8, z0, x * 0.8, y * 0.8, z1), k.rng.randint(4, 9))
    wb = 2 * k.u(0.165, 0.185)
    four_wheels(k, wb, 2 * (y + w / 2 + 0.012), r, w, 'mecanum', k.rng.choice((None, None, 1.0)))
    side = w + 0.012 + k.u(-0.005, 0.03)
    box_mounts(k, x, y, k.u(0.135, 0.175), (k.u(0.050, 0.07), max(0.055, side)))
    y_, _ = k.turret(k.u(-0.03, 0.02), z1 + size / 2 + 0.004, k.u(0.9, 1.1))
    k.indicator(y_, (k.tail[0], 0, 0.13), 0.20)


def d_plates(k):
    """Standard robot between two long side plates; wheel covers with skirts frame the side panels."""
    c, r, w = k.chassis, k.u(0.070, 0.080), 0.045
    x, y, wb = k.u(0.192, 0.212), k.u(0.130, 0.150), k.u(0.34, 0.37)
    z0, z1 = k.u(0.055, 0.075), k.u(0.155, 0.19)
    for s in (-1, 1):
        side = [(-x, z0 + 0.03), (-x + 0.05, z0), (x - 0.05, z0), (x, z0 + 0.03), (x, z1 - 0.03), (x - 0.03, z1), (-x + 0.03, z1), (-x, z1 - 0.03)]
        c.prism(side, 0.005, k.plate, at(y=s * y + 0.0025) @ XZ)
        k.holes(c, at(0, s * (y + 0.0026), (z0 + z1) / 2, rx=-s * math.pi / 2), x * 1.0, 0.05, k.rng.randint(3, 6))
        k.bolts(c, [(px, s * (y + 0.003), pz) for px in (-x * 0.8, -x * 0.4, x * 0.4, x * 0.8) for pz in (z0 + 0.012, z1 - 0.012)], 'y')
    for z in (z0 + 0.008, z1 - 0.004):
        c.box((0, 0, z), (2 * x - 0.03, 2 * y, 0.005), k.plate)
    for s in (-1, 1):
        c.box((s * (x - 0.012), 0, (z0 + z1) / 2), (0.006, 2 * y, z1 - z0 - 0.03), k.body)
    k.battery(c, (-0.11, 0, z0 + 0.045))
    tr = 2 * (y + w / 2 + 0.014)
    four_wheels(k, wb, tr, r, w, 'mecanum', k.u(0.8, 1.2), k.u(0.35, 0.75))
    for sx in (-1, 1):
        for sy in (-1, 1):
            c.box((sx * wb / 2, sy * (y + 0.01), r + 0.03), (0.03, 0.03, 0.05), k.metal)
    gap = w + 0.014 + k.u(0.0, 0.018)
    box_mounts(k, x, y, k.u(0.125, 0.155), (k.u(0.05, 0.06), gap))
    y_, _ = k.turret(k.u(-0.02, 0.03), z1, k.u(0.95, 1.15))
    k.mast(c, -x + 0.03, 0, z1, k.u(0.14, 0.22), 0.20) if k.rng.random() < 0.5 else k.indicator(y_, (k.tail[0], 0, 0.14), 0.20)
    k.decal(c, at(x * 0.55, y * 0.5, z1 - 0.0015), 0.06, 0.04)


def d_omni(k, diamond=False):
    """Eight-sided deck on four omni wheels set at 45 degrees in the corners."""
    c, r, w = k.chassis, k.u(0.062, 0.078), k.u(0.035, 0.045)
    half, cut = k.u(0.185, 0.212), k.u(0.098, 0.115)
    z0, z1 = r * 0.8, k.u(0.135, 0.17)
    deck = octagon(half, half, cut)
    c.prism(deck, 0.005, k.plate, at(z=z0))
    c.prism(deck, 0.005, k.plate, at(z=z1))
    inner = half - 0.06
    c.prism(octagon(inner, inner, cut * 0.8), z1 - z0 - 0.006, k.rng.choice((k.body, k.dark, k.trim)), at(z=z0 + 0.005))
    for i in range(4):
        m = at(rz=i * math.pi / 2)
        kept, c.here = c.here, m
        for s in (-1, 1):
            c.cyl((half - 0.018, s * 0.055, (z0 + z1) / 2), 0.006, z1 - z0, k.metal, n=10)
        k.cables(c, (inner, -0.06, z0 + 0.01, half - 0.03, 0.06, z1 - 0.01), 2)
        c.here = kept
        t = (i + 0.5) * math.pi / 2
        d = half * math.sqrt(2) - cut / math.sqrt(2) + w / 2 + 0.008
        k.wheel(d * math.cos(t), d * math.sin(t), r, w, 'omni', t - math.pi / 2)
        if k.rng.random() < 0.55 or diamond:  # a guard plate outside each wheel
            guard = at(rz=t)
            c.box((d + w / 2 + 0.014, 0, r + 0.012), (0.004, r * 1.9, r * 1.1), k.trim, guard)
            c.box((d - 0.01, 0, 2 * r + 0.012), (w + 0.05, r * 1.5, 0.004), k.trim, guard)
    z = k.u(0.13, 0.17)
    g, wide = k.u(0.048, 0.052), k.u(0.15, 0.2)
    for i in range(4):
        k.mount(i, half + g + k.arms[i % 2], z + k.lifts[i % 2], g + k.arms[i % 2], width=wide)
    return half, z1 + 0.005


def d_omni_standard(k):
    _, z = d_omni(k)
    y_, _ = k.turret(0, z, k.u(0.95, 1.1), hopper=k.rng.choice(('top', 'none')))
    k.indicator(y_, (k.tail[0], 0, 0.15), 0.20)


def d_diamond(k):
    """Sentry on the eight-sided base with a second deck, scanner and a tall shell head."""
    half, z = d_omni(k, diamond=True)
    c, top = k.chassis, z + k.u(0.06, 0.09)
    for i in range(4):
        t = (i + 0.5) * math.pi / 2
        c.cyl((half * 0.72 * math.cos(t), half * 0.72 * math.sin(t), (z + top) / 2), 0.008, top - z, k.metal, n=10)
    c.prism(octagon(half * 0.72, half * 0.72, half * 0.3), 0.005, k.plate, at(z=top))
    k.battery(c, (0.05, 0, z + 0.035), 0.3)
    k.electronics(c, -0.07, 0, z, 0.06, 0.1)
    k.cables(c, (-half * 0.6, -half * 0.6, z + 0.01, half * 0.6, half * 0.6, top), 6)
    y_, g = k.turret(0, top + 0.005, k.u(1.0, 1.2), 'shell', lift=k.u(0.0, 0.03))
    k.indicator(y_, (k.tail[0], 0, 0.16), 0.20)
    k.lidar(y_, (k.tail[0] - 0.05, 0, 0.09))
    k.camera(c, at(half * 0.7, 0, top + 0.02))


def d_swerve(k):
    """Sentry: swerve modules under round pods, a closed waist and a tall column with scanner and two cameras."""
    c, r, w = k.chassis, k.u(0.050, 0.060), 0.030
    x, y = k.u(0.190, 0.210), k.u(0.180, 0.205)
    z0, z1 = k.u(0.10, 0.125), k.u(0.165, 0.20)
    c.prism(octagon(x, y, 0.03), 0.006, k.plate, at(z=z0))
    c.prism(octagon(x, y, 0.05), 0.006, k.plate, at(z=z1))
    c.prism(octagon(x * 0.72, y * 0.72, 0.03), z1 - z0 - 0.006, k.body, at(z=z0 + 0.006))
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py, t = sx * (x - 0.045), sy * (y - 0.045), k.u(-math.pi, math.pi)
            k.wheel(px, py, r, w, 'tyre', t, motor=False)
            for s in (-1, 1):
                c.box((0, s * (w / 2 + 0.008), r + 0.022), (0.03, 0.005, 0.075), k.metal, at(px, py, 0, rz=t))
            c.cyl((px, py, 2 * r + 0.008), 0.042, 0.012, k.metal)
            c.cyl((px, py, z1 + 0.03), 0.024, 0.045, k.dark)
            c.cyl((px, py, (z0 + z1) / 2 + 0.003), 0.046, z1 - z0 - 0.01, k.trim)
    gap = k.u(0.046, 0.06)
    box_mounts(k, x, y, k.u(0.16, 0.20), gap)
    h = k.u(0.07, 0.14)
    c.loft([[(a * q, b * q, z1 + 0.006 + dz) for a, b in octagon(0.115, 0.10, 0.03)] for q, dz in ((1.0, 0), (0.85, h))], k.rng.choice((k.body, k.trim)))
    k.decal(c, at(0, -0.095, z1 + h * 0.5, rx=math.pi / 2 - 0.12), 0.07, 0.035)
    y_, _ = k.turret(0, z1 + h + 0.006, k.u(0.95, 1.1), k.rng.choice(('shell', 'box')), hopper=k.rng.choice(('back', 'none')))
    k.indicator(y_, (k.tail[0], 0, 0.15), 0.20)
    y_.box((k.tail[0], 0, 0.185), (0.06, 0.09, 0.006), k.plate)
    k.lidar(y_, (k.tail[0], 0, 0.188))
    for s in (-1, 1):
        k.camera(c, at(0.105, s * 0.05, z1 + 0.05, rz=s * 0.5))


def d_shell(k):
    """Standard robot under a moulded body: corner pods stand out on both sides of every panel and frame it."""
    c, r, w = k.chassis, k.u(0.066, 0.078), 0.042
    hx, hy = k.u(0.185, 0.20), k.u(0.165, 0.185)
    z0, z1 = k.u(0.035, 0.05), k.u(0.19, 0.225)
    bay, out = k.u(0.086, 0.094), k.u(0.052, 0.062)  # half width of a panel's bay; pod past the body
    c.loft([[(a * q, b * q, z) for a, b in octagon(hx, hy, 0.02)] for q, z in ((0.98, z0 + 0.02), (1.0, 0.11), (0.94, z1))], k.trim)
    px, py = hx + out, hy + out
    for sx in (-1, 1):
        for sy in (-1, 1):
            # Counter-clockwise plan of one pod, sloped away from the panels next to it.
            plan = [(bay, hy - 0.03), (bay, hy + 0.01), (bay + 0.045, py), (px - 0.05, py), (px, py - 0.05), (px, bay + 0.045), (hx + 0.01, bay), (hx - 0.03, bay)]
            plan = [(a * sx, b * sy) for a, b in plan]
            if sx * sy > 0:
                plan.reverse()
            mid = (sx * hx * 0.8, sy * hy * 0.8)
            c.loft([[(mid[0] + (a - mid[0]) * q, mid[1] + (b - mid[1]) * q, z) for a, b in plan] for q, z in ((0.96, z0), (1.0, z0 + 0.05), (0.97, z1 - 0.04), (0.80, z1))], k.body)
            k.wheel(sx * (px - 0.072), sy * (py - w / 2 - 0.018), r, w, 'mecanum', motor=False)
    z, g, style = k.u(0.12, 0.14), out + k.u(-0.005, 0.004), k.rng.choice(('foam', 'bar', 'wedge'))
    for i in range(4):
        k.mount(i, (hx if i % 2 == 0 else hy) + g, z + min(0.03, k.lifts[i % 2]), g, width=0.15, style=style)
    c.box((0, 0, z1 + 0.002), (hx * 1.5, hy * 1.5, 0.004), k.plate)
    for s in (-1, 1):
        k.decal(c, at(s * hx * 0.6, 0, z1 + 0.004, rz=s * math.pi / 2), 0.08, 0.035)
    y_, _ = k.turret(k.u(-0.02, 0.03), z1 + 0.004, k.u(0.95, 1.15), k.rng.choice(('shell', 'shell', 'box')))
    k.indicator(y_, (k.tail[0], 0, 0.14), 0.20)


def d_hero(k):
    """Heavy robot: long rail base, magazine box behind the turret, thick 42 mm barrel, large bumpers."""
    c, r, w = k.chassis, k.u(0.076, 0.084), 0.05
    x, y, size = k.u(0.200, 0.214), k.u(0.160, 0.175), 0.03
    z0, z1 = k.u(0.085, 0.10), k.u(0.19, 0.22)
    rail_frame(k, x, y, z0, z1, size)
    for s in (-1, 1):
        c.box((0, s * (y - 0.002), (z0 + z1) / 2), (2 * x - 0.08, 0.004, z1 - z0 - 0.03), k.body)
        k.holes(c, at(0, s * (y + 0.0005), (z0 + z1) / 2, rx=-s * math.pi / 2), x * 1.5, 0.05, 6)
    c.box((0, 0, z1 + size / 2 + 0.003), (2 * x, 2 * y, 0.006), k.plate)
    four_wheels(k, k.u(0.36, 0.375), 2 * (y + w / 2 + 0.01), r, w, 'mecanum', k.u(0.9, 1.3), k.u(0.0, 0.5))
    box_mounts(k, x, y, k.u(0.17, 0.21), (k.u(0.05, 0.058), w + 0.01 + k.u(0.0, 0.02)), width=k.u(0.26, 0.36))
    top = z1 + size / 2 + 0.006
    mw, mh = k.u(0.20, 0.28), k.u(0.10, 0.17)
    c.loft([[(-x + 0.065 + sx * 0.055 * q, sy * mw / 2 * q, top + z) for sx, sy in ((1, -1), (1, 1), (-1, 1), (-1, -1))] for q, z in ((0.75, 0), (1, mh * 0.4), (1, mh))], k.rng.choice((k.body, k.trim)))
    c.tube([(-x + 0.1, 0, top + 0.04), (-0.05, 0.05, top + 0.02), (0.02, 0.02, top + 0.015)], 0.024, k.dark, 10)
    y_, _ = k.turret(0.075, top, k.u(1.1, 1.25), k.rng.choice(('plates', 'box')), 0.0225, k.u(0.15, 0.22), 'none', dip=0.08)
    k.mast(c, -x + 0.02, mw / 2 + 0.01, top, mh + 0.08, 0.20)
    k.electronics(c, -0.06, -y * 0.75, top, 0.03, 0.03)


def d_hero_ring(k):
    """Heavy robot with sprung omni wheels, a wide ring bearing and a round drum magazine turning with the turret."""
    c, r, w = k.chassis, k.u(0.074, 0.082), 0.045
    half, cut = k.u(0.198, 0.212), k.u(0.108, 0.120)
    z0, z1 = k.u(0.09, 0.105), k.u(0.175, 0.20)
    for z in (z0, z1):
        c.prism(octagon(half, half, cut), 0.006, k.plate, at(z=z))
    c.cyl((0, 0, (z0 + z1) / 2 + 0.003), half * 0.66, z1 - z0 - 0.006, k.rng.choice((k.body, k.trim)), n=32)
    for i in range(4):
        t = (i + 0.5) * math.pi / 2
        d = half * math.sqrt(2) - cut / math.sqrt(2) + w / 2 + 0.006
        k.wheel(d * math.cos(t), d * math.sin(t), r, w, 'omni', t - math.pi / 2)
        m = at(rz=t)
        c.beam(m @ Vector((d - 0.07, -0.03, r + 0.02)), m @ Vector((d - 0.16, -0.03, z1)), k.metal, 0.014)  # spring and arm
        c.cyl((d - 0.115, 0.03, (r + z1) / 2 + 0.01), 0.011, 0.08, k.rng.choice(k.pool['bright'] + [k.metal]), m=m @ Matrix.Identity(4))
    z, g, wide = k.u(0.17, 0.21), k.u(0.048, 0.055), k.u(0.18, 0.24)
    for i in range(4):
        k.mount(i, half + g + k.arms[i % 2], z + k.lifts[i % 2], g + k.arms[i % 2], width=wide)
    ring = k.u(0.115, 0.135)
    y_, g_ = k.turret(0, z1 + 0.006, 1.2, 'fork', 0.0225, k.u(0.14, 0.2), 'none', ring=ring, dip=0.05)
    y_.ring((-0.005, 0, 0.055), ring * 1.08, ring * 1.0, 0.07, k.body, n=32)
    y_.ring((-0.005, 0, 0.092), ring * 1.10, ring * 0.94, 0.006, k.plate, n=32)
    k.indicator(y_, (k.tail[0] - 0.02, 0, 0.17), 0.20)
    y_.beam((k.tail[0] - 0.02, 0, 0.05), (k.tail[0] - 0.02, 0, 0.14), k.rail, 0.016)


def d_scout(k):
    """Light robot: a small tub low between bare wheels, panels held out on long arms."""
    c, kind = k.chassis, k.rng.choice(('mecanum', 'omni', 'tyre'))
    r, w = k.u(0.050, 0.064), k.u(0.032, 0.042)
    x, y = k.u(0.155, 0.175), k.u(0.122, 0.138)
    z0, z1 = k.u(0.035, 0.05), k.u(0.10, 0.13)
    c.loft([[(a * q, b * q, z) for a, b in octagon(x, y, 0.03)] for q, z in ((0.9, z0), (1.0, z0 + 0.03), (1.0, z1))], k.body)
    c.prism(octagon(x + 0.006, y + 0.006, 0.03), 0.004, k.plate, at(z=z1))
    four_wheels(k, k.u(0.27, 0.30), 2 * (y + w / 2 + 0.014), r, w, kind)
    gx, gy = k.u(0.055, 0.085), w + k.u(0.025, 0.05)
    z = k.u(0.115, 0.15)
    box_mounts(k, x, y, z, (gx, gy), width=k.u(0.15, 0.2))
    for i in range(4):
        reach, g = ((x, gx + k.arms[0]), (y, gy + k.arms[1]))[i % 2]
        za = z + k.lifts[i % 2]
        kept, c.here = c.here, at(rz=i * math.pi / 2)
        c.box((reach + g / 2 - 0.018, 0, za - 0.056), (g, 0.05, 0.010), k.rail)
        c.here = kept
    k.electronics(c, -x * 0.5, 0, z1 + 0.004, 0.06, y * 0.8)
    y_, _ = k.turret(x * 0.15, z1 + 0.004, k.u(0.75, 0.9), k.rng.choice(('plates', 'fork', 'box')), dip=0.02)
    k.indicator(y_, (k.tail[0], 0, 0.115), 0.20)


def d_balance(k):
    """Two-wheeled balancing robot: a short box body on two legs, side panels outboard of the legs."""
    c, r, w = k.chassis, k.u(0.085, 0.10), 0.042
    x, y = k.u(0.135, 0.155), k.u(0.105, 0.12)
    z0 = k.u(0.17, 0.21)
    z1 = z0 + k.u(0.09, 0.12)
    c.loft([[(a * q, b, z) for a, b in octagon(x, y, 0.015)] for q, z in ((0.85, z0), (1.0, z0 + 0.025), (1.0, z1 - 0.01), (0.9, z1))], k.body)
    ly = y + 0.03
    for s in (-1, 1):
        k.wheel(0, s * (ly + 0.034), r, w, 'tyre', motor=False)
        knee = k.u(0.10, 0.13)
        for d in (-1, 1):  # a five-bar leg
            hip, bend, foot = (d * 0.055, s * ly, z0 + 0.04), (d * knee, s * ly, (z0 + r) / 2 + 0.01), (0, s * ly, r)
            c.beam(hip, bend, k.metal, 0.016)
            c.beam(bend, foot, k.plate, 0.014)
            c.cyl(hip, 0.030, 0.034, k.dark, 'y')
            c.cyl(bend, 0.012, 0.026, k.metal, 'y')
        c.cyl((0, s * ly, r), 0.022, 0.03, k.dark, 'y')
        # A frame over the wheel carries the side panel.
        for d in (-1, 1):
            c.beam((d * 0.05, s * (y - 0.01), z1 - 0.012), (d * 0.05, s * (y + 0.095), z1 - 0.012), k.rail, 0.016)
        c.box((0, s * (y + 0.093), z1 - 0.02), (0.13, 0.006, 0.06), k.plate)
    z = (z0 + z1) / 2 + k.u(-0.01, 0.01)
    g = k.u(0.05, 0.06)
    g, zf, zs, wide = g + k.arms[0], z + k.u(-0.035, 0.0), z + k.u(0.0, 0.01), k.u(0.16, 0.22)
    for i in (0, 2):
        k.mount(i, x + g, zf, g, width=wide)
    for i in (1, 3):
        k.mount(i, y + 0.096 + 0.05, zs, 0.05, width=0.16)
    c.box((0, 0, z1 + 0.002), (2 * x - 0.02, 2 * y - 0.02, 0.005), k.plate)
    y_, _ = k.turret(0, z1 + 0.004, k.u(0.9, 1.05), hopper=k.rng.choice(('top', 'back')))
    k.indicator(y_, (k.tail[0], 0, 0.14), 0.20)


def d_crawler(k):
    """Tracked robot: two low track pods with road wheels, a sloped hull between, side panels over the tracks."""
    c, r = k.chassis, k.u(0.048, 0.058)
    L, tw = k.u(0.17, 0.19), k.u(0.045, 0.055)
    y = k.u(0.125, 0.14)
    ty = y + tw / 2 + 0.008
    up = k.u(0.03, 0.06)
    for s in (-1, 1):
        wheels = [(-L, r), (-L * 0.35, r * 0.8), (L * 0.35, r * 0.8), (L, r + up)]
        for px, pz in wheels:
            w = k.part('bot-wheel', where=at(px, s * ty, pz))
            w.roll = [1, r, 1.0, 0.0]
            w.cyl((0, 0, 0), r * 0.72, tw * 0.9, k.metal, 'y', 18)
            for i in range(5):
                w.cyl((r * 0.45 * math.cos(TAU * i / 5), s * tw * 0.45, r * 0.45 * math.sin(TAU * i / 5)), r * 0.11, 0.004, k.dark, 'y', 10, bevel=False)
        # Belt: arcs round the end wheels, straight between.
        path = [(-L + r * math.cos(t), r + r * math.sin(t)) for t in [math.pi / 2 + i * math.pi / 6 for i in range(7)]]
        path += [(L * 0.45, 0.0)] + [(L + r * math.cos(t), r + up + r * math.sin(t)) for t in [-math.pi / 3 + i * (5 * math.pi / 6) / 5 for i in range(6)]]
        n = len(path)
        cx, cz = sum(p[0] for p in path) / n, sum(p[1] for p in path) / n
        small = [(px + (cx - px) * 0.007 / max(0.03, math.hypot(cx - px, cz - pz)), pz + (cz - pz) * 0.007 / max(0.03, math.hypot(cx - px, cz - pz))) for px, pz in path]
        m = at(y=s * ty + tw / 2) @ XZ
        for i in range(n):
            j = (i + 1) % n
            c.prism([small[i], path[i], path[j], small[j]], tw, k.rubber, m)
            a, b = Vector(path[i]), Vector(path[j])
            for q in range(int((b - a).length / 0.024)):
                p = a.lerp(b, (q + 0.5) / max(1, int((b - a).length / 0.024)))
                c.box((p.x, s * ty, p.y), (0.010, tw, 0.007), k.rubber, bevel=0)
        c.box((0, s * (ty - tw / 2 - 0.003), r + 0.012), (2 * L * 0.9, 0.004, r), k.plate)
        c.box((-0.01, s * ty, 2 * r + up + 0.018), (2 * L + 0.03, tw + 0.014, 0.004), k.trim)
    z0, z1 = k.u(0.04, 0.05), 2 * r + up + k.u(0.05, 0.07)
    c.loft([[(a, b, z) for a, b in ((x1, -y), (x1, y), (-x1, y), (-x1, -y))] for x1, z in ((L * 0.9, z0), (L * 1.12, z0 + 0.05), (L * 1.05, z1))], k.body)
    c.box((0, 0, z1 + 0.002), (2 * L, 2 * y, 0.005), k.plate)
    side = tw + 0.016
    zs = 2 * r + up + 0.018 + 0.075 + k.u(0.004, 0.015)
    for s in (-1, 1):
        c.box((0, s * (y + side / 2), zs - 0.058), (0.11, side, 0.012), k.rail)
    zf = max(zs - 0.09, k.u(0.12, 0.15))
    k.mount(0, L * 1.12 + 0.052, zf, 0.06, width=0.2)
    k.mount(2, L * 1.12 + 0.052, zf, 0.06, width=0.2)
    for i in (1, 3):
        k.mount(i, y + side + 0.046, zs, 0.050, width=0.16)
    y_, _ = k.turret(k.u(-0.03, 0.03), z1 + 0.004, k.u(0.95, 1.15), dip=0.08)
    k.indicator(y_, (k.tail[0], 0, 0.14), 0.20)


def d_lifter(k):
    """Engineer: a square rail base with a mast, a jointed arm and a claw instead of a launcher."""
    c, r, w = k.chassis, k.u(0.068, 0.078), 0.045
    x, y, size = k.u(0.19, 0.212), k.u(0.15, 0.172), 0.02
    z0, z1 = k.u(0.075, 0.09), k.u(0.16, 0.20)
    rail_frame(k, x, y, z0, z1, size)
    c.box((0, 0, z1 + 0.012), (2 * x, 2 * y, 0.005), k.plate)
    k.cables(c, (-x * 0.8, -y * 0.8, z0, x * 0.8, y * 0.8, z1), 6)
    k.battery(c, (-x * 0.4, 0, z0 + 0.05))
    four_wheels(k, k.u(0.34, 0.37), 2 * (y + w / 2 + 0.01), r, w, 'mecanum', k.rng.choice((None, 1.0)), 0.3)
    box_mounts(k, x, y, k.u(0.14, 0.18), (k.u(0.05, 0.06), w + 0.01 + k.u(0.0, 0.03)))
    top, h, mx = z1 + 0.0145, k.u(0.20, 0.34), -x * k.u(0.3, 0.7)
    for s in (-1, 1):
        c.beam((mx, s * 0.085, top), (mx, s * 0.085, top + h), k.rail, 0.02, k.slot())
        c.beam((mx - 0.09, s * 0.085, top + 0.01), (mx, s * 0.085, top + h * 0.5), k.rail, 0.014)
    c.beam((mx, -0.085, top + h), (mx, 0.085, top + h), k.rail, 0.02, k.slot())
    k.indicator(c, (mx, 0, top + h + 0.05), 0.20)
    k.referee(c, mx - 0.05, 0.03, top, math.pi)
    k.yaw = k.joint('bot-yaw', k.root, at(mx + 0.045, 0, top + h * k.u(0.45, 0.85), rz=k.u(-0.9, 0.9)))
    a = k.part('bot-turret', k.yaw)
    l1, l2 = k.u(0.12, 0.18), k.u(0.10, 0.15)
    a.box((-0.02, 0, 0), (0.05, 0.12, 0.07), k.body)
    a.cyl((0.01, 0, 0), 0.032, 0.07, k.dark)
    k.pitch = k.joint('bot-pitch', k.yaw, at(0.01, 0, 0, ry=k.u(-0.9, 0.2)))
    g = k.part('bot-launcher', k.pitch)
    for s in (-1, 1):
        g.prism([(-0.02, -0.022), (l1, -0.016), (l1, 0.016), (-0.02, 0.022)], 0.005, k.plate, at(y=s * 0.03 + 0.0025) @ XZ)
    g.cyl((l1, 0, 0), 0.024, 0.075, k.dark, 'y')
    g.here = at(l1, 0, 0, ry=k.u(0.3, 1.5))
    g.box((l2 / 2, 0, 0), (l2, 0.04, 0.035), k.trim)
    g.cyl((l2 + 0.01, 0, 0), 0.022, 0.03, k.dark, 'x')
    g.box((l2 + 0.03, 0, 0), (0.014, 0.12, 0.03), k.metal)
    jaw = k.u(0.02, 0.05)
    for s in (-1, 1):
        g.box((l2 + 0.07, s * jaw, 0), (0.08, 0.010, 0.028), k.metal)
        g.box((l2 + 0.085, s * (jaw - 0.008), 0), (0.045, 0.007, 0.03), k.foam)
    if k.rng.random() < 0.5:  # a cargo box on deck
        q = k.u(0.08, 0.13)
        c.box((x * 0.45, k.u(-0.05, 0.05), top + q / 2), (q, q, q), k.rng.choice(k.pool['shell'] + k.pool['metal']))


def d_boxy(k):
    """The older box-shaped robot with real wheels, bumper ring, hatches and turret."""
    c, r, w = k.chassis, k.u(0.058, 0.076), 0.045
    x, y = k.u(0.185, 0.212), k.u(0.150, 0.175)
    z0, z1 = k.u(0.06, 0.09), k.u(0.18, 0.25)
    c.box((0, 0, (z0 + z1) / 2), (2 * x, 2 * y, z1 - z0), k.body, bevel=0.008)
    for s in (-1, 1):
        c.beam((-x * 0.95, s * (y - 0.012), z1 + 0.01), (x * 0.95, s * (y - 0.012), z1 + 0.01), k.rail, 0.02, k.slot())
        for q in (-1, 1):
            c.box((q * x * 0.62, s * y, z1 - 0.035), (0.06, 0.004, 0.03), k.dark)
            c.box((s * x, q * y * 0.72, z1 - 0.035), (0.004, 0.05, 0.03), k.trim)
    four_wheels(k, k.u(0.325, 0.355), 2 * (y + w / 2 + 0.008), r, w, k.rng.choice(('mecanum', 'tyre', 'omni')), k.rng.choice((None, 1.0)), k.rng.choice((0, 0.4)))
    box_mounts(k, x, y, k.u(0.14, 0.20), (k.u(0.048, 0.06), w + 0.008 + k.u(0.0, 0.025)), width=k.u(0.18, 0.34))
    k.electronics(c, -x * 0.6, 0, z1, 0.05, y * 0.6)
    y_, _ = k.turret(k.u(-0.03, 0.03), z1, k.u(0.95, 1.15))
    k.indicator(y_, (k.tail[0], 0, 0.14), 0.20)


def d_gantry(k):
    """The older rail robot: bare silver frame, loose wiring, an open gantry and a hopper on top."""
    c, r, w = k.chassis, k.u(0.065, 0.08), 0.05
    k.rail = k.pool['metal'][0]
    x, y, size = k.u(0.19, 0.212), k.u(0.145, 0.170), 0.024
    z0, z1 = k.u(0.075, 0.10), k.u(0.20, 0.25)
    rail_frame(k, x, y, z0, z1, size)
    c.box((0, 0, z0 - 0.014), (2 * x - 0.03, 2 * y - 0.03, 0.004), k.plate)
    k.battery(c, (k.u(-0.06, 0.06), 0, z0 + 0.03), k.u(-0.5, 0.5))
    k.electronics(c, 0.1, 0, z0 - 0.012, 0.07, 0.1)
    k.electronics(c, -0.12, 0, z0 - 0.012, 0.05, 0.1)
    k.cables(c, (-x * 0.8, -y * 0.8, z0, x * 0.8, y * 0.8, z1 + 0.02), k.rng.randint(7, 12))
    four_wheels(k, k.u(0.33, 0.37), 2 * (y + w / 2 + 0.01), r, w, 'mecanum')
    box_mounts(k, x, y, k.u(0.16, 0.20), (k.u(0.05, 0.065), w + 0.01 + k.u(0.0, 0.03)), width=k.u(0.2, 0.34), style='bar')
    for s in (-1, 1):
        c.beam((s * 0.07, -y + 0.02, z1), (s * 0.07, y - 0.02, z1), k.rail, size, k.slot())
    c.box((0, 0, z1 + size / 2 + 0.002), (0.19, 0.19, 0.005), k.plate)
    y_, _ = k.turret(0, z1 + size / 2 + 0.004, k.u(0.95, 1.1), 'plates', hopper='top', lift=k.u(0, 0.04))
    k.mast(c, -x + 0.02, 0, z1 + size / 2, k.u(0.12, 0.2), 0.24)


DESIGNS = {
    'rail': (d_rail, 'standard'), 'plates': (d_plates, 'standard'), 'omni': (d_omni_standard, 'standard'), 'shell': (d_shell, 'standard'),
    'balance': (d_balance, 'standard'), 'boxy': (d_boxy, 'standard'), 'gantry': (d_gantry, 'standard'), 'scout': (d_scout, 'light'), 'crawler': (d_crawler, 'light'),
    'hero': (d_hero, 'hero'), 'hero_ring': (d_hero_ring, 'hero'), 'swerve': (d_swerve, 'sentry'), 'diamond': (d_diamond, 'sentry'), 'lifter': (d_lifter, 'engineer'),
    'sentry_cad': (None, 'sentry'),  # our own CAD, built by render_armor.py
}
HELD_OUT = ('diamond', 'hero_ring')  # never in a training profile
GROUPS = {'known': [n for n in DESIGNS if n not in HELD_OUT], 'new': list(HELD_OUT)}


def solid(root, skip=()):
    """(BVH, vertices as an array) of a robot's own meshes in its frame: no panels, nor objects named like `skip`."""
    bpy.context.view_layer.update()
    inv, points, faces, base = root.matrix_world.inverted(), [], [], 0
    for o in root.children_recursive:
        if o.type != 'MESH' or o.parent.name.startswith('panel') or skip and o.name.startswith(skip):
            continue
        me, m = o.data, np.array(inv @ o.matrix_world)
        me.calc_loop_triangles()
        co, tri = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.loop_triangles) * 3, np.int32)
        me.vertices.foreach_get('co', co)
        me.loop_triangles.foreach_get('vertices', tri)
        points.append(co.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3])
        faces.append(tri.reshape(-1, 3) + base)
        base += len(me.vertices)
    points, faces = np.concatenate(points), np.concatenate(faces)
    return BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True), points


def build(design, root, rng, color, lit, lamp, screen, small_lamps):
    """Build a kit design under `root`; returns (mounts, yaw joint, pitch joint)."""
    for _ in range(8):
        k = Kit(root, rng, color, lit, lamp)
        k.screen, k.small_lamps, k.hole = screen, small_lamps, rng.randrange(3)
        DESIGNS[design][0](k)
        for p in k.parts:
            p.done()
        k.mounts.sort(key=lambda m: SIDES.index(m['side']))
        body = solid(root, ('bot-launcher',))[1]
        for _ in range(7):  # a launcher or arm stops before it reaches a panel, whatever its heading
            bad = check(k.mounts, solid(root)[0], body)
            if not any('blocked' in b or 'cuts' in b for b in bad):
                break
            k.pitch.matrix_basis = k.pitch.matrix_basis @ Matrix.Rotation(-0.12, 4, 'Y')
        if not bad:
            return k.mounts, k.yaw, k.pitch
        for o in root.children_recursive:
            bpy.data.objects.remove(o, do_unlink=True)
    raise RuntimeError(f'{design}: {bad}')


# --- Rule check ------------------------------------------------------------
def check(mounts, tree, points):
    """Broken limits of a finished robot as text. tree: BVH of everything but panels; points: vertices without the launcher."""
    bad = []
    low = [m['xyz'][2] - PANEL_H / 2 * math.cos(m['rpy'][1]) for m in mounts]
    if max(low) - min(low) > 0.1001:
        bad.append(f'lower edges {max(low) - min(low):.3f} m apart')
    if max(low) > 0.40 or min(low) < 0.02:
        bad.append(f'lower edge at {min(low):.3f} to {max(low):.3f} m')
    floor, high = points.min(0), points.max(0)
    long_arms = max(math.hypot(*m['xyz'][:2]) for m in mounts) > 0.265  # arms that fold in for the 0.60 m start size
    for i, lim in enumerate((0.80, 0.80, 0.80) if long_arms else (0.60, 0.60, 0.80)):
        lo = 0.0 if i == 2 else floor[i]
        if high[i] - lo > lim + 0.02:
            bad.append(f'{"xyz"[i]} size {high[i] - lo:.3f} m')
    if floor[2] < -0.004:
        bad.append(f'{floor[2]:.3f} m under the floor')
    for m in mounts:
        frame = Matrix.Translation(m['xyz']) @ Matrix.Rotation(m['rpy'][2], 4, 'Z') @ Matrix.Rotation(m['rpy'][1], 4, 'Y')
        rot, hits, n = frame.to_3x3(), 0, 0
        for y in (-0.066, 0.0, 0.066):
            for z in (-0.058, 0.0, 0.058):
                for az in (-54, -30, 0, 30, 54):
                    for up in (-13, 10, 29):
                        a, e = math.radians(az), math.radians(up)
                        d = rot @ Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)))
                        n += 1
                        hits += tree.ray_cast(frame @ Vector((0.006, y, z)), d, 1.0)[0] is not None
        if hits:
            bad.append(f'{m["side"]}: {hits} of {n} sight lines blocked')
        # Nothing but the support may reach into the module's own box.
        for y in [-0.070 + 0.014 * i for i in range(11)]:
            a, b = frame @ Vector((-0.017, y, -0.062)), frame @ Vector((-0.017, y, 0.066))
            if tree.ray_cast(a, (b - a).normalized(), (b - a).length)[0] is not None:
                bad.append(f'{m["side"]}: a part cuts the panel at y {y:.3f}')
                break
        nose = (points[:, 0] * math.cos(m['rpy'][2]) + points[:, 1] * math.sin(m['rpy'][2])).max()
        edge = math.hypot(*m['xyz'][:2]) + PANEL_H / 2 * math.sin(-m['rpy'][1])
        if nose < edge:
            bad.append(f'{m["side"]}: panel sticks out {edge - nose:.3f} m past every bumper')
    return bad
