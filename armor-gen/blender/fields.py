"""Floor plans of real fields, from their meshes: where a robot can drive and what it can see. Needs only numpy."""
import math

import numpy as np

CELL = 0.04
STEP = 0.035  # m: lower than this is floor, like cable covers and tape


class Field:
    """Metres in the mesh's own axes, with the driving floor at z = 0."""

    def __init__(self, triangles):
        t = np.asarray(triangles, float).reshape(-1, 3, 3)
        self.low = t[..., :2].min((0, 1)) - 2 * CELL
        w, h = np.ceil((t[..., :2].max((0, 1)) + 2 * CELL - self.low) / CELL).astype(int)
        self.top = np.full((h, w), -1.0)
        for tri in t:
            q = (tri[:, :2] - self.low) / CELL
            a, e, f = q[0], q[1] - q[0], q[2] - q[0]
            det = e[0] * f[1] - f[0] * e[1]
            if abs(det) < 1e-9:  # upright: the faces above it count
                continue
            lo, hi = np.maximum(np.floor(q.min(0)).astype(int), 0), np.minimum(np.ceil(q.max(0)).astype(int) + 1, (w, h))
            x, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
            dx, dy = x + 0.5 - a[0], y + 0.5 - a[1]
            u, v = (dx * f[1] - f[0] * dy) / det, (e[0] * dy - dx * e[1]) / det
            m = (u >= -0.02) & (v >= -0.02) & (u + v <= 1.02)
            z = tri[0, 2] + u * (tri[1, 2] - tri[0, 2]) + v * (tri[2, 2] - tri[0, 2])
            self.top[y[m], x[m]] = np.maximum(self.top[y[m], x[m]], z[m])
        self.blocked = (self.top > STEP) | (self.top < -STEP)
        free = np.pad(~self.blocked, 1)
        rim = self.blocked & (free[:-2, 1:-1] | free[2:, 1:-1] | free[1:-1, :-2] | free[1:-1, 2:])
        self.rim = (np.argwhere(rim)[:, ::-1] + 0.5) * CELL + self.low

    def _cell(self, x, y):
        i, j = int((y - self.low[1]) / CELL), int((x - self.low[0]) / CELL)
        return (i, j) if 0 <= i < self.top.shape[0] and 0 <= j < self.top.shape[1] else None

    def room(self, x, y):
        """Distance to the nearest wall, step or edge; 0 on one."""
        c = self._cell(x, y)
        if c is None or self.blocked[c]:
            return 0.0
        return float(np.hypot(*(self.rim - (x, y)).T).min()) - CELL / 2

    def sees(self, a, b):
        """Whether nothing of the field stands between two points (x, y, z)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = int(math.dist(a[:2], b[:2]) / CELL) + 2
        for p in a + (b - a) * np.linspace(0, 1, n)[:, None]:
            c = self._cell(p[0], p[1])
            if c is not None and self.top[c] > p[2]:
                return False
        return True

    def spot(self, rng, margin):
        for _ in range(4000):
            x, y = (rng.uniform(lo, lo + n * CELL) for lo, n in zip(self.low, self.top.shape[::-1]))
            if self.room(x, y) > margin:
                return x, y
        raise ValueError('no free floor')


class Site:
    """A field laid out around a camera: `eye` stands on free floor and open floor lies `reach` metres along world +y."""

    def __init__(self, name, field, rng, eye, reach):
        self.name, self.field, self.eye = name, field, eye
        best = None
        for _ in range(400):
            p, q = field.spot(rng, 0.7), field.spot(rng, 0.6)
            off = abs(math.dist(p, q) - reach)
            if (best is None or off < best[0]) and field.sees((*p, 0.45), (*q, 0.25)):
                best = off, p, q
                if off < 0.3:
                    break
        _, self.at, goal = best
        self.turn = math.pi / 2 - math.atan2(goal[1] - self.at[1], goal[0] - self.at[0])
        self.c, self.s = math.cos(self.turn), math.sin(self.turn)

    def inward(self, x, y):
        """World to field."""
        x, y = x - self.eye[0], y - self.eye[1]
        return self.at[0] + self.c * x + self.s * y, self.at[1] - self.s * x + self.c * y

    def origin(self):
        """Where the field's own origin lies in the world."""
        x, y = self.at
        return self.eye[0] - self.c * x + self.s * y, self.eye[1] - self.s * x - self.c * y

    def room(self, x, y):
        return self.field.room(*self.inward(x, y))

    def sees(self, a, b):
        return self.field.sees((*self.inward(a[0], a[1]), a[2]), (*self.inward(b[0], b[1]), b[2]))
