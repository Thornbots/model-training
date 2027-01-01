"""Smooth paths with exact speed and acceleration, for robots and the camera. Plain Python: no Blender needed."""
import bisect
import math

A_MAX, SPIN_A_MAX = 6.0, 20.0  # m/s^2 and rad/s^2


class Blend:
    """A rate (one or more numbers) that eases between knots; its integral and slope are exact.

    Between knots i and i+1 the rate is V_i + (V_i+1 - V_i) (3u^2 - 2u^3), so the slope is 0 at every knot and at most
    1.5 |dV| / dt. Before the first and after the last knot the rate is constant."""

    def __init__(self, times, rates):
        self.t, self.v = list(times), [tuple(r) for r in rates]
        self.sums = [(0.0,) * len(self.v[0])]
        for i in range(len(self.t) - 1):
            dt = self.t[i + 1] - self.t[i]
            self.sums.append(tuple(s + dt * (a + b) / 2 for s, a, b in zip(self.sums[-1], self.v[i], self.v[i + 1])))

    def at(self, t):
        """(integral since the first knot, rate, slope) as tuples."""
        i = bisect.bisect_right(self.t, t) - 1
        if i < 0 or i >= len(self.t) - 1:
            i = 0 if i < 0 else len(self.t) - 1
            return tuple(s + v * (t - self.t[i]) for s, v in zip(self.sums[i], self.v[i])), self.v[i], (0.0,) * len(self.v[i])
        dt = self.t[i + 1] - self.t[i]
        u = (t - self.t[i]) / dt
        ease, slope, area = u * u * (3 - 2 * u), 6 * u * (1 - u) / dt, u ** 3 - u ** 4 / 2
        pairs = list(zip(self.sums[i], self.v[i], self.v[i + 1]))
        return (tuple(s + dt * (a * u + (b - a) * area) for s, a, b in pairs), tuple(a + (b - a) * ease for _, a, b in pairs),
                tuple((b - a) * slope for _, a, b in pairs))


class Path:
    """Position, heading and their first two derivatives on a plane. Time 0 is at x, y, yaw."""

    def __init__(self, x, y, yaw, drive, spin):
        self.start, self.yaw, self.drive, self.spin = (x, y), yaw, drive, spin
        self.d0, self.s0 = drive.at(0.0)[0], spin.at(0.0)[0]

    def at(self, t):
        d, v, a = self.drive.at(t)
        s, w, wa = self.spin.at(t)
        return dict(x=self.start[0] + d[0] - self.d0[0], y=self.start[1] + d[1] - self.d0[1], yaw=self.yaw + s[0] - self.s0[0], v=v, a=a, w=w[0], wa=wa[0])


def knots(rng, length, draw, limit, steady):
    """Knot times from before 0 to after `length`, and a rate drawn at each; `steady` keeps one rate."""
    rates, times = [draw()], [-rng.uniform(0.0, 0.5)]
    if steady:
        return Blend(times, rates)
    top = rng.uniform(0.35, 0.95) * limit
    while times[-1] < length:
        new = draw() if rng.random() < 0.8 else rates[-1]
        need = 1.5 * math.dist(new, rates[-1]) / top
        times.append(times[-1] + max(need, rng.uniform(0.15, 0.6)))
        rates.append(new)
    return Blend(times, rates)


def drive_kind(rng):
    return rng.choices(('still', 'steady', 'change'), (25, 30, 45))[0]


def drive_rates(rng, length, top=4.0, kind=None):
    """About a quarter stand still, some drive steadily, the rest speed up, brake, turn and reverse."""
    kind = kind or drive_kind(rng)
    if kind == 'still':
        return kind, Blend([0.0], [(0.0, 0.0)])
    speed, heading = top * rng.random() ** 0.8, rng.uniform(-math.pi, math.pi)

    def draw():
        if kind == 'change' and rng.random() < 0.2:
            return 0.0, 0.0
        v, h = speed * rng.uniform(0.3, 1.0), heading + rng.choice((0.0, 0.0, math.pi, rng.uniform(-1.6, 1.6)))
        return v * math.cos(h), v * math.sin(h)
    return kind, knots(rng, length, draw, A_MAX, kind == 'steady')


def spin_rates(rng, length, top=2 * 2 * math.pi):
    kind = rng.choices(('still', 'steady', 'change'), (25, 45, 30))[0]
    if kind == 'still':
        return kind, Blend([0.0], [(0.0,)])
    return kind, knots(rng, length, lambda: (rng.uniform(-top, top),), SPIN_A_MAX, kind == 'steady')
