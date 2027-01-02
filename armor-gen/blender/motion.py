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


def open_rates(rng, length, top=4.0):
    """Long fast drives for open floor: a straight line, half of them speeding up or braking, or a steady curve."""
    kind, heading, speed = rng.choice(('line', 'curve')), rng.uniform(-math.pi, math.pi), top * rng.uniform(0.4, 1.0)
    at = lambda v, h: (v * math.cos(h), v * math.sin(h))
    if kind == 'curve':
        turn = rng.choice((-1, 1)) * min(rng.uniform(0.4, 2.2), A_MAX / 1.6 / speed)
        n = int(length / 0.1) + 3
        return kind, Blend([0.1 * (i - 1) for i in range(n)], [at(speed, heading + turn * 0.1 * i) for i in range(n)])
    other = speed if rng.random() < 0.5 else top * rng.uniform(0.2, 1.0)
    start = rng.uniform(0.0, max(0.05, length * 0.5))
    return kind, Blend([start, start + max(0.1, 1.5 * abs(other - speed) / rng.uniform(2.0, A_MAX))], [at(speed, heading), at(other, heading)])


def route(rng, length, place, free, top=4.0, goal=None):
    """Drive from `place` for `length` seconds, steering where free(t, x, y) holds and keeping up speed; None when stuck.

    `goal(t)` may give a point to head for."""
    (x, y), t, h = place, 0.0, rng.uniform(-math.pi, math.pi)
    v = rng.uniform(0.2, 0.7) * top
    v = v * math.cos(h), v * math.sin(h)
    times, rates, places, stuck = [0.0], [v], [place], 0
    while t < length + 0.02:
        best, dt = None, rng.uniform(0.35, 0.75)
        here, way = math.atan2(v[1], v[0]), goal and goal(t)
        for k in range(30):
            speed = 0.0 if k == 29 else top * rng.uniform(0.25, 1.0)
            turn = (math.atan2(way[1] - y, way[0] - x) if way and rng.random() < 0.6 else here) + rng.gauss(0, 0.25 if k < 10 else 0.9)
            new = speed * math.cos(turn), speed * math.sin(turn)
            if 1.5 * math.dist(new, v) / dt > A_MAX:
                continue
            points = [(t + dt * u, x + dt * (v[0] * u + (new[0] - v[0]) * (u ** 3 - u ** 4 / 2)), y + dt * (v[1] * u + (new[1] - v[1]) * (u ** 3 - u ** 4 / 2))) for u in (0.25, 0.5, 0.75, 1.0)]
            end = points[-1]
            brake = 0.75 * speed / A_MAX + 0.1  # it can still stop or turn from there
            points += [(end[0] + brake * u, end[1] + new[0] * brake * u, end[2] + new[1] * brake * u) for u in (0.5, 1.0)]
            if not all(free(*q) for q in points):
                continue
            score = speed + 0.3 * top * rng.random() - (0.6 * math.dist(way, end[1:]) if way else 0.0)
            if best is None or score > best[0]:
                best = score, new, end
        if best is None:  # a dead end: take back some steps
            stuck += 1
            if stuck > 8 + 4 * length:
                return None
            keep = max(1, len(times) - 1 - stuck % 5)
            del times[keep:], rates[keep:], places[keep:]
            t, v, (x, y) = times[-1], rates[-1], places[-1]
            continue
        v, (t, x, y) = best[1], best[2]
        times.append(t)
        rates.append(v)
        places.append((x, y))
    return Blend(times, rates)


def spin_rates(rng, length, top=2 * 2 * math.pi, always=False):
    """`always`: never still, and mostly fast."""
    kind = rng.choices(('still', 'steady', 'change'), (0 if always else 25, 45, 30))[0]
    if kind == 'still':
        return kind, Blend([0.0], [(0.0,)])
    return kind, knots(rng, length, lambda: (rng.choice((-1, 1)) * rng.uniform(0.2 * top, top) if always else rng.uniform(-top, top),), SPIN_A_MAX, kind == 'steady')


def turning_rates(rng, length, top=10.0):
    """A spin that changes again and again, seven times in ten into the other direction; the first change is well inside the clip."""
    rates, hard = [rng.choice((-1, 1)) * rng.uniform(0.2, 1.0) * top], rng.uniform(0.5, 0.97) * SPIN_A_MAX
    middle = rng.uniform(0.25, 0.75) * min(length, 1.5)
    times = []
    while not times or times[-1] < length:
        old = rates[-1]
        new = -math.copysign(rng.uniform(0.2, 1.0) * top, old or rng.choice((-1, 1))) if rng.random() < 0.7 else rng.choice((0.0, math.copysign(rng.uniform(0.1, 1.0) * top, old)))
        span = max(0.15, 1.5 * abs(new - old) / hard)
        start = times[-1] + rng.uniform(0.05, 0.5) if times else middle - span / 2
        times += [start, start + span]
        rates += [new] if len(times) == 2 else [old, new]
    return Blend(times, [(v,) for v in rates])


def away_rates(rng, length, side):
    """Turn rates of a head that looks at its aim, away to `side` until the aim is out of view, and back; long clips repeat it."""
    times, rates = [-0.1], [(0.0,)]
    while times[-1] < length:
        far, limit = rng.uniform(0.9, 1.35), rng.uniform(28.0, 40.0)
        rate = min(rng.uniform(3.5, 6.0), 0.99 * math.sqrt(far * limit / 1.5))
        ease = 1.5 * rate / limit
        swing = far / rate + ease
        left = max(0.1, min(length - max(0.0, times[-1]), 4.0) - 2 * swing)
        rest = rng.uniform(0.1, 0.4) * left, rng.uniform(0.1, 0.5) * left
        for turn, wait in zip((side * rate, -side * rate), rest):
            t = max(0.0, times[-1]) + wait
            times += [t, t + ease, t + swing - ease, t + swing]
            rates += [(0.0,), (turn,), (turn,), (0.0,)]
    return Blend(times, rates)


def stay_rates(rng, length, side):
    """As `away_rates`, but once, and the head stays away for a quarter to half of the clip."""
    far, limit = rng.uniform(1.1, 1.8), rng.uniform(20.0, 40.0)
    rate = min(rng.uniform(2.5, 6.0), 0.99 * math.sqrt(far * limit / 1.5))
    ease = 1.5 * rate / limit
    swing, away = far / rate + ease, rng.uniform(0.25, 0.43) * length
    start = rng.uniform(0.2, 0.8) * (length - away - 2 * swing)
    times, rates = [], []
    for t, turn in ((start, side * rate), (start + swing + away, -side * rate)):
        times += [t, t + ease, t + swing - ease, t + swing]
        rates += [(0.0,), (turn,), (turn,), (0.0,)]
    return Blend(times, rates)


def gone_rates(rng, length, side):
    """Turn rates of a head that looks at its aim, turns away to `side` and never comes back."""
    far, limit = rng.uniform(1.1, 2.2), rng.uniform(15.0, 40.0)
    rate = min(rng.uniform(2.5, 6.0), 0.99 * math.sqrt(far * limit / 1.5))
    ease = 1.5 * rate / limit
    swing, start = far / rate + ease, rng.uniform(0.05, 0.45) * length
    return Blend([start, start + ease, start + swing - ease, start + swing], [(0.0,), (side * rate,), (side * rate,), (0.0,)])


def brisk_rates(rng, length, top=3.0, limit=3.0):
    """Start, stop or reverse along one line, again and again; the first change is in the middle of the first second or so."""
    way, speed, hard = rng.uniform(-math.pi, math.pi), rng.uniform(0.3, 1.0) * top, rng.uniform(0.5, 1.0) * limit
    states = [rng.choice((0.0, speed, speed))]
    while len(states) < 3 + 2 * length:
        new = rng.choice((0.0, speed, -speed))
        if new != states[-1]:
            states.append(new)
    spans = [1.5 * abs(b - a) / hard for a, b in zip(states, states[1:])]
    t = rng.uniform(0.25, 0.75) * min(length, 1.5) - spans[0] / 2
    times, rates = [t], [states[0]]
    for span, new in zip(spans, states[1:]):
        if times[-1] > t:
            times.append(times[-1] + rng.uniform(0.02, 0.4))
            rates.append(rates[-1])
        times.append(times[-1] + span)
        rates.append(new)
    return Blend(times, [(v * math.cos(way), v * math.sin(way)) for v in rates])


def head_rates(rng, length, catch, reverse):
    """(angle beside the aim at the first knot, turn rate) of a head that swings at 1-6 rad/s.

    `catch`: it swings onto its aim, stays a while, looks away and comes back. Otherwise it swings from side to side past
    its aim, with `reverse` without a rest between the swings."""
    side, limit, fastest = rng.choice((-1, 1)), rng.uniform(15.0, 40.0), rng.uniform(2.0, 6.0)
    at = first = side * rng.uniform(0.5, 1.0)
    times, rates = [-rng.uniform(0.0, 0.25)], [(0.0,)]
    while times[-1] < length:
        goal = 0.0 if catch and at else -math.copysign(rng.uniform(0.3, 0.9), at) if at else rng.choice((-1, 1)) * rng.uniform(0.6, 1.1)
        far = abs(goal - at)
        rate = min(rng.uniform(0.6, 1.0) * fastest, math.sqrt(far * limit / 1.5), far / 0.08)
        ease = max(0.08, 1.5 * rate / limit)  # at least 5 pictures: check_record.py compares rates between pictures
        turn = (math.copysign(rate, goal - at),)
        times += [times[-1] + ease, times[-1] + ease + max(1e-6, far / rate - ease), times[-1] + 2 * ease + max(1e-6, far / rate - ease)]
        rates += [turn, turn, (0.0,)]
        at = goal
        rest = rng.uniform(0.4, 1.2) if catch and not at else 0.0 if catch or reverse else rng.uniform(0.05, 0.4)
        if rest:
            times.append(times[-1] + rest)
            rates.append((0.0,))
    return first, Blend(times, rates)


class Roll:
    """Turn of a wheel that rolls without slipping as its robot follows `path`.

    The robot's frame holds the wheel's place (x, y), the unit direction `ahead` in which it rolls for a positive turn about
    its axle, and the direction `grip` in which the ground holds it: `ahead` for plain and omni wheels, along the roller's
    axis for mecanum ones."""

    STEP = 1 / 480

    def __init__(self, path, place, ahead, grip, radius, length):
        self.sums, self.first = [0.0], -0.02
        along = (ahead[0] * grip[0] + ahead[1] * grip[1]) * radius
        for i in range(int((length + 0.04) / self.STEP) + 2):
            q = path.at(self.first + (i + 0.5) * self.STEP)
            c, s = math.cos(q['yaw']), math.sin(q['yaw'])
            vx, vy = q['v'][0] * c + q['v'][1] * s - q['w'] * place[1], -q['v'][0] * s + q['v'][1] * c + q['w'] * place[0]
            self.sums.append(self.sums[-1] + (vx * grip[0] + vy * grip[1]) / along * self.STEP)

    def at(self, t):
        u = max(0.0, min(len(self.sums) - 1.001, (t - self.first) / self.STEP))
        i = int(u)
        return self.sums[i] + (self.sums[i + 1] - self.sums[i]) * (u - i)
