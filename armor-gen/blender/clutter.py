"""Ordinary things that are no robots, as plain parts, for clips with `clutter`. No Blender here: see `clutter_station` in render_armor.py.

A thing stands at the origin with its front towards -y. `boxes` are (centre, size, role), `rods` (from, to, radius, role), `tones` gives each
role (colour, roughness, metallic), `faces` are fronts for stickers and labels: (y, x0, x1, z0, z1)."""
import colorsys
import math

# Checks get machines and furniture of their own, which training never shows.
KINDS = dict(
    train=('locker', 'cart', 'press', 'chair', 'drums', 'reel', 'cooler', 'sawhorse'),
    check=('printer', 'ladder', 'tripod', 'wheelie', 'suitcase', 'fan', 'pallets', 'coats', 'lathe'))


def tone(rng, vivid=0.3):
    """Mostly greys and browns, some strong colours."""
    roll = rng.random()
    if roll < vivid:
        return colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.55, 0.97), rng.uniform(0.15, 0.85))
    if roll < vivid + 0.15:
        v = rng.uniform(0.15, 0.6)
        return v, v * rng.uniform(0.6, 0.8), v * rng.uniform(0.3, 0.55)
    v = math.exp(rng.uniform(math.log(0.01), math.log(0.8)))
    return tuple(v * rng.uniform(0.9, 1.1) for _ in range(3))


class Thing:
    def __init__(self, rng, vivid=0.3):
        self.boxes, self.rods, self.faces = [], [], []
        metal = rng.uniform(0.3, 0.75)
        self.tones = dict(body=(tone(rng, vivid), rng.uniform(0.25, 0.85), 0.0), trim=(tone(rng, 0.25), rng.uniform(0.3, 0.8), 0.0),
                          dark=((0.015, 0.015, 0.017), rng.uniform(0.4, 0.9), 0.0), metal=((metal, metal, metal * 1.03), rng.uniform(0.2, 0.5), 0.9))

    def box(self, x, y, z, w, d, h, role='body'):
        self.boxes.append(((x, y, z), (w, d, h), role))

    def rod(self, p, q, radius, role='metal'):
        self.rods.append((p, q, radius, role))

    def size(self):
        """Width, depth and height it needs around the origin."""
        lo, hi = [0.0] * 3, [0.0] * 3
        for centre, size, _ in self.boxes:
            for i in range(3):
                lo[i], hi[i] = min(lo[i], centre[i] - size[i] / 2), max(hi[i], centre[i] + size[i] / 2)
        for p, q, r, _ in self.rods:
            for i in range(3):
                lo[i], hi[i] = min(lo[i], p[i] - r, q[i] - r), max(hi[i], p[i] + r, q[i] + r)
        return 2 * max(-lo[0], hi[0]), 2 * max(-lo[1], hi[1]), hi[2]


def wheels(t, w, d, r):
    for x in (-1, 1):
        for y in (-1, 1):
            t.rod((x * w / 2 - 0.02, y * d / 2, r), (x * w / 2 + 0.02, y * d / 2, r), r, 'dark')


def locker(rng, t):
    w, d, h, n = rng.uniform(0.4, 1.1), rng.uniform(0.35, 0.6), rng.uniform(1.1, 2.1), rng.randint(1, 3)
    t.box(0, 0, h / 2, w, d, h)
    for i in range(n):
        x, dw = -w / 2 + w * (i + 0.5) / n, w / n - 0.02
        t.box(x, -d / 2 - 0.006, h / 2, dw, 0.012, h - 0.06, 'trim' if rng.random() < 0.4 else 'body')
        t.box(x + dw * 0.36, -d / 2 - 0.025, h * rng.uniform(0.45, 0.6), 0.02, 0.03, rng.uniform(0.08, 0.3), 'metal')
        for k in range(rng.choice((0, 3, 5))):
            t.box(x, -d / 2 - 0.014, h * 0.88 - 0.035 * k, dw * 0.5, 0.004, 0.012, 'dark')
        t.faces.append((-d / 2 - 0.0125, x - dw * 0.42, x + dw * 0.2, h * 0.15, h * 0.75))


def cart(rng, t):
    w, d, h, n = rng.uniform(0.5, 0.95), rng.uniform(0.35, 0.55), rng.uniform(0.7, 1.05), rng.randint(2, 3)
    wheels(t, w * 0.85, d * 0.8, 0.06)
    for x in (-1, 1):
        for y in (-1, 1):
            t.rod((x * (w / 2 - 0.02), y * (d / 2 - 0.02), 0.1), (x * (w / 2 - 0.02), y * (d / 2 - 0.02), h), 0.014)
    for i in range(n):
        z = 0.14 + (h - 0.16) * i / (n - 1)
        t.box(0, 0, z, w, d, 0.02)
        t.box(0, -d / 2, z + 0.03, w, 0.012, 0.07)
        x = -w / 2 + 0.05
        while x < w / 2 - 0.18:
            bw, bh = rng.uniform(0.08, 0.22), rng.uniform(0.06, 0.26)
            if rng.random() < 0.7:
                t.box(x + bw / 2, rng.uniform(-0.04, 0.04), z + 0.01 + bh / 2, bw, rng.uniform(0.1, d * 0.7), bh, rng.choice(('trim', 'body', 'dark', 'metal')))
            x += bw + rng.uniform(0.01, 0.1)
    t.rod((w / 2 + 0.07, -d / 2 + 0.04, h), (w / 2 + 0.07, d / 2 - 0.04, h), 0.014)


def press(rng, t):
    foot = rng.choice((0.0, rng.uniform(0.4, 0.8)))
    if foot:
        t.box(0, 0, foot / 2, 0.55, 0.5, foot, 'trim')
        t.faces.append((-0.2505, -0.24, 0.24, 0.05, foot - 0.03))
    h, r = rng.uniform(0.8, 1.2), rng.uniform(0.03, 0.05)
    t.box(0, 0, foot + 0.03, 0.4, 0.48, 0.06)
    t.rod((0, 0.14, foot), (0, 0.14, foot + h), r)
    z = foot + h * rng.uniform(0.3, 0.5)
    t.rod((0, -0.04, z), (0, -0.04, z + 0.03), rng.uniform(0.13, 0.2))
    t.box(0, 0.08, z - 0.03, 0.08, 0.16, 0.06)
    w, d, hh = rng.uniform(0.2, 0.34), rng.uniform(0.45, 0.6), rng.uniform(0.2, 0.34)
    t.box(0, 0, foot + h - hh / 2 + 0.05, w, d, hh)
    t.faces.append((-d / 2 - 0.0005, -w / 2 + 0.01, w / 2 - 0.01, foot + h - hh + 0.06, foot + h + 0.04))
    t.rod((0, -0.08, foot + h - hh - 0.1), (0, -0.08, foot + h - hh + 0.06), 0.022)
    hub = (w / 2 + 0.05, -0.05, foot + h - hh * 0.6)
    t.rod((w / 2, *hub[1:]), hub, 0.03)
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.4
        t.rod(hub, (hub[0], hub[1] + 0.16 * math.cos(a), hub[2] + 0.16 * math.sin(a)), 0.007)
    t.rod((0, 0.2, foot + h + 0.05), (0, 0.2, foot + h + 0.2), 0.08, 'dark')


def chair(rng, t):
    w, z, back = rng.uniform(0.4, 0.52), rng.uniform(0.4, 0.52), rng.uniform(0.35, 0.6)
    t.box(0, 0, z, w, w, rng.uniform(0.03, 0.09))
    t.box(0, w / 2, z + 0.1 + back / 2, w * 0.9, 0.04, back)
    if rng.random() < 0.5:
        t.rod((0, 0, 0.1), (0, 0, z), 0.025)
        for k in range(5):
            a = 2 * math.pi * k / 5
            t.rod((0, 0, 0.1), (0.28 * math.cos(a), 0.28 * math.sin(a), 0.07), 0.018, 'dark')
            t.rod((0.28 * math.cos(a) - 0.015, 0.28 * math.sin(a), 0.03), (0.28 * math.cos(a) + 0.015, 0.28 * math.sin(a), 0.03), 0.03, 'dark')
    else:
        for x in (-1, 1):
            for y in (-1, 1):
                t.rod((x * w * 0.46, y * w * 0.48, 0), (x * w * 0.44, y * w * 0.44, z), 0.013)
    for x in (-1, 1):
        t.rod((x * w * 0.4, w / 2 + 0.02, z), (x * w * 0.4, w / 2 + 0.02, z + 0.1 + back), 0.012)


def drums(rng, t):
    n, r, h = rng.randint(1, 3), rng.uniform(0.09, 0.28), rng.uniform(0.45, 1.5)
    for i in range(n):
        x, hh = (i - (n - 1) / 2) * (2 * r + 0.03), h * rng.uniform(0.85, 1.0)
        t.rod((x, 0, 0), (x, 0, hh), r, rng.choice(('body', 'body', 'trim')))
        for k in (0.03, 0.35, 0.68, 0.98):
            t.rod((x, 0, hh * k - 0.008), (x, 0, hh * k + 0.008), r + 0.008, 'metal' if r < 0.15 else 'body')
        if r < 0.15:
            t.rod((x, 0, hh), (x, 0, hh + 0.1), r * 0.35)
        t.box(x, -r - 0.004, hh * 0.55, r * 0.7, 0.012, r * 0.7, 'trim')
        t.faces.append((-r - 0.0105, x - r * 0.33, x + r * 0.33, hh * 0.55 - r * 0.33, hh * 0.55 + r * 0.33))


def reel(rng, t):
    """A cable drum on its side or standing, with cable on it."""
    r, w = rng.uniform(0.15, 0.45), rng.uniform(0.15, 0.4)
    flat = rng.random() < 0.3
    at = (lambda s: (0, 0, s + w / 2 + 0.02)) if flat else (lambda s: (0, s, r))
    for p in (-1, 1):
        t.rod(at(p * w / 2 - 0.012), at(p * w / 2 + 0.012), r)
        t.rod(at(p * (w / 2 + 0.013) - 0.002), at(p * (w / 2 + 0.013) + 0.002), r * rng.uniform(0.1, 0.35), 'dark')
    full, n = r * rng.uniform(0.5, 0.9), 6
    for i in range(n):
        t.rod(at(-w / 2 + w * i / n), at(-w / 2 + w * (i + 0.9) / n), full * rng.uniform(0.97, 1.0), 'trim')


def cooler(rng, t):
    w, h = rng.uniform(0.28, 0.4), rng.uniform(0.8, 1.05)
    t.box(0, 0, h / 2, w, w, h)
    t.box(0, -w / 2 - 0.004, h * 0.72, w * 0.8, 0.01, h * 0.22, 'trim')
    for x in (-0.06, 0.06):
        t.box(x, -w / 2 - 0.03, h * 0.76, 0.025, 0.05, 0.03, rng.choice(('dark', 'trim')))
    t.rod((0, 0, h), (0, 0, h + 0.05), w * 0.2, 'trim')
    t.rod((0, 0, h + 0.05), (0, 0, h + 0.36), w * 0.42, 'trim')
    t.faces.append((-w / 2 - 0.0005, -w * 0.42, w * 0.42, h * 0.1, h * 0.55))


def sawhorse(rng, t):
    w, h = rng.uniform(0.7, 1.4), rng.uniform(0.5, 0.95)
    for x in (-1, 1):
        for y in (-1, 1):
            t.rod((x * w * 0.46, y * 0.22, 0), (x * w * 0.42, 0, h), 0.018, 'trim')
    n = rng.randint(3, 9)
    for i in range(n):
        t.box(-w / 2 + w * (i + 0.5) / n, 0, h, w / n, 0.06, 0.1, ('body', 'trim')[i % 2])
    for _ in range(rng.randint(0, 2)):
        z = h * rng.uniform(0.3, 0.7)
        t.box(0, -0.1, z, w * 0.9, 0.02, 0.1)


def printer(rng, t):
    w, h, z = rng.uniform(0.35, 0.6), rng.uniform(0.4, 0.65), rng.choice((0.0, rng.uniform(0.45, 0.8)))
    if z:
        t.box(0, 0, z - 0.02, w + 0.3, w + 0.15, 0.04, 'trim')
        for x in (-1, 1):
            for y in (-1, 1):
                t.box(x * (w / 2 + 0.11), y * (w / 2 + 0.03), z / 2 - 0.02, 0.04, 0.04, z - 0.04, 'metal')
    for x in (-1, 1):
        for y in (-1, 1):
            t.box(x * w / 2, y * w / 2, z + h / 2, 0.03, 0.03, h, 'body')
        for q in (0.015, h - 0.015):
            t.box(x * w / 2, 0, z + q, 0.03, w, 0.03, 'body')
            t.box(0, x * w / 2, z + q, w, 0.03, 0.03, 'body')
    lift = rng.uniform(0.15, 0.6) * h
    t.box(0, 0, z + lift, w * 0.8, w * 0.8, 0.012, 'dark')
    t.box(rng.uniform(-0.05, 0.05), 0, z + lift + 0.04, rng.uniform(0.04, 0.12), 0.1, 0.07, 'trim')
    t.box(0, 0, z + h * 0.85, w, 0.03, 0.03, 'metal')
    t.box(rng.uniform(-0.3, 0.3) * w, -0.03, z + h * 0.82, 0.06, 0.07, 0.1, 'dark')
    t.rod((w / 2 + 0.03, 0, z + h * 0.7), (w / 2 + 0.1, 0, z + h * 0.7), 0.1, 'trim')
    t.box(0, -w / 2 - 0.012, z + 0.05, w * 0.5, 0.012, 0.08, 'dark')


def ladder(rng, t):
    h, w, n = rng.uniform(0.9, 2.2), rng.uniform(0.32, 0.45), rng.randint(3, 7)
    for x in (-1, 1):
        t.rod((x * w / 2 * 1.15, -h * 0.2, 0), (x * w / 2 * 0.85, 0, h), 0.018)
        t.rod((x * w / 2 * 1.15, h * 0.2, 0), (x * w / 2 * 0.85, 0, h), 0.014)
    for i in range(1, n + 1):
        q = i / (n + 1)
        t.box(0, -h * 0.2 * (1 - q), h * q, w, 0.08, 0.025, 'trim')
    t.box(0, 0, h, w, 0.22, 0.04, 'body')


def tripod(rng, t):
    h, spread = rng.uniform(0.8, 1.9), rng.uniform(0.25, 0.45)
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.3
        t.rod((spread * math.cos(a), spread * math.sin(a), 0.0), (0, 0, h * 0.55), 0.012, 'dark')
    t.rod((0, 0, h * 0.4), (0, 0, h), 0.014)
    w = rng.uniform(0.1, 0.4)
    t.box(0, 0, h, w, 0.1, w * rng.uniform(0.6, 1.0))
    t.rod((0, -0.05, h), (0, -0.09, h), w * 0.25, rng.choice(('dark', 'trim')))


def wheelie(rng, t):
    w, d, h = rng.uniform(0.42, 0.6), rng.uniform(0.45, 0.65), rng.uniform(0.75, 1.1)
    for i in range(5):
        q = 0.84 + 0.04 * i
        t.box(0, 0, 0.06 + h * (i + 0.5) / 5, w * q, d * q, h / 5)
    t.box(0, 0, h + 0.08, w * 1.04, d * 1.04, 0.05, 'trim')
    t.rod((-w * 0.4, d * 0.55, h), (w * 0.4, d * 0.55, h), 0.015, 'dark')
    for x in (-1, 1):
        t.rod((x * w * 0.38, d * 0.42, 0.1), (x * w * 0.48, d * 0.42, 0.1), 0.1, 'dark')
    t.faces.append((-d / 2 - 0.0005, -w * 0.38, w * 0.38, h * 0.87, h * 1.05))


def suitcase(rng, t):
    w, d, h = rng.uniform(0.32, 0.55), rng.uniform(0.18, 0.3), rng.uniform(0.45, 0.8)
    wheels(t, w * 0.8, d * 0.8, 0.03)
    t.box(0, 0, 0.05 + h / 2, w, d, h)
    n = rng.randint(4, 9)
    for i in range(n):
        t.box(-w * 0.42 + w * 0.84 * i / (n - 1), -d / 2 - 0.004, 0.05 + h / 2, 0.015, 0.01, h * 0.9)
    up = rng.choice((0.02, rng.uniform(0.2, 0.45)))
    for x in (-1, 1):
        t.rod((x * 0.09, d * 0.3, h), (x * 0.09, d * 0.3, 0.05 + h + up), 0.007)
    t.box(0, d * 0.3, 0.06 + h + up, 0.22, 0.03, 0.025, 'dark')


def fan(rng, t):
    r, h = rng.uniform(0.18, 0.35), rng.uniform(0.6, 1.5)
    t.rod((0, 0, 0), (0, 0, 0.03), 0.2, 'dark')
    t.rod((0, 0, 0.03), (0, 0, h), 0.014)
    for k in range(5):
        a = 2 * math.pi * k / 5
        t.rod((0, -0.05, h), (r * 0.9 * math.cos(a), -0.05, h + r * 0.9 * math.sin(a)), 0.035)
    t.rod((0, -0.1, h), (0, 0.1, h), r * 0.2, 'trim')
    n = 24
    for y in (-0.1, 0.0):
        for k in range(n):
            a, b = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
            t.rod((r * math.cos(a), y, h + r * math.sin(a)), (r * math.cos(b), y, h + r * math.sin(b)), 0.006)
            if k % 2 == 0:
                t.rod((0, y, h), (r * math.cos(a), y, h + r * math.sin(a)), 0.002)


def pallets(rng, t):
    w, d, z = rng.uniform(0.7, 1.2), rng.uniform(0.6, 0.8), 0.0
    for _ in range(rng.randint(1, 5)):
        for x in (-0.45, 0.0, 0.45):
            t.box(x * w, 0, z + 0.05, 0.09, d, 0.08, 'trim')
        for i in range(5):
            t.box(0, -d / 2 + d * (i + 0.5) / 5, z + 0.1, w, d / 5 * 0.75, 0.02, 'trim')
        z += 0.115
    for _ in range(rng.randint(0, 3)):
        h = rng.uniform(0.15, 0.4)
        q = rng.uniform(0.7, 0.98)
        t.box(0, 0, z + h / 2, w * q, d * q, h)
        t.faces.append((-d * q / 2 - 0.0005, -w * q * 0.45, w * q * 0.45, z + 0.02, z + h - 0.02))
        z += h


def coats(rng, t):
    h = rng.uniform(1.4, 1.9)
    t.rod((0, 0, 0), (0, 0, h), 0.018)
    t.rod((0, 0, 0), (0, 0, 0.03), 0.2, 'dark')
    for k in range(4):
        a = math.pi / 2 * k + 0.4
        t.rod((0, 0, h - 0.1), (0.14 * math.cos(a), 0.14 * math.sin(a), h), 0.008)
    for i in range(rng.randint(1, 3)):
        role, x, w, long = ('body', 'trim', 'dark')[i], (-0.1, 0.12, 0.0)[i], rng.uniform(0.3, 0.45), rng.uniform(0.55, 0.85)
        y = (-0.09, -0.06, 0.1)[i]
        for k in range(6):
            t.box(x + rng.uniform(-0.01, 0.01), y, h - 0.1 - long * (k + 0.5) / 6, w * (0.75 + 0.05 * k), 0.13 + 0.01 * k, long / 6)
            t.boxes[-1] = (*t.boxes[-1][:2], role)
        for p in (-1, 1):
            t.rod((x + p * w * 0.38, y, h - 0.16), (x + p * w * 0.55, y, h - 0.16 - long * 0.75), 0.05, role)


def lathe(rng, t):
    w, h = rng.uniform(1.0, 1.7), rng.uniform(0.65, 0.85)
    for x in (-1, 1):
        t.box(x * w * 0.38, 0, h / 2, w * 0.2, 0.4, h, 'trim')
        t.faces.append((-0.2005, x * w * 0.38 - w * 0.09, x * w * 0.38 + w * 0.09, 0.05, h - 0.05))
    t.box(0, 0, h + 0.03, w, 0.45, 0.06, 'dark')
    t.box(0, 0, h + 0.12, w * 0.95, 0.18, 0.12)
    t.box(-w * 0.35, 0, h + 0.27, w * 0.22, 0.34, 0.34)
    t.faces.append((-0.1705, -w * 0.45, -w * 0.25, h + 0.12, h + 0.42))
    t.rod((-w * 0.24, 0, h + 0.3), (-w * 0.18, 0, h + 0.3), rng.uniform(0.07, 0.12))
    x = rng.uniform(-0.05, 0.15) * w
    t.box(x, 0, h + 0.22, 0.16, 0.3, 0.1)
    t.rod((x, -0.15, h + 0.2), (x, -0.19, h + 0.2), 0.06)
    t.box(w * 0.38, 0, h + 0.26, 0.14, 0.16, 0.2)
    t.rod((w * 0.2, 0, h + 0.3), (w * 0.4, 0, h + 0.3), 0.025)


def hanging(rng, t):
    """Something that hangs from above, 1 to 2.5 m up: a lamp, a box, a pipe or a coil."""
    z, top = rng.uniform(1.0, 2.4), 3.6
    kind = rng.choice(('lamp', 'box', 'pipe', 'coil'))
    if kind == 'pipe':
        w, r = rng.uniform(1.0, 2.6), rng.uniform(0.04, 0.16)
        t.rod((-w / 2, 0, z), (w / 2, 0, z), r)
        for x in (-0.4, 0.4):
            t.rod((x * w, 0, z), (x * w, 0, top), 0.006)
        return
    t.rod((0, 0, z), (0, 0, top), 0.006, 'dark')
    if kind == 'lamp':
        r = rng.uniform(0.1, 0.28)
        for k in range(5):
            t.rod((0, 0, z + 0.03 * k), (0, 0, z + 0.03 * k + 0.031), r * (1 - 0.18 * k))
    elif kind == 'box':
        w, h = rng.uniform(0.2, 0.7), rng.uniform(0.15, 0.4)
        t.box(0, 0, z + h / 2, w, 0.2, h)
        t.faces.append((-0.1005, -w * 0.45, w * 0.45, z + 0.02, z + h - 0.02))
    else:
        r, n = rng.uniform(0.12, 0.25), 20
        for k in range(n):
            a, b = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
            for y in (-0.02, 0.01, 0.03):
                t.rod((r * math.cos(a), y, z + r * math.sin(a)), (r * math.cos(b), y, z + r * math.sin(b)), 0.012, 'trim')


def thing(rng, kind):
    t = Thing(rng)
    globals()[kind](rng, t)
    return t


def cable(rng, reach=1.6):
    """Points of a cable that lies on the floor, sometimes in loops: (x, y, z)."""
    r = rng.uniform(0.004, 0.014)
    x, y, way, out = 0.0, 0.0, rng.uniform(-math.pi, math.pi), []
    if rng.random() < 0.35:
        for i in range(12 * rng.randint(2, 5)):
            size = 0.16 + 0.05 * math.sin(0.7 * i)
            out.append((size * math.cos(i * math.pi / 6), size * math.sin(i * math.pi / 6), r + 0.0006 * i))
        return r, out
    bend = 0.0
    for _ in range(rng.randint(10, 26)):
        out.append((x, y, r))
        bend = 0.6 * bend + rng.gauss(0, 0.35)
        way += bend
        if math.hypot(x, y) > reach:
            way = math.atan2(-y, -x)
        x, y = x + 0.13 * math.cos(way), y + 0.13 * math.sin(way)
    return r, out
