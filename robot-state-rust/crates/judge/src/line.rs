//! Speed toward and away from us, from the depth picture: a second line, through places at depth's distance. `depth_line.py`.
use crate::{before, Keep, Rows, Seen, INV, MIN_DT, SETTLED, SLOTS};

/// m beside, above or below, and in front of or behind the robot's middle: where its surface is looked for
const SIDE: f32 = 0.25;
const TALL: f32 = 0.12;
const DEEP: f32 = 0.6;
/// Depth pixels: for a distance, and for anything to be there at all.
const ENOUGH: usize = 15;
const SOMETHING: usize = 5;
/// How far in front of the middle the surface is, in mean radii.
const SURFACE: f32 = 0.68;
/// Pictures over which the gap between the two distances is averaged.
const FORGET: f32 = 10.0;
/// Pictures a line reaches back.
const LINE: f32 = 30.0;
/// m, and share of the range: a picture further off a robot's line starts a new one.
const JUMP: f32 = 0.3;
const JUMP_FAR: f32 = 0.04;

pub type Inv = [f32; INV];

fn turned(x: f32, y: f32, c: f32, s: f32) -> (f32, f32) {
    (x * c - y * s, x * s + y * c)
}

fn twice(c: f32, s: f32) -> (f32, f32) {
    (c * c - s * s, 2.0 * s * c)
}

/// Rotated about z by the angle with cosine ego[0] and sine ego[1], then shifted.
pub fn turn_inv(v: &Inv, ego: &[f32; 5]) -> Inv {
    let (c, s) = (ego[0], ego[1]);
    let (c2, s2) = twice(c, s);
    let (c4, s4) = twice(c2, s2);
    let mut o = *v;
    for (at, c, s) in [
        (0, c, s),
        (3, c, s),
        (6, c, s),
        (9, c4, s4),
        (13, c2, s2),
        (15, c2, s2),
    ] {
        (o[at], o[at + 1]) = turned(v[at], v[at + 1], c, s);
    }
    for i in 0..3 {
        o[i] += ego[2 + i];
    }
    o
}

/// Constant velocity and spin for dt seconds.
fn advance(v: &Inv, dt: f32) -> Inv {
    let (c2, s2) = twice((v[11] * dt).cos(), (v[11] * dt).sin());
    let (c4, s4) = twice(c2, s2);
    let mut o = *v;
    for i in 0..3 {
        o[i] = v[i] + v[3 + i] * dt;
    }
    for (at, c, s) in [(9, c4, s4), (13, c2, s2), (15, c2, s2)] {
        (o[at], o[at + 1]) = turned(v[at], v[at + 1], c, s);
    }
    o
}

/// Move a line on by dt and take in this picture. n: pictures in it before. Returns the line and the new n.
pub fn update(line: &Inv, n: f32, inv: &Inv, dt: f32) -> (Inv, f32) {
    let was = advance(line, dt);
    let sum = |f: &dyn Fn(usize) -> f32| (0..3).map(|i| f(i) * f(i)).sum::<f32>();
    let limit = JUMP + JUMP_FAR * sum(&|i| inv[i]).sqrt();
    let n = if sum(&|i| inv[i] - was[i]) > limit * limit {
        1.0
    } else {
        (n + 1.0).min(LINE)
    };
    let more = n > 1.0;
    let (near, fast, mean) = (
        2.0 * (2.0 * n - 1.0) / (n * (n + 1.0)),
        if more { 6.0 / (n * (n + 1.0)) } else { 0.0 },
        1.0 / n,
    );
    let long = |v: &Inv| v[9] * v[9] + v[10] * v[10] + 1e-6;
    let size = (long(&was) * long(inv)).sqrt();
    let sin4 = (inv[10] * was[9] - inv[9] * was[10]) / size;
    let cos4 = (inv[9] * was[9] + inv[10] * was[10]) / size;
    let turn = sin4.atan2(cos4 + if cos4 == 0.0 { 1e-4 } else { 0.0 }) / 4.0;
    let mut o = *inv;
    for i in 0..3 {
        let miss = inv[i] - was[i];
        o[i] = was[i] + near * miss;
        o[3 + i] = if more { was[3 + i] } else { 0.0 } + fast * miss / dt;
    }
    if more {
        let (c, s, norm) = (
            (4.0 * near * turn).cos(),
            (4.0 * near * turn).sin(),
            long(&was).sqrt(),
        );
        (o[9], o[10]) = turned(was[9] / norm, was[10] / norm, c, s);
    }
    o[11] = if more { was[11] } else { 0.0 } + fast * turn / dt;
    for i in 12..INV {
        o[i] = was[i] + mean * (inv[i] - was[i]);
    }
    (o, n)
}

/// Depth's points in level axes.
struct Points([Vec<f32>; 3]);

impl Points {
    fn new(s: &Seen) -> Self {
        let mut p: [Vec<f32>; 3] = Default::default();
        let [fx, fy, cx, cy] = s.cam;
        for (row, line) in s.depth.chunks_exact(480).enumerate() {
            let y = ((row * 2 + 1) as f32 - cy) / fy;
            for (col, &z) in line.iter().enumerate() {
                if z > 0.0 {
                    let (x, y) = (((col * 2 + 1) as f32 - cx) / fx * z, y * z);
                    for (p, r) in p.iter_mut().zip(&s.rot) {
                        p.push(r[0] * x + r[1] * y + r[2] * z);
                    }
                }
            }
        }
        Self(p)
    }

    /// Median level distance around a place, if there are enough, and how many there are.
    fn range(&self, place: &[f32], near: &mut Vec<f32>) -> (Option<f32>, usize) {
        let far = place[0].hypot(place[1]).max(1e-3);
        let (ax, ay) = (place[0] / far, place[1] / far);
        near.clear();
        for ((&x, &y), &z) in self.0[0].iter().zip(&self.0[1]).zip(&self.0[2]) {
            if (z - place[2]).abs() < TALL {
                let (along, side) = (x * ax + y * ay, y * ax - x * ay);
                if side.abs() < SIDE && (along - far).abs() < DEEP {
                    near.push(along);
                }
            }
        }
        let n = near.len();
        let middle =
            (n >= ENOUGH).then(|| *near.select_nth_unstable_by((n - 1) / 2, f32::total_cmp).1);
        (middle, n)
    }
}

/// One per clip. `step` in every picture, in order.
pub struct DepthLine {
    /// A followed robot's first depth starts its line over (v19 and later).
    restart: bool,
    line: [Inv; SLOTS],
    pub count: [f32; SLOTS],
    /// Depth's distance minus the network's, and pictures in that mean.
    gap: [f32; SLOTS],
    seen: [f32; SLOTS],
    /// This picture's rows at depth's distance.
    pub place: [Inv; SLOTS],
    /// Whether depth shows something at each row's distance; all, without any depth.
    pub there: [bool; SLOTS],
}

impl DepthLine {
    pub fn new(restart: bool) -> Self {
        Self {
            restart,
            line: [[0.0; INV]; SLOTS],
            count: [0.0; SLOTS],
            gap: [0.0; SLOTS],
            seen: [0.0; SLOTS],
            place: [[0.0; INV]; SLOTS],
            there: [true; SLOTS],
        }
    }

    /// The rows with new speeds.
    pub fn step(&mut self, rows: &Rows, keep: &Keep, s: &Seen) -> Rows {
        let (points, mut near) = (Points::new(s), vec![]);
        let blind = points.0[0].is_empty();
        let (line, count, gap, seen) = (self.line, self.count, self.gap, self.seen);
        let mut out = *rows;
        for i in 0..SLOTS {
            let inv: Inv = std::array::from_fn(|k| rows[i][k]);
            let (old, from) = before(keep[i]);
            let (gap, seen) = if old {
                (gap[from], seen[from])
            } else {
                (0.0, 0.0)
            };
            let far = inv[0].hypot(inv[1]).max(1e-3);
            let (ax, ay) = (inv[0] / far, inv[1] / far);
            let (surface, n) = points.range(&inv, &mut near);
            let now = surface.map(|v| v + SURFACE * inv[12] - far);
            self.there[i] = n >= SOMETHING || blind;
            let go_on = old && !(self.restart && seen == 0.0 && now.is_some());
            (self.gap[i], self.seen[i]) = match now {
                Some(now) => {
                    let seen = (seen + 1.0).min(FORGET);
                    (gap + (now - gap) / seen, seen)
                }
                None => (gap, seen),
            };
            // Without depth the usual gap is added to the network's distance, so that the switch isn't read as speed.
            let reach = far + now.unwrap_or(self.gap[i]);
            let mut place = inv;
            (place[0], place[1]) = (ax * reach, ay * reach);
            self.place[i] = place;
            let (was, n) = if go_on {
                (turn_inv(&line[from], &s.ego), count[from])
            } else {
                (place, 0.0)
            };
            (self.line[i], self.count[i]) = update(&was, n, &place, s.dt.max(MIN_DT));
            if self.count[i] >= SETTLED {
                let l = &self.line[i];
                let (along, across) = (l[3] * ax + l[4] * ay, inv[3] * -ay + inv[4] * ax);
                (out[i][3], out[i][4]) = (along * ax - across * ay, along * ay + across * ax);
            }
        }
        out
    }
}
