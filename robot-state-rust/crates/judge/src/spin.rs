//! Keep the reported spin unless ten recent headings contradict it beyond their scatter. `spin_gate.py`.
use crate::{before, Keep, Rows, Seen, INV, SETTLED, SLOTS, SPIN};
use std::f64::consts::{FRAC_PI_2, TAU};

/// Headings in a quarter turn, and spins from -TOP to TOP in steps of STEP, rad/s.
const HEADINGS: usize = 48;
const STEP: f32 = 0.5;
const TOP: f32 = 16.0;
const SPINS: usize = 65;
/// Share of pictures in which the spin changes, and by about how much, rad/s.
const CHANGES: f32 = 0.1;
const WIDE: f32 = 4.0;
/// rad, of a heading, beside the network's own doubt
const NOISE: f32 = 0.06;
/// Share of headings that say nothing.
const LOST: f32 = 0.03;
/// Chance that a new robot doesn't spin.
const STILL: f32 = 0.5;
const COS: usize = 9;
const SIN: usize = 10;
const DOUBT: usize = INV + 9;

type Grid = [[f32; SPINS]; HEADINGS];

/// How likely each heading and spin is, for each robot.
struct Posterior {
    spins: [f32; SPINS],
    /// `[from][to]`
    moves: [[f32; SPINS]; SPINS],
    fresh: Grid,
    chance: Vec<Grid>,
    count: [f32; SLOTS],
    /// The camera's own turn since the clip began, rad.
    turned: f64,
}

impl Posterior {
    fn new() -> Self {
        let spins: [f32; SPINS] = std::array::from_fn(|i| -TOP + STEP * i as f32);
        let wide = |a: usize, b: usize| (-0.5 * ((spins[a] - spins[b]) / WIDE).powi(2)).exp();
        let moves = std::array::from_fn(|from| {
            let all: f32 = (0..SPINS).map(|to| wide(to, from)).sum();
            std::array::from_fn(|to| {
                CHANGES * wide(to, from) / all + if to == from { 1.0 - CHANGES } else { 0.0 }
            })
        });
        let prior = std::array::from_fn(|i| if i == SPINS / 2 { STILL } else { (1.0 - STILL) / (SPINS - 1) as f32 } / HEADINGS as f32);
        Self {
            spins,
            moves,
            fresh: [prior; HEADINGS],
            chance: vec![[prior; HEADINGS]; SLOTS],
            count: [0.0; SLOTS],
            turned: 0.0,
        }
    }

    /// What turns each spin's headings by that spin for dt, without rounding to the grid: `[steps][spin]`.
    fn turns(&self, dt: f32) -> Grid {
        std::array::from_fn(|m| {
            std::array::from_fn(|s| {
                let by = 4.0 * self.spins[s] as f64 * dt as f64;
                let at = TAU * m as f64 / HEADINGS as f64 - by;
                let half = HEADINGS / 2;
                let waves: f64 = (1..half).map(|k| (k as f64 * at).cos()).sum();
                let last = (half as f64 * by).cos() * if m % 2 == 0 { 1.0 } else { -1.0 };
                ((1.0 + 2.0 * waves + last) / HEADINGS as f64) as f32
            })
        })
    }

    /// The spin of each row.
    fn step(&mut self, rows: &Rows, keep: &Keep, s: &Seen) -> [f32; SLOTS] {
        self.turned -= (s.ego[1] as f64).atan2(s.ego[0] as f64);
        let turns = self.turns(s.dt);
        let (old_chance, old_count) = (std::mem::take(&mut self.chance), self.count);
        let mut spins = [0.0; SLOTS];
        for i in 0..SLOTS {
            let (old, from) = before(keep[i]);
            let mut chance = if old {
                self.moved(&old_chance[from], &turns)
            } else {
                self.fresh
            };
            let row = &rows[i];
            let seen = row[SIN].atan2(row[COS]) + (4.0 * self.turned) as f32;
            let sure = 1.0 / (16.0 * (NOISE * NOISE + (2.0 * row[DOUBT]).exp()));
            let mut all = 0.0;
            for (h, line) in chance.iter_mut().enumerate() {
                let off = (h as f32 * std::f32::consts::TAU / HEADINGS as f32 - seen).cos() - 1.0;
                let fits = ((1.0 - LOST) * (sure * off).exp() * (1.0 + sure).sqrt() + LOST).sqrt();
                line.iter_mut().for_each(|v| *v *= fits);
                all += line.iter().sum::<f32>();
            }
            let all = all.max(1e-30);
            chance.iter_mut().flatten().for_each(|v| *v /= all);
            self.count[i] = if old { old_count[from] } else { 0.0 } + 1.0;
            spins[i] = if self.count[i] >= SETTLED {
                self.middle(&chance)
            } else {
                row[SPIN]
            };
            self.chance.push(chance);
        }
        spins
    }

    fn moved(&self, was: &Grid, turns: &Grid) -> Grid {
        let mut out = [[0.0; SPINS]; HEADINGS];
        for (to, line) in out.iter_mut().enumerate() {
            let mut turned = [0.0f32; SPINS];
            for (from, was) in was.iter().enumerate() {
                let by = &turns[(to + HEADINGS - from) % HEADINGS];
                for ((t, w), b) in turned.iter_mut().zip(was).zip(by) {
                    *t += w * b;
                }
            }
            for (t, moves) in turned.iter().zip(&self.moves) {
                let t = t.max(0.0);
                line.iter_mut().zip(moves).for_each(|(l, m)| *l += t * m);
            }
        }
        out
    }

    /// The median spin; 0 within a step of it.
    fn middle(&self, chance: &Grid) -> f32 {
        let mut below = 0.0;
        for s in 0..SPINS {
            let part: f32 = chance.iter().map(|line| line[s]).sum();
            below += part;
            if below >= 0.5 || s == SPINS - 1 {
                let spin = self.spins[s] + STEP * ((0.5 - below + part) / part.max(1e-9) - 0.5);
                return if spin.abs() > STEP { spin } else { 0.0 };
            }
        }
        unreachable!()
    }
}

const WINDOW: usize = 10;
/// rad
const FLOOR: f64 = 0.04;
const DISAGREEMENT: f64 = 6.0;

/// One per clip.
pub struct SpinFilter {
    posterior: Posterior,
    /// s and rad, oldest first
    times: [[f64; WINDOW]; SLOTS],
    headings: [[f64; WINDOW]; SLOTS],
    time: f64,
}

impl Default for SpinFilter {
    fn default() -> Self {
        Self {
            posterior: Posterior::new(),
            times: [[0.0; WINDOW]; SLOTS],
            headings: [[0.0; WINDOW]; SLOTS],
            time: 0.0,
        }
    }
}

/// The list without its first entry, and a new last one.
pub(crate) fn shifted<T: Copy, const N: usize>(v: &[T; N], last: T) -> [T; N] {
    std::array::from_fn(|i| if i + 1 < N { v[i + 1] } else { last })
}

/// Slope of y over t, the spread of t, and what the slope leaves of y, divided by n - 2.
pub(crate) fn fit(t: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let n = t.len() as f64;
    let (mt, my) = (t.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let pairs = || t.iter().zip(y).map(|(t, y)| (t - mt, y - my));
    let weight: f64 = pairs().map(|(t, _)| t * t).sum();
    let slope = pairs().map(|(t, y)| t * y).sum::<f64>() / weight.max(1e-12);
    let left: f64 = pairs().map(|(t, y)| (y - slope * t).powi(2)).sum();
    (slope, weight, left / (n - 2.0))
}

impl SpinFilter {
    /// The rows with new spins.
    pub fn step(&mut self, rows: &Rows, keep: &Keep, s: &Seen) -> Rows {
        let spins = self.posterior.step(rows, keep, s);
        self.time += s.dt as f64;
        let (times, headings) = (self.times, self.headings);
        let mut out = *rows;
        for i in 0..SLOTS {
            let from = before(keep[i]).1;
            let heading =
                (rows[i][SIN] as f64).atan2(rows[i][COS] as f64) / 4.0 + self.posterior.turned;
            self.times[i] = shifted(&times[from], self.time);
            self.headings[i] = shifted(&headings[from], heading);
            let mut y = [0.0; WINDOW];
            for k in 1..WINDOW {
                let d = self.headings[i][k] - self.headings[i][k - 1];
                y[k] = y[k - 1] + d - FRAC_PI_2 * (d / FRAC_PI_2).round_ties_even();
            }
            let (rate, weight, scatter) = fit(&self.times[i], &y);
            let line = rows[i][SPIN] as f64;
            if self.posterior.count[i] >= WINDOW as f32
                && (rate - line).powi(2) * weight > DISAGREEMENT.powi(2) * (scatter + FLOOR * FLOOR)
            {
                out[i][SPIN] = spins[i];
            }
        }
        out
    }
}
