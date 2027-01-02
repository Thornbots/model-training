//! Clean rendered depth to what a RealSense D435 gives. `realdepth.py` says why each step is there.
//!
//! PyTorch's order of operations in 32 bit is kept, such as `a / x` being `1 / x * a`, so that rounding falls the same way.

use crate::random::{Numpy, Torch};

const BASELINE: f64 = 0.050;
const TO_COLOUR: f64 = 0.015;
const NEAREST: f32 = 0.175;
const FARTHEST: f32 = 10.0;
const STEP: f32 = 1.0 / 32.0;

/// One camera and scene: what stays the same through a clip.
#[derive(Debug, Clone)]
pub struct Camera {
    seed: u64,
    missing: bool,
    pub late: f64,
    subpixel: f64,
    grain: f64,
    bias: f64,
    thin: bool,
    dark: bool,
    lit: bool,
    edges: f64,
    patches: u32,
    far: f64,
}

impl Camera {
    pub fn draw(r: &mut Numpy, hide: Option<f64>) -> Self {
        // Fields are filled in this order, which is Python's.
        let mut a = Self {
            seed: r.integers(0, 1 << 31) as u64,
            missing: r.random() < hide.unwrap_or(0.0),
            late: r.choice(&[0.0, 0.15, 0.5], &[0.4, 0.4, 0.2]),
            subpixel: r.uniform(0.05, 0.18),
            grain: r.uniform(1.5, 5.0),
            bias: r.normal(0.0, 0.007).clamp(-0.02, 0.02),
            thin: r.random() < 0.75,
            dark: r.random() < 0.4,
            lit: r.random() < 0.5,
            edges: r.uniform(0.0, 0.7),
            patches: if r.random() < 0.5 {
                r.integers(1, 7)
            } else {
                0
            },
            far: r.uniform(5.0, 11.0),
        };
        if hide.is_none() {
            a.patches = a.patches.min(1);
        }
        a
    }

    pub fn needs_light(&self) -> bool {
        !self.missing && (self.dark || self.lit)
    }
}

/// Brightness 0-1 of each byte value in each channel after recolouring.
pub fn levels(colour: &[f64; 5]) -> [[f32; 256]; 3] {
    let [gain, gamma, tint @ ..] = *colour;
    tint.map(|t| {
        std::array::from_fn(|i| {
            let x = i as f32 / 255.0;
            if gain == 0.0 {
                x
            } else {
                (x.powf(gamma as f32) * gain as f32 * t as f32).clamp(0.0, 1.0)
            }
        })
    })
}

/// Mean over 2x2 pixels of the brightest channel. `rgb`: 2h rows of 2w pixels.
pub fn light(rgb: &[u8], w: usize, levels: &[[f32; 256]; 3]) -> Vec<f32> {
    let bright = |p: &[u8]| {
        levels[0][p[0] as usize]
            .max(levels[1][p[1] as usize])
            .max(levels[2][p[2] as usize])
    };
    let mut out = Vec::with_capacity(rgb.len() / 12);
    for rows in rgb.chunks_exact(12 * w) {
        let (a, b) = rows.split_at(6 * w);
        out.extend(a.chunks_exact(6).zip(b.chunks_exact(6)).map(|(a, b)| {
            (bright(&a[..3]) + bright(&a[3..]) + bright(&b[..3]) + bright(&b[3..])) / 4.0
        }));
    }
    out
}

/// Spoils `z`: clean metres in rows of `w`, holes come out as 0. `light`: see [`light`], empty if not needed.
/// `fx`, `cx` are in depth pixels. `frame`: the picture's place in its clip.
pub fn degrade(z: &mut [f32], w: usize, light: &[f32], fx: f64, cx: f64, a: &Camera, frame: u64) {
    #[cfg(target_arch = "x86_64")]
    if crate::fast() {
        return unsafe { degrade_fast(z, w, light, fx, cx, a, frame) };
    }
    degrade_any(z, w, light, fx, cx, a, frame)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn degrade_fast(
    z: &mut [f32],
    w: usize,
    light: &[f32],
    fx: f64,
    cx: f64,
    a: &Camera,
    frame: u64,
) {
    degrade_any(z, w, light, fx, cx, a, frame)
}

#[inline(always)]
fn degrade_any(z: &mut [f32], w: usize, light: &[f32], fx: f64, cx: f64, a: &Camera, frame: u64) {
    if a.missing {
        z.fill(0.0);
        return;
    }
    let h = z.len() / w;
    let mut own = Torch::new(a.seed * 1000003 % (1 << 62) + frame);
    let mut fixed = Torch::new(a.seed);
    let (mut spare, mut most, mut least) = (
        vec![0f32; z.len()],
        vec![0f32; z.len()],
        vec![0f32; z.len()],
    );

    let mut near: Vec<f32> = z
        .iter()
        .map(|&z| if z > 0.0 { 1.0 / z.max(0.05) } else { 0.0 })
        .collect();
    if a.thin {
        across(&near, &mut spare, w, f32::min);
        across(&spare, &mut near, w, f32::max);
    }
    let blur = smooth(h, w, a.grain, &mut own);
    let steady = smooth(h, w, a.grain * 4.0, &mut fixed);
    let clump = smooth(h, w, 3.0, &mut own);
    around(&near, &mut spare, &mut most, w, f32::max);
    around(&near, &mut spare, &mut least, w, f32::min);
    let glare = if a.lit {
        let mut v = vec![0f32; z.len()];
        around(light, &mut spare, &mut v, w, f32::max);
        v
    } else {
        vec![]
    };

    let half_view = 75f64.to_radians() / 2.0;
    let focal = 320.0 / half_view.tan();
    let (focal32, base32, scale, strength) = (
        focal as f32,
        BASELINE as f32,
        (1.0 + a.bias) as f32,
        a.subpixel as f32,
    );
    let (focal_base, stereo) = (
        (focal * BASELINE) as f32,
        (fx * (BASELINE + TO_COLOUR)) as f32,
    );
    let (to_colour, slope) = (TO_COLOUR as f32, -half_view.tan() as f32);
    let (fx, cx, edges, far, root2) = (
        fx as f32,
        cx as f32,
        a.edges as f32,
        a.far as f32,
        std::f64::consts::SQRT_2 as f32,
    );
    let x: Vec<f32> = (0..w).map(|i| i as f32 + 0.5).collect();
    let side: Vec<f32> = x.iter().map(|x| (x - cx) / fx).collect();
    let (mut landed, mut ahead) = (vec![0f32; w], vec![0f32; w]);

    for (row, z) in z.chunks_exact_mut(w).enumerate() {
        let at = row * w..(row + 1) * w;
        let (near, blur, steady, clump) = (
            &near[at.clone()],
            &blur[at.clone()],
            &steady[at.clone()],
            &clump[at.clone()],
        );
        let (most, least) = (&most[at.clone()], &least[at.clone()]);
        for i in 0..w {
            landed[i] = stereo * near[i] - x[i];
        }
        let mut top = f32::NEG_INFINITY;
        for i in (0..w).rev() {
            top = top.max(landed[i]);
            ahead[i] = top;
        }
        let lose = &mut spare[..w];
        for i in 0..w {
            lose[i] = if most[i] - least[i] > 0.1 * near[i].max(0.05) {
                edges
            } else {
                0.0
            };
        }
        if a.dark {
            for (lose, light) in lose.iter_mut().zip(&light[at.clone()]) {
                *lose = lose.max(if *light < 0.08 { 0.7 } else { 0.0 });
            }
        }
        if a.lit {
            for (lose, glare) in lose.iter_mut().zip(&glare[at.clone()]) {
                *lose = lose.max(if *glare > 0.95 { 0.8 } else { 0.0 });
            }
        }
        for i in 0..w {
            let depth = 1.0 / near[i].max(1e-3);
            let noise = 0.8 * blur[i] + 0.6 * steady[i];
            let shift = near[i] * focal32 * base32 * scale + noise * strength;
            let shift = (shift / STEP).round_ties_even() * STEP;
            let out = 1.0 / shift.max(1e-3) * focal_base;
            let lose = lose[i]
                .max(((depth - far) / 4.0).clamp(0.0, 0.9))
                .max(0.005);
            let chance = 0.5 * (1.0 + erf(clump[i] / root2));
            let bad = (ahead[i] > landed[i] + 0.5)
                | (side[i] * depth - to_colour < slope * depth + base32)
                | (near[i] <= 0.0)
                | (depth < NEAREST)
                | !(NEAREST..=FARTHEST).contains(&out)
                | (chance < lose);
            let whole = (out * 1000.0).round_ties_even() / 1000.0;
            z[i] = if bad { 0.0 } else { whole };
        }
    }
    for _ in 0..a.patches {
        let [cy, cx, hh, ww] = std::array::from_fn(|_| fixed.rand() as f64);
        let (y, x) = ((cy * h as f64) as usize, (cx * w as f64) as usize);
        let (down, right) = (
            (8.0 + hh * h as f64 / 3.0) as usize,
            (8.0 + ww * w as f64 / 4.0) as usize,
        );
        for row in z.chunks_exact_mut(w).skip(y).take(down) {
            row[x..(x + right).min(w)].fill(0.0);
        }
    }
}

/// The best of each pixel and its left and right neighbours.
#[inline(always)]
fn across(from: &[f32], to: &mut [f32], w: usize, best: impl Fn(f32, f32) -> f32) {
    for (a, b) in from.chunks_exact(w).zip(to.chunks_exact_mut(w)) {
        b[0] = best(a[0], a[1]);
        for i in 1..w - 1 {
            b[i] = best(best(a[i - 1], a[i]), a[i + 1]);
        }
        b[w - 1] = best(a[w - 2], a[w - 1]);
    }
}

/// The best of each pixel and its eight neighbours.
#[inline(always)]
fn around(
    from: &[f32],
    spare: &mut [f32],
    to: &mut [f32],
    w: usize,
    best: impl Fn(f32, f32) -> f32,
) {
    across(from, spare, w, &best);
    let h = from.len() / w;
    for (row, to) in to.chunks_exact_mut(w).enumerate() {
        let line = |r: usize| &spare[r * w..(r + 1) * w];
        let (a, b, c) = (
            line(row.saturating_sub(1)),
            line(row),
            line((row + 1).min(h - 1)),
        );
        for i in 0..w {
            to[i] = best(best(a[i], b[i]), c[i]);
        }
    }
}

/// Noise of unit deviation whose neighbours agree over about `grain` px.
#[inline(always)]
fn smooth(h: usize, w: usize, grain: f64, rng: &mut Torch) -> Vec<f32> {
    let (sh, sw) = (
        (h as f64 / grain) as usize + 2,
        (w as f64 / grain) as usize + 2,
    );
    let mut small = vec![0f32; sh * sw];
    rng.randn(&mut small);
    let columns: Vec<_> = (0..w).map(|i| cubic(i, sw, w)).collect();
    let mut wide = vec![0f32; sh * w];
    for (from, to) in small.chunks_exact(sw).zip(wide.chunks_exact_mut(w)) {
        for (to, (at, k)) in to.iter_mut().zip(&columns) {
            *to = from[at[0]] * k[0] + from[at[1]] * k[1] + from[at[2]] * k[2] + from[at[3]] * k[3];
        }
    }
    let mut out = vec![0f32; h * w];
    for (row, to) in out.chunks_exact_mut(w).enumerate() {
        let (at, k) = cubic(row, sh, h);
        let [a, b, c, d] = at.map(|r| &wide[r * w..(r + 1) * w]);
        for i in 0..w {
            to[i] = a[i] * k[0] + b[i] * k[1] + c[i] * k[2] + d[i] * k[3];
        }
    }
    let scale = deviation(&out).max(1e-6);
    out.iter_mut().for_each(|v| *v /= scale);
    out
}

/// Unbiased standard deviation, in 64 bit as PyTorch does.
#[inline(always)]
fn deviation(v: &[f32]) -> f32 {
    let mean = total(v, |x| x as f64) / v.len() as f64;
    (total(v, |x| (x as f64 - mean) * (x as f64 - mean)) / (v.len() - 1) as f64).sqrt() as f32
}

/// Eight sums side by side, so the processor can take them together.
#[inline(always)]
fn total(v: &[f32], f: impl Fn(f32) -> f64) -> f64 {
    let (mut sums, blocks) = ([0f64; 8], v.chunks_exact(8));
    let rest: f64 = blocks.remainder().iter().map(|&x| f(x)).sum();
    for block in blocks {
        for (s, &x) in sums.iter_mut().zip(block) {
            *s += f(x);
        }
    }
    sums.iter().sum::<f64>() + rest
}

/// Where output pixel `i` reads from when `from` pixels become `to`, and with what weights.
#[inline(always)]
fn cubic(i: usize, from: usize, to: usize) -> ([usize; 4], [f32; 4]) {
    const A: f32 = -0.75;
    let inner = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let outer = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    let x = (i as f32 + 0.5) * (from as f32 / to as f32) - 0.5;
    let first = x.floor();
    let t = x - first;
    let at =
        std::array::from_fn(|j| (first as i64 + j as i64 - 1).clamp(0, from as i64 - 1) as usize);
    (
        at,
        [outer(t + 1.0), inner(t), inner(1.0 - t), outer(2.0 - t)],
    )
}

/// PyTorch's own approximation.
#[allow(clippy::excessive_precision)]
#[inline(always)]
fn erf(x: f32) -> f32 {
    let t = 1.0 / x.abs().mul_add(0.3275911, 1.0);
    let r = 1.061405429f32
        .mul_add(t, -1.453152027)
        .mul_add(t, 1.421413741)
        .mul_add(t, -0.284496736)
        .mul_add(t, 0.254829592);
    (-exp(-(x * x)) * t).mul_add(r, 1.0).copysign(x)
}

/// For x from -87 to 0, after Sleef's expf.
#[allow(clippy::excessive_precision)]
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.max(-87.0);
    let q = (x * std::f32::consts::LOG2_E).round_ties_even();
    let s = q.mul_add(-1.428606765330187e-6, q.mul_add(-0.693145751953125, x));
    let mut u = 0.000198527617612853646f32;
    for c in [
        0.00139304355252534151,
        0.00833336077630519867,
        0.0416664853692054749,
        0.166666671633720398,
        0.5,
    ] {
        u = u.mul_add(s, c);
    }
    ((s * s).mul_add(u, s) + 1.0) * f32::from_bits(((q as i32 + 127) as u32) << 23)
}
