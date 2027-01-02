//! The random numbers of numpy's `default_rng` and PyTorch's processor generator, in the same order.

use crate::ziggurat::{FI, INV_R, KI, R, WI};

/// numpy's `default_rng((a, b, ...))`: SeedSequence and PCG64.
pub struct Numpy {
    state: u128,
    inc: u128,
    half: Option<u32>,
}

const PCG_MULT: u128 = 0x2360ed051fc65da44385df649fccf645;

fn seed_words(seed: &[u64]) -> [u64; 4] {
    const MULT_A: u32 = 0x931e8875;
    const MULT_B: u32 = 0x58f38ded;
    let mut words = Vec::new();
    for &v in seed {
        words.push(v as u32);
        if v >> 32 != 0 {
            words.push((v >> 32) as u32);
        }
    }
    let mut hash = 0x43b0d7e5u32;
    let mut mixed = |v: u32| {
        let mut v = v ^ hash;
        hash = hash.wrapping_mul(MULT_A);
        v = v.wrapping_mul(hash);
        v ^ (v >> 16)
    };
    let join = |x: u32, y: u32| {
        let r = x
            .wrapping_mul(0xca01f9dd)
            .wrapping_sub(y.wrapping_mul(0x4973f715));
        r ^ (r >> 16)
    };
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = mixed(words.get(i).copied().unwrap_or(0));
    }
    for from in 0..4 {
        for to in 0..4 {
            if from != to {
                pool[to] = join(pool[to], mixed(pool[from]));
            }
        }
    }
    for &w in words.iter().skip(4) {
        for p in pool.iter_mut() {
            *p = join(*p, mixed(w));
        }
    }
    let mut hash = 0x8b51f9ddu32;
    let mut out = [0u64; 4];
    for i in 0..8 {
        let mut v = pool[i % 4] ^ hash;
        hash = hash.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hash);
        v ^= v >> 16;
        out[i / 2] |= (v as u64) << (32 * (i % 2));
    }
    out
}

impl Numpy {
    pub fn new(seed: &[u64]) -> Self {
        let w = seed_words(seed);
        let inc = ((w[2] as u128) << 64 | w[3] as u128) << 1 | 1;
        let start = (w[0] as u128) << 64 | w[1] as u128;
        let state = inc
            .wrapping_add(start)
            .wrapping_mul(PCG_MULT)
            .wrapping_add(inc);
        Self {
            state,
            inc,
            half: None,
        }
    }

    fn u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
        let s = self.state;
        ((s >> 64) as u64 ^ s as u64).rotate_right((s >> 122) as u32)
    }

    fn u32(&mut self) -> u32 {
        if let Some(v) = self.half.take() {
            return v;
        }
        let v = self.u64();
        self.half = Some((v >> 32) as u32);
        v as u32
    }

    /// 0 up to but not including 1.
    pub fn random(&mut self) -> f64 {
        (self.u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.random()
    }

    pub fn normal(&mut self, mean: f64, deviation: f64) -> f64 {
        mean + deviation * self.standard_normal()
    }

    fn standard_normal(&mut self) -> f64 {
        loop {
            let r = self.u64();
            let i = (r & 0xff) as usize;
            let (negative, r) = ((r >> 8) & 1 == 1, (r >> 9) & 0x000f_ffff_ffff_ffff);
            let x = if negative {
                -(r as f64 * WI[i])
            } else {
                r as f64 * WI[i]
            };
            if r < KI[i] {
                return x;
            }
            if i == 0 {
                loop {
                    let a = -INV_R * (-self.random()).ln_1p();
                    let b = -(-self.random()).ln_1p();
                    if b + b > a * a {
                        return if (r >> 8) & 1 == 1 { -(R + a) } else { R + a };
                    }
                }
            } else if (FI[i - 1] - FI[i]) * self.random() + FI[i] < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }

    /// `integers(low, high)` for ranges below 2^32.
    pub fn integers(&mut self, low: u32, high: u32) -> u32 {
        let range = high - low;
        if range == 1 {
            return low;
        }
        let mut m = self.u32() as u64 * range as u64;
        if (m as u32) < range {
            let least = range.wrapping_neg() % range;
            while (m as u32) < least {
                m = self.u32() as u64 * range as u64;
            }
        }
        low + (m >> 32) as u32
    }

    /// `shuffle(v)`, and what `permutation` does to a copy.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let mask = u32::MAX >> (i as u32).leading_zeros();
            let j = loop {
                let j = (self.u32() & mask) as usize;
                if j <= i {
                    break j;
                }
            };
            v.swap(i, j);
        }
    }

    /// `choice(values, p=shares)`.
    pub fn choice(&mut self, values: &[f64], shares: &[f64]) -> f64 {
        let mut sums = Vec::with_capacity(shares.len());
        let mut sum = 0.0;
        for s in shares {
            sum += s;
            sums.push(sum);
        }
        let u = self.random();
        values[sums.iter().position(|s| s / sum > u).unwrap()]
    }
}

/// PyTorch's generator on the processor: `torch.Generator().manual_seed(seed)`.
pub struct Torch {
    state: [u32; 624],
    next: usize,
    spare: Option<f64>,
}

impl Torch {
    pub fn new(seed: u64) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed as u32;
        for i in 1..624 {
            let p = state[i - 1];
            state[i] = 1812433253u32
                .wrapping_mul(p ^ (p >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            state,
            next: 624,
            spare: None,
        }
    }

    fn refill(&mut self) {
        let s = &mut self.state;
        let mix = |a: u32, b: u32| {
            let y = (a & 0x8000_0000) | (b & 0x7fff_ffff);
            (y >> 1) ^ ((b & 1).wrapping_neg() & 0x9908_b0df)
        };
        for i in 0..227 {
            s[i] = s[i + 397] ^ mix(s[i], s[i + 1]);
        }
        for i in 227..623 {
            s[i] = s[i - 227] ^ mix(s[i], s[i + 1]);
        }
        s[623] = s[396] ^ mix(s[623], s[0]);
        self.next = 0;
    }

    #[inline]
    pub fn u32(&mut self) -> u32 {
        if self.next == 624 {
            self.refill();
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// One number of `torch.rand`.
    #[inline]
    pub fn rand(&mut self) -> f32 {
        (self.u32() & 0xff_ffff) as f32 * (1.0 / 16777216.0)
    }

    fn rand64(&mut self) -> f64 {
        let high = self.u32() as u64;
        let v = high << 32 | self.u32() as u64;
        (v & ((1 << 53) - 1)) as f64 * (1.0 / 9007199254740992.0)
    }

    /// `torch.randn` of `out.len()` numbers.
    pub fn randn(&mut self, out: &mut [f32]) {
        let n = out.len();
        if n < 16 {
            for v in out {
                *v = match self.spare.take() {
                    Some(s) => s,
                    None => {
                        let (a, b) = (self.rand64(), self.rand64());
                        let (r, angle) =
                            ((-2.0 * (-b).ln_1p()).sqrt(), 2.0 * std::f64::consts::PI * a);
                        self.spare = Some(r * angle.sin());
                        r * angle.cos()
                    }
                } as f32;
            }
            return;
        }
        for v in out.iter_mut() {
            *v = self.rand();
        }
        bell(out);
        if !n.is_multiple_of(16) {
            let last = &mut out[n - 16..];
            for v in last.iter_mut() {
                *v = self.rand();
            }
            bell(last);
        }
    }
}

/// Uniform to normal numbers, in blocks of 16; what is left over stays as it is.
fn bell(v: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::fast() {
        return unsafe { bell_fast(v) };
    }
    bell_any(v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bell_fast(v: &mut [f32]) {
    bell_any(v)
}

#[inline(always)]
fn bell_any(v: &mut [f32]) {
    for block in v.chunks_exact_mut(16) {
        let (a, b) = block.split_at_mut(8);
        for (a, b) in a.iter_mut().zip(b) {
            let r = (-2.0 * ln(1.0 - *a)).sqrt();
            let (s, c) = sin_cos(std::f32::consts::TAU * *b);
            (*a, *b) = (r * c, r * s);
        }
    }
}

// PyTorch takes these two from avx_mathfun.h (Julien Pommier, after the Cephes library; zlib licence).
#[allow(clippy::excessive_precision, clippy::approx_constant)]
#[inline(always)]
fn ln(x: f32) -> f32 {
    let bits = x.max(f32::MIN_POSITIVE).to_bits();
    let m = f32::from_bits(bits & !0x7f80_0000 | 0x3f00_0000);
    let small = m < 0.707106781186547524;
    let e = ((bits >> 23) as i32 - 0x7f) as f32 + 1.0 - if small { 1.0 } else { 0.0 };
    let x = m - 1.0 + if small { m } else { 0.0 };
    let z = x * x;
    let mut y = 7.0376836292E-2f32;
    for p in [
        -1.1514610310E-1,
        1.1676998740E-1,
        -1.2420140846E-1,
        1.4249322787E-1,
        -1.6668057665E-1,
        2.0000714765E-1,
        -2.4999993993E-1,
        3.3333331174E-1,
    ] {
        y = fma(y, x, p);
    }
    y = fma(y * x, z, e * -2.12194440e-4);
    y = fma(z, -0.5, y);
    fma(e, 0.693359375, x + y)
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
fn sin_cos(x: f32) -> (f32, f32) {
    let j = ((x * 1.27323954473516) as i32 + 1) & !1;
    let y = j as f32;
    let x = fma(
        y,
        -3.77489497744594108e-8,
        fma(y, -2.4187564849853515625e-4, fma(y, -0.78515625, x)),
    );
    let z = x * x;
    let c = fma(
        fma(2.443315711809948E-005, z, -1.388731625493765E-003),
        z,
        4.166664568298827E-002,
    ) * z;
    let c = fma(z, -0.5, c * z) + 1.0;
    let s = fma(
        fma(-1.9515295891E-4, z, 8.3321608736E-3),
        z,
        -1.6666654611E-1,
    ) * z;
    let s = fma(s, x, x);
    let (a, b) = if j & 2 == 0 { (s, c) } else { (c, s) };
    let sign = |v: f32, flip: i32| f32::from_bits(v.to_bits() ^ ((flip & 4) as u32) << 29);
    (sign(a, j), sign(b, !(j - 2)))
}

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}
