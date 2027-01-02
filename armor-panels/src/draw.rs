//! Draws a panel for a number of pixels per mm. Lengths are in mm from the panel's centre, x right and y up. Colors are sRGB.
use crate::panels::{Kind, Panel};
use std::{error::Error, path::Path};

type Rgb = [f32; 3];
type Points = Vec<(f64, f64)>;

/// The housing, without the handles of wide panels.
const SIZE: (f64, f64) = (141.0, 125.0);
/// How much wider the wide panel is, on each side.
const WIDER: f64 = 47.5;
/// Around the housing, so that its edge is drawn whole.
const MARGIN: f64 = 0.1;
/// Beside stickers, for the glow of their light bars.
const GLOW: f64 = 3.0;
const DOT_RADIUS: f64 = 1.9;
const DECAL_HEIGHT: f64 = 110.0;
/// Of the decals for small panels, which have a border to cut off.
const DECAL_WIDTH: f64 = 118.6;
const DECAL_SHAPE: f64 = 1.078;

pub struct Picture {
    pub width: usize,
    pub height: usize,
    /// Red, green and blue of each pixel, row by row.
    pub rgb: Vec<u8>,
}

/// Straight, not premultiplied, RGBA from 0 to 255.
struct Decal {
    width: usize,
    height: usize,
    rgba: Vec<[f32; 4]>,
}

/// What the pictures are drawn from.
pub struct Art {
    dots: Dots,
    decals: Vec<(&'static str, Decal)>,
}

struct Dots {
    pitch: f64,
    columns: usize,
    rows: usize,
    patterns: toml::Table,
}

/// Robots with a decal, and its file.
const DECALS: [(&str, &str); 5] = [
    ("1", "1.png"),
    ("2", "2.png"),
    ("3", "3.png"),
    ("4", "4.png"),
    ("sentry", "Sentry.png"),
];

impl Art {
    pub fn load(decals: &Path) -> Result<Self, Box<dyn Error>> {
        let read = |(robot, file): (&'static str, &str)| {
            let path = decals.join(file);
            read_decal(&path)
                .map(|d| (robot, d))
                .map_err(|e| format!("{}: {e}. install.sh fetches the stickers", path.display()))
        };
        Ok(Self {
            dots: Dots::load()?,
            decals: DECALS.into_iter().map(read).collect::<Result<_, _>>()?,
        })
    }

    pub fn draw(&self, panel: Panel, px_per_mm: f64) -> Picture {
        let color = |blue: Rgb, red: Rgb| if panel.red { red } else { blue };
        if panel.kind == Kind::DotMatrix {
            let mut c = Canvas::new(SIZE.0, MARGIN, px_per_mm);
            c.fill(&four(&[(58.8, 62.5), (67.5, 53.8), (67.5, 30.2), (70.5, 26.9)]), [42.0, 42.0, 44.0]);
            c.fill(&four(&[(54.6, 56.6), (64.1, 47.1), (64.1, 29.6), (61.9, 26.0)]), [54.0, 54.0, 56.0]);
            c.fill(&four(&[(50.65, 50.1), (57.65, 43.1)]), [8.0, 8.0, 9.0]);
            let mut dots = c.empty();
            for (x, y) in self.dots.lit(panel.robot) {
                c.disc(&mut dots, x, y, DOT_RADIUS);
            }
            let (core, glow) = (c.blur(&dots, 0.5), c.blur(&dots, 3.2));
            let (outer, hot) = (
                color([20.0, 105.0, 255.0], [255.0, 45.0, 40.0]),
                color([80.0, 190.0, 255.0], [255.0, 130.0, 70.0]),
            );
            for (p, (core, glow)) in c.rgb.iter_mut().zip(core.iter().zip(&glow)) {
                let heat = (core * 1.3 - 0.5).clamp(0.0, 1.0);
                for k in 0..3 {
                    p[k] += core.min(1.0) * (outer[k] + (hot[k] - outer[k]) * heat) + 0.55 * glow * outer[k];
                }
            }
            return c.finish();
        }
        let wide = panel.kind == Kind::WideSticker;
        let more = if wide { WIDER } else { 0.0 };
        let mut c = Canvas::new(SIZE.0 + 2.0 * more, GLOW, px_per_mm);
        c.fill(
            &four(&[(56.0 + more, 62.5), (67.5 + more, 52.0), (67.5 + more, 32.0), (70.5 + more, 28.0)]),
            [33.0, 33.0, 34.0],
        );
        let decal = &self
            .decals
            .iter()
            .find(|d| d.0 == panel.robot)
            .expect("every sticker has a decal")
            .1;
        c.paste(decal, wide);
        let mut bars = c.empty();
        for x in [-65.5 - more, 65.5 + more] {
            c.cover(&[(x - 3.1, 27.5), (x + 3.1, 27.5), (x + 3.1, -27.5), (x - 3.1, -27.5)], |i, a| {
                bars[i] += a
            });
        }
        let (core, glow) = (c.blur(&bars, 0.4), c.blur(&bars, 4.0));
        let (outer, hot) = (
            color([30.0, 150.0, 255.0], [255.0, 50.0, 50.0]),
            color([150.0, 240.0, 255.0], [255.0, 150.0, 130.0]),
        );
        for (p, (core, glow)) in c.rgb.iter_mut().zip(core.iter().zip(&glow)) {
            for k in 0..3 {
                p[k] = p[k] * (1.0 - core) + core * hot[k] + 0.6 * glow * outer[k];
            }
        }
        c.finish()
    }
}

impl Dots {
    /// The patterns the training pictures are drawn with.
    fn load() -> Result<Self, Box<dyn Error>> {
        let all: toml::Table = include_str!("../../armor-gen/config/armor-v5-led.toml").parse()?;
        let panel = all.get("geometry").and_then(|g| g.get("led_panel")).ok_or("no led_panel")?;
        let count = |k: &str| {
            panel
                .get(k)
                .and_then(|v| v.as_integer())
                .map(|v| v as usize)
                .ok_or(format!("no {k}"))
        };
        let pitch = panel.get("pitch_mm").and_then(|v| v.as_float()).ok_or("no pitch_mm")?;
        let patterns = panel.get("patterns").and_then(|v| v.as_table()).ok_or("no patterns")?.clone();
        Ok(Self {
            pitch,
            columns: count("cols")?,
            rows: count("rows")?,
            patterns,
        })
    }

    /// Centres of the dots that are on. Those around the edge always are, and the corner ones are moved inwards.
    fn lit(&self, robot: &str) -> Points {
        let rows = self.patterns[robot].as_array().expect("a pattern is a list of rows");
        let mut dots = vec![];
        for (y, row) in rows.iter().enumerate() {
            let row = row.as_str().expect("a row is text").as_bytes();
            for (x, dot) in row.iter().enumerate() {
                let (side, end) = (x == 0 || x == self.columns - 1, y == 0 || y == self.rows - 1);
                if side || end || *dot == b'#' {
                    let (u, v) = (x as f64 - (self.columns - 1) as f64 / 2.0, (self.rows - 1) as f64 / 2.0 - y as f64);
                    let inwards = if side && end { 0.5 } else { 0.0 };
                    dots.push(((u - inwards * u.signum()) * self.pitch, (v - inwards * v.signum()) * self.pitch));
                }
            }
        }
        dots
    }
}

/// The whole outline from its upper right quarter.
fn four(quarter: &[(f64, f64)]) -> Points {
    let turned = |sx: f64, sy: f64| quarter.iter().map(move |p| (p.0 * sx, p.1 * sy));
    turned(1.0, 1.0)
        .chain(turned(1.0, -1.0).rev())
        .chain(turned(-1.0, -1.0))
        .chain(turned(-1.0, 1.0).rev())
        .collect()
}

struct Canvas {
    width: usize,
    height: usize,
    k: f64,
    rgb: Vec<Rgb>,
}

impl Canvas {
    fn new(width_mm: f64, margin: f64, k: f64) -> Self {
        let pixels = |mm: f64, margin: f64| (((mm + 2.0 * margin) * k).round() as usize).max(1);
        let (width, height) = (pixels(width_mm, margin), pixels(SIZE.1, MARGIN));
        Self {
            width,
            height,
            k,
            rgb: vec![[0.0; 3]; width * height],
        }
    }

    fn empty(&self) -> Vec<f32> {
        vec![0.0; self.width * self.height]
    }

    fn place(&self, (x, y): (f64, f64)) -> (f64, f64) {
        (self.width as f64 / 2.0 + x * self.k, self.height as f64 / 2.0 - y * self.k)
    }

    /// Calls `put` with each pixel the outline touches and how much of it is inside.
    fn cover(&self, outline: &[(f64, f64)], mut put: impl FnMut(usize, f32)) {
        const LINES: usize = 8; // in each pixel row; along a line the cover is exact
        let p: Points = outline.iter().map(|&p| self.place(p)).collect();
        let mut row = vec![0f32; self.width];
        for y in 0..self.height {
            row.fill(0.0);
            for line in 0..LINES {
                let at = y as f64 + (line as f64 + 0.5) / LINES as f64;
                let edges = p.iter().zip(p.iter().cycle().skip(1));
                let mut cuts: Vec<f64> = edges
                    .filter(|(a, b)| (a.1 <= at) != (b.1 <= at))
                    .map(|(a, b)| a.0 + (at - a.1) / (b.1 - a.1) * (b.0 - a.0))
                    .collect();
                cuts.sort_by(f64::total_cmp);
                for cut in cuts.as_chunks::<2>().0 {
                    let (from, to) = (cut[0].max(0.0), cut[1].min(self.width as f64));
                    for (x, a) in row.iter_mut().enumerate().take(to.ceil().max(0.0) as usize).skip(from as usize) {
                        *a += ((to.min(x as f64 + 1.0) - from.max(x as f64)).max(0.0) / LINES as f64) as f32;
                    }
                }
            }
            row.iter()
                .enumerate()
                .filter(|(_, a)| **a > 0.0)
                .for_each(|(x, a)| put(y * self.width + x, a.min(1.0)));
        }
    }

    fn fill(&mut self, outline: &[(f64, f64)], color: Rgb) {
        let mut rgb = std::mem::take(&mut self.rgb);
        self.cover(outline, |i, a| (0..3).for_each(|k| rgb[i][k] += (color[k] - rgb[i][k]) * a));
        self.rgb = rgb;
    }

    fn disc(&self, to: &mut [f32], x: f64, y: f64, radius: f64) {
        let ((x, y), r) = (self.place((x, y)), radius * self.k);
        let range = |c: f64, n: usize| (c - r - 1.0).max(0.0) as usize..((c + r + 2.0).max(0.0) as usize).min(n);
        for j in range(y, self.height) {
            for i in range(x, self.width) {
                let away = (i as f64 + 0.5 - x).hypot(j as f64 + 0.5 - y);
                let a = &mut to[j * self.width + i];
                *a = a.max((r - away + 0.5).clamp(0.0, 1.0) as f32);
            }
        }
    }

    /// A Gaussian blur, `sigma` in mm. What is outside the picture is dark.
    fn blur(&self, from: &[f32], sigma: f64) -> Vec<f32> {
        let s = sigma * self.k;
        let reach = (4.0 * s).ceil() as isize;
        let kernel: Vec<f32> = (-reach..=reach).map(|i| (-0.5 * (i as f64 / s).powi(2)).exp() as f32).collect();
        let sum: f32 = kernel.iter().sum();
        let along = |from: &[f32], step: usize, line: usize, lines: usize, n: usize| {
            let mut to = vec![0f32; from.len()];
            for l in 0..lines {
                for i in (0..n).filter(|i| from[l * line + i * step] != 0.0) {
                    let v = from[l * line + i * step] / sum;
                    for (j, k) in (i as isize - reach..).zip(&kernel).filter(|(j, _)| (0..n as isize).contains(j)) {
                        to[l * line + j as usize * step] += v * k;
                    }
                }
            }
            to
        };
        along(
            &along(from, 1, self.width, self.height, self.width),
            self.width,
            1,
            self.width,
            self.height,
        )
    }

    fn paste(&mut self, decal: &Decal, wide: bool) {
        let (w, h) = (decal.width as f64, decal.height as f64);
        let used = if wide { w } else { w.min((h * DECAL_SHAPE).round()) };
        let width = if wide { DECAL_HEIGHT * w / h } else { DECAL_WIDTH };
        let (left, top) = self.place((-width / 2.0, DECAL_HEIGHT / 2.0));
        let (dx, dy) = (used / (width * self.k), h / (DECAL_HEIGHT * self.k));
        // Where each pixel's middle falls in the decal, and the decal's pixels that make it up.
        let columns: Vec<_> = (0..self.width)
            .map(|x| weights((x as f64 + 0.5 - left) * dx, dx, used as usize))
            .collect();
        let skip = ((w - used) / 2.0) as usize;
        for y in 0..self.height {
            let rows = weights((y as f64 + 0.5 - top) * dy, dy, decal.height);
            for (x, columns) in columns.iter().enumerate() {
                let (mut rgb, mut a) = ([0f32; 3], 0f32);
                for &(j, v) in &rows {
                    for &(i, u) in columns {
                        let p = decal.rgba[j * decal.width + skip + i];
                        let share = u * v * p[3] / 255.0;
                        a += share;
                        (0..3).for_each(|k| rgb[k] += share * p[k]);
                    }
                }
                let to = &mut self.rgb[y * self.width + x];
                for k in 0..3 {
                    // White on the screen would be brighter than a sticker, and black darker.
                    to[k] = to[k] * (1.0 - a) + rgb[k] * 0.8 + 14.0 * a;
                }
            }
        }
    }

    fn finish(self) -> Picture {
        let rgb = self.rgb.iter().flatten().map(|v| v.round().clamp(0.0, 255.0) as u8).collect();
        Picture {
            width: self.width,
            height: self.height,
            rgb,
        }
    }
}

/// Pixels of `n` and their shares around `at`, for a picture drawn `step` times smaller (or larger, below 1). None outside.
fn weights(at: f64, step: f64, n: usize) -> Vec<(usize, f32)> {
    if at < 0.0 || at > n as f64 {
        return vec![];
    }
    let wide = step.max(1.0);
    let cubic = |x: f64| match x.abs() {
        x if x < 1.0 => 1.5 * x.powi(3) - 2.5 * x.powi(2) + 1.0,
        x if x < 2.0 => -0.5 * x.powi(3) + 2.5 * x.powi(2) - 4.0 * x + 2.0,
        _ => 0.0,
    };
    let range = (at - 2.0 * wide).floor() as isize..=(at + 2.0 * wide).ceil() as isize;
    let all: Vec<_> = range
        .map(|i| (i.clamp(0, n as isize - 1) as usize, cubic((i as f64 + 0.5 - at) / wide)))
        .filter(|w| w.1 != 0.0)
        .collect();
    let sum: f64 = all.iter().map(|w| w.1).sum();
    all.into_iter().map(|(i, w)| (i, (w / sum) as f32)).collect()
}

fn read_decal(path: &Path) -> Result<Decal, Box<dyn Error>> {
    let mut reader = png::Decoder::new(std::fs::File::open(path)?).read_info()?;
    let mut bytes = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut bytes)?;
    if (info.color_type, info.bit_depth) != (png::ColorType::Rgba, png::BitDepth::Eight) {
        return Err("not an 8-bit RGBA picture".into());
    }
    let rgba = bytes[..info.buffer_size()]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| [p[0], p[1], p[2], p[3]].map(f32::from))
        .collect();
    Ok(Decal {
        width: info.width as usize,
        height: info.height as usize,
        rgba,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{panels::all, size::Size};

    /// Stands in for the real decals, which aren't in the repository.
    fn art() -> Art {
        let plain = || Decal {
            width: 90,
            height: 50,
            rgba: vec![[255.0; 4]; 90 * 50],
        };
        Art {
            dots: Dots::load().unwrap(),
            decals: DECALS.map(|d| (d.0, plain())).into(),
        }
    }

    fn draw(name: &str, k: f64) -> Picture {
        art().draw(all().into_iter().find(|p| p.name() == name).unwrap(), k)
    }

    fn pixel(p: &Picture, x: usize, y: usize) -> [u8; 3] {
        p.rgb[(y * p.width + x) * 3..][..3].try_into().unwrap()
    }

    #[test]
    fn panels_come_out_in_real_size() {
        let k = 1920.0 / 344.0;
        for (name, size) in [
            ("dot-matrix-3-red", (788, 699)),
            ("sticker-3-blue", (820, 699)),
            ("wide-sticker-1-red", (1351, 699)),
        ] {
            let p = draw(name, k);
            assert_eq!((p.width, p.height), size, "{name}");
            assert_eq!(p.rgb.len(), p.width * p.height * 3);
        }
        for (size, pixels) in [(Size::Real, (788, 699)), (Size::Half, (394, 349)), (Size::Quarter, (197, 175))] {
            let p = draw("dot-matrix-3-red", k / size.times_farther());
            assert_eq!((p.width, p.height), pixels);
        }
    }

    #[test]
    fn the_housing_is_as_wide_as_the_real_one() {
        let k = 8.0;
        for (name, mm) in [("sticker-3-blue", 141.0), ("wide-sticker-1-blue", 236.0)] {
            let mut c = Canvas::new(mm, GLOW, k);
            let more = (mm - 141.0) / 2.0;
            c.fill(
                &four(&[(56.0 + more, 62.5), (67.5 + more, 52.0), (67.5 + more, 32.0), (70.5 + more, 28.0)]),
                [1.0; 3],
            );
            let middle = &c.rgb[c.height / 2 * c.width..][..c.width];
            let width: f32 = middle.iter().map(|p| p[0]).sum();
            assert!((f64::from(width) / k - mm).abs() < 0.01, "{name}: {width}");
        }
    }

    #[test]
    fn every_panel_can_be_drawn_and_has_its_color() {
        let art = art();
        for panel in all() {
            let p = art.draw(panel, 2.0);
            let sum = |k: usize| p.rgb.iter().skip(k).step_by(3).map(|v| u64::from(*v)).sum::<u64>();
            assert_eq!(sum(0) > sum(2), panel.red, "{}", panel.name());
        }
    }

    #[test]
    fn dots_are_where_the_pattern_says() {
        let dots = Dots::load().unwrap();
        for robot in ["1", "3", "4", "7"] {
            let lit = dots.lit(robot);
            let edge = lit.iter().filter(|p| p.0.abs() > 50.0 || p.1.abs() > 44.0).count();
            assert_eq!(edge, 64, "{robot}");
            let p = draw(&format!("dot-matrix-{robot}-blue"), 6.0);
            for (x, y) in lit {
                let at = |v: f64, n: usize| (n as f64 / 2.0 + v * 6.0) as usize;
                assert!(pixel(&p, at(x, p.width), at(-y, p.height))[2] > 200, "{robot} at {x} {y}");
            }
        }
        assert!(pixel(&draw("dot-matrix-1-blue", 6.0), 211, 356)[2] < 60);
    }
}
