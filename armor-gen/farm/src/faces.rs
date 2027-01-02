//! Reads the number and color that clear panels show and compares them with the record, like scripts/check_faces.py
//! and with the same words. That script also makes the library (`learn`).
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::geom::*;
use crate::record::Frame;

const N: usize = 28;
const EDGE: f64 = 2.0;

/// Blue, green, red of each of the N x N points, a little more than the panel.
type Crop = Vec<[f32; 3]>;

pub struct Library {
    shapes: Vec<Vec<f32>>,
    numbers: Vec<String>,
    scenes: Vec<String>,
    kinds: Vec<String>,
    sticker: bool,
}

/// The values of a .npy array as raw bytes, with its dtype and shape.
fn npy(bytes: &[u8]) -> Result<(String, Vec<usize>, &[u8])> {
    let start = if bytes[6] == 1 { 10 } else { 12 };
    let size = if start == 10 {
        u16::from_le_bytes([bytes[8], bytes[9]]) as usize
    } else {
        u32::from_le_bytes(bytes[8..12].try_into()?) as usize
    };
    let head = std::str::from_utf8(&bytes[start..start + size])?;
    let after = |key: &str| head.split_once(key).map(|x| x.1).context("odd .npy header");
    let kind = after("'descr': '")?.split('\'').next().unwrap_or("").to_string();
    let shape = after("'shape': (")?.split(')').next().unwrap_or("");
    Ok((
        kind,
        shape.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        &bytes[start + size..],
    ))
}

impl Library {
    pub fn load(path: &Path) -> Result<Self> {
        let mut zip = zip::ZipArchive::new(std::fs::File::open(path).with_context(|| path.display().to_string())?)?;
        let mut part = |name: &str| -> Result<Vec<u8>> {
            let mut b = vec![];
            zip.by_name(name)?.read_to_end(&mut b)?;
            Ok(b)
        };
        let text = |b: Vec<u8>| -> Result<Vec<String>> {
            let (kind, _, data) = npy(&b)?;
            let n: usize = kind.strip_prefix("<U").context("text expected")?.parse()?;
            let chars = |c: &[u8]| {
                c.chunks_exact(4)
                    .filter_map(|q| char::from_u32(u32::from_le_bytes([q[0], q[1], q[2], q[3]])))
                    .filter(|c| *c != '\0')
                    .collect()
            };
            Ok(data.chunks_exact(4 * n).map(chars).collect())
        };
        let (numbers, scenes) = (text(part("number.npy")?)?, text(part("scene.npy")?)?);
        let b = part("shape.npy")?;
        let (kind, size, data) = npy(&b)?;
        if kind != "<f4" || size.len() != 2 {
            bail!("{}: shape is {kind} {size:?}", path.display());
        }
        let floats: Vec<f32> = data.chunks_exact(4).map(|q| f32::from_le_bytes([q[0], q[1], q[2], q[3]])).collect();
        let mut kinds = numbers.clone();
        kinds.sort();
        kinds.dedup();
        let b = part("sticker.npy")?;
        Ok(Self {
            shapes: floats.chunks_exact(size[1]).map(<[f32]>::to_vec).collect(),
            numbers,
            scenes,
            kinds,
            sticker: npy(&b)?.2[0] != 0,
        })
    }
}

struct Picture {
    wide: usize,
    high: usize,
    rgb: Vec<u8>,
}

fn picture(chunk: &Path, stem: &str) -> Result<Picture> {
    let p = chunk.join("images").join(format!("{stem}.jpg"));
    let bytes = std::fs::read(&p).with_context(|| p.display().to_string())?;
    let mut d = zune_jpeg::JpegDecoder::new(&bytes[..]);
    let rgb = d.decode().map_err(|e| anyhow::anyhow!("{}: {e:?}", p.display()))?;
    let (wide, high) = d.dimensions().context("no size")?;
    Ok(Picture { wide, high, rgb })
}

/// The projective map from four corners of the crop to four points of the picture.
fn homography(to: [[f64; 2]; 4]) -> [f64; 9] {
    let hi = N as f64 - EDGE;
    let from = [[EDGE, EDGE], [hi, EDGE], [hi, hi], [EDGE, hi]];
    let mut a = [[0.0; 9]; 8];
    for i in 0..4 {
        let ([x, y], [u, v]) = (from[i], to[i]);
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    for c in 0..8 {
        let best = (c..8).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
        a.swap(c, best);
        let row = a[c];
        for (i, other) in a.iter_mut().enumerate() {
            if i != c {
                let f = other[c] / row[c];
                other.iter_mut().zip(row).for_each(|(o, r)| *o -= f * r);
            }
        }
    }
    std::array::from_fn(|i| if i == 8 { 1.0 } else { a[i][8] / a[i][i] })
}

fn warp(im: &Picture, corners: [[f64; 2]; 4]) -> Crop {
    let h = homography(corners);
    let at = |x: i64, y: i64, c: usize| match x >= 0 && y >= 0 && x < im.wide as i64 && y < im.high as i64 {
        true => im.rgb[(y as usize * im.wide + x as usize) * 3 + 2 - c] as f64,
        false => 0.0,
    };
    let point = |i: usize| {
        let (x, y) = ((i % N) as f64, (i / N) as f64);
        let w = h[6] * x + h[7] * y + h[8];
        let (u, v) = ((h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w);
        let (x0, y0, a, b) = (u.floor() as i64, v.floor() as i64, u - u.floor(), v - v.floor());
        std::array::from_fn(|c| {
            ((at(x0, y0, c) * (1.0 - a) + at(x0 + 1, y0, c) * a) * (1.0 - b)
                + (at(x0, y0 + 1, c) * (1.0 - a) + at(x0 + 1, y0 + 1, c) * a) * b) as f32
        })
    };
    (0..N * N).map(point).collect()
}

struct Panel {
    place: String,
    number: String,
    red: bool,
    crop: Crop,
    smear: f64,
    /// Scene, robot and side: the same panel through a clip.
    track: (usize, Option<String>, String),
    frame: Option<i64>,
    scene: String,
}

/// The panel's middle in the picture, when all its corners have a place there.
fn middle(p: &serde_json::Value) -> Option<[f64; 2]> {
    let c = p["corners_px"].as_array()?;
    let mut sum = [0.0; 2];
    for q in c {
        sum = [sum[0] + q[0].as_f64()?, sum[1] + q[1].as_f64()?];
    }
    Some(sum.map(|v| v / c.len() as f64))
}

/// How far the panel's middle moves in the picture while the shutter is open, as a share of its width.
fn smear(frames: &[Frame], i: usize, robot: &serde_json::Value, p: &serde_json::Value) -> f64 {
    let rec = &frames[i].rec;
    let Some(here) = middle(p).filter(|_| !rec["sequence"].is_null()) else {
        return 0.0;
    };
    let far = [i.checked_sub(1), Some(i + 1)]
        .into_iter()
        .flatten()
        .filter_map(|j| Some(&frames.get(j)?.rec))
        .filter(|r| r["sequence"] == rec["sequence"])
        .flat_map(|r| items(&r["robots"]).iter().filter(|b| b["id"] == *robot))
        .flat_map(|b| items(&b["panels"]).iter().filter(|q| q["side"] == p["side"]))
        .filter_map(middle)
        .map(|q| (q[0] - here[0]).hypot(q[1] - here[1]))
        .fold(0.0, f64::max);
    far * num(&rec["exposure_s"]) * 60.0 / num(&p["box_width"])
}

/// Each whole, lit, labelled panel within 50 degrees and at least 18 px wide.
fn panels(at: usize, chunk: &Path, frames: &[Frame], i: usize) -> Result<Vec<Panel>> {
    let f = &frames[i];
    let (mut out, mut im) = (vec![], None);
    let sequence = f.rec["sequence"].as_str().map(String::from);
    for r in items(&f.rec["robots"]) {
        for p in items(&r["panels"]) {
            let clear = r["lit"] == true && p["labelled"] == true && num(&p["visible_share"]) >= 0.97;
            if !clear || num(&p["turn"]).abs() > 50f64.to_radians() || num(&p["box_width"]) < 18.0 {
                continue;
            }
            if im.is_none() {
                im = Some(picture(chunk, &f.stem)?);
            }
            let im = im.as_ref().unwrap();
            let q: [[f64; 2]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| num(&p["corners_px"][i][j]) as f32 as f64));
            if q.iter()
                .any(|c| c[0] < 2.0 || c[1] < 2.0 || c[0] > im.wide as f64 - 2.0 || c[1] > im.high as f64 - 2.0)
            {
                continue;
            }
            let side = p["side"].as_str().unwrap_or("");
            let quoted = sequence.as_ref().map_or("None".into(), |s| format!("'{s}'"));
            out.push(Panel {
                place: format!("{}/{} robot {} {side}", chunk.display(), f.stem, r["id"]),
                number: r["number"].as_str().unwrap_or("").into(),
                red: r["colour"] == "red",
                crop: warp(im, q),
                smear: smear(frames, i, &r["id"], p),
                track: (at, sequence.clone(), format!("robot {} {side}", r["id"])),
                frame: f.rec["frame"].as_i64(),
                scene: format!("('{}', {quoted})", chunk.display()),
            });
        }
    }
    Ok(out)
}

/// The panel's number without its brightness and color, as unit vectors for five small shifts.
fn shapes(crop: &Crop, sticker: bool, green: bool) -> Vec<Vec<f32>> {
    // A sticker's white print shows in the darkest channel; its bars, at both sides, would drown it.
    let (from, wide) = if sticker { (5, N - 10) } else { (0, N) };
    let g = |x: usize, y: usize| {
        let [b, g, r] = crop[y * N + from + x];
        if sticker {
            b.min(g).min(r)
        } else if green {
            g
        } else {
            b.max(g).max(r)
        }
    };
    let shift = |(dx, dy): (usize, usize)| {
        let v: Vec<f64> = (2..N - 2)
            .flat_map(|y| (2..wide - 2).map(move |x| (x, y)))
            .map(|(x, y)| g((x + wide - dx) % wide, (y + N - dy) % N) as f64)
            .collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let size = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>().sqrt().max(1e-6);
        v.iter().map(|x| ((x - mean) / size) as f32).collect()
    };
    [(0, 0), (1, 0), (wide - 1, 0), (0, 1), (0, N - 1)].map(shift).to_vec()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The `n` values farthest from zero.
fn strongest(mut v: Vec<f64>, n: usize) -> Vec<f64> {
    v.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
    v.truncate(n);
    v
}

fn redness(crop: &Crop) -> Vec<f64> {
    crop.iter().map(|p| (p[2] - p[0]) as f64).collect()
}

/// Share of red against blue in the brightest colored tenth: above 0 is red. None without clear color.
fn glow(crop: &Crop) -> Option<f64> {
    let top = strongest(redness(crop), N * N / 10);
    let m = mean(&top);
    let size = mean(&top.iter().map(|x| x.abs()).collect::<Vec<_>>());
    (m.abs() >= 12.0 && size <= 1.5 * m.abs()).then_some(m)
}

/// Like glow(), but of an LED panel's lit dots against its dark gaps, so that a colored lamp mirrored in it does not count.
fn dots(crop: &Crop) -> f64 {
    let d = redness(crop);
    let mut order: Vec<(f32, f64)> = crop.iter().map(|p| p.iter().sum()).zip(d).collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = order.len() / 5;
    let part = |s: &[(f32, f64)]| mean(&s.iter().map(|x| x.1).collect::<Vec<_>>());
    part(&order[order.len() - n..]) - part(&order[..n])
}

/// Like dots(), for a sticker's light bars at both sides against its plate, so that a beige plate or warm light does not count.
fn bars(crop: &Crop) -> f64 {
    let d = redness(crop);
    let cols = |keep: fn(usize) -> bool| -> Vec<f64> {
        (6..N - 6)
            .flat_map(|y| (0..N).map(move |x| (x, y)))
            .filter(|(x, _)| keep(*x))
            .map(|(x, y)| d[y * N + x])
            .collect()
    };
    let plate = median(cols(|x| (8..N - 8).contains(&x)));
    let edge: Vec<f64> = cols(|x| !(5..N - 5).contains(&x)).iter().map(|x| x - plate).collect();
    let n = edge.len() / 5;
    mean(&strongest(edge, n))
}

/// Hardly any contrast after a light blur: the panel shows nothing.
fn blank(crop: &Crop) -> bool {
    let g: Vec<f32> = crop.iter().map(|p| p[0].max(p[1]).max(p[2])).collect();
    let fold = |i: i64| {
        (if i < 0 {
            -i
        } else if i >= N as i64 {
            2 * N as i64 - 2 - i
        } else {
            i
        }) as usize
    };
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for i in 0..N * N {
        let mut s = 0.0;
        for (dy, a) in [(-1, 0.25f32), (0, 0.5), (1, 0.25)] {
            for (dx, b) in [(-1, 0.25f32), (0, 0.5), (1, 0.25)] {
                s += a * b * g[fold((i / N) as i64 + dy) * N + fold((i % N) as i64 + dx)];
            }
        }
        (lo, hi) = (lo.min(s), hi.max(s));
    }
    hi - lo < 14.0
}

/// A lamp mirrored in a sticker panel whitens most of its face.
fn washed(crop: &[[f32; 3]]) -> bool {
    let face = || (2..N - 2).flat_map(|y| (7..N - 7).map(move |x| y * N + x));
    let white = face().filter(|&i| crop[i].iter().all(|v| *v > 170.0)).count();
    white as f64 > 0.6 * face().count() as f64
}

struct Seen {
    bad: Vec<String>,
    /// None when it is too unclear to count.
    number: Option<String>,
}

/// How well the panel shows each number, by green or its brightest color, and the best of them.
fn scores<'a>(lib: &'a Library, p: &Panel, green: bool) -> (Vec<(f64, &'a str)>, (f64, &'a str)) {
    let own = shapes(&p.crop, lib.sticker, green);
    // Never a panel of the same scene.
    let like: Vec<(f32, &str)> = (0..lib.shapes.len())
        .filter(|&i| !lib.scenes[i].contains(&p.scene))
        .map(|i| {
            (
                own.iter()
                    .map(|o| o.iter().zip(&lib.shapes[i]).map(|(a, b)| a * b).sum::<f32>())
                    .fold(f32::MIN, f32::max),
                lib.numbers[i].as_str(),
            )
        })
        .collect();
    let score = |n: &str| {
        let mut v: Vec<f64> = like.iter().filter(|x| x.1 == n).map(|x| x.0 as f64).collect();
        v.sort_by(|a, b| b.total_cmp(a));
        v.truncate(3);
        mean(&v)
    };
    let all: Vec<(f64, &str)> = lib.kinds.iter().map(|k| (score(k), k.as_str())).collect();
    let best = all.iter().fold((f64::MIN, ""), |a, b| if b.0 > a.0 { *b } else { a });
    (all, best)
}

fn read(lib: &Library, p: &Panel) -> Seen {
    let (mut all, (mut best, mut seen)) = scores(lib, p, false);
    if !lib.sticker && (seen != p.number || best < 0.6) {
        // A bright panel that also glows is at full scale in its own color: only green still shows the number.
        let (every, top) = scores(lib, p, true);
        if top.1 == p.number && top.0 >= 0.6 {
            (all, (best, seen)) = (every, top);
        }
    }
    let gap = best - all.iter().find(|x| *x.1 == p.number).map_or(-1.0, |x| x.0);
    let name = |red: bool| if red { "red" } else { "blue" };
    let mut bad = vec![];
    if let Some(hue) = glow(&p.crop) {
        let sure = if lib.sticker { bars(&p.crop) } else { dots(&p.crop) };
        if (hue > 0.0) != p.red && (sure > 0.0) != p.red {
            bad.push(format!("shows {}, record says {}", name(hue > 0.0), name(p.red)));
        }
    }
    let dark = blank(&p.crop);
    if dark || best < 0.6 || seen != p.number && (gap < 0.08 || best < 0.7 || p.smear > 0.12 || lib.sticker && washed(&p.crop)) {
        if dark && p.crop.iter().flatten().map(|x| *x as f64).sum::<f64>() / ((N * N * 3) as f64) < 60.0 {
            bad.push(format!("is dark, record says lit {}", p.number));
        }
        return Seen { bad, number: None };
    }
    if seen != p.number {
        bad.push(format!(
            "shows {seen} ({best:.2} against {:.2}), record says {}",
            best - gap,
            p.number
        ));
    }
    Seen {
        bad,
        number: Some(seen.into()),
    }
}

fn apart(a: &Crop, b: impl Fn(usize, usize) -> f32) -> f64 {
    a.iter()
        .enumerate()
        .map(|(i, p)| (0..3).map(|c| (p[c] - b(i, c)).abs() as f64).sum::<f64>())
        .sum::<f64>()
        / (N * N * 3) as f64
}

/// The report's lines, and whether every panel shows what its record says.
pub fn report(lib: &Library, chunks: &[(PathBuf, Vec<Frame>)]) -> Result<(Vec<String>, bool)> {
    let work: Vec<(usize, &Path, &[Frame], usize)> = chunks
        .iter()
        .enumerate()
        .flat_map(|(i, (c, f))| (0..f.len()).map(move |j| (i, c.as_path(), f.as_slice(), j)))
        .collect();
    let found: Vec<(Panel, Seen)> = work
        .par_iter()
        .map(|(i, c, f, j)| {
            Ok(panels(*i, c, f, *j)?
                .into_iter()
                .map(|p| (read(lib, &p), p))
                .map(|(s, p)| (p, s))
                .collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    let (mut bad, mut n, mut unclear) = (vec![], 0, 0);
    let mut tracks: Vec<(&Panel, Vec<(&Panel, &Seen)>)> = vec![];
    for (p, s) in &found {
        bad.extend(s.bad.iter().map(|b| format!("{}: {b}", p.place)));
        if s.number.is_some() {
            n += 1;
        } else {
            unclear += 1;
        }
        match tracks.iter_mut().find(|t| t.0.track == p.track) {
            Some(t) => t.1.push((p, s)),
            None => tracks.push((p, vec![(p, s)])),
        }
    }
    let title = |p: &Panel| {
        format!(
            "{} {} {}",
            chunks[p.track.0].0.display(),
            p.track.1.as_deref().unwrap_or(""),
            p.track.2
        )
    };
    for (p, t) in tracks.iter().filter(|t| t.0.track.1.is_some()) {
        let mut counts: Vec<(&str, usize)> = vec![];
        for s in t.iter().filter_map(|x| x.1.number.as_deref()) {
            match counts.iter_mut().find(|c| c.0 == s) {
                Some(c) => c.1 += 1,
                None => counts.push((s, 1)),
            }
        }
        if counts.len() > 1 {
            let all = counts.iter().map(|(k, c)| format!("'{k}': {c}")).collect::<Vec<_>>().join(", ");
            bad.push(format!("{}: changes its number: {{{all}}}", title(p)));
        }
    }
    for (p, t) in &tracks {
        // A stale picture shows up in every second frame.
        let film = |k: i64| t.iter().rev().find(|x| x.0.frame == Some(k)).map(|x| &x.0.crop);
        let jump = |x: &(&Panel, &Seen)| {
            let (a, b, c) = (film(x.0.frame?)?, film(x.0.frame? + 1)?, film(x.0.frame? + 2)?);
            Some(apart(b, |i, k| (a[i][k] + c[i][k]) / 2.0) - apart(a, |i, k| c[i][k]) / 2.0)
        };
        let jumps: Vec<f64> = t.iter().filter_map(jump).collect();
        // In nearly every frame: a lamp mirrored in the panel comes and goes.
        if jumps.len() >= 3 && percentile(jumps.clone(), 20.0) > 12.0 {
            bad.push(format!("{}: flips between two looks by {:.0} of 255", title(p), median(jumps)));
        }
    }
    let mut out: Vec<String> = bad.iter().take(20).map(|b| format!("  {b}")).collect();
    out.push(format!("{n} panels read, {unclear} unclear, {} wrong", bad.len()));
    Ok((out, bad.is_empty()))
}
