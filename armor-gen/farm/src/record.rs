//! Checks scene records against labels, masks and depth, like scripts/check_record.py and with the same words.
use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde_json::Value;

use crate::geom::*;

pub struct Frame {
    pub stem: String,
    pub rec: Value,
}

pub struct Map {
    pub wide: usize,
    pub high: usize,
    pub bits: u8,
    pub px: Vec<u16>,
}

pub fn frames(chunk: &Path) -> Result<Vec<Frame>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(chunk.join("record"))
        .with_context(|| format!("{} has no record/", chunk.display()))?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();
    files
        .par_iter()
        .map(|p| {
            let rec = serde_json::from_slice(&std::fs::read(p)?).with_context(|| p.display().to_string())?;
            Ok(Frame {
                stem: p.file_stem().unwrap().to_string_lossy().into_owned(),
                rec,
            })
        })
        .collect()
}

/// A gray PNG of 8 or 16 bits; None when there is none.
fn gray(path: &Path) -> Result<Option<Map>> {
    let Ok(file) = std::fs::File::open(path) else { return Ok(None) };
    let mut r = png::Decoder::new(std::io::BufReader::new(file)).read_info()?;
    let mut buf = vec![0; r.output_buffer_size()];
    let i = r.next_frame(&mut buf)?;
    let bits = if i.color_type == png::ColorType::Grayscale {
        i.bit_depth as u8
    } else {
        0
    };
    let px = match bits {
        16 => buf[..i.buffer_size()]
            .chunks_exact(2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]))
            .collect(),
        _ => buf[..i.buffer_size()].iter().map(|&b| b as u16).collect(),
    };
    Ok(Some(Map {
        wide: i.width as usize,
        high: i.height as usize,
        bits,
        px,
    }))
}

type Faults = Vec<(String, String)>;

fn camera_fault(before: &Value, rec: &Value, dt: f64) -> Option<(String, String)> {
    let (ca, cb) = (&before["camera"], &rec["camera"]);
    let (a, b) = (m4(&ca["T_world_cam"]), m4(&cb["T_world_cam"]));
    let step = |i: usize, j: usize| (0..3).map(|k| a[k][i] * b[k][j]).sum::<f64>();
    let turn = [step(2, 1) - step(1, 2), step(0, 2) - step(2, 0), step(1, 0) - step(0, 1)].map(|x| x / 2.0 / dt);
    let (ra, rb) = (v3(&ca["spin_cam"]), v3(&cb["spin_cam"]));
    // The mean rate lies between the two.
    let spin = norm(std::array::from_fn(|i| {
        turn[i] - turn[i].max(ra[i].min(rb[i])).min(ra[i].max(rb[i]))
    }));
    let (va, vb) = (v3(&ca["velocity_world"]), v3(&cb["velocity_world"]));
    let v = norm(std::array::from_fn(|i| (b[i][3] - a[i][3]) / dt - (va[i] + vb[i]) / 2.0));
    (v > 0.03 || spin > 0.1).then(|| ("camera".into(), format!("{v:.3} m/s, {spin:.3} rad/s")))
}

/// Faults of one base or outpost.
fn structure(rec: &Value, w: &Value, before: Option<(&Value, f64)>, depth: Option<&Map>, cam: &M4, bad: &mut Faults) {
    let (t, name) = (
        m4(&w["T_world_structure"]),
        format!("{} {}", w["kind"].as_str().unwrap_or("?"), w["id"]),
    );
    let panels = items(&w["panels"]);
    if w["kind"] != "base" && w["kind"] != "outpost"
        || (t[2][2] - 1.0).abs() > 1e-5
        || w["lit"] != true && panels.iter().any(|p| p["labelled"] == true)
    {
        bad.push(("structure".into(), format!("{name}: kind, tilt or an unlit panel with a label")));
    }
    if let Some((b, dt)) = before {
        let same = items(&b["structures"]).iter().find(|q| q["id"] == w["id"]).is_some_and(|o| {
            let a = m4(&o["T_world_structure"]);
            let turn = t[1][0].atan2(t[0][0]) - a[1][0].atan2(a[0][0]) - num(&w["spin"]) * dt;
            (turn - (turn / TAU).round_ties_even() * TAU).abs() <= 1e-3 && norm(std::array::from_fn(|i| t[i][3] - a[i][3])) <= 1e-4
        });
        if !same {
            bad.push((
                "structure".into(),
                format!("{name}: moved, new, or not turning as its spin says"),
            ));
        }
    }
    let Some(depth) = depth else { return };
    for p in panels {
        let wide = num(&p["box_width"]);
        if !(num(&p["visible_share"]) >= 0.97 && num(&p["turn"]) <= 1.0 && wide >= 24.0) {
            continue;
        }
        let at = |i: usize| (items(&p["corners_px"]).iter().map(|c| num(&c[i])).sum::<f64>() / 8.0).round_ties_even() as i64;
        let (x, y, m) = (at(0), at(1), m4(&p["T_world_panel"]));
        let near = (y - 1..y + 2).flat_map(|v| (x - 1..x + 2).map(move |u| (u, v)));
        let near = near.filter(|&(u, v)| u >= 0 && v >= 0 && u < depth.wide as i64 && v < depth.high as i64);
        let seen = median(near.map(|(u, v)| depth.px[v as usize * depth.wide + u as usize] as f64).collect()) / 1000.0;
        let far = apply(cam, [m[0][3], m[1][3], m[2][3]])[2];
        let spin = Some(&rec["camera"]["spin_cam"])
            .filter(|s| s.is_array())
            .map_or(0.0, |s| norm(v3(s)));
        let smear = spin * num(&rec["camera"]["K"]["fx"]) * rec["exposure_s"].as_f64().unwrap_or(0.0) / wide;
        if (seen - far).abs() > 0.04 + 0.1 * smear {
            bad.push(("structure".into(), format!("{name}: panel depth {seen:.3} m, true {far:.3}")));
        }
    }
}

/// Faults of one record, and how far depth is from each clear panel in metres.
fn check(rec: &Value, labels: &[Vec<f64>], before: Option<&Value>, maps: Option<(&Map, &Map)>) -> (Faults, Vec<f64>) {
    let (mut bad, mut gaps, mut used) = (Faults::new(), vec![], vec![false; labels.len()]);
    let dt = before.map(|b| num(&rec["time_s"]) - num(&b["time_s"]));
    if let (Some(b), Some(dt)) = (before, dt.filter(|d| *d < 0.1)) {
        bad.extend(camera_fault(b, rec, dt));
    }
    let k = &rec["camera"]["K"];
    let (fx, fy, cx, cy) = (num(&k["fx"]), num(&k["fy"]), num(&k["cx"]), num(&k["cy"]));
    let (wide, high) = (num(&rec["width"]), num(&rec["height"]));
    let cam = inverse(&m4(&rec["camera"]["T_world_cam"]));
    for r in items(&rec["robots"]) {
        let (t, st, id) = (m4(&r["T_world_robot"]), list(&r["state14"]), &r["id"]);
        for (k, p) in items(&r["panels"]).iter().enumerate() {
            let side = p["side"].as_str().unwrap_or("");
            let tp = m4(&p["T_robot_panel"]);
            let centre = apply(&t, [tp[0][3], tp[1][3], tp[2][3]]);
            let corners = items(&p["corners_px"]);
            for (c, b) in items(&p["corners_robot"]).iter().zip(corners) {
                let q = apply(&cam, apply(&t, v3(c)));
                if b.is_null() || q[2] <= 0.05 {
                    continue;
                }
                let (bx, by) = (num(&b[0]), num(&b[1]));
                let off = (q[0] / q[2] * fx + cx - bx).abs().max((q[1] / q[2] * fy + cy - by).abs());
                if off > 0.1 + 1e-3 * bx.abs().max(by.abs()) {
                    bad.push(("corners".into(), format!("robot {id} {side}: {off:.2} px")));
                }
            }
            if t[2][2] > 0.99999 {
                // Level: the tracker's own formula must give the panel.
                let (rad, dz) = if k % 2 == 0 { (st[11], st[12]) } else { (st[13], -st[12]) };
                let yaw = st[9] + k as f64 * PI / 2.0;
                let off = norm(sub([st[0] + rad * yaw.cos(), st[1] + rad * yaw.sin(), st[2] + dz], centre));
                if off > 0.012 {
                    bad.push(("state14".into(), format!("robot {id} {side}: {:.1} mm off", off * 1000.0)));
                }
            }
            let tilt = tp[2][2].asin().to_degrees();
            if !(tilt > 9.0 && tilt < 21.0) {
                bad.push(("tilt".into(), format!("robot {id} {side}: {tilt:.1}")));
            }
            if p["labelled"] == true {
                let fits = |q: &Vec<f64>| {
                    q[0] as i64 == num(&r["class_id"]) as i64
                        && q[5..].chunks_exact(3).zip(corners).all(|(c, b)| {
                            c[2] == 0.0 || !b.is_null() && (c[0] * wide - num(&b[0])).abs() < 0.6 && (c[1] * high - num(&b[1])).abs() < 0.6
                        })
                };
                match (0..labels.len()).find(|&i| !used[i] && fits(&labels[i])) {
                    Some(i) => used[i] = true,
                    None => bad.push(("label".into(), format!("robot {id} {side}: labelled, but no matching line"))),
                }
            }
        }
        if !(0.17..=0.45).contains(&st[11]) || !(0.17..=0.45).contains(&st[13]) || st[12].abs() > 0.15 {
            bad.push((
                "limits".into(),
                format!("robot {id}: r {:.3} {:.3} dz {:.3}", st[11], st[13], st[12]),
            ));
        }
        if let (Some(b), Some(dt)) = (before, dt) {
            match items(&b["robots"]).iter().find(|q| q["id"] == *id) {
                Some(o) if o["design"] == r["design"] => {
                    let a = list(&o["state14"]);
                    let v = norm(std::array::from_fn(|i| (st[i] - a[i]) / dt - (a[3 + i] + st[3 + i]) / 2.0));
                    let turn = st[9] - a[9];
                    let spin = (turn - (turn / TAU).round_ties_even() * TAU) / dt - (a[10] + st[10]) / 2.0;
                    if dt < 0.1 && (v > 0.03 || t[2][2] > 0.99999 && spin.abs() > 0.1) {
                        bad.push(("motion".into(), format!("robot {id}: {v:.3} m/s, {spin:.3} rad/s")));
                    }
                }
                _ => bad.push(("ids".into(), format!("robot {id} is new"))),
            }
        }
        if let (Some((mask, depth)), true) = (maps, num(&r["visible_share"]) != 0.0) {
            let own = num(id) as u16;
            let seen: Vec<f64> = mask
                .px
                .iter()
                .zip(&depth.px)
                .filter(|(m, _)| **m == own)
                .map(|(_, d)| *d as f64)
                .collect();
            if seen.len() > 200 {
                let (near, mid) = (median(seen) / 1000.0, apply(&cam, [st[0], st[1], st[2]])[2]);
                if !(mid - 0.55 < near && near < mid + 0.35) {
                    bad.push(("depth".into(), format!("robot {id}: {near:.2} m, centre at {mid:.2}")));
                }
            }
        }
    }
    let mut labelled = 0;
    for r in items(&rec["robots"]) {
        for p in items(&r["panels"]) {
            labelled += (p["labelled"] == true) as usize;
            let clear =
                p["labelled"] == true && num(&p["visible_share"]) >= 0.97 && num(&p["turn"]).abs() <= 1.0 && num(&p["box_width"]) >= 24.0;
            let Some((_, depth)) = maps.filter(|_| clear) else { continue };
            let mean = |v: &Value, i: usize| items(v).iter().map(|c| num(&c[i])).sum::<f64>() / items(v).len() as f64;
            let c = &p["corners_robot"];
            let mid = apply(&cam, apply(&m4(&r["T_world_robot"]), [mean(c, 0), mean(c, 1), mean(c, 2)]))[2];
            let at = |i| (mean(&p["corners_px"], i) / 2.0).round_ties_even() as i64;
            let (x, y) = (at(0), at(1));
            let near = (y - 1..y + 2).flat_map(|v| (x - 1..x + 2).map(move |u| (u, v)));
            let near = near.filter(|&(u, v)| u >= 0 && v >= 0 && u < depth.wide as i64 && v < depth.high as i64);
            let seen = median(near.map(|(u, v)| depth.px[v as usize * depth.wide + u as usize] as f64).collect()) / 1000.0;
            // A fast head smears the depth of a slanted panel: each pixel is from another moment of the exposure.
            let spin = Some(&rec["camera"]["spin_cam"])
                .filter(|s| s.is_array())
                .map_or(0.0, |s| norm(v3(s)));
            let smear = spin * fx * rec["exposure_s"].as_f64().unwrap_or(0.0) / num(&p["box_width"]);
            if (seen - mid).abs() > 0.03 + 0.1 * smear {
                bad.push((
                    "panel depth".into(),
                    format!("robot {} {}: {seen:.3} m, true {mid:.3}", r["id"], p["side"].as_str().unwrap_or("")),
                ));
            }
            gaps.push(seen - mid);
        }
    }
    for w in items(&rec["structures"]).iter().filter(|w| !w["kind"].is_null()) {
        structure(rec, w, before.zip(dt), maps.map(|m| m.1), &cam, &mut bad);
    }
    let robots = labels.iter().filter(|q| (q[0] as i64) < 8).count();
    if robots != labelled {
        bad.push(("label".into(), format!("{robots} robot labels")));
    }
    (bad, gaps)
}

/// The report's lines, and whether there is no fault.
pub fn report(chunks: &[(PathBuf, Vec<Frame>)]) -> Result<(Vec<String>, bool)> {
    let (mut out, mut kinds, mut gaps) = (vec![], Vec::<(String, usize)>::new(), vec![]);
    let (mut n, mut robots) = (0, 0);
    for (chunk, frames) in chunks {
        let name = chunk.file_name().unwrap_or_default().to_string_lossy();
        let found: Vec<(Faults, Vec<f64>, Vec<&str>)> = (0..frames.len())
            .into_par_iter()
            .map(|i| {
                let f = &frames[i];
                let text = std::fs::read_to_string(chunk.join("labels").join(format!("{}.txt", f.stem)))?;
                let labels: Vec<Vec<f64>> = text
                    .lines()
                    .map(|l| l.split_whitespace().map(|x| x.parse().unwrap_or(f64::NAN)).collect())
                    .collect();
                let (mask, depth) = (
                    gray(&chunk.join("mask").join(format!("{}.png", f.stem)))?,
                    gray(&chunk.join("depth").join(format!("{}.png", f.stem)))?,
                );
                let mut missing = vec![];
                if chunk.join("images").join(format!("{}.jpg", f.stem)).exists() {
                    let size = (num(&f.rec["width"]) as usize / 2, num(&f.rec["height"]) as usize / 2);
                    for (what, m, bits) in [("mask", &mask, 8), ("depth", &depth, 16)] {
                        if !m.as_ref().is_some_and(|m| (m.wide, m.high) == size && m.bits == bits) {
                            missing.push(what);
                        }
                    }
                }
                let before = i
                    .checked_sub(1)
                    .map(|j| &frames[j].rec)
                    .filter(|b| !f.rec["sequence"].is_null() && b["sequence"] == f.rec["sequence"]);
                let maps = mask.as_ref().zip(depth.as_ref()).filter(|_| missing.is_empty());
                let (bad, gaps) = check(&f.rec, &labels, before, maps);
                Ok((bad, gaps, missing))
            })
            .collect::<Result<_>>()?;
        for (f, (bad, near, missing)) in frames.iter().zip(found) {
            let mut count = |kind: &str| match kinds.iter_mut().find(|k| k.0 == kind) {
                Some(k) => {
                    k.1 += 1;
                    k.1
                }
                None => {
                    kinds.push((kind.into(), 1));
                    1
                }
            };
            for what in missing {
                count(&format!("{what} missing or wrong size"));
            }
            for (kind, text) in bad {
                if count(&kind) <= 5 {
                    out.push(format!("{name}/{} {kind}: {text}", f.stem));
                }
            }
            gaps.extend(near);
            robots += items(&f.rec["robots"]).len();
        }
        n += frames.len();
    }
    let all = kinds.iter().map(|(k, c)| format!("'{k}': {c}")).collect::<Vec<_>>().join(", ");
    out.push(format!(
        "{n} records, {robots} robots, faults: {}",
        if kinds.is_empty() { "none".into() } else { format!("{{{all}}}") }
    ));
    if !gaps.is_empty() {
        let (mean, far) = (
            gaps.iter().sum::<f64>() / gaps.len() as f64,
            percentile(gaps.iter().map(|g| g.abs()).collect(), 99.0),
        );
        out.push(format!(
            "depth at {} panels: off by {:.1} mm on average, {:.1} mm at most in 99%",
            gaps.len(),
            mean * 1000.0,
            far * 1000.0
        ));
    }
    Ok((out, kinds.is_empty()))
}
