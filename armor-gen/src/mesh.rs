//! Triangle meshes for the panel parts (panel frame, metres).
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::config::{FrameCad, Geometry};
use crate::geometry::V3;

#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    /// Empty: the consumer computes flat normals (glTF default).
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

impl Mesh {
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &self.positions {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        (lo, hi)
    }
}

fn f(v: V3) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

/// Axis-aligned box with per-face normals.
pub fn cuboid(center: V3, size: V3) -> Mesh {
    let h = [size[0] / 2.0, size[1] / 2.0, size[2] / 2.0];
    let mut m = Mesh::default();
    // (normal axis, sign)
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = m.positions.len() as u32;
            let mut n = [0.0; 3];
            n[axis] = sign;
            for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let mut p = center;
                p[axis] += sign * h[axis];
                p[u] += su * h[u];
                p[v] += sv * h[v];
                m.positions.push(f(p));
                m.normals.push(f(n));
                m.uvs.push([(su as f32 + 1.0) / 2.0, (sv as f32 + 1.0) / 2.0]);
            }
            // Counter-clockwise seen from outside.
            if sign > 0.0 {
                m.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
            } else {
                m.indices.extend([base, base + 2, base + 1, base, base + 3, base + 2]);
            }
        }
    }
    m
}

/// Face quad facing +z; glTF UV (0,0) is the image's top-left.
pub fn face_quad(g: &Geometry) -> Mesh {
    let (w, h, z) = (g.face_width_m / 2.0, g.face_height_m / 2.0, g.face_offset_m);
    Mesh {
        positions: vec![f([-w, h, z]), f([w, h, z]), f([w, -h, z]), f([-w, -h, z])],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        indices: vec![0, 3, 2, 0, 2, 1],
    }
}

/// Prism over a convex polygon (counter-clockwise from the front) between two depths, flat shaded.
fn prism(outline: &[[f64; 2]], back: f64, front: f64) -> Mesh {
    let mut m = Mesh::default();
    let mut fan = |ring: Vec<V3>| {
        let base = m.positions.len() as u32;
        m.positions.extend(ring.iter().map(|p| f(*p)));
        for i in 1..ring.len() as u32 - 1 {
            m.indices.extend([base, base + i, base + i + 1]);
        }
    };
    let at = |p: &[f64; 2], z: f64| [p[0], p[1], z];
    fan(outline.iter().map(|p| at(p, front)).collect());
    fan(outline.iter().rev().map(|p| at(p, back)).collect());
    for (i, a) in outline.iter().enumerate() {
        let b = &outline[(i + 1) % outline.len()];
        fan(vec![at(a, back), at(b, back), at(b, front), at(a, front)]);
    }
    m
}

/// Light bars, left then right: boxes or the lit outline; front surface at z = light_bar_front_m, or their depth.
pub fn light_bars(g: &Geometry) -> [Mesh; 2] {
    let size = [g.light_bar_width_m, g.light_bar_length_m, g.light_bar_depth_m];
    let z = g.light_bar_front_m.unwrap_or(g.light_bar_depth_m) - g.light_bar_depth_m / 2.0;
    let x = g.light_bar_spacing_m / 2.0;
    if let Some(right) = &g.light_bar_outline_m {
        let left: Vec<_> = right.iter().rev().map(|p| [-p[0], p[1]]).collect();
        let front = z + g.light_bar_depth_m / 2.0;
        return [&left, right].map(|o| prism(o, front - g.light_bar_depth_m, front));
    }
    [cuboid([-x, 0.0, z], size), cuboid([x, 0.0, z], size)]
}

/// Triangle strip between two closed loops of equal length, flat shaded.
fn stitch(m: &mut Mesh, a: &[V3], b: &[V3]) {
    let n = a.len();
    for i in 0..n {
        let j = (i + 1) % n;
        let base = m.positions.len() as u32;
        m.positions.extend([f(a[i]), f(a[j]), f(b[j]), f(b[i])]);
        // Loops run clockwise seen from the front: wind outward.
        m.indices.extend([base, base + 2, base + 1, base, base + 3, base + 2]);
    }
}

/// 2027 LED armor housing, 141 x 125 x 22 mm: side bumps, cut corners, sloped front
/// edges and a chamfered window opening. The window centre is the origin, so the front
/// surface is at z = +recess. Dimensions in mm, measured from the published drawings.
pub fn led_housing(recess_mm: f64) -> Mesh {
    let full = |r: &[(f64, f64, f64)]| -> Vec<V3> {
        let right = r.iter().map(|&(x, y, z)| (x, y, z));
        let left = r.iter().rev().map(|&(x, y, z)| (-x, y, z));
        right
            .chain(left)
            .map(|(x, y, z)| [x / 1000.0, y / 1000.0, (z + recess_mm) / 1000.0])
            .collect()
    };
    // Right half from the top; z relative to the front surface.
    let half = |p: [(f64, f64, f64); 4]| -> Vec<(f64, f64, f64)> {
        p.iter().copied().chain(p.iter().rev().map(|&(x, y, z)| (x, -y, z))).collect()
    };
    let at = |p: [(f64, f64); 4], z: f64| p.map(|(x, y)| (x, y, z));
    let outline = [(58.8, 62.5), (67.5, 53.8), (67.5, 30.2), (70.5, 26.9)];
    let back = full(&half(at(outline, -22.0)));
    let shoulder = full(&half([
        (58.8, 62.5, -1.9),
        (67.5, 53.8, -1.9),
        (67.5, 30.2, -1.6),
        (70.5, 26.9, -4.8),
    ]));
    let front = full(&half([(54.6, 56.6, 0.0), (64.1, 47.1, 0.0), (64.1, 29.6, 0.0), (61.9, 26.0, 0.0)]));
    // Window octagon with two extra points per side so every loop has 16 vertices.
    let window = |hw: f64, hh: f64, z: f64| full(&half(at([(hw - 7.0, hh), (hw, hh - 7.0), (hw, 29.6), (hw, 26.0)], z)));
    let chamfer = window(59.5, 51.95, 0.0);
    let lip = window(57.65, 50.1, -0.8);
    let inner = window(57.65, 50.1, -recess_mm - 0.5);
    let mut m = Mesh::default();
    for pair in [
        [&back, &shoulder],
        [&shoulder, &front],
        [&front, &chamfer],
        [&chamfer, &lip],
        [&lip, &inner],
    ] {
        stitch(&mut m, pair[0], pair[1]);
    }
    // Back cover.
    let base = m.positions.len() as u32;
    m.positions.extend(back.iter().map(|p| f(*p)));
    for i in 1..back.len() as u32 - 1 {
        m.indices.extend([base, base + i, base + i + 1]);
    }
    m
}

/// Procedural backing plate behind z = 0.
pub fn plate(g: &Geometry) -> Mesh {
    cuboid(
        [0.0, 0.0, -g.plate_thickness_m / 2.0],
        [g.plate_width_m, g.plate_height_m, g.plate_thickness_m],
    )
}

fn axis_index(name: &str) -> Result<usize> {
    Ok(match name {
        "x" => 0,
        "y" => 1,
        "z" => 2,
        _ => bail!("frame_cad.axes entries must be x, y or z, got {name}"),
    })
}

/// Load an OBJ (positions and faces only) and remap it into the panel frame.
pub fn load_frame_cad(path: &Path, cad: &FrameCad, g: &Geometry) -> Result<Mesh> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let axes = [axis_index(&cad.axes[0])?, axis_index(&cad.axes[1])?, axis_index(&cad.axes[2])?];
    let sx = g.light_bar_spacing_m / cad.fit_bar_spacing_m;
    let (sin, cos) = cad.rotate_deg.to_radians().sin_cos();
    let mut m = Mesh::default();
    let mut skip = false;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("o" | "g") => skip = it.next().is_some_and(|name| cad.skip_objects.iter().any(|s| s == name)),
            Some("f") if skip => {}
            Some("v") => {
                let v: Vec<f64> = it.take(3).map(|s| s.parse::<f64>()).collect::<Result<_, _>>()?;
                if v.len() != 3 {
                    bail!("bad vertex line: {line}");
                }
                let p = [
                    (v[axes[0]] + cad.offset_mm[0]) / 1000.0 * sx,
                    (v[axes[1]] * cos + v[axes[2]] * sin + cad.offset_mm[1]) / 1000.0,
                    (v[axes[2]] * cos - v[axes[1]] * sin + cad.offset_mm[2]) / 1000.0,
                ];
                m.positions.push(f(p));
            }
            Some("f") => {
                let ids: Vec<u32> = it
                    .map(|s| {
                        let raw: i64 = s.split('/').next().unwrap_or("").parse()?;
                        let n = m.positions.len() as i64;
                        let i = if raw < 0 { n + raw } else { raw - 1 };
                        if i < 0 || i >= n {
                            bail!("face index {raw} out of range");
                        }
                        Ok(i as u32)
                    })
                    .collect::<Result<_>>()?;
                for k in 1..ids.len().saturating_sub(1) {
                    m.indices.extend([ids[0], ids[k], ids[k + 1]]);
                }
            }
            _ => {}
        }
    }
    if m.indices.is_empty() {
        bail!("{} has no faces", path.display());
    }
    // The remap may mirror the mesh; keep triangles wound outward.
    let det = {
        let mut perm = [[0.0f64; 3]; 3];
        for (row, &a) in axes.iter().enumerate() {
            perm[row][a] = 1.0;
        }
        perm[0][0] * (perm[1][1] * perm[2][2] - perm[1][2] * perm[2][1]) - perm[0][1] * (perm[1][0] * perm[2][2] - perm[1][2] * perm[2][0])
            + perm[0][2] * (perm[1][0] * perm[2][1] - perm[1][1] * perm[2][0])
    };
    if det < 0.0 {
        for t in m.indices.chunks_mut(3) {
            t.swap(1, 2);
        }
    }
    Ok(m)
}
