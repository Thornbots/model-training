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

/// Light bar boxes, left then right; front surface at z = light_bar_depth_m.
pub fn light_bars(g: &Geometry) -> [Mesh; 2] {
    let size = [g.light_bar_width_m, g.light_bar_length_m, g.light_bar_depth_m];
    let z = g.light_bar_depth_m / 2.0;
    let x = g.light_bar_spacing_m / 2.0;
    [cuboid([-x, 0.0, z], size), cuboid([x, 0.0, z], size)]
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
    let mut m = Mesh::default();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let v: Vec<f64> = it.take(3).map(|s| s.parse::<f64>()).collect::<Result<_, _>>()?;
                if v.len() != 3 {
                    bail!("bad vertex line: {line}");
                }
                let p = [
                    (v[axes[0]] + cad.offset_mm[0]) / 1000.0 * sx,
                    (v[axes[1]] + cad.offset_mm[1]) / 1000.0,
                    (v[axes[2]] + cad.offset_mm[2]) / 1000.0,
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
