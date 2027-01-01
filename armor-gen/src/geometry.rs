//! Panel frame, keypoints and mount transforms.
//!
//! Panel frame: origin at the plate's front-surface centre, +x toward the right
//! light bar (viewer's right on an upright frontal view), +y up along the bars,
//! +z the outward normal. glTF meshes use this frame directly.
use crate::config::{Geometry, Mount};

pub type V3 = [f64; 3];
pub type M3 = [[f64; 3]; 3];

/// Keypoint names, YOLO-pose order: the panel's own corners with the number upright.
pub const KEYPOINT_NAMES: [&str; 4] = ["TL", "TR", "BR", "BL"];
/// Horizontal flip permutation for the image-ordered keypoints.
pub const FLIP_IDX: [usize; 4] = [1, 0, 3, 2];

pub fn mat_vec(m: &M3, v: &V3) -> V3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub fn mat_mul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for (i, row) in r.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

pub fn add(a: &V3, b: &V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[cfg(test)]
pub fn sub(a: &V3, b: &V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(test)]
pub fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
pub fn norm(a: &V3) -> f64 {
    dot(a, a).sqrt()
}

/// URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) Ry(pitch) Rx(roll).
pub fn rpy_matrix(rpy: &V3) -> M3 {
    let (sr, cr) = rpy[0].sin_cos();
    let (sp, cp) = rpy[1].sin_cos();
    let (sy, cy) = rpy[2].sin_cos();
    [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
}

/// Panel frame -> URDF armor link frame (link +x is the outward normal,
/// +y the panel's right, +z up). Same as v8's `panel_rotation`.
pub const PANEL_TO_LINK: M3 = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

/// Keypoint plane: the bars' front surface, or the LED window (the panel origin).
fn keypoint_z(g: &Geometry) -> f64 {
    if g.led_panel.is_some() {
        0.0
    } else {
        g.light_bar_front_m.unwrap_or(g.light_bar_depth_m)
    }
}

/// Light-bar centreline ends (LED panels: end LEDs of the straight border columns), panel frame, TL TR BR BL.
pub fn panel_keypoints(g: &Geometry) -> [V3; 4] {
    let (x, y, z) = (g.light_bar_spacing_m / 2.0, g.light_bar_length_m / 2.0, keypoint_z(g));
    [[-x, y, z], [x, y, z], [x, -y, z], [-x, -y, z]]
}

/// Corners of the labelled box region (panel frame), as v8: bar centres plus
/// a margin across, a fixed half height along the bars.
pub fn label_box_corners(g: &Geometry) -> [V3; 4] {
    let hx = g.light_bar_spacing_m / 2.0 + g.label_box_margin_m;
    let hy = g.label_box_half_height_m;
    let z = keypoint_z(g);
    [[-hx, hy, z], [hx, hy, z], [hx, -hy, z], [-hx, -hy, z]]
}

/// Panel-frame point -> robot frame for a mount.
pub fn mount_point(m: &Mount, p: &V3) -> V3 {
    let r = mat_mul(&rpy_matrix(&m.rpy), &PANEL_TO_LINK);
    add(&mat_vec(&r, p), &m.xyz)
}

/// Outward normal of a mounted panel in the robot frame.
pub fn mount_normal(m: &Mount) -> V3 {
    let r = mat_mul(&rpy_matrix(&m.rpy), &PANEL_TO_LINK);
    mat_vec(&r, &[0.0, 0.0, 1.0])
}

/// Projected TL TR BR BL of a panel seen from the front: convex and clockwise in the
/// image (y down) in every view, whatever the roll or height.
pub fn is_convex_clockwise(uv: &[[f64; 2]; 4]) -> bool {
    (0..4).all(|i| {
        let (a, b, c) = (uv[i], uv[(i + 1) % 4], uv[(i + 2) % 4]);
        (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) > 0.0
    })
}

/// Pinhole projection, camera frame x right, y down, z forward.
pub fn project(p: &V3, focal: f64, cx: f64, cy: f64) -> [f64; 2] {
    [cx + focal * p[0] / p[2], cy + focal * p[1] / p[2]]
}

pub fn focal_from_hfov(width: f64, hfov_deg: f64) -> f64 {
    width / (2.0 * (hfov_deg.to_radians() / 2.0).tan())
}
