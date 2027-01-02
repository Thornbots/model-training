//! Robot states and camera poses in 64 bit. See `geometry.py` for what the 14 and 17 values mean.

use std::f64::consts::FRAC_PI_2;

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];
pub type Pose = [[f64; 4]; 4];

const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn split(p: &Pose) -> (Mat3, Vec3) {
    (
        std::array::from_fn(|i| std::array::from_fn(|j| p[i][j])),
        std::array::from_fn(|i| p[i][3]),
    )
}

pub fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub fn transposed(a: &Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

pub fn turn(a: &Mat3, v: &Vec3) -> Vec3 {
    std::array::from_fn(|i| (0..3).map(|k| a[i][k] * v[k]).sum())
}

pub fn sub(a: &Vec3, b: &Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}

pub fn about_z(a: f64) -> Mat3 {
    let (s, c) = a.sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

/// Camera to level rotation, and the camera's heading.
pub fn level(rot: &Mat3) -> (Mat3, f64) {
    let yaw = rot[1][2].atan2(rot[0][2]);
    (mul(&about_z(-yaw), rot), yaw)
}

/// OpenCV's Rodrigues, axis times angle to matrix.
pub fn rotation(v: &Vec3) -> Mat3 {
    let angle = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if angle < f64::EPSILON {
        return IDENTITY;
    }
    let ([x, y, z], (s, c)) = (v.map(|a| a / angle), angle.sin_cos());
    let (n, cross) = ([x, y, z], [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| c * IDENTITY[i][j] + (1.0 - c) * n[i] * n[j] + s * cross[i][j])
    })
}

/// OpenCV's Rodrigues, matrix to axis times angle; turns below 1e-5 rad are 0 there too.
pub fn axis_angle(m: &Mat3) -> Vec3 {
    let mut r = *m;
    for _ in 0..20 {
        // Newton's way to the nearest true rotation: the mean of the matrix and its inverse transposed.
        let cof: Mat3 = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let (a, b, c, d) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
                r[a][c] * r[b][d] - r[a][d] * r[b][c]
            })
        });
        let det: f64 = (0..3).map(|j| r[0][j] * cof[0][j]).sum();
        let next: Mat3 =
            std::array::from_fn(|i| std::array::from_fn(|j| (r[i][j] + cof[i][j] / det) / 2.0));
        let moved = (0..9)
            .map(|k| (next[k / 3][k % 3] - r[k / 3][k % 3]).abs())
            .fold(0.0, f64::max);
        r = next;
        if moved < 1e-15 {
            break;
        }
    }
    let v = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let s = (v.iter().map(|x| x * x).sum::<f64>() * 0.25).sqrt();
    let c = ((r[0][0] + r[1][1] + r[2][2] - 1.0) * 0.5).clamp(-1.0, 1.0);
    if s < 1e-5 {
        assert!(c > 0.0, "a half turn between two pictures");
        return [0.0; 3];
    }
    v.map(|x| x * c.acos() / (2.0 * s))
}

/// What a robot's record says of its motion; the rest of the state comes from its panels.
pub struct Motion {
    pub velocity: Vec3,
    pub acceleration: Vec3,
    pub spin: f64,
}

/// World-frame state: the tracker's model fitted to the four true panels (front, left, back, right).
pub fn robot_state(world: &Pose, panels: &[[Vec3; 4]; 4], m: &Motion) -> [f64; 14] {
    let (rot, at) = split(world);
    let mid: [Vec3; 4] = panels.map(|corners| {
        let p = corners.map(|c| turn(&rot, &c));
        std::array::from_fn(|i| p.iter().map(|q| q[i] + at[i]).sum::<f64>() / 4.0)
    });
    let centre: Vec3 = std::array::from_fn(|i| mid.iter().map(|q| q[i]).sum::<f64>() / 4.0);
    let flat = mid.map(|q| sub(&q, &centre));
    let radius = flat.map(|q| q[0].hypot(q[1]));
    let (mut s, mut c) = (0.0, 0.0);
    for (k, q) in flat.iter().enumerate() {
        let yaw = q[1].atan2(q[0]) - k as f64 * FRAC_PI_2;
        s += yaw.sin() / 4.0;
        c += yaw.cos() / 4.0;
    }
    let dz = ((flat[0][2] + flat[2][2]) / 2.0 - (flat[1][2] + flat[3][2]) / 2.0) / 2.0;
    let ([x, y, z], [vx, vy, vz], [ax, ay, az]) = (centre, m.velocity, m.acceleration);
    [
        x,
        y,
        z,
        vx,
        vy,
        vz,
        ax,
        ay,
        az,
        s.atan2(c),
        m.spin,
        (radius[0] + radius[2]) / 2.0,
        dz,
        (radius[1] + radius[3]) / 2.0,
    ]
}

pub fn world_to_level(s: &[f64; 14], pos: &Vec3, yaw: f64) -> [f64; 14] {
    let rot = about_z(-yaw);
    let mut out = *s;
    for (i, from) in [(0, *pos), (3, [0.0; 3]), (6, [0.0; 3])] {
        let v = [s[i] - from[0], s[i + 1] - from[1], s[i + 2] - from[2]];
        out[i..i + 3].copy_from_slice(&turn(&rot, &v));
    }
    out[9] = s[9] - yaw;
    out
}

pub fn state_to_inv(s: &[f64; 14]) -> [f64; 17] {
    let (yaw, half) = (s[9], (s[11] - s[13]) / 2.0);
    let ((s2, c2), (s4, c4)) = ((2.0 * yaw).sin_cos(), (4.0 * yaw).sin_cos());
    let mut out = [0.0; 17];
    out[..9].copy_from_slice(&s[..9]);
    out[9..].copy_from_slice(&[
        c4,
        s4,
        s[10],
        (s[11] + s[13]) / 2.0,
        half * c2,
        half * s2,
        s[12] * c2,
        s[12] * s2,
    ]);
    out
}

/// Cosine, sine and shift that take the previous level frame to this one.
pub fn ego_motion(before: (&Vec3, f64), now: (&Vec3, f64)) -> [f64; 5] {
    let a = before.1 - now.1;
    let [x, y, z] = turn(&about_z(-now.1), &sub(before.0, now.0));
    [a.cos(), a.sin(), x, y, z]
}
