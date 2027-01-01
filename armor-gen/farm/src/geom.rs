//! Small fixed-size linear algebra on the record's JSON arrays.
use serde_json::Value;

pub type V3 = [f64; 3];
pub type M4 = [[f64; 4]; 4];

pub fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

pub fn list(v: &Value) -> Vec<f64> {
    v.as_array().map(|a| a.iter().map(num).collect()).unwrap_or_default()
}

pub fn items(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}

pub fn v3(v: &Value) -> V3 {
    std::array::from_fn(|i| num(&v[i]))
}

pub fn m4(v: &Value) -> M4 {
    std::array::from_fn(|i| std::array::from_fn(|j| num(&v[i][j])))
}

pub fn apply(m: &M4, p: V3) -> V3 {
    std::array::from_fn(|i| m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3])
}

pub fn sub(a: V3, b: V3) -> V3 {
    std::array::from_fn(|i| a[i] - b[i])
}

pub fn norm(a: V3) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Inverse of an affine matrix whose rows were rounded, so the transpose would not do.
pub fn inverse(m: &M4) -> M4 {
    let c = |i: usize, j: usize| {
        let (a, b, c, d) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[a][c] * m[b][d] - m[a][d] * m[b][c]
    };
    let det: f64 = (0..3).map(|j| m[0][j] * c(0, j)).sum();
    std::array::from_fn(|i| {
        let row: V3 = std::array::from_fn(|j| if i < 3 { c(j, i) / det } else { 0.0 });
        let last = if i < 3 {
            -(0..3).map(|j| row[j] * m[j][3]).sum::<f64>()
        } else {
            1.0
        };
        [row[0], row[1], row[2], last]
    })
}

pub fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    (v[(n - 1) / 2] + v[n / 2]) / 2.0
}

/// Linear interpolation between the two nearest ranks, as numpy does.
pub fn percentile(mut v: Vec<f64>, q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let at = (v.len() - 1) as f64 * q / 100.0;
    let (lo, hi) = (v[at.floor() as usize], v[at.ceil() as usize]);
    lo + (hi - lo) * at.fract()
}
