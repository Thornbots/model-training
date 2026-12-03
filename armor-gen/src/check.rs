//! Label check: reproject the camera-frame truth sidecars and compare with the
//! YOLO-pose labels (keypoints within `tolerance_px`, v8 order, zero blank labels).
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

use crate::geometry::{focal_from_hfov, image_order, project};

#[derive(Deserialize)]
struct Truth {
    width: f64,
    height: f64,
    hfov_degrees: f64,
    panels: Vec<Panel>,
}

#[derive(Deserialize)]
struct Panel {
    class_id: u32,
    face: String,
    keypoints_camera: Vec<[f64; 3]>,
    visibility: Vec<u32>,
}

#[derive(Debug, Default, PartialEq)]
pub struct Summary {
    pub images: usize,
    pub empty_images: usize,
    pub panels: usize,
    pub keypoints: usize,
    pub max_error_px: f64,
}

/// Check one label file against its truth sidecar.
pub fn check_pair(truth_json: &str, label: &str, num_classes: u32, tolerance_px: f64, s: &mut Summary) -> Result<()> {
    let t: Truth = serde_json::from_str(truth_json)?;
    let focal = focal_from_hfov(t.width, t.hfov_degrees);
    let lines: Vec<&str> = label.lines().filter(|l| !l.trim().is_empty()).collect();
    ensure!(
        lines.len() == t.panels.len(),
        "{} label lines but {} truth panels",
        lines.len(),
        t.panels.len()
    );
    s.images += 1;
    if lines.is_empty() {
        s.empty_images += 1;
    }
    for (line, p) in lines.iter().zip(&t.panels) {
        ensure!(p.face != "blank", "blank panel labelled");
        ensure!(p.class_id < num_classes, "class {} out of range", p.class_id);
        ensure!(p.keypoints_camera.len() == 4 && p.visibility.len() == 4, "need 4 keypoints");
        ensure!(
            p.visibility.iter().filter(|&&v| v > 0).count() >= 2,
            "fewer than 2 visible keypoints"
        );
        let fields: Vec<f64> = line.split_whitespace().map(str::parse).collect::<Result<_, _>>()?;
        ensure!(fields.len() == 17, "expected 17 fields, got {}", fields.len());
        ensure!(fields[0] as u32 == p.class_id, "class mismatch");
        let (cx, cy, bw, bh) = (fields[1], fields[2], fields[3], fields[4]);
        ensure!(
            bw > 0.0
                && bh > 0.0
                && cx - bw / 2.0 >= -1e-6
                && cx + bw / 2.0 <= 1.0 + 1e-6
                && cy - bh / 2.0 >= -1e-6
                && cy + bh / 2.0 <= 1.0 + 1e-6,
            "box outside the image"
        );
        let mut uv = [[0.0; 2]; 4];
        for (i, k) in p.keypoints_camera.iter().enumerate() {
            ensure!(k[2] > 0.0, "keypoint {i} behind the camera");
            uv[i] = project(k, focal, t.width / 2.0, t.height / 2.0);
        }
        ensure!(image_order(&uv) == [0, 1, 2, 3], "keypoints not in image order: {uv:?}");
        for i in 0..4 {
            let (lx, ly, v) = (fields[5 + 3 * i], fields[6 + 3 * i], fields[7 + 3 * i]);
            ensure!(v as u32 == p.visibility[i], "visibility mismatch at keypoint {i}");
            if v > 0.0 {
                let e = ((uv[i][0] - lx * t.width).powi(2) + (uv[i][1] - ly * t.height).powi(2)).sqrt();
                s.max_error_px = s.max_error_px.max(e);
                ensure!(e <= tolerance_px, "keypoint {i}: {e:.3} px > {tolerance_px} px");
            } else {
                ensure!(lx == 0.0 && ly == 0.0, "invisible keypoint {i} must be 0 0 0");
            }
            s.keypoints += 1;
        }
        s.panels += 1;
    }
    Ok(())
}

pub fn run(dir: &Path, num_classes: u32, tolerance_px: f64) -> Result<Summary> {
    let mut paths: Vec<_> = std::fs::read_dir(dir.join("truth"))
        .with_context(|| format!("{}/truth", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    paths.sort();
    if paths.is_empty() {
        bail!("{}: no truth sidecars", dir.display());
    }
    let mut s = Summary::default();
    for p in &paths {
        let stem = p.file_stem().unwrap().to_string_lossy();
        ensure!(dir.join("images").join(format!("{stem}.jpg")).is_file(), "{stem}: missing image");
        let label =
            std::fs::read_to_string(dir.join("labels").join(format!("{stem}.txt"))).with_context(|| format!("{stem}: missing label"))?;
        check_pair(&std::fs::read_to_string(p)?, &label, num_classes, tolerance_px, &mut s).with_context(|| format!("{}", p.display()))?;
    }
    Ok(s)
}
