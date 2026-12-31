//! Label check: reproject the camera-frame truth sidecars and compare with the
//! YOLO-pose labels. Also checks the panel size and corner order from truth (hidden
//! corners included), the panel kinds, and views the robot never has.
use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

use crate::config::Config;
use crate::geometry::{focal_from_hfov, is_convex_clockwise, project};

/// Close views from above: camera higher than this and a panel nearer than CLOSE_M.
const HIGH_M: f64 = 0.75;
const CLOSE_M: f64 = 1.0;
/// Cameras pitched up more than this see mostly ceiling; at most 1% of a split.
const CEILING_DEG: f64 = 20.0;
/// A lit panel showing this share of its window, this wide and tall and turned less than this, must be labelled.
/// The limits of LABEL_* in blender/render_armor.py, with room for the rounding in the truth file.
const LABEL_SHARE: f64 = 0.5;
const LABEL_MIN_PX: f64 = 5.0;
const LABEL_MAX_TURN_DEG: f64 = 76.9;
/// A left-out panel showing this many pixels must be ignored in scoring.
const IGNORE_MIN_PX2: f64 = 4.05;
const SIZE_TOLERANCE_M: f64 = 5e-5;

#[derive(Deserialize)]
struct Truth {
    width: f64,
    height: f64,
    hfov_degrees: f64,
    panels: Vec<Panel>,
    #[serde(default)]
    unlabelled: Vec<Unlabelled>,
    #[serde(default)]
    camera: Option<Camera>,
    /// Lit panels in view that got no label; absent in sets rendered before they were recorded.
    #[serde(default)]
    skipped: Option<Vec<Skipped>>,
    #[serde(default)]
    lit_in_view: Option<usize>,
}

#[derive(Deserialize)]
struct Panel {
    class_id: u32,
    face: String,
    /// LED pattern shown; absent for printed faces.
    #[serde(default)]
    pattern: Option<String>,
    keypoints_camera: Vec<[f64; 3]>,
    visibility: Vec<u32>,
    /// Set on panels labelled for their visible area rather than their corners.
    #[serde(default)]
    visible_share: Option<f64>,
}

#[derive(Deserialize)]
struct Skipped {
    class_id: u32,
    #[serde(rename = "box")]
    bounds: [f64; 4],
    turned_degrees: f64,
    visible_share: f64,
    visible_px2: f64,
    ignore: bool,
}

#[derive(Deserialize)]
struct Unlabelled {
    kind: String,
    distance: f64,
}

#[derive(Deserialize)]
struct Camera {
    height: f64,
    up_degrees: f64,
}

/// What a split must satisfy.
pub struct Rules {
    pub spacing_m: f64,
    pub length_m: f64,
    /// Pattern per class id for LED panels; empty for printed faces.
    pub patterns: Vec<String>,
    pub num_classes: u32,
    pub tolerance_px: f64,
}

impl Rules {
    pub fn new(cfg: &Config, tolerance_px: f64) -> Result<Self> {
        let mut classes: Vec<_> = cfg.classes.iter().collect();
        classes.sort_by_key(|c| c.id);
        let patterns = match cfg.face_sets.iter().find(|(_, s)| s.style == "led") {
            Some((set, _)) => classes
                .iter()
                .map(|c| cfg.face_name(set, c).map(String::from))
                .collect::<Result<_>>()?,
            None => vec![],
        };
        Ok(Rules {
            spacing_m: cfg.geometry.light_bar_spacing_m,
            length_m: cfg.geometry.light_bar_length_m,
            patterns,
            num_classes: cfg.classes.len() as u32,
            tolerance_px,
        })
    }
}

#[derive(Debug, Default, PartialEq)]
pub struct Summary {
    pub images: usize,
    pub empty_images: usize,
    pub panels: usize,
    pub keypoints: usize,
    pub max_error_px: f64,
    pub ceiling_views: usize,
    /// Lit panels in view without a label, and those of them ignored in scoring.
    pub skipped: usize,
    pub ignored: usize,
    /// Panels by kind: "labelled 7", "unlabelled unlit", ...
    pub kinds: BTreeMap<String, usize>,
}

fn dist(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt()
}

/// Check one label file against its truth sidecar.
pub fn check_pair(truth_json: &str, label: &str, rules: &Rules, s: &mut Summary) -> Result<()> {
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
    for u in &t.unlabelled {
        ensure!(u.kind == "unlit", "panel kind {} is not allowed", u.kind);
        *s.kinds.entry(format!("unlabelled {}", u.kind)).or_default() += 1;
    }
    if let Some(c) = &t.camera {
        s.ceiling_views += (c.up_degrees > CEILING_DEG) as usize;
        let labelled = t.panels.iter().map(|p| {
            let k = &p.keypoints_camera;
            let centre = [0, 1, 2].map(|i| k.iter().map(|q| q[i]).sum::<f64>() / k.len() as f64);
            dist(&centre, &[0.0; 3])
        });
        let nearest = labelled
            .chain(t.unlabelled.iter().map(|u| u.distance))
            .fold(f64::INFINITY, f64::min);
        ensure!(
            c.height <= HIGH_M || nearest >= CLOSE_M,
            "close view from above: camera at {:.2} m, panel {nearest:.2} m away",
            c.height
        );
    }
    if !rules.patterns.is_empty() {
        let left_out = t
            .skipped
            .as_ref()
            .context("truth does not record left-out panels: recompute it with --truth-only")?;
        let in_view = t.lit_in_view.context("truth has no lit_in_view")?;
        ensure!(
            in_view == t.panels.len() + left_out.len(),
            "{in_view} lit panels in view, but {} labelled and {} recorded as left out",
            t.panels.len(),
            left_out.len()
        );
        for q in left_out {
            let [x0, y0, x1, y1] = q.bounds;
            ensure!(
                q.visible_share < LABEL_SHARE || (x1 - x0).min(y1 - y0) < LABEL_MIN_PX || q.turned_degrees > LABEL_MAX_TURN_DEG,
                "readable panel without a label: class {}, {:.0}% visible, {:.0} px2",
                q.class_id,
                q.visible_share * 100.0,
                q.visible_px2
            );
            ensure!(
                q.ignore || q.visible_px2 < IGNORE_MIN_PX2,
                "left-out panel of class {} shows {:.0} px2 but is not ignored in scoring",
                q.class_id,
                q.visible_px2
            );
            s.skipped += 1;
            s.ignored += q.ignore as usize;
        }
    }
    for (line, p) in lines.iter().zip(&t.panels) {
        ensure!(p.face != "blank", "blank panel labelled");
        ensure!(p.class_id < rules.num_classes, "class {} out of range", p.class_id);
        if !rules.patterns.is_empty() {
            let shown = p.pattern.as_deref().context("LED panel without a pattern")?;
            ensure!(
                shown == rules.patterns[p.class_id as usize],
                "class {} shows pattern {shown}",
                p.class_id
            );
            *s.kinds.entry(format!("labelled {shown}")).or_default() += 1;
        }
        ensure!(p.keypoints_camera.len() == 4 && p.visibility.len() == 4, "need 4 keypoints");
        ensure!(
            p.visibility.iter().filter(|&&v| v > 0).count() >= 2 || p.visible_share.is_some_and(|v| v >= LABEL_SHARE),
            "fewer than 2 visible keypoints and under half of the panel visible"
        );
        let k = &p.keypoints_camera;
        for (name, a, b, want) in [
            ("TL-TR", 0, 1, rules.spacing_m),
            ("BL-BR", 3, 2, rules.spacing_m),
            ("TL-BL", 0, 3, rules.length_m),
            ("TR-BR", 1, 2, rules.length_m),
        ] {
            let d = dist(&k[a], &k[b]);
            ensure!((d - want).abs() < SIZE_TOLERANCE_M, "{name} is {d:.5} m, expected {want:.5}");
        }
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
        ensure!(
            is_convex_clockwise(&uv),
            "corners are not TL TR BR BL of a panel facing the camera: {uv:?}"
        );
        for i in 0..4 {
            let (lx, ly, v) = (fields[5 + 3 * i], fields[6 + 3 * i], fields[7 + 3 * i]);
            ensure!(v as u32 == p.visibility[i], "visibility mismatch at keypoint {i}");
            if v > 0.0 {
                let e = ((uv[i][0] - lx * t.width).powi(2) + (uv[i][1] - ly * t.height).powi(2)).sqrt();
                s.max_error_px = s.max_error_px.max(e);
                ensure!(e <= rules.tolerance_px, "keypoint {i}: {e:.3} px > {} px", rules.tolerance_px);
            } else {
                ensure!(lx == 0.0 && ly == 0.0, "invisible keypoint {i} must be 0 0 0");
            }
            s.keypoints += 1;
        }
        s.panels += 1;
    }
    Ok(())
}

/// Check a split directory. The 1% ceiling limit applies from 400 images up.
pub fn run(dir: &Path, rules: &Rules) -> Result<Summary> {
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
        check_pair(&std::fs::read_to_string(p)?, &label, rules, &mut s).with_context(|| format!("{}", p.display()))?;
    }
    ensure!(
        s.images < 400 || s.ceiling_views * 100 <= s.images,
        "{} of {} views look at the ceiling",
        s.ceiling_views,
        s.images
    );
    Ok(s)
}
