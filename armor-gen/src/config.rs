//! TOML configuration: geometry, class contract, faces, mounts, render profiles and splits.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub geometry: Geometry,
    pub classes: Vec<ClassSpec>,
    pub teams: BTreeMap<String, TeamSpec>,
    pub face_sets: BTreeMap<String, FaceSet>,
    pub mounts: BTreeMap<String, Vec<Mount>>,
    pub assets: Assets,
    pub tools: Tools,
    pub render: RenderSettings,
    pub profiles: BTreeMap<String, Profile>,
    pub splits: Vec<Split>,
    #[serde(skip)]
    pub base_dir: PathBuf,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    pub light_bar_spacing_m: f64,
    pub light_bar_length_m: f64,
    pub light_bar_width_m: f64,
    pub light_bar_depth_m: f64,
    pub plate_width_m: f64,
    pub plate_height_m: f64,
    pub plate_thickness_m: f64,
    pub face_width_m: f64,
    pub face_height_m: f64,
    pub face_offset_m: f64,
    pub label_box_half_height_m: f64,
    pub label_box_margin_m: f64,
    #[serde(default)]
    pub frame_cad: Option<FrameCad>,
    /// 2027 LED panel: replaces the plate, face images and light bars.
    #[serde(default)]
    pub led_panel: Option<LedPanel>,
    /// Pre-2027 panel with measured bar colours, recorded like LED panels.
    #[serde(default)]
    pub sticker_panel: Option<StickerPanel>,
    /// Front of the light bars above the plate; their depth if absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_bar_front_m: Option<f64>,
    /// Lit face of the right bar, a convex polygon in panel x, y; a rectangle if absent. The left bar mirrors it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_bar_outline_m: Option<Vec<[f64; 2]>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StickerPanel {
    /// Range of the bars' brightness on screen, 1 = full scale, log-uniform per material and scene.
    pub bar_strength: [f64; 2],
    /// Range of the bars' front surface above the plate, per robot; negative is recessed.
    pub bar_front_m: [f64; 2],
}

/// LED dot grid behind a recessed window. The panel origin is the window centre;
/// `light_bar_spacing_m`/`length_m` span the straight border columns' end LEDs.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LedPanel {
    pub pitch_mm: f64,
    pub cols: usize,
    pub rows: usize,
    /// Housing front surface in front of the window.
    pub window_recess_mm: f64,
    /// Bitmap per pattern, one string per row from the top, '#' is a lit LED (border excluded).
    pub patterns: BTreeMap<String, Vec<String>>,
}

impl LedPanel {
    /// Border LED centres in mm, panel frame; corner LEDs are pulled one pitch-fraction inward.
    pub fn border_mm(&self) -> Vec<[f64; 2]> {
        let (cx, cy) = ((self.cols as f64 - 1.0) / 2.0, (self.rows as f64 - 1.0) / 2.0);
        let mut out = vec![];
        for r in 0..self.rows {
            for c in 0..self.cols {
                let (ec, er) = (c == 0 || c == self.cols - 1, r == 0 || r == self.rows - 1);
                if !(ec || er) {
                    continue;
                }
                let pull = if ec && er { 0.5 } else { 0.0 };
                let (x, y) = (c as f64 - cx, cy - r as f64);
                out.push([(x - pull * x.signum()) * self.pitch_mm, (y - pull * y.signum()) * self.pitch_mm]);
            }
        }
        out
    }

    /// Lit LED centres of a pattern in mm, panel frame, without the border.
    pub fn pattern_mm(&self, name: &str) -> Vec<[f64; 2]> {
        let (cx, cy) = ((self.cols as f64 - 1.0) / 2.0, (self.rows as f64 - 1.0) / 2.0);
        let rows = &self.patterns[name];
        rows.iter()
            .enumerate()
            .flat_map(|(r, line)| line.chars().enumerate().filter(|(_, ch)| *ch == '#').map(move |(c, _)| (r, c)))
            .map(|(r, c)| [(c as f64 - cx) * self.pitch_mm, (cy - r as f64) * self.pitch_mm])
            .collect()
    }
}

/// Optional CAD frame (OBJ, millimetres) remapped into the panel frame.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrameCad {
    pub obj: String,
    /// Source axis for panel x, y, z, e.g. ["z", "y", "x"].
    pub axes: [String; 3],
    /// Turns panel y and z about x after the axes are picked, for a CAD drawn tilted.
    #[serde(default)]
    pub rotate_deg: f64,
    /// Added after that, before the mm -> m conversion.
    pub offset_mm: [f64; 3],
    /// Bar spacing the CAD was drawn for; x is scaled to `light_bar_spacing_m`.
    pub fit_bar_spacing_m: f64,
    /// OBJ objects to leave out, e.g. the CAD's own light bars.
    #[serde(default)]
    pub skip_objects: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClassSpec {
    pub id: u32,
    pub name: String,
    pub team: String,
    pub robot: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TeamSpec {
    /// Linear RGB light-bar colour written to the glTF; the renderer varies it per scene.
    pub light_bar_rgb: [f64; 3],
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FaceSet {
    #[serde(default)]
    pub dir: String,
    /// "printed" (lit by the scene), "emissive" (screen that glows) or "led" (dot grid, `images` name patterns).
    pub style: String,
    /// Emission strength range for "emissive" faces, sampled per scene.
    #[serde(default)]
    pub emission_strength: Option<[f64; 2]>,
    /// Image per class name (e.g. "blue_1") or per robot (e.g. "hero"); class name wins.
    pub images: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Mount {
    pub name: String,
    pub xyz: [f64; 3],
    pub rpy: [f64; 3],
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Assets {
    pub sim: String,
    pub hdri: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Tools {
    pub blender: String,
    pub python: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RenderSettings {
    pub out_dir: String,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub views_per_scene: u32,
    pub device: String,
    pub chunk_size: u32,
    pub workers: u32,
    pub threads_per_worker: u32,
    /// Fraction of panels per face set, e.g. { sticker = 1.0 }.
    pub face_mix: BTreeMap<String, f64>,
    /// Config of the large panel that profiles with `wide` mix in; only its meshes and keypoints are used.
    #[serde(default)]
    pub wide_panel: Option<String>,
    /// Sensor-noise arguments for every split.
    #[serde(default)]
    pub noise_args: Vec<String>,
}

/// Scene randomisation knobs. Unset values keep the v8 behaviour.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    #[serde(default)]
    pub hdri: Option<String>,
    #[serde(default)]
    pub heldout: bool,
    #[serde(default)]
    pub hard: bool,
    #[serde(default)]
    pub bright: bool,
    #[serde(default)]
    pub off_panels: bool,
    /// [[cumulative_probability, min_m, max_m], ...] for the primary target distance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distance_bands: Option<Vec<[f64; 3]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbit_distance_max_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rig_yaw_jitter_rad: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rig_pitch_jitter_rad: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_blur_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_blur_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_offset: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occluder_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glare_light_p: Option<f64>,
    /// Camera distances of the views after the first, same form as `distance_bands`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbit_bands: Option<Vec<[f64; 3]>>,
    /// [[share, turn_from_deg, turn_to_deg, min_m, max_m], ...]: aim every view at one lit panel, turned and
    /// distant as drawn from one row. Shares add up to 1; they are not cumulative like `distance_bands`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reach: Option<Vec<[f64; 5]>>,
    /// Extra share of scenes whose main target is a bare panel on a stand, turned by `rig_yaw_jitter_rad`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rig_share: Option<f64>,
    /// Put look-alike numbers (1/7, 3/4), often in the other colour, in the same scene.
    #[serde(default)]
    pub confusable: bool,
    /// Match-like hard views: far, turned, blurred, covered and badly lit panels in combination.
    #[serde(default)]
    pub match_hard: bool,
    /// Plain coloured venue objects on shelves, tables and stacks; lit robots in half the scenes.
    #[serde(default)]
    pub objects: bool,
    /// With `objects`: screens with text and red signs with a round badge, by the wall.
    #[serde(default)]
    pub signs: bool,
    /// With `signs`: lettered wall tiles. Not armour, so never labelled.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tiles: bool,
    /// With `signs`: plain stickers, logos, indicator lights on dark things. Never labelled.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub marks: bool,
    /// With `signs`: bases and outposts, whose plates are labelled as classes of their own.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub structures: bool,
    /// Share of lit robots and loose plates that carry a base or outpost symbol instead of a number, so that only the
    /// symbol tells the class. With `structures`, towers then carry numbers too, and plates stand loose or hand-held.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbols: Option<f64>,
    /// Share of the 1s and bases drawn on the large old panel (`render.wide_panel`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wide: Option<f64>,
    /// Label panels turned up to this many degrees instead of 87.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_turn: Option<f64>,
    /// Smallest labelled box side in pixels instead of 5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_min_px: Option<f64>,
    /// Designs from `blender/robots.py`. Puts every robot panel on one of these robots, keeps base and outpost symbols on
    /// their towers, and writes `record/` and `mask/` beside the labels (see `blender/record.py`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub robots: Vec<String>,
    /// With `robots`: pictures per scene that follow one another in time, with robots and camera driving and turning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<u32>,
    /// Seconds between the pictures of a sequence instead of 1/60. Over 0.1 the camera jumps between them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_s: Option<f64>,
    /// With `robots`: share of scenes that also get `depth/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<f64>,
    /// With `robots`: share of class 2/4 robots that wear face set `sticker_4` instead of a 2.
    pub fours: Option<f64>,
    /// With `sequence`: share of scenes where one robot stands as near another as their bodies allow.
    pub close: Option<f64>,
    /// With `sequence`: share of scenes on each real field: `arcc_2026`, `arcc_s2`. The others are halls and rooms.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, f64>,
    /// Share of scenes whose LED panels glow in their dark part, with purer colours that dim as a panel turns away.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glow: Option<f64>,
    /// With `sequence`: two robots that drive together, push each other for about a second and part. For tests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub touch: Option<bool>,
    /// With `sequence`: shares of clips whose head swings fast, with the camera `standing` or `driving`, and the share of
    /// clips with a driving camera in which it starts, stops or reverses (`brisk`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub camera: BTreeMap<String, f64>,
    /// With `sequence`: crowded clips, and shares of them whose first robot changes or reverses its spin in the clip (`spin`)
    /// and whose camera looks away from it and back (`leave`; `stay`: share of those that stay away for seconds, for clips of 4 s and more). With `close`: share whose close pair drives together (`hide`).
    /// `none`: share of every second clip without any robot, among things that look like one. `gone`: as `leave`, but for good.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub weak: BTreeMap<String, f64>,
    /// With `sequence`: clips among ordinary things (cases, shelves, cables, machines, stickers), every second one without a
    /// robot, and the share of them whose camera stands still. Held-out clips get kinds of their own (`blender/clutter.py`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clutter: Option<f64>,
    /// Objects views with 7 to 36% of the frame at full white.
    #[serde(default)]
    pub overexposed: bool,
    /// Class ids shown by the main robot in three of four scenes, to even out the class shares.
    #[serde(default)]
    pub favour_classes: Vec<u32>,
    /// Overrides the LED face set's `emission_strength`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub led_strength: Option<[f64; 2]>,
    /// Overrides `geometry.sticker_panel.bar_strength`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bar_strength: Option<[f64; 2]>,
    /// Extra arguments for the sensor-noise script.
    #[serde(default)]
    pub noise_args: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Split {
    pub name: String,
    pub profile: String,
    pub count: u32,
    pub seed: u64,
}

fn expand(raw: &str, base: &Path) -> Result<PathBuf> {
    let mut out = String::new();
    let mut rest = raw;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let end = rest[start..].find('}').context("unterminated ${")? + start;
        let var = &rest[start + 2..end];
        out.push_str(&std::env::var(var).with_context(|| format!("environment variable {var} is not set"))?);
        rest = &rest[end + 1..];
    }
    out.push_str(rest);
    let p = PathBuf::from(out);
    Ok(if p.is_absolute() { p } else { base.join(p) })
}

/// Read a TOML file. `base = "other.toml"` starts from that file, drops the dotted keys in `remove`, then
/// merges tables; arrays and values replace the base's.
pub(crate) fn read_table(path: &Path) -> Result<toml::Table> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut top: toml::Table = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let Some(base) = top.remove("base") else { return Ok(top) };
    let base = base.as_str().context("base must be a file name")?;
    let mut out = read_table(&path.parent().unwrap_or(Path::new(".")).join(base))?;
    let remove: Vec<String> = top.remove("remove").map(toml::Value::try_into).transpose()?.unwrap_or_default();
    for key in &remove {
        let (parents, last) = key.rsplit_once('.').unwrap_or(("", key));
        let mut at = &mut out;
        for k in parents.split('.').filter(|k| !k.is_empty()) {
            at = at
                .get_mut(k)
                .and_then(toml::Value::as_table_mut)
                .with_context(|| format!("remove: no table {k}"))?;
        }
        at.remove(last).with_context(|| format!("remove: {key} is not in {base}"))?;
    }
    merge(&mut out, top);
    Ok(out)
}

fn merge(into: &mut toml::Table, from: toml::Table) {
    for (k, v) in from {
        match (into.get_mut(&k), v) {
            (Some(toml::Value::Table(a)), toml::Value::Table(b)) => merge(a, b),
            (_, v) => {
                into.insert(k, v);
            }
        }
    }
}

/// `like = "other"` in a profile starts from that profile; its own keys replace the other's.
fn copy_profiles(top: &mut toml::Table) -> Result<()> {
    let Some(profiles) = top.get_mut("profiles").and_then(toml::Value::as_table_mut) else {
        return Ok(());
    };
    let plain = profiles.clone();
    for (name, value) in profiles.iter_mut() {
        let own = value.as_table_mut().with_context(|| format!("profile {name} is not a table"))?;
        let Some(like) = own.remove("like") else { continue };
        let like = like.as_str().context("like must be a profile name")?;
        let mut all = plain
            .get(like)
            .and_then(toml::Value::as_table)
            .with_context(|| format!("profile {name}: no profile {like}"))?
            .clone();
        if all.contains_key("like") {
            bail!("profile {name}: {like} has a like of its own");
        }
        merge(&mut all, std::mem::take(own));
        *own = all;
    }
    Ok(())
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let mut top = read_table(path)?;
        copy_profiles(&mut top)?;
        let mut cfg: Config = toml::Value::Table(top)
            .try_into()
            .with_context(|| format!("parsing {}", path.display()))?;
        cfg.base_dir = path.parent().unwrap_or(Path::new(".")).canonicalize()?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Resolve a configured path (relative to the TOML, with ${VAR} expansion).
    pub fn path(&self, raw: &str) -> Result<PathBuf> {
        expand(raw, &self.base_dir)
    }

    pub fn validate(&self) -> Result<()> {
        let g = &self.geometry;
        for (name, v) in [
            ("light_bar_spacing_m", g.light_bar_spacing_m),
            ("light_bar_length_m", g.light_bar_length_m),
            ("light_bar_width_m", g.light_bar_width_m),
            ("light_bar_depth_m", g.light_bar_depth_m),
            ("plate_width_m", g.plate_width_m),
            ("plate_height_m", g.plate_height_m),
            ("face_width_m", g.face_width_m),
            ("face_height_m", g.face_height_m),
        ] {
            if !(v > 0.0 && v < 1.0) {
                bail!("geometry.{name} must be in (0, 1) m, got {v}");
            }
        }
        if g.sticker_panel.is_some() && (g.led_panel.is_some() || self.face_sets.values().any(|f| f.style != "printed")) {
            bail!("geometry.sticker_panel needs printed faces and no led_panel");
        }
        if let Some(led) = &g.led_panel {
            let (w, h) = (
                (led.cols - 1) as f64 * led.pitch_mm / 1000.0,
                (led.rows - 3) as f64 * led.pitch_mm / 1000.0,
            );
            if (g.light_bar_spacing_m - w).abs() > 1e-5 || (g.light_bar_length_m - h).abs() > 1e-5 {
                bail!("geometry: keypoint spacing/length must be the straight border columns' ends, {w} x {h} m");
            }
            for (name, rows) in &led.patterns {
                let inner = rows.iter().enumerate().all(|(r, l)| {
                    l.len() == led.cols
                        && l.char_indices().all(|(c, ch)| match ch {
                            '.' => true,
                            '#' => r > 0 && r + 1 < led.rows && c > 0 && c + 1 < led.cols,
                            _ => false,
                        })
                });
                if rows.len() != led.rows || !inner {
                    bail!(
                        "led_panel.patterns.{name} must be {} rows of {} '.'/'#', border left empty",
                        led.rows,
                        led.cols
                    );
                }
            }
        } else if g.face_width_m / 2.0 > g.light_bar_spacing_m / 2.0 - g.light_bar_width_m / 2.0 {
            bail!("geometry: face overlaps the light bars");
        }
        let mut ids: Vec<u32> = self.classes.iter().map(|c| c.id).collect();
        ids.sort();
        if ids != (0..self.classes.len() as u32).collect::<Vec<_>>() {
            bail!("classes must have ids 0..{} exactly once, got {ids:?}", self.classes.len());
        }
        for c in &self.classes {
            if !self.teams.contains_key(&c.team) {
                bail!("class {} uses unknown team {}", c.name, c.team);
            }
        }
        for (name, set) in &self.face_sets {
            if !["printed", "emissive", "led"].contains(&set.style.as_str()) {
                bail!("face_sets.{name}.style must be printed, emissive or led");
            }
            if set.style != "printed" && set.emission_strength.is_none() {
                bail!("face_sets.{name}: {} faces need emission_strength", set.style);
            }
            if set.style == "led" {
                let led = g
                    .led_panel
                    .as_ref()
                    .with_context(|| format!("face_sets.{name}: led faces need geometry.led_panel"))?;
                for c in &self.classes {
                    let pattern = self.face_name(name, c)?;
                    if !led.patterns.contains_key(pattern) {
                        bail!("face_sets.{name}: unknown pattern {pattern}");
                    }
                }
                if let Some(extra) = led
                    .patterns
                    .keys()
                    .find(|p| !self.classes.iter().any(|c| self.face_name(name, c).ok() == Some(p)))
                {
                    bail!("led_panel.patterns.{extra}: no class shows it, and unlabelled patterns are not allowed");
                }
            }
        }
        let mix: f64 = self.render.face_mix.values().sum();
        if (mix - 1.0).abs() > 1e-6 {
            bail!("render.face_mix must sum to 1, got {mix}");
        }
        for set in self.render.face_mix.keys() {
            if !self.face_sets.contains_key(set) {
                bail!("render.face_mix names unknown face set {set}");
            }
        }
        for s in &self.splits {
            let p = self
                .profiles
                .get(&s.profile)
                .with_context(|| format!("split {} uses unknown profile {}", s.name, s.profile))?;
            let hdri = p.hdri.as_deref().unwrap_or("train");
            if !self.assets.hdri.contains_key(hdri) {
                bail!("profile {} uses unknown hdri set {hdri}", s.profile);
            }
            for bands in [&p.distance_bands, &p.orbit_bands].into_iter().flatten() {
                let mut last = 0.0;
                for b in bands {
                    if b[0] <= last || b[1] <= 0.0 || b[2] <= b[1] {
                        bail!("profile {}: distance_bands must have rising cumulative p and min < max", s.profile);
                    }
                    last = b[0];
                }
                if (last - 1.0).abs() > 1e-9 {
                    bail!("profile {}: distance_bands must end at cumulative p 1.0", s.profile);
                }
            }
            let apart = p.objects || p.match_hard || p.reach.is_some();
            if p.robots.is_empty()
                && (p.sequence.is_some() || p.frame_s.is_some() || p.depth.is_some() || p.fours.is_some() || p.close.is_some())
                || p.sequence == Some(0)
                || p.sequence.is_some() && apart
                || p.frame_s.is_some_and(|v| !(v > 0.0) || p.sequence.is_none())
                || [p.depth, p.fours, p.close, p.glow, p.clutter]
                    .iter()
                    .flatten()
                    .any(|v| !(0.0..=1.0).contains(v))
                || (p.close.is_some()
                    || p.touch.is_some()
                    || p.clutter.is_some()
                    || !p.fields.is_empty()
                    || !p.camera.is_empty()
                    || !p.weak.is_empty())
                    && p.sequence.is_none()
                || p.camera
                    .iter()
                    .any(|(k, v)| !["standing", "driving", "brisk"].contains(&k.as_str()) || !(0.0..=1.0).contains(v))
                || p.weak
                    .iter()
                    .any(|(k, v)| !["spin", "leave", "stay", "hide", "none", "gone"].contains(&k.as_str()) || !(0.0..=1.0).contains(v))
                || ["standing", "driving"].iter().filter_map(|k| p.camera.get(*k)).sum::<f64>() > 1.0
                || p.fields.values().sum::<f64>() > 1.0
                || p.fields
                    .iter()
                    .any(|(k, v)| !["arcc_2026", "arcc_s2"].contains(&k.as_str()) || !(*v >= 0.0))
            {
                bail!(
                    "profile {}: sequence and depth need robots, and a sequence has no objects, match_hard or reach",
                    s.profile
                );
            }
            let has_symbols = self.classes.iter().any(|c| c.robot == "base") && self.classes.iter().any(|c| c.robot == "outpost");
            if p.symbols.is_some_and(|v| !(0.0..=1.0).contains(&v) || !has_symbols) {
                bail!(
                    "profile {}: symbols is a share from 0 to 1 and needs base and outpost classes",
                    s.profile
                );
            }
            if p.wide
                .is_some_and(|v| !(0.0..=1.0).contains(&v) || self.render.wide_panel.is_none())
            {
                bail!("profile {}: wide is a share from 0 to 1 and needs render.wide_panel", s.profile);
            }
            if (p.tiles || p.marks || p.structures) && !(p.objects && p.signs) {
                bail!("profile {}: tiles, marks and structures need objects and signs", s.profile);
            }
            if p.label_turn.is_some_and(|v| !(60.0..90.0).contains(&v)) || p.label_min_px.is_some_and(|v| !(1.0..=50.0).contains(&v)) {
                bail!(
                    "profile {}: label_turn is from 60 to below 90 degrees, label_min_px from 1 to 50",
                    s.profile
                );
            }
            if let Some(rows) = &p.reach {
                if p.off_panels || p.objects {
                    bail!(
                        "profile {}: reach needs a lit panel in every scene, so no off_panels or objects",
                        s.profile
                    );
                }
                for &[share, t0, t1, d0, d1] in rows {
                    if !(share > 0.0 && 0.0 <= t0 && t0 < t1 && t1 < 90.0 && 0.0 < d0 && d0 < d1) {
                        bail!(
                            "profile {}: reach rows need share > 0, turns rising within 0 to 90 degrees and min < max distance",
                            s.profile
                        );
                    }
                }
                let sum: f64 = rows.iter().map(|r| r[0]).sum();
                if (sum - 1.0).abs() > 1e-6 {
                    bail!("profile {}: reach shares must sum to 1, got {sum}", s.profile);
                }
            }
        }
        Ok(())
    }

    /// Image file or LED pattern name for a class: class name first, then robot.
    pub fn face_name(&self, set: &str, class: &ClassSpec) -> Result<&str> {
        let fs = self.face_sets.get(set).with_context(|| format!("unknown face set {set}"))?;
        fs.images
            .get(&class.name)
            .or_else(|| fs.images.get(&class.robot))
            .map(String::as_str)
            .with_context(|| format!("face set {set} has no image for {} / {}", class.name, class.robot))
    }

    /// What a class's panel shows, per class id, for panels the renderer records; empty for others.
    pub fn patterns(&self) -> Result<Vec<String>> {
        let mut classes: Vec<_> = self.classes.iter().collect();
        classes.sort_by_key(|c| c.id);
        if let Some((set, _)) = self.face_sets.iter().find(|(_, s)| s.style == "led") {
            return classes.iter().map(|c| self.face_name(set, c).map(String::from)).collect();
        }
        if self.geometry.sticker_panel.is_none() {
            return Ok(vec![]);
        }
        Ok(classes
            .iter()
            .map(|c| c.name.rsplit('_').next().unwrap_or(&c.name).to_string())
            .collect())
    }

    /// Face image path for a class in a printed or emissive face set.
    pub fn face_image(&self, set: &str, class: &ClassSpec) -> Result<PathBuf> {
        Ok(self.path(&self.face_sets[set].dir)?.join(self.face_name(set, class)?))
    }
}
