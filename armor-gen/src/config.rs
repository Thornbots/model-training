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
}

/// Optional CAD frame (OBJ, millimetres) remapped into the panel frame.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrameCad {
    pub obj: String,
    /// Source axis for panel x, y, z, e.g. ["z", "y", "x"].
    pub axes: [String; 3],
    /// Added to the selected source axes before the mm -> m conversion.
    pub offset_mm: [f64; 3],
    /// Bar spacing the CAD was drawn for; x is scaled to `light_bar_spacing_m`.
    pub fit_bar_spacing_m: f64,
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
    pub dir: String,
    /// "printed" (lit by the scene) or "emissive" (screen that glows).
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

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut cfg: Config = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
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
        if g.face_width_m / 2.0 > g.light_bar_spacing_m / 2.0 - g.light_bar_width_m / 2.0 {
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
            if set.style != "printed" && set.style != "emissive" {
                bail!("face_sets.{name}.style must be printed or emissive");
            }
            if set.style == "emissive" && set.emission_strength.is_none() {
                bail!("face_sets.{name}: emissive faces need emission_strength");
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
            if let Some(bands) = &p.distance_bands {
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
        }
        Ok(())
    }

    /// Face image for a class in a face set: class name first, then robot.
    pub fn face_image(&self, set: &str, class: &ClassSpec) -> Result<PathBuf> {
        let fs = self.face_sets.get(set).with_context(|| format!("unknown face set {set}"))?;
        let file = fs
            .images
            .get(&class.name)
            .or_else(|| fs.images.get(&class.robot))
            .with_context(|| format!("face set {set} has no image for {} / {}", class.name, class.robot))?;
        Ok(self.path(&fs.dir)?.join(file))
    }
}
