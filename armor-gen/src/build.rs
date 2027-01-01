//! `build`: write glTF panels, keypoints.json and the render manifest.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::config::Config;
use crate::geometry::{label_box_corners, mount_normal, mount_point, panel_keypoints, FLIP_IDX, KEYPOINT_NAMES};
use crate::gltf::{self, Buffer, Material, Part};
use crate::mesh::{self, Mesh};

pub const MANIFEST_VERSION: u32 = 1;

fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

fn r3(p: [f64; 3]) -> [f64; 3] {
    [round6(p[0]), round6(p[1]), round6(p[2])]
}

pub fn frame_mesh(cfg: &Config) -> Result<Mesh> {
    if let Some(led) = &cfg.geometry.led_panel {
        return Ok(mesh::led_housing(led.window_recess_mm));
    }
    match &cfg.geometry.frame_cad {
        Some(cad) => mesh::load_frame_cad(&cfg.path(&cad.obj)?, cad, &cfg.geometry),
        None => Ok(mesh::plate(&cfg.geometry)),
    }
}

/// Face sets that have every class image on disk.
pub fn available_face_sets(cfg: &Config) -> Vec<String> {
    cfg.face_sets
        .keys()
        .filter(|set| {
            if cfg.face_sets[*set].style == "led" {
                return true;
            }
            cfg.classes
                .iter()
                .all(|c| cfg.face_image(set, c).map(|p| p.is_file()).unwrap_or(false))
        })
        .cloned()
        .collect()
}

/// Keypoints and geometry shared by the manifest and keypoints.json.
pub fn keypoint_spec(cfg: &Config) -> Value {
    let g = &cfg.geometry;
    let mounts: BTreeMap<&String, Vec<Value>> = cfg
        .mounts
        .iter()
        .map(|(robot, ms)| {
            let v = ms
                .iter()
                .map(|m| {
                    json!({
                        "name": m.name, "xyz": m.xyz, "rpy": m.rpy,
                        "normal_robot": r3(mount_normal(m)),
                        "keypoints_robot_m": panel_keypoints(g).iter().map(|p| r3(mount_point(m, p))).collect::<Vec<_>>(),
                    })
                })
                .collect();
            (robot, v)
        })
        .collect();
    json!({
        "frame": "panel: +x toward the right bar, +y up along the bars, +z outward normal; origin at the plate front-surface centre",
        "keypoint_names": KEYPOINT_NAMES,
        "keypoint_order": "the panel's own corners, number upright, seen from the front: TL TR BR BL in every view",
        "flip_idx": FLIP_IDX,
        "keypoints_panel_m": panel_keypoints(g).iter().map(|p| r3(*p)).collect::<Vec<_>>(),
        "label_box_panel_m": label_box_corners(g).iter().map(|p| r3(*p)).collect::<Vec<_>>(),
        "geometry": g,
        "mounts": mounts,
    })
}

pub fn run(cfg: &Config, out: &Path) -> Result<PathBuf> {
    let mesh_dir = out.join("meshes");
    std::fs::create_dir_all(mesh_dir.join("faces"))?;
    let g = &cfg.geometry;
    let frame = frame_mesh(cfg)?;
    let face = mesh::face_quad(g);
    let bars = mesh::light_bars(g);
    let sets = available_face_sets(cfg);
    for set in cfg.render.face_mix.keys() {
        if !sets.contains(set) {
            anyhow::bail!("render.face_mix uses face set {set}, but its images are missing");
        }
    }
    let mut classes = vec![];
    for class in &cfg.classes {
        let team = &cfg.teams[&class.team];
        let mut meshes = BTreeMap::new();
        for set in &sets {
            let fs = &cfg.face_sets[set];
            let led = fs.style == "led";
            let texture = if led {
                None
            } else {
                let src = cfg.face_image(set, class)?;
                let dst_dir = mesh_dir.join("faces").join(set);
                std::fs::create_dir_all(&dst_dir)?;
                let file = src.file_name().context("face image has no file name")?;
                std::fs::copy(&src, dst_dir.join(file)).with_context(|| format!("copying {}", src.display()))?;
                Some(format!("faces/{set}/{}", file.to_string_lossy()))
            };
            let emissive = fs.style == "emissive";
            let strength = fs.emission_strength.map(|r| (r[0] + r[1]) / 2.0).unwrap_or(1.0);
            let bar = team.light_bar_rgb;
            let materials = [
                Material {
                    name: "armor_frame".into(),
                    base_color: [0.04, 0.04, 0.045, 1.0],
                    roughness: 0.45,
                    metallic: 0.0,
                    emissive: [0.0; 3],
                    emissive_strength: 1.0,
                    texture: None,
                    emissive_texture: false,
                },
                Material {
                    name: format!("armor_face_{set}"),
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    roughness: 0.45,
                    metallic: 0.0,
                    emissive: if emissive { [1.0; 3] } else { [0.0; 3] },
                    emissive_strength: if emissive { strength } else { 1.0 },
                    texture,
                    emissive_texture: emissive,
                },
                Material {
                    name: format!("light_bar_{}", class.team),
                    base_color: [bar[0], bar[1], bar[2], 1.0],
                    roughness: 0.2,
                    metallic: 0.0,
                    emissive: bar,
                    emissive_strength: 25.0,
                    texture: None,
                    emissive_texture: false,
                },
            ];
            let stem = format!("{}.{set}", class.name);
            let mut buffers = vec![
                Buffer {
                    uri: "armor_frame.bin".into(),
                    bytes: vec![],
                },
                Buffer {
                    uri: format!("{stem}.bin"),
                    bytes: vec![],
                },
            ];
            let mut parts = vec![
                Part {
                    name: "frame",
                    mesh: &frame,
                    material: 0,
                    buffer: 0,
                },
                Part {
                    name: "face",
                    mesh: &face,
                    material: 1,
                    buffer: 1,
                },
                Part {
                    name: "light_bar_left",
                    mesh: &bars[0],
                    material: 2,
                    buffer: 1,
                },
                Part {
                    name: "light_bar_right",
                    mesh: &bars[1],
                    material: 2,
                    buffer: 1,
                },
            ];
            if led {
                parts.truncate(2); // no light bars on LED panels
            }
            let extras = json!({
                "class_id": class.id, "class_name": class.name, "team": class.team, "robot": class.robot,
                "face_set": set, "face_style": fs.style,
                "keypoints_panel_m": panel_keypoints(g).iter().map(|p| r3(*p)).collect::<Vec<_>>(),
            });
            let doc = gltf::document(&parts, &materials, &mut buffers, extras);
            // The frame buffer is built first and identically for every document.
            for b in &buffers {
                std::fs::write(mesh_dir.join(&b.uri), &b.bytes)?;
            }
            let path = mesh_dir.join(format!("{stem}.gltf"));
            gltf::write(&path, &doc)?;
            meshes.insert(set.clone(), format!("meshes/{stem}.gltf"));
        }
        let mut entry = json!({"id": class.id, "name": class.name, "team": class.team, "robot": class.robot, "meshes": meshes});
        if let Some(shown) = cfg.patterns()?.get(class.id as usize) {
            entry["pattern"] = json!(shown);
        }
        classes.push(entry);
    }
    let face_sets: BTreeMap<&String, Value> = cfg
        .face_sets
        .iter()
        .filter(|(k, _)| sets.contains(k))
        .map(|(k, fs)| (k, json!({"style": fs.style, "emission_strength": fs.emission_strength})))
        .collect();
    let spec = keypoint_spec(cfg);
    std::fs::write(out.join("keypoints.json"), serde_json::to_string_pretty(&spec)? + "\n")?;
    let mut hdri = BTreeMap::new();
    for (k, v) in &cfg.assets.hdri {
        hdri.insert(k.clone(), cfg.path(v)?.to_string_lossy().into_owned());
    }
    let splits: Vec<Value> = cfg
        .splits
        .iter()
        .map(|s| {
            json!({"name": s.name, "profile": s.profile, "count": s.count, "seed": s.seed,
                   "output": out.join(&s.name).to_string_lossy()})
        })
        .collect();
    let manifest = json!({
        "version": MANIFEST_VERSION,
        "keypoints": spec,
        "classes": classes,
        "teams": cfg.teams,
        "face_sets": face_sets,
        "face_mix": cfg.render.face_mix,
        "render": {
            "width": cfg.render.width, "height": cfg.render.height, "samples": cfg.render.samples,
            "views_per_scene": cfg.render.views_per_scene, "noise_args": cfg.render.noise_args, "device": cfg.render.device,
        },
        "assets": {"sim": cfg.path(&cfg.assets.sim)?.to_string_lossy(), "hdri": hdri},
        "profiles": cfg.profiles,
        "splits": splits,
    });
    let mut manifest = manifest;
    if let Some(led) = &g.led_panel {
        let patterns: BTreeMap<&String, Vec<[f64; 2]>> = led.patterns.keys().map(|k| (k, led.pattern_mm(k))).collect();
        manifest["led"] = json!({"border_mm": led.border_mm(), "patterns_mm": patterns, "face_m": [g.face_width_m, g.face_height_m]});
    }
    if let Some(sticker) = &g.sticker_panel {
        manifest["sticker"] = json!(sticker);
    }
    if let Some(name) = &cfg.render.wide_panel {
        manifest["wide"] = wide_panel(&Config::load(&cfg.path(name)?)?, &out.join("wide"))?;
    }
    let path = out.join("manifest.json");
    std::fs::write(&path, serde_json::to_string_pretty(&manifest)? + "\n")?;
    Ok(path)
}

/// Build the large panel into `out` and describe its 1 and base for the small panel's manifest.
fn wide_panel(cfg: &Config, out: &Path) -> Result<Value> {
    if cfg.render.wide_panel.is_some() {
        anyhow::bail!("the large panel's config can't name another one");
    }
    let built: Value = serde_json::from_str(&std::fs::read_to_string(run(cfg, out)?)?)?;
    let set = cfg.render.face_mix.keys().next().context("the large panel has no face set")?;
    let meshes: BTreeMap<String, String> = cfg
        .classes
        .iter()
        .zip(built["classes"].as_array().context("no classes")?)
        .filter(|(c, _)| c.robot == "hero" || c.robot == "base")
        .map(|(c, b)| Ok((c.id.to_string(), format!("wide/{}", b["meshes"][set].as_str().context("no mesh")?))))
        .collect::<Result<_>>()?;
    let kp = &built["keypoints"];
    Ok(json!({"meshes": meshes, "keypoints": {"keypoints_panel_m": kp["keypoints_panel_m"], "label_box_panel_m": kp["label_box_panel_m"]}}))
}
