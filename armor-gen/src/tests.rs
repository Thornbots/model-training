use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::build;
use crate::check::{check_pair, Summary};
use crate::config::Config;
use crate::geometry::*;
use crate::mesh;
use crate::render::plan_chunks;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("armor-gen-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The shipped config with ${VAR} paths pointed at a temporary tree holding tiny face PNGs.
fn test_config(name: &str) -> (Config, PathBuf) {
    let root = tmp(name);
    let assets = root.join("assets");
    std::fs::create_dir_all(assets.join("image")).unwrap();
    for f in ["1.png", "2.png", "3.png", "Sentry.png"] {
        std::fs::write(assets.join("image").join(f), b"\x89PNG\r\n\x1a\n").unwrap();
    }
    let shipped = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/armor.toml");
    let text = std::fs::read_to_string(shipped)
        .unwrap()
        .replace("${ARMOR_ASSETS}", assets.to_str().unwrap())
        .replace("${ARMOR_SIM}", "/sim")
        .replace("${ARMOR_HDRI}", "/hdri")
        .replace("${BLENDER}", "/blender")
        .replace("${ARMOR_PYTHON}", "/python")
        .replace("${ARMOR_OUT}", root.join("out").to_str().unwrap());
    // No CAD in tests: use the procedural plate.
    let text = text.replace("[geometry.frame_cad]", "[unused_frame_cad]");
    let text = text
        .lines()
        .filter(|l| {
            !l.starts_with("obj =")
                && !l.starts_with("axes =")
                && !l.starts_with("offset_mm =")
                && !l.starts_with("fit_bar_spacing_m =")
                && *l != "[unused_frame_cad]"
        })
        .collect::<Vec<_>>()
        .join("\n");
    let path = root.join("armor.toml");
    std::fs::write(&path, text).unwrap();
    (Config::load(&path).unwrap(), root)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

#[test]
fn shipped_config_matches_the_robot_geometry_and_class_contract() {
    let (cfg, _) = test_config("contract");
    let g = &cfg.geometry;
    assert!(close(g.light_bar_spacing_m, 0.135) && close(g.light_bar_length_m, 0.055));
    let names: Vec<_> = cfg
        .classes
        .iter()
        .map(|c| (c.id, c.name.as_str(), c.team.as_str(), c.robot.as_str()))
        .collect();
    let robots = ["hero", "engineer", "infantry", "sentry"];
    for (id, name, team, robot) in names {
        assert_eq!(team, if id < 4 { "blue" } else { "red" });
        assert_eq!(robot, robots[id as usize % 4]);
        assert!(name.starts_with(team));
    }
    let face = cfg.face_image("sticker", &cfg.classes[4]).unwrap();
    assert!(face.ends_with("image/1.png"), "{face:?}");
    assert_eq!(build::available_face_sets(&cfg), vec!["sticker".to_string()]);
}

#[test]
fn keypoints_are_bar_ends_in_tl_tr_br_bl_order() {
    let (cfg, _) = test_config("kp");
    let k = panel_keypoints(&cfg.geometry);
    assert_eq!(k[0], [-0.0675, 0.0275, 0.008]);
    assert_eq!(k[1], [0.0675, 0.0275, 0.008]);
    assert_eq!(k[2], [0.0675, -0.0275, 0.008]);
    assert_eq!(k[3], [-0.0675, -0.0275, 0.008]);
    assert!(close(norm(&sub(&k[1], &k[0])), 0.135) && close(norm(&sub(&k[3], &k[0])), 0.055));
    // Keypoints lie on the generated bar meshes' front faces at the bar ends.
    let bars = mesh::light_bars(&cfg.geometry);
    for (bar, kps) in bars.iter().zip([[k[0], k[3]], [k[1], k[2]]]) {
        let (lo, hi) = bar.bounds();
        let cx = (lo[0] + hi[0]) as f64 / 2.0;
        for p in kps {
            assert!((cx - p[0]).abs() < 1e-6);
            assert!((hi[2] as f64 - p[2]).abs() < 1e-6);
            assert!((hi[1] as f64 - p[1].abs()).abs() < 1e-6);
        }
    }
}

/// Frontal view of a panel 2 m away: the label order is TL TR BR BL, and a
/// horizontal flip permutes it by flip_idx.
#[test]
fn image_order_and_flip_idx() {
    let (cfg, _) = test_config("flip");
    let k = panel_keypoints(&cfg.geometry);
    let (w, h, f) = (960.0, 540.0, focal_from_hfov(960.0, 69.0));
    // Camera looks along -z of the panel: camera x = panel x, camera y = -panel y.
    let uv: Vec<[f64; 2]> = k.iter().map(|p| project(&[p[0], -p[1], 2.0 - p[2]], f, w / 2.0, h / 2.0)).collect();
    let uv: [[f64; 2]; 4] = uv.try_into().unwrap();
    assert_eq!(image_order(&uv), [0, 1, 2, 3]);
    let mirrored = uv.map(|p| [w - p[0], p[1]]);
    let order = image_order(&mirrored);
    // The point now in slot i was originally keypoint order[i]; flip_idx maps i to it.
    assert_eq!(order, FLIP_IDX);
    // Small roll and yaw keep the order.
    let rot = rpy_matrix(&[0.0, 0.0, 0.2]);
    let uv: Vec<[f64; 2]> = k
        .iter()
        .map(|p| {
            let q = mat_vec(&rot, &[p[0], -p[1], 0.0]);
            project(&[q[0], q[1], 2.0 - p[2]], f, w / 2.0, h / 2.0)
        })
        .collect();
    assert_eq!(image_order(&uv.try_into().unwrap()), [0, 1, 2, 3]);
}

#[test]
fn urdf_mounts_face_outward_and_tilt_up() {
    let (cfg, _) = test_config("mounts");
    let mounts = &cfg.mounts["sentry_v2"];
    assert_eq!(mounts.len(), 4);
    for m in mounts {
        let n = mount_normal(m);
        let radial = [m.xyz[0], m.xyz[1], 0.0];
        assert!(dot(&n, &radial) > 0.9 * norm(&radial), "{} faces inward", m.name);
        // URDF pitch -15 deg tilts the normal up by 15 deg.
        assert!((n[2] - 0.2618f64.sin()).abs() < 1e-3, "{} tilt {}", m.name, n[2]);
        // Panel +x maps to the robot's horizontal plane; +y keeps an upward component.
        let k = panel_keypoints(&cfg.geometry);
        let top = mount_point(m, &k[0]);
        let bottom = mount_point(m, &k[3]);
        assert!(top[2] > bottom[2]);
        assert!(close(norm(&sub(&mount_point(m, &k[1]), &top)), 0.135));
        // Seen from outside, TR is to the viewer's right of TL.
        let right = sub(&mount_point(m, &k[1]), &top);
        let viewer_right = [-n[1], n[0], 0.0];
        assert!(dot(&right, &viewer_right) > 0.0);
    }
}

#[test]
fn urdf_mount_values_match_the_sim_when_available() {
    // Set ARMOR_SIM to a sim checkout to compare against the URDF.
    let Ok(sim) = std::env::var("ARMOR_SIM") else {
        eprintln!("ARMOR_SIM unset: skipping the URDF comparison");
        return;
    };
    let text = std::fs::read_to_string(Path::new(&sim).join("urdf/sentry_v2/sentry_v2.urdf")).expect("sentry_v2.urdf under ARMOR_SIM");
    let (cfg, _) = test_config("urdf");
    for m in &cfg.mounts["sentry_v2"] {
        let tag = format!("<joint name=\"{}link\"", m.name);
        let line = text.lines().find(|l| l.contains(&tag)).expect("joint in URDF");
        let attr = |k: &str| -> Vec<f64> {
            let s = line.split(&format!("{k}=\"")).nth(1).unwrap();
            s[..s.find('"').unwrap()].split_whitespace().map(|v| v.parse().unwrap()).collect()
        };
        assert_eq!(attr("xyz"), m.xyz.to_vec());
        assert_eq!(attr("rpy"), m.rpy.to_vec());
    }
}

#[test]
fn rpy_matches_urdf_convention() {
    let r = rpy_matrix(&[0.0, 0.0, std::f64::consts::FRAC_PI_2]);
    let v = mat_vec(&r, &[1.0, 0.0, 0.0]);
    assert!(close(v[0], 0.0) && close(v[1], 1.0));
    let r = rpy_matrix(&[0.1, 0.2, 0.3]);
    let rz = rpy_matrix(&[0.0, 0.0, 0.3]);
    let ry = rpy_matrix(&[0.0, 0.2, 0.0]);
    let rx = rpy_matrix(&[0.1, 0.0, 0.0]);
    let c = mat_mul(&rz, &mat_mul(&ry, &rx));
    for i in 0..3 {
        for j in 0..3 {
            assert!(close(r[i][j], c[i][j]));
        }
    }
}

#[test]
fn build_writes_gltf_keypoints_and_manifest() {
    let (cfg, root) = test_config("build");
    let out = root.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let manifest_path = build::run(&cfg, &out).unwrap();
    let m: Value = serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
    assert_eq!(m["version"], json!(build::MANIFEST_VERSION));
    assert_eq!(m["keypoints"]["flip_idx"], json!([1, 0, 3, 2]));
    assert_eq!(m["keypoints"]["keypoint_names"], json!(["TL", "TR", "BR", "BL"]));
    assert_eq!(m["classes"].as_array().unwrap().len(), 8);
    assert_eq!(m["render"]["width"], json!(960));
    assert_eq!(m["render"]["height"], json!(540));
    assert_eq!(m["face_mix"], json!({"sticker": 1.0}));
    // dot_matrix images are absent, so the set is skipped.
    assert!(m["face_sets"].get("dot_matrix").is_none());
    let splits = m["splits"].as_array().unwrap();
    let total: u64 = splits.iter().map(|s| s["count"].as_u64().unwrap()).sum();
    assert_eq!(total, 16_500);
    assert!(m["profiles"]["gate"]["distance_bands"].is_array());
    assert_eq!(m["keypoints"]["mounts"]["sentry_v2"].as_array().unwrap().len(), 4);
    // Every class mesh exists, has the four parts and an emissive light-bar material.
    for c in m["classes"].as_array().unwrap() {
        let rel = c["meshes"]["sticker"].as_str().unwrap();
        let g: Value = serde_json::from_str(&std::fs::read_to_string(out.join(rel)).unwrap()).unwrap();
        let nodes: Vec<&str> = g["nodes"].as_array().unwrap().iter().map(|n| n["name"].as_str().unwrap()).collect();
        assert_eq!(nodes, ["frame", "face", "light_bar_left", "light_bar_right"]);
        let bar_mat = &g["materials"][2];
        assert!(bar_mat["name"].as_str().unwrap().starts_with("light_bar_"));
        assert_eq!(
            bar_mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"],
            json!(25.0)
        );
        assert!(g["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"].is_object());
        assert!(out.join("meshes").join(g["images"][0]["uri"].as_str().unwrap()).is_file());
        for b in g["buffers"].as_array().unwrap() {
            let len = std::fs::metadata(out.join("meshes").join(b["uri"].as_str().unwrap()))
                .unwrap()
                .len();
            assert_eq!(len, b["byteLength"].as_u64().unwrap());
        }
        // Face UVs: TL vertex maps to the image's top-left.
        assert_eq!(g["extras"]["keypoints_panel_m"], m["keypoints"]["keypoints_panel_m"]);
    }
    assert!(out.join("keypoints.json").is_file());
}

#[test]
fn config_rejects_bad_contracts() {
    let (cfg, root) = test_config("bad");
    let text = std::fs::read_to_string(root.join("armor.toml")).unwrap();
    let bad = text.replacen("id = 7", "id = 9", 1);
    std::fs::write(root.join("bad.toml"), bad).unwrap();
    assert!(Config::load(&root.join("bad.toml")).is_err());
    let bad = text.replace("face_mix = { sticker = 1.0 }", "face_mix = { sticker = 0.5 }");
    std::fs::write(root.join("bad2.toml"), bad).unwrap();
    assert!(Config::load(&root.join("bad2.toml")).is_err());
    // A missing face set used by face_mix fails the build, not silently.
    let bad = text.replace("face_mix = { sticker = 1.0 }", "face_mix = { dot_matrix = 1.0 }");
    std::fs::write(root.join("bad3.toml"), bad).unwrap();
    let c = Config::load(&root.join("bad3.toml")).unwrap();
    assert!(build::run(&c, &root.join("out3")).is_err());
    assert_eq!(cfg.classes.len(), 8);
}

fn truth_and_label(shift_px: f64) -> (String, String) {
    let (w, h, hfov) = (960.0, 540.0, 69.0);
    let f = focal_from_hfov(w, hfov);
    let k = [
        [-0.0675, -0.0275, 2.0],
        [0.0675, -0.0275, 2.0],
        [0.0675, 0.0275, 2.0],
        [-0.0675, 0.0275, 2.0],
    ];
    let mut fields = vec!["3".to_string(), "0.5".into(), "0.5".into(), "0.1".into(), "0.1".into()];
    for p in &k {
        let uv = project(p, f, w / 2.0, h / 2.0);
        fields.extend([((uv[0] + shift_px) / w).to_string(), (uv[1] / h).to_string(), "2".into()]);
    }
    let truth = json!({"width": w, "height": h, "hfov_degrees": hfov, "panels": [
        {"class_id": 3, "face": "sticker", "keypoints_camera": k, "visibility": [2, 2, 2, 2]}]});
    (truth.to_string(), fields.join(" "))
}

#[test]
fn label_check_enforces_half_pixel() {
    let mut s = Summary::default();
    let (t, l) = truth_and_label(0.3);
    check_pair(&t, &l, 8, 0.5, &mut s).unwrap();
    assert_eq!((s.panels, s.keypoints), (1, 4));
    let (t, l) = truth_and_label(0.7);
    assert!(check_pair(&t, &l, 8, 0.5, &mut Summary::default()).is_err());
    // Empty image with an empty label is fine; a truth panel without a label is not.
    let empty = json!({"width": 960, "height": 540, "hfov_degrees": 69.0, "panels": []}).to_string();
    check_pair(&empty, "", 8, 0.5, &mut s).unwrap();
    assert_eq!(s.empty_images, 1);
    assert!(check_pair(&t, "", 8, 0.5, &mut Summary::default()).is_err());
    // Blank faces may never be labelled.
    let blank = t.replace("\"sticker\"", "\"blank\"");
    let (_, l) = truth_and_label(0.0);
    assert!(check_pair(&blank, &l, 8, 0.5, &mut Summary::default()).is_err());
}

#[test]
fn chunks_align_to_scenes_and_skip_done() {
    let c = plan_chunks(1000, 250, 4, |_| false);
    assert!(c.iter().all(|c| c.start % 4 == 0));
    assert_eq!(c.last().unwrap().end, 1000);
    assert_eq!(c.iter().map(|c| c.end - c.start).sum::<u32>(), 1000);
    let c = plan_chunks(1000, 248, 4, |i| i < 500);
    assert_eq!(c.first().unwrap().start, 496);
}

#[test]
fn frame_cad_remap_and_fit() {
    let d = tmp("obj");
    // A 141 x 130 mm slab in the CAD's axes (x thickness, y height, z width).
    let obj = "v -26.9 1.4 -115.5\nv -7.9 131.4 25.5\nv -7.9 1.4 25.5\nf 1 2 3\n";
    std::fs::write(d.join("a.obj"), obj).unwrap();
    let (cfg, _) = test_config("cad");
    let cad = crate::config::FrameCad {
        obj: String::new(),
        axes: ["z".into(), "y".into(), "x".into()],
        offset_mm: [45.0, -66.0, 7.907],
        fit_bar_spacing_m: 0.1258,
    };
    let m = mesh::load_frame_cad(&d.join("a.obj"), &cad, &cfg.geometry).unwrap();
    let (lo, hi) = m.bounds();
    let sx = 0.135 / 0.1258;
    assert!((hi[0] as f64 - 0.0705 * sx).abs() < 1e-5 && (lo[0] as f64 + 0.0705 * sx).abs() < 1e-5);
    assert!((hi[2] as f64).abs() < 1e-5, "front surface at z = 0");
    assert_eq!(m.indices.len(), 3);
}
