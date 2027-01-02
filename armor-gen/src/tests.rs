use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::build;
use crate::check::{check_pair, Rules, Summary, OLD_BARS_M};
use crate::config::{read_table, Config};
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
    let shipped = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/armor-v4-stickers.toml");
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
    let path = root.join("armor-v4-stickers.toml");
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

/// The panel's own order is clockwise in the image from every side it can be seen,
/// including steep views from above where sorting by image height fails.
#[test]
fn corner_order_is_clockwise_in_every_view() {
    let (cfg, _) = test_config("order");
    let k = panel_keypoints(&cfg.geometry);
    let f = focal_from_hfov(960.0, 69.0);
    let view = |rot: &M3, order: [usize; 4]| -> [[f64; 2]; 4] {
        order.map(|i| {
            // Camera looks along -z of the panel: camera x = panel x, y = -panel y.
            let q = mat_vec(rot, &[k[i][0], -k[i][1], 0.0]);
            project(&[q[0], q[1], 1.0 + q[2]], f, 480.0, 270.0)
        })
    };
    for roll in [-2.5, -0.9, -0.2, 0.0, 0.6, 1.4, 3.0] {
        for (pitch, yaw) in [(0.0, 0.0), (1.1, 0.7), (-1.2, 0.4), (0.3, -1.3)] {
            let rot = mat_mul(&rpy_matrix(&[0.0, 0.0, roll]), &rpy_matrix(&[pitch, yaw, 0.0]));
            assert!(is_convex_clockwise(&view(&rot, [0, 1, 2, 3])));
            assert!(!is_convex_clockwise(&view(&rot, FLIP_IDX)));
            assert!(!is_convex_clockwise(&view(&rot, [0, 2, 1, 3])));
        }
    }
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
    let text = std::fs::read_to_string(root.join("armor-v4-stickers.toml")).unwrap();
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

fn rules() -> Rules {
    Rules {
        spacing_m: 0.135,
        length_m: 0.055,
        patterns: vec![],
        num_classes: 8,
        tolerance_px: 0.5,
    }
}

#[test]
fn check_rejects_wrong_kinds_sizes_and_views() {
    let ok = |t: &Value, l: &str, r: &Rules| check_pair(&t.to_string(), l, r, &mut Summary::default()).is_ok();
    let (text, label) = truth_and_label(0.0);
    let t: Value = serde_json::from_str(&text).unwrap();
    assert!(ok(&t, &label, &rules()));
    for (kind, fine) in [("unlit", true), ("base", false), ("outpost", false), ("border", false)] {
        let mut u = t.clone();
        u["unlabelled"] = json!([{"kind": kind, "distance": 3.0}]);
        assert_eq!(ok(&u, &label, &rules()), fine, "{kind}");
    }
    let led = Rules {
        patterns: ["1", "4", "3", "7", "1", "4", "3", "7"].map(String::from).to_vec(),
        ..rules()
    };
    let mut p = t.clone();
    p["skipped"] = json!([]);
    p["lit_in_view"] = json!(1);
    p["panels"][0]["pattern"] = json!("7");
    assert!(ok(&p, &label, &led));
    p["panels"][0]["pattern"] = json!("3");
    assert!(!ok(&p, &label, &led) && !ok(&t, &label, &led));
    let bigger = Rules {
        spacing_m: 0.14,
        ..rules()
    };
    assert!(!ok(&t, &label, &bigger));
    let mut high = t.clone();
    high["camera"] = json!({"height": 1.2, "up_degrees": -30.0});
    assert!(ok(&high, &label, &rules()), "2 m away from a raised area is fine");
    high["unlabelled"] = json!([{"kind": "unlit", "distance": 0.8}]);
    assert!(!ok(&high, &label, &rules()));
}

#[test]
fn check_catches_readable_panels_without_a_label() {
    let led = Rules {
        patterns: ["1", "4", "3", "7", "1", "4", "3", "7"].map(String::from).to_vec(),
        ..rules()
    };
    let (text, label) = truth_and_label(0.0);
    let mut t: Value = serde_json::from_str(&text).unwrap();
    t["panels"][0]["pattern"] = json!("7");
    let run = |t: &Value, l: &str| {
        let mut s = Summary::default();
        check_pair(&t.to_string(), l, &led, &mut s).map(|_| s).map_err(|e| e.to_string())
    };
    // Truth from before left-out panels were recorded.
    assert!(run(&t, &label).unwrap_err().contains("does not record"));
    // gate/000445: a red 3 seen through the frame, 41% visible, no label.
    let part = json!({"class_id": 6, "box": [405.0, 257.0, 431.0, 291.0], "turned_degrees": 50.0,
                      "visible_share": 0.41, "visible_px2": 205.3, "ignore": true});
    t["skipped"] = json!([part]);
    t["lit_in_view"] = json!(2);
    let s = run(&t, &label).unwrap();
    assert_eq!((s.skipped, s.ignored), (1, 1));
    let with = |key: &str, v: Value| {
        let mut u = t.clone();
        u["skipped"][0][key] = v;
        u
    };
    assert!(run(&with("visible_share", json!(0.6)), &label)
        .unwrap_err()
        .contains("readable panel without a label"));
    assert!(run(&with("ignore", json!(false)), &label).unwrap_err().contains("not ignored"));
    // Mostly visible is fine to leave out when it is edge-on or under 5 px.
    let mut thin = with("visible_share", json!(1.0));
    thin["skipped"][0]["turned_degrees"] = json!(84.0);
    assert!(run(&thin, &label).is_ok());
    thin["skipped"][0]["turned_degrees"] = json!(60.0);
    thin["skipped"][0]["box"] = json!([405.0, 257.0, 409.0, 291.0]);
    assert!(run(&thin, &label).is_ok());
    // A lit panel that is neither labelled nor recorded.
    t["lit_in_view"] = json!(3);
    assert!(run(&t, &label).unwrap_err().contains("3 lit panels in view"));
}

#[test]
fn a_panel_with_hidden_corners_needs_half_of_it_visible() {
    let (text, label) = truth_and_label(0.0);
    let mut t: Value = serde_json::from_str(&text).unwrap();
    let mut f: Vec<String> = label.split(' ').map(String::from).collect();
    for i in 0..3 {
        t["panels"][0]["visibility"][i] = json!(0);
        for (j, v) in ["0", "0", "0"].iter().enumerate() {
            f[5 + 3 * i + j] = v.to_string();
        }
    }
    let ok = |t: &Value| check_pair(&t.to_string(), &f.join(" "), &rules(), &mut Summary::default()).is_ok();
    assert!(!ok(&t));
    t["panels"][0]["visible_share"] = json!(0.4);
    assert!(!ok(&t));
    t["panels"][0]["visible_share"] = json!(0.7);
    assert!(ok(&t));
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
    check_pair(&t, &l, &rules(), &mut s).unwrap();
    assert_eq!((s.panels, s.keypoints), (1, 4));
    let (t, l) = truth_and_label(0.7);
    assert!(check_pair(&t, &l, &rules(), &mut Summary::default()).is_err());
    // Empty image with an empty label is fine; a truth panel without a label is not.
    let empty = json!({"width": 960, "height": 540, "hfov_degrees": 69.0, "panels": []}).to_string();
    check_pair(&empty, "", &rules(), &mut s).unwrap();
    assert_eq!(s.empty_images, 1);
    assert!(check_pair(&t, "", &rules(), &mut Summary::default()).is_err());
    // Blank faces may never be labelled.
    let blank = t.replace("\"sticker\"", "\"blank\"");
    let (_, l) = truth_and_label(0.0);
    assert!(check_pair(&blank, &l, &rules(), &mut Summary::default()).is_err());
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
        rotate_deg: 0.0,
        offset_mm: [45.0, -66.0, 7.907],
        fit_bar_spacing_m: 0.1258,
        skip_objects: vec![],
    };
    let m = mesh::load_frame_cad(&d.join("a.obj"), &cad, &cfg.geometry).unwrap();
    let (lo, hi) = m.bounds();
    let sx = 0.135 / 0.1258;
    assert!((hi[0] as f64 - 0.0705 * sx).abs() < 1e-5 && (lo[0] as f64 + 0.0705 * sx).abs() < 1e-5);
    assert!((hi[2] as f64).abs() < 1e-5, "front surface at z = 0");
    assert_eq!(m.indices.len(), 3);
}

#[test]
fn frame_cad_straightens_a_tilted_drawing() {
    // A 100 mm tall plate drawn leaning 30 degrees, its front 20 mm along its own normal.
    let (sin, cos) = 30f64.to_radians().sin_cos();
    let at = |y: f64| (y * cos + 20.0 * sin, 20.0 * cos - y * sin);
    let ((x0, y0), (x1, y1)) = (at(-50.0), at(50.0));
    let obj = format!("v {x0} {y0} -118\nv {x1} {y1} 118\nv {x1} {y1} -118\nf 1 2 3\n");
    let d = tmp("tilted-obj");
    std::fs::write(d.join("a.obj"), obj).unwrap();
    let (cfg, _) = test_config("tilted");
    let cad = crate::config::FrameCad {
        obj: String::new(),
        axes: ["z".into(), "x".into(), "y".into()],
        rotate_deg: -30.0,
        offset_mm: [0.0, 0.0, -20.0],
        fit_bar_spacing_m: cfg.geometry.light_bar_spacing_m,
        skip_objects: vec![],
    };
    let (lo, hi) = mesh::load_frame_cad(&d.join("a.obj"), &cad, &cfg.geometry).unwrap().bounds();
    for (got, want) in [(lo, [-0.118, -0.05, 0.0]), (hi, [0.118, 0.05, 0.0])] {
        assert!((0..3).all(|i| (got[i] as f64 - want[i]).abs() < 1e-6), "{got:?} {want:?}");
    }
}

fn led_config(test: &str) -> Config {
    let root = tmp(&format!("led-{test}"));
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("config/armor-v5-led.toml")).unwrap();
    let text = regex_free_env(&text);
    std::fs::write(root.join("armor-v5-led.toml"), text).unwrap();
    Config::load(&root.join("armor-v5-led.toml")).unwrap()
}

fn regex_free_env(text: &str) -> String {
    ["ARMOR_SIM", "ARMOR_HDRI", "BLENDER", "ARMOR_PYTHON", "ARMOR_OUT"]
        .iter()
        .fold(text.to_string(), |t, v| t.replace(&format!("${{{v}}}"), "/x"))
}

#[test]
fn led_panel_matches_the_2027_contract() {
    let cfg = led_config("contract");
    let g = &cfg.geometry;
    let led = g.led_panel.as_ref().unwrap();
    let border = led.border_mm();
    assert_eq!(border.len(), 64);
    // Keypoints are LED centres: the ends of the straight border columns, in the window plane.
    for k in panel_keypoints(g) {
        assert_eq!(k[2], 0.0);
        assert!(border
            .iter()
            .any(|b| (b[0] / 1000.0 - k[0]).abs() < 1e-5 && (b[1] / 1000.0 - k[1]).abs() < 1e-5));
    }
    // The label box is the border plus 5 mm.
    let (mx, my) = border.iter().fold((0.0f64, 0.0f64), |(x, y), b| (x.max(b[0]), y.max(b[1])));
    let b = label_box_corners(g)[1];
    assert!((b[0] * 1000.0 - mx - 5.0).abs() < 1e-3 && (b[1] * 1000.0 - my - 5.0).abs() < 1e-3);
    let count = |n: &str| led.pattern_mm(n).len();
    assert_eq!(led.patterns.len(), 6, "only 1, 3, 4, 7, base and outpost");
    assert_eq!(["1", "3", "4", "7"].map(count), [44, 54, 60, 51]);
    let faces: Vec<_> = cfg.classes.iter().map(|c| cfg.face_name("led", c).unwrap()).collect();
    assert_eq!(
        faces,
        ["1", "4", "3", "7", "1", "4", "3", "7", "base", "outpost", "base", "outpost"]
    );
}

#[test]
fn led_housing_has_the_drawn_size_and_faces_outward() {
    let m = mesh::led_housing(2.5);
    let (lo, hi) = m.bounds();
    let size: Vec<f32> = (0..3).map(|i| (hi[i] - lo[i]) * 1000.0).collect();
    assert!(
        (size[0] - 141.0).abs() < 0.01 && (size[1] - 125.0).abs() < 0.01 && (size[2] - 22.0).abs() < 0.01,
        "{size:?}"
    );
    let volume: f64 = m
        .indices
        .chunks(3)
        .map(|t| {
            let p = |i: u32| m.positions[i as usize].map(f64::from);
            let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
            dot(
                &a,
                &[b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]],
            ) / 6.0
        })
        .sum();
    assert!(volume > 0.0, "inward winding: {volume}");
}

#[test]
fn gate_profile_is_the_same_for_every_face() {
    let (old, _) = test_config("gate");
    let new = led_config("new");
    let json = |c: &Config| serde_json::to_value(&c.profiles["gate"]).unwrap();
    assert_eq!(json(&old), json(&new));
    let split = |c: &Config| c.splits.iter().find(|s| s.name == "gate").map(|s| (s.count, s.seed)).unwrap();
    assert_eq!(split(&old), split(&new));
}

fn old_config(test: &str) -> Config {
    let root = tmp(&format!("old-{test}"));
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("config");
    for f in ["armor-v5-led.toml", "armor-v6-stickers.toml", "armor-v6-stickers-wide.toml"] {
        let text = std::fs::read_to_string(dir.join(f)).unwrap();
        std::fs::write(root.join(f), regex_free_env(&text)).unwrap();
    }
    Config::load(&root.join("armor-v6-stickers.toml")).unwrap()
}

#[test]
fn old_panel_config_builds_on_the_led_one() {
    let (led, old) = (led_config("old"), old_config("old"));
    let g = &old.geometry;
    assert!(g.led_panel.is_none() && g.sticker_panel.is_some());
    // The robot takes one panel size, so old bars and relabelled LED panels must agree.
    assert_eq!((g.light_bar_spacing_m, g.light_bar_length_m), OLD_BARS_M);
    let robots = ["1", "2", "3", "sentry"];
    let structures = ["base", "outpost"];
    assert_eq!(
        old.patterns().unwrap(),
        [&robots[..], &robots[..], &structures[..], &structures[..]].concat()
    );
    let ids = |c: &Config| c.classes.iter().map(|c| c.id).collect::<Vec<_>>();
    assert_eq!(ids(&led), ids(&old));
    // The tapered bars are centred on the corners and as long as the label there, within 0.5 mm; faces point outward.
    let k = panel_keypoints(g);
    for (bar, x) in mesh::light_bars(g).iter().zip([k[0][0], k[1][0]]) {
        let (lo, hi) = bar.bounds();
        assert!(((lo[0] + hi[0]) as f64 / 2.0 - x).abs() < 5e-4 && (hi[2] as f64 - k[0][2]).abs() < 1e-6);
        let half = hi[1] as f64;
        assert!(half >= k[0][1] && half < k[0][1] + 5e-4);
        let volume: f64 = bar
            .indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| bar.positions[i as usize].map(f64::from));
                dot(
                    &a,
                    &[b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]],
                ) / 6.0
            })
            .sum();
        assert!((volume - 3.2197e-4 * g.light_bar_depth_m).abs() < 2e-7, "{volume}");
    }
}

#[test]
fn an_overlay_cannot_remove_what_its_base_lacks() {
    let root = tmp("overlay");
    std::fs::write(root.join("a.toml"), "x = 1\n[t]\ny = 2\nz = [1, 2]\n").unwrap();
    std::fs::write(root.join("b.toml"), "base = \"a.toml\"\nremove = [\"t.y\"]\n[t]\nz = [3]\n").unwrap();
    std::fs::write(root.join("c.toml"), "base = \"a.toml\"\nremove = [\"t.w\"]\n").unwrap();
    let got = read_table(&root.join("b.toml")).unwrap();
    assert_eq!(got, toml::from_str::<toml::Table>("x = 1\n[t]\nz = [3]\n").unwrap());
    assert!(read_table(&root.join("c.toml")).is_err());
}

#[test]
fn reach_rows_are_checked_and_reach_the_manifest() {
    let mut cfg = old_config("reach");
    let profile = |c: &Config, split: &str| {
        let s = c.splits.iter().find(|s| s.name == split).unwrap();
        serde_json::to_value(&c.profiles[&s.profile]).unwrap()
    };
    let far = profile(&cfg, "old3_reach_far");
    assert_eq!(far["reach"], json!([[0.5, 0.0, 60.0, 6.0, 7.0], [0.5, 0.0, 60.0, 7.0, 8.0]]));
    assert!(profile(&cfg, "old3_far").get("reach").is_none(), "other profiles stay as they were");
    let mut ok = |rows: Vec<[f64; 5]>, objects: bool| {
        let p = cfg.profiles.get_mut("x3_reach_far").unwrap();
        (p.reach, p.objects) = (Some(rows), objects);
        cfg.validate().is_ok()
    };
    let good = [1.0, 75.0, 80.0, 1.0, 4.0];
    assert!(ok(vec![good], false));
    assert!(!ok(vec![good], true), "objects scenes may have no lit panel");
    assert!(!ok(vec![], false));
    for (i, v) in [
        (0, 0.5),
        (0, -1.0),
        (1, 80.0),
        (1, -5.0),
        (2, 90.0),
        (3, 0.0),
        (4, 1.0),
        (4, f64::NAN),
    ] {
        let mut row = good;
        row[i] = v;
        assert!(!ok(vec![row], false), "{row:?}");
    }
}

#[test]
fn tiles_and_structures_need_objects_and_signs() {
    let mut cfg = old_config("structures");
    assert!(cfg.profiles["x5_structures"].structures && cfg.profiles["x5_tiles"].tiles);
    assert!(!cfg.profiles["x5_tiles"].structures, "the tile pictures must stay free of bases");
    assert!(cfg.validate().is_ok());
    for (objects, signs) in [(true, false), (false, true), (false, false)] {
        let p = cfg.profiles.get_mut("x5_structures").unwrap();
        (p.objects, p.signs) = (objects, signs);
        assert!(cfg.validate().is_err(), "objects {objects}, signs {signs}");
    }
}

#[test]
fn the_large_panel_is_the_small_one_95_mm_wider() {
    let mut cfg = old_config("wide");
    let wide = Config::load(&cfg.path(cfg.render.wide_panel.as_ref().unwrap()).unwrap()).unwrap();
    assert!(wide.render.wide_panel.is_none());
    for (s, w) in panel_keypoints(&cfg.geometry).iter().zip(panel_keypoints(&wide.geometry)) {
        assert!((w[0] - s[0] - 0.0475 * s[0].signum()).abs() < 1e-9 && w[1..] == s[1..]);
    }
    let (small, large) = (mesh::light_bars(&cfg.geometry), mesh::light_bars(&wide.geometry));
    for (s, w) in small.iter().zip(&large) {
        let ((sl, sh), (wl, wh)) = (s.bounds(), w.bounds());
        assert!(
            (0..3).all(|i| (sh[i] - sl[i] - wh[i] + wl[i]).abs() < 1e-6),
            "same bars, further apart"
        );
    }
    assert_eq!(cfg.profiles["wide_mix"].wide, Some(0.85));
    cfg.render.wide_panel = None;
    assert!(cfg.validate().is_err());
}

#[test]
fn old_panels_show_both_numbers_of_class_2_4() {
    let two = old_config("four");
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("config/armor-v6-stickers-four.toml")).unwrap();
    std::fs::write(two.base_dir.join("four.toml"), text).unwrap();
    let four = Config::load(&two.base_dir.join("four.toml")).unwrap();
    let shown = |c: &Config| {
        c.classes
            .iter()
            .map(|k| c.face_name("sticker", k).unwrap().to_string())
            .collect::<Vec<_>>()
    };
    for (i, (a, b)) in shown(&two).iter().zip(shown(&four)).enumerate() {
        assert_eq!(
            (a.as_str(), b.as_str()),
            if i == 1 || i == 5 {
                ("2.png", "4.png")
            } else {
                (a.as_str(), a.as_str())
            }
        );
    }
    assert!(four.splits.iter().all(|s| two.splits.iter().all(|t| t.seed != s.seed)));
}

#[test]
fn symbols_are_a_share_and_need_their_classes() {
    let mut cfg = old_config("symbols");
    assert_eq!(cfg.profiles["x6_mix"].symbols, Some(0.55));
    assert!(cfg.validate().is_ok());
    cfg.profiles.get_mut("x6_mix").unwrap().symbols = Some(1.5);
    assert!(cfg.validate().is_err());
    cfg.profiles.get_mut("x6_mix").unwrap().symbols = Some(0.5);
    cfg.classes.retain(|c| c.robot != "outpost");
    assert!(cfg.validate().is_err());
}

#[test]
fn a_profile_can_start_from_another() {
    let root = tmp("like");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("config");
    for f in ["armor-v5-led.toml", "armor-v6-stickers.toml"] {
        let text = std::fs::read_to_string(dir.join(f)).unwrap();
        std::fs::write(root.join(f), regex_free_env(&text)).unwrap();
    }
    let load = |text: &str| {
        let path = root.join("bots.toml");
        std::fs::write(&path, format!("base = \"armor-v6-stickers.toml\"\n{text}")).unwrap();
        Config::load(&path)
    };
    let cfg = load("[profiles.b]\nlike = \"x3_far\"\nrobots = [\"known\"]\nsequence = 16\nmotion_blur_scale = 2.0\n").unwrap();
    let (a, b) = (&cfg.profiles["x3_far"], &cfg.profiles["b"]);
    assert_eq!(
        (&a.distance_bands, a.hard, a.motion_blur_p),
        (&b.distance_bands, b.hard, b.motion_blur_p)
    );
    assert_eq!(
        (b.sequence, b.motion_blur_scale, a.motion_blur_scale),
        (Some(16), Some(2.0), Some(1.8))
    );
    assert!(a.robots.is_empty() && b.robots == ["known"]);
    assert!(load("[profiles.b]\nlike = \"nothing\"\n").is_err());
    assert!(load("[profiles.b]\nlike = \"std\"\n[profiles.c]\nlike = \"b\"\n").is_err());
    for bad in [
        "sequence = 16",
        "robots = [\"known\"]\nsequence = 0",
        "robots = [\"known\"]\ndepth = 1.5",
        "robots = [\"known\"]\nsequence = 4\nobjects = true",
    ] {
        assert!(
            load(&format!(
                "[profiles.b]\n{bad}\n[[splits]]\nname = \"b\"\nprofile = \"b\"\ncount = 1\nseed = 1\n"
            ))
            .is_err(),
            "{bad}"
        );
    }
}
