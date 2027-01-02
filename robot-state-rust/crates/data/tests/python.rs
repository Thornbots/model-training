//! Against what the Python loader made, in the folder `V12_EXAMPLES`. Run with `-- --ignored`.

use data::random::{Numpy, Torch};
use data::{find_records, Batch, Clips, Depth, Loader, Options};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

fn base() -> PathBuf {
    PathBuf::from(std::env::var_os("V12_EXAMPLES").expect("V12_EXAMPLES"))
}

struct Tensors(HashMap<String, (String, Vec<u8>)>);

impl Tensors {
    fn open(name: &str) -> Self {
        let path = base().join(format!("{name}.safetensors"));
        let file = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let n = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let head: serde_json::Map<String, Value> = serde_json::from_slice(&file[8..n]).unwrap();
        Self(
            head.into_iter()
                .filter(|(k, _)| k != "__metadata__")
                .map(|(k, v)| {
                    let at = |i: usize| n + v["data_offsets"][i].as_u64().unwrap() as usize;
                    (
                        k,
                        (
                            v["dtype"].as_str().unwrap().into(),
                            file[at(0)..at(1)].to_vec(),
                        ),
                    )
                })
                .collect(),
        )
    }

    fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    fn bytes(&self, name: &str) -> &[u8] {
        &self.0.get(name).unwrap_or_else(|| panic!("no {name}")).1
    }

    fn get(&self, name: &str) -> Vec<f64> {
        let b = self.bytes(name);
        match self.0[name].0.as_str() {
            "F64" => b
                .chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            "F32" => b
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
                .collect(),
            "I64" => b
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as f64)
                .collect(),
            k => panic!("{name} is {k}"),
        }
    }
}

#[test]
#[ignore = "needs V12_EXAMPLES"]
fn numpy_numbers_are_identical() {
    let t = Tensors::open("examples/data/random");
    for seed in [&[0, 0, 0][..], &[0, 3, 17], &[0, 0, 5, 1]] {
        let mut r = Numpy::new(seed);
        let key = format!(
            "np{}",
            seed.iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join("_")
        );
        let mut same = |name: &str, n: usize, f: &mut dyn FnMut(&mut Numpy) -> f64| {
            let mine: Vec<f64> = (0..n).map(|_| f(&mut r)).collect();
            assert_eq!(mine, t.get(&format!("{key}.{name}")), "{key}.{name}");
        };
        same("normal", 2000, &mut |r| r.normal(0.0, 1.0));
        same("random", 50, &mut |r| r.random());
        same("uniform", 50, &mut |r| r.uniform(0.8, 1.2));
        same("int31", 50, &mut |r| r.integers(0, 1 << 31) as f64);
        same("int7", 50, &mut |r| r.integers(1, 7) as f64);
        same("choice", 50, &mut |r| {
            r.choice(&[0.0, 0.15, 0.5], &[0.4, 0.4, 0.2])
        });
        same("after", 9, &mut |r| r.normal(0.0, 1.0));
    }
}

#[test]
#[ignore = "needs V12_EXAMPLES"]
fn torch_numbers_match() {
    let t = Tensors::open("examples/data/random");
    for n in [5usize, 15, 16, 17, 100, 5000] {
        let mut g = Torch::new(12345 + n as u64);
        let mut mine = vec![0f32; n];
        g.randn(&mut mine);
        let theirs = t.get(&format!("torch{n}.randn"));
        let off = mine
            .iter()
            .zip(&theirs)
            .filter(|(a, b)| **a as f64 != **b)
            .count();
        let worst = mine
            .iter()
            .zip(&theirs)
            .map(|(a, b)| (*a as f64 - b).abs())
            .fold(0.0, f64::max);
        println!("randn {n}: {off} differ, by at most {worst:e}");
        assert!(worst < 1e-6);
        let mine: Vec<f64> = (0..4).map(|_| g.rand() as f64).collect();
        assert_eq!(mine, t.get(&format!("torch{n}.rand4")));
    }
}

/// Largest difference of the small numbers, and depth pixels in all and wrong.
#[derive(Default, Debug)]
struct Gap {
    small: f64,
    pixels: usize,
    wrong: usize,
    holes: usize,
    pictures: usize,
}

impl Gap {
    fn check(self, name: &str) {
        let share = self.wrong as f64 / self.pixels.max(1) as f64;
        println!("{name}: {} pictures identical, poses and truth within {:.1e}, depth {} of {} wrong ({:.5}%), {} of them holes", self.pictures, self.small, self.wrong, self.pixels, share * 100.0, self.holes);
        assert!(self.small < 1e-6 && share < 1e-3, "{name}");
    }

    /// Clip `b` of a batch against the example's clip `gt`, whose tensors hold `of` clips.
    fn add(
        &mut self,
        t: &Tensors,
        name: &str,
        batch: &Batch,
        b: usize,
        (from, of): (usize, usize),
        frames: usize,
    ) {
        for f in 0..frames {
            let i = f * batch.clips + b;
            let mut near = |key: String, mine: Vec<f32>, whole: bool| {
                let all = t.get(&key);
                let theirs = if whole {
                    &all[..]
                } else {
                    &all[all.len() / of * from..all.len() / of * (from + 1)]
                };
                assert_eq!(mine.len(), theirs.len(), "{name} {key}");
                for (a, b) in mine.iter().zip(theirs) {
                    // Of 32-bit numbers above 1 only the relative difference can be that small.
                    self.small = self.small.max((*a as f64 - b).abs() / b.abs().max(1.0));
                }
            };
            near(format!("f{f}.colour"), batch.colour[i].to_vec(), false);
            near(format!("f{f}.cam"), batch.cam[i].to_vec(), false);
            near(format!("f{f}.rot"), batch.rot[i].concat(), false);
            // examples/ was made before positions were carried on between updates; the cases first and second are its clips made anew.
            if name.starts_with("examples-more/") || name == "check1" {
                near(format!("f{f}.ego"), batch.ego[i].to_vec(), false);
            }
            near(format!("f{f}.dt"), vec![batch.dt[i]], false);
            let (g, key) = (&batch.truth[i], |k: &str| format!("f{f}.gt{from}.{k}"));
            near(key("state"), g.state.concat(), true);
            near(key("inv"), g.inv.concat(), true);
            near(key("uv"), g.uv.concat(), true);
            for (k, v) in [
                ("depth", &g.depth),
                ("led", &g.led),
                ("lit", &g.lit),
                ("new", &g.new),
                ("share", &g.share),
            ] {
                near(key(k), v.clone(), true);
            }
            for (k, v) in [("id", &g.id), ("cls", &g.cls)] {
                assert_eq!(
                    v.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    t.get(&key(k)),
                    "{name} {k}"
                );
            }
            let image = format!("f{f}.image");
            if t.has(&image) {
                let (n, theirs) = (batch.image.len() / batch.truth.len(), t.bytes(&image));
                assert!(
                    batch.image[i * n..(i + 1) * n] == theirs[from * n..(from + 1) * n],
                    "{name} frame {f}: picture differs"
                );
                self.pictures += 1;
            }
            let n = batch.depth.len() / batch.truth.len();
            let theirs = &t.get(&format!("f{f}.depth"))[from * n..(from + 1) * n];
            self.pixels += n;
            for (a, b) in batch.depth[i * n..(i + 1) * n].iter().zip(theirs) {
                self.wrong += (*a as f64 != *b) as usize;
                self.holes += ((*a == 0.0) != (*b == 0.0)) as usize;
            }
        }
    }
}

/// `args` as Python's `Clips` takes them.
fn open(dirs: &Value, length: &Value, args: &Value) -> Clips {
    let dirs: Vec<PathBuf> = dirs
        .as_array()
        .unwrap()
        .iter()
        .map(|d| base().join(d.as_str().unwrap()))
        .collect();
    let flag = |k: &str| args.get(k).is_none_or(|v| v.as_bool().unwrap());
    let opts = Options {
        length: length.as_u64().unwrap() as usize,
        short: args
            .get("short")
            .map_or(0, |v| v.as_u64().unwrap() as usize),
        noise: flag("noise"),
        drop: args.get("drop").map_or(0.0, |v| v.as_f64().unwrap()),
        seed: args.get("seed").map_or(0, |v| v.as_u64().unwrap()),
        colour: flag("colour"),
        depth: if !flag("depth") {
            Depth::Without
        } else if flag("real") {
            Depth::Real
        } else {
            Depth::Clean
        },
        hide: args.get("hide").map(|v| v.as_f64().unwrap()),
        ..Default::default()
    };
    Clips::new(&find_records(&dirs).unwrap(), opts).unwrap()
}

fn examples() -> Clips {
    let about: Value =
        serde_json::from_slice(&std::fs::read(base().join("examples/data/clips.json")).unwrap())
            .unwrap();
    let clips = open(&about["dirs"], &about["length"], &about["args"]);
    assert_eq!(clips.pictures as u64, about["pictures"].as_u64().unwrap());
    let mine: Vec<Vec<PathBuf>> = (0..clips.len())
        .map(|i| clips.paths(i).into_iter().map(Into::into).collect())
        .collect();
    let theirs: Vec<Vec<PathBuf>> = about["clips"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            c.as_array()
                .unwrap()
                .iter()
                .map(|p| base().join(p.as_str().unwrap()))
                .collect()
        })
        .collect();
    assert_eq!(mine, theirs);
    clips
}

fn whole(clips: &Clips, file: &str, epoch: u64, item: usize) {
    let (t, batch) = (Tensors::open(file), clips.batch(epoch, &[item]).unwrap());
    assert!(
        t.has(&format!("f{}.dt", batch.frames - 1)) && !t.has(&format!("f{}.dt", batch.frames)),
        "{file}: {} frames",
        batch.frames
    );
    let mut gap = Gap::default();
    gap.add(&t, file, &batch, 0, (0, 1), batch.frames);
    gap.check(file);
}

#[test]
#[ignore = "needs V12_EXAMPLES"]
fn clip_without_noise() {
    let about: Value =
        serde_json::from_slice(&std::fs::read(base().join("examples/data/clips.json")).unwrap())
            .unwrap();
    let clips = open(
        &about["dirs"],
        &about["length"],
        &serde_json::json!({"noise": false, "colour": false}),
    );
    let (t, mut gap) = (Tensors::open("examples/data/check1"), Gap::default());
    gap.add(&t, "check1", &clips.batch(0, &[1]).unwrap(), 0, (0, 1), 4);
    gap.check("check1");
}

#[test]
#[ignore = "needs V12_EXAMPLES"]
fn clips_with_noise() {
    let clips = examples();
    for (epoch, item) in [(0, 0), (0, 1), (1, 1), (0, 19)] {
        whole(
            &clips,
            &format!("examples/data/clip{item}_epoch{epoch}"),
            epoch,
            item,
        );
    }
}

#[test]
#[ignore = "needs V12_EXAMPLES"]
fn batch_of_three() {
    let (clips, t, mut gap) = (
        examples(),
        Tensors::open("examples/step/batch"),
        Gap::default(),
    );
    let batch = clips.batch(0, &[0, 1, 19]).unwrap();
    for b in 0..3 {
        gap.add(&t, "batch", &batch, b, (b, 3), 3);
    }
    gap.check("step/batch");
    // Cut to the shortest clip, and otherwise the same as the clips alone.
    let alone: Vec<Batch> = [0, 1, 19]
        .iter()
        .map(|&c| clips.batch(0, &[c]).unwrap())
        .collect();
    assert_eq!(batch.frames, alone.iter().map(|a| a.frames).min().unwrap());
    let (n, d) = (
        batch.image.len() / batch.truth.len(),
        batch.depth.len() / batch.truth.len(),
    );
    for t in 0..batch.frames {
        for (b, a) in alone.iter().enumerate() {
            let i = t * 3 + b;
            assert!(
                batch.image[i * n..(i + 1) * n] == a.image[t * n..(t + 1) * n]
                    && batch.depth[i * d..(i + 1) * d] == a.depth[t * d..(t + 1) * d]
            );
            assert!(
                batch.path[i] == a.path[t]
                    && batch.truth[i] == a.truth[t]
                    && batch.ego[i] == a.ego[t]
            );
        }
    }
}

#[test]
#[ignore = "needs V12_EXAMPLES"]
fn loader_gives_every_batch_in_order() {
    let clips = Arc::new(examples());
    let order = clips.batches(3, &[0, 2]);
    assert_eq!(order.len(), 6); // 20 clips: the last two don't fill a batch
    let mut n = 0;
    for (batch, some) in Loader::new(clips.clone(), 2, order.clone(), 4, 2)
        .unwrap()
        .zip(&order)
    {
        let (batch, same) = (batch.unwrap(), clips.batch(2, some).unwrap());
        assert!(batch.image == same.image && batch.depth == same.depth && batch.path == same.path);
        n += 1;
    }
    assert_eq!(n, 6);
    drop(Loader::new(clips, 0, order, 2, 1).unwrap());
}

#[test]
#[ignore = "needs V12_EXAMPLES"]
fn other_chunks() {
    let cases: Value =
        serde_json::from_slice(&std::fs::read(base().join("examples-more/cases.json")).unwrap())
            .unwrap();
    for c in cases.as_array().unwrap() {
        let (name, clips) = (
            c["name"].as_str().unwrap(),
            open(&c["dirs"], &c["length"], &c["args"]),
        );
        assert_eq!(
            serde_json::json!([clips.len(), clips.pictures, clips.left_out]),
            serde_json::json!([c["clips"], c["pictures"], c["left_out"]]),
            "{name}"
        );
        let paths: Vec<_> = (0..clips.len()).map(|i| clips.paths(i)).collect();
        assert_eq!(serde_json::to_value(paths).unwrap(), c["paths"], "{name}");
        if let Some(batch) = c.get("batch") {
            let (batch, piece) = (
                batch.as_u64().unwrap() as usize,
                c["piece"].as_u64().unwrap() as usize,
            );
            let mine: Vec<_> = (0..4)
                .map(|epoch| clips.batches(batch, &[0, epoch]))
                .collect();
            assert_eq!(serde_json::to_value(mine).unwrap(), c["batches"], "{name}");
            assert_eq!(
                clips.epoch_steps(batch, piece) as u64,
                c["epoch_steps"].as_u64().unwrap()
            );
            for (frames, theirs) in (1..).zip(c["pieces"].as_array().unwrap()) {
                let mine = Batch {
                    frames,
                    ..Default::default()
                }
                .pieces(piece);
                let mine: Vec<Value> = mine
                    .into_iter()
                    .map(|(r, first)| r.map(Value::from).chain([first.into()]).collect())
                    .collect();
                assert_eq!(&Value::from(mine), theirs, "{frames} frames");
            }
        }
        for i in c["items"].as_array().unwrap() {
            whole(
                &clips,
                &format!("examples-more/{name}_{i}"),
                c["epoch"].as_u64().unwrap(),
                i.as_u64().unwrap() as usize,
            );
        }
    }
}

/// Bad files stop the loader with an error that names them, never a panic or a wrong batch.
#[test]
#[ignore = "needs V12_EXAMPLES"]
fn bad_files_are_named() {
    let from = base().join("ready/led/led_seq_000160");
    let to = std::env::temp_dir().join(format!("v12-data-{}", std::process::id()));
    let fresh = || {
        let _ = std::fs::remove_dir_all(&to);
        for (folder, ending) in [("record", "json"), ("images", "jpg"), ("depth", "png")] {
            std::fs::create_dir_all(to.join(folder)).unwrap();
            for i in 160..164 {
                let name = format!("{folder}/{i:06}.{ending}");
                std::fs::copy(from.join(&name), to.join(&name)).unwrap();
            }
        }
    };
    let run = |length: usize| -> Result<usize, String> {
        let opts = Options {
            length,
            ..Default::default()
        };
        let clips = Arc::new(
            Clips::new(&find_records(std::slice::from_ref(&to)).unwrap(), opts)
                .map_err(|e| e.to_string())?,
        );
        let order = clips.batches(1, &[0]);
        Loader::new(clips, 0, order, 2, 1)
            .unwrap()
            .map(|b| b.map(|b| b.frames).map_err(|e| e.to_string()))
            .sum()
    };
    let fails = |length: usize, words: &[&str]| {
        let e = run(length).unwrap_err();
        println!("{e}");
        assert!(words.iter().all(|w| e.contains(w)), "{e}");
    };
    fresh();
    assert_eq!(run(4), Ok(4));
    fails(5, &["4 frames, clips need 5"]);
    let cut = |name: &str, keep: &dyn Fn(&mut Vec<u8>)| {
        let mut b = std::fs::read(to.join(name)).unwrap();
        keep(&mut b);
        std::fs::write(to.join(name), b).unwrap();
    };
    cut("images/000161.jpg", &|b| b.truncate(b.len() / 2));
    fails(4, &["000161.jpg", "damaged"]);
    cut("images/000161.jpg", &|b| b.extend([0xff, 0xd9])); // the ends look right, the middle is missing
    fails(4, &["000161.jpg"]);
    fresh();
    cut("depth/000161.png", &|b| b.truncate(b.len() / 2));
    fails(4, &["000161.png"]);
    std::fs::remove_file(to.join("depth/000161.png")).unwrap();
    fails(4, &["000161", "no depth"]);
    fresh();
    std::fs::remove_file(to.join("record/000161.json")).unwrap();
    fails(1, &["pictures and records differ"]);
    std::fs::remove_file(to.join("images/000161.jpg")).unwrap();
    fails(3, &["missing or doubled"]);
    fresh();
    cut("record/000161.json", &|b| b.truncate(b.len() / 2));
    fails(4, &["000161.json"]);
    std::fs::remove_dir_all(&to).unwrap();
}
