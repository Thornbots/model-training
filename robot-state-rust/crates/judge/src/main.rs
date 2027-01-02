//! Runs a v1.2 network over judging clips, several at once on the card, and writes what judge_run16.py, judge_run19.py and clutter.py write.
use data::{find_records, Batch, Clips, Options, Position};
use judge::{
    guesses::Guesses,
    line::DepthLine,
    rules::{report, Tracks},
    speed::SpeedGate,
    spin::SpinFilter,
    Keep, Rows, Seen, ROW, SLOTS,
};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};
use tch::{Device, Kind, Tensor};

type Error = Box<dyn std::error::Error + Send + Sync>;
const USE: &str = "judge --net WHOLE.pt --weights STEP.pt --out PREFIX --rules v16|v19|clutter --pose robot|filled --jobs FILE [--lanes 8] [--threads 6] [--device cuda|cpu]
FILE has a clip on each line: FOLDER LENGTH NUMBER [PICTURES]";
const PIXELS: usize = 3 * 544 * 960;
const DEPTH: usize = 272 * 480;

#[derive(Clone, Copy, PartialEq)]
enum Set {
    V16,
    V19,
    Clutter,
}

struct Job {
    dir: PathBuf,
    length: usize,
    number: usize,
    take: usize,
}

/// A clip on its way through the network.
struct Lane {
    batch: Arc<Batch>,
    at: usize,
    take: usize,
    blind: bool,
    steps: Steps,
}

struct Steps {
    set: Set,
    tracks: Tracks,
    old: (DepthLine, SpinFilter),
    new: (DepthLine, SpinFilter),
    speed: SpeedGate,
    files: Vec<Guesses>,
}

impl Steps {
    fn new(set: Set, name: impl Fn(&str) -> String, blind: bool) -> Result<Self, Error> {
        let kinds: &[&str] = match (set, blind) {
            (Set::V16, _) => &["now", "nowspin", "cand", "candspin"],
            (Set::V19, _) => &["now", "cand", "candfast"],
            (Set::Clutter, false) => &["depth"],
            (Set::Clutter, true) => &["nodepth"],
        };
        let files = kinds
            .iter()
            .map(|k| Ok(Guesses::new(Path::new(&name(k)))?))
            .collect::<Result<_, Error>>()?;
        let pair = |restart| (DepthLine::new(restart), SpinFilter::default());
        Ok(Self {
            set,
            tracks: Tracks::default(),
            old: pair(false),
            new: pair(true),
            speed: SpeedGate::default(),
            files,
        })
    }

    fn step(
        &mut self,
        rows: &Rows,
        keep: &Keep,
        s: &Seen,
        truth: &data::Truth,
    ) -> Result<(), Error> {
        let names = self.tracks.step(rows, keep);
        let mut put = |file: usize, rows: &Rows, there: Option<&[bool; SLOTS]>| {
            self.files[file].add(s, truth, &report(rows, &names, there))
        };
        if self.set != Set::Clutter {
            let (line, spin) = &mut self.old;
            let rows = line.step(rows, keep, s);
            let spun = spin.step(&rows, keep, s);
            if self.set == Set::V16 {
                put(0, &rows, None)?;
                put(1, &spun, None)?;
                put(2, &rows, Some(&line.there))?;
                put(3, &spun, Some(&line.there))?;
                return Ok(());
            }
            put(0, &spun, Some(&line.there))?;
        }
        let (line, spin) = &mut self.new;
        let rows = spin.step(&line.step(rows, keep, s), keep, s);
        let fast = self.speed.step(&rows, keep, s, line);
        if self.set == Set::V19 {
            put(1, &rows, Some(&line.there))?;
            put(2, &fast, Some(&line.there))?;
        } else {
            put(0, &fast, Some(&line.there))?;
        }
        Ok(())
    }
}

/// The traced network with these weights. Stops when a name or size doesn't fit, or a weight is left out.
fn network(net: &str, weights: &Path, device: Device) -> Result<net::Traced, Error> {
    let traced = net::Traced::load(net, device.is_cuda());
    let mut own: HashMap<String, Tensor> = traced.tensors().into_iter().collect();
    let _off = tch::no_grad_guard();
    for (name, t) in saves::load(weights)?.need("ema")?.tensors()? {
        let to = own.remove(&format!("m.{name}")).ok_or_else(|| {
            format!("{net} has no {name}: trace this kind of network with compile/whole.py")
        })?;
        if to.size() != t.size() {
            return Err(format!("{name} is {:?}, {net} needs {:?}", t.size(), to.size()).into());
        }
        to.detach().copy_(&t);
    }
    let fixed = |n: &str| ["unit", "spread", "bound", "rest"].contains(&n) || n.starts_with("grid");
    match own.keys().find(|n| !fixed(n.trim_start_matches("m."))) {
        Some(n) => Err(format!("{} has no {n}", weights.display()).into()),
        None => Ok(traced),
    }
}

fn empty(lanes: i64, device: Device) -> [Tensor; 4] {
    let at = (Kind::Float, device);
    let n = SLOTS as i64;
    let inv = Tensor::zeros([lanes, n, 17], at);
    let _ = inv.narrow(2, 0, 1).fill_(3.0);
    let _ = inv.narrow(2, 12, 1).fill_(0.27);
    let line = Tensor::cat(&[&inv, &Tensor::zeros([lanes, n, 1], at)], 2);
    [
        Tensor::zeros([lanes, n, 192], at),
        inv,
        Tensor::full([lanes, n, 1], -8.0, at),
        line,
    ]
}

fn jobs(path: &str) -> Result<Vec<Job>, Error> {
    let text = std::fs::read_to_string(path)?;
    let mut all = vec![];
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let w: Vec<&str> = line.split_whitespace().collect();
        let number = |i: usize| {
            w.get(i)
                .ok_or_else(|| format!("{line}: too short"))?
                .parse::<usize>()
                .map_err(|e| format!("{line}: {e}"))
        };
        let length = number(1)?;
        all.push(Job {
            dir: w[0].trim_end_matches('/').into(),
            length,
            number: number(2)?,
            take: if w.len() > 3 { number(3)? } else { length },
        });
    }
    all.sort_by_key(|j| std::cmp::Reverse(j.take)); // the longest first, so that no lane works on alone at the end
    Ok(all)
}

fn run() -> Result<(), Error> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let mut given: HashMap<&str, &str> = HashMap::new();
    for pair in words.chunks(2) {
        match pair {
            [k, v] if k.starts_with("--") => given.insert(&k[2..], v),
            _ => return Err(USE.into()),
        };
    }
    let mut take = |k: &str, rest: Option<&'static str>| {
        given
            .remove(k)
            .map(String::from)
            .or(rest.map(String::from))
            .ok_or_else(|| format!("--{k} is missing\n{USE}"))
    };
    let (net, weights, out, list) = (
        take("net", None)?,
        take("weights", None)?,
        take("out", None)?,
        take("jobs", None)?,
    );
    let set = match take("rules", None)?.as_str() {
        "v16" => Set::V16,
        "v19" => Set::V19,
        "clutter" => Set::Clutter,
        other => return Err(format!("no rules {other}\n{USE}").into()),
    };
    let position = match take("pose", None)?.as_str() {
        "robot" => Position {
            held: 1.0,
            fill: false,
        },
        "filled" => Position {
            held: 1.0,
            fill: true,
        },
        other => return Err(format!("no pose {other}\n{USE}").into()),
    };
    let (lanes, threads): (usize, usize) = (
        take("lanes", Some("8"))?.parse()?,
        take("threads", Some("6"))?.parse()?,
    );
    let device = if take("device", Some("cuda"))? == "cpu" {
        Device::Cpu
    } else {
        Device::Cuda(0)
    };
    if let Some(k) = given.keys().next() {
        return Err(format!("no option --{k}\n{USE}").into());
    }
    let jobs = jobs(&list)?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    if device.is_cuda() {
        net::use_card();
    } else {
        tch::set_num_threads(threads as i32);
    }
    let began = Instant::now();
    let net = network(&net, Path::new(&weights), device)?;
    let (send, next) = mpsc::sync_channel::<Result<Lane, Error>>(1);
    let reader = std::thread::spawn(move || {
        let read = |job: &Job| -> Result<Vec<Lane>, Error> {
            let clips = Clips::new(
                &find_records(std::slice::from_ref(&job.dir))?,
                Options {
                    length: job.length,
                    colour: false,
                    position,
                    ..Default::default()
                },
            )?;
            if job.number >= clips.len() {
                return Err(format!("{}: no clip {}", job.dir.display(), job.number).into());
            }
            let batch = Arc::new(clips.batch(0, &[job.number])?);
            let clip = job
                .dir
                .file_name()
                .ok_or("a clip needs a folder")?
                .to_string_lossy()
                .into_owned();
            let end = if set == Set::Clutter {
                String::new()
            } else {
                format!(".{}", job.number)
            };
            let blinds: &[bool] = if set == Set::Clutter {
                &[false, true]
            } else {
                &[false]
            };
            blinds
                .iter()
                .map(|&blind| {
                    let steps =
                        Steps::new(set, |kind| format!("{out}.{kind}-{clip}{end}.jsonl"), blind)?;
                    Ok(Lane {
                        take: job.take.min(batch.frames),
                        batch: batch.clone(),
                        at: 0,
                        blind,
                        steps,
                    })
                })
                .collect()
        };
        for job in &jobs {
            match read(job) {
                Ok(lanes) => {
                    if lanes.into_iter().any(|l| send.send(Ok(l)).is_err()) {
                        return;
                    }
                }
                Err(e) => {
                    let _ = send.send(Err(e));
                    return;
                }
            }
        }
    });
    let _off = tch::no_grad_guard();
    let n = lanes as i64;
    let (fresh, mut memory) = (empty(1, device), empty(n, device));
    let mut going: Vec<Option<Lane>> = (0..lanes).map(|_| None).collect();
    let (mut pictures, mut waited, mut on_card, mut after) =
        (0, Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let (mut image, mut depth) = (vec![0u8; lanes * PIXELS], vec![0f32; lanes * DEPTH]);
    loop {
        let t0 = Instant::now();
        for (i, lane) in going.iter_mut().enumerate() {
            if lane.is_none() {
                if let Ok(new) = next.recv() {
                    *lane = Some(new?);
                    for (m, f) in memory.iter().zip(&fresh) {
                        m.narrow(0, i as i64, 1).copy_(f);
                    }
                }
            }
        }
        if going.iter().all(Option::is_none) {
            break;
        }
        waited += t0.elapsed();
        let t1 = Instant::now();
        // Idle lanes get a plain picture: the card prepares itself anew for every number of pictures.
        let (mut cam, mut rot, mut ego, mut dt) = (
            vec![[700f32, 700.0, 480.0, 272.0]; lanes],
            vec![[[0f32, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]; lanes],
            vec![[1f32, 0.0, 0.0, 0.0, 0.0]; lanes],
            vec![0f32; lanes],
        );
        for (i, lane) in going.iter().enumerate() {
            let Some(Lane {
                batch, at, blind, ..
            }) = lane
            else {
                continue;
            };
            image[i * PIXELS..][..PIXELS].copy_from_slice(&batch.image[at * PIXELS..][..PIXELS]);
            let to = &mut depth[i * DEPTH..][..DEPTH];
            if *blind {
                to.fill(0.0)
            } else {
                to.copy_from_slice(&batch.depth[at * DEPTH..][..DEPTH])
            }
            (cam[i], rot[i], ego[i], dt[i]) = (
                batch.cam[*at],
                batch.rot[*at],
                batch.ego[*at],
                batch.dt[*at],
            );
        }
        let up = |v: &[f32], size: &[i64]| Tensor::from_slice(v).view(size).to_device(device);
        let picture = net::channels_last(
            &(Tensor::from_slice(&image)
                .view([n, 3, 544, 960])
                .to_device(device)
                .to_kind(Kind::Float)
                / 255.0),
        );
        let mut inputs = vec![
            picture,
            up(&depth, &[n, 1, 272, 480]),
            up(cam.as_flattened(), &[n, 4]),
            up(rot.as_flattened().as_flattened(), &[n, 3, 3]),
            up(ego.as_flattened(), &[n, 5]),
            up(&dt, &[n, 1]),
        ];
        inputs.extend(memory.iter().map(Tensor::shallow_clone));
        let mut got = net.run(&inputs, false).into_iter();
        let (Some(rows), Some(keep)) = (got.next(), got.next()) else {
            return Err("the network gave too little".into());
        };
        memory = got
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| "the network's memory needs 4 parts")?;
        let rows = Vec::<f32>::try_from(rows.to_device(Device::Cpu).contiguous().view(-1))?;
        let keep = Vec::<i64>::try_from(keep.to_device(Device::Cpu).contiguous().view(-1))?;
        on_card += t1.elapsed();
        let t2 = Instant::now();
        pictures += going
            .par_iter_mut()
            .enumerate()
            .map(|(i, slot)| -> Result<usize, Error> {
                let Some(lane) = slot else { return Ok(0) };
                let (b, at) = (&lane.batch, lane.at);
                let mine: Rows = std::array::from_fn(|r| {
                    std::array::from_fn(|c| rows[(i * SLOTS + r) * ROW + c])
                });
                if mine.as_flattened().iter().any(|v| !v.is_finite()) {
                    return Err(format!(
                        "{}: the network gave a value that is no number",
                        b.path[at].display()
                    )
                    .into());
                }
                let keep: Keep = std::array::from_fn(|r| keep[i * SLOTS + r] as usize);
                let seen = Seen {
                    depth: &depth[i * DEPTH..][..DEPTH],
                    cam: b.cam[at],
                    rot: b.rot[at],
                    ego: b.ego[at],
                    dt: b.dt[at],
                };
                lane.steps.step(&mine, &keep, &seen, &b.truth[at])?;
                lane.at += 1;
                if lane.at == lane.take {
                    for file in slot.take().unwrap().steps.files {
                        file.done()?;
                    }
                }
                Ok(1)
            })
            .try_reduce(|| 0, |a, b| Ok(a + b))?;
        after += t2.elapsed();
    }
    reader.join().map_err(|_| "reading the clips failed")?;
    let s = began.elapsed().as_secs_f64();
    println!("{pictures} pictures in {s:.1} s; waited for clips {:.1}, network {:.1}, steps and files {:.1}", waited.as_secs_f64(), on_card.as_secs_f64(), after.as_secs_f64());
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
