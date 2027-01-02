//! Lists clips and makes batches of them.

use crate::geometry::{self as g, Mat3, Motion, Pose, Vec3};
use crate::random::Numpy;
use crate::realdepth::{self, Camera};
use crate::{files, Error, SIZE};
use rayon::prelude::*;
use serde::Deserialize;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::path::{Path, PathBuf};

const HELD_OUT: [&str; 2] = ["diamond", "hero_ring"];
const DEPTH_SIZE: (usize, usize) = (SIZE.0 / 2, SIZE.1 / 2);
pub(crate) const PIXELS: usize = SIZE.0 * SIZE.1;
pub(crate) const DEPTH_PIXELS: usize = DEPTH_SIZE.0 * DEPTH_SIZE.1;

#[derive(Deserialize)]
struct Record {
    schema: u32,
    camera: CameraRecord,
    robots: Vec<RobotRecord>,
    sequence: Option<serde_json::Value>,
    #[serde(default)]
    frame: i64,
    #[serde(default)]
    time_s: f64,
}

#[derive(Deserialize)]
#[allow(non_snake_case)]
struct CameraRecord {
    K: Lens,
    T_world_cam: Pose,
}

#[derive(Deserialize, Clone, Copy)]
struct Lens {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
}

#[derive(Deserialize)]
#[allow(non_snake_case)]
struct RobotRecord {
    id: i64,
    class_id: i64,
    design: Option<String>,
    lit: bool,
    panel_type: String,
    T_world_robot: Pose,
    velocity_world: Vec3,
    acceleration_world: Option<Vec3>,
    spin: f64,
    visible_share: Option<f64>,
    panels: [PanelRecord; 4],
}

#[derive(Deserialize)]
struct PanelRecord {
    corners_robot: [Vec3; 4],
}

/// One picture of a clip: all its record says that training needs.
struct Picture {
    frame: i64,
    path: PathBuf,
    lens: Lens,
    rot: Mat3,
    pos: Vec3,
    time: f64,
    robots: Vec<Robot>,
}

struct Robot {
    state: [f64; 14],
    id: i64,
    class: i64,
    led: bool,
    lit: bool,
    new: bool,
    share: f64,
}

impl Picture {
    fn read(path: &Path) -> Result<(Option<String>, Self), Error> {
        let fail =
            |e: &dyn std::fmt::Display| -> Error { format!("{}: {e}", path.display()).into() };
        let r: Record = serde_json::from_slice(&std::fs::read(path).map_err(|e| fail(&e))?)
            .map_err(|e| fail(&e))?;
        if r.schema != 1 {
            return Err(fail(&format!("schema {}, need 1", r.schema)));
        }
        let robots = r.robots.iter().map(|r| {
            let motion = Motion {
                velocity: r.velocity_world,
                acceleration: r.acceleration_world.unwrap_or_default(),
                spin: r.spin,
            };
            Robot {
                state: g::robot_state(
                    &r.T_world_robot,
                    &std::array::from_fn(|i| r.panels[i].corners_robot),
                    &motion,
                ),
                id: r.id,
                class: r.class_id,
                led: r.panel_type == "led",
                lit: r.lit,
                new: r.design.as_deref().is_some_and(|d| HELD_OUT.contains(&d)),
                share: r.visible_share.unwrap_or(0.0),
            }
        });
        let (rot, pos) = g::split(&r.camera.T_world_cam);
        let me = Self {
            frame: r.frame,
            path: path.into(),
            lens: r.camera.K,
            rot,
            pos,
            time: r.time_s,
            robots: robots.collect(),
        };
        Ok((r.sequence.map(|s| s.to_string()), me))
    }

    fn file(&self, folder: &str, ending: &str) -> PathBuf {
        beside(&self.path, folder, ending)
    }
}

/// `x/record/000.json` to `x/folder/000.ending`.
fn beside(record: &Path, folder: &str, ending: &str) -> PathBuf {
    let base = record
        .parent()
        .and_then(Path::parent)
        .unwrap_or(Path::new(""));
    base.join(folder).join(format!(
        "{}.{ending}",
        record.file_stem().unwrap().to_string_lossy()
    ))
}

/// Every `record/*.json` below these folders, sorted.
pub fn find_records(dirs: &[PathBuf]) -> Result<Vec<PathBuf>, Error> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for e in std::fs::read_dir(dir)? {
            let (path, kind) = {
                let e = e?;
                (e.path(), e.file_type()?)
            };
            if path.file_name().unwrap() == "record" && path.is_dir() {
                for f in std::fs::read_dir(&path)? {
                    let f = f?.path();
                    if f.extension().is_some_and(|x| x == "json") {
                        out.push(f);
                    }
                }
            }
            if kind.is_dir() {
                walk(&path, out)?;
            }
        }
        Ok(())
    }
    let mut out = vec![];
    for d in dirs {
        walk(d, &mut out).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    out.sort();
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Depth {
    /// All zero, and depth files aren't read.
    Without,
    /// As rendered.
    Clean,
    /// With the camera's faults.
    Real,
}

/// How the robot's position comes, in clips with `noise`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Position {
    /// Share of clips in which it only changes every 0.26 s.
    pub held: f64,
    /// Carried on between changes at the speed between the last two.
    pub fill: bool,
}

#[derive(Debug, Clone)]
pub struct Options {
    /// Pictures in a clip; 1 takes every picture on its own.
    pub length: usize,
    /// Sequences with fewer than `length` pictures are cut into clips of this many; 0 stops with an error instead.
    pub short: usize,
    /// Wrong camera poses, as the robot's are.
    pub noise: bool,
    pub position: Position,
    /// Share of pictures left out of each clip, never the first.
    pub drop: f64,
    pub seed: u64,
    /// Draw a brightness, gamma and tint for each clip.
    pub colour: bool,
    pub depth: Depth,
    /// Share of clips without any depth; also allows more missing patches.
    pub hide: Option<f64>,
}

impl Default for Options {
    /// As `Clips(records)` in Python.
    fn default() -> Self {
        Self {
            length: 1,
            short: 0,
            noise: true,
            position: Position {
                held: 0.5,
                fill: true,
            },
            drop: 0.0,
            seed: 0,
            colour: true,
            depth: Depth::Real,
            hide: None,
        }
    }
}

/// Every picture is used, or [`Clips::new`] fails. Only single pictures are left out, when clips are longer than 1.
/// A clip's last pictures may be used twice, so that none are lost.
pub struct Clips {
    shots: Vec<Picture>,
    clips: Vec<Range<usize>>,
    opts: Options,
    /// Different pictures in the clips.
    pub pictures: usize,
    /// Single pictures not used.
    pub left_out: usize,
}

/// True robots of one picture; each list has one entry per robot.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Truth {
    pub state: Vec<[f32; 14]>,
    pub inv: Vec<[f32; 17]>,
    pub uv: Vec<[f32; 2]>,
    /// m along the camera's axis
    pub depth: Vec<f32>,
    pub led: Vec<f32>,
    pub lit: Vec<f32>,
    pub new: Vec<f32>,
    pub share: Vec<f32>,
    pub id: Vec<i64>,
    pub cls: Vec<i64>,
}

/// `frames` x `clips` pictures, frame by frame, then clip by clip: picture `t * clips + b`.
#[derive(Debug, Clone, Default)]
pub struct Batch {
    pub frames: usize,
    pub clips: usize,
    /// (n, 3, 544, 960)
    pub image: Vec<u8>,
    /// Gain, gamma, tint of red, green, blue; all 0 for none.
    pub colour: Vec<[f32; 5]>,
    /// (n, 1, 272, 480) m, 0 is a hole
    pub depth: Vec<f32>,
    /// fx fy cx cy, px
    pub cam: Vec<[f32; 4]>,
    /// Camera to level axes, row by row.
    pub rot: Vec<[[f32; 3]; 3]>,
    pub ego: Vec<[f32; 5]>,
    /// s since the picture before, 0 for the first
    pub dt: Vec<f32>,
    pub truth: Vec<Truth>,
    pub path: Vec<PathBuf>,
}

impl Batch {
    /// Near-equal runs of at most `length` frames, each a training step, and whether it starts the clips. 0 leaves them whole.
    pub fn pieces(&self, length: usize) -> Vec<(Range<usize>, bool)> {
        let n = self.frames.div_ceil(if length == 0 {
            self.frames.max(1)
        } else {
            length
        });
        let edge = |k: usize| (k * self.frames).div_ceil(n);
        (0..n).map(|k| (edge(k)..edge(k + 1), k == 0)).collect()
    }
}

/// Everything about one picture of a batch but its pixels.
struct Plan<'a> {
    shot: &'a Picture,
    far: &'a Picture,
    /// The place in the clip of the picture that depth comes from.
    far_at: u64,
    camera: Option<&'a Camera>,
    levels: &'a [[f32; 256]; 3],
}

/// What a clip needs for all its pictures.
struct Look {
    rows: Vec<usize>,
    late: Vec<usize>,
    colour: [f64; 5],
    camera: Option<Camera>,
    levels: [[f32; 256]; 3],
    rot: Vec<[[f32; 3]; 3]>,
    ego: Vec<[f32; 5]>,
    dt: Vec<f32>,
}

/// Errors of the camera pose the robot would report; see `PoseNoise` in data.py.
struct PoseNoise {
    bias: [f64; 2],
    lag: f64,
    hold: f64,
    phase: f64,
    fill: bool,
}

impl PoseNoise {
    fn draw(r: &mut Numpy, position: Position) -> Self {
        const HOLD: f64 = 0.26;
        Self {
            bias: [r.normal(0.0, 0.006), r.normal(0.0, 0.006)],
            lag: r.normal(0.0, 0.004),
            hold: if r.random() < position.held {
                HOLD
            } else {
                0.0
            },
            phase: r.uniform(0.0, HOLD),
            fill: position.fill,
        }
    }

    /// `rate`: rad/s about the world axes, `speed`: m/s, `time`: s, `path`: the true position at any time.
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        r: &mut Numpy,
        pos: &Vec3,
        rot: &Mat3,
        rate: &Vec3,
        speed: &Vec3,
        time: f64,
        path: impl Fn(f64) -> Vec3,
    ) -> (Vec3, Mat3) {
        let late = self.lag + r.normal(0.0, 0.0015);
        let bias = [self.bias[0], self.bias[1], 0.0];
        let wrong: Vec3 =
            std::array::from_fn(|i| bias[i] + r.normal(0.0, 0.00005) - rate[i] * late);
        let mut pos = *pos;
        if self.hold > 0.0 {
            // The position came at the last update, and is carried on at the speed between the last two.
            let age = (time + self.phase).rem_euclid(self.hold);
            let (last, before) = (path(time - age), path(time - age - self.hold));
            pos = std::array::from_fn(|i| {
                last[i] + (last[i] - before[i]) * if self.fill { age / self.hold } else { 0.0 }
            });
        }
        for _ in 0..3 {
            r.normal(0.0, 0.0); // Python's shift of the position, which is 0 in training
        }
        (
            std::array::from_fn(|i| pos[i] - speed[i] * late),
            g::mul(&g::rotation(&wrong), rot),
        )
    }
}

impl Clips {
    pub fn new(records: &[PathBuf], opts: Options) -> Result<Self, Error> {
        if opts.length == 0 {
            return Err("clips need a length of at least 1".into());
        }
        check_files(records, opts.depth != Depth::Without)?;
        let read: Vec<_> = records
            .par_iter()
            .map(|p| Picture::read(p))
            .collect::<Result<_, _>>()?;
        // In the order their first pictures come in, as in Python.
        let (mut groups, mut places): (Vec<(bool, Vec<Picture>)>, HashMap<_, usize>) =
            (vec![], HashMap::new());
        for (sequence, shot) in read {
            let single = sequence.is_none();
            let key = (
                if single {
                    shot.path.clone()
                } else {
                    shot.path.parent().unwrap().into()
                },
                sequence,
            );
            let place = *places.entry(key).or_insert_with(|| {
                groups.push((single, vec![]));
                groups.len() - 1
            });
            groups[place].1.push(shot);
        }
        let mut me = Self {
            shots: vec![],
            clips: vec![],
            opts,
            pictures: 0,
            left_out: 0,
        };
        let length = me.opts.length;
        for (single, mut rows) in groups {
            rows.sort_by_key(|r| r.frame);
            let name = rows[0].path.display().to_string();
            if length > 1 && single {
                me.left_out += 1;
                continue;
            }
            let take = if me.opts.short > 0 && rows.len() < length {
                me.opts.short
            } else {
                length
            };
            if rows.len() < take {
                return Err(format!(
                    "the clip of {name}: {} frames, clips need {take}",
                    rows.len()
                )
                .into());
            }
            if rows.windows(2).any(|w| w[1].frame != w[0].frame + 1) {
                return Err(format!("the clip of {name}: frames missing or doubled").into());
            }
            let (first, n) = (me.shots.len(), rows.len());
            me.clips.extend(
                (0..=n - take)
                    .step_by(take)
                    .map(|s| first + s..first + s + take),
            );
            if n % take != 0 {
                me.clips.push(first + n - take..first + n);
            }
            me.shots.extend(rows);
        }
        me.pictures = me.shots.len();
        Ok(me)
    }

    pub fn len(&self) -> usize {
        self.clips.len()
    }

    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    /// The records of a clip, before any are dropped.
    pub fn paths(&self, clip: usize) -> Vec<&Path> {
        self.shots[self.clips[clip].clone()]
            .iter()
            .map(|s| s.path.as_path())
            .collect()
    }

    /// The clips of each batch of one epoch, in random order. A batch is cut to its shortest clip, so each holds clips of one length.
    /// What doesn't fill a last batch of its length is left out, unless it is all there is. Training seeds this with `&[seed, epoch]`.
    pub fn batches(&self, batch: usize, seed: &[u64]) -> Vec<Vec<usize>> {
        let (mut rng, mut same) = (Numpy::new(seed), Vec::<(usize, Vec<usize>)>::new());
        for (i, c) in self.clips.iter().enumerate() {
            match same.iter_mut().find(|(n, _)| *n == c.len()) {
                Some((_, group)) => group.push(i),
                None => same.push((c.len(), vec![i])),
            }
        }
        let mut out = vec![];
        for (_, mut group) in same {
            rng.shuffle(&mut group);
            let whole = group.len() >= batch;
            out.extend(
                group
                    .chunks(batch)
                    .filter(|c| !whole || c.len() == batch)
                    .map(<[usize]>::to_vec),
            );
        }
        rng.shuffle(&mut out);
        out
    }

    /// Training steps that see every clip about once, before pictures are dropped: how Python counts epochs when it resumes.
    pub fn epoch_steps(&self, batch: usize, piece: usize) -> usize {
        let piece = if piece == 0 { self.opts.length } else { piece };
        self.batches(batch, &[0])
            .iter()
            .map(|b| self.clips[b[0]].len().div_ceil(piece))
            .sum::<usize>()
            .max(1)
    }

    /// These clips together, cut to the shortest. Works on all threads of the rayon pool it is called in.
    pub fn batch(&self, epoch: u64, clips: &[usize]) -> Result<Batch, Error> {
        let looks: Vec<Look> = clips.iter().map(|&c| self.look(epoch, c)).collect();
        let (frames, b) = (
            looks.iter().map(|l| l.rows.len()).min().unwrap_or(0),
            clips.len(),
        );
        let n = frames * b;
        let mut out = Batch {
            frames,
            clips: b,
            image: vec![0; n * 3 * PIXELS],
            depth: vec![0.0; n * DEPTH_PIXELS],
            ..Default::default()
        };
        let mut plans = Vec::with_capacity(n);
        for t in 0..frames {
            for l in &looks {
                let shot = &self.shots[l.rows[t]];
                out.colour.push(l.colour.map(|v| v as f32));
                out.rot.push(l.rot[t]);
                out.ego.push(l.ego[t]);
                out.dt.push(l.dt[t]);
                out.truth.push(truth(shot));
                out.path.push(shot.path.clone());
                plans.push(Plan {
                    shot,
                    far: &self.shots[l.rows[l.late[t]]],
                    far_at: l.late[t] as u64,
                    camera: l.camera.as_ref(),
                    levels: &l.levels,
                });
            }
        }
        out.cam = out
            .image
            .par_chunks_exact_mut(3 * PIXELS)
            .zip(out.depth.par_chunks_exact_mut(DEPTH_PIXELS))
            .zip(plans)
            .with_max_len(1)
            .map(|((image, depth), plan)| self.fill(&plan, image, depth))
            .collect::<Result<_, Error>>()?;
        Ok(out)
    }

    /// All random choices of a clip, and its poses. The order of the draws is Python's.
    fn look(&self, epoch: u64, clip: usize) -> Look {
        let (o, r) = (
            &self.opts,
            &mut Numpy::new(&[self.opts.seed, epoch, clip as u64]),
        );
        let range = self.clips[clip].clone();
        let first = range.start;
        let rows: Vec<usize> = range
            .filter(|&i| i == first || r.random() >= o.drop)
            .collect();
        let colour = if o.colour {
            [
                r.uniform(0.8, 1.2),
                r.uniform(0.9, 1.12),
                r.uniform(0.96, 1.04),
                r.uniform(0.96, 1.04),
                r.uniform(0.96, 1.04),
            ]
        } else {
            [0.0; 5]
        };
        let noise = o.noise.then(|| PoseNoise::draw(r, o.position));
        let camera = (o.depth == Depth::Real)
            .then(|| Camera::draw(&mut Numpy::new(&[o.seed, epoch, clip as u64, 1]), o.hide));
        let levels = realdepth::levels(&colour);
        let mut out = Look {
            late: vec![],
            colour,
            camera,
            levels,
            rot: vec![],
            ego: vec![],
            dt: vec![],
            rows,
        };
        let mut before: Option<(Vec3, f64, f64)> = None;
        for j in 0..out.rows.len() {
            let late = j > 0 && out.camera.as_ref().is_some_and(|c| r.random() < c.late);
            out.late.push(if late { j - 1 } else { j });
            let shot = |j: usize| &self.shots[out.rows[j]];
            let now = shot(j);
            let (mut pos, mut rot) = (now.pos, now.rot);
            if let Some(noise) = &noise {
                let (a, b) = (
                    shot(j.saturating_sub(1)),
                    shot((j + 1).min(out.rows.len() - 1)),
                );
                let span = (b.time - a.time).max(1e-3);
                let rate = g::axis_angle(&g::mul(&b.rot, &g::transposed(&a.rot))).map(|v| v / span);
                let speed = g::sub(&b.pos, &a.pos).map(|v| v / span);
                (pos, rot) = noise.apply(r, &pos, &rot, &rate, &speed, now.time, |when| {
                    self.position(&out.rows, when)
                });
            }
            let (level, heading) = g::level(&rot);
            let (ego, dt) = match &before {
                Some((p, h, t)) => (g::ego_motion((p, *h), (&pos, heading)), now.time - t),
                None => ([1.0, 0.0, 0.0, 0.0, 0.0], 0.0),
            };
            before = Some((pos, heading, now.time));
            out.rot.push(level.map(|r| r.map(|v| v as f32)));
            out.ego.push(ego.map(|v| v as f32));
            out.dt.push(dt as f32);
        }
        out
    }

    /// The true position at any time: straight between pictures, and at the first ones' speed before the clip.
    fn position(&self, rows: &[usize], when: f64) -> Vec3 {
        let shot = |j: usize| &self.shots[rows[j]];
        let (first, last) = (shot(0), shot(rows.len() - 1));
        if when >= last.time || rows.len() == 1 {
            return last.pos;
        }
        let j = (1..rows.len() - 1)
            .find(|&j| shot(j).time > when)
            .unwrap_or(rows.len() - 1);
        let (a, b) = (shot(j - 1), shot(j));
        let span = if when < first.time {
            (b.time - a.time).max(1e-3)
        } else {
            b.time - a.time
        };
        std::array::from_fn(|i| a.pos[i] + (b.pos[i] - a.pos[i]) / span * (when - a.time))
    }

    /// The pixels of one picture, and its lens in the network's picture.
    fn fill(&self, p: &Plan, image: &mut [u8], depth: &mut [f32]) -> Result<[f32; 4], Error> {
        thread_local!(static JPEG: RefCell<(files::Jpeg, Vec<u8>)> = RefCell::new((files::Jpeg::new(), vec![])));
        JPEG.with_borrow_mut(|(jpeg, rgb)| {
            let file = p.shot.file("images", "jpg");
            let (h, w) = jpeg.read(&file, rgb)?;
            if h > SIZE.0 || w > SIZE.1 || (h != SIZE.0 && w != SIZE.1) || w % 2 + h % 2 > 0 {
                return Err(format!(
                    "{}: {w}x{h}; only pictures that fit {}x{} without scaling are supported",
                    file.display(),
                    SIZE.1,
                    SIZE.0
                )
                .into());
            }
            let (top, left) = ((SIZE.0 - h) / 2, (SIZE.1 - w) / 2);
            let (red, rest) = image.split_at_mut(PIXELS);
            let (green, blue) = rest.split_at_mut(PIXELS);
            for (y, row) in rgb.chunks_exact(3 * w).enumerate() {
                let at = (top + y) * SIZE.1 + left;
                let out = red[at..at + w]
                    .iter_mut()
                    .zip(&mut green[at..at + w])
                    .zip(&mut blue[at..at + w]);
                for (((r, g), b), p) in out.zip(row.chunks_exact(3)) {
                    (*r, *g, *b) = (p[0], p[1], p[2]);
                }
            }
            let k = p.shot.lens;
            let cam = [k.fx, k.fy, k.cx + left as f64, k.cy + top as f64].map(|v| v as f32);
            if self.opts.depth != Depth::Without {
                if top % 2 + left % 2 > 0 {
                    return Err(format!(
                        "{}: {w}x{h} leaves a border that depth can't match",
                        file.display()
                    )
                    .into());
                }
                let (h, w, top, left) = (h / 2, w / 2, top / 2, left / 2);
                let mut z: Vec<f32> = files::depth(&p.far.file("depth", "png"), h, w)?
                    .into_iter()
                    .map(|mm| mm as f32 / 1000.0)
                    .collect();
                if let Some(c) = p.camera {
                    let light = if c.needs_light() {
                        realdepth::light(rgb, w, p.levels)
                    } else {
                        vec![]
                    };
                    realdepth::degrade(
                        &mut z,
                        w,
                        &light,
                        cam[0] as f64 / 2.0,
                        cam[2] as f64 / 2.0 - left as f64,
                        c,
                        p.far_at,
                    );
                }
                for (y, row) in z.chunks_exact(w).enumerate() {
                    let at = (top + y) * DEPTH_SIZE.1 + left;
                    depth[at..at + w].copy_from_slice(row);
                }
            }
            Ok(cam)
        })
    }
}

/// Relative to the true camera: only the inputs are noisy.
fn truth(shot: &Picture) -> Truth {
    let mut out = Truth::default();
    let (level, heading) = g::level(&shot.rot);
    for r in &shot.robots {
        let state = g::world_to_level(&r.state, &shot.pos, heading);
        let [x, y, z] = g::turn(&g::transposed(&level), &[state[0], state[1], state[2]]);
        if z <= 0.25 {
            continue;
        }
        out.state.push(state.map(|v| v as f32));
        out.inv.push(g::state_to_inv(&state).map(|v| v as f32));
        out.uv.push([(x / z) as f32, (y / z) as f32]);
        out.depth.push(z as f32);
        out.led.push(r.led as u8 as f32);
        out.lit.push(r.lit as u8 as f32);
        out.new.push(r.new as u8 as f32);
        out.share.push(r.share as f32);
        out.id.push(r.id);
        out.cls.push(r.class);
    }
    out
}

/// Every record has its picture and depth, and nothing is left over.
fn check_files(records: &[PathBuf], depth: bool) -> Result<(), Error> {
    let stems = |dir: PathBuf, ending: Option<&str>| -> Result<BTreeSet<_>, Error> {
        let mut out = BTreeSet::new();
        for f in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let f = f?.path();
            if ending.is_none_or(|x| f.extension().is_some_and(|y| y == x)) {
                out.insert(f.file_stem().unwrap().to_owned());
            }
        }
        Ok(out)
    };
    let mut folders = BTreeMap::new();
    for p in records {
        let record = p.parent().ok_or("a record needs a folder")?;
        folders
            .entry(record)
            .or_insert_with(|| record.parent().unwrap_or(Path::new("")));
    }
    for (record, base) in folders {
        let (a, b) = (
            stems(record.into(), Some("json"))?,
            stems(base.join("images"), None)?,
        );
        if a != b {
            let some: Vec<_> = a.symmetric_difference(&b).take(5).collect();
            return Err(
                format!("{}: pictures and records differ: {some:?}", base.display()).into(),
            );
        }
    }
    if depth {
        if let Some(p) = records.iter().find(|p| !beside(p, "depth", "png").exists()) {
            return Err(format!("{}: no depth", p.display()).into());
        }
    }
    records.par_iter().try_for_each(|p| {
        let image = beside(p, "images", "jpg");
        if files::whole_jpeg(&image)? {
            Ok(())
        } else {
            Err(format!("{}: damaged picture", image.display()).into())
        }
    })
}
