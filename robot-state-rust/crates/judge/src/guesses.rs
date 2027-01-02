//! A file of guesses beside the truth, one picture per line. `guesses.py`.
use crate::{rules::Guess, Seen};
use data::Truth;
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{BufWriter, Result, Write},
    path::Path,
};

/// One clip's file. Poses are the noisy ones the system was given, from the clip's first picture.
pub struct Guesses {
    file: BufWriter<File>,
    frame: usize,
    yaw: f64,
    pos: [f64; 3],
    time: f64,
}

fn round(x: f32, places: usize) -> f64 {
    format!("{:.places$}", x as f64).parse().unwrap()
}

fn rounded(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| round(x, 6)).collect()
}

impl Guesses {
    pub fn new(path: &Path) -> Result<Self> {
        Ok(Self {
            file: BufWriter::new(File::create(path)?),
            frame: 0,
            yaw: 0.0,
            pos: [0.0; 3],
            time: 0.0,
        })
    }

    pub fn add(&mut self, s: &Seen, truth: &Truth, guesses: &[Guess]) -> Result<()> {
        let [c, sn, x, y, z] = s.ego.map(|v| v as f64);
        self.yaw -= sn.atan2(c);
        let (sn, c) = self.yaw.sin_cos();
        for (p, d) in self.pos.iter_mut().zip([c * x - sn * y, sn * x + c * y, z]) {
            *p -= d;
        }
        self.time += s.dt as f64;
        let robots: Vec<Value> = (0..truth.state.len())
            .map(|i| json!({"id": truth.id[i], "share": round(truth.share[i], 4), "state": rounded(&truth.state[i])})).collect();
        let guesses: Vec<Value> = guesses
            .iter()
            .map(
                |g| json!({"state": rounded(&g.state), "conf": round(g.conf, 4), "track": g.track}),
            )
            .collect();
        let [x, y, z] = self.pos;
        let line = json!({"clip": 0, "frame": self.frame, "time": self.time, "pose": [x, y, z, self.yaw], "robots": robots, "guesses": guesses});
        self.frame += 1;
        writeln!(self.file, "{line}")
    }

    pub fn done(mut self) -> Result<()> {
        self.file.flush()
    }
}
