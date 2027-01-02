//! `render`: run Blender headless in parallel chunks, then sensor noise and the label check.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::config::{Config, Split};

pub struct Chunk {
    pub start: u32,
    pub end: u32,
}

/// Chunks aligned to whole scenes, skipping complete ones.
pub fn plan_chunks(count: u32, chunk: u32, views: u32, done: impl Fn(u32) -> bool) -> Vec<Chunk> {
    let size = chunk.max(views) / views.max(1) * views.max(1);
    (0..count)
        .step_by(size as usize)
        .map(|start| Chunk {
            start,
            end: (start + size).min(count),
        })
        .filter(|c| !(c.start..c.end).all(&done))
        .collect()
}

fn complete(out: &Path, i: u32) -> bool {
    let stem = format!("{i:06}");
    out.join("images").join(format!("{stem}.jpg")).is_file()
        && out.join("labels").join(format!("{stem}.txt")).is_file()
        && out.join("truth").join(format!("{stem}.json")).is_file()
}

pub fn render_split(cfg: &Config, manifest: &Path, script: &Path, split: &Split, out: &Path) -> Result<()> {
    let r = &cfg.render;
    let blender = cfg.path(&cfg.tools.blender)?;
    let logs = out.join("render_logs");
    std::fs::create_dir_all(&logs)?;
    let views = cfg
        .profiles
        .get(&split.profile)
        .and_then(|p| p.sequence)
        .unwrap_or(r.views_per_scene);
    let chunks = plan_chunks(split.count, r.chunk_size, views, |i| complete(out, i));
    eprintln!(
        "[armor-gen] {}: {} chunk(s) to render, {} worker(s)",
        split.name,
        chunks.len(),
        r.workers
    );
    let queue = Arc::new(Mutex::new(chunks.into_iter().collect::<std::collections::VecDeque<_>>()));
    let failures = Arc::new(Mutex::new(Vec::<String>::new()));
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..r.workers.max(1) {
            let queue = Arc::clone(&queue);
            let failures = Arc::clone(&failures);
            let (blender, logs) = (&blender, &logs);
            scope.spawn(move || loop {
                let Some(c) = queue.lock().unwrap().pop_front() else { break };
                let log = logs.join(format!("chunk_{:06}_{:06}.log", c.start, c.end));
                let t = Instant::now();
                let status = std::fs::File::create(&log).and_then(|f| {
                    let err = f.try_clone()?;
                    Command::new(blender)
                        .args(["-b", "-t", &r.threads_per_worker.to_string(), "--python-exit-code", "1", "-P"])
                        .arg(script)
                        .arg("--")
                        .arg("--manifest")
                        .arg(manifest)
                        .args([
                            "--split",
                            &split.name,
                            "--start-index",
                            &c.start.to_string(),
                            "--end-index",
                            &c.end.to_string(),
                        ])
                        .stdout(f)
                        .stderr(err)
                        .status()
                });
                match status {
                    Ok(s) if s.success() => {
                        let dt = t.elapsed().as_secs_f64();
                        eprintln!(
                            "[armor-gen] {} {}..{} in {:.0}s ({:.2}s/img)",
                            split.name,
                            c.start,
                            c.end,
                            dt,
                            dt / (c.end - c.start) as f64
                        );
                    }
                    other => failures
                        .lock()
                        .unwrap()
                        .push(format!("{}..{}: {other:?}, see {}", c.start, c.end, log.display())),
                }
            });
        }
    });
    let failures = failures.lock().unwrap();
    if !failures.is_empty() {
        bail!("{}: {} chunk(s) failed:\n{}", split.name, failures.len(), failures.join("\n"));
    }
    eprintln!("[armor-gen] {}: rendered in {:.0}s", split.name, t0.elapsed().as_secs_f64());
    Ok(())
}

/// Apply the RealSense sensor model once (marker file), via the configured Python.
pub fn apply_noise(cfg: &Config, noise_script: &Path, split: &Split, out: &Path) -> Result<()> {
    let marker = out.join(".noise_applied");
    if marker.exists() {
        return Ok(());
    }
    let profile = &cfg.profiles[&split.profile];
    let status = Command::new(cfg.path(&cfg.tools.python)?)
        .arg(noise_script)
        .arg(out)
        .args([
            "--seed",
            &split.seed.to_string(),
            "--workers",
            &cfg.render.workers.max(1).to_string(),
        ])
        .args(&cfg.render.noise_args)
        .args(&profile.noise_args)
        .status()
        .context("running the sensor-noise script")?;
    if !status.success() {
        bail!("sensor noise failed for {}", split.name);
    }
    std::fs::write(&marker, format!("seed={} args={:?}\n", split.seed, profile.noise_args))?;
    Ok(())
}

pub fn split_dir(out: &Path, split: &Split) -> PathBuf {
    out.join(&split.name)
}
