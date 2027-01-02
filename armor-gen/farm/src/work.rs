//! Claims chunks, renders them, and leaves noise, checks and copies to other threads, so that Blender never waits for them.
use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

#[derive(clap::Args)]
pub struct Args {
    /// Holds old/ and led/ (each with gen/, build/, chunks/ and logs/), out/, done.txt and unfinished.txt.
    #[arg(long)]
    root: PathBuf,
    /// Lines "old|led SPLIT START END", taken from the top.
    #[arg(long)]
    order: PathBuf,
    /// Name in done.txt.
    #[arg(long)]
    name: String,
    /// The one folder of claims, as [HOST:]PATH. A claim is never given back: what is unfinished here is done here later.
    #[arg(long)]
    claims: String,
    /// Where chunks end up, as HOST:PATH with incoming/, ready/ and held/. Without it they stay in out/ for someone to fetch.
    #[arg(long)]
    send: Option<String>,
    /// KB/s for copies; 0 is no limit.
    #[arg(long, default_value_t = 0)]
    send_limit: u32,
    /// Blenders at once.
    #[arg(long, default_value_t = 1)]
    blenders: usize,
    /// Blenders after the first wait while a process matches this.
    #[arg(long)]
    yield_to: Option<String>,
    /// Folder with lib-old.npz and lib-led.npz.
    #[arg(long)]
    libs: PathBuf,
    #[arg(long)]
    blender: PathBuf,
    /// Python with OpenCV, for the sensor noise.
    #[arg(long)]
    python: PathBuf,
    #[arg(long)]
    sim: PathBuf,
    #[arg(long)]
    hdri: PathBuf,
    #[arg(long)]
    device: String,
    #[arg(long, default_value_t = 3)]
    threads: u32,
    #[arg(long, default_value_t = 4)]
    noise_workers: u32,
    #[arg(long, default_value_t = 28)]
    min_free_gb: u64,
    /// No new chunk starts with less memory available (Linux only).
    #[arg(long, default_value_t = 0)]
    min_memory_gb: u64,
    /// No new chunk starts while finished ones here take more than this.
    #[arg(long, default_value_t = 2500)]
    max_waiting_mb: u64,
    /// Put before Blender and the noise step, such as "nice -n 15".
    #[arg(long, default_value = "nice -n 15")]
    before: String,
}

#[derive(Clone, Debug, PartialEq)]
struct Chunk {
    kind: String,
    split: String,
    start: u32,
    end: u32,
}

impl Chunk {
    fn parse(line: &str) -> Option<Self> {
        let w: Vec<&str> = line.split_whitespace().collect();
        let [kind, split, start, end] = w[..] else { return None };
        Some(Self {
            kind: kind.into(),
            split: split.into(),
            start: start.parse().ok()?,
            end: end.parse().ok()?,
        })
    }

    fn name(&self) -> String {
        format!("{}_{:06}", self.split, self.start)
    }

    fn line(&self) -> String {
        format!("{} {} {} {}\n", self.kind, self.split, self.start, self.end)
    }
}

fn list(path: &Path) -> Vec<Chunk> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(Chunk::parse)
        .collect()
}

fn output(cmd: &mut Command) -> Result<String> {
    let o = cmd.stdin(Stdio::null()).output()?;
    ensure!(o.status.success(), "{cmd:?}: {}", String::from_utf8_lossy(&o.stderr).trim());
    Ok(String::from_utf8_lossy(&o.stdout).into_owned())
}

/// Claims the first free one of `names` in one round trip. mkdir is atomic, so two machines never get the same chunk.
fn claim(claims: &str, names: &[String]) -> Result<Option<String>> {
    let Some((host, dir)) = claims.split_once(':') else {
        ensure!(Path::new(claims).is_dir(), "no access to the claims");
        for n in names {
            // Not the mkdir program: the one in uutils gives two callers at once the same folder.
            match fs::create_dir(Path::new(claims).join(n)) {
                Ok(()) => return Ok(Some(n.clone())),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
                Err(e) => return Err(e.into()),
            }
        }
        return Ok(None);
    };
    let script = format!("cd {dir} || exit 1; while read -r n; do mkdir \"$n\" 2>/dev/null && echo \"$n\" && break; done; exit 0");
    let mut cmd = Command::new("ssh");
    cmd.args(["-o", "ConnectTimeout=20", host, &format!("bash -c '{script}'")]);
    let mut p = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    // The reader stops at the first free name, so the rest may hit a closed pipe.
    let _ = p.stdin.take().unwrap().write_all((names.join("\n") + "\n").as_bytes());
    let o = p.wait_with_output()?;
    ensure!(o.status.success(), "no access to the claims");
    Ok(Some(String::from_utf8_lossy(&o.stdout).trim().to_string()).filter(|s| !s.is_empty()))
}

struct Farm {
    a: Args,
    manifests: [(String, Value); 2],
    order: Vec<Chunk>,
    /// Claimed here and not yet in out/; also unfinished.txt.
    mine: Mutex<Vec<Chunk>>,
    /// From an earlier run, to be done first.
    left: Mutex<Vec<Chunk>>,
    taken: Mutex<HashSet<String>>,
    log: Mutex<()>,
    finished: AtomicBool,
}

impl Farm {
    fn say(&self, text: &str) {
        let _one = self.log.lock().unwrap();
        let now = output(Command::new("date").arg("+%H:%M:%S")).unwrap_or_default();
        let line = format!("{} {text}\n", now.trim());
        print!("{line}");
        let file = fs::OpenOptions::new().create(true).append(true).open(self.a.root.join("done.txt"));
        if let Err(e) = file.and_then(|mut f| f.write_all(line.as_bytes())) {
            eprintln!("done.txt: {e}");
        }
    }

    fn stop(&self) -> bool {
        self.a.root.join("STOP").exists()
    }

    fn keep(&self, change: impl FnOnce(&mut Vec<Chunk>)) -> Result<()> {
        let mut m = self.mine.lock().unwrap();
        change(&mut m);
        Ok(fs::write(
            self.a.root.join("unfinished.txt"),
            m.iter().map(Chunk::line).collect::<String>(),
        )?)
    }

    fn next(&self) -> Result<Option<Chunk>> {
        let mut left = self.left.lock().unwrap();
        if !left.is_empty() {
            return Ok(Some(left.remove(0)));
        }
        let mut taken = self.taken.lock().unwrap();
        let free: Vec<&Chunk> = self.order.iter().filter(|c| !taken.contains(&c.name())).collect();
        let names: Vec<String> = free.iter().map(|c| c.name()).collect();
        let Some(got) = claim(&self.a.claims, &names)? else {
            return Ok(None);
        };
        let at = names
            .iter()
            .position(|n| *n == got)
            .context("claimed something that is not on the list")?;
        let c = free[at].clone();
        taken.extend(names.into_iter().take(at + 1)); // those before it belong to others
        self.keep(|m| m.push(c.clone()))?;
        Ok(Some(c))
    }

    /// Whether Blender number `slot` may start a chunk now.
    fn room(&self, slot: usize) -> Result<bool> {
        let kb = |t: String, row: usize, col: usize| {
            t.lines()
                .nth(row)
                .and_then(|l| l.split_whitespace().nth(col)?.parse::<u64>().ok())
                .unwrap_or(0)
        };
        let free = kb(output(Command::new("df").arg("-k").arg(&self.a.root))?, 1, 3);
        let waiting = kb(output(Command::new("du").arg("-sk").arg(self.a.root.join("out")))?, 0, 0);
        let memory = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let memory = memory
            .lines()
            .find(|l| l.starts_with("MemAvailable"))
            .map_or(u64::MAX, |l| kb(l.into(), 0, 1));
        let busy = slot > 0
            && self.a.yield_to.as_ref().is_some_and(|p| {
                Command::new("pgrep")
                    .args(["-f", p])
                    .stdout(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success())
            });
        Ok(free >> 20 >= self.a.min_free_gb && waiting >> 10 <= self.a.max_waiting_mb && memory >> 20 >= self.a.min_memory_gb && !busy)
    }

    fn command(&self, program: &Path) -> Command {
        let mut w = self.a.before.split_whitespace();
        let Some(first) = w.next() else { return Command::new(program) };
        let mut c = Command::new(first);
        c.args(w).arg(program);
        c
    }

    fn render(&self, c: &Chunk) -> Result<PathBuf> {
        let dir = self.a.root.join(&c.kind);
        let tmp = dir.join("chunks").join(format!("{}.{}.tmp", c.name(), std::process::id()));
        fs::create_dir_all(&tmp)?;
        fs::create_dir_all(dir.join("logs"))?;
        let log = dir.join("logs").join(format!("render_{}.log", c.name()));
        let file = fs::File::create(&log)?;
        let mut cmd = self.command(&self.a.blender);
        if self.a.device == "HIP" && std::env::var_os("HSA_ENABLE_SDMA").is_none() {
            cmd.env("HSA_ENABLE_SDMA", "0"); // see render_chunk.py
        }
        cmd.args(["-b", "-t", &self.a.threads.to_string(), "--python-exit-code", "1", "-P"]);
        cmd.arg(dir.join("gen/blender/render_armor.py"))
            .arg("--")
            .arg("--manifest")
            .arg(dir.join("build/manifest.json"));
        cmd.args([
            "--split",
            &c.split,
            "--start-index",
            &c.start.to_string(),
            "--end-index",
            &c.end.to_string(),
            "--device",
            &self.a.device,
        ]);
        cmd.arg("--out")
            .arg(&tmp)
            .arg("--sim")
            .arg(&self.a.sim)
            .arg("--hdri")
            .arg(&self.a.hdri);
        let mut p = cmd
            .stdin(Stdio::null())
            .stdout(file.try_clone()?)
            .stderr(file)
            .process_group(0)
            .spawn()?;
        let start = Instant::now();
        let code = loop {
            if let Some(s) = p.try_wait()? {
                break s;
            }
            if start.elapsed() > Duration::from_secs(5400) {
                let _ = Command::new("kill").args(["-9", "--", &format!("-{}", p.id())]).status();
            }
            std::thread::sleep(Duration::from_millis(200));
        };
        let text = String::from_utf8_lossy(&fs::read(&log)?).into_owned();
        ensure!(code.success(), "Blender ended with {code}; see {}", log.display());
        ensure!(
            self.a.device == "CPU" || text.contains(&format!("backend={}", self.a.device)),
            "Cycles fell back to the processor"
        );
        Ok(tmp)
    }

    /// Noise, counts and checks; the chunk ends up in out/ready or out/held.
    fn finish(&self, c: &Chunk, tmp: &Path) -> Result<bool> {
        let dir = self.a.root.join(&c.kind);
        let manifest = &self.manifests.iter().find(|m| m.0 == c.kind).context("unknown kind")?.1;
        let split = manifest["splits"]
            .as_array()
            .and_then(|s| s.iter().find(|s| s["name"] == *c.split))
            .context("unknown split")?;
        let args = |v: &Value| {
            v["noise_args"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|x| x.as_str().map_or(x.to_string(), String::from))
        };
        let mut cmd = self.command(&self.a.python);
        cmd.arg(dir.join("gen/scripts/sensor_noise.py")).arg(tmp).args([
            "--seed",
            &split["seed"].to_string(),
            "--workers",
            &self.a.noise_workers.to_string(),
        ]);
        cmd.args(args(&manifest["render"]))
            .args(args(&manifest["profiles"][split["profile"].as_str().unwrap_or("")]));
        output(&mut cmd)?;
        for (sub, ext) in [
            ("images", "jpg"),
            ("labels", "txt"),
            ("truth", "json"),
            ("record", "json"),
            ("depth", "png"),
            ("mask", "png"),
        ] {
            let n = fs::read_dir(tmp.join(sub))?
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|x| x == ext))
                .count();
            ensure!(n as u32 == c.end - c.start, "{n} {sub}, expected {}", c.end - c.start);
        }
        let chunk = dir.join("chunks").join(c.name());
        fs::rename(tmp, &chunk)?;
        let (text, good) = crate::check(&self.a.libs.join(format!("lib-{}.npz", c.kind)), std::slice::from_ref(&chunk))?;
        fs::write(chunk.join("checks.txt"), text)?;
        let out = self.a.root.join("out").join(if good { "ready" } else { "held" }).join(&c.kind);
        fs::create_dir_all(&out)?;
        fs::rename(&chunk, out.join(c.name()))?;
        Ok(good)
    }

    fn blender(&self, slot: usize, done: mpsc::Sender<(Chunk, PathBuf, u64)>) {
        let mut fails = 0;
        while !self.stop() && fails < 3 {
            match self.room(slot) {
                Ok(true) => {}
                other => {
                    other.err().into_iter().for_each(|e| eprintln!("{e:#}"));
                    std::thread::sleep(Duration::from_secs(15));
                    continue;
                }
            }
            let c = match self.next() {
                Ok(Some(c)) => c,
                Ok(None) => break,
                Err(e) => {
                    eprintln!("{e:#}");
                    std::thread::sleep(Duration::from_secs(20));
                    continue;
                }
            };
            let start = Instant::now();
            match self.render(&c) {
                Ok(tmp) => {
                    fails = 0;
                    done.send((c, tmp, start.elapsed().as_secs())).unwrap();
                }
                Err(e) => {
                    fails += 1;
                    self.say(&format!("FAIL {} {}: {e:#}", c.name(), self.a.name));
                }
            }
        }
    }

    fn send(&self, to: &str, chunk: &Path, place: &str) -> Result<()> {
        let (host, dir) = to.split_once(':').context("--send needs HOST:PATH")?;
        let name = chunk.file_name().unwrap().to_string_lossy().into_owned();
        let to = format!("{host}:{dir}/incoming/");
        let sync = |how: &[&str]| {
            let mut c = Command::new("nice");
            c.args(["-n", "19", "rsync", "-a", "--timeout=60", "--rsync-path=ionice -c3 nice -n19 rsync"])
                .args(how)
                .arg(chunk)
                .arg(&to);
            output(&mut c)
        };
        sync(&[&format!("--bwlimit={}", self.a.send_limit)])?;
        let different = sync(&["-n", "-c", "--itemize-changes"])?;
        ensure!(different.is_empty(), "the copy differs");
        let move_it = format!("cd {dir} && mkdir -p {place} && [ ! -e {place}/{name} ] && mv incoming/{name} {place}/");
        output(Command::new("ssh").args(["-o", "ConnectTimeout=20", host, &format!("bash -c '{move_it}'")]))?;
        Ok(fs::remove_dir_all(chunk)?)
    }

    fn sender(&self) {
        let Some(to) = &self.a.send else { return };
        loop {
            let last = self.finished.load(Ordering::SeqCst);
            let mut sent = true;
            for place in ["ready/old", "ready/led", "held/old", "held/led"] {
                for e in fs::read_dir(self.a.root.join("out").join(place)).into_iter().flatten().flatten() {
                    if let Err(e) = self.send(to, &e.path(), place) {
                        sent = false;
                        eprintln!("again later: {e:#}");
                        std::thread::sleep(Duration::from_secs(10));
                    }
                }
            }
            if last {
                if !sent {
                    eprintln!("some chunks stay in out/ until the next start");
                }
                return;
            }
            std::thread::sleep(Duration::from_secs(3));
        }
    }
}

pub fn run(a: Args) -> Result<()> {
    let manifest = |k: &str| -> Result<(String, Value)> {
        let p = a.root.join(k).join("build/manifest.json");
        Ok((
            k.into(),
            serde_json::from_slice(&fs::read(&p).with_context(|| p.display().to_string())?)?,
        ))
    };
    let manifests = [manifest("old")?, manifest("led")?];
    let order = list(&a.order);
    if order.is_empty() {
        bail!("nothing in {}", a.order.display());
    }
    fs::create_dir_all(a.root.join("out"))?;
    let left = list(&a.root.join("unfinished.txt"));
    let blenders = a.blenders;
    let farm = Farm {
        a,
        manifests,
        order,
        mine: Mutex::new(left.clone()),
        left: Mutex::new(left),
        taken: Mutex::default(),
        log: Mutex::default(),
        finished: AtomicBool::new(false),
    };
    std::thread::scope(|s| {
        let (done, todo) = mpsc::channel::<(Chunk, PathBuf, u64)>();
        let farm = &farm;
        let sender = s.spawn(move || farm.sender());
        let checker = s.spawn(move || {
            for (c, tmp, took) in todo {
                match farm.finish(&c, &tmp) {
                    Ok(good) => {
                        farm.say(&format!(
                            "{} {} {} {took} {}",
                            if good { "OK" } else { "HELD" },
                            c.name(),
                            c.end - c.start,
                            farm.a.name
                        ));
                        farm.keep(|m| m.retain(|x| *x != c)).unwrap_or_else(|e| eprintln!("{e:#}"));
                    }
                    Err(e) => farm.say(&format!("FAIL {} {}: {e:#}", c.name(), farm.a.name)),
                }
            }
        });
        for slot in 0..blenders {
            let done = done.clone();
            s.spawn(move || farm.blender(slot, done));
        }
        drop(done);
        checker.join().unwrap();
        farm.finished.store(true, Ordering::SeqCst);
        sender.join().unwrap();
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claims_are_given_once_and_in_order() {
        let dir = std::env::temp_dir().join(format!("farm-claims-{}", std::process::id()));
        fs::create_dir_all(dir.join("a_000000")).unwrap();
        let names: Vec<String> = (0..2000).map(|i| format!("a_{:06}", i * 10)).collect();
        let at = dir.to_string_lossy().into_owned();
        let got: Mutex<Vec<String>> = Mutex::default();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let one = claim(&at, &names).unwrap().unwrap();
                    got.lock().unwrap().push(one);
                });
            }
        });
        let mut got = got.into_inner().unwrap();
        got.sort();
        assert_eq!(got, names[1..9]);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn chunk_lines_round_trip() {
        let c = Chunk::parse("led led_seq 160 320\n").unwrap();
        assert_eq!((c.name().as_str(), c.line().as_str()), ("led_seq_000160", "led led_seq 160 320\n"));
        assert_eq!(Chunk::parse("led led_seq 160"), None);
    }
}
