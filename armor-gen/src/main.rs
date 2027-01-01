//! armor-gen: synthetic armor-panel meshes, keypoints and Blender render jobs.
mod build;
mod check;
mod config;
mod geometry;
mod gltf;
mod mesh;
mod render;
#[cfg(test)]
mod tests;

use std::path::PathBuf;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Configuration TOML.
    #[arg(long, default_value = "config/armor-v4-stickers.toml")]
    config: PathBuf,
    /// Output root (default: render.out_dir from the config).
    #[arg(long)]
    out: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Write meshes/, keypoints.json and manifest.json.
    Build,
    /// Build, then render splits (all by default), apply sensor noise and check labels.
    Render {
        #[arg(long = "split")]
        splits: Vec<String>,
        /// Render only the first N images of each split (smoke tests).
        #[arg(long)]
        limit: Option<u32>,
        #[arg(long)]
        skip_noise: bool,
    },
    /// Check a rendered split directory (images/, labels/, truth/).
    Check {
        dir: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        tolerance_px: f64,
        /// The set was labelled with `--corners bars`: old light-bar spacing and length in metres [default: 0.131 0.055].
        #[arg(long, num_args = 0..=2, value_names = ["SPACING", "LENGTH"])]
        bar_corners: Option<Vec<f64>>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = config::Config::load(&cli.config)?;
    let out = match &cli.out {
        Some(p) => p.clone(),
        None => cfg.path(&cfg.render.out_dir)?,
    };
    std::fs::create_dir_all(&out)?;
    let out = out.canonicalize()?;
    let here = cfg.base_dir.parent().unwrap_or(&cfg.base_dir).to_path_buf();
    match cli.cmd {
        Cmd::Build => {
            let m = build::run(&cfg, &out)?;
            println!("{}", m.display());
        }
        Cmd::Render { splits, limit, skip_noise } => {
            let manifest = build::run(&cfg, &out)?;
            let script = here.join("blender/render_armor.py");
            let noise = here.join("scripts/sensor_noise.py");
            for name in &splits {
                if !cfg.splits.iter().any(|s| &s.name == name) {
                    bail!("unknown split {name}");
                }
            }
            for split in cfg.splits.iter().filter(|s| splits.is_empty() || splits.contains(&s.name)) {
                let mut split = split.clone();
                if let Some(n) = limit {
                    split.count = split.count.min(n);
                }
                let dir = render::split_dir(&out, &split);
                render::render_split(&cfg, &manifest, &script, &split, &dir)?;
                if !skip_noise {
                    render::apply_noise(&cfg, &noise, &split, &dir)?;
                }
                let s = check::run(&dir, &check::Rules::new(&cfg, 0.5)?)?;
                println!(
                    "{}: {} images ({} empty), {} panels, {} keypoints within 0.5 px (max {:.3} px)",
                    split.name, s.images, s.empty_images, s.panels, s.keypoints, s.max_error_px
                );
            }
        }
        Cmd::Check {
            dir,
            tolerance_px,
            bar_corners,
        } => {
            let mut rules = check::Rules::new(&cfg, tolerance_px)?;
            if let Some(size) = bar_corners {
                (rules.spacing_m, rules.length_m) = match size[..] {
                    [] => check::OLD_BARS_M,
                    [spacing, length] => (spacing, length),
                    _ => bail!("--bar-corners takes a spacing and a length, or nothing"),
                };
            }
            let s = check::run(&dir, &rules)?;
            println!(
                "{}: {} images ({} empty), {} panels, {} keypoints within {tolerance_px} px (max {:.3} px)",
                dir.display(),
                s.images,
                s.empty_images,
                s.panels,
                s.keypoints,
                s.max_error_px
            );
            println!("  ceiling views {}, panels {:?}", s.ceiling_views, s.kinds);
            println!("  lit panels left out {}, of them ignored in scoring {}", s.skipped, s.ignored);
        }
    }
    Ok(())
}
