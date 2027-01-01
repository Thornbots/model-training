//! Everything around Blender when chunks are rendered on several machines. See README.md.
mod faces;
mod geom;
mod record;
mod work;

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compare finished chunks with their records; exit 1 on any fault.
    Check {
        /// Panel library written by `check_faces.py learn`.
        lib: PathBuf,
        #[arg(required = true)]
        chunks: Vec<PathBuf>,
    },
    /// Render, check and send chunks until the list is done or STOP appears.
    Work(Box<work::Args>),
}

/// The report of both checks, and whether the chunks are fine.
fn check(lib: &Path, chunks: &[PathBuf]) -> Result<(String, bool)> {
    let chunks = chunks
        .iter()
        .map(|c| Ok((c.clone(), record::frames(c)?)))
        .collect::<Result<Vec<_>>>()?;
    let (mut lines, good) = record::report(&chunks)?;
    let (more, same) = faces::report(&faces::Library::load(lib)?, &chunks)?;
    lines.extend(more);
    Ok((lines.join("\n") + "\n", good && same))
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Check { lib, chunks } => {
            let (text, good) = check(&lib, &chunks)?;
            print!("{text}");
            std::process::exit(!good as i32);
        }
        Cmd::Work(a) => work::run(*a),
    }
}
