# robot-state-rust

`judge` runs a robot-state v1.2 network over rendered clips and writes what it
finds beside the truth, one `jsonl` file per clip and set of rules. It does what
the Python judge does, with several clips at once on one graphics card.

## Build

It needs the PyTorch 2.11 of a Python environment, for NVIDIA, AMD or the processor:

```bash
. ~/venvs/yolo26/bin/activate
export LIBTORCH_USE_PYTORCH=1
export LD_LIBRARY_PATH=$(python -c 'import torch; print(torch.__path__[0])')/lib
cargo build --release
```

Keep both variables set when running it.

## Use

Trace the network once. `CODE` is the folder with v1.2's `model.py`. Weights of
any other step of the same network fit into the same file; if a name or size
doesn't fit, the program stops.

```bash
python crates/judge/compile/whole.py CODE STEP.pt WHOLE.pt
target/release/judge --net WHOLE.pt --weights STEP.pt --out PREFIX --rules v19 --pose filled --jobs JOBS.txt
```

Each line of `JOBS.txt` is `FOLDER LENGTH NUMBER [PICTURES]`: clip `NUMBER` of a
folder cut into clips of `LENGTH` pictures, and how many of them to judge.

| `--rules` | Writes |
| --- | --- |
| `v16` | `now`, `nowspin`, `cand`, `candspin`: with and without the depth limit and the spin filter |
| `v19` | `now`, `cand`, `candfast`: with the restart at a first depth, and with the speed gate |
| `clutter` | `depth`, `nodepth`: every clip also without depth |

`--pose robot` holds our own position between updates, and `--pose filled`
carries it on. `--lanes` (8) is how many clips run at once, `--threads` (6) how
many threads read them, and `--device cpu` does without a card.

## Checks

```bash
python crates/judge/compile/example.py CODE STEP.pt CLIP 45 EXAMPLE
JUDGE_EXAMPLES=EXAMPLE cargo test --release -p judge -- --ignored
python crates/judge/compile/same.py PYTHON_PREFIX RUST_PREFIX
```

The test compares the steps after the network, on the same network outputs.
`same.py` compares whole guess files. In some clips a rounding difference of 1e-6
in the picture is enough to make the guesses drift apart, in Python alone too. A
card does that, and so does another `--threads` on the processor. Compare scores
there, not single guesses.
