# `26-mid-season-model-v4` (`yolo26s-pose`, 960 px)

Sim-only 8-class armor corner-keypoint (`4×3`) model, fine-tuned from
[`26-mid-season-model-v3`](26-mid-season-model-v3.md) on 960×540 renders from
[armor-gen](../armor-gen/README.md). Not deployed.

Status: rendering and training in progress; results below are filled in when
the run finishes.

- **Run:** [`run_26_mid_season_model_v4.sh`](../armor-gen/run_26_mid_season_model_v4.sh)
  (`render`, `splits`, `train`, `export`, `eval`)

## Data

All splits use sticker faces, light bars 0.135 m apart and 0.055 m long (the
robot's `armor_geometry.yaml`), and the v8 sensor model.

| Split | armor-gen splits (profile) | Images |
| --- | --- | --- |
| train | `std`, `bright`, `hard`, `bright_hard`, `neg`, minus test scenes | 12,000 |
| val | `val` (held-out HDRIs and scenes) | 1,500 |
| test | whole scenes drawn from the training profiles, never trained on | 1,500 |
| gate | `gate` ([release gate](../armor-gen/README.md#release-gate)) | 1,500 |

## Release gate

The gate is the held-out synthetic `gate` split, because the dot-matrix face
will have no real dataset. Its difficulty settings are fixed in
`armor-gen/config/armor.toml` (profile `gate`) and must stay the same for later
faces. Every model is letterboxed to its own input size. A candidate passes if
its box recall at conf 0.25 is higher than each compared model's, with box
precision and class accuracy on matched boxes each at least theirs. The real
set (`val_real_26_midseason`) is reported for information only.
