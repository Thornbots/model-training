# `26-mid-season-model-v4` (`yolo26s-pose`, 960 px)

Sim-only 8-class armor corner-keypoint (`4×3`) model, fine-tuned from
[`26-mid-season-model-v3`](26-mid-season-model-v3.md) on 960×540 renders from
[armor-gen](../armor-gen/README.md). Not deployed.

Status: training and evaluation complete; the 960×960 export passes the gate.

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
`armor-gen/config/armor-v4-stickers.toml` (profile `gate`) and must stay the same for later
faces. Every model is letterboxed to its own input size. A candidate passes if
its box recall at conf 0.25 is higher than v3's, with box precision and class
accuracy on matched boxes each at least v3's. The real
set (`val_real_26_midseason`) is reported for information only.

## Training

The run fine-tuned v3 `best.pt` for 40 epochs on MPS, with 960-pixel input, batch 16, 6 workers, patience 10, seed 0, deterministic mode and AMP. The optimizer was AdamW with initial learning rate 0.0008, final factor 0.01, cosine schedule, weight decay 0.0005 and one warmup epoch. Checkpoints were saved every 5 epochs.

The recorded `args.yaml` specifies box/cls/pose loss weights 7.5/0.5/12.0; mosaic 0.75 (closed for the final 8 epochs), erasing 0.08, scale 0.6, degrees 5, shear 2, perspective 0.0004, translate 0.16, and no horizontal or vertical flips. HSV h/s/v were 0.025/0.55/0.45. The recorded additional augmentations were motion blur (0.25), ISO noise (0.25), Gaussian noise (0.2), brightness/contrast (0.45), and Gaussian blur (0.15). The training command also set vertical stretch probability 0.15 and range 0.70–0.90; these custom settings are not recorded in `args.yaml`.

## Gate results

| Model | ONNX input | Recall | Precision | Class accuracy |
| --- | --- | ---: | ---: | ---: |
| v2 | 640×640 | 0.8240232483048111 | 0.9710806697108066 | 0.7550940438871473 |
| v3 | 832×832 | 0.8714885372941557 | 0.9705142035239123 | 0.794738792145239 |
| v4 | 960×960 | 0.9086212463674523 | 0.9760665972944849 | 0.7995735607675906 |

**Verdict: pass.** Compared with the saved v3 gate summary, v4 has higher recall, precision, and class accuracy. This verdict uses the square v4 ONNX export; real-set evaluation is informational and does not determine the gate.

## Evaluation tools

- Gate, test and val: [`eval_gate.py`](../armor-gen/scripts/eval_gate.py),
  self-contained (onnxruntime CPU, numpy decode of `output0`).
- Real set: [`eval_real_val.py`](../armor-gen/scripts/eval_real_val.py), which
  decodes with the robot's `yolo26.dylib` C decoder. It loads the dylib,
  `onnx_armor_inference.py` and `eval_bench.py` from `ARMOR_EVAL_DEPS`
  (default `scratch/armor-gen/eval-deps/` on the Mac mini, with the decoder
  sources in `src/` and `include/`). They were copied from
  `/tmp/yolo26-demo.GElmug` and `scratch/armor-synthetic-v4` so a `/tmp`
  cleanup cannot break it. They are not in this repository.
