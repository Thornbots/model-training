# `26-mid-season-model-v3` (`yolo26s-pose`, 832 px)

Sim-only 8-class armor corner-keypoint (`4×3`) model. Fine-tuned for 30
epochs from `26-mid-season-model-v2` on `archlinux` (RTX 1000 Ada, about 2.8 h).

- **Run:** [`run_26_mid_season_model_v3.sh`](../synthetic-v8/run_26_mid_season_model_v3.sh)
  (exact arguments in `args.yaml` beside the weights)
- **Weights (`Thornbots/trained-models` LFS):** `pose/yolo26s_26_midseason/v3/weights/best.onnx`
  (static `[1,3,832,832]` → `[1,300,18]`) and `best.pt`
- **Deploy:** network input **832×832** (`NETWORK_IMAGE_SIZE=832` in
  `isaac-ros-startup`), `decoder:=yolo26 num_keypoints:=4 num_classes:=8`

## Data

| Split | Source | Size |
| --- | --- | --- |
| train | `v8_848_{std,bright,hard,bright_hard,neg}` renders, 848×480, `sticker` faces | 12,000 |
| val | `v8_848_val` (held-out HDRIs/scenes) | 1,500 |
| test | `test_848_15k`, scene-grouped from the same splits, never trained on | 1,500 images, 2,456 plates, 343 empty |
| real test | `val_real_26_midseason` (RealSense/RM captures, eval only) | 2,888 images, 2,751 plates, 1,278 empty |

## Results ([`eval_onnx.py`](../synthetic-v8/eval_onnx.py), IoU ≥ 0.5, class-agnostic boxes)

| conf | test recall | test precision | real recall | real precision | real empty images with a detection |
| --- | --- | --- | --- | --- | --- |
| 0.10 | 95.0% | 91.2% | 76.8% | 78.6% | 24 / 1278 |
| 0.15 | 93.7% | 93.7% | 75.4% | 84.1% | 17 / 1278 |
| 0.20 | 91.8% | 95.5% | 74.0% | 87.4% | 12 / 1278 |
| **0.25** (deployed) | **88.6%** | **96.4%** | **72.7%** | **90.1%** | 11 / 1278 |

Same test split at 0.25: v2 (640 px) 85.3% recall / 96.2% precision, ID 81.8%;
v3 ID 83.6%. On real images v2 is better (75.6% recall, ID 96.4%); v3 gains on
sim only.

Plate-ID accuracy on matched boxes (conf 0.20), by ground-truth box width:

| set | < 10 px | 10–20 px | ≥ 20 px | all |
| --- | --- | --- | --- | --- |
| test | 33% | 70% | 96% | 82% |
| real | (12 plates) | 92% | 92% | 92% |

Lowering conf to 0.20 recovers 3.2 points of test recall for 0.9 points of
precision; on real images it costs 2.7 points of precision. ID errors concentrate on plates under 20 px (beyond about 6 m), where the rendered
sticker is dark at the locked exposure; red/blue is never confused. A
class-weighted fine-tune (`cls` 0.5 → 1.5, 5 epochs) left test ID accuracy at
83.5%.
