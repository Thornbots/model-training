# `26-mid-season-model` (`yolo26s-pose`)

Strictly **sim-only** 8-class armor corner-keypoint (`4×3`) pose model trained for 24 epochs on `archlinux` (NVIDIA RTX 1000 Ada, `3055.9 s`).

- **Config:** [26-mid-season-model.yaml](../configs/26-mid-season-model.yaml)
- **Weights (`Thornbots/trained-models` LFS):** `pose/yolo26s_26_midseason/v1/weights/best.onnx` (`38 MB`, static `[1, 300, 18]`) and `best.pt` (`21 MB`)
- **Best checkpoint:** Epoch 23 (`mAP50(B)=0.8431`, `mAP50(P)=0.8341`, `mAP50-95(B)=0.7122`, `mAP50-95(P)=0.8271`)

## Dataset Splits

| Split | Source | Size | Notes |
| --- | --- | --- | --- |
| `train` | Synthetic Blender | 8,500 imgs | 1,776 off-panel negatives; 100% small panels (`1/2/3/sentry`), `sticker` faces |
| `val` | Synthetic Blender | 1,000 imgs | 4-corner keypoints, per-epoch validation |
| `test` | Synthetic Blender | 1,200 imgs | 4-corner keypoints + 200 disjoint off-panel negatives |
| `real_test` | Real (Roboflow + RM) | 2,473 imgs | Box-only post-training eval (`1,287` off-panel, `2,088` GT boxes); excludes Hero/wide & audited bad-GT frames |

## Evaluation Results (`best.onnx` / `best.pt`)

### Sim Pose `test` (`1,200` images, `1,884` instances)
- **`mAP50(B)`:** `0.844` (`mAP50-95(B)=0.723`, `P=0.887`, `R=0.651`)
- **`mAP50(P)`:** `0.836` (`mAP50-95(P)=0.829`, `P=0.877`, `R=0.646`)

### Cleaned `real_test` Box Sweep (`2,473` real images, `2,088` GT labels)

| `conf` | Box Recall | Box Precision | Class Acc (matched) | Unmatched FPs | Off-Panel FPs |
| --- | --- | --- | --- | --- | --- |
| **`0.25`** | **`73.1%`** (`1526/2088`) | **`89.0%`** | **`97.6%`** | `189` | `14 / 1287` |
| `0.30` | `71.4%` | `91.1%` | `98.1%` | `146` | `14 / 1287` |
| `0.35` | `69.7%` | `91.9%` | `98.4%` | `129` | `14 / 1287` |
| `0.40` | `68.5%` | `92.6%` | `98.7%` | `115` | `13 / 1287` |
