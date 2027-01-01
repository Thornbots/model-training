# Synthetic armor pipeline (v8 renders, v9 trainer)

The scripts that produced
[`26-mid-season-model-v3`](../docs/26-mid-season-model-v3.md), copied from the
`archlinux` training host. Defaults point at that host's layout; set
`ARMOR_SIM_ROOT` to use another root (renders, `v8_data/`, `runs/`, `venv-yolo26`).

| Step | Script | Notes |
| --- | --- | --- |
| Render | `render_arch_848_15k.sh` → `render_split_v8.py` → `render_v8.py` | Blender (`BLENDER`, OPTIX/METAL), chunked, scene-grouped views; writes `images/`, `labels/` (YOLO pose), `truth/` (camera-frame sidecars) |
| Sensor model | `sensor_noise_v8.py`, `apply_realsense_v8.py` | Applied by `render_split_v8.py --apply-noise` |
| Label check | `check_labels_v8.py <split>` | Reprojects `truth/` and fails on any keypoint off by more than 0.5 px or any blank/wide panel label |
| Splits | `build_848_15k_splits.py` | Scene-grouped, leak-free 12,000 / 1,500 / 1,500; writes `v8_data/848_15k.yaml` |
| Train | `run_26_mid_season_model_v3.sh` → `train_v9.py`, `aug_v9.py` | `--trainer v9_highrec`, `--realsense-albu`; exports and verifies the end2end ONNX |
| Evaluate | `eval_onnx.py` | Box recall/precision, plate-ID accuracy by plate width, off-panel false alarms; one run sweeps several `--conf` |

The armor face is set by `render_v8.py --faces {sticker,matrix,mixed}`: the
sticker uses `<assets>/image/{1,2,3,Sentry}.png`; the matrix face samples the
same images on a dot grid (`grid`, `st_gain` and the tint in `render_v8.py`).
[New armor face](../docs/new-armor-face.md) lists what to change when the real
panel is known.

Open: the scripts still carry the host paths and flags of their run; the
Mac-side dashboard and real-test watcher are not in this repository.
