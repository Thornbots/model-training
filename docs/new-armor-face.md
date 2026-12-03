# Retraining for the new armor face

The 2027 armor module shows the robot number on a **dot-matrix screen** instead of a
printed sticker; its style is not yet published
([game context](https://github.com/Thornbots/thornbots_workspace/blob/nightly/docs/ARCC_2026_SENTRY_CONTEXT.md#armor-geometry-and-building-limits)).
Every model so far, through [`26-mid-season-model-v3`](26-mid-season-model-v3.md),
was trained on sticker faces. Do these steps in order once a real panel, or its
published spec, is available.

## 1. Measure the panel

With the robot camera at the locked colour exposure
([camera profile](https://github.com/Thornbots/realsense-yolov8-nitros-bridge/blob/nightly/README.md#camera-profile)),
under field-like lighting, record:

- Panel, light-bar and screen dimensions, and the light-bar spacing and length.
  These also replace the placeholder `armor_geometry.yaml` (robot test T43).
- Screen dot pitch, dot shape and fill, colours, brightness relative to the light
  bars, and any flicker at the 3 ms exposure.
- What each robot number looks like, and any non-number patterns (pattern faces
  must not be labelled as robots).
- Short videos at 1–8 m, frontal to edge-on, spinning, in each team colour.

## 2. Fix the class contract

If the displayed IDs differ from `blue_1..3, blue_sentry, red_1..3, red_sentry`,
change the class list everywhere at once: the dataset YAMLs, `NAMES` in
[`eval_onnx.py`](../synthetic-v8/eval_onnx.py), `NUM_CLASSES` and
`PRIORITY_CLASS_IDS` in `isaac-ros-startup/launch.env`, and the
[`target_selector`](https://github.com/Thornbots/thornbots_workspace/blob/nightly/thornbots_pkg/README.md#target_selector)
team ranges.

## 3. Build the real gate set first

Label real captures from step 1 with the keypoint spec in the [README](../README.md#dataset-and-labelling-spec-armor-keypoints),
holding out whole sessions. This set only gates releases; never train on it.
Include empty frames (field, people, lights, our own robot) to measure false alarms.

## 4. Update the renderer

In [`render_v8.py`](../synthetic-v8/render_v8.py):

- Replace the face images (`<assets>/image/*.png`) with the measured digits.
- Set the matrix material (`--faces matrix`) from the measurements: `grid`
  (dots across the face), dot mask radius, tint, `Emission Strength` and the
  `st_gain` range. Compare rendered and real crops of the same plate size and keep
  the digit-to-background contrast in the real range; v3's sticker renders had
  about 0.4× the real contrast at 15–40 px.
- Update panel geometry in `attach_panel` (`spacing`, `length`, face scale) and
  the CAD mesh if the module changed.
- Render at the robot camera's colour resolution (640×480 on the robot today;
  v3 used 848×480 renders). Run `check_labels_v8.py` on every split.

## 5. Train

Start from the latest checkpoint with a copy of
[`run_26_mid_season_model_v3.sh`](../synthetic-v8/run_26_mid_season_model_v3.sh)
pointed at the new splits. Pick the export size once: 832 matches v3; 640 is
cheaper on the Orin. The ONNX must stay static end2end `[1,300,18]`.

## 6. Gate

Run `eval_onnx.py --conf 0.10 0.15 0.20 0.25` on the run's held-out test split and the real gate
set, for the new model and the deployed one. Ship only if, on the real set:

- box recall and precision are at least the deployed model's at the chosen conf;
- empty-frame false alarms do not rise;
- ID accuracy at ≥ 20 px is at least 90% (smaller plates are mostly unreadable).

Choose `CONFIDENCE_THRESHOLD` from the sweep.

## 7. Release

1. `Thornbots/trained-models`: add `pose/<name>/vN/` with `args.yaml`,
   `results.csv`, `weights/best.onnx`, `weights/best.pt`.
2. This repository: the run script and a `docs/<name>.md` results page like
   [v3's](26-mid-season-model-v3.md).
3. `isaac-ros-startup` `launch.env`: new versioned `ENGINE_REL_PATH` and
   `ONNX_REL_PATH` file names (so a stale engine is never reused),
   `NETWORK_IMAGE_SIZE`, `CONFIDENCE_THRESHOLD`.
4. Workspace PR pinning it, with the CHANGELOG entry and a ROBOT_TESTS entry.
5. On each robot: copy `best.onnx` to the `ONNX_REL_PATH`, update
   `/etc/thornbots/launch.env` (installation keeps an existing file), restart
   `thornbots`; the first start builds the TensorRT engine. Then run T43.
