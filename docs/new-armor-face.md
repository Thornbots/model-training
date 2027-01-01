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

## 3. Real captures (information only)

There will be no real dot-matrix dataset before the season, so releases are
gated on synthetic data (step 6). When real captures exist, label them with the
keypoint spec in the [README](../README.md#dataset-and-labelling-spec-armor-keypoints),
holding out whole sessions, and report them beside the gate; never train on them.

## 4. Update the renderer

Use [armor-gen](../armor-gen/README.md#new-face-drop-in-pngs-and-update-the-toml):
drop one PNG per class into `armor-gen/faces/dot_matrix/`, set the face set's
`style` and `emission_strength` from the measurements, and point
`render.face_mix` at it. If the panel or bar dimensions changed, update
`[geometry]` in `armor-gen/config/armor-v4-stickers.toml` and `armor_geometry.yaml`
together. Compare rendered and real crops of the same plate size and keep the
digit-to-background contrast in the real range; v3's sticker renders had about
0.4× the real contrast at 15–40 px. Every rendered split passes the 0.5 px
label check.

## 5. Train

Start from the latest checkpoint with a copy of
[`run_26_mid_season_model_v4.sh`](../armor-gen/run_26_mid_season_model_v4.sh)
pointed at the new renders. The ONNX must stay static end2end `[1,300,18]`;
the input shape must match the robot's `NETWORK_IMAGE_SIZE`.

## 6. Gate

Run the [release gate](../armor-gen/README.md#release-gate): the fixed
`gate` profile, rendered with the new face, evaluated with `eval_gate.py` for
the new model and the deployed one, each at its own input size. Ship only if
the new model's box recall is higher at equal or better precision and class
accuracy. Report the real set too, but do not gate on it. Choose
`CONFIDENCE_THRESHOLD` from the conf sweep.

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
