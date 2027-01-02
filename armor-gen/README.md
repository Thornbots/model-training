# armor-gen

Builds synthetic armor-panel models from a TOML config and face images, then
renders labelled YOLO-pose scenes with headless Blender. It replaces
`synthetic-v8/render_v8.py`'s hard-coded panel with data, so a new armor face
needs PNGs and a config change, not code. Scene randomisation (robots, arena,
HDRI rooms, lighting, exposure, motion blur, distractors, unlit panels) is
ported from v8 (`blender/render_armor.py`).

| Path | Role |
| --- | --- |
| `src/` | Rust CLI: config, panel meshes (glTF), keypoints, manifest, Blender jobs, label check |
| `config/armor-v4-stickers.toml` | Geometry, 8-class contract, face sets, mounts, render profiles, splits |
| `blender/render_armor.py` | Blender scene script driven by `manifest.json` |
| `scripts/sensor_noise.py` | RealSense sensor model applied after rendering (v8) |
| `scripts/build_splits.py` | Scene-grouped 12,000 / 1,500 / 1,500 + gate split lists and `v4.yaml` |
| `scripts/train_v4.py` | Fine-tune and export static end2end ONNX (`[1,300,18]`) |
| `scripts/eval_gate.py`, `scripts/eval_real_val.py` | Synthetic gate/test and real-set evaluation |
| `scripts/overlay.py` | Label overlays for spot checks |
| `run_26_mid_season_model_v4.sh` | The v4 run on the Mac mini, by stage |
| `config/armor-v5-led.toml`, `run_armor_v5.sh` | 2027 LED panels: see [armor-v5](../docs/armor-v5.md) |
| `config/armor-robots-old.toml`, `armor-robots-led.toml` | Panels on whole robots, and sequences: see [below](#panels-on-whole-robots) |
| `config/armor-v6-stickers.toml` | Pre-2027 panels in the 2027 scenes, on top of `armor-v5-led.toml`: see [Old panels](#old-panels-beside-led-ones) |
| `config/armor-v6-stickers-four.toml`, `-wide.toml` | The sticker 4 and the large old panel: see [Old panels](#old-panels-beside-led-ones) |
| `scripts/build_v6_set.py`, `score_v6.py`, `config/armor-v6-limits.json` | One model for both panel kinds: training sets, scores, targets. See [armor-v6](../docs/armor-v6.md) |
| `scripts/render_farm.py`, `render_chunk.py`, `render_remote.py` | Render over several machines, check and merge |
| [`farm/`](farm/README.md) | Rust: claims, renders, checks and sends whole-robot chunks on several machines |
| `scripts/armor_sets.py`, `publish_set.py` | Fixed test scenes; immutable training sets |
| `realtest/` | Builds the real test frames from RoboMaster's official clips |
| `scripts/panel_crops.py`, `first_sheet.py` | Panel close-ups with labels |

## Usage

Needs Rust, Blender 4.3+, and a Python 3.12 venv with `ultralytics==8.4.220`,
`opencv-python`, `onnx`, `onnxruntime`, `onnxslim` and `albumentations`. The
config reads `ARMOR_ASSETS` ([armor_module](https://github.com/jiushipanta/armor_module)),
`ARMOR_SIM` (sim checkout with `urdf/sentry_v2` and the field meshes),
`ARMOR_HDRI` (`train_all/` and `val/` `.hdr` maps), `BLENDER`, `ARMOR_PYTHON`
and `ARMOR_OUT`.

```bash
cargo test                                    # geometry, keypoint order, glTF, manifest, label check
cargo run --release -- build                  # $ARMOR_OUT/{meshes/,keypoints.json,manifest.json}
cargo run --release -- render --split std --limit 8   # smoke: 8 images of one split
cargo run --release -- render                 # every split: Blender chunks, noise, label check
cargo run --release -- check $ARMOR_OUT/gate  # reprojection check of any rendered split
python scripts/overlay.py $ARMOR_OUT/std /tmp/std.jpg --crop
```

`render` skips complete chunks, so it resumes after an interruption. Each split
gets `images/` (JPEG), `labels/` (YOLO pose: class, box, 4 × `x y v`) and
`truth/` (camera-frame sidecars: keypoints, normal, position in metres, x
right, y down, z forward; class, team, face set). Empty frames have empty
labels; blank or unlit panels are never labelled.

The label check verifies panel size and corner order from the sidecar, reprojects its keypoints with the stored field of
view and fails on any visible keypoint more than 0.5 px from its label, any
label out of TL/TR/BR/BL panel order, any panel kind no class shows, or any blank-face label.

## Outputs of `build`

- `meshes/<class>.<face_set>.gltf`: one panel per class and face set, in the
  panel frame (+x toward the right bar, +y up the bars, +z outward; origin at
  the plate front-surface centre). Parts: `frame` (AM02 CAD or a plate, shared
  `armor_frame.bin`), `face` (UV-mapped quad, image top-left at UV 0,0),
  `light_bar_left`/`light_bar_right` (emissive, `KHR_materials_emissive_strength`).
- `keypoints.json`: keypoints in the panel frame and on each URDF mount, in
  `TL TR BR BL` order with `flip_idx [1, 0, 3, 2]`, plus the geometry used.
- `manifest.json`: everything the Blender script reads (classes, meshes,
  keypoints, mounts, face mix, resolution, profiles, splits).

## Geometry

- Light bars 0.135 m apart (centre to centre), 0.055 m long: the
  `Realsense_ROI_Depth_Rectifier` `config/armor_geometry.yaml` values the
  robot's keypoint PnP uses. v8 rendered 0.1258 m / 0.060 m.
- Bar cross-section 10 × 8 mm, keypoints on the bars' front surface, label box
  half height 0.048 m and 5 mm margin beyond the bar centres: as v8.
- The AM02 CAD frame keeps v8's axis remap; its width is scaled by
  0.135 / 0.1258 so the bars sit where v8 placed them on the CAD.
- Sentry armor mounts: `sim/urdf/sentry_v2/sentry_v2.urdf` `armor_N` joints
  (`ARMOR_SIM=... cargo test` compares them).

## Old panels beside LED ones

One model can read both kinds if both are labelled with the same panel size,
since the robot's PnP takes one.

- `config/armor-v6-stickers.toml` starts from `armor-v5-led.toml` (`base`), drops the LED
  parts (`remove`) and adds the old panel. Class ids match: the old 2 shares its
  slot with the LED 4, the old sentry with the LED 7.
- The lit part of each bar is centred on ±65.5 mm and 55 mm long. In the CAD it
  runs from 62.4 to 68.6 mm out, narrower at the ends
  (`light_bar_outline_m`), so both kinds use a 0.131 × 0.055 m panel.
- Bars sit between 2.7 mm deep (CAD) and flush, per robot. That matches how the
  far bar dims with angle in real photos. Bar colours stay inside the real range,
  and AgX is off because it fades bright bars to white.
- `render_armor.py --truth-only --corners bars` relabels rendered LED images:
  same classes and boxes, corners at ±65.5 × ±27.5 mm in the LED plane. Check
  such a set with `check --bar-corners`. If the real bars measure differently,
  give both the size in metres: `--bar-size 0.1340 0.0596` and
  `check DIR --bar-corners 0.1340 0.0596`.
- `config/armor-v6-stickers-four.toml` shows a 4 where the config above shows a 2. Use both: a model trained
  on 2s only took a 4 for a base or outpost.
- `config/armor-v6-stickers-wide.toml` is the large old panel (the hero's 1 and the base), 95 mm wider. Building
  `armor-v6-stickers.toml` builds it too, and a profile's `wide` is the share of 1s and bases drawn on it. Labels keep
  the class and put the corners at the ends of its own light bars, 0.226 m apart, so code that assumes 0.131 m
  gets the distance wrong. `truth/` records each panel's `spacing`.
- A profile with `reach` aims every view at one lit panel, at a turn and distance drawn from its rows:
  `[share, turn from, turn to (degrees), distance from, distance to (m)]`. It retries up to 150 times until that panel
  is labelled. `truth/` records the drawn values under `reach`, with `ok` false if no try worked.
- With 0.7 px of corner noise at 2 to 5 m, these corners cost LED panels 0 to
  30% more yaw error and 20 to 55% more range error than their own.

## Panels on whole robots

`config/armor-robots-{old,led}.toml` put every robot panel on a robot. `blender/robots.py` builds 14 kinds of robot
from simple parts, with random sizes and colours, beside the sentry CAD; none is copied from a real one. Each follows the 2026 size, tilt, height
and clear-view rules, which `check()` there tests on the finished model. `diamond` and `hero_ring` (group `new`) are
never trained on.

- `robots = ["known"]` in a profile turns this on. Bases and outposts stay on their own towers.
- `sequence = 16` makes each scene 16 pictures in a row, 1/60 s apart. With `frame_s` over 0.1 they are single pictures instead, each from its own camera. Robots and camera drive, turn, spin,
  stop and reverse on exact smooth paths (`blender/motion.py`), up to 4 m/s and 2 turns/s. Start and size of every chunk must be a
  multiple of `sequence`.
- Wheels roll without slipping (`motion.Roll`); the crawler's belt and the rollers of omni and mecanum wheels do not turn.
- In sequences a quarter of the first robots have panels 0.4-0.7 m away and another quarter are within 2.4 m, nearly all spinning; held-out ones over 120 pictures keep an even spread of 0.85-8 m.
- `record/<n>.json` holds the camera, every robot and all four of its panels, hidden or not: pose, speed, turn rate and
  the tracker's 14 values. `mask/` and `depth/` (`depth` = share of scenes, here all) are half size: pixel (x, y) is (2x, 2y) in the picture. Depth is in
  whole millimetres along the optical axis, without noise or holes; 0 is beyond 65 m. `blender/record.py` lists
  every field.
- `fours` (profile): share of sticker robots of class 2/4 that show a 4, from face set `sticker_4`; the record's `number`
  says which. Dot matrix has no 2.
- `close` (profile): share of clips where one robot's path is moved as near another's as their boxes allow.
- `touch = true` (profile, with `sequence` of 120): two robots drive together, push each other for about a second and part. For tests only.
- `glow = 0.5` (LED profiles): share of scenes whose panels look as a camera often sees them: glowing dark part, purer colour, no overexposure, dimmer when turned, symbol often smaller; half of these robots stay bright with a strong glow. Ranges are wide and fitted to no picture. All panels of a scene alike; the record says `led_look`: `glow` or `clean`.
- `camera = { standing = 0.07, driving = 0.12, brisk = 0.33 }` (profile): shares of clips whose head swings at 1-6 rad/s while the
  camera stands or drives, and the share of clips with a driving camera in which it starts, stops or reverses at up to 3 m/s^2.
  The head swings past a robot, or onto it, follows it, looks away and comes back. Ordinary clips add some fast turns of their own.
- `weak = { spin = 0.6, leave = 0.35 }` (profile): clips with more robots, and shares of them whose first robot changes or reverses its
  spin in the clip, and whose camera looks away from it until it is out of view and comes back; `stay = 1.0` lets it stay away for seconds. `hide = 0.8` lets the robot that `close` puts beside
  another drive along with it, so that it stays half hidden.
  `none = 0.8`: of every second clip four in five have no robot, only things that look like one. `gone = 0.7`: the camera looks away for good.
- `clutter = 0.3` (profile): clips among ordinary things, from cases, shelves and cables on the floor to hanging lamps and pipes; every
  second one has no robot, and in this share of them the camera stands still. `blender/clutter.py` makes the machines and furniture;
  `heldout` profiles get kinds that training never shows. The record's `clutter` lists what stands where.
- `fields = { arcc_2026 = 0.4 }` (profile): share of scenes on a real field, standing in a hall. `blender/fields.py` finds the free
  floor and sight lines from the mesh; robots drive up to 4 m/s there and steer around walls in clips over 1.5 s. The record's `place`
  names the field, `hall` or `room`, and `T_world_field` its pose. `arcc_s2` comes with the sim assets. `arcc_2026` is not in this
  repository: save `world/real_field_assmbly/meshes/Field.stl` of sim commit `c8827f0^` as `assets/fields/arcc_2026.stl`.
- `--show PLAN.json` with a `_show` split renders one planned clip of 1,080 pictures for showing, never for training or tests:
  the plan sets field, hall, robots, towers and camera. Every panel is of the manifest's kind, so a clip with both kinds is rendered twice.
- `scripts/check_record.py DIR...` projects each record back onto its picture and labels and checks sizes, tilt, ids and
  motion. `--sheet OUT.jpg --pick 50` draws them for a look by eye.
- `scripts/check_faces.py LIBRARY.npz DIR...` reads the number and colour each clear panel shows in the finished picture and
  compares them with the record. `learn LIBRARY.npz DIR...` makes the library from trusted pictures.
- Within a clip, meshes and textures stay loaded (Cycles persistent data). `render_armor.py --fresh` loads everything anew for
  each picture, to compare against. A material whose image is redrawn must go through `keep_loaded()`.
- `like = "other"` starts a profile from another one.

## 16-bit check before publishing

The robot's TensorRT engine runs in 16-bit, where values above 65,504 become
infinite. `scripts/check_fp16.py MODEL.onnx OUT LIST.txt` runs the exported graph
node by node in 16-bit and 32-bit, and fails on NaN, infinity or a margin under 4.
It doesn't run TensorRT, which merges nodes its own way. It needs a GPU.

## New face: drop in PNGs and update the TOML

1. Put one PNG per class in `faces/<set>/` (for the dot-matrix screen,
   `faces/dot_matrix/blue_1.png` … `red_sentry.png`, as named in
   `[face_sets.dot_matrix.images]`). Keys may be a class name or a robot
   (`hero`, `engineer`, `infantry`, `sentry`); the class name wins. The image
   fills the face quad (`face_width_m` × `face_height_m`).
2. Set the set's `style`: `printed` faces are lit by the scene; `emissive`
   faces glow with a per-scene strength drawn from `emission_strength`.
3. Point `render.face_mix` at it, e.g. `{ dot_matrix = 1.0 }` or a mix.
4. If the panel changed, update `[geometry]` and
   `armor_geometry.yaml` together, and drop `[geometry.frame_cad]` or point it
   at the new CAD.
5. `cargo test`, render a smoke split, check overlays, then render and train.

Sets whose images are missing are skipped by `build`; naming one in
`face_mix` is an error.

## Release gate

Models are gated on a held-out synthetic test set, never trained on, because
the dot-matrix face has no real dataset. The real set is reported for
information only.

- **Set:** split `gate`, profile `gate` in `config/armor-v4-stickers.toml`: 1,500 images
  (seed 4107), held-out HDRIs (`hdri_v5/val`) and held-out scene mix, `hard`
  on, and harder than training: target distance 0.6–9.5 m with 60% beyond 4 m,
  rig yaw jitter ±1.10 rad and pitch ±0.40 rad, motion blur on 50% of frames at
  1.8× angular rate, exposure offset −0.9 to +0.7 EV, occluder pole 45%, glare
  light 55%, sensor blur 40%. Do not change these values between faces.
- **Evaluation:** `scripts/eval_gate.py` at conf 0.25 (and 0.20), each model
  letterboxed to its own input shape, IoU ≥ 0.5, class-agnostic matching.
- **Pass:** the candidate has higher box recall than every compared model, with
  box precision and class accuracy on matched boxes each at least theirs.

Results for v4: [docs/26-mid-season-model-v4.md](../docs/26-mid-season-model-v4.md).
