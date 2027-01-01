# Armor v5: 2027 LED panels

Generator, data and gate for the 2027 armor panel, which shows its number on an LED grid and has no light bars.
Scores are under [Results](#results).

## Panel

From RoboMaster's 2027 building specification V1.1.0, through the unofficial
[rm2027-armor-cad](https://github.com/Nathan-Metko-UMN/rm2027-armor-cad) (about ±0.3 mm; not copied here).

- Housing 141 × 125 × 22 mm, window recessed 2.5 mm, LEDs on a 6.43 mm grid. The 64 border LEDs are always lit.
- Keypoints TL TR BR BL: the end LEDs of the straight left and right border columns, 0.10931 m apart and 0.08359 m
  tall. The robot's `armor_geometry.yaml` must change to these values together with the model.
- Corner order is the panel's own, with the number upright. Up to v4 it was sorted by image height, which scrambled the
  corners on steep views from above.
- Label box: border LEDs plus 5 mm.
- Classes: `blue_1 blue_4 blue_3 blue_7 red_1 red_4 red_3 red_7`. 4 takes the old 2's slot, 7 is the sentry.

## Rendering

Config: [`armor-v5-led.toml`](../armor-gen/config/armor-v5-led.toml); steps: [`run_armor_v5.sh`](../armor-gen/run_armor_v5.sh).

- **Dots:** the window's emission is a texture redrawn for each view, already blurred to that view's pixel size. Dots
  show up close and merge into strokes far away without needing more samples.
- **Colour:** most scenes clip each colour channel, as the official video does: red with orange-yellow cores, azure with
  lighter azure cores. A blue LED's green is capped so that overexposed cores do not turn turquoise.
- **LED scanning** at the 3 ms exposure is a guess: 35% of robots get partly dimmed rows or columns.
- **Only what the field shows:** 1, 3, 4, 7 and unlit panels. Base, outpost and border-only panels are rejected by
  the build and the checker.
- **Camera:** no views from above 0.75 m within 1 m of a panel; ceiling views at most 1%.

- **Match-hard** (`x_match_hard`, with held-out `val_hard` and `gate_hard`): 2 to 4 of these per image: 5 to 8 m range, 55 to 75°
  turns, motion blur at real speeds over 3 ms, 20 to 50% cover, bad light, the yellow-white bar above panels, and several
  robots. Truth files record which. About 15% of scenes add flat red and blue objects, unlabelled. Report hard and normal
  scores separately.
- **Objects** (`x_objects`, with held-out `val_objects`): plain red, pink-red, blue, teal and cyan bins, crates, cloths and
  labelled equipment cases on floors, shelves, tables and stacks. Lit robots in every second scene. Score `val_objects` as
  false detections per image. Truth files list the visible coloured objects with their width.
  `x_objects_bright` and `val_objects_bright` show them in blown-out white rooms: a small preview render sets the light so
  that roughly 5 to 40% of the frame is full white.
- **More 4s** (`x_fours`): the standard profile with blue 4 or red 4 as the main robot in three of four scenes, because
  match-hard shows fewer of them.

## Data

`armor_sets.py` fixes the test scenes by seed before rendering, so a set published from part of the data cannot leak
them. The `x_*` splits are open-ended extras: far panels, turned panels, and look-alike numbers under strong light.
The gate profile is identical to v4's.

`colour_check.py` measures the final JPEGs, and `publish_set.py` leaves out an image from any split if a labelled panel:

- has a median hue outside 195 to 235° (blue) or -28 to 22° (red), when at least 12 px wide;
- is blue, at least 12 px wide, and has more than 10% green-cyan lit pixels;
- shows no team colour inside its own corners, at any size.

### Panels left out of the labels

The sets above were rendered before this was fixed: a lit panel got no label if fewer than two of its corners were
visible or its box was under 5 px, even when its number was easy to read.

Now a panel is labelled if at least half of its window is visible, its box is at least 5 px and it's turned 77° or less.
Every other lit panel in view goes into the truth file's `skipped` list with its visible share. Those that show at least
4 px² are marked `ignore`: a detection there counts neither as right nor as false. `armor-gen check` fails if a lit panel
in view is neither labelled nor listed. `render_armor.py --truth-only` recomputes labels and truth from the seeds without
rendering, which is how we counted the published lists:

| List | Images | With a panel that now gets a label | With one at least a quarter visible, turned 70° or less, 5 px or more | Either |
| --- | --- | --- | --- | --- |
| train (set 6) | 61,212 | 420 (0.7%) | 980 (1.6%) | 1,389 (2.3%) |
| val | 1,413 | 5 (0.4%) | 18 (1.3%) | 23 (1.6%) |
| gate | 1,433 | 7 (0.5%) | 12 (0.8%) | 19 (1.3%) |
| gate-hard | 714 | 9 (1.3%) | 20 (2.8%) | 29 (4.1%) |

About 19% of training and gate images also have an ignored panel of any kind, mostly edge-on slivers. The recomputed
labels match the published ones to the rounding, except in one training image whose recomputed view differs.

## Training

The scripts in `armor-gen/train/` run on each training machine from a `train/` folder inside the work folder that holds
`data/`, `runs/` and `logs/`, next to a copy of `synthetic-v8/aug_v9.py`. `start.sh` copies them there from the
controlling machine and starts a run.

- `train_v5.py` trains one stage. Each stage starts from an epoch of the one before and moves to a larger published set.
  Recipe A starts from the v3 armor weights with strong camera augmentation. Recipe B starts from stock yolo26s-pose, with
  light augmentation and a tighter keypoint loss.
- `val_report.py` scores each epoch by distance, angle, class and colour. `check_data.py` checks a published set first.
- `launch.sh` detaches the run, and `watch.sh` exits at the first event worth a look, such as a crash or low disk space.
- Checkpoint files count from 0, but `results.csv` counts from 1: `epoch6.pt` is epoch 7.

### Stages

Both recipes use AdamW and a 960x544 canvas. The learning rate follows a cosine over the planned epochs; a stage stopped
early never reaches the end value. The other settings are in `train_v5.py`. Batch size is 14 for A and 12 for B.

| Stage | Starts from | Set, training images | Epochs run / planned | Learning rate, start to planned end | Warm-up epochs |
| --- | --- | --- | --- | --- | --- |
| A1 | v3 `best.pt` | 1, 5,127 | 5 / 20 | 5e-4 to 1e-4 | 1.0 |
| A2 | A1 epoch 5 | 2, 9,375 | 11 / 24 | 5e-4 to 1e-4 | 0.3 |
| A3 | A2 epoch 11 | 3, 13,638 | 4 / 12 | 5e-4 to 1e-4 | 0.3 |
| A4 | A3 epoch 4 | 4, 20,271 | 4 / 18 | 5e-4 to 1e-4 | 0.3 |
| A5 | A4 epoch 4 | 5, 29,843 | 8 / 10 | 5e-4 to 1e-4 | 0.3 |
| **A6** | A5 epoch 7 | 6, 61,212 | 4 / 4 | 3e-4 to 3e-6 | 0.1 |
| B1 | stock `yolo26s-pose.pt` | 3, 13,638 | 5 / 12 | 1e-3 to 3e-4 | 1.0 |
| B2 | B1 epoch 5 | 4, 20,271 | 4 / 18 | 1e-3 to 3e-4 | 0.3 |
| B3 | B2 epoch 4 | 5, 29,843 | 9 / 10 | 1e-3 to 3e-4 | 0.3 |
| B4 | B3 epoch 9 | 6, 61,212 | 5 / 5 | 6e-4 to 6e-6 | 0.1 |

- A2 was stopped after epoch 3 and resumed with the sticker clutter of `train_v5.py` added; all later stages have it.
- A6 and B4 turn mosaic off for the last epoch and use `--smooth-lr`.
- SHA-256: v3 `best.pt` `14f751d4b0d73217b2187265b4ba034178972b4972e4514c1ed2738229d04d9f`, `yolo26s-pose.pt`
  `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646`.

## Choosing a model

- `export_onnx.py` writes the static ONNX. Use it instead of a plain export, which can write the raw head without an error.
- `check_export.py` runs the checkpoint and the ONNX on the same images and fails if any detection differs.
- `rank_models.py` scores candidates on each test set and applies the minimums and ranking described at its top.
  The official score takes the output as is; a second table drops the less confident of two boxes with IoU 0.6 or more.

## Results

Scored 2026-12-31 on one machine at confidence 0.45, output as is. Pairs are gate / gate-hard: 2,845 and 2,048 labelled
panels. Real is 136 real frames (207 panels) that were never trained on. Far means under 15 px wide. No model confused red with
blue, except B set 5 epoch 9 once on gate-hard.

| Model | Recall | Precision | Far recall | Class accuracy | Mean corner error, px | Real recall / precision |
| --- | --- | --- | --- | --- | --- | --- |
| A set 5 epoch 7 | 0.925 / 0.938 | 0.985 / 0.986 | 0.904 / 0.934 | 0.962 / 0.951 | 0.80 / 0.56 | 0.990 / 0.995 |
| A set 6 epoch 1 | 0.919 / 0.931 | 0.989 / 0.989 | 0.885 / 0.933 | 0.966 / 0.959 | 0.87 / 0.57 | 0.990 / 0.990 |
| A set 6 epoch 4 | 0.935 / 0.944 | 0.984 / 0.983 | 0.908 / 0.945 | 0.969 / 0.960 | 0.80 / 0.54 | 0.995 / 0.986 |
| B set 5 epoch 9 | 0.908 / 0.931 | 0.981 / 0.975 | 0.889 / 0.923 | 0.964 / 0.964 | 0.65 / 0.51 | 1.000 / 0.986 |
| B set 6 epoch 4 | 0.911 / 0.939 | 0.986 / 0.984 | 0.889 / 0.933 | 0.969 / 0.970 | 0.59 / 0.47 | 1.000 / 0.981 |
| B set 6 epoch 5 | 0.912 / 0.938 | 0.986 / 0.985 | 0.890 / 0.932 | 0.968 / 0.973 | 0.59 / 0.47 | 0.995 / 0.981 |

The minimums are recall 0.909 and precision 0.976 on every set, v4's scores on its own gate, which shows the old panels.
B set 5 epoch 9 misses them. v3 finds almost no LED panels: recall 0.071 on gate-hard and 0.019 on real frames at 0.25.

**Chosen: A set 6 epoch 4 at confidence 0.35**, with the duplicate rule on the robot (IoU 0.6). It has the best recall on both
gates and passes every minimum at 0.35 as is. With duplicates removed:

| Set | Recall | Precision | Class accuracy | Mean corner error, px |
| --- | --- | --- | --- | --- |
| gate | 0.953 | 0.987 | 0.961 | 0.81 |
| gate-hard | 0.963 | 0.984 | 0.954 | 0.55 |
| real | 1.000 | 0.990 | 1.000 | 0.66 |

The same detections, with left-out panels ignored:

| Set | Panels | Recall | Precision as is | Precision, duplicates removed |
| --- | --- | --- | --- | --- |
| gate | 2,845 | 0.953 | 0.989 (was 0.978) | 0.999 (was 0.987) |
| gate-hard | 2,048 | 0.963 | 0.994 (was 0.979) | 0.998 (was 0.984) |
| test | 2,318 | 0.968 | 0.993 (was 0.985) | 1.000 (was 0.992) |
| real | 207 | 1.000 | 0.995 (was 0.986) | 1.000 (was 0.990) |

`test` is 1,419 held-out images of the standard profiles, never used to choose a model. Against the new labels, recall is
0.952 on gate and 0.963 on gate-hard. The colour filter left 67 of 1,500 gate and 86 of 800 gate-hard images out; with
them, recall is 0.942 and 0.950.

It was picked on the gate, gate-hard and real sets, so expect slightly lower numbers in use. Weights and model card:
[trained-models#4](https://github.com/Thornbots/trained-models/pull/4).

## Real test frames

Real frames come from the clips in RoboMaster's official video material for the new panel
([forum post](https://bbs.robomaster.com/wiki/20204847/2320889)): one robot in one room at 2, 3 and 5 m. We don't
republish the frames. The code in [`armor-gen/realtest/`](../armor-gen/realtest) rebuilds them from the 26 clips, named by
colour, number and distance (`b1_2m.mp4`; checksums in `clips.sha256`):

1. `label.py` picks 30 frames per clip, converts HLG to sRGB and fits the LED pattern to every lit panel.
2. `build.py` refines the corners, scales each frame to our camera's panel size at that distance, mirrors the edges where
   the frame is too small, and splits by clip into real-dev and real-final. Frames where the fit failed are dropped,
   automatically or by eye (`drop.txt`).
3. `ignore_candidates.py`, `ignore_ends.py` and `write_ignore.py` mark lit slivers that have no label.

real-dev guided what we added to the training set. real-final is the same robot and room, so it isn't independent.

## Backgrounds

All 20 are from [Poly Haven](https://polyhaven.com), licensed [CC0](https://polyhaven.com/license). Each page is
`https://polyhaven.com/a/<name>`.

- **Training** (`train_all/`): `abandoned_garage`, `abandoned_hall_01`, `aerodynamics_workshop`, `aircraft_workshop_01`,
  `auto_service`, `autoshop_01`, `basement_boxing_ring`, `blender_institute`, `blue_photo_studio`, `crossfit_gym`,
  `gym_01`, `kart_club`, `machine_shop_01`, `newman_lobby`, `poly_haven_studio`, `small_empty_room_1`,
  `university_workshop`.
- **Val and gates** (`val/`): `moon_lab`, `school_hall`, `small_workshop`.

SHA-256 of the files we used: [`backgrounds.sha256`](../armor-gen/config/backgrounds.sha256).
