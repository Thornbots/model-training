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

Config: [`armor_v5.toml`](../armor-gen/config/armor_v5.toml); steps: [`run_armor_v5.sh`](../armor-gen/run_armor_v5.sh).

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

## Training

The scripts in `armor-gen/train/` run on each training machine from `~/scratch/armor-v5/train/`, next to a copy of
`synthetic-v8/aug_v9.py`. `start.sh` copies them from the same folder on the controlling machine and starts a run there.

- `train_v5.py` trains one stage. Each stage starts from an epoch of the one before and moves to a larger published set.
  Recipe A starts from the v3 armor weights with strong camera augmentation. Recipe B starts from stock yolo26s-pose, with
  light augmentation and a tighter keypoint loss.
- `val_report.py` scores each epoch by distance, angle, class and colour. `check_data.py` checks a published set first.
- `launch.sh` detaches the run, and `watch.sh` exits at the first event worth a look, such as a crash or low disk space.
- Checkpoint files count from 0, but `results.csv` counts from 1: `epoch6.pt` is epoch 7.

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

It was picked on these same sets, so expect slightly lower numbers in use. Weights and model card:
[trained-models#4](https://github.com/Thornbots/trained-models/pull/4).
