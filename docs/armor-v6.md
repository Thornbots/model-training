# Armor v6: one model for old stickers and LED panels

**Training is still running. There are no final scores, and the plan can change.** No gate has been opened for the model
in training, and the final real photos have not been scored with any v6 model.

v6 reads the pre-2027 panel (a printed number between two light bars) and the [2027 LED panel](armor-v5.md). The settings
are recorded in [armor-v6-mixed.yaml](../configs/armor-v6-mixed.yaml).

- **Classes:** eight, as in v5. The old 2 shares a slot with the LED 4, the old sentry with the LED 7.
- **Corners:** the four light bar ends, 0.131 × 0.055 m apart. LED panels are labelled where those ends would be, so the
  robot needs one panel size. See [Old panels beside LED ones](../armor-gen/README.md#old-panels-beside-led-ones).
- **Input on the robot:** 960x544 (width x height), `[1,3,544,960]`. A 960x960 file, `[1,3,960,960]`, is the backup. Both
  give `[1,300,18]`, as v5 does. A 16:9 camera image has the same scale in both; only the black rows above and below
  differ, 2 or 210.
- **Training** already uses 960x544 pictures. The scores in this document so far are from 960x960 files. The final pass
  or fail and the confidence come from the 960x544 file.

## Data

All training images are rendered. Old panels use [`armor-v6-stickers.toml`](../armor-gen/config/armor-v6-stickers.toml),
LED panels are v5's images with moved corners.

| Set | Old images | LED images | Total |
| --- | --- | --- | --- |
| Set 1 | 16,420 | 14,686 | 31,106 |
| Set 2 | 55,997 | 57,732 | 113,729 |

Set 2, training images per split after filtering. Seeds and planned counts are in the two config files.

| Old, first round | Images | Old, second round | Images | LED | Images |
| --- | --- | --- | --- | --- | --- |
| `old_std` | 2,823 | `old2_std` | 3,706 | `std` + `x_std` | 13,338 |
| `old_bright` | 1,593 | `old2_bright` | 2,819 | `bright` | 2,282 |
| `old_hard` | 1,572 | `old2_hard` | 2,772 | `hard` | 2,294 |
| `old_bright_hard` | 1,596 | `old2_bright_hard` | 2,800 | `bright_hard` | 2,273 |
| `old_neg` | 981 | `old2_neg` | 977 | `neg` | 1,287 |
| `old_far` | 1,652 | `old2_far` | 3,882 | `x_far` | 2,719 |
| `old_steep` | 1,441 | `old2_steep` | 4,692 | `x_steep` | 2,407 |
| `old_confuse` | 1,122 | `old2_confuse` | 928 | `x_confuse` | 2,200 |
| `old_match_hard` | 3,000 | `old2_match_hard` | 5,988 | `x_match_hard` | 22,196 |
| `old_objects` | 396 | `old2_read` | 7,819 | `x_fours` | 4,357 |
| | | `old2_threes` | 1,938 | `x_objects` + `x_objects_bright` | 2,379 |
| | | `old2_signs` | 1,500 | | |

- `old2_read` turns panels at 2.5 to 6 m, `old2_threes` shows more 3s, and `old2_signs` puts unlabelled screens and red
  signs by the wall.
- Images with a panel nearer than 0.4 m are left out.
- Some rooms had two floors at the same height, which rendered black. `render_armor.py` is fixed; `--drop-black-floors`
  removes the scenes made before that (1,404 LED and 1,172 old images).

[`build_v6_set.py`](../armor-gen/scripts/build_v6_set.py) builds both sets:

```
# Set 1: LED corners relabelled first with render_armor.py --truth-only --corners bars
build_v6_set.py set1 --old chunks --led led-train.txt --led-labels bars --led-val led-val.txt \
  --led-val-hard led-val-hard.txt --near-share 0.01
# Set 2: set 1's old images, the second round's chunks and v5's whole training list
build_v6_set.py set2 --old set1-old-train.txt --old chunks2 --led v5-set6-train.txt --skip unlabelled-led.txt \
  --drop-black-floors --check-from set1
```

### Held-out images

None of these are trained on.

| Use | Old panels | LED panels |
| --- | --- | --- |
| Check, scored during training | `old_val` 800 (seed 5106), `old_val_hard` 400 (5206), five `old_test_*` splits 1,500 (5300 to 5304), 1,772 real photos | `val` 1,408 (4106), `val_hard` 706 (4206) |
| Gate | `old_gate` 1,500 (4107), `old_gate_hard` 800 (5207) | `gate` 1,500 (4107), `gate_hard` 800 (4207) |
| Final | 762 real photos from other places | 1,419 test renders, real frames from the 2027 video |

- The old test splits became check sets, so they no longer count as an untouched test.
- The first stage's four epochs were scored on the gates, and once more for the 16-bit check. They will be
  opened once more, for the final model.
- The real photos and the lists about them are not in this repository.

## Training

[`train_v5.py`](../armor-gen/train/train_v5.py), recipe A, batch 14, AdamW, seed 0.

| Stage | Starts from | Set | Epochs run / planned | Learning rate, start to planned end | Class loss weight | Mosaic off for the last |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | v5 | 1 | 4 / 4 | 3e-4 to 3e-6 | 0.5 | 1 |
| 2 | stage 1 epoch 4 | 2 | 1 / 18 | 5e-4 to 5e-6 | 1.0 | 2 |
| 3 | stage 2 epoch 1 | 2 | running / 14 | 5e-4 to 5e-6 | 1.0 | 2 |

Stage 1 epoch 4 is the fallback model. Each stage starts a new optimiser from the weights only.

```
W="--root WORK --run A --batch 14 --workers 4 --lrf 0.01 --smooth-lr"
train_v5.py $W --stage 1 --weights v5.pt --data WORK/data/set1/data.yaml --epochs 4 --close-mosaic 1 \
  --set lr0=0.0003 warmup_epochs=0.1
train_v5.py $W --stage 2 --weights stage1-epoch4.pt --data WORK/data/set2/data.yaml --epochs 18 --close-mosaic 2 \
  --set lr0=0.0005 warmup_epochs=0.1 cls=1.0
train_v5.py $W --stage 3 --weights stage2-epoch1.pt --data WORK/data/set2/data.yaml --epochs 14 --close-mosaic 2 \
  --set lr0=0.0005 warmup_epochs=0.1 cls=1.0
```

Stage 3 uses today's script, which keeps layer 22 in 32-bit by default (`--fp32-layers 22`). Stages 1 and 2 ran before
that option existed.

### Why stage 2 stopped

Stage 2's losses became NaN in epoch 2, and again after each automatic restart from epoch 1. Replaying the steps showed
an overflow: with 16-bit mixed precision, a convolution in layer 22 (`model.22.cv2`) reached 65,535, and 16-bit numbers
end at 65,504. Stage 3 runs that layer in 32-bit. Training now also stops at the first NaN or infinite loss, after five
infinite gradients in a row, or if the loss jumps to 2.5 times its average. It saves every 15 minutes inside an epoch.

The exported model merges the layer's normalisation into the convolution, so the peak disappears. Still,
[`check_fp16.py`](../armor-gen/scripts/check_fp16.py) must pass before publishing.

### Seven short tests

One epoch each from stage 1 epoch 4, on set 1 at learning rate 2e-4, to choose the recipe for set 2. Scored on the
rendered check sets at the confidence where precision reaches the control's (0.982 old, 0.996 LED).

| Test | Change | Old recall | Old class | Old class, 12 to 16 px | LED recall | LED class |
| --- | --- | --- | --- | --- | --- | --- |
| `ctl` | none | 0.921 | 0.885 | 0.799 | 0.974 | 0.936 |
| **`cls1`** | class loss weight 1.0 instead of 0.5 | 0.923 | 0.888 | 0.810 | 0.972 | 0.938 |
| `unread` | no class loss on panels too small to read | 0.918 | 0.880 | 0.802 | 0.975 | 0.938 |
| `small` | `unread`, and double class loss on small readable panels | 0.918 | 0.884 | 0.801 | 0.975 | 0.939 |
| `sharp` | no added blur, less zoom | 0.919 | 0.887 | 0.821 | 0.967 | 0.944 |
| `comb` | `cls1` and `sharp` | 0.921 | 0.890 | 0.823 | 0.968 | 0.946 |
| `clssmall` | `cls1`, and double class loss on small panels | 0.909 | 0.901 | 0.827 | 0.969 | 0.944 |

Most differences are inside their uncertainty. `cls1` was chosen because it lost nothing measurable on old, LED or real
images. `comb` lowered the class accuracy on real photos, and `clssmall` lost recall.

## Scoring

[`score_v6.py`](../armor-gen/scripts/score_v6.py) does all of it from cached detections:

- **One detection per panel:** boxes with IoU over 0.6 count once, as on the robot. A detection matches a label at IoU 0.5,
  or 0.3 on real photos, whose labels were drawn by hand.
- **Recall** is the share of labels found, **precision** the share of detections that are panels, **class** the share of
  found panels with the right number and colour.
- **Left-out panels** (too hidden or turned to label) count neither way.
- **Real photos get three precisions:** all false detections; without lettered wall tiles and real panels that nobody
  labelled; also without broadcast graphics and base armour. The false detections were sorted by eye.
- **Uncertainty** comes from drawing whole scenes again 1,000 times, since the four views of a scene are alike.
- **Confidence:** the highest of 0.25, 0.30, 0.35, 0.40 and 0.50 that keeps recall at 0.945 or more on the old check sets,
  or 0.25 if none does. It is fixed before the gates are opened. Until then it is 0.25.

```
score_v6.py detect model.onnx detections/new_gate.npz gate.txt
score_v6.py set detections/new_gate.npz sets/led/gate
score_v6.py compare base.npz new.npz --old old_val old_val_hard --led val val_hard --real real-old
score_v6.py accept ../config/armor-v6-limits.json sets detections new
```

## Targets

[`armor-v6-limits.json`](../armor-gen/config/armor-v6-limits.json) holds them for `accept`.

| Set | Recall | Precision | Class |
| --- | --- | --- | --- |
| `old_gate` | 0.94, and above v3 | 0.976, and above v3 | 0.95, also for panels 16 px and wider, and above v3 |
| `old_gate_hard` | above v3 | above v3 | above v3 |
| LED `gate`, `gate_hard`, test and real frames | v5 minus 0.01 | v5 minus 0.01 | v5 minus 0.01 |
| Final real old photos | above v3 | not below v3 | above v3 |

No red panel may be read as blue, or the other way round. The 16-bit check must pass.

v3 and v5 are scored at the size each was released in: 832x832 and 960x960. v3 is the comparison for old panels. v4 is
not compared: its weights were not at hand when this started.
