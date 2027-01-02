# Training on AMD cards

[`train_amd.py`](../armor-gen/train/train_amd.py) runs [`train_v5.py`](../armor-gen/train/train_v5.py) unchanged on an
AMD card, with the settings that card needs. It takes the same arguments. We've tested two cards, one at a time:

| | RX 6600 series, 8 GB | RX 9060 XT, 16 GB |
| --- | --- | --- |
| Chip | gfx1032, run as gfx1030 | gfx1200 |
| Pictures/s at batch 12, ROCm 10.2 | 30 | 54 |
| Pictures/s at batch 12, ROCm 7.2 | 27 | 35 |
| On [AMD's supported list](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html) | no | yes |

An RTX 2060 does about 57 pictures/s in the same test. Full rounds on the RX 9060 XT averaged 52.

Batch 16 gave only about 4% more on the 8 GB card (31 pictures/s). Batch 18 ran out of memory there with ROCm 7.2. We
haven't measured larger batches on the 16 GB card.

## Setup

We used Linux with its own kernel driver and installed no AMD driver or system ROCm. Your user needs read and write
access to `/dev/kfd` and `/dev/dri/renderD*`, usually through the `render` group.

[`amd/`](../armor-gen/train/amd) installs Python 3.12, torch 2.16.0 and the ROCm 10.2 libraries into one folder, without
sudo. It checks every download against a saved checksum and needs 80 GB free during setup. Delete the folder to undo it.

```bash
cp -r armor-gen/train/amd ~/amd-train
bash ~/amd-train/install.sh gfx1200                                 # gfx1030 for the RX 6600 series

cd armor-gen/train
~/amd-train/run.sh check_amd.py WEIGHTS.pt --batch 12               # compares each kind of convolution with the CPU; stop if it reports WRONG
~/amd-train/run.sh train_amd.py --root WORK --batch 12 ...          # the same arguments as train_v5.py
```

- Don't install these wheels with plain `pip install`: torch asks for a `rocm` package that isn't on PyPI.
  `install.sh` installs them with `--no-deps`.
- The first batches of a new size can take a minute or two while AMD's library compiles kernels. It looks like a hang.
- Look for `AMP: checks passed` in the log. If they fail, Ultralytics only logs it and trains in 32-bit, which is
  much slower.
- If you cap the RAM, leave room for validation: it starts twice as many workers again. With 4 workers, training
  finished under a 10 GB cap, but the second validation of `best.pt` at the end was killed by it.

## What the launcher changes

| Build | Card | Change | Why |
| --- | --- | --- | --- |
| All | All | `HSA_ENABLE_SDMA=0` | The copy engine can [corrupt or crash copies](https://github.com/ROCm/rocm-systems/issues/16406) on RX 6000 cards. We keep it off on both cards and haven't tested the RX 9060 XT with it on |
| All | All | Leaves `expandable_segments` off | A [report on the RX 9060 XT](https://github.com/ROCm/rocm-libraries/issues/18399) has wrong results with it on ROCm 10.2 |
| ROCm 10.2 or newer | All | PyTorch's own depthwise kernels | AMD's are right but slower: 28 against 30 pictures/s on the RX 6600 |
| Older | RX 6000 | PyTorch's own batch norm | AMD's doesn't compile with the files in the ROCm 7.2 wheel |
| Older | RX 9000 | Grouped convolutions in 32-bit | In 16-bit, ROCm 7.2 [doesn't write part of the output](https://github.com/ROCm/rocm-libraries/issues/4998) |

Run `check_amd.py` again after changing the torch build.

## What we checked

- **Against the CPU, ROCm 10.2 on the RX 9060 XT:** all 59 kinds of convolution in our model match, with a worst relative
  error of 0.000012 in 32-bit and 0.001 in 16-bit.
- **Against NVIDIA, ROCm 10.2 on the RX 9060 XT:** over the same 320 batches, the loss differed by 0.19% in the median and
  3.1% at worst. Averages over 50 batches stayed within 0.2%.
- **Endurance:** the RX 9060 XT trained seven rounds overnight, about 1.5 million pictures, with no card fault.
- **Full round with ROCm 7.2:** box mAP50-95 was 0.8477 on the RX 9060 XT and 0.8493 on an RTX 1000 Ada, and corner
  mAP50-95 was 0.9752 and 0.9751. That's one run on each.
- **Not checked:** several cards at once, NVIDIA and AMD cards in one run, or a full round with ROCm 10.2 on the RX 6600.
