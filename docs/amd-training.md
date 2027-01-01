# Training on AMD cards

[`train_amd.py`](../armor-gen/train/train_amd.py) runs [`train_v5.py`](../armor-gen/train/train_v5.py) unchanged on an
AMD card, with the workarounds that card needs. It takes the same arguments. We've tested two cards, one at a time:

| | RX 6600 series, 8 GB | RX 9060 XT, 16 GB |
| --- | --- | --- |
| Chip | gfx1032, run as gfx1030 | gfx1200 |
| Speed at batch 12 | about 22 pictures/s | about 34 pictures/s |
| Card memory used at batch 12 | 5.5 GB | 6.1 GB |
| On [AMD's supported list](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html) | no | yes |

On the 8 GB card, batch 16 fits but slowed down sharply after 54 batches, and batch 18 runs out of memory. We haven't
tried larger batches on the 16 GB card. An RTX 1000 Ada does about 34 pictures/s on the same kind of run.

## Setup

We used Ubuntu 26.04 with its own kernel driver and installed no AMD driver or system ROCm. Your user needs read and write
access to `/dev/kfd` and `/dev/dri/renderD*`, usually through the `render` group.

```bash
python3.12 -m venv ~/venvs/armor-amd && . ~/venvs/armor-amd/bin/activate
pip install --index-url https://download.pytorch.org/whl/rocm7.2 torch==2.11.0+rocm7.2 torchvision==0.26.0+rocm7.2
pip install ultralytics==8.4.220 albumentations==2.0.8 'onnx>=1.17' 'onnxruntime>=1.20' 'onnxslim>=0.1.80' pyyaml

export HSA_OVERRIDE_GFX_VERSION=10.3.0   # RX 6600 series only; never on the RX 9060 XT
cd armor-gen/train
python check_amd.py WEIGHTS.pt           # compares each kind of convolution with the CPU; stop if it reports WRONG
python train_amd.py --root WORK ...      # the same arguments as train_v5.py
```

- The first batches of a new size can take a minute or two while AMD's library compiles kernels. It looks like a hang.
- Look for `AMP: checks passed` in the log. If they fail, Ultralytics only logs it and trains in 32-bit, which
  was about three times slower on the RX 9060 XT.
- With 5 workers and 128,000 pictures, training settles near 5 GB of RAM. Validation starts twice as many workers again,
  and then passed a 7 GB limit.

## Workarounds

| Card | What the launcher does | Why |
| --- | --- | --- |
| All | `HSA_ENABLE_SDMA=0` | The copy engine can [corrupt or crash copies](https://github.com/ROCm/rocm-systems/issues/16406) on RX 6000 cards. We keep it off on both cards and haven't tested the RX 9060 XT with it on |
| All | Leaves `expandable_segments` off | A [report on the RX 9060 XT](https://github.com/ROCm/rocm-libraries/issues/18399) has wrong results with it on ROCm 10.2. The RX 6600 passed our checks with it on |
| RX 6000 | PyTorch's own batch norm | AMD's doesn't compile with the files in this wheel |
| RX 9000 | Grouped convolutions in 32-bit | In 16-bit, [part of the output isn't written](https://github.com/ROCm/rocm-libraries/issues/4998). AMD has fixed it, but not in this build |

After changing the torch build, run `check_amd.py --stock`. If it passes on an RX 9000 card, that card no longer needs
the 32-bit workaround.

## What we checked

- **Against the CPU:** the same detections on 24 pictures, with 16-bit corners within 0.26 px. In 32-bit, the training
  loss matched to 0.0001% and the combined gradients to 0.002%.
- **Against NVIDIA:** one full round of the same training gave a box mAP50-95 of 0.8477 on the RX 9060 XT and 0.8493 on
  an RTX 1000 Ada, and a corner mAP50-95 of 0.9752 and 0.9751. That's one run on each.
- **Not checked:** a newer ROCm build, several cards at once, or NVIDIA and AMD cards in one run.
