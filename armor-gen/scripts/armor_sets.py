"""Which rendered images may be trained on. Test scenes are fixed by seed before any
rendering, so a set published from part of the data can never contain one."""
import random

BASE_TRAIN = ('std', 'bright', 'hard', 'bright_hard', 'neg')
# split: (images, test images); whole scenes of VPS views.
TEST_TAKE = {'std': (3000, 332), 'bright': (3000, 332), 'hard': (3000, 332), 'bright_hard': (3000, 336), 'neg': (1500, 168)}
VPS = 4
SEED = 20261203
NAMES = ['blue_1', 'blue_4', 'blue_3', 'blue_7', 'red_1', 'red_4', 'red_3', 'red_7']


def _test_scenes():
    rng = random.Random(SEED)
    out = {}
    for name, (total, n_test) in TEST_TAKE.items():
        scenes = list(range(total // VPS))
        rng.shuffle(scenes)
        out[name] = frozenset(scenes[:n_test // VPS])
    return out


TEST_SCENES = _test_scenes()


def is_test(split: str, index: int) -> bool:
    return index // VPS in TEST_SCENES.get(split.rpartition('/')[2], ())


def role(split: str, index: int) -> str:
    """train, val, val_hard, val_objects, val_objects_bright, test, gate or gate_hard. A split may have a folder prefix ("b/std")."""
    split = split.rpartition('/')[2]
    if split in BASE_TRAIN:
        return 'test' if is_test(split, index) else 'train'
    return 'train' if split.startswith('x_') else split


def trainable(split: str, index: int) -> bool:
    return role(split, index) in ('train', 'val', 'val_hard', 'val_objects', 'val_objects_bright')
