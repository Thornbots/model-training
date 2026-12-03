"""Independently project camera-frame ground truth and verify YOLO pose labels and non-blank panel policy."""
import argparse
import json
import math
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('dataset', type=Path)
args = parser.parse_args()
checked = 0
images = sorted((args.dataset / 'truth').glob('*.json'))
assert images, 'No ground-truth sidecars found'
for path in images:
    truth = json.loads(path.read_text())
    width, height = truth['width'], truth['height']
    focal = width / (2 * math.tan(math.radians(truth['hfov_degrees']) / 2))
    lines = [l for l in (args.dataset / 'labels' / (path.stem + '.txt')).read_text().splitlines() if l.strip()]
    assert len(lines) == len(truth['panels']), path
    for line, panel in zip(lines, truth['panels']):
        assert panel.get('face') != 'blank', f'{path}: blank panel must never be labelled!'
        assert not panel.get('large', False), f'{path}: wide panel must never appear!'
        if 'identity' in panel:
            assert panel['identity'] in (0, 1, 2, 3), f'{path}: invalid identity {panel["identity"]}'
        assert sum(v > 0 for v in panel['visibility']) >= 2, f'{path}: <2 visible corners!'
        fields = list(map(float, line.split()))
        assert len(fields) == 17 and int(fields[0]) == panel['class_id'], path
        for i, (x, y, z) in enumerate(panel['keypoints_camera']):
            assert z > 0, path
            lx, ly, visibility = fields[5 + 3 * i:8 + 3 * i]
            assert visibility == panel['visibility'][i], path
            if visibility > 0:
                px, py = width / 2 + focal * x / z, height / 2 + focal * y / z
                error = math.hypot(px - lx * width, py - ly * height)
                assert error <= 0.5, f'{path}: keypoint {i}: {error:.3f} px'
            else:
                assert 0.0 <= lx <= 1.0 and 0.0 <= ly <= 1.0, path
            checked += 1
print(f'Checked {len(images)} images, {checked // 4} panels, {checked} keypoints: all valid within 0.5 px (0 blank labels)')
