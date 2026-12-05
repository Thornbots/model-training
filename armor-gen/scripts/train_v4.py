"""Fine-tune yolo26s-pose on armor-gen renders (v9 high-recall trainer, milder
geometry than v3) and export static end2end ONNX at one or more input shapes."""
import argparse
import json
import os
import sys
from pathlib import Path

for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
    os.environ.setdefault(var, '1')

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset

cv2.setNumThreads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'synthetic-v8'))
from aug_v9 import ArmorDomainTransformV9, ArmorPoseDatasetV9HighRec, ArmorPoseTrainerV9HighRec, _patch_black_padding  # noqa: E402


class ArmorPoseDatasetV4(ArmorPoseDatasetV9HighRec):
    """v9 high-recall domain transform with a configurable (milder) vertical stretch."""
    p_vstretch = 0.15
    vstretch_range = (0.70, 0.90)

    def build_transforms(self, hyp):
        transforms = YOLODataset.build_transforms(self, hyp)
        _patch_black_padding(transforms)
        if self.augment:
            transforms.transforms.insert(max(0, len(transforms.transforms) - 4), ArmorDomainTransformV9(
                p_panel_degrade=self.panel_degrade_p, allow_dark_invert=self.allow_dark_invert,
                p_vstretch=self.p_vstretch, vstretch_range=self.vstretch_range))
        return transforms


class ArmorPoseTrainerV4(ArmorPoseTrainerV9HighRec):
    dataset_cls = ArmorPoseDatasetV4


def export_and_verify(pt_path: Path, shape: tuple[int, int]) -> dict:
    """Static end2end ONNX, input images [1,3,H,W], output0 [1,300,18]; renamed best_HxW.onnx."""
    h, w = shape
    exported = Path(YOLO(str(pt_path)).export(format='onnx', imgsz=[h, w], dynamic=False, nms=False,
                                             agnostic_nms=True, simplify=True, batch=1))
    target = pt_path.with_name(f'{pt_path.stem}_{h}x{w}.onnx')
    exported.replace(target)
    onnx.checker.check_model(onnx.load(str(target)))
    sess = ort.InferenceSession(str(target), providers=['CPUExecutionProvider'])
    (inp,), (out,) = sess.get_inputs(), sess.get_outputs()
    assert inp.name == 'images' and list(inp.shape) == [1, 3, h, w], inp
    assert out.name == 'output0' and list(out.shape) == [1, 300, 18], out
    y = sess.run(['output0'], {'images': np.zeros((1, 3, h, w), np.float32)})[0]
    assert y.shape == (1, 300, 18), y.shape
    return {'onnx': str(target), 'input': list(inp.shape), 'output0': list(out.shape)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights')
    p.add_argument('--data')
    p.add_argument('--project')
    p.add_argument('--name')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--imgsz', type=int, default=960)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--device', default='mps')
    p.add_argument('--optimizer', default='AdamW')
    p.add_argument('--lr0', type=float, default=0.0008)
    p.add_argument('--lrf', type=float, default=0.01)
    p.add_argument('--warmup-epochs', type=float, default=1.0)
    p.add_argument('--mosaic', type=float, default=0.75)
    p.add_argument('--close-mosaic', type=int, default=8)
    p.add_argument('--fliplr', type=float, default=0.0)
    p.add_argument('--erasing', type=float, default=0.08)
    p.add_argument('--scale', type=float, default=0.6)
    p.add_argument('--degrees', type=float, default=5.0)
    p.add_argument('--shear', type=float, default=2.0)
    p.add_argument('--perspective', type=float, default=0.0004)
    p.add_argument('--vstretch-p', type=float, default=0.15)
    p.add_argument('--vstretch-min', type=float, default=0.70)
    p.add_argument('--cls', type=float, default=0.5)
    p.add_argument('--box', type=float, default=7.5)
    p.add_argument('--pose', type=float, default=12.0)
    p.add_argument('--save-period', type=int, default=5)
    p.add_argument('--resume', type=Path, help='last.pt to resume')
    p.add_argument('--export-only', type=Path)
    p.add_argument('--export-shapes', nargs='+', default=['544x960', '960x960'])
    a = p.parse_args()
    shapes = [tuple(int(v) for v in s.split('x')) for s in a.export_shapes]

    if a.export_only:
        results = []
        for shape in shapes:
            try:
                results.append(export_and_verify(a.export_only, shape))
            except Exception as exc:  # report and continue with the next shape
                results.append({'shape': list(shape), 'error': repr(exc)})
        (a.export_only.parent / 'onnx_verify.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(results, indent=2))
        return

    import albumentations as A
    ArmorPoseDatasetV4.p_vstretch = a.vstretch_p
    ArmorPoseDatasetV4.vstretch_range = (a.vstretch_min, 0.90)
    torch.set_num_threads(4)
    if a.resume:
        YOLO(str(a.resume)).train(resume=True, trainer=ArmorPoseTrainerV4)
        return
    # RealSense-style photometric augmentations as v3's --realsense-albu.
    albu = [
        A.MotionBlur(blur_limit=(3, 9), p=0.25),
        A.ISONoise(color_shift=(0.01, 0.04), intensity=(0.08, 0.30), p=0.25),
        A.GaussNoise(std_range=(0.01, 0.04), p=0.20),
        A.RandomBrightnessContrast(brightness_limit=(-0.38, 0.35), contrast_limit=(-0.30, 0.30), p=0.45),
        A.GaussianBlur(blur_limit=(3, 5), p=0.15),
    ]
    YOLO(a.weights).train(
        trainer=ArmorPoseTrainerV4, data=a.data, project=a.project, name=a.name, exist_ok=True,
        epochs=a.epochs, patience=a.patience, batch=a.batch, imgsz=a.imgsz, workers=a.workers, device=a.device,
        cache=False, save_period=a.save_period, cos_lr=True, rect=False, optimizer=a.optimizer,
        lr0=a.lr0, lrf=a.lrf, warmup_epochs=a.warmup_epochs, mosaic=a.mosaic, close_mosaic=a.close_mosaic,
        degrees=a.degrees, translate=0.16, scale=a.scale, shear=a.shear, perspective=a.perspective,
        hsv_h=0.025, hsv_s=0.55, hsv_v=0.45, fliplr=a.fliplr, erasing=a.erasing, auto_augment=None,
        box=a.box, cls=a.cls, pose=a.pose, kobj=1.0, augmentations=albu, plots=True, verbose=True,
    )


if __name__ == '__main__':
    main()
