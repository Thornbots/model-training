"""Train yolo26s-pose with v9 domain-closing augmentations, black letterbox padding, and true agnostic_nms ONNX export."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('OPENCV_FOR_THREADS_NUM', '1')

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO

cv2.setNumThreads(1)

from aug_v9 import ArmorPoseTrainerV9, ArmorPoseTrainerV9HighRec


def export_and_verify(pt_path: Path, imgsz: int = 640, agnostic_nms: bool = True) -> dict:
    model = YOLO(str(pt_path))
    exported = Path(
        model.export(
            format='onnx',
            imgsz=imgsz,
            dynamic=False,
            nms=False,
            agnostic_nms=agnostic_nms,
            simplify=True,
            batch=1,
        )
    )
    m = onnx.load(str(exported))
    onnx.checker.check_model(m)

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get('ORT_INTRA_OP_THREADS', '4'))
    sess = ort.InferenceSession(str(exported), sess_options=so, providers=['CPUExecutionProvider'])
    inputs, outputs = sess.get_inputs(), sess.get_outputs()
    assert len(inputs) == 1 and inputs[0].name == 'images' and list(inputs[0].shape) == [1, 3, imgsz, imgsz], inputs
    assert len(outputs) == 1 and outputs[0].name == 'output0' and list(outputs[0].shape) == [1, 300, 18], outputs
    out = sess.run(['output0'], {'images': np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)})[0]
    assert tuple(out.shape) == (1, 300, 18), out.shape
    return {
        'pt_path': str(pt_path),
        'onnx_path': str(exported),
        'agnostic_nms': agnostic_nms,
        'input': [inputs[0].name, list(inputs[0].shape)],
        'output': [outputs[0].name, list(outputs[0].shape)],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=str, default='/Users/blaise/ros2_ws/scratch/armor-synthetic-v3/yolo26s-pose.pt')
    p.add_argument('--data', type=str, required=True)
    p.add_argument('--project', type=str, default='/Users/blaise/ros2_ws/scratch/armor-jobs/runs')
    p.add_argument('--name', type=str, required=True)
    p.add_argument('--epochs', type=int, default=24)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--main-threads', type=int, default=4)
    p.add_argument('--device', type=str, default='mps')
    p.add_argument('--cache', type=str, default='false')
    p.add_argument('--save-period', type=int, default=4)
    p.add_argument('--patience', type=int, default=25)
    p.add_argument('--cls', type=float, default=0.55)
    p.add_argument('--box', type=float, default=8.0)
    p.add_argument('--pose', type=float, default=12.0)
    p.add_argument('--scale', type=float, default=0.55)
    p.add_argument('--degrees', type=float, default=10.0)
    p.add_argument('--hsv-h', type=float, default=0.025)
    p.add_argument('--hsv-s', type=float, default=0.55)
    p.add_argument('--hsv-v', type=float, default=0.45)
    p.add_argument('--fliplr', type=float, default=0.0)
    p.add_argument('--erasing', type=float, default=0.05)
    p.add_argument('--lr0', type=float, default=0.01)
    p.add_argument('--lrf', type=float, default=0.01)
    p.add_argument('--warmup-epochs', type=float, default=2.0)
    p.add_argument('--mosaic', type=float, default=0.5)
    p.add_argument('--close-mosaic', type=int, default=6)
    p.add_argument('--optimizer', type=str, default='auto')
    p.add_argument('--auto-augment', type=str, default='none')
    p.add_argument('--realsense-albu', action='store_true', default=False)
    p.add_argument('--agnostic-nms', action='store_true', default=True)
    p.add_argument('--no-agnostic-nms', dest='agnostic_nms', action='store_false')
    p.add_argument('--trainer', choices=['v9', 'v9_highrec'], default='v9')
    p.add_argument('--panel-degrade-p', type=float, default=None)
    p.add_argument('--step-sleep-ms', type=float, default=0.0)
    p.add_argument('--exist-ok', action='store_true', default=True)
    p.add_argument('--resume', action='store_true', default=False)
    p.add_argument('--export-only', type=str, default=None)
    a = p.parse_args()

    if a.panel_degrade_p is not None:
        os.environ['PANEL_DEGRADE_P'] = str(a.panel_degrade_p)
    torch.set_num_threads(a.main_threads)
    cache_val = False if a.cache.lower() == 'false' else (True if a.cache.lower() == 'true' else a.cache)
    trainer_cls = ArmorPoseTrainerV9HighRec if a.trainer == 'v9_highrec' else ArmorPoseTrainerV9

    if a.export_only:
        info = export_and_verify(Path(a.export_only), imgsz=a.imgsz, agnostic_nms=a.agnostic_nms)
        print('[train_v9] Exported:', json.dumps(info))
        return

    model = YOLO(a.weights)
    if a.step_sleep_ms > 0:
        sleep_s = a.step_sleep_ms / 1000.0
        model.add_callback('on_train_batch_end', lambda trainer: time.sleep(sleep_s))
    if a.resume:
        results = model.train(resume=True, trainer=trainer_cls)
    else:
        auto_aug = None if (a.auto_augment is None or a.auto_augment.lower() == 'none') else a.auto_augment
        train_kwargs = dict(
            trainer=trainer_cls,
            data=a.data,
            project=a.project,
            name=a.name,
            epochs=a.epochs,
            batch=a.batch,
            imgsz=a.imgsz,
            workers=a.workers,
            device=a.device,
            cache=cache_val,
            save_period=a.save_period,
            patience=a.patience,
            cos_lr=True,
            rect=False,
            optimizer=a.optimizer,
            auto_augment=auto_aug,
            lr0=a.lr0,
            lrf=a.lrf,
            warmup_epochs=a.warmup_epochs,
            mosaic=a.mosaic,
            close_mosaic=a.close_mosaic,
            degrees=a.degrees,
            translate=0.16,
            scale=a.scale,
            perspective=0.0008,
            hsv_h=a.hsv_h,
            hsv_s=a.hsv_s,
            hsv_v=a.hsv_v,
            fliplr=a.fliplr,
            erasing=a.erasing,
            box=a.box,
            cls=a.cls,
            pose=a.pose,
            kobj=1.0,
            exist_ok=a.exist_ok,
            plots=True,
            verbose=True,
        )
        if a.realsense_albu:
            import albumentations as A
            albu_transforms = [
                A.MotionBlur(blur_limit=(3, 9), p=0.25),
                A.ISONoise(color_shift=(0.01, 0.04), intensity=(0.08, 0.30), p=0.25),
                A.GaussNoise(std_range=(0.01, 0.04), p=0.20),
                A.RandomBrightnessContrast(brightness_limit=(-0.38, 0.35), contrast_limit=(-0.30, 0.30), p=0.45),
                A.GaussianBlur(blur_limit=(3, 5), p=0.15),
            ]
            for t in albu_transforms:
                A.to_dict(t)
            train_kwargs['augmentations'] = albu_transforms
            train_kwargs['perspective'] = 0.0012
            train_kwargs['shear'] = 8.0
        results = model.train(**train_kwargs)
    save_dir = Path(results.save_dir)
    best_pt = save_dir / 'weights' / 'best.pt'
    info = export_and_verify(best_pt, imgsz=a.imgsz, agnostic_nms=a.agnostic_nms)
    (save_dir / 'onnx_verify.json').write_text(json.dumps(info, indent=2) + '\n')
    print('[train_v9] Done:', json.dumps(info))


if __name__ == '__main__':
    main()
