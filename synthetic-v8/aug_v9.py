"""v9 domain-closing augmentations: black (0,0,0) letterbox/border, overexposure, inner-sticker degrade."""
import os
import random
from typing import Any

import cv2
import numpy as np
from ultralytics.data.augment import Compose, LetterBox, Mosaic, RandomPerspective
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.utils import colorstr
from ultralytics.utils.ops import xyxy2xywh


class BlackLetterBox(LetterBox):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["padding_value"] = 0
        super().__init__(*args, **kwargs)


class BlackRandomPerspective(RandomPerspective):
    def apply_image(self, labels: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        img = labels["img"]
        M = params["M"]
        size = params["size"]
        if self.perspective:
            img = cv2.warpPerspective(img, M, dsize=size, borderValue=(0, 0, 0, 0))
        else:
            img = cv2.warpAffine(img, M[:2], dsize=size, borderValue=(0, 0, 0, 0))
        if img.ndim == 2:
            img = img[..., None]
        labels["img"] = img
        labels["resized_shape"] = img.shape[:2]
        return labels


class BlackMosaic(Mosaic):
    def apply_image(self, labels: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        layout = params["layout"]
        if self.n == 4:
            img4 = np.zeros((self.imgsz * 2, self.imgsz * 2, labels["img"].shape[2]), dtype=np.uint8)
            for item in layout:
                img = item["labels_patch"]["img"]
                x1a, y1a, x2a, y2a = item["x1a"], item["y1a"], item["x2a"], item["y2a"]
                x1b, y1b, x2b, y2b = item["x1b"], item["y1b"], item["x2b"], item["y2b"]
                img4[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            labels["img"] = img4
        elif self.n == 9:
            img9 = np.zeros((self.imgsz * 3, self.imgsz * 3, labels["img"].shape[2]), dtype=np.uint8)
            for item in layout:
                img = item["labels_patch"]["img"]
                x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]
                padw, padh = item["padw"], item["padh"]
                x1b, y1b = x1 - padw, y1 - padh
                x2b, y2b = x1b + (x2 - x1), y1b + (y2 - y1)
                img9[y1:y2, x1:x2] = img[y1b:y2b, x1b:x2b]
            labels["img"] = img9[-self.border[0] : self.border[0], -self.border[1] : self.border[1]]
        return labels


def _patch_black_padding(transform: Any) -> None:
    if isinstance(transform, Compose):
        for t in transform.transforms:
            _patch_black_padding(t)
        return
    if isinstance(transform, LetterBox):
        transform.__class__ = BlackLetterBox
        transform.padding_value = 0
    elif isinstance(transform, RandomPerspective):
        transform.__class__ = BlackRandomPerspective
    elif isinstance(transform, Mosaic):
        transform.__class__ = BlackMosaic
    pre = getattr(transform, "pre_transform", None)
    if pre is not None:
        _patch_black_padding(pre)


class ArmorDomainTransformV9:
    def __init__(
        self,
        p_vstretch: float = 0.38,
        p_hstretch: float = 0.06,
        p_hud: float = 0.18,
        p_panel_degrade: float | None = None,
        allow_dark_invert: bool = False,
        p_blur: float = 0.12,
        p_down: float = 0.14,
        p_haze: float = 0.10,
        p_dark: float = 0.08,
        p_bright_overexp: float = 0.18,
        p_vignette: float = 0.10,
        p_speckle: float = 0.10,
        vstretch_range: tuple[float, float] = (0.48, 0.84),
    ) -> None:
        self.p_vstretch = p_vstretch
        self.vstretch_range = vstretch_range
        self.p_hstretch = p_hstretch
        self.p_hud = p_hud
        self.p_panel_degrade = float(os.environ.get("PANEL_DEGRADE_P", "0.28")) if p_panel_degrade is None else p_panel_degrade
        self.allow_dark_invert = allow_dark_invert
        self.p_blur = p_blur
        self.p_down = p_down
        self.p_haze = p_haze
        self.p_dark = p_dark
        self.p_bright_overexp = p_bright_overexp
        self.p_vignette = p_vignette
        self.p_speckle = p_speckle

    def __call__(self, labels: dict) -> dict:
        img = labels.get("img")
        if img is None or img.ndim != 3:
            return labels
        H, W = img.shape[:2]
        instances = labels["instances"]
        cls = labels["cls"]

        was_norm = instances.normalized
        orig_fmt = instances._bboxes.format
        if was_norm:
            instances.denormalize(W, H)
        if orig_fmt != "xyxy":
            instances.convert_bbox("xyxy")

        bboxes = instances.bboxes.copy() if len(instances) else np.zeros((0, 4), dtype=np.float32)
        kpts = instances.keypoints.copy() if getattr(instances, "keypoints", None) is not None else None
        segs = instances.segments

        # 1a. Anisotropic vertical stretch
        if random.random() < self.p_vstretch and H >= 64:
            r = random.uniform(*self.vstretch_range)
            crop_h = max(32, min(H - 1, int(round(H * r))))
            if len(bboxes):
                pick = random.randrange(len(bboxes))
                cy_target = float((bboxes[pick, 1] + bboxes[pick, 3]) * 0.5)
                y0 = int(round(cy_target - crop_h * random.uniform(0.25, 0.75)))
                y0 = max(0, min(H - crop_h, y0))
            else:
                y0 = random.randint(0, H - crop_h)

            cropped = img[y0:y0 + crop_h, :, :]
            img = cv2.resize(cropped, (W, H), interpolation=cv2.INTER_LINEAR)
            scale_y = H / float(crop_h)

            if len(bboxes):
                orig_areas = np.maximum(1.0, (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1]))
                bboxes[:, 1] = (bboxes[:, 1] - y0) * scale_y
                bboxes[:, 3] = (bboxes[:, 3] - y0) * scale_y
                clipped = bboxes.copy()
                clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0.0, float(W))
                clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0.0, float(H))
                new_w = np.maximum(0.0, clipped[:, 2] - clipped[:, 0])
                new_h = np.maximum(0.0, clipped[:, 3] - clipped[:, 1])
                keep = (new_w >= 4.0) & (new_h >= 4.0) & ((new_w * new_h) >= 0.35 * orig_areas * scale_y)
                mark = cls.reshape(-1) % 1 != 0  # an x.5 class marks a place that doesn't count; it has no corners
                keep |= mark & (new_w > 0) & (new_h > 0)
                bboxes = clipped[keep]
                cls = cls[keep]
                if segs is not None and len(segs) == len(keep):
                    segs = segs[keep]
                if kpts is not None:
                    kpts = kpts[keep].copy()
                    if len(kpts):
                        kpts[..., 1] = (kpts[..., 1] - y0) * scale_y
                        oob = (kpts[..., 0] < 0.0) | (kpts[..., 0] >= W) | (kpts[..., 1] < 0.0) | (kpts[..., 1] >= H)
                        kpts[..., 0] = np.where(oob, 0.0, kpts[..., 0])
                        kpts[..., 1] = np.where(oob, 0.0, kpts[..., 1])
                        kpts[..., 2] = np.where(oob, 0.0, kpts[..., 2])
                        k_ok = ((kpts[..., 2] > 0).sum(axis=-1) >= 2) | mark[keep]
                        bboxes = bboxes[k_ok]
                        cls = cls[k_ok]
                        kpts = kpts[k_ok]
                        if segs is not None and len(segs) == len(k_ok):
                            segs = segs[k_ok]
        # 1b. Mild horizontal stretch
        elif random.random() < self.p_hstretch and W >= 64:
            r = random.uniform(0.72, 0.90)
            crop_w = max(32, min(W - 1, int(round(W * r))))
            if len(bboxes):
                pick = random.randrange(len(bboxes))
                cx_target = float((bboxes[pick, 0] + bboxes[pick, 2]) * 0.5)
                x0 = int(round(cx_target - crop_w * random.uniform(0.25, 0.75)))
                x0 = max(0, min(W - crop_w, x0))
            else:
                x0 = random.randint(0, W - crop_w)

            cropped = img[:, x0:x0 + crop_w, :]
            img = cv2.resize(cropped, (W, H), interpolation=cv2.INTER_LINEAR)
            scale_x = W / float(crop_w)

            if len(bboxes):
                orig_areas = np.maximum(1.0, (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1]))
                bboxes[:, 0] = (bboxes[:, 0] - x0) * scale_x
                bboxes[:, 2] = (bboxes[:, 2] - x0) * scale_x
                clipped = bboxes.copy()
                clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0.0, float(W))
                clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0.0, float(H))
                new_w = np.maximum(0.0, clipped[:, 2] - clipped[:, 0])
                new_h = np.maximum(0.0, clipped[:, 3] - clipped[:, 1])
                keep = (new_w >= 4.0) & (new_h >= 4.0) & ((new_w * new_h) >= 0.35 * orig_areas * scale_x)
                mark = cls.reshape(-1) % 1 != 0  # an x.5 class marks a place that doesn't count; it has no corners
                keep |= mark & (new_w > 0) & (new_h > 0)
                bboxes = clipped[keep]
                cls = cls[keep]
                if segs is not None and len(segs) == len(keep):
                    segs = segs[keep]
                if kpts is not None:
                    kpts = kpts[keep].copy()
                    if len(kpts):
                        kpts[..., 0] = (kpts[..., 0] - x0) * scale_x
                        oob = (kpts[..., 0] < 0.0) | (kpts[..., 0] >= W) | (kpts[..., 1] < 0.0) | (kpts[..., 1] >= H)
                        kpts[..., 0] = np.where(oob, 0.0, kpts[..., 0])
                        kpts[..., 1] = np.where(oob, 0.0, kpts[..., 1])
                        kpts[..., 2] = np.where(oob, 0.0, kpts[..., 2])
                        k_ok = ((kpts[..., 2] > 0).sum(axis=-1) >= 2) | mark[keep]
                        bboxes = bboxes[k_ok]
                        cls = cls[k_ok]
                        kpts = kpts[k_ok]
                        if segs is not None and len(segs) == len(k_ok):
                            segs = segs[k_ok]

        # 2. Inner sticker degradation preserving outer lightbars (glare/blur/contrast crush)
        if random.random() < self.p_panel_degrade and len(bboxes) > 0:
            for b in bboxes:
                if random.random() >= 0.45:
                    continue
                x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                bw, bh = x2 - x1, y2 - y1
                ix1 = max(0, int(x1 + 0.22 * bw))
                ix2 = min(W, int(x2 - 0.22 * bw))
                iy1 = max(0, int(y1 + 0.12 * bh))
                iy2 = min(H, int(y2 - 0.12 * bh))
                if ix2 - ix1 >= 4 and iy2 - iy1 >= 4:
                    patch = img[iy1:iy2, ix1:ix2]
                    mode = random.randrange(4 if self.allow_dark_invert else 3)
                    if mode == 0:
                        alpha = random.uniform(0.25, 0.55)
                        glare = random.uniform(205.0, 255.0)
                        patch = np.clip(patch.astype(np.float32) * alpha + glare * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
                    elif mode == 1:
                        patch = cv2.GaussianBlur(patch, (5, 5), random.uniform(1.2, 2.5))
                    elif mode == 2:
                        pf = patch.astype(np.float32)
                        m = pf.mean(axis=(0, 1), keepdims=True)
                        patch = np.clip(m + (pf - m) * random.uniform(0.20, 0.45), 0.0, 255.0).astype(np.uint8)
                    else:
                        inv = np.clip(255.0 - patch.astype(np.float32), 0.0, 255.0) * random.uniform(0.25, 0.55)
                        patch = np.clip(inv, 0.0, 255.0).astype(np.uint8)
                    img[iy1:iy2, ix1:ix2] = patch

        # 3. Procedural RoboMaster HUD scoreboard & minimap distractors (disjoint from GT)
        if random.random() < self.p_hud:
            top_h = int(H * random.uniform(0.06, 0.10))
            overlap_top = len(bboxes) > 0 and bool((bboxes[:, 1] < top_h + 6).any())
            if not overlap_top:
                cv2.rectangle(img, (0, 0), (W, top_h), (28, 28, 32), -1)
                mid = W // 2
                bw = int(W * random.uniform(0.18, 0.28))
                cv2.rectangle(img, (mid - bw - 28, 4), (mid - 28, top_h - 4), (30, 45, 200), -1)
                cv2.rectangle(img, (mid + 28, 4), (mid + bw + 28, top_h - 4), (200, 75, 25), -1)
                cv2.rectangle(img, (mid - 26, 2), (mid + 26, top_h - 2), (210, 210, 215), -1)
                for tx in (mid - bw // 2 - 20, mid - 12, mid + 34, mid + bw // 2 + 20):
                    cv2.putText(img, str(random.randint(1, 5)), (tx, top_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2)
                for sx in range(int(W * 0.05), int(W * 0.22), 26):
                    cv2.rectangle(img, (sx, 5), (sx + 18, top_h - 5), (70, 70, 80), -1)
                    cv2.putText(img, str(random.randint(1, 4)), (sx + 4, top_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (235, 235, 235), 1)
                for sx in range(int(W * 0.78), int(W * 0.94), 26):
                    cv2.rectangle(img, (sx, 5), (sx + 18, top_h - 5), (70, 70, 80), -1)
                    cv2.putText(img, str(random.randint(1, 4)), (sx + 4, top_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (235, 235, 235), 1)

            mx0, my0 = int(W * 0.80), int(H * 0.77)
            overlap_map = len(bboxes) > 0 and bool(((bboxes[:, 2] > mx0 - 6) & (bboxes[:, 3] > my0 - 6)).any())
            if not overlap_map and random.random() < 0.7:
                cv2.rectangle(img, (mx0, my0), (W - 6, H - 6), (48, 52, 56), -1)
                cv2.rectangle(img, (mx0, my0), (W - 6, H - 6), (130, 130, 140), 1)
                for _ in range(4):
                    px = random.randint(mx0 + 8, W - 14)
                    py = random.randint(my0 + 8, H - 14)
                    col = (35, 50, 235) if random.random() < 0.5 else (235, 110, 30)
                    cv2.circle(img, (px, py), 4, col, -1)

        # 4. Directional motion blur & low-res tile softness
        if random.random() < self.p_blur:
            k = random.choice((3, 5))
            ang = random.uniform(0.0, 180.0)
            ker = np.zeros((k, k), dtype=np.float32)
            ker[k // 2, :] = 1.0
            M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), ang, 1.0)
            ker = cv2.warpAffine(ker, M, (k, k))
            s = float(ker.sum())
            if s > 1e-6:
                img = cv2.filter2D(img, -1, ker / s)
        if random.random() < self.p_down and min(W, H) >= 64:
            ds = random.uniform(0.42, 0.72)
            sw, sh = max(32, int(round(W * ds))), max(32, int(round(H * ds)))
            img = cv2.resize(cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)

        # 5. Tone: haze vs dark gamma vs bright overexposure + radial vignette
        r_tone = random.random()
        if r_tone < self.p_haze:
            alpha = random.uniform(0.38, 0.72)
            fog = random.uniform(150.0, 225.0)
            img = np.clip(img.astype(np.float32) * alpha + fog * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
        elif r_tone < self.p_haze + self.p_dark:
            gamma = random.uniform(1.25, 2.00)
            gain = random.uniform(0.35, 0.76)
            f = np.power(img.astype(np.float32) / 255.0, gamma) * (255.0 * gain)
            img = np.clip(f, 0.0, 255.0).astype(np.uint8)
        elif r_tone < self.p_haze + self.p_dark + self.p_bright_overexp:
            gamma = random.uniform(0.65, 0.90)
            gain = random.uniform(1.15, 1.55)
            img = np.clip(255.0 * np.power(img.astype(np.float32) / 255.0, gamma) * gain, 0.0, 255.0).astype(np.uint8)
        if random.random() < self.p_vignette:
            yg, xg = np.ogrid[:H, :W]
            r2 = ((xg - W * 0.5) / (W * 0.5)) ** 2 + ((yg - H * 0.5) / (H * 0.5)) ** 2
            vig = 1.0 - random.uniform(0.35, 0.72) * np.clip(r2 * 0.5, 0.0, 1.0)
            img = np.clip(img.astype(np.float32) * vig[:, :, None], 0.0, 255.0).astype(np.uint8)

        # 6. High-ISO chromatic salt-and-pepper + snowflake clusters
        if random.random() < self.p_speckle:
            rate = random.uniform(0.008, 0.038)
            mask = np.random.random((H, W))
            hot = mask < (rate * 0.68)
            cold = (mask >= (rate * 0.68)) & (mask < rate)
            if hot.any():
                if random.random() < 0.35:
                    snow = cv2.dilate((mask < (rate * 0.25)).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
                    val = random.randint(215, 255)
                    img[snow] = (val, val, val)
                else:
                    n_hot = int(hot.sum())
                    img[hot] = np.random.randint(155, 256, size=(n_hot, 3), dtype=np.uint8)
            if cold.any():
                img[cold] = 0

        labels["img"] = img
        labels["cls"] = cls
        new_boxes = xyxy2xywh(bboxes) if orig_fmt == "xywh" else bboxes
        instances.update(bboxes=new_boxes, segments=segs, keypoints=kpts)
        if was_norm:
            instances.normalize(W, H)
        labels["instances"] = instances
        return labels


class ArmorPoseDatasetV9(YOLODataset):
    panel_degrade_p: float | None = None
    allow_dark_invert: bool = False

    def build_transforms(self, hyp):
        transforms = super().build_transforms(hyp)
        _patch_black_padding(transforms)
        if self.augment:
            insert_at = max(0, len(transforms.transforms) - 4)
            transforms.transforms.insert(
                insert_at,
                ArmorDomainTransformV9(
                    p_panel_degrade=self.panel_degrade_p,
                    allow_dark_invert=self.allow_dark_invert,
                ),
            )
        return transforms


class ArmorPoseDatasetV9HighRec(ArmorPoseDatasetV9):
    panel_degrade_p: float | None = float(os.environ.get("PANEL_DEGRADE_P", "0.45"))
    allow_dark_invert: bool = True


class ArmorPoseTrainerV9(PoseTrainer):
    dataset_cls = ArmorPoseDatasetV9

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        gs = max(int(self.model.stride.max()) if hasattr(self.model, "stride") else 32, 32)
        cfg = self.args
        pad = 0.0 if mode == "train" else 0.5
        rect = cfg.rect or (mode == "val")
        from ultralytics.data.utils import get_split_fraction
        fraction = 1.0 if self.data.get("complete") else get_split_fraction(cfg.fraction, "train" if mode == "train" else cfg.split)
        box_only_val = (mode == "val") and bool(self.data.get("val_box_only"))
        ds_cls = YOLODataset if box_only_val else self.dataset_cls
        task = "detect" if box_only_val else cfg.task
        return ds_cls(
            img_path=img_path,
            imgsz=cfg.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=cfg,
            rect=rect,
            cache=cfg.cache or None,
            single_cls=cfg.single_cls or False,
            stride=gs,
            pad=pad,
            prefix=colorstr(f"{mode}: "),
            task=task,
            classes=cfg.classes,
            data=self.data,
            fraction=fraction,
            tile=cfg.tile,
        )

    def get_validator(self):
        if self.data.get("val_box_only"):
            from copy import copy
            from ultralytics.models.yolo.detect import DetectionValidator
            val_args = copy(self.args)
            val_args.task = "detect"
            val_args.plots = False
            return DetectionValidator(
                self.test_loader, save_dir=self.save_dir, args=val_args, _callbacks=self.callbacks
            )
        return super().get_validator()

    def validate(self):
        if self.data.get("val_box_only"):
            if self.ema and self.world_size > 1:
                for buffer in self.ema.ema.buffers():
                    import torch.distributed as dist
                    dist.broadcast(buffer, src=0)
            m = self.ema.ema if self.ema else self.model
            metrics = self.validator(trainer=None, model=m)
            if metrics is None:
                return None, None
            fitness = metrics.pop("fitness", 0.0)
            if self.best_fitness is None or self.best_fitness < fitness:
                self.best_fitness = fitness
            return metrics, fitness
        return super().validate()


class ArmorPoseTrainerV9HighRec(ArmorPoseTrainerV9):
    dataset_cls = ArmorPoseDatasetV9HighRec
