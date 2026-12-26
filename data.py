"""Patient-level input. Each ROI needs a separate binary segmentation."""

import csv
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import torch

FIELDS = ("CEA", "SUVmax", "MTV")


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"].strip() for r in rows]
    if not rows or not all(ids) or len(set(ids)) != len(rows):
        raise ValueError("Expected unique, nonempty patient IDs")
    for r, key in zip(rows, ids):
        r["id"] = key
        r["root"] = Path(path).parent
        if r["label"] not in ("0", "1"):
            raise ValueError("Binary label required")
    return rows


def values(row):
    v = np.array([float(row[k]) for k in FIELDS], dtype=np.float32)
    if not np.isfinite(v).all():
        raise ValueError("Missing clinical predictor")
    return v


def fit_stats(rows):
    v = np.stack([values(r) for r in rows])
    return v.min(0).tolist(), v.max(0).tolist()


def patch(row, roi, ct_only):
    def load(key):
        img = sitk.ReadImage(str(row["root"] / row[roi + "_" + key]), sitk.sitkFloat32)
        if img.GetDimension() != 3:
            raise ValueError("Expected a 3D image")
        return img

    mask = sitk.Cast(load("mask") > 0, sitk.sitkUInt8)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(mask)
    if not stats.HasLabel(1):
        raise ValueError("Empty segmentation")
    box = np.array(stats.GetBoundingBox(1))
    center = mask.TransformContinuousIndexToPhysicalPoint(
        (box[:3] + (box[3:] - 1) / 2).tolist()
    )
    size = np.array([128, 128, 64])
    grid = sitk.Image(size.tolist(), sitk.sitkFloat32)
    grid.SetSpacing((2, 2, 2))
    grid.SetDirection(mask.GetDirection())
    grid.SetOrigin(
        (center - np.reshape(mask.GetDirection(), (3, 3)) @ (size - 1)).tolist()
    )

    def resample(image, ref, interp):
        return sitk.Resample(
            image, ref, sitk.Transform(), interp, 0, image.GetPixelID()
        )

    inside = sitk.GetArrayFromImage(resample(mask, grid, sitk.sitkNearestNeighbor)) > 0
    if not inside.any():
        raise ValueError("Empty ROI after resampling")
    channels = []
    for key in ["ct"] if ct_only else ["ct", "pet"]:
        img = load(key)
        masked = sitk.Mask(img, resample(mask, img, sitk.sitkNearestNeighbor))
        x = sitk.GetArrayFromImage(resample(masked, grid, sitk.sitkLinear))
        v = x[inside]
        if not np.isfinite(v).all() or v.std() == 0:
            raise ValueError("Invalid or constant ROI. Check registration.")
        x[inside] = (v - v.mean()) / v.std()
        x[~inside] = 0
        channels.append(x)
    return np.stack(channels), inside


class Cases(torch.utils.data.Dataset):
    def __init__(self, rows, mode, roi, stats, train=False):
        self.rows, self.mode, self.roi = rows, mode, roi
        self.stats, self.train = stats, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        ct = self.mode == "ct"
        axes, shift = [], [0] * 3
        if self.train:
            axes = [i for i in range(3) if np.random.rand() < 0.5]
            if np.random.rand() < 0.3:
                shift = np.random.randint(-4, 5, 3)

        def image(roi):
            x, mask = patch(r, roi, ct)
            if self.train:
                for channel in x:
                    v = channel[mask]
                    if np.random.rand() < 0.3:
                        v = v * np.random.uniform(0.9, 1.1) + np.random.uniform(
                            -0.1, 0.1
                        )
                    if np.random.rand() < 0.1:
                        v = np.sign(v) * abs(v) ** np.random.uniform(0.9, 1.1)
                    if np.random.rand() < 0.3:
                        v += np.random.normal(0, np.random.uniform(0, 0.05), v.shape)
                    channel[mask] = v
                for i in axes:
                    x = np.flip(x, i + 1)
                x = np.roll(x, shift, (1, 2, 3))
                for i, delta in enumerate(shift):
                    if delta:
                        sl = slice(0, delta) if delta > 0 else slice(delta, None)
                        np.swapaxes(x, 0, i + 1)[sl] = 0
            return torch.from_numpy(np.ascontiguousarray(x))

        args = [image(self.roi if ct else "tumor")]
        if not ct:
            args.append(
                image("mat") if self.mode in ("full", "tumor_mat") else torch.empty(0)
            )
            if self.stats is not None:
                low, high = np.asarray(self.stats, dtype=np.float32)
                args.append(torch.from_numpy((values(r) - low) / (high - low + 1e-6)))
        return args, float(r["label"])
