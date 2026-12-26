import csv
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import torch
import data
import run

torch.set_num_threads(3)
run.DEVICE = "cpu"
original = data.patch


def small(*args):
    x, m = original(*args)
    assert x.shape == (2, 64, 128, 128) and not x[:, ~m].any()
    assert np.allclose(x[:, m].mean(1), 0, atol=1e-5)
    return x[:, 16:48, 48:80, 48:80].copy(), m[16:48, 48:80, 48:80]


data.patch = small
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    v = np.random.default_rng(42).normal(size=(32, 32, 32)).astype("float32")
    for name, a in [("image", v), ("mask", np.ones_like(v))]:
        im = sitk.GetImageFromArray(a)
        im.SetSpacing((2, 2, 2))
        sitk.WriteImage(im, str(root / (name + ".nii.gz")))
    for cohort, n in [("train", 10), ("test", 2)]:
        with (root / (cohort + ".csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["id", "label", *data.FIELDS]
                + [
                    roi + "_" + k
                    for roi in ["tumor", "mat"]
                    for k in ["ct", "pet", "mask"]
                ]
            )
            for i in range(n):
                w.writerow(
                    [cohort + str(i), i % 2, i + 1, i + 2, i + 3]
                    + ["image.nii.gz"] * 2
                    + ["mask.nii.gz"]
                    + ["image.nii.gz"] * 2
                    + ["mask.nii.gz"]
                )
    sys.argv = [
        "run",
        "fit",
        str(root / "train.csv"),
        str(root / "fit"),
        "--epochs",
        "1",
        "--batch",
        "2",
    ]
    run.main()
    summary = json.loads((root / "fit/summary.json").read_text())
    selected = summary["selected_fold"]
    assert len(summary["aucs"]) == 5
    assert summary["selected_validation_auc"] == max(summary["aucs"])
    assert (root / "fit/best.pt").read_bytes() == (root / f"fit/fold{selected}/best.pt").read_bytes()
    sys.argv = [
        "run",
        "test",
        str(root / "test.csv"),
        str(root / "test"),
        "--checkpoint",
        str(root / "fit/best.pt"),
    ]
    run.main()
    assert len((root / "test/predictions.csv").read_text().splitlines()) == 3
    sys.argv[2] = str(root / "train.csv")
    try:
        run.main()
    except ValueError as e:
        assert "overlap" in str(e)
    else:
        raise AssertionError("Overlap accepted")
print("Synthetic run passed")
