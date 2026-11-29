"""Maxillary-sinus validation on the NasalSeg dataset (Zenodo 13893419, CC BY 4.0).

    python scripts/validate_nasalseg.py NasalSeg_dir out.csv [--inclusive HU] [--jobs 4]

Label values as found in the files (they differ from the order listed on the
Zenodo page): 1 = right maxillary, 2 = left maxillary, 3 = right nasal cavity,
4 = left nasal cavity, 5 = nasopharynx. The script checks the side of 1/2 by
position for every case rather than trusting this.
"""
import argparse, csv, glob, hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, SimpleITK as sitk

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ParanasalSinusSegmentation"))
from sinus_core import auto_segment, AutoParams  # noqa: E402


def ijk_to_ras(img):
    D = np.array(img.GetDirection()).reshape(3, 3) * np.array(img.GetSpacing())
    m = np.eye(4); m[:3, :3] = D; m[:3, 3] = img.GetOrigin()
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ m


def boundary_hu(a, m):
    """HU half-way between the inner and outer 1-voxel shell of a manual mask:
    an estimate of the threshold the annotator effectively used."""
    mi = sitk.GetImageFromArray(m.astype(np.uint8))
    inner = m & ~sitk.GetArrayFromImage(sitk.BinaryErode(mi, [1, 1, 1])).astype(bool)
    outer = sitk.GetArrayFromImage(sitk.BinaryDilate(mi, [1, 1, 1])).astype(bool) & ~m
    return float((np.median(a[inner]) + np.median(a[outer])) / 2)


def one(args):
    img_path, inclusive = args
    pid = os.path.basename(img_path).split("_")[0]
    img = sitk.ReadImage(img_path)
    lab = sitk.GetArrayFromImage(sitk.ReadImage(img_path.replace("images", "labels").replace("_img", "_seg")))
    a = sitk.GetArrayFromImage(img)
    M = ijk_to_ras(img)
    vv = float(np.prod(img.GetSpacing())) / 1000
    r = auto_segment(a, M, AutoParams(inclusive_hu=inclusive))
    row = {"case": pid, "hash": hashlib.md5(a.tobytes()).hexdigest()[:10],
           "strict_hu": round(r.strict_hu), "inclusive_hu": round(r.inclusive_hu),
           "pair_found": r.frame is not None, "warnings": " | ".join(r.warnings)}
    # which manual label is right (+x RAS)?
    xs = {}
    for v in (1, 2):
        idx = np.argwhere(lab == v)
        xs[v] = (M @ np.r_[idx.mean(0)[::-1], 1])[0] if len(idx) else np.nan
    right_lab, left_lab = (1, 2) if xs[1] >= xs[2] else (2, 1)
    row["label_sides_as_expected"] = right_lab == 1
    nasal = np.isin(lab, (3, 4, 5))
    for side, cls, ml in (("R", 1, right_lab), ("L", 2, left_lab)):
        A = r.labelmap == cls
        Mk = lab == ml
        inter = (A & Mk).sum()
        row[f"{side}_manual_cc"] = round(Mk.sum() * vv, 3)
        row[f"{side}_auto_cc"] = round(A.sum() * vv, 3)
        row[f"{side}_dice"] = round(2 * inter / max(A.sum() + Mk.sum(), 1), 4)
        row[f"{side}_leak_into_nasal_pct"] = round(100 * (A & nasal).sum() / max(A.sum(), 1), 2)
        row[f"{side}_truncated"] = any(c.truncated for c in r.components if c.class_id == cls)
        row[f"{side}_manual_boundary_hu"] = round(boundary_hu(a, Mk)) if Mk.any() else ""
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--inclusive", type=float); ap.add_argument("--jobs", type=int, default=4)
    o = ap.parse_args()
    files = sorted(glob.glob(os.path.join(o.root, "images", "*_img.nrrd")))
    with ProcessPoolExecutor(o.jobs) as ex:
        rows = list(ex.map(one, [(f, o.inclusive) for f in files]))
    with open(o.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} cases -> {o.out}")
