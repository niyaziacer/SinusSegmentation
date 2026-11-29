"""Compare the automatic result with a manual Slicer segmentation.

    python scripts/validate_against_manual.py CT.nii.gz Manual.seg.nrrd [--inclusive -640]

Needs: numpy, SimpleITK, nibabel, pynrrd (pip install). The manual .seg.nrrd must be
in the same geometry as the CT (Slicer saves it that way when the CT was the
segmentation's reference volume).
"""
import argparse, os, sys, unicodedata
import numpy as np
import nibabel as nib
import nrrd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ParanasalSinusSegmentation"))
from sinus_core import AutoParams, auto_segment, class_name_tr, SINUS_CLASSES  # noqa: E402

KEYS = [("max", (1, 2)), ("front", (3, 4)), ("sph", (5, 6)), ("eth", (7, 8)), ("etm", (7, 8))]


def manual_class(name, centroid_x, mid_x):
    n = unicodedata.normalize("NFKD", name.lower())
    for key, (r, l) in KEYS:
        if key in n:
            return r if centroid_x >= mid_x else l
    return None


ap = argparse.ArgumentParser()
ap.add_argument("ct"); ap.add_argument("seg")
ap.add_argument("--strict", type=float); ap.add_argument("--inclusive", type=float)
a = ap.parse_args()

img = nib.load(a.ct)
vol = np.asarray(img.dataobj).astype(np.float32).transpose(2, 1, 0)
seg, hdr = nrrd.read(a.seg); seg = seg.transpose(2, 1, 0)
res = auto_segment(vol, img.affine, AutoParams(strict_hu=a.strict, inclusive_hu=a.inclusive), progress=print)
vv = float(np.prod(img.header.get_zooms())) / 1000
print(f"air={res.air_hu:.0f} tissue={res.tissue_hu:.0f} strict={res.strict_hu:.0f} inclusive={res.inclusive_hu:.0f}")
for w in res.warnings: print("UYARI:", w)
mid_x = res.frame["origin_ras"][0] if res.frame else 0.0

# manual labels -> anatomical class by name + side by position (the names in the file can be wrong)
man = np.zeros_like(res.labelmap)
for i in range(64):
    if f"Segment{i}_Name" not in hdr: continue
    lv = int(hdr[f"Segment{i}_LabelValue"]); m = seg == lv
    if not m.any(): continue
    c = np.argwhere(m).mean(0); x = (img.affine @ np.r_[c[::-1], 1])[0]
    cls = manual_class(hdr[f"Segment{i}_Name"], x, mid_x)
    auto_major = np.bincount(res.labelmap[m], minlength=10).argmax()
    flag = "" if cls == auto_major else "   <-- FARKLI"
    print(f"  manuel '{hdr[f'Segment{i}_Name']}' ({m.sum()*vv:.2f} cc) -> ad: {cls}, otomatik: {auto_major}{flag}")
    if cls: man[m] = cls

print(f"\n{'sinüs':28s} {'manuel cc':>9s} {'oto cc':>8s} {'Dice':>6s} {'manuel⊂oto':>10s} {'n bileşen':>9s}")
for c in SINUS_CLASSES:
    A = res.labelmap == c.id; M = man == c.id
    d = 2 * (A & M).sum() / max(A.sum() + M.sum(), 1)
    rec = (A & M).sum() / max(M.sum(), 1)
    n = sum(1 for k in res.components if k.class_id == c.id)
    print(f"{c.name_tr:28s} {M.sum()*vv:9.2f} {A.sum()*vv:8.2f} {d:6.3f} {rec:10.3f} {n:9d}")
oth = [k for k in res.components if k.class_id == 9]
print(f"diğer: {len(oth)} bileşen, {sum(k.final_cc for k in oth):.2f} cc")
for k in sorted(oth, key=lambda k: -k.final_cc)[:8]:
    print("   other", round(k.final_cc, 2), np.round(k.rel_mm, 1))
