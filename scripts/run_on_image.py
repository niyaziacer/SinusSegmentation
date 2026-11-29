"""Run the automatic segmentation on any image SimpleITK can read (nrrd, nii, gipl, mha ...)
and save an overlay figure.   python scripts/run_on_image.py CT.nrrd out.png [title]"""
import os, sys
import numpy as np, SimpleITK as sitk, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ParanasalSinusSegmentation"))
from sinus_core import auto_segment, SINUS_CLASSES, class_name  # noqa: E402


def ijk_to_ras(img):
    D = np.array(img.GetDirection()).reshape(3, 3) * np.array(img.GetSpacing())
    m = np.eye(4); m[:3, :3] = D; m[:3, 3] = img.GetOrigin()
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ m            # LPS -> RAS


path, out = sys.argv[1:3]; title = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(path)
img = sitk.ReadImage(path); v = sitk.GetArrayFromImage(img); M = ijk_to_ras(img)
print(title, "shape", v.shape, "spacing", np.round(img.GetSpacing(), 3), "HU p1/50/99", np.percentile(v, [1, 50, 99]).round())
r = auto_segment(v, M)
print(f"air={r.air_hu:.0f} tissue={r.tissue_hu:.0f} strict={r.strict_hu:.0f} inclusive={r.inclusive_hu:.0f}")
for w in r.warnings: print("WARNING:", w)
tot = {}
for c in r.components: tot.setdefault(c.class_id, []).append(c.final_cc)
for cid in sorted(tot): print(f"  {class_name(cid):28s} {sum(tot[cid]):6.2f} cc  ({len(tot[cid])} components)")

lm = r.labelmap.copy(); lm[lm == 9] = 0
if not lm.any(): sys.exit("segment yok")
cmap = ListedColormap([(0, 0, 0, 0)] + [c.color + (0.55,) for c in SINUS_CLASSES] + [(0, 0, 0, 0)])
sp = np.array(img.GetSpacing())
def cen(cls):
    p = np.argwhere(np.isin(lm, cls)); return p.mean(0).astype(int) if len(p) else None
views = []
for name, cls, ax_ in [("koronal (maksiller)", [1, 2], 1), ("koronal (etmoid)", [7, 8], 1), ("aksiyel (sfenoid)", [5, 6], 0)]:
    c = cen(cls)
    if c is not None: views.append((name, c, ax_))
fig, axs = plt.subplots(1, len(views), figsize=(5 * len(views), 5.4), facecolor="black"); axs = np.atleast_1d(axs)
for ax, (t, c, a_) in zip(axs, views):
    if a_ == 1: base, L, asp, flip = v[:, c[1], :], lm[:, c[1], :], sp[2] / sp[0], False
    else: base, L, asp, flip = v[c[0]], lm[c[0]], sp[1] / sp[0], True
    ax.imshow(np.clip(base, -1000, 1500), cmap="gray", origin="lower", aspect=asp)
    ax.imshow(np.ma.masked_equal(L, 0), cmap=cmap, vmin=0, vmax=9, interpolation="nearest", origin="lower", aspect=asp)
    nz = np.argwhere(L > 0); (a0, b0), (a1, b1) = nz.min(0) - 25, nz.max(0) + 25
    ax.set_ylim((a1, a0) if flip else (a0, a1)); ax.set_title(t, color="white"); ax.axis("off")
plt.suptitle(title, color="white"); plt.tight_layout(); plt.savefig(out, dpi=110, facecolor="black")
