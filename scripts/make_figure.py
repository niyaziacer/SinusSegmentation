"""Overlay figure: automatic result (colour) vs a manual segmentation (white contour).
    python scripts/make_figure.py CT.nii.gz Manual.seg.nrrd out.png [title]"""
import os, sys
import numpy as np, nibabel as nib, nrrd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ParanasalSinusSegmentation"))
from sinus_core import auto_segment, SINUS_CLASSES  # noqa: E402

ct, segf, out = sys.argv[1:4]; title = sys.argv[4] if len(sys.argv) > 4 else ""
cmap = ListedColormap([(0, 0, 0, 0)] + [c.color + (0.55,) for c in SINUS_CLASSES] + [(0, 0, 0, 0)])
img = nib.load(ct); v = np.asarray(img.dataobj).astype(np.float32).transpose(2, 1, 0)
man = nrrd.read(segf)[0].transpose(2, 1, 0) > 0
lm = auto_segment(v, img.affine).labelmap
z = np.array(img.header.get_zooms())
cen = lambda cls: np.argwhere(np.isin(lm, cls)).mean(0).astype(int)
_, j1, _ = cen([1, 2]); _, j2, _ = cen([7, 8]); k3, _, _ = cen([5, 6])
views = [("koronal (maksiller)", lambda a: a[:, j1, :], z[2] / z[0], False),
         ("koronal (etmoid)", lambda a: a[:, j2, :], z[2] / z[0], False),
         ("aksiyel (sfenoid)", lambda a: a[k3, :, :], 1, True)]
fig, axs = plt.subplots(1, 3, figsize=(15, 5.4), facecolor="black")
for ax, (t, f, asp, flip) in zip(axs, views):
    base, L, M = f(v), f(lm), f(man)
    ax.imshow(np.clip(base, -1000, 1500), cmap="gray", origin="lower", aspect=asp)
    ax.imshow(np.ma.masked_equal(L, 0), cmap=cmap, vmin=0, vmax=9, interpolation="nearest", origin="lower", aspect=asp)
    if M.any():
        ax.contour(M.astype(float), levels=[0.5], colors="white", linewidths=0.7)
    nz = np.argwhere((L > 0) & (L < 9)); (a0, b0), (a1, b1) = nz.min(0) - 25, nz.max(0) + 25
    ax.set_xlim(b0, b1); ax.set_ylim((a1, a0) if flip else (a0, a1))   # radiological: patient right on image left
    ax.set_title(t, color="white"); ax.axis("off")
plt.suptitle(title + "   renkli: otomatik, beyaz: elle", color="white")
plt.tight_layout(); plt.savefig(out, dpi=110, facecolor="black")
