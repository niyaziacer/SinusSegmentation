"""Seed-free paranasal sinus segmentation on CT.

Why this works without seeds
----------------------------
On CT, sinus air (about -1000 HU) is trivially separable from tissue; the only
real problem is that every sinus is connected to the nasal airway, and through
it to the air around the head, by a narrow ostium. Manual practice in Segment
Editor (Threshold -> Islands "split islands to segments") succeeds only when the
threshold is strict enough that partial-volume voxels close the ostia. But the
strict threshold that separates the sinuses also cuts their walls inward, so
volumes depend heavily on the threshold that happened to separate that scan
(on one validation scan the separating threshold was -848 HU, and the same
sinuses measured 25-35 % larger at -500 HU).

This module decouples the two jobs:

1. **Markers (separation)** - threshold at a *strict* level (default: 15 % of
   the way from the air peak to the soft-tissue peak, about -850 HU). Connected
   components (6-connectivity) that touch the volume border are the exterior
   air + nasal airway; every other component is an enclosed air pocket and
   becomes its own marker. This is exactly the manual "split islands" step.
2. **Boundary (volume)** - marker-controlled watershed on the HU image,
   restricted to an *inclusive* threshold (default: half-way between air and
   soft tissue, about -480 HU, i.e. the partial-volume midpoint). Each sinus
   grows out to the half-max boundary, but where two regions (or a sinus and
   the airway) meet at an ostium, the flood stops at the HU saddle instead of
   leaking through.
3. **Labelling (anatomy)** - the maxillary sinuses are found as the largest
   left/right pair at the same height; their midpoint and separation define a
   patient frame in which frontal, sphenoid and ethmoid components are assigned
   by position. Anything that fits nowhere (mastoid, middle ear, oral air) is
   kept as "other", not discarded.

Pure numpy + SimpleITK (both ship with 3D Slicer), so it runs and is tested
outside Slicer too (scripts/validate_against_manual.py).
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import SimpleITK as sitk

from .anatomy import OTHER_CLASS_ID

_DEBUG = None
EXTERIOR = 1  # marker value reserved for border-connected air (outside + airway)


@dataclass
class AutoParams:
    strict_hu: Optional[float] = None      # None -> estimated from the image
    inclusive_hu: Optional[float] = None   # None -> estimated from the image
    min_marker_cc: float = 0.02            # smaller strict islands are noise
    min_report_cc: float = 0.05            # smaller final components are dropped
    max_component_cc: float = 60.0         # larger enclosed air = not a sinus
    crop_margin_mm: float = 15.0
    # anatomical frame rules (mm, relative to the maxillary-pair midpoint;
    # D = left-right distance between the two maxillary centroids)
    maxillary_min_cc: float = 1.0
    maxillary_pair_dx_mm: Tuple[float, float] = (30.0, 110.0)
    maxillary_pair_tol_mm: float = 15.0
    frontal_min_dz_mm: float = 42.0
    sphenoid_zone_rel_dy: float = -0.35    # posterior midline zone: dy < rel * D
    sphenoid_min_cc: float = 0.8
    midline_half_width_mm: float = 25.0    # ethmoid / sphenoid lateral limit
    ethmoid_max_component_cc: float = 6.0
    # Thin air sheets in the nasal meatuses (between turbinates and the lateral
    # wall) get cut off from the airway at the strict threshold and would pass
    # for ethmoid cells. They sit at the level of the maxillary sinus and are
    # only 2-3 mm thick, whereas ethmoid cells lie higher and are rounder.
    ethmoid_min_dz_mm: float = 8.0
    ethmoid_min_radius_mm: float = 1.0     # largest inscribed sphere radius (wall-to-centre)
    # Neck splitting for sinuses whose ostium stays open at the strict threshold
    # (on NasalSeg ~40 % of maxillary sinuses at 1.5 mm slices): inside the air
    # connected to the outside, every region thicker than this radius is a
    # "core"; a distance-transform watershed cuts the air between cores at the
    # narrowest neck (the ostium). 0 disables.
    neck_core_radius_mm: float = 4.0
    neck_min_cc: float = 2.0
    neck_max_open_fraction: float = 0.04   # share of a split region's surface that is air-to-air cut


@dataclass
class Component:
    marker: int
    class_id: int
    strict_cc: float
    final_cc: float = 0.0
    radius_mm: float = 0.0
    truncated: bool = False                # touches the cranial/caudal end of the scan
    split: bool = False                    # cut off from the airway at a neck (open ostium)                 # largest inscribed sphere radius (thickness / 2)
    centroid_ras: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rel_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (dx, dy, dz) to maxillary midpoint


@dataclass
class AutoResult:
    labelmap: np.ndarray                   # same shape as input, uint8 class ids (0 = background)
    components: List[Component]
    strict_hu: float
    inclusive_hu: float
    air_hu: float
    tissue_hu: float
    warnings: List[str] = field(default_factory=list)
    frame: Optional[dict] = None
    component_map: Optional[np.ndarray] = None   # uint16 marker ids inside crop_slices
    crop_slices: Optional[tuple] = None

    def rebuild_labelmap(self, include_other: bool = False) -> np.ndarray:
        """Re-derives the class labelmap from component_map after the user
        changed Component.class_id values (no recomputation needed)."""
        lm = np.zeros(self.labelmap.shape, np.uint8)
        if self.component_map is None:
            return lm
        lut = np.zeros(int(self.component_map.max()) + 1, np.uint8)
        for c in self.components:
            if c.marker < len(lut) and (include_other or c.class_id != OTHER_CLASS_ID):
                lut[c.marker] = c.class_id
        lm[self.crop_slices] = lut[self.component_map]
        self.labelmap = lm
        return lm


# --------------------------------------------------------------------------- thresholds

def estimate_thresholds(volume: np.ndarray) -> Tuple[float, float, float, float]:
    """Returns (air_hu, tissue_hu, strict_hu, inclusive_hu).

    Air and soft-tissue levels are taken as medians of loose HU windows, so the
    thresholds follow scanner calibration and reconstruction kernel instead of
    being hard-coded (sharp bone kernels push sinus air well below -1000)."""
    sub = np.asarray(volume[::2, ::4, ::4], dtype=np.float32)
    air = sub[(sub > -1150) & (sub < -700)]
    tis = sub[(sub > -50) & (sub < 150)]
    air_hu = float(np.median(air)) if air.size > 1000 else -1000.0
    tissue_hu = float(np.median(tis)) if tis.size > 1000 else 40.0
    span = tissue_hu - air_hu
    return air_hu, tissue_hu, air_hu + 0.15 * span, air_hu + 0.5 * span


# --------------------------------------------------------------------------- helpers

def _split_necks(lab_img, exterior, si_axis, spacing_ijk, voxel_cc, p):
    """Cuts large air chambers off the outside-connected air at narrow necks.

    Morphological opening with a ball of radius r: every place inside the
    exterior air where a ball of radius r fits is a "core"; cores that are
    separate connected pieces are joined only through passages narrower than
    2r (ostia). Each core not touching the side faces, dilated back by r inside
    the air, becomes a new marker; the HU watershed later gives the ostium and
    the corners back to whichever side they belong to.
    Returns (new label image, new label ids, ids touching the scan ends)."""
    lab = sitk.GetArrayFromImage(lab_img)
    ext = np.isin(lab, np.fromiter(exterior, dtype=lab.dtype))
    ext_img = sitk.GetImageFromArray(ext.view(np.uint8))
    ext_img.SetSpacing(tuple(float(v) for v in spacing_ijk))
    dist = sitk.SignedMaurerDistanceMap(ext_img, insideIsPositive=True, squaredDistance=False,
                                        useImageSpacing=True)
    cores = sitk.ConnectedComponent(sitk.BinaryThreshold(dist, p.neck_core_radius_mm, 1e9, 1, 0), True)
    dist_arr = sitk.GetArrayFromImage(dist)
    del dist
    core_arr = sitk.GetArrayFromImage(cores)
    side, ends = set(), set()
    for ax in range(3):                        # numpy axis 2 - ax is ijk axis ax
        for idx in (0, core_arr.shape[2 - ax] - 1):
            face = np.unique(np.take(core_arr, idx, axis=2 - ax)).tolist()
            (ends if ax == si_axis else side).update(face)
    radius = [max(1, int(round(p.neck_core_radius_mm / sp))) for sp in spacing_ijk]
    cstats = sitk.LabelShapeStatisticsImageFilter()
    cstats.Execute(cores)
    next_id = int(lab.max()) + 1
    new_ids, new_trunc = set(), set()
    for c in cstats.GetLabels():
        if c in side:
            continue
        # work in the core's bounding box grown by the radius
        bi, bj, bk, si, sj, sk = cstats.GetBoundingBox(c)
        grow = 3 * np.array(radius[::-1]) + 2
        lo = np.maximum(np.array([bk, bj, bi]) - grow, 0)
        hi = np.minimum(np.array([bk + sk, bj + sj, bi + si]) + grow, lab.shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        e = ext[sl]
        core = (core_arr[sl] == c)

        def dilate(m, r):
            return sitk.GetArrayFromImage(sitk.BinaryDilate(sitk.GetImageFromArray(m.view(np.uint8)), r,
                                                            sitk.sitkBall)).astype(bool)
        body = dilate(core, radius) & e                       # the opened chamber
        zone = dilate(core, [3 * r for r in radius]) & e      # where the neck is searched
        # distance-transform watershed inside the zone: chamber vs. the air beyond
        # it; the cut falls on the narrowest passage (the ostium)
        mk = np.zeros(e.shape, np.uint8)
        mk[body] = 1
        mk[e & ~zone] = 2
        if not (mk == 2).any():
            mk[e & ~dilate(zone, [1, 1, 1])[...]] = 2
        flood = np.where(e, -dist_arr[sl], 1e6).astype(np.float32)
        ws = sitk.GetArrayFromImage(sitk.MorphologicalWatershedFromMarkers(
            sitk.GetImageFromArray(flood), sitk.GetImageFromArray(mk), markWatershedLine=False, fullyConnected=False))
        body = (ws == 1) & e
        cc = body.sum() * voxel_cc
        if cc > 0:
            # a sinus is walled by tissue and meets the rest of the air only at
            # its ostium; a chunk carved out of open air shares a wide cut
            shell = dilate(body, [1, 1, 1]) & ~body
            open_frac = float((shell & e).sum()) / max(int(shell.sum()), 1)
            if _DEBUG is not None:
                _DEBUG.append((round(cc, 2), round(open_frac, 3)))
            if open_frac > p.neck_max_open_fraction:
                continue
        if not (p.neck_min_cc <= cc <= p.max_component_cc):
            continue
        sub = lab[sl]
        sub[body] = next_id
        new_ids.add(next_id)
        if c in ends:
            new_trunc.add(next_id)
        next_id += 1
    if not new_ids:
        return lab_img, set(), set()
    return sitk.GetImageFromArray(lab), new_ids, new_trunc


def _padding_mask(vol: np.ndarray, voxel_cc: float) -> Optional[np.ndarray]:
    """Voxels outside the reconstructed field of view. Scanners fill them with a
    constant far below air (-1024): -2048, -3024, or -3000 after gantry-tilt
    reformatting. Left in, they count as 'air' and glue every sinus they touch
    to the outside; so they are found (most frequent value below -1500 HU, in
    connected blocks larger than 1 cm3) and excluded."""
    sub = np.asarray(vol[::2, ::2, ::2])
    low = sub[sub < -1500]
    if low.size < 0.005 * sub.size:
        return None
    vals, counts = np.unique(low, return_counts=True)
    pad_value = float(vals[np.argmax(counts)])
    if counts.max() < 0.005 * sub.size:
        return None
    pad = vol <= pad_value + 100
    cc = sitk.ConnectedComponent(sitk.GetImageFromArray(pad.view(np.uint8)), False)
    min_vox = int(np.ceil(1.0 / voxel_cc))
    cc = sitk.RelabelComponent(cc, minimumObjectSize=min_vox)
    return sitk.GetArrayViewFromImage(cc) > 0


def _midline_x(vol: np.ndarray, ijk_to_ras: np.ndarray) -> Optional[float]:
    """RAS x of the head's left-right centre (centre of mass of soft tissue/bone)."""
    step = (2, 4, 4)
    sub = np.asarray(vol[::step[0], ::step[1], ::step[2]])
    idx = np.argwhere(sub > -300)
    if len(idx) < 100:
        return None
    c = idx.mean(0) * np.array(step)
    return float(_ijk_to_ras(ijk_to_ras, c[None, :])[0, 0])


def _ijk_to_ras(ijk_to_ras: np.ndarray, kji: np.ndarray) -> np.ndarray:
    """kji: (N,3) array in numpy (k, j, i) order -> (N,3) RAS."""
    ijk1 = np.c_[kji[:, ::-1], np.ones(len(kji))]
    return (ijk1 @ np.asarray(ijk_to_ras).T)[:, :3]


def _classify(comps: List[Component], p: AutoParams, warnings: List[str],
              midline_x: Optional[float] = None) -> Optional[dict]:
    """Assigns class ids in place. Returns the anatomical frame used, or None."""
    # 1) maxillary pair: largest min-volume left/right pair at the same height
    def find_pair(pool_a, pool_b, score_fn):
        best, best_score = None, 0.0
        lo, hi = p.maxillary_pair_dx_mm
        for a in pool_a:
            for b in pool_b:
                if a is b:
                    continue
                dx = a.centroid_ras[0] - b.centroid_ras[0]       # a = right (+x in RAS)
                if not (lo <= dx <= hi):
                    continue
                if abs(a.centroid_ras[1] - b.centroid_ras[1]) > p.maxillary_pair_tol_mm:
                    continue
                if abs(a.centroid_ras[2] - b.centroid_ras[2]) > p.maxillary_pair_tol_mm:
                    continue
                score = score_fn(a, b)
                if score > best_score:
                    best, best_score = (a, b), score
        return best

    big = [c for c in comps if c.strict_cc >= p.maxillary_min_cc]
    best = find_pair(big, big, lambda a, b: min(a.strict_cc, b.strict_cc))
    if best is None and midline_x is not None:
        # One maxillary sinus hypoplastic, opacified or still merged with the
        # airway: take the largest air chamber in the maxillary position on one
        # side of the head midline (from the tissue centre of mass), then look
        # for whatever air is at its mirror position.
        lateral = [c for c in comps if c.strict_cc >= 3.0
                   and 15.0 <= abs(c.centroid_ras[0] - midline_x) <= 55.0]
        if lateral:
            m = max(lateral, key=lambda c: c.strict_cc)
            mirror_x = 2 * midline_x - m.centroid_ras[0]
            twins = [c for c in comps if c is not m and not c.split and c.strict_cc >= 0.05
                     and abs(c.centroid_ras[0] - mirror_x) < 12
                     and abs(c.centroid_ras[0] - midline_x) >= 15      # not a nasal-cavity pocket
                     and abs(c.centroid_ras[1] - m.centroid_ras[1]) < p.maxillary_pair_tol_mm
                     and abs(c.centroid_ras[2] - m.centroid_ras[2]) < p.maxillary_pair_tol_mm]
            twin = max(twins, key=lambda c: c.strict_cc) if twins else None
            if twin is not None:
                best = (m, twin) if m.centroid_ras[0] > twin.centroid_ras[0] else (twin, m)
            else:
                # build the frame from one side: a virtual twin at the mirror position
                ghost = Component(marker=-1, class_id=0, strict_cc=0.0,
                                  centroid_ras=(mirror_x, m.centroid_ras[1], m.centroid_ras[2]))
                best = (m, ghost) if m.centroid_ras[0] > mirror_x else (ghost, m)
            warnings.append("Maksiller sinüslerden biri bulunamadı ya da çok küçük (hipoplazi / opasifikasyon "
                            "olabilir); sonucu kontrol edin.")

    if best is None:
        warnings.append("Maksiller sinüs çifti bulunamadı; bölgeler sınıflandırılamadı "
                        "(tüm hava boşlukları 'diğer' olarak bırakıldı).")
        for c in comps:
            c.class_id = OTHER_CLASS_ID
        return None

    right_max, left_max = best
    origin = (np.array(right_max.centroid_ras) + np.array(left_max.centroid_ras)) / 2.0
    D = float(right_max.centroid_ras[0] - left_max.centroid_ras[0])
    right_max.class_id, left_max.class_id = 1, 2

    for c in comps:
        dx, dy, dz = (np.array(c.centroid_ras) - origin).tolist()
        c.rel_mm = (dx, dy, dz)
        if c is right_max or c is left_max:
            continue
        right = dx >= 0
        ax = abs(dx)
        posterior_zone = (ax < p.midline_half_width_mm and -max(70.0, 1.5 * D) < dy < p.sphenoid_zone_rel_dy * D
                          and -8 < dz < 35)
        if dz > p.frontal_min_dz_mm and dy > -20 and ax < 45 and dz < 110:
            c.class_id = 3 if right else 4
        elif c.split:
            c.class_id = OTHER_CLASS_ID          # neck-split chunks: only maxillary/frontal are trusted
        elif posterior_zone:
            c.class_id = -1                      # sphenoid or posterior ethmoid: decided below
        elif (ax < p.midline_half_width_mm and dy < 25 and -5 <= dz <= p.frontal_min_dz_mm + 3):
            c.class_id = 7 if right else 8
        else:
            c.class_id = OTHER_CLASS_ID

    # Sphenoid vs posterior ethmoid. A fixed antero-posterior cut-off fails
    # (sphenoid and posterior ethmoid overlap in position from scan to scan), so
    # use anatomy instead: per side, the sphenoid is the LARGEST air cell in the
    # posterior midline zone; other cells count as sphenoid only if they lie as far
    # back as it does (septated sphenoid), the rest are posterior ethmoid cells.
    main = {}
    for side in (True, False):
        zone = [c for c in comps if c.class_id == -1 and (c.rel_mm[0] >= 0) == side]
        if zone:
            big = max(zone, key=lambda c: c.strict_cc)
            if big.strict_cc >= p.sphenoid_min_cc:
                main[side] = big
    if len(main) == 2 and abs(main[True].rel_mm[1] - main[False].rel_mm[1]) > 15:
        # one side's "largest" is far in front of the other: a posterior ethmoid
        # cell next to a sphenoid that lies mostly on the other side
        front = max(main.values(), key=lambda c: c.rel_mm[1])
        main = {k: v for k, v in main.items() if v is not front}
    for c in comps:
        if c.class_id != -1:
            continue
        side = c.rel_mm[0] >= 0
        m = main.get(side)
        if m is not None and (c is m or (c.rel_mm[1] < m.rel_mm[1] + 5 and abs(c.rel_mm[1] - m.rel_mm[1]) < 15)):
            c.class_id = 5 if side else 6
        elif c.rel_mm[2] >= -5 and c.rel_mm[1] > -max(45.0, D):
            c.class_id = 7 if side else 8
        else:
            c.class_id = OTHER_CLASS_ID

    for c in comps:
        if c.class_id in (7, 8) and c.strict_cc > p.ethmoid_max_component_cc:
            # too big for an ethmoid cell: most likely an isolated piece of nasal cavity
            c.class_id = OTHER_CLASS_ID
            warnings.append(f"Etmoid bölgesinde {c.strict_cc:.1f} cm3'lük büyük hava boşluğu "
                            "'diğer' olarak bırakıldı (izole nazal kavite olabilir).")

    return {"origin_ras": origin.tolist(), "maxillary_distance_mm": D}


def _max_inscribed_radius(region: np.ndarray, spacing_kji) -> float:
    idx = np.argwhere(region)
    lo = np.maximum(idx.min(0) - 1, 0)
    hi = idx.max(0) + 2
    sub = region[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.uint8)
    im = sitk.GetImageFromArray(sub)
    im.SetSpacing(tuple(float(s) for s in spacing_kji[::-1]))
    dist = sitk.SignedMaurerDistanceMap(im, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
    return float(sitk.GetArrayFromImage(dist).max())


# --------------------------------------------------------------------------- main

def auto_segment(volume: np.ndarray, ijk_to_ras: np.ndarray, params: Optional[AutoParams] = None,
                 progress=None) -> AutoResult:
    """volume: HU array in numpy (k, j, i) order (as slicer.util.arrayFromVolume returns).
    ijk_to_ras: 4x4 IJK->RAS matrix of that volume."""
    p = params or AutoParams()
    warnings: List[str] = []
    say = progress or (lambda msg: None)

    vol = np.asarray(volume)                   # no full-size float copy: large CBCTs are 200M+ voxels
    ijk_to_ras = np.asarray(ijk_to_ras, dtype=float)
    spacing_ijk = np.linalg.norm(ijk_to_ras[:3, :3], axis=0)
    spacing_kji = spacing_ijk[::-1]
    voxel_cc = float(np.prod(spacing_ijk)) / 1000.0

    air_hu, tissue_hu, est_strict, est_incl = estimate_thresholds(vol)
    strict_hu = est_strict if p.strict_hu is None else float(p.strict_hu)
    incl_hu = est_incl if p.inclusive_hu is None else float(p.inclusive_hu)
    if incl_hu < strict_hu:
        incl_hu = strict_hu

    # ---- 1. strict islands = markers
    say(f"Katı eşik {strict_hu:.0f} HU ile hava adacıkları bulunuyor")
    pad = _padding_mask(vol, voxel_cc)
    air = vol < strict_hu
    if pad is not None:
        air &= ~pad
    lab_img = sitk.ConnectedComponent(sitk.GetImageFromArray(air.view(np.uint8)), False)
    del air

    # Islands touching the side faces of the volume are outside air / airway.
    # Islands touching only the cranial or caudal face are sinuses cut by the
    # scan range (common on brain CT: maxillary floor missing); keep them but flag
    # them, because their volume is incomplete.
    si_axis = int(np.argmax(np.abs(ijk_to_ras[2, :3])))         # ijk axis closest to S-I
    size = lab_img.GetSize()
    side_faces, end_faces = [], []
    for ax in range(3):
        for idx in (0, size[ax] - 1):
            sl_ = [slice(None)] * 3
            sl_[ax] = idx
            face = np.unique(sitk.GetArrayFromImage(lab_img[tuple(sl_)]))
            (end_faces if ax == si_axis else side_faces).append(face)
    exterior = set(np.concatenate(side_faces).tolist()) - {0}
    truncated = set(np.concatenate(end_faces).tolist()) - {0} - exterior
    if pad is not None:
        # islands that touch the reconstruction padding (outside the scan FOV,
        # or the wedges left by gantry-tilt reformatting) are cut as well
        dil = sitk.BinaryDilate(sitk.GetImageFromArray(pad.view(np.uint8)), [1, 1, 1])
        touched = sitk.Mask(lab_img, dil)
        truncated |= set(np.unique(sitk.GetArrayViewFromImage(touched)).tolist()) - {0} - exterior
        del dil, touched, pad

    # air bodies too large to be a sinus (airway closed off from the outside by
    # the scan range, air around the head inside a padded FOV) count as exterior
    # before neck splitting, so sinuses hanging off them can be cut free too
    stats0 = sitk.LabelShapeStatisticsImageFilter()
    stats0.Execute(lab_img)
    for l in stats0.GetLabels():
        if stats0.GetNumberOfPixels(l) * voxel_cc > p.max_component_cc:
            exterior.add(l)
    del stats0

    split_ids = set()
    if p.neck_core_radius_mm > 0 and exterior:
        say("Açık ostiumlar boyun noktasından ayrılıyor")
        lab_img, split_ids, split_trunc = _split_necks(lab_img, exterior, si_axis, spacing_ijk, voxel_cc, p)
        truncated |= split_trunc

    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(lab_img)                                    # unit spacing -> index (i, j, k)
    comps: List[Component] = []
    cand_labels = []
    bboxes = {}
    for l in stats.GetLabels():
        if l in exterior:
            continue
        cc = stats.GetNumberOfPixels(l) * voxel_cc
        if cc < p.min_marker_cc:
            continue
        if cc > p.max_component_cc:
            exterior.add(l)
            continue
        ci, cj, ck = stats.GetCentroid(l)
        ras = _ijk_to_ras(ijk_to_ras, np.array([[ck, cj, ci]]))[0]
        comps.append(Component(marker=len(comps) + 2, class_id=0, strict_cc=cc,
                               centroid_ras=tuple(float(v) for v in ras), truncated=l in truncated,
                               split=l in split_ids))
        cand_labels.append(l)
        bboxes[comps[-1].marker] = stats.GetBoundingBox(l)  # (i, j, k, size_i, size_j, size_k)

    if not comps:
        warnings.append("Kapalı hava boşluğu bulunamadı (katı eşik çok düşük olabilir).")
        return AutoResult(np.zeros(vol.shape, np.uint8), [], strict_hu, incl_hu, air_hu, tissue_hu, warnings)

    # ---- 3. anatomy (done on strict centroids: cheap, and fixes the crop)
    frame = _classify(comps, p, warnings, _midline_x(vol, ijk_to_ras))
    # A neck-split region is trusted only as a maxillary or frontal sinus; any other
    # split-off chunk (nasopharynx, wide parts of the nasal cavity) goes back to
    # the airway so it competes as exterior air in the watershed.
    keep = [(c, l) for c, l in zip(comps, cand_labels) if not (c.split and c.class_id not in (1, 2, 3, 4))]
    for c, l in zip(comps, cand_labels):
        if c.split and c.class_id not in (1, 2, 3, 4):
            exterior.add(l)
    comps = [c for c, _ in keep]
    cand_labels = [l for _, l in keep]
    cut = [c for c in comps if c.truncated and c.class_id != OTHER_CLASS_ID]
    if cut:
        warnings.append("Tarama sınırında kesilen bileşen var; hacmi eksik ölçülür (tabloda * ile işaretli).")

    # ---- 2. watershed growth to the inclusive boundary, inside a crop
    say(f"Kapsayıcı eşik {incl_hu:.0f} HU'ya kadar havza (watershed) büyütmesi")
    use = [c.marker for c in comps if c.class_id != OTHER_CLASS_ID]
    if not use:
        return AutoResult(np.zeros(vol.shape, np.uint8), comps, strict_hu, incl_hu, air_hu, tissue_hu,
                          warnings, frame)
    bb = np.array([bboxes[m] for m in use])
    lo_ijk = bb[:, :3].min(0)
    hi_ijk = (bb[:, :3] + bb[:, 3:]).max(0)
    margin = np.ceil(p.crop_margin_mm / spacing_ijk).astype(int)
    lo_ijk = np.maximum(lo_ijk - margin, 0)
    hi_ijk = np.minimum(hi_ijk + margin, np.array(size))
    lo, hi = lo_ijk[::-1], hi_ijk[::-1]
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))

    lab = sitk.GetArrayFromImage(lab_img[int(lo_ijk[0]):int(hi_ijk[0]),
                                         int(lo_ijk[1]):int(hi_ijk[1]),
                                         int(lo_ijk[2]):int(hi_ijk[2])])
    del lab_img
    lut = np.zeros(max(max(stats.GetLabels(), default=0), int(lab.max())) + 1,
                   dtype=np.uint16 if len(comps) < 65000 else np.uint32)
    for l in exterior:
        lut[l] = EXTERIOR
    for c, l in zip(comps, cand_labels):
        lut[l] = c.marker

    crop = vol[sl].astype(np.float32)
    incl = crop < incl_hu
    markers = lut[lab]
    del lab
    # crop faces that cut through air belong to the exterior, as in the full volume
    crop[~incl] = 3000.0                     # flood image: tissue/bone is one high plateau
    ws = sitk.GetArrayFromImage(sitk.MorphologicalWatershedFromMarkers(
        sitk.GetImageFromArray(crop), sitk.GetImageFromArray(markers),
        markWatershedLine=False, fullyConnected=False))
    ws[~incl] = 0

    # keep, per component, only the part connected to its own marker
    comp_map = np.zeros(ws.shape, np.uint16)
    by_marker = {c.marker: c for c in comps}
    present = np.unique(ws)
    for m in present:
        if m <= EXTERIOR or m not in by_marker:
            continue
        region = ws == m
        rl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(region.astype(np.uint8)), False))
        keep_ids = np.unique(rl[markers == m])
        keep_ids = keep_ids[keep_ids > 0]
        region = np.isin(rl, keep_ids)
        c = by_marker[m]
        c.final_cc = float(region.sum()) * voxel_cc
        if c.final_cc < p.min_report_cc:
            continue
        comp_map[region] = m
        if c.class_id in (7, 8):
            c.radius_mm = _max_inscribed_radius(region, spacing_kji)
            if c.rel_mm[2] < p.ethmoid_min_dz_mm or c.radius_mm < p.ethmoid_min_radius_mm:
                c.class_id = OTHER_CLASS_ID      # meatal air sheet, not an ethmoid cell

    comps = [c for c in comps if c.final_cc >= p.min_report_cc]
    result = AutoResult(np.zeros(vol.shape, np.uint8), comps, strict_hu, incl_hu, air_hu, tissue_hu,
                        warnings, frame, comp_map, sl)
    result.rebuild_labelmap(include_other=True)
    return result
