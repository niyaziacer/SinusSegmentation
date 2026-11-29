# ParanasalSinusSegmentation

A [3D Slicer](https://www.slicer.org/) extension that automatically segments the
paranasal sinuses — maxillary, frontal, sphenoid and ethmoid, right and left —
on head CT, **without seed points**, and reports the volume (cm³) and surface
area (mm²) of each sinus.

![Paranasal Sinus Segmentation module in 3D Slicer](docs/slicer_screenshot.png)

## Module

**Paranasal Sinus Segmentation** (category *Segmentation*): select a CT volume
and click *Run*. The module creates one segment per sinus, lists every air
component so misnamed ones can be reassigned in one click, and exports volumes
and surface areas to CSV.

![Automatic result (colour) vs manual segmentation (white)](docs/case_A.png)

## Method

Sinus air (≈ −1000 HU) is easy to separate from tissue on CT. The difficulty is
that every sinus opens into the nasal airway, and through it to the air around
the head, via a narrow ostium. The usual manual workflow (Segment Editor:
*Threshold* → *Islands / split islands to segments* → rename) works only when the
threshold is strict enough to close the ostia by partial volume — but that same
strict threshold pulls the sinus walls inward, so the measured volume depends on
whichever threshold happened to separate that particular scan.

The module splits the problem into three steps:

1. **Markers (separation).** Threshold at a *strict* level (default: 15 % of the
   way from the air peak to the soft-tissue peak, ≈ −850 HU). 6-connected
   components touching the volume border are the outside air plus the nasal
   airway. Every other component is an enclosed air pocket and becomes a marker.
   This is the manual "split islands" step, done automatically.
2. **Boundary (volume).** A marker-controlled watershed on the HU image, limited
   to an *inclusive* threshold (default: half-way between air and soft tissue,
   ≈ −480 HU, the partial-volume midpoint). Each sinus grows out to the half-max
   boundary. Where two regions (or a sinus and the airway) meet at an ostium,
   the growth stops at the HU saddle instead of leaking through.
3. **Naming (anatomy).** The maxillary sinuses are found as the largest
   left/right pair at the same height. Their midpoint and their separation define
   a patient frame, and frontal, sphenoid and ethmoid components are assigned by
   their position in it. Thin air sheets in the nasal meatuses are rejected
   because they lie low and have a small inscribed radius. Anything that fits
   nowhere (mastoid, oral or nasopharyngeal air) is kept as *other*, not dropped.

Voxels outside the reconstructed field of view (constant padding such as −2048,
−3024, or the −3000 wedges left by gantry-tilt reformatting) are detected and
excluded, so they cannot glue a sinus to the outside. Sinuses cut by the
cranial/caudal end of the scan or by that padding are still segmented, but are
flagged (`*`) because their volume is incomplete.

Both thresholds are estimated from each image (air and soft-tissue medians), so
they follow the scanner calibration and the reconstruction kernel. You can also
set them by hand.

The algorithm (`ParanasalSinusSegmentation/sinus_core/`) depends only on numpy and
SimpleITK, which both ship with Slicer, so it also runs and is tested outside Slicer.

## Validation (2 scans, manual segmentation by the author)

The manual segmentations were made with Threshold + split islands, at ≤ −640 HU
(scan A, sharp kernel) and −1024…−848 HU (scan B).

| | A: Dice (default thresholds) | B: Dice (manual thresholds reproduced) | B: Dice (default thresholds) |
|---|---|---|---|
| Maxillary R / L | 0.987 / 0.984 | — ¹ / 1.000 | — ¹ / 0.875 |
| Frontal R / L | 0.988 / 0.986 | — ¹ / 1.000 | — ¹ / 0.848 |
| Sphenoid R / L | 0.987 / 0.982 | 1.000 / 1.000 | 0.873 / 0.858 |

* Every manually labelled region was assigned the same anatomical class
  automatically, and 100 % of the manual voxels lie inside the automatic result.
* ¹ In scan B, the manual right frontal sinus had been named "sağ sinus maxillaris".
  The automatic labelling assigned it to the right frontal sinus.
* In scan B, the volumes at −480 HU are 25–35 % larger than at −848 HU. **The
  boundary threshold, not the separation, decides the volume.** Report it in
  your methods. It is written to the CSV export.
* Ethmoid: the automatic result includes all ethmoid cells. The manual
  segmentations included only some of them, so ethmoid Dice is not meaningful here.

### NasalSeg (maxillary sinuses, expert labels)

[NasalSeg](https://zenodo.org/records/13893419) (CC BY 4.0) provides 130 CT
scans, but only **107 are unique**: 23 images are byte-identical duplicates of
another case (e.g. P002 = P003), so they are excluded here. The label values in
the files are 1 = right maxillary, 2 = left maxillary, 3/4 = right/left nasal
cavity, 5 = nasopharynx, which differs from the order on the Zenodo page. The
volumes are tightly cropped around the nose and have 1.5 mm slices.

The run used default settings and no manual input (`scripts/validate_nasalseg.py`):

| | |
|---|---|
| Maxillary sinuses found | 201 / 214 |
| Dice (found) | median 0.952, IQR 0.941–0.960 |
| Volume, automatic − expert (Dice ≥ 0.8, n = 197) | mean +0.08 cm³, 95 % limits of agreement −1.24 … +1.39 cm³, r = 0.995 |
| Leak into the expert nasal-cavity label > 5 % | 3 sinuses |
| HU at the expert boundary (inner/outer shell midpoint) | median −428 (IQR −467 … −368) |

The default boundary threshold (≈ −480 HU) is close to where the experts drew
the wall, which explains the small volume bias. On this dataset about 40 % of
the maxillary sinuses stayed connected to the nasal airway at the strict
threshold, so the neck-splitting step (distance-transform cut at the ostium)
was needed for them. The misses are mostly hypoplastic or nearly opacified
sinuses (< 2 cm³ of air). See `docs/nasalseg_validation.png`.

Additional test: Slicer sample data **CTBrain** (gantry-tilted head CT, 2.5 mm
slices, scan ends mid-maxilla). All eight sinuses were found and named
correctly, and both maxillary sinuses were flagged as truncated
([figure](docs/case_CTBrain.png)). Dental CBCT (Slicer *CBCTDentalSurgery*,
*CBCT-MR Head*) is **not supported**: the volume is not in HU, or the
field-of-view edge is air-valued and cuts through the sinuses.

Reproduce with:

```bash
pip install numpy SimpleITK nibabel pynrrd matplotlib
python scripts/test_phantom.py                                  # synthetic phantom
python scripts/validate_against_manual.py CT.nii.gz Manual.seg.nrrd [--strict -848 --inclusive -848]
python scripts/make_figure.py CT.nii.gz Manual.seg.nrrd out.png
python scripts/run_on_image.py any_CT.nrrd out.png          # no manual reference needed
```

## Installation

Install **ParanasalSinusSegmentation** from the Extensions Manager (once it is
listed), or for development: in Slicer, go to **Edit → Application Settings →
Modules → Additional module paths**, add the inner `ParanasalSinusSegmentation`
folder (the one that contains `ParanasalSinusSegmentation.py`), and restart
Slicer. The module appears under **Segmentation → Paranasal Sinus Segmentation**.

No extra Python packages are needed: the module uses only numpy and SimpleITK,
which ship with Slicer. Nothing is downloaded and no data leaves the computer.

## Usage

1. Load the CT and open **Paranasal Sinus Segmentation**.
2. Choose the CT and, optionally, an existing segmentation. Leave it empty to
   create a new one. Only this module's own segments are replaced on re-runs.
3. Click **Apply**. It takes about 10 s on a 512×512×200 scan.
4. Check the result under **Components**. Clicking a row moves the slice views to
   that air pocket. If one is misnamed, change its class and click
   **Apply classes**. Nothing is recomputed.
5. Volumes and surface areas appear under **Results**. **Export to CSV** writes
   them together with both thresholds.

Segments are named with Terminologia Anatomica terms (e.g. *Sinus maxillaris
dexter*, *Cellulae ethmoidales sinistrae*).

If two sinuses come out merged, lower the strict threshold (e.g. −900 HU). If
the walls look eroded, raise the inclusive threshold.

## Known limitations

* Volumes are incomplete for sinuses cut by the scan range (flagged `*`).
* A sinus that stays connected to the airway is cut free at its narrowest
  neck (ball radius 4 mm). This works for natural ostia. It can fail after wide
  antrostomy, where there is no neck, and it is applied only to maxillary and
  frontal sinuses.
* Fully opacified sinuses contain no air and are reported as missing.
  Segmenting mucosal disease is a different problem (soft-tissue HU).
* The anatomical rules assume a roughly standard head position. Strong tilt can
  mislabel frontal, ethmoid or sphenoid components. The component table is there
  to fix this.
* The rules were tuned on two adult scans and need validation on a larger
  series. Children, whose sinuses are still developing, have not been tested.

## Related work

* [rheadkaul/SinusSegment](https://github.com/rheadkaul/SinusSegment) — UNet++
  for the maxillary, anterior/posterior ethmoid, sphenoid and frontal sinuses and the
  nasal cavity. Needs a CUDA GPU, and no license is stated.
* [NasalSeg dataset](https://zenodo.org/records/13893419) — 130 CT scans with
  nasal cavity, nasopharynx and maxillary sinus labels. Useful for validation.
* [PARASIDE](https://arxiv.org/abs/2501.14514) — paranasal sinus air and soft
  tissue segmentation on T1 MRI.

## License

MIT License — see [LICENSE](LICENSE).
