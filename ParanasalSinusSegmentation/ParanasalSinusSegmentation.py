import csv
import logging
import os
import sys

import numpy as np
import qt
import ctk
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)

# "Reload" in Slicer only re-executes this file; purge the cached package so
# edits to sinus_core are picked up without restarting Slicer.
for _m in list(sys.modules):
    if _m == "sinus_core" or _m.startswith("sinus_core."):
        del sys.modules[_m]

from sinus_core import (  # noqa: E402
    OTHER_CLASS_ID,
    OTHER_NAME_TR,
    SINUS_CLASSES,
    AutoParams,
    auto_segment,
    class_by_id,
    class_name_tr,
)
from sinus_core.anatomy import OTHER_COLOR  # noqa: E402

CLASS_CHOICES = [(c.id, c.name_tr) for c in SINUS_CLASSES] + [(OTHER_CLASS_ID, OTHER_NAME_TR)]


#
# Module
#

class ParanasalSinusSegmentation(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "Paranasal Sinus Segmentation"
        self.parent.categories = ["Segmentation"]
        self.parent.dependencies = ["SegmentStatistics"]
        self.parent.contributors = ["Niyazi Acer (github.com/niyaziacer)"]
        self.parent.helpText = (
            "Paranazal sinüsleri (maksiller, frontal, sfenoid, etmoid; sağ/sol) BT'den tohum noktası "
            "olmadan segmente eder: katı eşikte kapalı hava adacıkları işaretleyici olur, havza "
            "(watershed) büyütmesi bunları yarı-maksimum sınırına kadar ostiumlardan sızmadan büyütür, "
            "ardından maksiller çifte göre anatomik konumla adlandırılır. Hacim (cm³) ve yüzey alanı "
            "(mm²) raporlanır. https://github.com/niyaziacer/SlicerParanasalSinusSegmentation"
        )
        self.parent.acknowledgementText = "3D Slicer, SimpleITK ve SegmentStatistics altyapısıyla geliştirilmiştir."


#
# Widget
#

class ParanasalSinusSegmentationWidget(ScriptedLoadableModuleWidget):
    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        self.logic = None
        self.result = None
        self.resultVolumeNode = None
        self.segNode = None
        self.lastRows = []
        self._tableComponents = []

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = ParanasalSinusSegmentationLogic()

        # ---- input / output
        io = ctk.ctkCollapsibleButton()
        io.text = "Giriş / Çıkış"
        self.layout.addWidget(io)
        form = qt.QFormLayout(io)

        self.inputSelector = slicer.qMRMLNodeComboBox()
        self.inputSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.inputSelector.addEnabled = False
        self.inputSelector.removeEnabled = False
        self.inputSelector.noneEnabled = False
        self.inputSelector.setMRMLScene(slicer.mrmlScene)
        self.inputSelector.setToolTip("BT hacmi (HU)")
        form.addRow("BT hacmi:", self.inputSelector)

        self.segSelector = slicer.qMRMLNodeComboBox()
        self.segSelector.nodeTypes = ["vtkMRMLSegmentationNode"]
        self.segSelector.addEnabled = True
        self.segSelector.renameEnabled = True
        self.segSelector.removeEnabled = False
        self.segSelector.noneEnabled = True
        self.segSelector.noneDisplay = "(yeni oluştur)"
        self.segSelector.setMRMLScene(slicer.mrmlScene)
        form.addRow("Segmentasyon:", self.segSelector)

        # ---- thresholds
        thr = ctk.ctkCollapsibleButton()
        thr.text = "Eşikler"
        self.layout.addWidget(thr)
        tform = qt.QFormLayout(thr)

        self.autoThresholdCheck = qt.QCheckBox("Görüntüden otomatik hesapla")
        self.autoThresholdCheck.checked = True
        self.autoThresholdCheck.setToolTip(
            "Hava ve yumuşak doku tepe değerlerinden: katı = %15, kapsayıcı = %50 (yarı-maksimum) noktası.")
        tform.addRow(self.autoThresholdCheck)

        self.strictSpin = qt.QDoubleSpinBox()
        self.strictSpin.setRange(-1200, 0)
        self.strictSpin.setDecimals(0)
        self.strictSpin.setSuffix(" HU")
        self.strictSpin.value = -850
        self.strictSpin.setToolTip("Ayırma eşiği: bunun altındaki kapalı hava adacıkları işaretleyici olur. "
                                   "Sinüsler birbirine/burun boşluğuna yapışıyorsa düşürün (örn. -900).")
        tform.addRow("Katı eşik (ayırma):", self.strictSpin)

        self.inclSpin = qt.QDoubleSpinBox()
        self.inclSpin.setRange(-1200, 0)
        self.inclSpin.setDecimals(0)
        self.inclSpin.setSuffix(" HU")
        self.inclSpin.value = -480
        self.inclSpin.setToolTip("Sınır eşiği: sinüs duvarı bu değerde çizilir (hacmi belirleyen eşik).")
        tform.addRow("Kapsayıcı eşik (sınır):", self.inclSpin)

        self.includeOtherCheck = qt.QCheckBox("Sınıflanamayan hava boşluklarını da segment olarak ekle")
        tform.addRow(self.includeOtherCheck)

        self.autoThresholdCheck.toggled.connect(self._updateThresholdWidgets)
        self._updateThresholdWidgets()

        # ---- run
        self.applyButton = qt.QPushButton("Segmentasyonu Çalıştır")
        self.applyButton.setStyleSheet("font-weight: bold; padding: 6px;")
        self.layout.addWidget(self.applyButton)
        self.statusLabel = qt.QLabel("")
        self.statusLabel.wordWrap = True
        self.layout.addWidget(self.statusLabel)

        # ---- components (review / reassign)
        comp = ctk.ctkCollapsibleButton()
        comp.text = "Bileşenler (kontrol ve düzeltme)"
        comp.collapsed = True
        self.layout.addWidget(comp)
        cl = qt.QVBoxLayout(comp)
        hint = qt.QLabel("Satıra tıklayınca kesitler o bileşene gider. Yanlış sınıflanan bileşenin "
                         "sınıfını değiştirip 'Sınıfları uygula'ya basın. * = tarama sınırında kesilmiş "
                         "(hacim eksik).")
        hint.wordWrap = True
        cl.addWidget(hint)
        self.compTable = qt.QTableWidget()
        self.compTable.setColumnCount(5)
        self.compTable.setHorizontalHeaderLabels(["#", "Sınıf", "Hacim (cm³)", "dX/dY/dZ (mm)", "Katı (cm³)"])
        self.compTable.horizontalHeader().setStretchLastSection(True)
        self.compTable.setMinimumHeight(220)
        cl.addWidget(self.compTable)
        self.reassignButton = qt.QPushButton("Sınıfları uygula")
        self.reassignButton.enabled = False
        cl.addWidget(self.reassignButton)

        # ---- results
        res = ctk.ctkCollapsibleButton()
        res.text = "Sonuçlar"
        self.layout.addWidget(res)
        rl = qt.QVBoxLayout(res)
        self.resultsTable = qt.QTableWidget()
        self.resultsTable.setColumnCount(4)
        self.resultsTable.setHorizontalHeaderLabels(["Sinüs", "Hacim (cm³)", "Yüzey (mm²)", "Bileşen"])
        self.resultsTable.horizontalHeader().setStretchLastSection(True)
        self.resultsTable.setMinimumHeight(240)
        rl.addWidget(self.resultsTable)
        self.exportButton = qt.QPushButton("CSV olarak dışa aktar")
        self.exportButton.enabled = False
        rl.addWidget(self.exportButton)

        self.layout.addStretch(1)

        self.applyButton.clicked.connect(self.onApply)
        self.reassignButton.clicked.connect(self.onReassign)
        self.exportButton.clicked.connect(self.onExport)
        self.compTable.cellClicked.connect(self.onComponentClicked)
        self.inputSelector.currentNodeChanged.connect(lambda n: setattr(self.applyButton, "enabled", n is not None))
        self.applyButton.enabled = self.inputSelector.currentNode() is not None

    def _updateThresholdWidgets(self, *_):
        manual = not self.autoThresholdCheck.checked
        self.strictSpin.enabled = manual
        self.inclSpin.enabled = manual

    # -- actions ---------------------------------------------------------------

    def onApply(self):
        volumeNode = self.inputSelector.currentNode()
        if volumeNode is None:
            return
        segNode = self.segSelector.currentNode()
        if segNode is None:
            segNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode",
                                                         volumeNode.GetName() + "_sinuses")
            self.segSelector.setCurrentNode(segNode)

        params = AutoParams()
        if not self.autoThresholdCheck.checked:
            params.strict_hu = self.strictSpin.value
            params.inclusive_hu = self.inclSpin.value

        def progress(msg):
            self.statusLabel.text = msg
            slicer.app.processEvents()

        with slicer.util.tryWithErrorDisplay("Sinüs segmentasyonu başarısız oldu.", waitCursor=True):
            self.result = self.logic.run(volumeNode, segNode, params,
                                         includeOther=self.includeOtherCheck.checked, progress=progress)
            self.resultVolumeNode = volumeNode
            self.segNode = segNode
            self.strictSpin.value = self.result.strict_hu
            self.inclSpin.value = self.result.inclusive_hu
            msg = (f"Tamamlandı. Hava ≈ {self.result.air_hu:.0f} HU, yumuşak doku ≈ {self.result.tissue_hu:.0f} HU; "
                   f"katı eşik {self.result.strict_hu:.0f}, kapsayıcı eşik {self.result.inclusive_hu:.0f} HU.")
            missing = [c.name_tr for c in SINUS_CLASSES
                       if not any(k.class_id == c.id for k in self.result.components)]
            if missing:
                msg += "\nBulunamayan: " + ", ".join(missing) + " (agenezi / opasifikasyon olabilir)."
            if self.result.warnings:
                msg += "\n⚠ " + "\n⚠ ".join(self.result.warnings)
            self.statusLabel.text = msg
            self._fillComponentTable()
            self._updateResults()

    def onReassign(self):
        if self.result is None:
            return
        for row, comp in enumerate(self._tableComponents):
            combo = self.compTable.cellWidget(row, 1)
            comp.class_id = combo.itemData(combo.currentIndex)
        with slicer.util.tryWithErrorDisplay("Sınıflar uygulanamadı.", waitCursor=True):
            self.logic.writeSegments(self.result, self.resultVolumeNode, self.segNode,
                                     includeOther=self.includeOtherCheck.checked)
            self._updateResults()

    def onComponentClicked(self, row, col):
        if self.result is None or row >= len(self._tableComponents):
            return
        x, y, z = self._tableComponents[row].centroid_ras
        slicer.modules.markups.logic().JumpSlicesToLocation(x, y, z, True)

    def onExport(self):
        path = qt.QFileDialog.getSaveFileName(None, "CSV kaydet", "sinus_sonuclari.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["Sinüs", "Hacim (cm3)", "Yüzey (mm2)", "Bileşen sayısı",
                        "Katı eşik (HU)", "Kapsayıcı eşik (HU)"])
            def num(x, fmt):  # Turkish Excel: ';' separator, ',' decimal
                return "" if x is None else format(x, fmt).replace(".", ",")
            for name, vol, surf, n in self.lastRows:
                w.writerow([name, num(vol, ".3f"), num(surf, ".1f"), n,
                            num(self.result.strict_hu, ".0f"), num(self.result.inclusive_hu, ".0f")])
        self.statusLabel.text = f"Kaydedildi: {path}"

    # -- tables ----------------------------------------------------------------

    def _fillComponentTable(self):
        comps = sorted(self.result.components, key=lambda c: (c.class_id, -c.final_cc))
        self._tableComponents = comps
        t = self.compTable
        t.setRowCount(len(comps))
        for row, c in enumerate(comps):
            t.setItem(row, 0, qt.QTableWidgetItem(str(c.marker)))
            combo = qt.QComboBox()
            for cid, name in CLASS_CHOICES:
                combo.addItem(name, cid)
            combo.setCurrentIndex([cid for cid, _ in CLASS_CHOICES].index(c.class_id))
            t.setCellWidget(row, 1, combo)
            t.setItem(row, 2, qt.QTableWidgetItem(f"{c.final_cc:.2f}" + (" *" if c.truncated else "")))
            t.setItem(row, 3, qt.QTableWidgetItem("/".join(f"{v:.0f}" for v in c.rel_mm)))
            t.setItem(row, 4, qt.QTableWidgetItem(f"{c.strict_cc:.2f}"))
        t.resizeColumnsToContents()
        self.reassignButton.enabled = bool(comps)

    def _updateResults(self):
        stats = self.logic.computeStatistics(self.segNode)
        counts = {}
        for c in self.result.components:
            counts[class_name_tr(c.class_id)] = counts.get(class_name_tr(c.class_id), 0) + 1
        self.lastRows = [(name, vol, surf, counts.get(name, 0)) for name, vol, surf in stats]
        t = self.resultsTable
        t.setRowCount(len(self.lastRows))
        for row, (name, vol, surf, n) in enumerate(self.lastRows):
            t.setItem(row, 0, qt.QTableWidgetItem(name))
            t.setItem(row, 1, qt.QTableWidgetItem("" if vol is None else f"{vol:.2f}"))
            t.setItem(row, 2, qt.QTableWidgetItem("" if surf is None else f"{surf:.0f}"))
            t.setItem(row, 3, qt.QTableWidgetItem(str(n)))
        t.resizeColumnsToContents()
        self.exportButton.enabled = bool(self.lastRows)


#
# Logic
#

class ParanasalSinusSegmentationLogic(ScriptedLoadableModuleLogic):

    SEGMENT_ID_PREFIX = "sinus_"

    def run(self, volumeNode, segNode, params=None, includeOther=False, progress=None):
        vol = slicer.util.arrayFromVolume(volumeNode)          # (k, j, i)
        m = vtk_matrix_to_numpy(volumeNode)
        result = auto_segment(vol, m, params, progress=progress)
        if progress:
            progress("Segmentler yazılıyor")
        self.writeSegments(result, volumeNode, segNode, includeOther)
        return result

    def writeSegments(self, result, volumeNode, segNode, includeOther=False):
        labelmap = result.rebuild_labelmap(include_other=includeOther)
        if segNode.GetDisplayNode() is None:
            segNode.CreateDefaultDisplayNodes()
        segNode.SetReferenceImageGeometryParameterFromVolumeNode(volumeNode)
        segmentation = segNode.GetSegmentation()
        # remove the segments this module made earlier; leave the user's own segments alone
        for sid in list(segmentation.GetSegmentIDs()):
            if sid.startswith(self.SEGMENT_ID_PREFIX):
                segmentation.RemoveSegment(sid)

        entries = [(c.id, c.key, c.name_tr, c.color) for c in SINUS_CLASSES]
        if includeOther:
            entries.append((OTHER_CLASS_ID, "other", OTHER_NAME_TR, OTHER_COLOR))
        for cid, key, name, color in entries:
            mask = labelmap == cid
            if not mask.any():
                continue
            sid = self.SEGMENT_ID_PREFIX + key
            segmentation.AddEmptySegment(sid, name, color)
            slicer.util.updateSegmentBinaryLabelmapFromArray(mask.astype(np.uint8), segNode, sid, volumeNode)
        segNode.CreateClosedSurfaceRepresentation()
        segNode.GetDisplayNode().SetOpacity3D(1.0)

    def computeStatistics(self, segNode):
        """[(name, volume_cm3, surface_mm2)] for this module's segments, via SegmentStatistics."""
        import SegmentStatistics
        logic = SegmentStatistics.SegmentStatisticsLogic()
        pn = logic.getParameterNode()
        pn.SetParameter("Segmentation", segNode.GetID())
        pn.SetParameter("LabelmapSegmentStatisticsPlugin.enabled", "True")
        pn.SetParameter("ClosedSurfaceSegmentStatisticsPlugin.enabled", "True")
        pn.SetParameter("ScalarVolumeSegmentStatisticsPlugin.enabled", "False")
        logic.computeStatistics()
        stats = logic.getStatistics()
        rows = []
        for sid in stats["SegmentIDs"]:
            if not sid.startswith(self.SEGMENT_ID_PREFIX):
                continue
            name = segNode.GetSegmentation().GetSegment(sid).GetName()
            vol = stats.get((sid, "LabelmapSegmentStatisticsPlugin.volume_cm3"))
            surf = stats.get((sid, "ClosedSurfaceSegmentStatisticsPlugin.surface_mm2"))
            rows.append((name, vol, surf))
        return rows


def vtk_matrix_to_numpy(volumeNode):
    import vtk
    m = vtk.vtkMatrix4x4()
    volumeNode.GetIJKToRASMatrix(m)
    return np.array([[m.GetElement(r, c) for c in range(4)] for r in range(4)])


#
# Test
#

class ParanasalSinusSegmentationTest(ScriptedLoadableModuleTest):
    """Synthetic head phantom: a water-filled box with air outside, a nasal airway
    open to the outside, and paired 'sinuses' connected to the airway by thin
    ostia. Checks that every sinus is found, separated from the airway and named."""

    def setUp(self):
        slicer.mrmlScene.Clear()

    def runTest(self):
        self.setUp()
        self.test_phantom()

    def test_phantom(self):
        from sinus_core.phantom import make_phantom
        vol = make_phantom()
        node = slicer.util.addVolumeFromArray(vol, ijkToRAS=np.diag([-1.0, -1.0, 1.0, 1.0]), name="phantom")
        # addVolumeFromArray takes an IJK->RAS; with spacing 1 mm the diag above is an LPS-oriented grid
        seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        result = ParanasalSinusSegmentationLogic().run(node, seg)
        found = {c.class_id for c in result.components}
        for cid in (1, 2, 3, 4, 5, 6):
            self.assertIn(cid, found, f"class {cid} not found")
        self.delayDisplay("Phantom test passed")
