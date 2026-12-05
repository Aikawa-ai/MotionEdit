"""ボーン一覧。"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, QTreeWidgetItem

from ..core.motion import MotionClip

_CH_COLORS = (
    QColor("#60a5fa"),   # T: sky blue
    QColor("#34d399"),   # R: emerald
    QColor("#fbbf24"),   # S: amber
)
_COL_ROOT = QColor("#93c5fd")
_COL_ANIM = QColor("#e5e7eb")
_COL_STATIC = QColor("#8b949e")


class BoneTree(QTreeWidget):
    boneSelected = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderLabels(["ボーン名", "T", "R", "S"])
        self.setIndentation(14)
        self.setUniformRowHeights(True)
        self.setAnimated(True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setRootIsDecorated(True)

        hdr = self.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3):
            hdr.setSectionResizeMode(c, QHeaderView.Fixed)
            self.setColumnWidth(c, 24)
            self.headerItem().setTextAlignment(c, Qt.AlignCenter)

        self._items: dict[int, QTreeWidgetItem] = {}
        self._sig = None
        self.itemSelectionChanged.connect(self._on_sel)

    def set_clip(self, clip: MotionClip | None) -> None:
        sig = None if clip is None else (clip.skeleton.names, clip.root_index,
                                         clip.animated.any(axis=2).tobytes())
        if sig == self._sig:
            return
        self._sig = sig
        self.blockSignals(True)
        self.clear()
        self._items = {}
        if clip is not None:
            sk = clip.skeleton
            row_sz = QSize(0, 24)
            for i in range(sk.n_bones):
                anim = clip.animated[i].any(axis=1)
                is_root = i == clip.root_index
                name = sk.names[i] + ("  ★ルート" if is_root else "")
                it = QTreeWidgetItem([name] + ["●" if a else "·" for a in anim])
                it.setData(0, Qt.UserRole, i)
                it.setSizeHint(0, row_sz)
                it.setToolTip(0, f"{sk.names[i]} ({sk.kinds[i]} / 回転順 {sk.rot_order[i]})")
                if is_root:
                    f = QFont(self.font())
                    f.setBold(True)
                    it.setFont(0, f)
                    it.setForeground(0, _COL_ROOT)
                elif any(anim):
                    it.setForeground(0, _COL_ANIM)
                else:
                    it.setForeground(0, _COL_STATIC)
                for c, active in enumerate(anim, start=1):
                    it.setTextAlignment(c, Qt.AlignCenter)
                    it.setForeground(c, _CH_COLORS[c - 1] if active else QColor("#3a404d"))
                p = int(sk.parents[i])
                if p >= 0 and p in self._items:
                    self._items[p].addChild(it)
                else:
                    self.addTopLevelItem(it)
                self._items[i] = it
            self.expandAll()
        self.blockSignals(False)

    def select_bone(self, i: int) -> None:
        it = self._items.get(i)
        if it is not None:
            self.blockSignals(True)
            self.setCurrentItem(it)
            self.scrollToItem(it)
            self.blockSignals(False)

    def _on_sel(self) -> None:
        it = self.currentItem()
        if it is not None:
            self.boneSelected.emit(int(it.data(0, Qt.UserRole)))
