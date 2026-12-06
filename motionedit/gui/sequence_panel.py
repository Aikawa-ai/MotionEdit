"""シーケンス(切り出し範囲つきのクリップの列)の一覧。"""
from __future__ import annotations

import os

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

_ROLE_INDEX = Qt.UserRole + 1
_ROLE_TITLE = Qt.UserRole + 2
_ROLE_META = Qt.UserRole + 3


class _SeqItemDelegate(QStyledItemDelegate):
    """ダーク NLE テーマに調和する 2 行カード + 番号バッジのデリゲート。"""

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        return QSize(max(160, option.rect.width()), 46)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)

        rect = QRectF(option.rect).adjusted(4, 2, -4, -2)
        selected = bool(option.state & QStyle.State_Selected)
        hovered = bool(option.state & QStyle.State_MouseOver)
        font_data = index.data(Qt.FontRole)
        tl_selected = isinstance(font_data, QFont) and font_data.bold()

        if selected:
            bg = QColor("#22324a")
            border = QColor("#3b82f6")
        elif tl_selected:
            bg = QColor("#242a36")
            border = QColor("#60a5fa")
        elif hovered:
            bg = QColor("#272b35")
            border = QColor("#3a404e")
        else:
            bg = QColor("#1f2229")
            border = QColor("#2b303b")

        painter.setPen(QPen(border, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, 6.0, 6.0)

        # 左端の番号バッジ
        idx = index.data(_ROLE_INDEX)
        idx_str = f"{int(idx):02d}" if idx is not None else "--"
        badge = QRectF(rect.left() + 7.0, rect.top() + 9.0, 24.0, rect.height() - 18.0)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#3b82f6") if (selected or tl_selected) else QColor("#2c323e"))
        painter.drawRoundedRect(badge, 4.0, 4.0)

        idx_font = QFont(option.font)
        idx_font.setPointSizeF(max(8.0, option.font.pointSizeF() - 1.0))
        idx_font.setBold(True)
        painter.setFont(idx_font)
        painter.setPen(QColor("#ffffff") if (selected or tl_selected) else QColor("#94a3b8"))
        painter.drawText(badge, Qt.AlignCenter, idx_str)

        title = str(index.data(_ROLE_TITLE) or "")
        meta = str(index.data(_ROLE_META) or "")
        if not title:
            lines = str(index.data(Qt.DisplayRole) or "").splitlines()
            title = lines[0].strip() if lines else ""
            meta = lines[1].strip() if len(lines) > 1 else ""

        left_x = badge.right() + 9.0
        avail_w = max(20.0, rect.right() - 8.0 - left_x)

        title_font = QFont(option.font)
        title_font.setPointSizeF(max(9.0, option.font.pointSizeF()))
        title_font.setBold(selected or tl_selected)
        painter.setFont(title_font)
        elided_title = QFontMetrics(title_font).elidedText(title, Qt.ElideMiddle, int(avail_w))
        painter.setPen(QColor("#f8fafc") if (selected or tl_selected) else QColor("#e5e7eb"))
        painter.drawText(QRectF(left_x, rect.top() + 5.0, avail_w, 18.0), Qt.AlignLeft | Qt.AlignVCenter, elided_title)

        if meta:
            meta_font = QFont(option.font)
            meta_font.setPointSizeF(max(8.0, option.font.pointSizeF() - 1.0))
            painter.setFont(meta_font)
            elided_meta = QFontMetrics(meta_font).elidedText(meta, Qt.ElideRight, int(avail_w))
            painter.setPen(QColor("#93c5fd") if selected else QColor("#94a3b8"))
            painter.drawText(QRectF(left_x, rect.top() + 24.0, avail_w, 16.0), Qt.AlignLeft | Qt.AlignVCenter, elided_meta)

        painter.restore()


class _SeqList(QListWidget):
    """空状態のプレースホルダー付きクリップ一覧。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSpacing(2)
        self.setUniformItemSizes(True)
        self.setMouseTracking(True)
        self.setItemDelegate(_SeqItemDelegate(self))

    def paintEvent(self, ev) -> None:
        super().paintEvent(ev)
        if self.count() > 0:
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.Antialiasing)
        vp = QRectF(self.viewport().rect())
        p.setPen(QColor("#64748b"))
        p.drawText(vp.adjusted(12, 12, -12, -12), Qt.AlignCenter | Qt.TextWordWrap,
                   "クリップがありません\n「追加」またはメディアビンから配置")
        p.end()


class SequencePanel(QWidget):
    addRequested = Signal()
    removeRequested = Signal(int)
    moveRequested = Signal(int, int)       # 行, 移動量(-1/+1)
    selectionChanged = Signal(int)         # -1 は未選択(結果を表示)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.list = _SeqList()
        self.list.currentRowChanged.connect(self.selectionChanged)

        btns = QHBoxLayout()
        btns.setContentsMargins(0, 0, 0, 0)
        btns.setSpacing(5)
        self.add_btn = QPushButton("＋ 追加")
        self.up_btn = QPushButton("↑")
        self.down_btn = QPushButton("↓")
        self.rem_btn = QPushButton("削除")
        self.rem_btn.setObjectName("dangerButton")
        for b, slot, width, stretch in (
            (self.add_btn, self.addRequested.emit, None, 1),
            (self.up_btn, lambda: self._move(-1), 32, 0),
            (self.down_btn, lambda: self._move(1), 32, 0),
            (self.rem_btn, self._remove, None, 0),
        ):
            b.setMinimumHeight(28)
            if width:
                b.setFixedWidth(width)
            b.clicked.connect(slot)
            btns.addWidget(b, stretch)

        self.result_btn = QPushButton("結果を表示")
        self.result_btn.setMinimumHeight(28)
        self.result_btn.setToolTip("選択を外して、連結した結果を再生します")
        self.result_btn.clicked.connect(lambda: self.list.setCurrentRow(-1))
        self.result_btn.setVisible(False)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)
        lay.addWidget(self.list, 1)
        lay.addLayout(btns)
        lay.addWidget(self.result_btn)

    def set_entries(self, entries, current: int) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for k, e in enumerate(entries):
            name = os.path.basename(e.path)
            meta = f"{e.start}–{e.end}  ({e.end - e.start + 1} / {e.clip.n_frames} f)"
            it = QListWidgetItem(
                f"{k + 1}  {name}\n     {e.start}–{e.end}({e.end - e.start + 1} / {e.clip.n_frames} フレーム)"
            )
            it.setData(_ROLE_INDEX, k + 1)
            it.setData(_ROLE_TITLE, name)
            it.setData(_ROLE_META, meta)
            it.setToolTip(e.path)
            self.list.addItem(it)
        self.list.setCurrentRow(current)
        self.list.blockSignals(False)

    def current(self) -> int:
        return self.list.currentRow()

    def _remove(self) -> None:
        r = self.list.currentRow()
        if r >= 0:
            self.removeRequested.emit(r)

    def _move(self, d: int) -> None:
        r = self.list.currentRow()
        if r >= 0:
            self.moveRequested.emit(r, d)

    def retranslate_ui(self) -> None:
        from .i18n import t
        self.add_btn.setText(t("seq.add"))
        self.rem_btn.setText(t("seq.remove"))
        self.result_btn.setText(t("seq.show_result"))
