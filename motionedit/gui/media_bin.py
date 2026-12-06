"""メディアビン(素材一覧)パネル。

読み込んだ FBX 素材をプールとして一覧表示し、検索・ソースプレビュー・タイムラインへの
ドラッグ&ドロップ配置・右クリックメニューを提供する。
"""
from __future__ import annotations

import os

from ..core.motion import is_motion_path
import re

from PySide6.QtCore import QMimeData, QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QDrag, QFont, QFontMetrics, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

MIME_MEDIA_PATH = "application/x-motionedit-media"

_ROLE_COLOR = Qt.UserRole + 1
_TEXT_RE = re.compile(r"^(.*?)\s+\(([^)]+)\)(?:\s+\[([^\]]+)\])?$")


def _color_icon(col: QColor) -> QIcon:
    pm = QPixmap(12, 12)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(col)
    p.drawRoundedRect(1, 1, 10, 10, 3, 3)
    p.end()
    return QIcon(pm)


def _parse_item_text(text: str) -> tuple[str, str, str]:
    """'name.fbx  (62f / 2.1s) [10–40]' -> (title, meta, mark)。"""
    m = _TEXT_RE.match(text.strip())
    if not m:
        return text, "", ""
    title = m.group(1).strip()
    meta = m.group(2).replace(" / ", " · ").strip()
    mark = (m.group(3) or "").strip()
    return title, meta, mark


class _BinItemDelegate(QStyledItemDelegate):
    """角丸カラーチップ・2 行レイアウト・In–Out バッジを描画するデリゲート。"""

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        return QSize(max(160, option.rect.width()), 48)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)

        rect = QRectF(option.rect).adjusted(4, 2, -4, -2)
        selected = bool(option.state & QStyle.State_Selected)
        hovered = bool(option.state & QStyle.State_MouseOver)

        if selected:
            bg = QColor("#22324a")
            border = QColor("#3b82f6")
        elif hovered:
            bg = QColor("#272b35")
            border = QColor("#3a404e")
        else:
            bg = QColor("#1f2229")
            border = QColor("#2b303b")

        painter.setPen(QPen(border, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, 6.0, 6.0)

        # 左端の角丸カラーチップ
        col = index.data(_ROLE_COLOR)
        if not isinstance(col, QColor):
            col = QColor("#3b82f6")
        chip = QRectF(rect.left() + 7.0, rect.top() + 7.0, 5.0, rect.height() - 14.0)
        painter.setPen(Qt.NoPen)
        painter.setBrush(col)
        painter.drawRoundedRect(chip, 2.5, 2.5)

        text = str(index.data(Qt.DisplayRole) or "")
        title, meta, mark = _parse_item_text(text)

        left_x = chip.right() + 9.0
        right_x = rect.right() - 8.0
        avail_w = max(20.0, right_x - left_x)

        # 1 行目: ファイル名
        title_font = QFont(option.font)
        title_font.setPointSizeF(max(9.0, option.font.pointSizeF()))
        title_font.setBold(True)
        painter.setFont(title_font)
        fm_title = QFontMetrics(title_font)
        elided_title = fm_title.elidedText(title, Qt.ElideMiddle, int(avail_w))
        title_rect = QRectF(left_x, rect.top() + 5.0, avail_w, 19.0)
        painter.setPen(QColor("#f8fafc") if selected else QColor("#e5e7eb"))
        painter.drawText(title_rect, Qt.AlignLeft | Qt.AlignVCenter, elided_title)

        # 2 行目: 尺/fps + In–Out バッジ
        sub_y = rect.top() + 25.0
        sub_h = 16.0
        meta_font = QFont(option.font)
        meta_font.setPointSizeF(max(8.0, option.font.pointSizeF() - 1.0))
        painter.setFont(meta_font)
        fm_meta = QFontMetrics(meta_font)

        badge_w = 0.0
        if mark:
            badge_text = f"I/O {mark}"
            badge_font = QFont(meta_font)
            badge_font.setBold(True)
            fm_badge = QFontMetrics(badge_font)
            bw = fm_badge.horizontalAdvance(badge_text) + 10.0
            bh = 15.0
            bx = right_x - bw
            by = sub_y + (sub_h - bh) * 0.5
            badge_rect = QRectF(bx, by, bw, bh)
            painter.setPen(QPen(QColor("#6b5633"), 1.0))
            painter.setBrush(QColor("#26231d"))
            painter.drawRoundedRect(badge_rect, 4.0, 4.0)
            painter.setFont(badge_font)
            painter.setPen(QColor("#d4b27a"))
            painter.drawText(badge_rect, Qt.AlignCenter, badge_text)
            badge_w = bw + 6.0

        if meta:
            painter.setFont(meta_font)
            meta_avail = max(10.0, avail_w - badge_w)
            elided_meta = fm_meta.elidedText(meta, Qt.ElideRight, int(meta_avail))
            meta_rect = QRectF(left_x, sub_y, meta_avail, sub_h)
            painter.setPen(QColor("#93c5fd") if selected else QColor("#94a3b8"))
            painter.drawText(meta_rect, Qt.AlignLeft | Qt.AlignVCenter, elided_meta)

        painter.restore()


class _BinList(QListWidget):
    """素材をタイムラインへドラッグでき、外部 FBX のドロップも受け付ける一覧。"""

    filesDropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setSelectionMode(QListWidget.SingleSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSpacing(2)
        self.setUniformItemSizes(True)
        self.setMouseTracking(True)
        self.setItemDelegate(_BinItemDelegate(self))
        self._has_any_rows = False
        self._drag_over = False

    def set_has_any_rows(self, has_any: bool) -> None:
        if self._has_any_rows != has_any:
            self._has_any_rows = has_any
            self.viewport().update()

    def startDrag(self, _actions) -> None:
        it = self.currentItem()
        if it is None:
            return
        path = it.data(Qt.UserRole)
        if not path:
            return
        mime = QMimeData()
        mime.setData(MIME_MEDIA_PATH, str(path).encode("utf-8"))
        mime.setText(str(path))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)

    def dragEnterEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            if any(is_motion_path(u.toLocalFile()) for u in ev.mimeData().urls()):
                self._drag_over = True
                self.viewport().update()
                ev.acceptProposedAction()
                return
        ev.ignore()

    def dragMoveEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()
            return
        ev.ignore()

    def dragLeaveEvent(self, ev) -> None:
        self._drag_over = False
        self.viewport().update()
        super().dragLeaveEvent(ev)

    def dropEvent(self, ev) -> None:
        self._drag_over = False
        self.viewport().update()
        if ev.mimeData().hasUrls():
            fbxs = [u.toLocalFile() for u in ev.mimeData().urls() if is_motion_path(u.toLocalFile())]
            if fbxs:
                self.filesDropped.emit(fbxs)
                ev.acceptProposedAction()
                return
        ev.ignore()

    def paintEvent(self, ev) -> None:
        super().paintEvent(ev)
        if self.count() > 0 and not self._drag_over:
            return

        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.Antialiasing)
        vp = QRectF(self.viewport().rect())

        if self._drag_over:
            overlay = vp.adjusted(6, 6, -6, -6)
            p.setPen(QPen(QColor("#3b82f6"), 1.5, Qt.DashLine))
            p.setBrush(QColor(30, 58, 138, 60))
            p.drawRoundedRect(overlay, 8.0, 8.0)
            if self.count() > 0:
                p.end()
                return

        if self.count() == 0:
            box_w = min(vp.width() - 24.0, 240.0)
            box_h = 96.0
            box = QRectF(
                vp.center().x() - box_w * 0.5,
                max(16.0, vp.center().y() - box_h * 0.5),
                max(100.0, box_w),
                box_h,
            )
            border_col = QColor("#3b82f6") if self._drag_over else QColor("#363c49")
            p.setPen(QPen(border_col, 1.2, Qt.DashLine))
            p.setBrush(QColor("#1a1d24"))
            p.drawRoundedRect(box, 8.0, 8.0)

            f_main = QFont(self.font())
            f_main.setBold(True)
            f_main.setPointSizeF(max(9.0, self.font().pointSizeF()))
            f_sub = QFont(self.font())
            f_sub.setPointSizeF(max(8.0, self.font().pointSizeF() - 1.0))

            if self._has_any_rows:
                p.setFont(f_main)
                p.setPen(QColor("#94a3b8"))
                p.drawText(box.adjusted(8, 0, -8, 0), Qt.AlignCenter | Qt.TextWordWrap, "一致する素材がありません")
            else:
                # 控えめなドロップアイコン（＋円）
                cx = box.center().x()
                cy = box.top() + 26.0
                p.setPen(QPen(QColor("#60a5fa") if self._drag_over else QColor("#64748b"), 1.4))
                p.setBrush(QColor("#222630"))
                p.drawEllipse(QRectF(cx - 11.0, cy - 11.0, 22.0, 22.0))
                path = QPainterPath()
                path.moveTo(cx - 4.5, cy)
                path.lineTo(cx + 4.5, cy)
                path.moveTo(cx, cy - 4.5)
                path.lineTo(cx, cy + 4.5)
                p.drawPath(path)

                from .i18n import t
                p.setFont(f_main)
                p.setPen(QColor("#cbd5e1"))
                p.drawText(
                    QRectF(box.left() + 8, box.top() + 44, box.width() - 16, 20),
                    Qt.AlignCenter,
                    t("bin.empty_title"),
                )
                p.setFont(f_sub)
                p.setPen(QColor("#64748b"))
                p.drawText(
                    QRectF(box.left() + 8, box.top() + 65, box.width() - 16, 20),
                    Qt.AlignCenter,
                    t("bin.empty_sub"),
                )
        p.end()


class MediaBinPanel(QWidget):
    """左ドックのメディアビン(素材ライブラリ)。"""

    importRequested = Signal()
    filesDropped = Signal(list)
    previewRequested = Signal(str)           # path
    insertRequested = Signal(str, str)       # path, mode ('after' | 'start' | 'end')
    resetMarksRequested = Signal(str)        # path
    removeRequested = Signal(str)            # path

    def __init__(self, parent=None):
        super().__init__(parent)
        self.filter_edit = QLineEdit()
        self.filter_edit.setObjectName("searchInput")
        self.filter_edit.setPlaceholderText("素材を検索…")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.setFixedHeight(28)

        self._count_label = QLabel("0 件")
        self._count_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._count_label.setStyleSheet(
            "color: #8b949e; font-size: 11px; padding: 0 4px;"
        )

        search_row = QHBoxLayout()
        search_row.setContentsMargins(0, 0, 0, 0)
        search_row.setSpacing(6)
        search_row.addWidget(self.filter_edit, 1)
        search_row.addWidget(self._count_label)

        self.list = _BinList()
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)

        self.add_btn = QPushButton("＋ 素材追加")
        self.add_btn.setMinimumHeight(28)
        self.add_btn.setToolTip("FBX をメディアビンに読み込む(タイムラインには追加しません)")

        self.insert_btn = QPushButton("タイムラインへ挿入")
        self.insert_btn.setMinimumHeight(28)
        self.insert_btn.setToolTip("選んだ素材の In–Out 範囲をタイムラインへ挿入 (,)")
        self.insert_btn.setStyleSheet(
            "QPushButton:disabled {"
            " background-color: #20242c;"
            " border: 1px solid #303644;"
            " color: #838e9f;"
            "}"
        )

        self.rem_btn = QPushButton("削除")
        self.rem_btn.setObjectName("dangerButton")
        self.rem_btn.setMinimumHeight(28)
        self.rem_btn.setToolTip("タイムラインで使っていない素材をビンから外す")
        self.rem_btn.setStyleSheet(
            "QPushButton#dangerButton:disabled {"
            " background-color: #20242c;"
            " border: 1px solid #303644;"
            " color: #838e9f;"
            "}"
        )

        top_btns = QHBoxLayout()
        top_btns.setContentsMargins(0, 0, 0, 0)
        top_btns.setSpacing(6)
        top_btns.addWidget(self.add_btn, 1)
        top_btns.addWidget(self.rem_btn)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)
        lay.addLayout(search_row)
        lay.addWidget(self.list, 1)
        lay.addLayout(top_btns)
        lay.addWidget(self.insert_btn)

        self._rows: list[tuple[str, str, QColor]] = []   # (path, display_text, color)
        self.add_btn.clicked.connect(self.importRequested)
        self.insert_btn.clicked.connect(self._emit_insert)
        self.rem_btn.clicked.connect(self._emit_remove)
        self.list.filesDropped.connect(self.filesDropped)
        self.list.itemClicked.connect(self._on_clicked)
        self.list.itemDoubleClicked.connect(self._on_clicked)
        self.list.currentItemChanged.connect(self._on_current_changed)
        self.list.customContextMenuRequested.connect(self._menu)
        self.filter_edit.textChanged.connect(self._apply_filter)
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        has_sel = self.current_path() is not None
        self.insert_btn.setEnabled(has_sel)
        self.rem_btn.setEnabled(has_sel)

    def current_path(self) -> str | None:
        it = self.list.currentItem()
        return str(it.data(Qt.UserRole)) if it is not None and it.data(Qt.UserRole) else None

    def set_items(self, items: list[tuple[str, str, QColor]], active_path: str | None = None) -> None:
        """items = [(abs_path, text, color), ...]。"""
        cur = active_path if active_path is not None else self.current_path()
        self._rows = list(items)
        self._apply_filter(select_path=cur)

    def _apply_filter(self, _text: str = "", select_path: str | None = None) -> None:
        q = self.filter_edit.text().strip().lower()
        keep = select_path if select_path is not None else self.current_path()
        self.list.blockSignals(True)
        self.list.clear()
        sel_row = -1
        for path, text, col in self._rows:
            if q and q not in os.path.basename(path).lower() and q not in text.lower():
                continue
            it = QListWidgetItem(_color_icon(col), text)
            it.setData(Qt.UserRole, path)
            it.setData(_ROLE_COLOR, col)
            it.setToolTip(path)
            self.list.addItem(it)
            if keep and os.path.normcase(path) == os.path.normcase(keep):
                sel_row = self.list.count() - 1
        if sel_row >= 0:
            self.list.setCurrentRow(sel_row)
        self.list.blockSignals(False)
        self.list.set_has_any_rows(bool(self._rows))
        total = len(self._rows)
        shown = self.list.count()
        self._count_label.setText(f"{shown}/{total} 件" if q else f"{total} 件")
        self._sync_buttons()

    def _on_current_changed(self, cur: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        self._sync_buttons()
        if cur is not None:
            p = cur.data(Qt.UserRole)
            if p:
                self.previewRequested.emit(str(p))

    def _on_clicked(self, it: QListWidgetItem) -> None:
        p = it.data(Qt.UserRole)
        if p:
            self.previewRequested.emit(str(p))

    def _emit_insert(self) -> None:
        p = self.current_path()
        if p:
            self.insertRequested.emit(p, "after")

    def _emit_remove(self) -> None:
        p = self.current_path()
        if p:
            self.removeRequested.emit(p)

    def _menu(self, pos: QPoint) -> None:
        it = self.list.itemAt(pos)
        if it is None:
            m = QMenu(self)
            m.addAction("FBX 素材を追加…", self.importRequested.emit)
            m.exec(self.list.mapToGlobal(pos))
            m.deleteLater()
            return
        path = str(it.data(Qt.UserRole))
        m = QMenu(self)
        m.addAction("ソースプレビュー", lambda: self.previewRequested.emit(path))
        m.addSeparator()
        m.addAction("タイムラインへ挿入(選択の後ろ)", lambda: self.insertRequested.emit(path, "after"))
        m.addAction("タイムラインの先頭へ挿入", lambda: self.insertRequested.emit(path, "start"))
        m.addAction("タイムラインの末尾へ追加", lambda: self.insertRequested.emit(path, "end"))
        m.addSeparator()
        m.addAction("In / Out 点をリセット", lambda: self.resetMarksRequested.emit(path))
        m.addAction("ビンから削除", lambda: self.removeRequested.emit(path))
        m.exec(self.list.mapToGlobal(pos))
        m.deleteLater()

    def retranslate_ui(self) -> None:
        from .i18n import t
        self.filter_edit.setPlaceholderText(t("bin.search"))
        self.add_btn.setText(t("bin.add"))
        self.rem_btn.setText(t("bin.remove"))
        self.insert_btn.setText(t("bin.insert"))
        self._count_label.setText(t("bin.count", n=self.list.count()))
        self.list.viewport().update()
