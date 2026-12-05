"""FilmCraft 風クリッププロパティインスペクター(トリム + 3D 位置・回転トランスフォーム)。"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core import sequence as sq

_AXIS_COLORS = {
    "X": ("#ef4444", "#2d1a1d"),   # 赤
    "Y": ("#22c55e", "#17291f"),   # 緑
    "Z": ("#3b82f6", "#182436"),   # 青
}


class _AxisScrubField(QWidget):
    """軸カラーチップ(横ドラッグでスクラブ調整可) + 数値入力ボックス。"""

    valueChanged = Signal(float)

    def __init__(self, axis: str, *, vmin: float, vmax: float, step: float, decimals: int,
                 suffix: str = "", drag_sens: float = 0.01, tooltip: str = "", parent=None):
        super().__init__(parent)
        self._drag_sens = drag_sens
        self._dragging = False
        self._drag_x0 = 0.0
        self._drag_v0 = 0.0
        accent, bg = _AXIS_COLORS[axis]

        self._chip = QLabel(axis)
        self._chip.setAlignment(Qt.AlignCenter)
        self._chip.setFixedSize(18, 24)
        self._chip.setCursor(Qt.SizeHorCursor)
        self._chip.setToolTip(f"{tooltip}（左右ドラッグでスクラブ調整 / Shift で微調整）" if tooltip else "左右ドラッグでスクラブ調整")
        self._chip.setStyleSheet(
            f"QLabel {{ background-color: {bg}; color: {accent}; font-weight: 700; font-size: 10px;"
            f" border: 1px solid {accent}; border-right: none;"
            f" border-top-left-radius: 4px; border-bottom-left-radius: 4px; }}"
        )

        self.spin = QDoubleSpinBox()
        self.spin.setRange(vmin, vmax)
        self.spin.setSingleStep(step)
        self.spin.setDecimals(decimals)
        self.spin.setSuffix(suffix)
        self.spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.spin.setFixedHeight(24)
        self.spin.setMinimumWidth(44)
        self.spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        if tooltip:
            self.spin.setToolTip(tooltip)
        self._base_spin_css = (
            "QDoubleSpinBox { background-color: #14161b; color: #e2e8f0; border: 1px solid #323742;"
            " border-top-left-radius: 0px; border-bottom-left-radius: 0px;"
            " border-top-right-radius: 4px; border-bottom-right-radius: 4px;"
            " padding: 0px 5px; font-family: 'Consolas', 'Cascadia Mono', monospace; font-size: 11px; }"
            "QDoubleSpinBox:focus { border-color: #3b82f6; }"
            "QDoubleSpinBox:disabled { background-color: #181a1f; color: #64748b; border-color: #262a33; }"
        )
        self._active_spin_css = (
            f"QDoubleSpinBox {{ background-color: #161b24; color: #f8fafc; border: 1px solid {accent};"
            " border-top-left-radius: 0px; border-bottom-left-radius: 0px;"
            " border-top-right-radius: 4px; border-bottom-right-radius: 4px;"
            " padding: 0px 5px; font-family: 'Consolas', 'Cascadia Mono', monospace; font-size: 11px; }"
            "QDoubleSpinBox:focus { border-color: #60a5fa; }"
        )
        self.spin.setStyleSheet(self._base_spin_css)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._chip)
        lay.addWidget(self.spin, 1)

        self._chip.installEventFilter(self)
        self.spin.valueChanged.connect(self._on_changed)

    def value(self) -> float:
        return float(self.spin.value())

    def setValue(self, v: float) -> None:
        self.spin.blockSignals(True)
        self.spin.setValue(float(v))
        self.spin.blockSignals(False)
        self._update_highlight()

    def setEnabled(self, on: bool) -> None:
        super().setEnabled(on)
        self.spin.setEnabled(on)
        self._chip.setEnabled(on)
        self._update_highlight()

    def _update_highlight(self) -> None:
        if self.spin.isEnabled() and abs(self.spin.value()) > 1e-6:
            self.spin.setStyleSheet(self._active_spin_css)
        else:
            self.spin.setStyleSheet(self._base_spin_css)

    def _on_changed(self, v: float) -> None:
        self._update_highlight()
        self.valueChanged.emit(float(v))

    def eventFilter(self, obj, ev) -> bool:
        if obj is self._chip and self.spin.isEnabled():
            t = ev.type()
            if t == ev.Type.MouseButtonPress and ev.button() == Qt.LeftButton:
                self._dragging = True
                self._drag_x0 = ev.globalPosition().x()
                self._drag_v0 = self.spin.value()
                return True
            if t == ev.Type.MouseMove and self._dragging:
                dx = ev.globalPosition().x() - self._drag_x0
                mult = 0.1 if (ev.modifiers() & Qt.ShiftModifier) else (5.0 if (ev.modifiers() & Qt.ControlModifier) else 1.0)
                self.spin.setValue(self._drag_v0 + dx * self._drag_sens * mult)
                return True
            if t == ev.Type.MouseButtonRelease and self._dragging:
                self._dragging = False
                return True
            if t == ev.Type.MouseButtonDblClick and ev.button() == Qt.LeftButton:
                self.spin.setValue(0.0)
                return True
        return super().eventFilter(obj, ev)


class _PropSection(QFrame):
    """FilmCraft 風の折りたたみ可能プロパティセクションカード。"""

    def __init__(self, title: str, right_widget: QWidget | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("propSection")
        self.setStyleSheet(
            "QFrame#propSection { background-color: #1a1d24; border: 1px solid #282d38; border-radius: 6px; }"
        )
        self._title = title
        self._expanded = True

        self._toggle_btn = QPushButton(f"▾  {title}")
        self._toggle_btn.setFlat(True)
        self._toggle_btn.setCursor(Qt.PointingHandCursor)
        self._toggle_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: #cbd5e1;"
            " font-weight: 600; font-size: 11px; text-align: left; padding: 2px 0px; }"
            "QPushButton:hover { color: #f8fafc; }"
        )
        self._toggle_btn.clicked.connect(self._toggle)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(8, 5, 6, 4)
        hdr.setSpacing(4)
        hdr.addWidget(self._toggle_btn, 1)
        if right_widget is not None:
            hdr.addWidget(right_widget)

        self._body = QWidget()
        self.body_layout = QVBoxLayout(self._body)
        self.body_layout.setContentsMargins(8, 2, 8, 8)
        self.body_layout.setSpacing(6)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addLayout(hdr)
        root.addWidget(self._body)

    def set_title(self, title: str) -> None:
        self._title = title
        self._toggle_btn.setText(f"{'▾' if self._expanded else '▸'}  {self._title}")

    def _toggle(self) -> None:
        self._expanded = not self._expanded
        self._body.setVisible(self._expanded)
        self._toggle_btn.setText(f"{'▾' if self._expanded else '▸'}  {self._title}")


class ClipInspector(QWidget):
    """右ドック「クリップ」用の FilmCraft 風プロパティウィンドウ。"""

    transformChanged = Signal(dict)          # {"tx", "ty", "tz", "rx", "ry", "rz"}
    resetTransformRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        # 1. クリップ情報セクション
        self.clip_file = QLabel("タイムラインでブロックを選ぶとプロパティを編集できます")
        self.clip_file.setWordWrap(True)
        self.clip_file.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.clip_len = QLabel("")
        self.clip_len.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.clip_source_btn = QPushButton("素材を表示")
        self.clip_source_btn.setMinimumHeight(24)

        sec_info = _PropSection("クリップ")
        self._sec_info = sec_info
        sec_info.body_layout.addWidget(self.clip_file)
        info_row = QHBoxLayout()
        info_row.setContentsMargins(0, 0, 0, 0)
        info_row.addWidget(self.clip_len, 1)
        info_row.addWidget(self.clip_source_btn)
        sec_info.body_layout.addLayout(info_row)

        # 2. トリム(使用範囲)セクション
        self.clip_start = QSpinBox()
        self.clip_end = QSpinBox()
        for sp in (self.clip_start, self.clip_end):
            sp.setMinimumHeight(24)
            sp.setSuffix(" f")
        sec_trim = _PropSection("トリム")
        self._sec_trim = sec_trim
        trim_grid = QGridLayout()
        trim_grid.setContentsMargins(0, 0, 0, 0)
        trim_grid.setHorizontalSpacing(6)
        trim_grid.setVerticalSpacing(4)
        l_s = QLabel("開始")
        l_e = QLabel("終了")
        self._lab_start, self._lab_end = l_s, l_e
        for lb in (l_s, l_e):
            lb.setStyleSheet("color: #94a3b8; font-size: 11px;")
        trim_grid.addWidget(l_s, 0, 0)
        trim_grid.addWidget(self.clip_start, 0, 1)
        trim_grid.addWidget(l_e, 0, 2)
        trim_grid.addWidget(self.clip_end, 0, 3)
        trim_grid.setColumnStretch(1, 1)
        trim_grid.setColumnStretch(3, 1)
        sec_trim.body_layout.addLayout(trim_grid)

        # 3. トランスフォーム(位置・回転)セクション
        self.reset_xf_btn = QPushButton("↺ リセット")
        self.reset_xf_btn.setToolTip("位置と回転をすべて 0 に戻す")
        self.reset_xf_btn.setFixedHeight(20)
        self.reset_xf_btn.setStyleSheet(
            "QPushButton { background-color: #242832; color: #94a3b8; border: 1px solid #323742;"
            " border-radius: 3px; padding: 0px 6px; font-size: 10px; }"
            "QPushButton:hover { color: #f8fafc; border-color: #4b5563; }"
            "QPushButton:disabled { color: #475569; border-color: #252932; }"
        )
        sec_xf = _PropSection("トランスフォーム", right_widget=self.reset_xf_btn)
        self._sec_xf = sec_xf

        self.pos_x = _AxisScrubField("X", vmin=-100.0, vmax=100.0, step=0.05, decimals=2, drag_sens=0.01, tooltip="位置 X (m)")
        self.pos_y = _AxisScrubField("Y", vmin=-100.0, vmax=100.0, step=0.05, decimals=2, drag_sens=0.01, tooltip="位置 Y / 高さ (m)")
        self.pos_z = _AxisScrubField("Z", vmin=-100.0, vmax=100.0, step=0.05, decimals=2, drag_sens=0.01, tooltip="位置 Z (m)")

        self.rot_x = _AxisScrubField("X", vmin=-360.0, vmax=360.0, step=1.0, decimals=1, suffix="°", drag_sens=0.5, tooltip="回転 X / Pitch (°)")
        self.rot_y = _AxisScrubField("Y", vmin=-360.0, vmax=360.0, step=1.0, decimals=1, suffix="°", drag_sens=0.5, tooltip="回転 Y / 向き Yaw (°)")
        self.rot_z = _AxisScrubField("Z", vmin=-360.0, vmax=360.0, step=1.0, decimals=1, suffix="°", drag_sens=0.5, tooltip="回転 Z / Roll (°)")

        self._xf_fields = {
            "tx": self.pos_x, "ty": self.pos_y, "tz": self.pos_z,
            "rx": self.rot_x, "ry": self.rot_y, "rz": self.rot_z,
        }

        pos_lab = QLabel("位置 (m)")
        self._lab_pos = pos_lab
        pos_lab.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600;")
        pos_row = QHBoxLayout()
        pos_row.setContentsMargins(0, 0, 0, 0)
        pos_row.setSpacing(4)
        for f in (self.pos_x, self.pos_y, self.pos_z):
            pos_row.addWidget(f, 1)

        rot_lab = QLabel("回転 (°)")
        self._lab_rot = rot_lab
        rot_lab.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600;")
        rot_row = QHBoxLayout()
        rot_row.setContentsMargins(0, 0, 0, 0)
        rot_row.setSpacing(4)
        for f in (self.rot_x, self.rot_y, self.rot_z):
            rot_row.addWidget(f, 1)

        # クイック向きボタン(Y 軸 ±90° / 180°)
        qrow = QHBoxLayout()
        qrow.setContentsMargins(0, 2, 0, 0)
        qrow.setSpacing(4)
        qlab = QLabel("向き:")
        self._lab_yaw = qlab
        qlab.setStyleSheet("color: #64748b; font-size: 10px;")
        qrow.addWidget(qlab)
        self._quick_btns: list[QPushButton] = []
        for label, delta in (("-90°", -90.0), ("+90°", 90.0), ("180°", 180.0)):
            b = QPushButton(label)
            b.setFixedHeight(22)
            b.setToolTip(f"Y 軸(向き)を {label} 回転")
            b.clicked.connect(lambda _c=False, d=delta: self._nudge_yaw(d))
            qrow.addWidget(b, 1)
            self._quick_btns.append(b)

        hint = QLabel("軸ラベル(X/Y/Z)を左右ドラッグで微調整・ダブルクリックで 0")
        self._lab_hint = hint
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b; font-size: 10px;")

        sec_xf.body_layout.addWidget(pos_lab)
        sec_xf.body_layout.addLayout(pos_row)
        sec_xf.body_layout.addWidget(rot_lab)
        sec_xf.body_layout.addLayout(rot_row)
        sec_xf.body_layout.addLayout(qrow)
        sec_xf.body_layout.addWidget(hint)

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 6, 4)
        root.setSpacing(6)
        root.addWidget(sec_info)
        root.addWidget(sec_trim)
        root.addWidget(sec_xf)
        root.addStretch(1)

        for field in self._xf_fields.values():
            field.valueChanged.connect(self._emit_transform)
        self.reset_xf_btn.clicked.connect(self.resetTransformRequested)

    def _nudge_yaw(self, delta: float) -> None:
        v = self.rot_y.value() + delta
        # -180..180 に折り返すと直感的
        while v > 180.0:
            v -= 360.0
        while v < -180.0:
            v += 360.0
        self.rot_y.spin.setValue(v)

    def _emit_transform(self, _v: float = 0.0) -> None:
        self.transformChanged.emit({k: f.value() for k, f in self._xf_fields.items()})

    def set_enabled_all(self, on: bool) -> None:
        for w in (self.clip_start, self.clip_end, self.clip_source_btn, self.reset_xf_btn, *self._quick_btns):
            w.setEnabled(on)
        for f in self._xf_fields.values():
            f.setEnabled(on)

    def load_seg(self, seg: sq.Seg | None, *, multi_count: int = 0, multi_frames: int = 0) -> None:
        on = seg is not None
        self.set_enabled_all(on)
        self.clip_start.blockSignals(True)
        self.clip_end.blockSignals(True)
        if on:
            from .i18n import t
            self.clip_start.setRange(0, seg.src_frames - 1)
            self.clip_end.setRange(0, seg.src_frames - 1)
            self.clip_start.setValue(seg.start)
            self.clip_end.setValue(seg.end)
            self.clip_len.setText(t("clip.len_fmt", n=seg.end - seg.start + 1, src=seg.src_frames))
            self.clip_file.setText(os.path.basename(seg.path))
            self.clip_file.setToolTip(seg.path)
            for k, f in self._xf_fields.items():
                f.setValue(getattr(seg, k))
            self.reset_xf_btn.setEnabled(sq.has_transform(seg))
        elif multi_count > 1:
            self.clip_len.setText(f"{multi_count} 個 (計 {multi_frames} f)")
            self.clip_file.setText(f"{multi_count} 個のブロックを選択中")
            self.clip_file.setToolTip("")
            for f in self._xf_fields.values():
                f.setValue(0.0)
        else:
            self.clip_len.setText("")
            self.clip_file.setText("タイムラインでブロックを選ぶと範囲や位置・回転を編集できます")
            self.clip_file.setToolTip("")
            for f in self._xf_fields.values():
                f.setValue(0.0)
        self.clip_start.blockSignals(False)
        self.clip_end.blockSignals(False)

    def retranslate_ui(self) -> None:
        from .i18n import t
        self._sec_info.set_title(t("clip.sec_clip"))
        self._sec_trim.set_title(t("clip.sec_trim"))
        self._sec_xf.set_title(t("clip.sec_xf"))
        self.clip_source_btn.setText(t("clip.show_src"))
        self._lab_start.setText(t("clip.start"))
        self._lab_end.setText(t("clip.end"))
        self.reset_xf_btn.setText(t("clip.reset"))
        self._lab_pos.setText(t("clip.pos"))
        self._lab_rot.setText(t("clip.rot"))
        self._lab_yaw.setText(t("clip.yaw_quick"))
        self._lab_hint.setText(t("clip.xf_hint"))
