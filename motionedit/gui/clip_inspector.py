"""FilmCraft 風クリッププロパティインスペクター(トリム + 3D 位置・回転トランスフォーム)。"""
from __future__ import annotations

import os

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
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

from ..core import keyframes as kf_mod
from ..core import sequence as sq

_AXIS_COLORS = {
    "X": ("#ef4444", "#2d1a1d"),   # 赤
    "Y": ("#22c55e", "#17291f"),   # 緑
    "Z": ("#3b82f6", "#182436"),   # 青
}

_KF_ICON_BTN_CSS = (
    "QPushButton { background-color: #242832; color: #cbd5e1; border: 1px solid #323742;"
    " border-radius: 4px; padding: 0px; }"
    "QPushButton:hover { background-color: #2e3442; border-color: #4b5563; }"
    "QPushButton:disabled { background-color: #191c22; border-color: #262a33; }"
)


def _make_kf_icon(kind: str, color: str = "#cbd5e1", disabled: bool = False) -> QIcon:
    """キーフレーム操作ボタン用のくっきりしたベクターアイコンを生成する。"""
    sz = 16
    dpr = 2
    pm = QPixmap(sz * dpr, sz * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    col = QColor("#475569") if disabled else QColor(color)
    if kind == "prev":
        # 左向き三角 (◀) + 左端の基準バー
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawPolygon(QPolygonF([QPointF(11.5, 3.5), QPointF(5.5, 8.0), QPointF(11.5, 12.5)]))
        p.fillRect(QRectF(3.5, 4.0, 1.5, 8.0), col)
    elif kind == "next":
        # 右向き三角 (▶) + 右端の基準バー
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawPolygon(QPolygonF([QPointF(4.5, 3.5), QPointF(10.5, 8.0), QPointF(4.5, 12.5)]))
        p.fillRect(QRectF(11.0, 4.0, 1.5, 8.0), col)
    elif kind == "diamond_on":
        dm = QPolygonF([QPointF(8.0, 2.5), QPointF(13.5, 8.0), QPointF(8.0, 13.5), QPointF(2.5, 8.0)])
        p.setPen(QPen(col.lighter(135), 1.0))
        p.setBrush(col)
        p.drawPolygon(dm)
    elif kind == "diamond_off":
        dm = QPolygonF([QPointF(8.0, 3.0), QPointF(13.0, 8.0), QPointF(8.0, 13.0), QPointF(3.0, 8.0)])
        p.setPen(QPen(col, 1.4))
        p.setBrush(Qt.NoBrush)
        p.drawPolygon(dm)
    elif kind == "clear":
        p.setPen(QPen(col, 1.6, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(4.5, 4.5), QPointF(11.5, 11.5))
        p.drawLine(QPointF(11.5, 4.5), QPointF(4.5, 11.5))
    p.end()
    return QIcon(pm)


def _make_easing_icon(mode: str) -> QIcon:
    """イージング補間カーブの形が一目で分かるミニグラフアイコンを生成する。"""
    w, h, dpr = 24, 14, 2
    pm = QPixmap(w * dpr, h * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)

    r = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
    p.setPen(QPen(QColor("#334155"), 0.8))
    p.setBrush(QColor("#0f172a"))
    p.drawRoundedRect(r, 2.5, 2.5)

    gx0, gy0, gw, gh = 3.0, 2.5, w - 6.0, h - 5.0
    path = QPainterPath()
    steps = 16
    if mode == "step":
        path.moveTo(gx0, gy0 + gh)
        path.lineTo(gx0 + gw, gy0 + gh)
        path.lineTo(gx0 + gw, gy0)
    else:
        for i in range(steps + 1):
            u = i / float(steps)
            v = kf_mod.ease_scalar(u, mode)
            pt = QPointF(gx0 + u * gw, gy0 + (1.0 - v) * gh)
            if i == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
    p.setPen(QPen(QColor("#38bdf8"), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)

    # 始点・終点の小さいドット
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#fbbf24"))
    p.drawEllipse(QPointF(gx0, gy0 + gh), 1.4, 1.4)
    p.drawEllipse(QPointF(gx0 + gw, gy0), 1.4, 1.4)
    p.end()
    return QIcon(pm)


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


class _TimeCurveWidget(QWidget):
    """タイムリマップの出力フレーム → 素材フレームカーブのミニプレビュー。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(58)
        self._seg: sq.Seg | None = None
        self._local_f: int = 0

    def set_data(self, seg: sq.Seg | None, local_f: int) -> None:
        self._seg = seg
        self._local_f = max(0, int(local_f))
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QPen(QColor("#2b303c"), 1.0))
        p.setBrush(QColor("#111318"))
        p.drawRoundedRect(r, 4.0, 4.0)

        pad = 6.0
        gx0, gy0 = r.left() + pad, r.top() + pad
        gw, gh = max(4.0, r.width() - 2 * pad), max(4.0, r.height() - 2 * pad)

        # 基準 1:1 対角線
        p.setPen(QPen(QColor(148, 163, 184, 55), 1.0, Qt.DashLine))
        p.drawLine(QPointF(gx0, gy0 + gh), QPointF(gx0 + gw, gy0))

        seg = self._seg
        if seg is None:
            p.end()
            return

        raw_len = max(1, seg.end - seg.start + 1)
        curve = kf_mod.eval_time_curve(seg.time_keys, seg.speed, raw_len)
        out_len = max(1, len(curve))
        max_src = float(max(1, raw_len - 1))

        def to_pt(of: float, sf: float) -> QPointF:
            u = of / float(max(1, out_len - 1))
            v = sf / max_src
            return QPointF(gx0 + u * gw, gy0 + (1.0 - v) * gh)

        # カーブ本体
        path = QPainterPath()
        step = max(1, out_len // 120)
        pts_idx = list(range(0, out_len, step))
        if pts_idx[-1] != out_len - 1:
            pts_idx.append(out_len - 1)
        for i, idx in enumerate(pts_idx):
            pt = to_pt(idx, float(curve[idx]))
            if i == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        p.setPen(QPen(QColor("#38bdf8"), 1.6))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

        # 現在フレーム縦線
        cur_f = max(0, min(out_len - 1, self._local_f))
        px = gx0 + (cur_f / float(max(1, out_len - 1))) * gw
        p.setPen(QPen(QColor(239, 68, 68, 190), 1.1))
        p.drawLine(QPointF(px, gy0), QPointF(px, gy0 + gh))

        # キーフレーム点
        for tk in seg.time_keys:
            pt = to_pt(tk.out_frame, tk.src_frame)
            is_cur = tk.out_frame == cur_f
            p.setPen(QPen(QColor("#ffffff") if is_cur else QColor("#0c4a6e"), 1.0))
            p.setBrush(QColor("#fbbf24") if is_cur else QColor("#38bdf8"))
            p.drawEllipse(pt, 3.2 if is_cur else 2.6, 3.2 if is_cur else 2.6)

        p.end()


class ClipInspector(QWidget):
    """右ドック「クリップ」用の FilmCraft 風プロパティウィンドウ。"""

    transformChanged = Signal(dict)          # {"tx", "ty", "tz", "rx", "ry", "rz"}
    resetTransformRequested = Signal()
    xfKeyToggled = Signal(int, dict, str)    # (local_frame, xf_dict, easing)
    xfKeyJumpRequested = Signal(int)         # local_frame
    xfKeysCleared = Signal()
    xfKeyEasingChanged = Signal(int, str)    # (local_frame, easing)
    speedChanged = Signal(float)
    timeKeyToggled = Signal(int, float, str) # (out_frame, src_frame, easing)
    timeKeyUpdated = Signal(int, float, str) # (out_frame, src_frame, easing)
    timeKeyJumpRequested = Signal(int)       # out_frame
    timePresetRequested = Signal(str, int)   # ("ramp"|"freeze"|"reset", local_frame)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._seg: sq.Seg | None = None
        self._local_frame: int = 0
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

        # 3D Transform キーフレームバー
        kf_row = QHBoxLayout()
        kf_row.setContentsMargins(0, 2, 0, 0)
        kf_row.setSpacing(3)
        self._lab_xf_kf = QLabel("KF:")
        self._lab_xf_kf.setStyleSheet("color: #94a3b8; font-size: 10px; font-weight: 600;")
        self.xf_kf_prev = QPushButton()
        self.xf_kf_toggle = QPushButton()
        self.xf_kf_next = QPushButton()
        self.xf_kf_clear = QPushButton()
        self.xf_kf_prev.setIcon(_make_kf_icon("prev"))
        self.xf_kf_toggle.setIcon(_make_kf_icon("diamond_off"))
        self.xf_kf_next.setIcon(_make_kf_icon("next"))
        self.xf_kf_clear.setIcon(_make_kf_icon("clear", "#f87171"))
        for b, w_px in ((self.xf_kf_prev, 24), (self.xf_kf_toggle, 26), (self.xf_kf_next, 24), (self.xf_kf_clear, 24)):
            b.setFixedSize(w_px, 24)
            b.setIconSize(QSize(14, 14))
            b.setStyleSheet(_KF_ICON_BTN_CSS)
        self.xf_kf_easing = QComboBox()
        self.xf_kf_easing.setFixedHeight(24)
        self.xf_kf_easing.setIconSize(QSize(24, 14))
        for em in kf_mod.KF_EASINGS:
            self.xf_kf_easing.addItem(_make_easing_icon(em), em, em)
        self.xf_kf_count = QLabel("0")
        self.xf_kf_count.setStyleSheet("color: #94a3b8; font-size: 10px;")
        kf_row.addWidget(self._lab_xf_kf)
        kf_row.addWidget(self.xf_kf_prev)
        kf_row.addWidget(self.xf_kf_toggle)
        kf_row.addWidget(self.xf_kf_next)
        kf_row.addWidget(self.xf_kf_easing, 1)
        kf_row.addWidget(self.xf_kf_count)
        kf_row.addWidget(self.xf_kf_clear)

        sec_xf.body_layout.addWidget(pos_lab)
        sec_xf.body_layout.addLayout(pos_row)
        sec_xf.body_layout.addWidget(rot_lab)
        sec_xf.body_layout.addLayout(rot_row)
        sec_xf.body_layout.addLayout(qrow)
        sec_xf.body_layout.addLayout(kf_row)
        sec_xf.body_layout.addWidget(hint)

        # 4. タイムリマップ(速度・時間カーブ)セクション
        self.reset_time_btn = QPushButton("↺ リセット")
        self.reset_time_btn.setFixedHeight(20)
        self.reset_time_btn.setStyleSheet(self.reset_xf_btn.styleSheet())
        sec_time = _PropSection("タイムリマップ", right_widget=self.reset_time_btn)
        self._sec_time = sec_time

        sp_row = QHBoxLayout()
        sp_row.setContentsMargins(0, 0, 0, 0)
        sp_row.setSpacing(4)
        self._lab_speed = QLabel("速度:")
        self._lab_speed.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.10, 10.0)
        self.speed_spin.setSingleStep(0.10)
        self.speed_spin.setDecimals(2)
        self.speed_spin.setSuffix("x")
        self.speed_spin.setFixedHeight(24)
        sp_row.addWidget(self._lab_speed)
        sp_row.addWidget(self.speed_spin, 1)
        self._speed_preset_btns: list[QPushButton] = []
        for sl, sv in (("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0)):
            b = QPushButton(sl)
            b.setFixedSize(34, 22)
            b.clicked.connect(lambda _c=False, v=sv: self.speed_spin.setValue(v))
            sp_row.addWidget(b)
            self._speed_preset_btns.append(b)

        tk_row = QHBoxLayout()
        tk_row.setContentsMargins(0, 0, 0, 0)
        tk_row.setSpacing(3)
        self._lab_tk = QLabel("KF:")
        self._lab_tk.setStyleSheet("color: #94a3b8; font-size: 10px; font-weight: 600;")
        self.tk_prev = QPushButton()
        self.tk_toggle = QPushButton()
        self.tk_next = QPushButton()
        self.tk_prev.setIcon(_make_kf_icon("prev"))
        self.tk_toggle.setIcon(_make_kf_icon("diamond_off"))
        self.tk_next.setIcon(_make_kf_icon("next"))
        for b, w_px in ((self.tk_prev, 24), (self.tk_toggle, 26), (self.tk_next, 24)):
            b.setFixedSize(w_px, 24)
            b.setIconSize(QSize(14, 14))
            b.setStyleSheet(_KF_ICON_BTN_CSS)
        self.tk_src_spin = QDoubleSpinBox()
        self.tk_src_spin.setRange(0.0, 99999.0)
        self.tk_src_spin.setSingleStep(1.0)
        self.tk_src_spin.setDecimals(1)
        self.tk_src_spin.setSuffix(" f")
        self.tk_src_spin.setFixedHeight(24)
        self.tk_easing = QComboBox()
        self.tk_easing.setFixedHeight(24)
        self.tk_easing.setIconSize(QSize(24, 14))
        for em in kf_mod.KF_EASINGS:
            self.tk_easing.addItem(_make_easing_icon(em), em, em)
        tk_row.addWidget(self._lab_tk)
        tk_row.addWidget(self.tk_prev)
        tk_row.addWidget(self.tk_toggle)
        tk_row.addWidget(self.tk_next)
        tk_row.addWidget(self.tk_src_spin, 1)
        tk_row.addWidget(self.tk_easing, 1)

        tp_row = QHBoxLayout()
        tp_row.setContentsMargins(0, 0, 0, 0)
        tp_row.setSpacing(4)
        self.btn_ramp_slow = QPushButton("スローランプ")
        self.btn_freeze = QPushButton("フリーズ +15f")
        for b in (self.btn_ramp_slow, self.btn_freeze):
            b.setFixedHeight(22)
            tp_row.addWidget(b, 1)

        self.time_curve = _TimeCurveWidget()

        sec_time.body_layout.addLayout(sp_row)
        sec_time.body_layout.addLayout(tk_row)
        sec_time.body_layout.addLayout(tp_row)
        sec_time.body_layout.addWidget(self.time_curve)

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 6, 4)
        root.setSpacing(6)
        root.addWidget(sec_info)
        root.addWidget(sec_trim)
        root.addWidget(sec_xf)
        root.addWidget(sec_time)
        root.addStretch(1)

        for field in self._xf_fields.values():
            field.valueChanged.connect(self._emit_transform)
        self.reset_xf_btn.clicked.connect(self.resetTransformRequested)
        self.xf_kf_toggle.clicked.connect(self._on_xf_kf_toggle)
        self.xf_kf_prev.clicked.connect(lambda: self._jump_xf_kf(-1))
        self.xf_kf_next.clicked.connect(lambda: self._jump_xf_kf(1))
        self.xf_kf_clear.clicked.connect(self.xfKeysCleared)
        self.xf_kf_easing.currentIndexChanged.connect(self._on_xf_kf_easing)

        self.speed_spin.valueChanged.connect(lambda v: self.speedChanged.emit(float(v)))
        self.reset_time_btn.clicked.connect(lambda: self.timePresetRequested.emit("reset", self._local_frame))
        self.tk_toggle.clicked.connect(self._on_tk_toggle)
        self.tk_prev.clicked.connect(lambda: self._jump_tk(-1))
        self.tk_next.clicked.connect(lambda: self._jump_tk(1))
        self.tk_src_spin.valueChanged.connect(self._on_tk_edited)
        self.tk_easing.currentIndexChanged.connect(self._on_tk_edited)
        self.btn_ramp_slow.clicked.connect(lambda: self.timePresetRequested.emit("ramp", self._local_frame))
        self.btn_freeze.clicked.connect(lambda: self.timePresetRequested.emit("freeze", self._local_frame))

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

    def _on_xf_kf_toggle(self) -> None:
        if self._seg is None:
            return
        vals = {k: f.value() for k, f in self._xf_fields.items()}
        em = str(self.xf_kf_easing.currentData() or "linear")
        self.xfKeyToggled.emit(self._local_frame, vals, em)

    def _on_xf_kf_easing(self) -> None:
        self._update_easing_tooltip(self.xf_kf_easing)
        if self._seg is None:
            return
        em = str(self.xf_kf_easing.currentData() or "linear")
        if any(kf.frame == self._local_frame for kf in self._seg.xf_keys):
            self.xfKeyEasingChanged.emit(self._local_frame, em)

    def _jump_xf_kf(self, direction: int) -> None:
        if self._seg is None or not self._seg.xf_keys:
            return
        frames = [kf.frame for kf in self._seg.xf_keys]
        if direction < 0:
            cands = [f for f in frames if f < self._local_frame]
            target = cands[-1] if cands else frames[0]
        else:
            cands = [f for f in frames if f > self._local_frame]
            target = cands[0] if cands else frames[-1]
        self.xfKeyJumpRequested.emit(target)

    def _on_tk_toggle(self) -> None:
        if self._seg is None:
            return
        em = str(self.tk_easing.currentData() or "linear")
        self.timeKeyToggled.emit(self._local_frame, float(self.tk_src_spin.value()), em)

    def _on_tk_edited(self) -> None:
        self._update_easing_tooltip(self.tk_easing)
        if self._seg is None or not self._seg.time_keys:
            return
        em = str(self.tk_easing.currentData() or "linear")
        self.timeKeyUpdated.emit(self._local_frame, float(self.tk_src_spin.value()), em)

    def _jump_tk(self, direction: int) -> None:
        if self._seg is None or not self._seg.time_keys:
            return
        frames = [tk.out_frame for tk in self._seg.time_keys]
        if direction < 0:
            cands = [f for f in frames if f < self._local_frame]
            target = cands[-1] if cands else frames[0]
        else:
            cands = [f for f in frames if f > self._local_frame]
            target = cands[0] if cands else frames[-1]
        self.timeKeyJumpRequested.emit(target)

    def set_enabled_all(self, on: bool) -> None:
        for w in (
            self.clip_start, self.clip_end, self.clip_source_btn, self.reset_xf_btn, *self._quick_btns,
            self.xf_kf_prev, self.xf_kf_toggle, self.xf_kf_next, self.xf_kf_clear, self.xf_kf_easing,
            self.reset_time_btn, self.speed_spin, *self._speed_preset_btns,
            self.tk_prev, self.tk_toggle, self.tk_next, self.tk_src_spin, self.tk_easing,
            self.btn_ramp_slow, self.btn_freeze,
        ):
            w.setEnabled(on)
        for f in self._xf_fields.values():
            f.setEnabled(on)

    def set_local_frame(self, local_f: int) -> None:
        self._local_frame = max(0, int(local_f))
        if self._seg is not None:
            self._sync_frame_widgets(self._seg)

    def _sync_frame_widgets(self, seg: sq.Seg) -> None:
        out_len = sq.seg_len(seg)
        lf = max(0, min(out_len - 1, self._local_frame))
        self._local_frame = lf

        # Transform 値 & キー状態
        vals = kf_mod.eval_transform_at(seg.xf_keys, sq.seg_transform(seg), lf)
        for k, v in zip(("tx", "ty", "tz", "rx", "ry", "rz"), vals):
            self._xf_fields[k].setValue(v)
        cur_xf_kf = next((kf for kf in seg.xf_keys if kf.frame == lf), None)
        on_xf_kf = cur_xf_kf is not None
        self.xf_kf_toggle.setIcon(_make_kf_icon("diamond_on", "#fbbf24") if on_xf_kf else _make_kf_icon("diamond_off"))
        self.xf_kf_toggle.setStyleSheet(
            "QPushButton { background-color: #422006; border: 1px solid #f59e0b; border-radius: 4px; padding: 0px; }"
            if on_xf_kf else _KF_ICON_BTN_CSS
        )
        self.xf_kf_count.setText(f"{len(seg.xf_keys)}")
        self.xf_kf_clear.setEnabled(bool(seg.xf_keys))
        self.xf_kf_prev.setEnabled(bool(seg.xf_keys))
        self.xf_kf_next.setEnabled(bool(seg.xf_keys))
        if cur_xf_kf is not None:
            self.xf_kf_easing.blockSignals(True)
            idx = self.xf_kf_easing.findData(cur_xf_kf.easing)
            if idx >= 0:
                self.xf_kf_easing.setCurrentIndex(idx)
            self.xf_kf_easing.blockSignals(False)
            self._update_easing_tooltip(self.xf_kf_easing)

        # Time Remap 値 & キー状態
        raw_len = max(1, seg.end - seg.start + 1)
        curve = kf_mod.eval_time_curve(seg.time_keys, seg.speed, raw_len)
        cur_src = float(curve[min(lf, len(curve) - 1)])
        cur_tk = next((tk for tk in seg.time_keys if tk.out_frame == lf), None)
        on_tk = cur_tk is not None
        self.tk_toggle.setIcon(_make_kf_icon("diamond_on", "#38bdf8") if on_tk else _make_kf_icon("diamond_off"))
        self.tk_toggle.setStyleSheet(
            "QPushButton { background-color: #0c4a6e; border: 1px solid #0284c7; border-radius: 4px; padding: 0px; }"
            if on_tk else _KF_ICON_BTN_CSS
        )
        self.tk_prev.setEnabled(bool(seg.time_keys))
        self.tk_next.setEnabled(bool(seg.time_keys))
        self.tk_src_spin.blockSignals(True)
        self.tk_src_spin.setRange(0.0, float(max(0, raw_len - 1)))
        self.tk_src_spin.setValue(cur_src)
        self.tk_src_spin.blockSignals(False)
        if cur_tk is not None:
            self.tk_easing.blockSignals(True)
            idx = self.tk_easing.findData(cur_tk.easing)
            if idx >= 0:
                self.tk_easing.setCurrentIndex(idx)
            self.tk_easing.blockSignals(False)
            self._update_easing_tooltip(self.tk_easing)
        self.time_curve.set_data(seg, lf)

    def load_seg(self, seg: sq.Seg | None, *, multi_count: int = 0, multi_frames: int = 0, local_frame: int | None = None) -> None:
        self._seg = seg
        if local_frame is not None:
            self._local_frame = max(0, int(local_frame))
        on = seg is not None
        self.set_enabled_all(on)
        self.clip_start.blockSignals(True)
        self.clip_end.blockSignals(True)
        self.speed_spin.blockSignals(True)
        if on:
            from .i18n import t
            self.clip_start.setRange(0, seg.src_frames - 1)
            self.clip_end.setRange(0, seg.src_frames - 1)
            self.clip_start.setValue(seg.start)
            self.clip_end.setValue(seg.end)
            self.clip_len.setText(t("clip.len_fmt", n=sq.seg_len(seg), src=seg.src_frames))
            self.clip_file.setText(os.path.basename(seg.path))
            self.clip_file.setToolTip(seg.path)
            self.speed_spin.setValue(float(seg.speed))
            self.reset_xf_btn.setEnabled(sq.has_transform(seg))
            self.reset_time_btn.setEnabled(sq.has_time_remap(seg))
            self._sync_frame_widgets(seg)
        elif multi_count > 1:
            self.clip_len.setText(f"{multi_count} 個 (計 {multi_frames} f)")
            self.clip_file.setText(f"{multi_count} 個のブロックを選択中")
            self.clip_file.setToolTip("")
            self.speed_spin.setValue(1.0)
            self.time_curve.set_data(None, 0)
            for f in self._xf_fields.values():
                f.setValue(0.0)
        else:
            self.clip_len.setText("")
            self.clip_file.setText("タイムラインでブロックを選ぶと範囲や位置・回転を編集できます")
            self.clip_file.setToolTip("")
            self.speed_spin.setValue(1.0)
            self.time_curve.set_data(None, 0)
            for f in self._xf_fields.values():
                f.setValue(0.0)
        self.clip_start.blockSignals(False)
        self.clip_end.blockSignals(False)
        self.speed_spin.blockSignals(False)

    @staticmethod
    def _update_easing_tooltip(cb: QComboBox) -> None:
        from .i18n import t
        em = str(cb.currentData() or "linear")
        cb.setToolTip(t(f"kf.tip_{em}"))

    def retranslate_ui(self) -> None:
        from .i18n import t
        self._sec_info.set_title(t("clip.sec_clip"))
        self._sec_trim.set_title(t("clip.sec_trim"))
        self._sec_xf.set_title(t("clip.sec_xf"))
        self._sec_time.set_title(t("clip.sec_time"))
        self.clip_source_btn.setText(t("clip.show_src"))
        self._lab_start.setText(t("clip.start"))
        self._lab_end.setText(t("clip.end"))
        self.reset_xf_btn.setText(t("clip.reset"))
        self.reset_time_btn.setText(t("clip.reset"))
        self._lab_pos.setText(t("clip.pos"))
        self._lab_rot.setText(t("clip.rot"))
        self._lab_yaw.setText(t("clip.yaw_quick"))
        self._lab_hint.setText(t("clip.xf_hint"))
        self._lab_speed.setText(t("clip.speed"))
        self.btn_ramp_slow.setText(t("clip.ramp_slow"))
        self.btn_freeze.setText(t("clip.freeze"))
        # キーフレーム操作ボタンのツールチップ
        for b in (self.xf_kf_prev, self.tk_prev):
            b.setToolTip(t("kf.btn_prev_tip"))
        for b in (self.xf_kf_toggle, self.tk_toggle):
            b.setToolTip(t("kf.btn_toggle_tip"))
        for b in (self.xf_kf_next, self.tk_next):
            b.setToolTip(t("kf.btn_next_tip"))
        self.xf_kf_clear.setToolTip(t("kf.btn_clear_tip"))
        # イージング名の翻訳 + 各項目のツールチップ説明
        for cb in (self.xf_kf_easing, self.tk_easing):
            cb.blockSignals(True)
            for i in range(cb.count()):
                em = str(cb.itemData(i))
                cb.setItemText(i, t(f"kf.ease_{em}"))
                cb.setItemData(i, t(f"kf.tip_{em}"), Qt.ToolTipRole)
            cb.blockSignals(False)
            self._update_easing_tooltip(cb)
