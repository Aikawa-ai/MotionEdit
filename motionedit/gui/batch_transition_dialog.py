"""一括つなぎモーション生成ダイアログ (1 -> N: Source A -> Targets B, C, D, ...)。

MainWindow の MbClient と GenStore を共有し、UI をブロックせずに
非同期キューで 1 件ずつ順番につなぎモーションを生成・書き出しする。
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

from PySide6.QtCore import QRectF, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core import batch_transition as bt
from ..core import sequence as sq
from ..core.gen import MAX_VARIATION
from ..core.motion import MotionClip, is_motion_path, load_clip
from ..core.soma import SomaRef
from ..mb import paths as mbpaths
from . import i18n

# 状態バッジの配色 (背景, 枠線/アクセント, 文字色)
_ROW_STATUS_STYLE: dict[str, tuple[str, str, str]] = {
    "waiting": ("#22262f", "#3b4252", "#9aa3b2"),
    "converting": ("#2b1e3b", "#a855f7", "#d8b4fe"),
    "generating": ("#172554", "#3b82f6", "#93c5fd"),
    "done": ("#122b23", "#14b8a6", "#5eead4"),
    "error": ("#3b1c22", "#ef4444", "#fca5a5"),
    "cancelled": ("#2b2113", "#d97706", "#fcd34d"),
}


class _SingleRetargetThread(QThread):
    """非 SOMA FBX を 1 件ずつ非同期で SOMA 骨格 FBX へ変換するワーカースレッド。"""

    converted = Signal(int, str, str)   # token, orig_path, soma_path
    failed = Signal(int, str, str)      # token, orig_path, error_msg

    def __init__(self, token: int, src_path: str, mb_root: str | None, retarget_fn=None, parent=None):
        super().__init__(parent)
        self._token = int(token)
        self._src_path = src_path
        self._mb_root = mb_root
        self._retarget_fn = retarget_fn

    def run(self) -> None:
        if self.isInterruptionRequested():
            return
        try:
            if self._retarget_fn is not None:
                dst = self._retarget_fn(self._src_path)
            else:
                from ..mb.retarget import retarget_fbx_to_soma
                dst = retarget_fbx_to_soma(self._src_path, root=self._mb_root)
            if not self.isInterruptionRequested():
                self.converted.emit(self._token, self._src_path, dst)
        except Exception as exc:  # noqa: BLE001
            if not self.isInterruptionRequested():
                self.failed.emit(self._token, self._src_path, str(exc))

_DIALOG_QSS = """
QDialog#batchTransitionDialog {
    background-color: #14161b;
    color: #e6e9ef;
}
QFrame#batchHeader {
    background-color: #1a1d24;
    border: 1px solid #282d38;
    border-radius: 8px;
}
QLabel#batchTitle {
    color: #f3f6fc;
    font-size: 14px;
    font-weight: 700;
}
QLabel#batchSubtitle {
    color: #8b95a5;
    font-size: 11px;
}
QLabel#batchFlowPill {
    background-color: #172742;
    color: #60a5fa;
    border: 1px solid #284b82;
    border-radius: 4px;
    padding: 2px 8px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 11px;
    font-weight: 700;
}
QFrame#batchCard {
    background-color: #1a1d24;
    border: 1px solid #282d38;
    border-radius: 8px;
}
QLabel#batchCardTitle {
    color: #e6e9ef;
    font-size: 12px;
    font-weight: 700;
}
QLabel#batchMetaPill {
    background-color: #15181e;
    color: #93c5fd;
    border: 1px solid #2b3446;
    border-radius: 4px;
    padding: 2px 8px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 11px;
}
QLabel#batchCountPill {
    background-color: #15181e;
    color: #9aa3b2;
    border: 1px solid #2c313d;
    border-radius: 10px;
    padding: 1px 8px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#batchFieldLabel {
    color: #9aa3b2;
    font-size: 11px;
    font-weight: 500;
}
QFrame#batchDivider {
    background-color: #262b36;
    max-height: 1px;
    min-height: 1px;
}
QTableWidget#batchTargetTable {
    background-color: #15181e;
    alternate-background-color: #181c23;
    color: #e2e6ee;
    border: 1px solid #2b303c;
    border-radius: 6px;
    gridline-color: #232833;
    outline: 0;
}
QTableWidget#batchTargetTable::item {
    padding: 4px 8px;
    border: none;
}
QTableWidget#batchTargetTable::item:selected {
    background-color: #223454;
    color: #ffffff;
}
QTableWidget#batchTargetTable QHeaderView::section {
    background-color: #20232a;
    color: #9aa3b2;
    border: none;
    border-right: 1px solid #282d38;
    border-bottom: 1px solid #2d3340;
    padding: 6px 8px;
    font-weight: 600;
    font-size: 11px;
}
QProgressBar#batchProgress {
    background-color: #15181e;
    border: 1px solid #2c313d;
    border-radius: 5px;
    text-align: center;
    color: #e6e9ef;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 10px;
    font-weight: 600;
    min-height: 16px;
    max-height: 16px;
}
QProgressBar#batchProgress::chunk {
    background-color: #3b82f6;
    border-radius: 4px;
}
QProgressBar#batchProgress[done="true"]::chunk {
    background-color: #14b8a6;
}
QLabel#batchStatusText {
    color: #cbd5e1;
    font-size: 11px;
}
"""


@dataclass
class _TargetRowData:
    path: str
    n_frames: int = 0
    fps: float = 30.0
    load_error: str = ""
    status: str = "waiting"
    tooltip: str = ""
    mm: float | None = None
    deg: float | None = None


class _DropLineEdit(QLineEdit):
    """FBX / BVH の単一ドロップを受け付けるパス表示欄。"""

    fileDropped = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            if any(is_motion_path(u.toLocalFile()) for u in ev.mimeData().urls()):
                ev.acceptProposedAction()
                return
        ev.ignore()

    def dropEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            for u in ev.mimeData().urls():
                p = u.toLocalFile()
                if is_motion_path(p):
                    self.fileDropped.emit(p)
                    ev.acceptProposedAction()
                    return
        ev.ignore()


class _TargetTable(QTableWidget):
    """FBX / BVH ファイルのドラッグ＆ドロップと空状態ヒント表示を備えたテーブル。"""

    filesDropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(0, 4, parent)
        self.setObjectName("batchTargetTable")
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setWordWrap(False)
        self.setTextElideMode(Qt.ElideMiddle)
        self.setShowGrid(True)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(35)
        self.horizontalHeader().setStretchLastSection(False)
        self.horizontalHeader().setHighlightSections(False)
        self._drag_over = False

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
            paths = [u.toLocalFile() for u in ev.mimeData().urls() if is_motion_path(u.toLocalFile())]
            if paths:
                self.filesDropped.emit(paths)
                ev.acceptProposedAction()
                return
        ev.ignore()

    def paintEvent(self, ev) -> None:
        super().paintEvent(ev)
        if self.rowCount() > 0 and not self._drag_over:
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.Antialiasing)
        vp = QRectF(self.viewport().rect())
        if self._drag_over:
            overlay = vp.adjusted(6, 6, -6, -6)
            p.setPen(QPen(QColor("#3b82f6"), 1.6, Qt.DashLine))
            p.setBrush(QColor(30, 58, 138, 55))
            p.drawRoundedRect(overlay, 6.0, 6.0)
        if self.rowCount() == 0:
            box = vp.adjusted(24, 18, -24, -18)
            border_col = QColor("#3b82f6") if self._drag_over else QColor("#323742")
            p.setPen(QPen(border_col, 1.2, Qt.DashLine))
            p.setBrush(QColor("#181b22"))
            p.drawRoundedRect(box, 6.0, 6.0)
            f = QFont(self.font())
            f.setPointSizeF(max(9.0, self.font().pointSizeF()))
            p.setFont(f)
            p.setPen(QColor("#8b95a5"))
            p.drawText(box.adjusted(12, 0, -12, 0), Qt.AlignCenter | Qt.TextWordWrap, i18n.t("batch.drop_hint"))
        p.end()


def _make_dot(color: str) -> QLabel:
    dot = QLabel()
    dot.setFixedSize(8, 8)
    dot.setStyleSheet(f"background-color: {color}; border-radius: 4px;")
    return dot


class _StatusCellBadge(QWidget):
    """テーブルセル内で中央揃え表示し、その場で状態更新できるカラーバッジ。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background: transparent;")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 3, 6, 3)
        lay.setSpacing(0)
        self._lbl = QLabel()
        self._lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self._lbl, 1)

    def set_state(self, text: str, state: str, tooltip: str = "") -> None:
        bg, border, fg = _ROW_STATUS_STYLE.get(state, _ROW_STATUS_STYLE["waiting"])
        self._lbl.setText(text)
        self._lbl.setStyleSheet(
            f"QLabel {{"
            f" background-color: {bg};"
            f" color: {fg};"
            f" border: 1px solid {border};"
            f" border-radius: 4px;"
            f" padding: 1px 8px;"
            f" font-size: 11px;"
            f" font-weight: 600;"
            f"}}"
        )
        self._lbl.setToolTip(tooltip)
        self.setToolTip(tooltip)


def _norm_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path)) if path else ""


class BatchTransitionDialog(QDialog):
    """1-to-N 一括つなぎモーション生成ダイアログ (Source A -> Targets B, C, D, ...)。"""

    def __init__(self, main_window, parent=None):
        super().__init__(parent or main_window)
        self._win = main_window
        self.setObjectName("batchTransitionDialog")
        self.setStyleSheet(_DIALOG_QSS)
        self.resize(940, 835)
        self.setMinimumSize(800, 640)

        # 状態
        self._src_path: str = ""
        self._src_clip: MotionClip | None = None
        self._active_src_clip: MotionClip | None = None
        self._local_clips: dict[str, MotionClip] = {}
        self._retarget_cache: dict[str, str] = {}
        self._retarget_thread: _SingleRetargetThread | None = None
        self._retiring_threads: list[_SingleRetargetThread] = []
        self._retarget_fn = None        # テスト用フック (callable(path) -> soma_path)
        self._rows: list[_TargetRowData] = []
        self._running: bool = False
        self._cancelled: bool = False
        self._waiting_engine: bool = False
        self._run_token: int = 0
        self._mb_bound = None
        self._queue_indices: list[int] = []
        self._active_row: int | None = None
        self._active_prep = None
        self._active_cfg: bt.BatchConfig | None = None
        self._active_used_paths: set[str] = set()
        self._inflight_req_id: int | None = None
        self._done_count: int = 0
        self._ok_count: int = 0
        self._err_count: int = 0
        self._total_count: int = 0
        self._succeeded_paths: list[str] = []

        self._build_ui()
        self._load_settings()
        self.retranslate_ui()
        self.refresh_from_window(auto_pick_source=True)
        self._update_controls()

    # ---------------------------------------------------------------- UI 構築
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # ---- ヘッダー
        hdr = QFrame()
        hdr.setObjectName("batchHeader")
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(12, 9, 12, 9)
        hl.setSpacing(10)
        self._flow_pill = QLabel("1 → N")
        self._flow_pill.setObjectName("batchFlowPill")
        self._flow_pill.setFixedHeight(24)
        hl.addWidget(self._flow_pill, 0, Qt.AlignVCenter)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(1)
        self._title_lbl = QLabel()
        self._title_lbl.setObjectName("batchTitle")
        self._subtitle_lbl = QLabel()
        self._subtitle_lbl.setObjectName("batchSubtitle")
        title_col.addWidget(self._title_lbl)
        title_col.addWidget(self._subtitle_lbl)
        hl.addLayout(title_col, 1)
        root.addWidget(hdr)

        # ---- セクション A: Source ("From") Motion A
        card_a = QFrame()
        card_a.setObjectName("batchCard")
        la = QVBoxLayout(card_a)
        la.setContentsMargins(12, 10, 12, 10)
        la.setSpacing(8)

        hdr_a = QHBoxLayout()
        hdr_a.setContentsMargins(0, 0, 0, 0)
        hdr_a.setSpacing(7)
        hdr_a.addWidget(_make_dot("#fbbf24"))
        self._sec_src_lbl = QLabel()
        self._sec_src_lbl.setObjectName("batchCardTitle")
        hdr_a.addWidget(self._sec_src_lbl)
        hdr_a.addStretch(1)
        self.src_meta_lbl = QLabel()
        self.src_meta_lbl.setObjectName("batchMetaPill")
        hdr_a.addWidget(self.src_meta_lbl)
        la.addLayout(hdr_a)

        src_row1 = QHBoxLayout()
        src_row1.setContentsMargins(0, 0, 0, 0)
        src_row1.setSpacing(6)
        self.src_path_edit = _DropLineEdit()
        self.src_path_edit.setReadOnly(True)
        self.src_path_edit.setMinimumHeight(28)
        self.src_browse_btn = QPushButton()
        self.src_browse_btn.setMinimumHeight(28)
        self.src_browse_btn.setMinimumWidth(82)
        src_row1.addWidget(self.src_path_edit, 1)
        src_row1.addWidget(self.src_browse_btn)
        la.addLayout(src_row1)

        src_row2 = QHBoxLayout()
        src_row2.setContentsMargins(0, 0, 0, 0)
        src_row2.setSpacing(8)
        self._src_pick_lbl = QLabel()
        self._src_pick_lbl.setObjectName("batchFieldLabel")
        self.src_bin_combo = QComboBox()
        self.src_bin_combo.setMinimumHeight(26)
        self.src_bin_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self._src_exit_lbl = QLabel()
        self._src_exit_lbl.setObjectName("batchFieldLabel")
        self.src_exit_spin = QSpinBox()
        self.src_exit_spin.setRange(0, 0)
        self.src_exit_spin.setSuffix(" f")
        self.src_exit_spin.setMinimumWidth(96)
        self.src_exit_spin.setMinimumHeight(26)
        self.src_exit_spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        src_row2.addWidget(self._src_pick_lbl)
        src_row2.addWidget(self.src_bin_combo, 1)
        src_row2.addSpacing(12)
        src_row2.addWidget(self._src_exit_lbl)
        src_row2.addWidget(self.src_exit_spin)
        la.addLayout(src_row2)
        root.addWidget(card_a)

        # ---- セクション B: Target ("To") Motions list
        card_b = QFrame()
        card_b.setObjectName("batchCard")
        lb = QVBoxLayout(card_b)
        lb.setContentsMargins(12, 10, 12, 10)
        lb.setSpacing(8)

        hdr_b = QHBoxLayout()
        hdr_b.setContentsMargins(0, 0, 0, 0)
        hdr_b.setSpacing(7)
        hdr_b.addWidget(_make_dot("#3b82f6"))
        self._sec_targets_lbl = QLabel()
        self._sec_targets_lbl.setObjectName("batchCardTitle")
        self._target_count_lbl = QLabel()
        self._target_count_lbl.setObjectName("batchCountPill")
        hdr_b.addWidget(self._sec_targets_lbl)
        hdr_b.addWidget(self._target_count_lbl)
        hdr_b.addStretch(1)
        lb.addLayout(hdr_b)

        tb_b = QHBoxLayout()
        tb_b.setContentsMargins(0, 0, 0, 0)
        tb_b.setSpacing(6)
        self.add_files_btn = QPushButton()
        self.add_files_btn.setMinimumHeight(26)
        self.add_bin_btn = QPushButton()
        self.add_bin_btn.setMinimumHeight(26)
        self.remove_btn = QPushButton()
        self.remove_btn.setObjectName("dangerButton")
        self.remove_btn.setMinimumHeight(26)
        self.clear_btn = QPushButton()
        self.clear_btn.setObjectName("dangerButton")
        self.clear_btn.setMinimumHeight(26)
        tb_b.addWidget(self.add_files_btn)
        tb_b.addWidget(self.add_bin_btn)
        tb_b.addStretch(1)
        tb_b.addWidget(self.remove_btn)
        tb_b.addWidget(self.clear_btn)
        lb.addLayout(tb_b)

        self.target_table = _TargetTable()
        self.target_table.setMinimumHeight(210)
        hh = self.target_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.Fixed)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.Fixed)
        self.target_table.setColumnWidth(1, 116)
        self.target_table.setColumnWidth(3, 200)
        lb.addWidget(self.target_table, 1)
        root.addWidget(card_b, 1)

        # ---- セクション C: Transition & Export Settings
        card_c = QFrame()
        card_c.setObjectName("batchCard")
        lc = QVBoxLayout(card_c)
        lc.setContentsMargins(12, 10, 12, 10)
        lc.setSpacing(8)

        hdr_c = QHBoxLayout()
        hdr_c.setContentsMargins(0, 0, 0, 0)
        hdr_c.setSpacing(7)
        hdr_c.addWidget(_make_dot("#14b8a6"))
        self._sec_settings_lbl = QLabel()
        self._sec_settings_lbl.setObjectName("batchCardTitle")
        hdr_c.addWidget(self._sec_settings_lbl)
        hdr_c.addStretch(1)
        lc.addLayout(hdr_c)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(7)

        # 行 0: すき間長さ / 位置合わせ / 出力モード
        self._gap_lbl = QLabel()
        self._gap_lbl.setObjectName("batchFieldLabel")
        self.gap_combo = QComboBox()
        self.gap_combo.setMinimumHeight(26)
        for g in sq.GAP_FRAMES:
            self.gap_combo.addItem(f"{g} f", g)

        self._align_lbl = QLabel()
        self._align_lbl.setObjectName("batchFieldLabel")
        self.align_combo = QComboBox()
        self.align_combo.setMinimumHeight(26)
        for mode in ("position", "position+yaw", "none"):
            self.align_combo.addItem(mode, mode)

        self._out_mode_lbl = QLabel()
        self._out_mode_lbl.setObjectName("batchFieldLabel")
        self.output_mode_combo = QComboBox()
        self.output_mode_combo.setMinimumHeight(26)
        for om in bt.OUTPUT_MODES:
            self.output_mode_combo.addItem(om, om)

        grid.addWidget(self._gap_lbl, 0, 0)
        grid.addWidget(self.gap_combo, 0, 1)
        grid.addWidget(self._align_lbl, 0, 2)
        grid.addWidget(self.align_combo, 0, 3)
        grid.addWidget(self._out_mode_lbl, 0, 4)
        grid.addWidget(self.output_mode_combo, 0, 5)

        # 行 1: 変化 / ターゲット枚数 / 移動量
        self._var_lbl = QLabel()
        self._var_lbl.setObjectName("batchFieldLabel")
        self.var_spin = QSpinBox()
        self.var_spin.setRange(0, MAX_VARIATION)
        self.var_spin.setMinimumHeight(26)
        self.var_spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._targets_lbl = QLabel()
        self._targets_lbl.setObjectName("batchFieldLabel")
        self.targets_spin = QSpinBox()
        self.targets_spin.setRange(1, 4)
        self.targets_spin.setValue(4)
        self.targets_spin.setMinimumHeight(26)
        self.targets_spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._travel_lbl = QLabel()
        self._travel_lbl.setObjectName("batchFieldLabel")
        self.travel_spin = QDoubleSpinBox()
        self.travel_spin.setRange(0.0, 3.0)
        self.travel_spin.setSingleStep(0.1)
        self.travel_spin.setDecimals(2)
        self.travel_spin.setValue(1.0)
        self.travel_spin.setSuffix(" x")
        self.travel_spin.setMinimumHeight(26)
        self.travel_spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        grid.addWidget(self._var_lbl, 1, 0)
        grid.addWidget(self.var_spin, 1, 1)
        grid.addWidget(self._targets_lbl, 1, 2)
        grid.addWidget(self.targets_spin, 1, 3)
        grid.addWidget(self._travel_lbl, 1, 4)
        grid.addWidget(self.travel_spin, 1, 5)

        # 行 2: 出力形式 / ファイル名パターン / 上書き
        self._fmt_lbl = QLabel()
        self._fmt_lbl.setObjectName("batchFieldLabel")
        self.format_combo = QComboBox()
        self.format_combo.setMinimumHeight(26)
        for ext in bt.OUTPUT_EXTS:
            self.format_combo.addItem(f"{ext.lstrip('.').upper()} ({ext})", ext)

        self._pattern_lbl = QLabel()
        self._pattern_lbl.setObjectName("batchFieldLabel")
        self.pattern_edit = QLineEdit("{src}_to_{dst}")
        self.pattern_edit.setMinimumHeight(26)
        self.pattern_edit.setToolTip("{src}, {dst}, {gap}, {mode}, {var}, {entry}")

        self.overwrite_chk = QCheckBox()

        grid.addWidget(self._fmt_lbl, 2, 0)
        grid.addWidget(self.format_combo, 2, 1)
        grid.addWidget(self._pattern_lbl, 2, 2)
        grid.addWidget(self.pattern_edit, 2, 3)
        grid.addWidget(self.overwrite_chk, 2, 4, 1, 2)

        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        grid.setColumnStretch(5, 1)
        lc.addLayout(grid)

        div = QFrame()
        div.setObjectName("batchDivider")
        lc.addWidget(div)

        # 行 3: 出力フォルダ + 参照 + フォルダを開く
        out_row = QHBoxLayout()
        out_row.setContentsMargins(0, 0, 0, 0)
        out_row.setSpacing(6)
        self._out_dir_lbl = QLabel()
        self._out_dir_lbl.setObjectName("batchFieldLabel")
        self.out_dir_edit = QLineEdit()
        self.out_dir_edit.setMinimumHeight(26)
        self.out_browse_btn = QPushButton()
        self.out_browse_btn.setMinimumHeight(26)
        self.out_browse_btn.setMinimumWidth(78)
        self.open_folder_btn = QPushButton()
        self.open_folder_btn.setMinimumHeight(26)
        out_row.addWidget(self._out_dir_lbl)
        out_row.addWidget(self.out_dir_edit, 1)
        out_row.addWidget(self.out_browse_btn)
        out_row.addWidget(self.open_folder_btn)
        lc.addLayout(out_row)

        # 行 4: メディアビンへ追加 + 非 SOMA 自動変換
        opt_row = QHBoxLayout()
        opt_row.setContentsMargins(0, 0, 0, 0)
        opt_row.setSpacing(18)
        self.add_to_bin_chk = QCheckBox()
        self.add_to_bin_chk.setChecked(True)
        self.auto_retarget_chk = QCheckBox()
        self.auto_retarget_chk.setChecked(True)
        opt_row.addWidget(self.add_to_bin_chk)
        opt_row.addWidget(self.auto_retarget_chk)
        opt_row.addStretch(1)
        lc.addLayout(opt_row)
        root.addWidget(card_c)

        # ---- フッター: 進捗 + ステータス + ボタン
        foot = QVBoxLayout()
        foot.setContentsMargins(0, 2, 0, 0)
        foot.setSpacing(6)

        self.status_lbl = QLabel()
        self.status_lbl.setObjectName("batchStatusText")
        foot.addWidget(self.status_lbl)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("batchProgress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        foot.addWidget(self.progress_bar)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 4, 0, 0)
        btn_row.setSpacing(8)
        btn_row.addStretch(1)

        self.cancel_btn = QPushButton()
        self.cancel_btn.setObjectName("dangerButton")
        self.cancel_btn.setMinimumHeight(30)
        self.cancel_btn.setMinimumWidth(92)
        self.cancel_btn.setEnabled(False)

        self.start_btn = QPushButton()
        self.start_btn.setObjectName("primaryButton")
        self.start_btn.setMinimumHeight(30)
        self.start_btn.setMinimumWidth(156)

        self.close_btn = QPushButton()
        self.close_btn.setMinimumHeight(30)
        self.close_btn.setMinimumWidth(84)

        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.close_btn)
        foot.addLayout(btn_row)
        root.addLayout(foot)

        # ---- シグナル接続
        self.src_browse_btn.clicked.connect(self._browse_source)
        self.src_path_edit.fileDropped.connect(self.set_source_path)
        self.src_bin_combo.activated.connect(self._on_src_bin_picked)

        self.add_files_btn.clicked.connect(self._browse_targets)
        self.add_bin_btn.clicked.connect(self.add_targets_from_bin)
        self.remove_btn.clicked.connect(self.remove_selected_targets)
        self.clear_btn.clicked.connect(self.clear_targets)
        self.target_table.filesDropped.connect(self.add_target_paths)
        self.target_table.itemSelectionChanged.connect(self._update_controls)

        self.gap_combo.currentIndexChanged.connect(self._on_export_opts_changed)
        self.output_mode_combo.currentIndexChanged.connect(self._on_export_opts_changed)
        self.var_spin.valueChanged.connect(self._on_export_opts_changed)
        self.format_combo.currentIndexChanged.connect(self._on_export_opts_changed)
        self.pattern_edit.textChanged.connect(self._on_export_opts_changed)
        self.out_dir_edit.textChanged.connect(self._on_out_dir_changed)
        self.out_browse_btn.clicked.connect(self._browse_out_dir)
        self.open_folder_btn.clicked.connect(self._open_out_dir)

        self.start_btn.clicked.connect(self.start_batch)
        self.cancel_btn.clicked.connect(self.cancel_batch)
        self.close_btn.clicked.connect(self.close)

    # ---------------------------------------------------------------- 設定の復元/保存
    def _load_settings(self) -> None:
        s = getattr(self._win, "settings", None)
        if s is None:
            self._set_combo_data(self.gap_combo, 24)
            return

        def _int(key: str, default: int) -> int:
            try:
                return int(s.value(key, default))
            except (TypeError, ValueError):
                return default

        def _float(key: str, default: float) -> float:
            try:
                return float(s.value(key, default))
            except (TypeError, ValueError):
                return default

        def _bool(key: str, default: bool) -> bool:
            v = s.value(key, default)
            if isinstance(v, bool):
                return v
            txt = str(v).strip().lower()
            if txt in ("1", "true", "yes"):
                return True
            if txt in ("0", "false", "no"):
                return False
            return default

        self._set_combo_data(self.gap_combo, _int("batch_transition/gap", 24))
        self._set_combo_data(self.align_combo, str(s.value("batch_transition/align", "position") or "position"))
        self._set_combo_data(
            self.output_mode_combo,
            str(s.value("batch_transition/output_mode", "transition_only") or "transition_only"),
        )
        self.var_spin.setValue(max(0, min(MAX_VARIATION, _int("batch_transition/variation", 0))))
        self.targets_spin.setValue(max(1, min(4, _int("batch_transition/targets", 4))))
        self.travel_spin.setValue(max(0.0, min(3.0, _float("batch_transition/travel", 1.0))))
        self._set_combo_data(self.format_combo, str(s.value("batch_transition/ext", ".fbx") or ".fbx"))
        pat = str(s.value("batch_transition/pattern", "{src}_to_{dst}") or "{src}_to_{dst}")
        self.pattern_edit.setText(pat)
        self.overwrite_chk.setChecked(_bool("batch_transition/overwrite", False))
        self.add_to_bin_chk.setChecked(_bool("batch_transition/add_to_bin", True))
        self.auto_retarget_chk.setChecked(_bool("batch_transition/auto_retarget", True))
        out_dir = str(s.value("batch_transition/out_dir", "") or "")
        if out_dir:
            self.out_dir_edit.setText(out_dir)

    def _save_settings(self) -> None:
        s = getattr(self._win, "settings", None)
        if s is None:
            return
        s.setValue("batch_transition/gap", int(self.gap_combo.currentData() or 24))
        s.setValue("batch_transition/align", str(self.align_combo.currentData() or "position"))
        s.setValue("batch_transition/output_mode", str(self.output_mode_combo.currentData() or "transition_only"))
        s.setValue("batch_transition/variation", int(self.var_spin.value()))
        s.setValue("batch_transition/targets", int(self.targets_spin.value()))
        s.setValue("batch_transition/travel", float(self.travel_spin.value()))
        s.setValue("batch_transition/ext", str(self.format_combo.currentData() or ".fbx"))
        s.setValue("batch_transition/pattern", self.pattern_edit.text().strip() or "{src}_to_{dst}")
        s.setValue("batch_transition/overwrite", bool(self.overwrite_chk.isChecked()))
        s.setValue("batch_transition/add_to_bin", bool(self.add_to_bin_chk.isChecked()))
        s.setValue("batch_transition/auto_retarget", bool(self.auto_retarget_chk.isChecked()))
        if self.out_dir_edit.text().strip():
            s.setValue("batch_transition/out_dir", self.out_dir_edit.text().strip())

    @staticmethod
    def _set_combo_data(combo: QComboBox, value) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    # ---------------------------------------------------------------- 多言語対応
    def retranslate_ui(self) -> None:
        t = i18n.t
        self.setWindowTitle(t("batch.title"))
        self._title_lbl.setText(t("batch.title"))
        self._subtitle_lbl.setText(t("batch.subtitle"))

        self._sec_src_lbl.setText(t("batch.sec_src"))
        self.src_path_edit.setPlaceholderText(t("batch.src_placeholder"))
        self.src_browse_btn.setText(t("batch.browse"))
        self._src_pick_lbl.setText(t("batch.pick_from_bin"))
        self._src_exit_lbl.setText(t("batch.src_exit"))
        self._refresh_src_meta_label()
        self._populate_src_bin_combo()

        self._sec_targets_lbl.setText(t("batch.sec_targets"))
        self._refresh_target_count()
        self.add_files_btn.setText(t("batch.add_files"))
        self.add_bin_btn.setText(t("batch.add_from_bin"))
        self.remove_btn.setText(t("batch.remove"))
        self.clear_btn.setText(t("batch.clear"))
        self.target_table.setHorizontalHeaderLabels([
            t("batch.col_target"),
            t("batch.col_entry"),
            t("batch.col_output"),
            t("batch.col_status"),
        ])

        self._sec_settings_lbl.setText(t("batch.sec_settings"))
        self._gap_lbl.setText(t("batch.gap_len"))
        self.gap_combo.blockSignals(True)
        for idx in range(self.gap_combo.count()):
            g = int(self.gap_combo.itemData(idx))
            self.gap_combo.setItemText(idx, t("batch.gap_item", g=g, sec=g / 30.0))
        self.gap_combo.blockSignals(False)

        self._align_lbl.setText(t("batch.align"))
        align_keys = {"position": "joint.align_pos", "position+yaw": "joint.align_pos_yaw", "none": "joint.align_none"}
        self.align_combo.blockSignals(True)
        for idx in range(self.align_combo.count()):
            key = align_keys.get(self.align_combo.itemData(idx))
            if key:
                self.align_combo.setItemText(idx, t(key))
        self.align_combo.blockSignals(False)

        self._out_mode_lbl.setText(t("batch.output_mode"))
        mode_keys = {
            "transition_only": "batch.mode_transition_only",
            "with_anchors": "batch.mode_with_anchors",
            "full_concat": "batch.mode_full_concat",
        }
        self.output_mode_combo.blockSignals(True)
        for idx in range(self.output_mode_combo.count()):
            key = mode_keys.get(self.output_mode_combo.itemData(idx))
            if key:
                self.output_mode_combo.setItemText(idx, t(key))
        self.output_mode_combo.blockSignals(False)

        self._var_lbl.setText(t("batch.variation"))
        self._targets_lbl.setText(t("batch.targets"))
        self._travel_lbl.setText(t("batch.travel"))
        self._fmt_lbl.setText(t("batch.format"))
        self._pattern_lbl.setText(t("batch.pattern"))
        self.overwrite_chk.setText(t("batch.overwrite"))
        self._out_dir_lbl.setText(t("batch.out_dir"))
        self.out_dir_edit.setPlaceholderText(t("batch.out_dir_placeholder"))
        self.out_browse_btn.setText(t("batch.browse"))
        self.open_folder_btn.setText(t("batch.open_folder"))
        self.add_to_bin_chk.setText(t("batch.add_to_bin"))
        self.auto_retarget_chk.setText(t("batch.auto_retarget"))

        self.start_btn.setText(t("batch.btn_start"))
        self.cancel_btn.setText(t("batch.btn_cancel"))
        self.close_btn.setText(t("batch.btn_close"))

        if not self._running and self._done_count == 0:
            self.status_lbl.setText(t("batch.status_ready"))

        # 各行の状態バッジ文言を言語に合わせて更新
        for row, info in enumerate(self._rows):
            self._apply_row_badge(row, info)
        self.target_table.viewport().update()

    # ---------------------------------------------------------------- MainWindow 同期
    def _selected_timeline_path(self) -> str | None:
        if self._win is None or not hasattr(self._win, "spec"):
            return None
        segs = self._win.spec.segs
        if not segs:
            return None
        if hasattr(self._win, "_sel_index") and getattr(self._win, "sel_kind", "none") == "seg":
            idx = self._win._sel_index()
            if 0 <= idx < len(segs):
                return os.path.abspath(segs[idx].path)
        return None

    def _window_bin_paths(self) -> list[str]:
        if self._win is None:
            return []
        raw = list(getattr(self._win, "bin_paths", []) or [])
        seen: set[str] = set()
        out: list[str] = []
        for p in raw:
            ap = os.path.abspath(p)
            nk = _norm_key(ap)
            if nk not in seen:
                seen.add(nk)
                out.append(ap)
        # タイムラインに載っているクリップも補完
        spec = getattr(self._win, "spec", None)
        if spec is not None:
            for seg in spec.segs:
                ap = os.path.abspath(seg.path)
                nk = _norm_key(ap)
                if nk not in seen:
                    seen.add(nk)
                    out.append(ap)
        return out

    def _populate_src_bin_combo(self) -> None:
        self.src_bin_combo.blockSignals(True)
        self.src_bin_combo.clear()
        self.src_bin_combo.addItem(i18n.t("batch.pick_placeholder"), "")

        sel_p = self._selected_timeline_path()
        added_keys: set[str] = set()
        if sel_p:
            clip = self._get_cached_clip(sel_p)
            meta = f"  ({clip.n_frames}f)" if clip is not None else ""
            label = i18n.t("batch.pick_selected_tag", name=os.path.basename(sel_p)) + meta
            self.src_bin_combo.addItem(label, sel_p)
            added_keys.add(_norm_key(sel_p))

        for p in self._window_bin_paths():
            nk = _norm_key(p)
            if nk in added_keys:
                continue
            added_keys.add(nk)
            clip = self._get_cached_clip(p)
            meta = f"  ({clip.n_frames}f)" if clip is not None else ""
            self.src_bin_combo.addItem(f"{os.path.basename(p)}{meta}", p)

        # 現在の Source A と一致する項目があれば選択表示
        if self._src_path:
            cur_k = _norm_key(self._src_path)
            for i in range(1, self.src_bin_combo.count()):
                if _norm_key(str(self.src_bin_combo.itemData(i) or "")) == cur_k:
                    self.src_bin_combo.setCurrentIndex(i)
                    break
        self.src_bin_combo.blockSignals(False)

    def refresh_from_window(self, *, auto_pick_source: bool = False) -> None:
        self._populate_src_bin_combo()
        if auto_pick_source and not self._src_path:
            cand = self._selected_timeline_path()
            if not cand and self._win is not None:
                cand = getattr(self._win, "_bin_preview_path", None)
            if not cand:
                bins = self._window_bin_paths()
                if bins:
                    cand = bins[0]
            if cand and (os.path.isfile(cand) or self._get_cached_clip(cand) is not None):
                self.set_source_path(cand)
        self._update_controls()

    # ---------------------------------------------------------------- クリップ読込ヘルパー
    def _get_cached_clip(self, path: str) -> MotionClip | None:
        ap = os.path.abspath(path)
        nk = _norm_key(ap)
        if self._win is not None and hasattr(self._win, "media"):
            c = self._win.media.get(ap)
            if c is not None:
                return c
            for k, v in self._win.media.items():
                if _norm_key(k) == nk:
                    return v
        return self._local_clips.get(nk)

    def _load_clip(self, path: str) -> MotionClip:
        cached = self._get_cached_clip(path)
        if cached is not None:
            return cached
        ap = os.path.abspath(path)
        clip = load_clip(ap)
        self._local_clips[_norm_key(ap)] = clip
        return clip

    def _last_dir(self) -> str:
        if self._src_path:
            d = os.path.dirname(self._src_path)
            if os.path.isdir(d):
                return d
        if self._win is not None and hasattr(self._win, "_last_dir"):
            return self._win._last_dir("lastOpenDir")
        return ""

    # ---------------------------------------------------------------- Source A 操作
    def _browse_source(self) -> None:
        p, _ = QFileDialog.getOpenFileName(
            self, i18n.t("batch.dlg_pick_src"), self._last_dir(), i18n.t("batch.filter_motion")
        )
        if p:
            self.set_source_path(p)

    def _on_src_bin_picked(self, index: int) -> None:
        p = self.src_bin_combo.itemData(index)
        if p:
            self.set_source_path(str(p))

    def set_source_path(self, path: str) -> bool:
        ap = os.path.abspath(path)
        self._src_path = ap
        self.src_path_edit.setText(ap)
        self.src_path_edit.setToolTip(ap)
        try:
            clip = self._load_clip(ap)
        except Exception as exc:  # noqa: BLE001
            self._src_clip = None
            self.src_exit_spin.setRange(0, 0)
            self.src_exit_spin.setValue(0)
            self.src_meta_lbl.setText(i18n.t("batch.src_meta_err", err=str(exc)))
            self.src_meta_lbl.setStyleSheet(
                "QLabel#batchMetaPill { background-color: #3b1c22; color: #fca5a5; border: 1px solid #dc2626; }"
            )
            self._refresh_output_previews()
            self._update_controls()
            return False

        self._src_clip = clip
        self.src_exit_spin.setRange(0, max(0, clip.n_frames - 1))
        self.src_exit_spin.setValue(max(0, clip.n_frames - 1))
        self.src_meta_lbl.setStyleSheet("")
        self._refresh_src_meta_label()
        if os.path.splitext(ap)[1].lower() == ".bvh" and str(self.format_combo.currentData()) == ".fbx":
            self._set_combo_data(self.format_combo, ".bvh")
        if not self.out_dir_edit.text().strip():
            d = os.path.dirname(ap)
            if d:
                self.out_dir_edit.setText(os.path.join(d, "transitions"))
        self._populate_src_bin_combo()
        self._refresh_output_previews()
        self._update_controls()
        return True

    def _refresh_src_meta_label(self) -> None:
        if self._src_clip is None:
            self.src_meta_lbl.setText(i18n.t("batch.src_meta_empty"))
            return
        c = self._src_clip
        self.src_meta_lbl.setText(i18n.t("batch.src_meta_fmt", n=c.n_frames, sec=c.duration, fps=c.fps))

    # ---------------------------------------------------------------- Targets 操作
    def _browse_targets(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, i18n.t("batch.dlg_pick_targets"), self._last_dir(), i18n.t("batch.filter_motion")
        )
        if paths:
            self.add_target_paths(paths)

    def add_targets_from_bin(self) -> int:
        src_k = _norm_key(self._src_path) if self._src_path else ""
        cands = [p for p in self._window_bin_paths() if _norm_key(p) != src_k]
        added = self.add_target_paths(cands)
        if added == 0 and not self._running:
            self.status_lbl.setText(i18n.t("batch.bin_none_added"))
        return added

    def add_target_paths(self, paths: list[str]) -> int:
        existing = {_norm_key(r.path) for r in self._rows}
        added = 0
        for raw in paths:
            if not raw:
                continue
            ap = os.path.abspath(raw)
            nk = _norm_key(ap)
            if nk in existing:
                continue
            existing.add(nk)

            row_data = _TargetRowData(path=ap)
            try:
                clip = self._load_clip(ap)
                row_data.n_frames = clip.n_frames
                row_data.fps = clip.fps
            except Exception as exc:  # noqa: BLE001
                row_data.load_error = str(exc)

            self._append_target_row(row_data)
            added += 1

        if added:
            self._refresh_target_count()
            self._refresh_output_previews()
            self._update_controls()
        return added

    def _append_target_row(self, data: _TargetRowData) -> int:
        row = len(self._rows)
        self._rows.append(data)
        self.target_table.insertRow(row)
        self.target_table.setRowHeight(row, 35)

        # Col 0: Target file
        fname = os.path.basename(data.path)
        meta = f"  ({data.n_frames}f)" if data.n_frames > 0 else ""
        it_name = QTableWidgetItem(f"{fname}{meta}")
        it_name.setToolTip(data.path)
        self.target_table.setItem(row, 0, it_name)

        # Col 1: Entry Frame spinbox
        spin = QSpinBox()
        spin.setRange(0, max(0, data.n_frames - 1) if data.n_frames > 0 else 999999)
        spin.setValue(0)
        spin.setSuffix(" f")
        spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        spin.setFixedHeight(25)
        spin.valueChanged.connect(self._on_export_opts_changed)
        spin_wrap = QWidget()
        spin_wrap.setStyleSheet("background: transparent;")
        sl = QHBoxLayout(spin_wrap)
        sl.setContentsMargins(6, 2, 6, 2)
        sl.addWidget(spin)
        self.target_table.setCellWidget(row, 1, spin_wrap)

        # Col 2: Output filename
        it_out = QTableWidgetItem("")
        self.target_table.setItem(row, 2, it_out)

        # Col 3: Status badge (in-place updatable)
        self.target_table.setCellWidget(row, 3, _StatusCellBadge())
        self._apply_row_badge(row, data)
        return row

    def _entry_spin(self, row: int) -> QSpinBox | None:
        w = self.target_table.cellWidget(row, 1)
        if w is None:
            return None
        return w.findChild(QSpinBox)

    def remove_selected_targets(self) -> None:
        if self._running:
            return
        rows = sorted({idx.row() for idx in self.target_table.selectedIndexes()}, reverse=True)
        for r in rows:
            if 0 <= r < len(self._rows):
                self._rows.pop(r)
                self.target_table.removeRow(r)
        self._refresh_target_count()
        self._refresh_output_previews()
        self._update_controls()

    def clear_targets(self) -> None:
        if self._running:
            return
        self._rows.clear()
        self.target_table.setRowCount(0)
        self._refresh_target_count()
        self._update_controls()

    def _refresh_target_count(self) -> None:
        self._target_count_lbl.setText(i18n.t("batch.target_count", n=len(self._rows)))

    # ---------------------------------------------------------------- 出力名プレビュー
    def _on_export_opts_changed(self, *_args) -> None:
        self._refresh_output_previews()

    def _on_out_dir_changed(self, *_args) -> None:
        self._refresh_output_previews()
        self._update_controls()

    def _browse_out_dir(self) -> None:
        cur = self.out_dir_edit.text().strip() or self._last_dir()
        d = QFileDialog.getExistingDirectory(self, i18n.t("batch.dlg_pick_outdir"), cur)
        if d:
            self.out_dir_edit.setText(d)

    def _open_out_dir(self) -> None:
        d = self.out_dir_edit.text().strip()
        if not d:
            return
        if not os.path.isdir(d):
            parent = os.path.dirname(d)
            if parent and os.path.isdir(parent):
                d = parent
            else:
                return
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(d)))

    def build_config(self) -> bt.BatchConfig:
        targets = tuple(
            bt.BatchTarget(
                path=r.path,
                entry_frame=int(self._entry_spin(i).value()) if self._entry_spin(i) is not None else 0,
            )
            for i, r in enumerate(self._rows)
        )
        root_bone = None
        easing = "smoothstep"
        hip_height = True
        if self._win is not None and hasattr(self._win, "spec"):
            root_bone = self._win.spec.root_bone
            easing = self._win.spec.easing
            hip_height = self._win.spec.hip_height
        return bt.BatchConfig(
            src_path=self._src_path,
            targets=targets,
            out_dir=self.out_dir_edit.text().strip(),
            src_exit_frame=int(self.src_exit_spin.value()) if self._src_clip is not None else None,
            gap=int(self.gap_combo.currentData() or 24),
            align=str(self.align_combo.currentData() or "position"),
            gap_targets=int(self.targets_spin.value()),
            gap_travel=round(float(self.travel_spin.value()), 4),
            gap_variation=int(self.var_spin.value()),
            output_mode=str(self.output_mode_combo.currentData() or "transition_only"),
            output_ext=str(self.format_combo.currentData() or ".fbx"),
            name_template=self.pattern_edit.text().strip() or "{src}_to_{dst}",
            overwrite=bool(self.overwrite_chk.isChecked()),
            root_bone=root_bone,
            easing=easing,
            hip_height=hip_height,
            auto_retarget=bool(self.auto_retarget_chk.isChecked()),
        )

    def _refresh_output_previews(self) -> None:
        if not self._rows:
            return
        src_for_preview = self._src_path or "source.fbx"
        out_dir_for_preview = self.out_dir_edit.text().strip() or os.path.abspath(".")
        targets = tuple(
            bt.BatchTarget(
                path=r.path,
                entry_frame=int(self._entry_spin(i).value()) if self._entry_spin(i) is not None else 0,
            )
            for i, r in enumerate(self._rows)
        )
        cfg = bt.BatchConfig(
            src_path=src_for_preview,
            targets=targets,
            out_dir=out_dir_for_preview,
            gap=int(self.gap_combo.currentData() or 24),
            gap_variation=int(self.var_spin.value()),
            output_mode=str(self.output_mode_combo.currentData() or "transition_only"),
            output_ext=str(self.format_combo.currentData() or ".fbx"),
            name_template=self.pattern_edit.text().strip() or "{src}_to_{dst}",
            overwrite=bool(self.overwrite_chk.isChecked()),
        )
        used: set[str] = set()
        for row, target in enumerate(cfg.targets):
            try:
                out_p = bt.resolve_output_path(cfg, target, used)
                name = os.path.basename(out_p)
                tip = out_p if self.out_dir_edit.text().strip() else name
            except Exception:  # noqa: BLE001
                src_stem = os.path.splitext(os.path.basename(src_for_preview))[0]
                dst_stem = os.path.splitext(os.path.basename(target.path))[0]
                name = f"{src_stem}_to_{dst_stem}{cfg.output_ext}"
                tip = name
            it = self.target_table.item(row, 2)
            if it is not None:
                it.setText(name)
                it.setToolTip(tip)

    # ---------------------------------------------------------------- 行ステータス表示
    def set_row_status(
        self,
        row: int,
        state: str,
        *,
        tooltip: str = "",
        mm: float | None = None,
        deg: float | None = None,
    ) -> None:
        if not (0 <= row < len(self._rows)):
            return
        info = self._rows[row]
        info.status = state
        info.tooltip = tooltip
        info.mm = mm
        info.deg = deg
        self._apply_row_badge(row, info)

    def _apply_row_badge(self, row: int, info: _TargetRowData) -> None:
        t = i18n.t
        st = info.status
        if st == "done" and info.mm is not None and info.deg is not None:
            txt = t("batch.st_done_metric", mm=info.mm, deg=info.deg)
        elif st == "done":
            txt = t("batch.st_done")
        elif st == "converting":
            txt = t("batch.st_converting")
        elif st == "generating":
            txt = t("batch.st_generating")
        elif st == "error":
            txt = t("batch.st_error")
        elif st == "cancelled":
            txt = t("batch.st_cancelled")
        else:
            txt = t("batch.st_waiting")
        badge = self.target_table.cellWidget(row, 3)
        if not isinstance(badge, _StatusCellBadge):
            badge = _StatusCellBadge()
            self.target_table.setCellWidget(row, 3, badge)
        badge.set_state(txt, st, info.tooltip)

    def _update_controls(self) -> None:
        running = self._running
        for w in (
            self.src_browse_btn,
            self.src_bin_combo,
            self.src_exit_spin,
            self.add_files_btn,
            self.add_bin_btn,
            self.gap_combo,
            self.align_combo,
            self.output_mode_combo,
            self.var_spin,
            self.targets_spin,
            self.travel_spin,
            self.format_combo,
            self.pattern_edit,
            self.overwrite_chk,
            self.out_dir_edit,
            self.out_browse_btn,
            self.add_to_bin_chk,
            self.auto_retarget_chk,
        ):
            w.setEnabled(not running)

        for r in range(len(self._rows)):
            sp = self._entry_spin(r)
            if sp is not None:
                sp.setEnabled(not running)

        has_sel = bool(self.target_table.selectedIndexes())
        self.remove_btn.setEnabled((not running) and has_sel)
        self.clear_btn.setEnabled((not running) and bool(self._rows))
        self.start_btn.setEnabled((not running) and bool(self._src_path) and bool(self._rows))
        self.cancel_btn.setEnabled(running and (not self._cancelled))
        out_dir = self.out_dir_edit.text().strip()
        self.open_folder_btn.setEnabled(bool(out_dir) and (os.path.isdir(out_dir) or os.path.isdir(os.path.dirname(out_dir))))

    # ---------------------------------------------------------------- MbClient シグナル管理
    def _connect_mb(self) -> None:
        if self._win is None or not hasattr(self._win, "mb_client"):
            return
        mb = self._win.mb_client()
        if self._mb_bound is mb:
            return
        self._disconnect_mb()
        mb.ready.connect(self._on_mb_ready)
        mb.skeletonReady.connect(self._on_mb_skeleton)
        mb.status.connect(self._on_mb_status)
        mb.failed.connect(self._on_mb_failed)
        mb.generated.connect(self._on_mb_generated)
        mb.generateFailed.connect(self._on_mb_generate_failed)
        mb.stateChanged.connect(self._on_mb_state_changed)
        self._mb_bound = mb

    def _disconnect_mb(self) -> None:
        mb = self._mb_bound
        self._mb_bound = None
        if mb is None:
            return
        for sig, slot in (
            (mb.ready, self._on_mb_ready),
            (mb.skeletonReady, self._on_mb_skeleton),
            (mb.status, self._on_mb_status),
            (mb.failed, self._on_mb_failed),
            (mb.generated, self._on_mb_generated),
            (mb.generateFailed, self._on_mb_generate_failed),
            (mb.stateChanged, self._on_mb_state_changed),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    # ---------------------------------------------------------------- 非同期バッチ実行
    def _mb_root(self) -> str | None:
        if self._win is not None and hasattr(self._win, "mb_root"):
            try:
                return self._win.mb_root()
            except Exception:  # noqa: BLE001
                return None
        return None

    def _show_warn(self, message: str) -> None:
        self.status_lbl.setText(message)
        if not getattr(self._win, "quiet", False):
            QMessageBox.warning(self, i18n.t("batch.title"), message)

    def start_batch(self) -> bool:
        if self._running:
            return False
        if not self._src_path or self._src_clip is None:
            self._show_warn(i18n.t("batch.err_no_src"))
            return False
        if not self._rows:
            self._show_warn(i18n.t("batch.err_no_targets"))
            return False
        if not self.out_dir_edit.text().strip():
            self._show_warn(i18n.t("batch.err_no_outdir"))
            return False

        cfg = self.build_config()
        try:
            bt.validate_config(cfg, mb_root=self._mb_root())
        except Exception as exc:  # noqa: BLE001
            self._show_warn(str(exc))
            return False

        self._save_settings()

        # 実行状態を初期化
        self._run_token += 1
        self._running = True
        self._cancelled = False
        self._waiting_engine = False
        self._active_cfg = cfg
        self._active_row = None
        self._active_prep = None
        self._inflight_req_id = None
        self._active_used_paths = set()
        self._queue_indices = list(range(len(self._rows)))
        self._done_count = 0
        self._ok_count = 0
        self._err_count = 0
        self._total_count = len(self._rows)
        self._succeeded_paths = []

        self.progress_bar.setProperty("done", False)
        self.progress_bar.style().unpolish(self.progress_bar)
        self.progress_bar.style().polish(self.progress_bar)
        self.progress_bar.setRange(0, max(1, self._total_count))
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat(f"0 / {self._total_count} (%p%)")

        for r in range(len(self._rows)):
            self.set_row_status(r, "waiting")
        self._update_controls()

        # 基準骨格がディスクキャッシュにあれば読み込む
        if self._win.soma_ref is None:
            try:
                if mbpaths.soma_ref_valid(None):
                    self._win.soma_ref = SomaRef.load(mbpaths.soma_ref_path())
            except Exception:  # noqa: BLE001
                self._win.soma_ref = None

        self._connect_mb()

        # 開始モーション (A) が非 SOMA FBX なら先に自動リターゲット
        self._active_src_clip = self._src_clip
        if cfg.auto_retarget and bt.needs_soma_retarget(self._src_clip, self._win.soma_ref):
            nk = _norm_key(self._src_path)
            cached_soma = self._retarget_cache.get(nk)
            if cached_soma and os.path.isfile(cached_soma):
                try:
                    self._apply_retargeted_source(cached_soma)
                except Exception as exc:  # noqa: BLE001
                    self._finish_src_retarget_error(str(exc))
                    return False
            else:
                self.status_lbl.setText(
                    i18n.t("batch.status_retargeting_src", name=os.path.basename(self._src_path))
                )
                self._launch_retarget(
                    self._run_token,
                    self._src_path,
                    self._on_retarget_src_ok,
                    self._on_retarget_src_err,
                )
                return True

        return self._continue_after_src_ready()

    def _continue_after_src_ready(self) -> bool:
        if not self._running or self._cancelled:
            return False
        # 基準骨格が未取得なら先にエンジンを起動して取得する
        if self._win.soma_ref is None:
            if not self._ensure_engine_started():
                return False
            return True

        tok = self._run_token
        QTimer.singleShot(0, lambda t=tok: self._process_next(t))
        return True

    def _launch_retarget(self, token: int, src_path: str, on_ok, on_err) -> None:
        self._stop_retarget_thread()
        th = _SingleRetargetThread(token, src_path, self._mb_root(), retarget_fn=self._retarget_fn, parent=self)
        th.converted.connect(on_ok)
        th.failed.connect(on_err)
        th.finished.connect(lambda t=th: self._cleanup_retarget_thread(t))
        self._retarget_thread = th
        th.start()

    def _stop_retarget_thread(self) -> None:
        th = self._retarget_thread
        self._retarget_thread = None
        if th is None:
            return
        th.requestInterruption()
        if th.isRunning():
            self._retiring_threads.append(th)

    def _cleanup_retarget_thread(self, th: _SingleRetargetThread) -> None:
        if self._retarget_thread is th:
            self._retarget_thread = None
        if th in self._retiring_threads:
            self._retiring_threads.remove(th)

    @staticmethod
    def _remap_frame(frame: int, old_n: int, new_n: int) -> int:
        if old_n <= 1 or new_n <= 1:
            return 0
        if old_n == new_n:
            return max(0, min(new_n - 1, int(frame)))
        ratio = max(0.0, min(1.0, float(frame) / float(old_n - 1)))
        return int(round(ratio * (new_n - 1)))

    def _apply_retargeted_source(self, soma_path: str) -> None:
        conv_clip = self._load_clip(soma_path)
        self._active_src_clip = conv_clip
        if self._active_cfg is not None and self._src_clip is not None:
            old_exit = self._active_cfg.src_exit_frame
            if old_exit is not None:
                new_exit = self._remap_frame(old_exit, self._src_clip.n_frames, conv_clip.n_frames)
                self._active_cfg = dataclasses.replace(self._active_cfg, src_exit_frame=new_exit)

    def _finish_src_retarget_error(self, err: str) -> None:
        for r in range(len(self._rows)):
            self.set_row_status(r, "error", tooltip=err)
        self._err_count = self._total_count
        self._done_count = self._total_count
        self.progress_bar.setValue(self._done_count)
        self.progress_bar.setFormat(f"{self._done_count} / {self._total_count} (%p%)")
        self._finish_batch(cancelled=False)
        self._show_warn(err)

    def _on_retarget_src_ok(self, token: int, orig_path: str, soma_path: str) -> None:
        if token != self._run_token or not self._running or self._cancelled:
            return
        self._retarget_cache[_norm_key(orig_path)] = soma_path
        try:
            self._apply_retargeted_source(soma_path)
        except Exception as exc:  # noqa: BLE001
            self._finish_src_retarget_error(str(exc))
            return
        self._continue_after_src_ready()

    def _on_retarget_src_err(self, token: int, _orig_path: str, err: str) -> None:
        if token != self._run_token or not self._running or self._cancelled:
            return
        self._finish_src_retarget_error(err)

    def _ensure_engine_started(self) -> bool:
        """エンジンが停止中なら起動し、ready + soma_ref 到着を待つ。"""
        self._waiting_engine = True
        self.status_lbl.setText(i18n.t("batch.status_starting_engine"))
        if self._win.engine_running():
            if self._win.soma_ref is None:
                self.status_lbl.setText(i18n.t("batch.status_waiting_ref"))
                self._win.mb_client().request_skeleton()
                return True
            self._waiting_engine = False
            return True

        started = self._win.start_engine()
        if not started:
            # キャンセルまたは即時 NOT_FOUND
            if self._running:
                self._mark_remaining_cancelled()
                self._finish_batch(cancelled=True)
            return False
        return True

    def _process_next(self, token: int | None = None) -> None:
        if token is not None and token != self._run_token:
            return
        if not self._running or self._waiting_engine or self._inflight_req_id is not None:
            return
        if self._cancelled:
            self._mark_remaining_cancelled()
            self._finish_batch(cancelled=True)
            return
        if not self._queue_indices:
            self._finish_batch(cancelled=False)
            return

        row = self._queue_indices.pop(0)
        self._active_row = row
        self._active_prep = None
        cfg = self._active_cfg
        assert cfg is not None
        target = cfg.targets[row]
        fname = os.path.basename(target.path)
        self.set_row_status(row, "generating")
        self.status_lbl.setText(
            i18n.t("batch.status_running", cur=self._done_count + 1, total=self._total_count, name=fname)
        )
        self.target_table.scrollToItem(self.target_table.item(row, 0))

        try:
            out_path = bt.resolve_output_path(cfg, target, self._active_used_paths)
            # テーブル表示も実際に確定したファイル名へ合わせる
            it_out = self.target_table.item(row, 2)
            if it_out is not None:
                it_out.setText(os.path.basename(out_path))
                it_out.setToolTip(out_path)
            dst_raw = self._load_clip(target.path)
        except Exception as exc:  # noqa: BLE001
            self._record_row_error(row, str(exc))
            tok = self._run_token
            QTimer.singleShot(0, lambda t=tok: self._process_next(t))
            return

        # ターゲットが非 SOMA FBX かつ自動変換有効なら非同期で SOMA 変換してから進める
        if cfg.auto_retarget and bt.needs_soma_retarget(dst_raw, self._win.soma_ref):
            nk = _norm_key(target.path)
            cached_soma = self._retarget_cache.get(nk)
            if cached_soma and os.path.isfile(cached_soma):
                try:
                    dst_conv = self._load_clip(cached_soma)
                    eff_target = dataclasses.replace(
                        target,
                        entry_frame=self._remap_frame(target.entry_frame, dst_raw.n_frames, dst_conv.n_frames),
                    )
                except Exception as exc:  # noqa: BLE001
                    self._record_row_error(row, str(exc))
                    tok = self._run_token
                    QTimer.singleShot(0, lambda t=tok: self._process_next(t))
                    return
                self._prepare_and_dispatch_row(row, eff_target, dst_conv, out_path)
                return

            self.set_row_status(row, "converting")
            self.status_lbl.setText(
                i18n.t("batch.status_retargeting", cur=self._done_count + 1, total=self._total_count, name=fname)
            )
            self._pending_retarget_ctx = (row, target, dst_raw.n_frames, out_path)
            self._launch_retarget(
                self._run_token,
                target.path,
                self._on_retarget_target_ok,
                self._on_retarget_target_err,
            )
            return

        self._prepare_and_dispatch_row(row, target, dst_raw, out_path)

    def _on_retarget_target_ok(self, token: int, orig_path: str, soma_path: str) -> None:
        if token != self._run_token or not self._running or self._cancelled:
            return
        ctx = getattr(self, "_pending_retarget_ctx", None)
        self._pending_retarget_ctx = None
        if ctx is None:
            return
        row, target, raw_n, out_path = ctx
        self._retarget_cache[_norm_key(orig_path)] = soma_path
        try:
            dst_conv = self._load_clip(soma_path)
            eff_target = dataclasses.replace(
                target,
                entry_frame=self._remap_frame(target.entry_frame, raw_n, dst_conv.n_frames),
            )
        except Exception as exc:  # noqa: BLE001
            self._record_row_error(row, str(exc))
            tok = self._run_token
            QTimer.singleShot(0, lambda t=tok: self._process_next(t))
            return
        self.set_row_status(row, "generating")
        self.status_lbl.setText(
            i18n.t("batch.status_running", cur=self._done_count + 1, total=self._total_count,
                   name=os.path.basename(target.path))
        )
        self._prepare_and_dispatch_row(row, eff_target, dst_conv, out_path)

    def _on_retarget_target_err(self, token: int, _orig_path: str, err: str) -> None:
        if token != self._run_token or not self._running or self._cancelled:
            return
        ctx = getattr(self, "_pending_retarget_ctx", None)
        self._pending_retarget_ctx = None
        if ctx is None:
            return
        row = ctx[0]
        self._record_row_error(row, err)
        tok = self._run_token
        QTimer.singleShot(0, lambda t=tok: self._process_next(t))

    def _prepare_and_dispatch_row(self, row: int, target: bt.BatchTarget, dst_clip: MotionClip, out_path: str) -> None:
        cfg = self._active_cfg
        src_clip = self._active_src_clip or self._src_clip
        if cfg is None or src_clip is None:
            return
        try:
            prep = bt.prepare_transition(
                src_clip,
                dst_clip,
                cfg,
                target,
                self._win.soma_ref,
                out_path=out_path,
            )
        except Exception as exc:  # noqa: BLE001
            self._record_row_error(row, str(exc))
            tok = self._run_token
            QTimer.singleShot(0, lambda t=tok: self._process_next(t))
            return

        self._active_prep = prep

        # GenStore キャッシュヒットなら即座に確定・保存
        cached = self._win.gens.find(prep.request) if hasattr(self._win, "gens") else None
        if cached is not None:
            tok = self._run_token
            QTimer.singleShot(0, lambda t=tok, r=row, p=prep, res=cached: self._finalize_row(r, p, res, token=t))
            return

        # キャッシュミス -> エンジンが必要
        if not self._win.engine_running():
            if not self._ensure_engine_started():
                return
            return

        self._submit_active_request()

    def _submit_active_request(self) -> None:
        if not self._running or self._cancelled or self._active_prep is None:
            return
        mb = self._win.mb_client()
        self._inflight_req_id = mb.generate(self._active_prep.request)

    def _finalize_row(self, row: int, prep, gen_result, *, token: int | None = None) -> None:
        if token is not None and token != self._run_token:
            return
        if not self._running:
            return
        if self._cancelled:
            self.set_row_status(row, "cancelled")
            self._mark_remaining_cancelled()
            self._finish_batch(cancelled=True)
            return
        cfg = self._active_cfg
        assert cfg is not None
        try:
            _clip, mm, deg = bt.finalize_transition(
                prep,
                gen_result,
                cfg,
                self._win.soma_ref,
                save=True,
                mb_root=self._mb_root(),
            )
        except Exception as exc:  # noqa: BLE001
            self._record_row_error(row, str(exc))
            tok = self._run_token
            QTimer.singleShot(0, lambda t=tok: self._process_next(t))
            return

        self._ok_count += 1
        self._done_count += 1
        self._succeeded_paths.append(prep.out_path)
        self.set_row_status(row, "done", tooltip=prep.out_path, mm=mm, deg=deg)
        self._advance_progress()
        self._active_row = None
        self._active_prep = None
        tok = self._run_token
        QTimer.singleShot(0, lambda t=tok: self._process_next(t))

    def _record_row_error(self, row: int, message: str) -> None:
        self._err_count += 1
        self._done_count += 1
        self.set_row_status(row, "error", tooltip=message)
        self._advance_progress()
        self._active_row = None
        self._active_prep = None

    def _advance_progress(self) -> None:
        self.progress_bar.setValue(self._done_count)
        self.progress_bar.setFormat(f"{self._done_count} / {self._total_count} (%p%)")

    def _mark_remaining_cancelled(self) -> None:
        if self._active_row is not None and 0 <= self._active_row < len(self._rows):
            if self._rows[self._active_row].status in ("waiting", "generating"):
                self.set_row_status(self._active_row, "cancelled")
        for r in self._queue_indices:
            if 0 <= r < len(self._rows) and self._rows[r].status == "waiting":
                self.set_row_status(r, "cancelled")
        self._queue_indices.clear()

    def _finish_batch(self, *, cancelled: bool, engine_error: str | None = None) -> None:
        self._run_token += 1
        self._disconnect_mb()
        self._running = False
        self._waiting_engine = False
        self._inflight_req_id = None
        self._active_row = None
        self._active_prep = None

        if engine_error:
            self.status_lbl.setText(i18n.t("batch.status_engine_failed", msg=engine_error))
        elif cancelled:
            self.status_lbl.setText(i18n.t("batch.status_cancelled", ok=self._ok_count, err=self._err_count))
        else:
            self.status_lbl.setText(i18n.t("batch.status_done", ok=self._ok_count, err=self._err_count))
            if self._err_count == 0 and self._ok_count > 0:
                self.progress_bar.setProperty("done", True)
                self.progress_bar.style().unpolish(self.progress_bar)
                self.progress_bar.style().polish(self.progress_bar)

        # 生成したクリップを MainWindow のメディアビンへ自動追加
        if self._succeeded_paths and self.add_to_bin_chk.isChecked() and self._win is not None:
            self._import_succeeded_to_bin(self._succeeded_paths)

        self._update_controls()

    def _import_succeeded_to_bin(self, paths: list[str]) -> None:
        # 上書き再生成したファイルが古いキャッシュに残らないよう local_clips / media から外す
        for p in paths:
            self._local_clips.pop(_norm_key(p), None)
        if hasattr(self._win, "media"):
            for p in paths:
                nk = _norm_key(p)
                for k in [k for k in self._win.media if _norm_key(k) == nk]:
                    self._win.media.pop(k, None)
        if hasattr(self._win, "import_to_bin"):
            self._win.import_to_bin(list(paths))
        self._populate_src_bin_combo()

    # ---------------------------------------------------------------- MbClient スロット
    def _on_mb_status(self, stage: str, frac: float) -> None:
        if not self._running or not self._waiting_engine:
            return
        pct = f" {frac * 100:.0f}%" if frac >= 0 else ""
        self.status_lbl.setText(i18n.t("batch.status_engine_stage", stage=stage, pct=pct))

    def _on_mb_ready(self, info: dict) -> None:
        if not self._running or not self._waiting_engine:
            return
        if self._cancelled:
            self._mark_remaining_cancelled()
            self._finish_batch(cancelled=True)
            return
        mb = self._mb_bound
        if mb is not None and getattr(mb, "_want_skeleton", False):
            # ワーカーが新しい基準骨格を取得予定なので、古いキャッシュは読まず skeletonReady を待つ
            self.status_lbl.setText(i18n.t("batch.status_waiting_ref"))
            return
        if self._win.soma_ref is None:
            try:
                if mbpaths.soma_ref_valid(info or None):
                    self._win.soma_ref = SomaRef.load(mbpaths.soma_ref_path())
            except Exception:  # noqa: BLE001
                self._win.soma_ref = None
        if self._win.soma_ref is None:
            self.status_lbl.setText(i18n.t("batch.status_waiting_ref"))
            if mb is not None and hasattr(mb, "request_skeleton"):
                mb.request_skeleton()
            return
        self._resume_after_engine_ready()

    def _on_mb_skeleton(self, ref: SomaRef) -> None:
        if self._win is not None:
            self._win.soma_ref = ref
        if not self._running or not self._waiting_engine:
            return
        if self._cancelled:
            self._mark_remaining_cancelled()
            self._finish_batch(cancelled=True)
            return
        if self._win.engine_running():
            self._resume_after_engine_ready()

    def _resume_after_engine_ready(self) -> None:
        self._waiting_engine = False
        if self._active_prep is not None:
            self._submit_active_request()
        else:
            tok = self._run_token
            QTimer.singleShot(0, lambda t=tok: self._process_next(t))

    def _on_mb_failed(self, code: str, msg: str) -> None:
        if not self._running:
            return
        if self._waiting_engine or self._inflight_req_id is not None:
            err = f"{code}: {msg}" if msg else code
            if self._active_row is not None:
                self._record_row_error(self._active_row, err)
            self._mark_remaining_cancelled()
            self._finish_batch(cancelled=False, engine_error=err)

    def _on_mb_state_changed(self, state: str) -> None:
        if not self._running:
            return
        if state == "stopped" and (self._waiting_engine or self._inflight_req_id is not None):
            err = i18n.t("batch.err_engine_stopped")
            if self._active_row is not None:
                self._record_row_error(self._active_row, err)
            self._mark_remaining_cancelled()
            self._finish_batch(cancelled=False, engine_error=err)

    def _on_mb_generated(self, req_id: int, gen_result) -> None:
        if not self._running or req_id != self._inflight_req_id:
            return
        self._inflight_req_id = None
        if hasattr(self._win, "gens"):
            self._win.gens.put(gen_result)
        row = self._active_row
        prep = self._active_prep
        if row is None or prep is None:
            return
        self._finalize_row(row, prep, gen_result)

    def _on_mb_generate_failed(self, req_id: int, code: str, msg: str) -> None:
        if not self._running or req_id != self._inflight_req_id:
            return
        self._inflight_req_id = None
        row = self._active_row
        if row is not None:
            self._record_row_error(row, f"{code}: {msg}" if msg else code)
        tok = self._run_token
        QTimer.singleShot(0, lambda t=tok: self._process_next(t))

    # ---------------------------------------------------------------- 中止 / クローズ
    def cancel_batch(self) -> None:
        if not self._running or self._cancelled:
            return
        self._run_token += 1
        self._cancelled = True
        self._stop_retarget_thread()
        self._pending_retarget_ctx = None
        self.status_lbl.setText(i18n.t("batch.status_cancelling"))
        self.cancel_btn.setEnabled(False)
        # エンジン待機中または推論中のアイテムは即座に安全なキャンセルへ遷移
        self._inflight_req_id = None
        self._waiting_engine = False
        self._mark_remaining_cancelled()
        self._finish_batch(cancelled=True)

    def force_cancel_and_disconnect(self) -> None:
        self._run_token += 1
        self._stop_retarget_thread()
        self._pending_retarget_ctx = None
        if self._running:
            self._cancelled = True
            self._inflight_req_id = None
            self._waiting_engine = False
            self._running = False
            self._mark_remaining_cancelled()
        self._disconnect_mb()

    def _confirm_close_if_running(self) -> bool:
        if not self._running:
            return True
        if not getattr(self._win, "quiet", False):
            ans = QMessageBox.question(
                self,
                i18n.t("batch.confirm_close_title"),
                i18n.t("batch.confirm_close_msg"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return False
        self.force_cancel_and_disconnect()
        return True

    def reject(self) -> None:
        if not self._confirm_close_if_running():
            return
        self._disconnect_mb()
        self._save_settings()
        super().reject()

    def closeEvent(self, ev) -> None:
        if not self._confirm_close_if_running():
            ev.ignore()
            return
        self._disconnect_mb()
        self._save_settings()
        super().closeEvent(ev)

    def done(self, r: int) -> None:
        self.force_cancel_and_disconnect()
        self._save_settings()
        super().done(r)
