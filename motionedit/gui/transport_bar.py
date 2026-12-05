"""タイムライン直上の NLE トランスポート & 編集ツールバー。

上段: タイムコード / フレーム位置 / シャトル・再生 / ループ / 3D 表示モード / 書き出し
下段: セグメント化編集ツール / 分割 / スナップ / Undo・Redo / モード表示 / ズーム
"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
)


def format_timecode(frame: int, fps: float = 30.0) -> str:
    """フレーム番号と fps から HH:MM:SS:FF 形式のタイムコード文字列を作る。"""
    f = max(0, int(frame))
    rate = max(1, int(round(fps))) if fps and fps > 0 else 30
    ff = f % rate
    total_sec = f // rate
    ss = total_sec % 60
    mm = (total_sec // 60) % 60
    hh = total_sec // 3600
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


class _ModeBadge(QLabel):
    """空文字のときは自動で隠れ、長文は省略描画してウィンドウ幅を絶対に押し広げないバッジ。"""

    def __init__(self, parent=None):
        super().__init__("", parent)
        self._full_text = ""
        self.setObjectName("modeBadge")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMaximumWidth(180)
        self.setFixedHeight(22)
        self.setVisible(False)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, 22)

    def sizeHint(self) -> QSize:
        if not self._full_text:
            return QSize(0, 22)
        w = self.fontMetrics().horizontalAdvance(self._full_text) + 18
        return QSize(min(180, max(48, w)), 22)

    def text(self) -> str:
        return self._full_text

    def setText(self, text: str) -> None:
        self._full_text = text or ""
        self.setToolTip(self._full_text)
        self.setVisible(bool(self._full_text))
        self._apply_elide()
        self.updateGeometry()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._apply_elide()

    def _apply_elide(self) -> None:
        if not self._full_text:
            super().setText("")
            return
        avail = max(24, (self.width() if self.width() > 24 else 164) - 16)
        super().setText(self.fontMetrics().elidedText(self._full_text, Qt.ElideRight, avail))


def _vdivider() -> QFrame:
    d = QFrame()
    d.setObjectName("transportDivider")
    d.setFrameShape(QFrame.VLine)
    d.setFixedWidth(1)
    d.setFixedHeight(18)
    return d


class TransportBar(QFrame):
    """NLE スタイルの 2 段構成トランスポート & 編集コントロールバー。"""

    def __init__(self, display_modes: tuple[str, ...], display_labels: dict[str, str], parent=None):
        super().__init__(parent)
        self.setObjectName("transportBar")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # ---- 左: タイムコード & フレーム位置 ----
        self.timecode_label = QLabel("00:00:00:00")
        self.timecode_label.setObjectName("timecodeLabel")
        self.timecode_label.setAlignment(Qt.AlignCenter)
        self.timecode_label.setMinimumWidth(116)
        self.timecode_label.setFixedWidth(118)
        self.timecode_label.setToolTip("タイムコード (時:分:秒:フレーム)")

        self.frame_spin = QSpinBox()
        self.frame_spin.setRange(0, 0)
        self.frame_spin.setFixedWidth(58)
        self.frame_spin.setToolTip("現在のフレーム番号")

        self.frame_total = QLabel("/ 0")
        self.frame_total.setObjectName("frameTotalLabel")

        self.time_label = QLabel("")
        self.time_label.setObjectName("fpsLabel")

        # ---- 中央上: シャトル / 再生 / 停止 / ループ ----
        transport_seg = QFrame()
        transport_seg.setObjectName("transportSegment")
        tlay = QHBoxLayout(transport_seg)
        tlay.setContentsMargins(3, 2, 3, 2)
        tlay.setSpacing(2)

        self.shuttle_rev_btn = QPushButton("◀◀")
        self.shuttle_rev_btn.setObjectName("transportBtn")
        self.shuttle_rev_btn.setFixedWidth(28)
        self.shuttle_rev_btn.setToolTip("逆再生 / 逆倍速 (J)")

        self.play_btn = QPushButton("▶")
        self.play_btn.setObjectName("playBtn")
        self.play_btn.setFixedWidth(34)
        self.play_btn.setToolTip("再生 / 一時停止 (Space)")

        self.stop_btn = QPushButton("■")
        self.stop_btn.setObjectName("transportBtn")
        self.stop_btn.setFixedWidth(26)
        self.stop_btn.setToolTip("停止 (K)")

        self.shuttle_fwd_btn = QPushButton("▶▶")
        self.shuttle_fwd_btn.setObjectName("transportBtn")
        self.shuttle_fwd_btn.setFixedWidth(28)
        self.shuttle_fwd_btn.setToolTip("再生 / 倍速 (L)")

        for b in (self.shuttle_rev_btn, self.play_btn, self.stop_btn, self.shuttle_fwd_btn):
            tlay.addWidget(b)

        self.loop_chk = QCheckBox("繰り返し再生")
        self.loop_chk.setChecked(True)
        self.loop_chk.setToolTip("再生が末尾に達したら先頭から繰り返し再生")

        # ---- 右上: 3D 表示モード & 書き出し ----
        self.display_combo = QComboBox()
        self.display_combo.setMinimumWidth(88)
        self.display_combo.setMaximumWidth(112)
        for dk in display_modes:
            self.display_combo.addItem(display_labels[dk], dk)
        self.display_combo.setToolTip("3D ビューの表示切替 (SOMA 骨格のクリップでキャラクター表示)")

        self.export_btn = QPushButton("書き出し…")
        self.export_btn.setObjectName("primaryButton")
        self.export_btn.setMinimumWidth(84)
        self.export_btn.setToolTip("編集結果を FBX として書き出す (Ctrl+E)")

        # ---- 下段左: セグメント化編集ツール ----
        tool_seg = QFrame()
        tool_seg.setObjectName("toolSegment")
        tool_lay = QHBoxLayout(tool_seg)
        tool_lay.setContentsMargins(3, 2, 3, 2)
        tool_lay.setSpacing(2)

        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_buttons: dict[str, QPushButton] = {}
        for tid, lab, tip in (
            ("select", "選択 V", "選択・トリム・並べ替え (V)。Shift+ドラッグですき間配置、背景ドラッグで複数選択"),
            ("razor", "レーザー C", "クリックした位置でクリップを分割 (C)"),
            ("slip", "スリップ Y", "長さを変えずに素材内の使用範囲をスライド (Y)"),
            ("roll", "ロール N", "隣り合うクリップの境界を同時に移動 (N)"),
            ("slide", "すき間配置 G", "クリップを左右に動かしてすき間やブレンドを調整 (G)"),
        ):
            tb = QPushButton(lab)
            tb.setObjectName("toolBtn")
            tb.setCheckable(True)
            tb.setToolTip(tip)
            tb.setProperty("tool_id", tid)
            if tid == "select":
                tb.setChecked(True)
            self.tool_group.addButton(tb)
            self.tool_buttons[tid] = tb
            tool_lay.addWidget(tb)

        self.split_btn = QPushButton("✂ 分割")
        self.split_btn.setObjectName("barBtn")
        self.split_btn.setToolTip("再生位置でクリップを分割 (Ctrl+K)")

        self.snap_btn = QPushButton("スナップ S")
        self.snap_btn.setObjectName("barBtn")
        self.snap_btn.setCheckable(True)
        self.snap_btn.setChecked(True)
        self.snap_btn.setToolTip("編集点・マーカーへのスナップ切替 (S)")

        self.undo_btn = QPushButton("⟲")
        self.undo_btn.setObjectName("barBtn")
        self.undo_btn.setFixedWidth(26)
        self.undo_btn.setToolTip("元に戻す (Ctrl+Z)")

        self.redo_btn = QPushButton("⟳")
        self.redo_btn.setObjectName("barBtn")
        self.redo_btn.setFixedWidth(26)
        self.redo_btn.setToolTip("やり直し (Ctrl+Y)")

        self.source_btn = QPushButton("ソース")
        self.source_btn.setObjectName("barBtn")
        self.source_btn.setCheckable(True)
        self.source_btn.setChecked(False)
        self.source_btn.setToolTip("ソースモニターの表示切替")

        self.audio_add_btn = QPushButton("♪ 音声")
        self.audio_add_btn.setObjectName("barBtn")
        self.audio_add_btn.setToolTip("タイムラインに音声トラック(WAV/MP3等)を追加")

        self.audio_mute_btn = QPushButton("🔊")
        self.audio_mute_btn.setObjectName("barBtn")
        self.audio_mute_btn.setCheckable(True)
        self.audio_mute_btn.setChecked(False)
        self.audio_mute_btn.setFixedWidth(28)
        self.audio_mute_btn.setToolTip("音声ミュート切替")

        self.mode_label = _ModeBadge()

        # ---- 下段右: ズーム ----
        self.zoom_out_btn = QPushButton("−")
        self.zoom_out_btn.setObjectName("barBtn")
        self.zoom_out_btn.setFixedWidth(26)
        self.zoom_out_btn.setToolTip("ズームアウト (-)")

        self.zoom_in_btn = QPushButton("＋")
        self.zoom_in_btn.setObjectName("barBtn")
        self.zoom_in_btn.setFixedWidth(26)
        self.zoom_in_btn.setToolTip("ズームイン (+)")

        self.fit_btn = QPushButton("全体")
        self.fit_btn.setObjectName("barBtn")
        self.fit_btn.setToolTip("タイムラインの全体を表示 (\\)")

        # ---- レイアウト組み立て ----
        row1 = QHBoxLayout()
        row1.setContentsMargins(8, 5, 8, 5)
        row1.setSpacing(5)
        row1.addWidget(self.timecode_label)
        row1.addWidget(self.frame_spin)
        row1.addWidget(self.frame_total)
        row1.addWidget(self.time_label)
        row1.addStretch(1)
        row1.addWidget(transport_seg)
        row1.addWidget(self.loop_chk)
        row1.addStretch(1)
        row1.addWidget(self.display_combo)
        row1.addWidget(self.export_btn)

        sep = QFrame()
        sep.setObjectName("transportRowSep")
        sep.setFrameShape(QFrame.HLine)

        row2 = QHBoxLayout()
        row2.setContentsMargins(8, 4, 8, 5)
        row2.setSpacing(4)
        row2.addWidget(tool_seg)
        row2.addWidget(_vdivider())
        row2.addWidget(self.split_btn)
        row2.addWidget(self.snap_btn)
        row2.addWidget(_vdivider())
        row2.addWidget(self.undo_btn)
        row2.addWidget(self.redo_btn)
        row2.addWidget(_vdivider())
        row2.addWidget(self.source_btn)
        row2.addWidget(self.audio_add_btn)
        row2.addWidget(self.audio_mute_btn)
        row2.addStretch(1)
        row2.addWidget(self.mode_label, 10)
        row2.addWidget(self.zoom_out_btn)
        row2.addWidget(self.zoom_in_btn)
        row2.addWidget(self.fit_btn)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addLayout(row1)
        root.addWidget(sep)
        root.addLayout(row2)

    def set_timecode(self, frame: int, fps: float | None = None) -> None:
        rate = fps if (fps is not None and fps > 0) else 30.0
        self.timecode_label.setText(format_timecode(frame, rate))
        if fps is not None and fps > 0:
            self.time_label.setText(f"{fps:g} fps")
        else:
            self.time_label.setText("")

    def set_snap(self, enabled: bool) -> None:
        self.snap_btn.blockSignals(True)
        self.snap_btn.setChecked(bool(enabled))
        self.snap_btn.blockSignals(False)

    def set_source_visible(self, visible: bool) -> None:
        self.source_btn.blockSignals(True)
        self.source_btn.setChecked(bool(visible))
        self.source_btn.blockSignals(False)

    def retranslate_ui(self) -> None:
        from .i18n import t
        self.loop_chk.setText(t("tb.loop"))
        self.export_btn.setText(t("tb.export"))
        for tid in ("select", "razor", "slip", "roll", "slide"):
            if tid in self.tool_buttons:
                self.tool_buttons[tid].setText(t(f"tb.tool.{tid}"))
        self.split_btn.setText(t("tb.split"))
        self.snap_btn.setText(t("tb.snap"))
        self.source_btn.setText(t("tb.source"))
        self.audio_add_btn.setText(t("tb.audio_add"))
        self.audio_add_btn.setToolTip(t("tb.audio_add_tip"))
        self.audio_mute_btn.setToolTip(t("tb.audio_mute_tip"))
        self.fit_btn.setText(t("tb.fit"))
        cur = self.display_combo.currentData()
        self.display_combo.blockSignals(True)
        for i in range(self.display_combo.count()):
            dk = self.display_combo.itemData(i)
            if dk:
                self.display_combo.setItemText(i, t(f"disp.{dk}"))
        if cur is not None:
            idx = self.display_combo.findData(cur)
            if idx >= 0:
                self.display_combo.setCurrentIndex(idx)
        self.display_combo.blockSignals(False)
