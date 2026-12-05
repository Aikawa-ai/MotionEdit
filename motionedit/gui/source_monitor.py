"""FilmCraft / Premiere Pro 風の独立ソースモニター（ソースウィンドウ）。

メディアビンで選んだ素材の 3D プレビュー、In/Out 範囲指定、タイムラインへの挿入・
ドラッグ&ドロップを、プログラムモニター（結果）およびシーケンスタイムラインと並べて行える。
"""
from __future__ import annotations

import os

from PySide6.QtCore import QElapsedTimer, QMimeData, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from ..core.motion import MotionClip
from .media_bin import MIME_MEDIA_PATH
from .timeline import TimelineWidget
from .viewport import SkeletonView


class _ElidedTitle(QLabel):
    """横幅に応じてファイル名を省略描画し、モニター幅を押し広げないラベル。"""

    def __init__(self, parent=None):
        super().__init__("", parent)
        self._full = ""
        self.setObjectName("sourceTitle")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def minimumSizeHint(self) -> QSize:
        return QSize(40, 18)

    def setText(self, text: str) -> None:
        self._full = text or ""
        self.setToolTip(self._full)
        self._refresh()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._refresh()

    def _refresh(self) -> None:
        avail = max(32, self.width() - 4)
        super().setText(self.fontMetrics().elidedText(self._full, Qt.ElideMiddle, avail))


class _DragHeader(QFrame):
    """ドラッグでソース素材をタイムラインへ直接ドロップできるヘッダーバー。"""

    def __init__(self, get_path, parent=None):
        super().__init__(parent)
        self._get_path = get_path
        self._press_pos: QPoint | None = None
        self.setObjectName("sourceHeader")
        self.setFixedHeight(28)
        self.setCursor(Qt.OpenHandCursor)

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.LeftButton and self._get_path():
            self._press_pos = ev.position().toPoint()
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev) -> None:
        if self._press_pos is not None and (ev.buttons() & Qt.LeftButton):
            if (ev.position().toPoint() - self._press_pos).manhattanLength() >= QApplication.startDragDistance():
                path = self._get_path()
                self._press_pos = None
                if path:
                    mime = QMimeData()
                    mime.setData(MIME_MEDIA_PATH, str(path).encode("utf-8"))
                    mime.setText(str(path))
                    drag = QDrag(self)
                    drag.setMimeData(mime)
                    drag.exec(Qt.CopyAction)
                    return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev) -> None:
        self._press_pos = None
        super().mouseReleaseEvent(ev)


class SourceMonitor(QFrame):
    """独立したソース 3D プレビュー & In/Out 範囲指定モニター。"""

    rangeChanged = Signal(str, int, int)    # path, in_frame, out_frame
    markersChanged = Signal(str, object)    # path, dict[int, str]
    insertRequested = Signal(str)           # path
    resetRequested = Signal(str)            # path
    closeRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("sourceMonitor")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.path: str | None = None
        self.clip: MotionClip | None = None
        self.in_frame: int = 0
        self.out_frame: int = 0

        # ---- ヘッダー ----
        self.header = _DragHeader(lambda: self.path, self)
        hlay = QHBoxLayout(self.header)
        hlay.setContentsMargins(8, 2, 6, 2)
        hlay.setSpacing(6)

        badge = QLabel("ソース")
        badge.setObjectName("sourceBadge")
        self._badge_label = badge
        self.title_label = _ElidedTitle()
        self.range_badge = QLabel("")
        self.range_badge.setObjectName("sourceRangeBadge")
        self.range_badge.setVisible(False)
        self.close_btn = QPushButton("×")
        self.close_btn.setObjectName("sourceCloseBtn")
        self.close_btn.setFixedSize(22, 22)
        self.close_btn.setCursor(Qt.ArrowCursor)
        self.close_btn.setToolTip("ソースモニターを閉じる (Esc)")

        hlay.addWidget(badge)
        hlay.addWidget(self.title_label, 1)
        hlay.addWidget(self.range_badge)
        hlay.addWidget(self.close_btn)

        # ---- 専用 3D ビューポート ----
        self.view = SkeletonView()
        self.view.setMinimumSize(220, 180)

        # ---- 専用ソースタイムライン (In/Out ハンドル付き) ----
        self.timeline = TimelineWidget()
        self.timeline.setMinimumHeight(74)
        self.timeline.setMaximumHeight(86)

        # ---- コンパクト操作バー ----
        bar = QFrame()
        bar.setObjectName("sourceBar")
        blay = QVBoxLayout(bar)
        blay.setContentsMargins(6, 4, 6, 5)
        blay.setSpacing(4)

        # 上段: 再生・コマ送り・フレーム表示・In/Out・リセット
        row_a = QHBoxLayout()
        row_a.setContentsMargins(0, 0, 0, 0)
        row_a.setSpacing(3)

        self.prev_btn = QPushButton("|◀")
        self.prev_btn.setObjectName("barBtn")
        self.prev_btn.setFixedWidth(28)
        self.prev_btn.setToolTip("1 フレーム戻る")

        self.play_btn = QPushButton("▶")
        self.play_btn.setObjectName("playBtn")
        self.play_btn.setFixedWidth(30)
        self.play_btn.setToolTip("ソースを再生 / 一時停止")

        self.next_btn = QPushButton("▶|")
        self.next_btn.setObjectName("barBtn")
        self.next_btn.setFixedWidth(28)
        self.next_btn.setToolTip("1 フレーム進む")

        self.frame_label = QLabel("0 / 0")
        self.frame_label.setObjectName("frameTotalLabel")

        self.in_btn = QPushButton("[ In")
        self.in_btn.setObjectName("barBtn")
        self.in_btn.setToolTip("現在フレームを In 点に設定 (I)")

        self.out_btn = QPushButton("Out ]")
        self.out_btn.setObjectName("barBtn")
        self.out_btn.setToolTip("現在フレームを Out 点に設定 (O)")

        self.reset_btn = QPushButton("↺")
        self.reset_btn.setObjectName("barBtn")
        self.reset_btn.setFixedWidth(26)
        self.reset_btn.setToolTip("In / Out 範囲をリセット")

        self.marker_btn = QPushButton("◆")
        self.marker_btn.setObjectName("barBtn")
        self.marker_btn.setFixedWidth(26)
        self.marker_btn.setToolTip("ソースマーカーを追加 / 削除 (M)")

        row_a.addWidget(self.prev_btn)
        row_a.addWidget(self.play_btn)
        row_a.addWidget(self.next_btn)
        row_a.addSpacing(4)
        row_a.addWidget(self.frame_label)
        row_a.addStretch(1)
        row_a.addWidget(self.in_btn)
        row_a.addWidget(self.out_btn)
        row_a.addWidget(self.reset_btn)
        row_a.addWidget(self.marker_btn)

        # 下段: ドラッグ案内 + プライマリ挿入ボタン
        row_b = QHBoxLayout()
        row_b.setContentsMargins(0, 0, 0, 0)
        row_b.setSpacing(6)

        self.drag_hint = QLabel("ヘッダーをドラッグで配置")
        self.drag_hint.setObjectName("hintLabel")
        self.drag_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

        self.insert_btn = QPushButton("タイムラインへ挿入")
        self.insert_btn.setObjectName("primaryButton")
        self.insert_btn.setToolTip("設定した In–Out 範囲をシーケンスタイムラインへ挿入 (,)")

        row_b.addWidget(self.drag_hint, 1)
        row_b.addWidget(self.insert_btn)

        blay.addLayout(row_a)
        blay.addLayout(row_b)

        # ---- 全体レイアウト ----
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.header)
        root.addWidget(self.view, 1)
        root.addWidget(self.timeline)
        root.addWidget(bar)

        # ---- 独立再生タイマー ----
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self._clock = QElapsedTimer()
        self._play_origin = 0

        # ---- シグナル ----
        self.close_btn.clicked.connect(self._on_close_clicked)
        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.play_btn.clicked.connect(self.toggle_play)
        self.next_btn.clicked.connect(lambda: self.step(1))
        self.in_btn.clicked.connect(self.mark_in)
        self.out_btn.clicked.connect(self.mark_out)
        self.reset_btn.clicked.connect(self._on_reset_clicked)
        self.marker_btn.clicked.connect(self.toggle_marker)
        self.insert_btn.clicked.connect(self._on_insert_clicked)
        self.timeline.frameChanged.connect(self.set_frame)
        self.timeline.rangeChanged.connect(self._on_timeline_range)

        self._update_controls()

    @property
    def frame(self) -> int:
        return self.timeline.frame

    # ---------------------------------------------------------------- 公開 API
    def set_soma_mesh(self, mesh) -> None:
        self.view.set_soma_mesh(mesh)

    def set_display_mode(self, mode: str) -> None:
        self.view.set_display_mode(mode)

    def set_media(self, path: str, clip: MotionClip, start: int = 0, end: int | None = None,
                  markers: dict[int, str] | None = None) -> None:
        self.stop()
        self.path = os.path.abspath(path)
        self.clip = clip
        n = max(1, clip.n_frames)
        s = max(0, min(int(start), n - 1))
        e = max(s, min(int(end if end is not None else n - 1), n - 1))
        self.in_frame, self.out_frame = s, e
        self.title_label.setText(os.path.basename(self.path))
        self.view.set_clip(clip, keep_camera=False)
        self.timeline.set_content(n, [(0, n - 1, os.path.basename(self.path))], [], (s, e))
        self.set_markers(markers or {})
        self.set_frame(s)
        self._update_range_badge()
        self._update_controls()

    def set_markers(self, markers: dict[int, str]) -> None:
        if hasattr(self.timeline, "set_markers"):
            self.timeline.set_markers(dict(markers))

    def toggle_marker(self, frame: int | None = None, label: str = "") -> bool:
        if self.clip is None or not self.path or not hasattr(self.timeline, "toggle_marker"):
            return False
        added = bool(self.timeline.toggle_marker(frame, label))
        self.markersChanged.emit(self.path, dict(getattr(self.timeline, "markers", {})))
        return added

    def set_range(self, start: int, end: int) -> None:
        if self.clip is None or not self.path:
            return
        n = max(1, self.clip.n_frames)
        s = max(0, min(int(start), n - 1))
        e = max(s, min(int(end), n - 1))
        self.in_frame, self.out_frame = s, e
        cur = self.timeline.frame
        self.timeline.set_content(n, [(0, n - 1, os.path.basename(self.path))], [], (s, e))
        self.timeline.set_frame(cur)
        self._update_range_badge()

    def clear(self) -> None:
        self.stop()
        self.path = None
        self.clip = None
        self.in_frame = 0
        self.out_frame = 0
        self.title_label.setText("素材未選択")
        self.range_badge.setVisible(False)
        self.view.set_clip(None)
        self.timeline.set_content(0, [], [], None)
        self.set_markers({})
        self.frame_label.setText("0 / 0")
        self._update_controls()

    def set_frame(self, f: int, from_tick: bool = False) -> None:
        if self.clip is None:
            self.frame_label.setText("0 / 0")
            return
        n = max(1, self.clip.n_frames)
        f = max(0, min(int(f), n - 1))
        self.view.set_frame(f)
        self.timeline.set_frame(f)
        self.frame_label.setText(f"{f} / {n - 1}")
        if not from_tick and self._timer.isActive():
            self._play_origin = f
            self._clock.restart()

    def step(self, d: int) -> None:
        self.stop()
        self.set_frame(self.timeline.frame + d)

    def mark_in(self) -> None:
        if self.clip is None or not self.path:
            return
        f = max(0, min(self.timeline.frame, self.clip.n_frames - 1))
        s = f
        e = max(s, self.out_frame)
        self.set_range(s, e)
        self.rangeChanged.emit(self.path, s, e)

    def mark_out(self) -> None:
        if self.clip is None or not self.path:
            return
        f = max(0, min(self.timeline.frame, self.clip.n_frames - 1))
        e = f
        s = min(self.in_frame, e)
        self.set_range(s, e)
        self.rangeChanged.emit(self.path, s, e)

    def toggle_play(self) -> None:
        if self._timer.isActive():
            self.stop()
            return
        if self.clip is None:
            return
        f = self.timeline.frame
        if f < self.in_frame or f >= self.out_frame:
            self.set_frame(self.in_frame)
        self._play_origin = self.timeline.frame
        self._clock.start()
        self._timer.start(max(1, int(1000 / max(1.0, self.clip.fps) / 2)))
        self.play_btn.setText("❚❚")

    def stop(self) -> None:
        self._timer.stop()
        self.play_btn.setText("▶")

    def hideEvent(self, ev) -> None:
        self.stop()
        super().hideEvent(ev)

    # ---------------------------------------------------------------- 内部
    def _tick(self) -> None:
        if self.clip is None:
            self.stop()
            return
        df = int(self._clock.elapsed() / 1000.0 * self.clip.fps)
        lo, hi = self.in_frame, max(self.in_frame, self.out_frame)
        span = max(1, hi - lo + 1)
        f = lo + ((self._play_origin - lo + df) % span)
        if f != self.timeline.frame:
            self.set_frame(f, from_tick=True)

    def _on_timeline_range(self, s: int, e: int) -> None:
        if self.clip is None or not self.path:
            return
        n = max(1, self.clip.n_frames)
        s = max(0, min(int(s), n - 1))
        e = max(s, min(int(e), n - 1))
        self.in_frame, self.out_frame = s, e
        self._update_range_badge()
        self.rangeChanged.emit(self.path, s, e)

    def _on_reset_clicked(self) -> None:
        if self.clip is None or not self.path:
            return
        self.set_range(0, self.clip.n_frames - 1)
        self.resetRequested.emit(self.path)

    def _on_insert_clicked(self) -> None:
        if self.path:
            self.insertRequested.emit(self.path)

    def _on_close_clicked(self) -> None:
        self.stop()
        self.closeRequested.emit()

    def _update_range_badge(self) -> None:
        if self.clip is None:
            self.range_badge.setVisible(False)
            return
        length = self.out_frame - self.in_frame + 1
        self.range_badge.setText(f"I/O {self.in_frame}–{self.out_frame} ({length}f)")
        self.range_badge.setVisible(True)

    def _update_controls(self) -> None:
        on = self.clip is not None
        for w in (self.prev_btn, self.play_btn, self.next_btn, self.in_btn, self.out_btn,
                  self.reset_btn, self.marker_btn, self.insert_btn):
            w.setEnabled(on)

    def retranslate_ui(self) -> None:
        from .i18n import t
        self._badge_label.setText(t("mon.source_badge"))
        if not self.path:
            self.title_label.setText(t("mon.no_media"))
        self.drag_hint.setText(t("mon.drag_hint"))
        self.insert_btn.setText(t("mon.insert"))
