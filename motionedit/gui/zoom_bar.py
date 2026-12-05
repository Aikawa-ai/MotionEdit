"""タイムライン下部の一体型ズーム＆スクロールバー (FilmCraft / Premiere Pro 風)。"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from .sequence_timeline import COLORS, M, PPF_MAX, PPF_MIN, SequenceTimeline

_BG_COLOR = QColor("#14161b")
_TOP_BORDER = QColor("#252933")
_TROUGH_BG = QColor("#1c1f27")
_TROUGH_BORDER = QColor("#2a303d")
_OUTSIDE_SCRIM = QColor(10, 12, 16, 168)
_THUMB_BG = QColor(96, 165, 250, 28)
_THUMB_HOVER = QColor(96, 165, 250, 52)
_THUMB_ACTIVE = QColor(96, 165, 250, 76)
_THUMB_BORDER = QColor("#60a5fa")
_THUMB_BORDER_HI = QColor("#93c5fd")
_HANDLE_BG = QColor("#cbd5e1")
_HANDLE_HI = QColor("#f8fafc")
_HANDLE_ACTIVE = QColor("#60a5fa")
_PLAYHEAD_COLOR = QColor("#ef4444")

_PAD_X = 8.0
_MIN_THUMB_W = 28.0
_HANDLE_R = 4.6
_HANDLE_HIT = 7.5


class TimelineZoomBar(QWidget):
    """シーケンスタイムラインの全体ミニマップ・表示窓スクロール・左右ハンドルズームを統合したバー。"""

    viewRangeChanged = Signal(float, float)   # (ppf, scroll)
    fitRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(18)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.NoFocus)

        self._ppf: float = 4.0
        self._scroll: float = 0.0
        self._offset: int = 0
        self._tl_width: int = 600
        self._n_frames: int = 0
        self._frame: int = 0
        self._clips: list[tuple[float, float, QColor]] = []
        self._junctions: list[tuple[float, float, str]] = []

        self._hover: str | None = None        # "left" | "right" | "body" | None
        self._drag: str | None = None         # "left" | "right" | "pan" | None
        self._press_x: float = 0.0
        self._press_lo: float = 0.0
        self._press_hi: float = 0.0
        self._press_ppf: float = 4.0
        self._press_scroll: float = 0.0

    # ---------------------------------------------------------------- 同期
    def sync_from_timeline(self, tl: SequenceTimeline) -> None:
        spec, lay = tl.shown()
        self._ppf = float(tl.ppf)
        self._scroll = float(tl.scroll)
        self._offset = int(tl.offset)
        self._tl_width = max(40, int(tl.width()))
        self._n_frames = int(lay.n_frames)
        self._frame = int(tl.frame)

        clips: list[tuple[float, float, QColor]] = []
        for k, pos in enumerate(lay.pos):
            d0 = float(pos - self._offset)
            d1 = d0 + float(lay.length[k])
            col = QColor(tl.colors[k] if k < len(tl.colors) else COLORS[k % len(COLORS)])
            clips.append((d0, d1, col))
        self._clips = clips

        junctions: list[tuple[float, float, str]] = []
        for k, g in enumerate(lay.junctions):
            if g.kind == "blend":
                junctions.append((float(g.x0 - self._offset), float(g.x1 - self._offset + 1), "blend"))
            elif g.kind == "gap":
                st = tl.gap_states.get(k, ("needed", ""))[0]
                junctions.append((float(g.x0 - self._offset), float(g.x1 - self._offset + 1), f"gap:{st}"))
        self._junctions = junctions
        self.update()

    # ---------------------------------------------------------------- 座標
    def _bounds(self) -> tuple[float, float, float, float]:
        """(d_min, d_max, total_span, vis_px)"""
        d_min = float(-self._offset)
        d_max = float(max(1, self._n_frames) - self._offset)
        total = max(1.0, d_max - d_min)
        vis_px = max(1.0, float(self._tl_width - 2 * M))
        return d_min, d_max, total, vis_px

    def _track_w(self) -> float:
        return max(1.0, float(self.width()) - 2.0 * _PAD_X)

    def _d_to_x(self, d: float) -> float:
        d_min, _d_max, total, _vis_px = self._bounds()
        return _PAD_X + (d - d_min) / total * self._track_w()

    def _x_to_d(self, x: float) -> float:
        d_min, _d_max, total, _vis_px = self._bounds()
        return d_min + (x - _PAD_X) / self._track_w() * total

    def _thumb_span(self) -> tuple[float, float]:
        """現在の表示窓に対応するサムの [x0, x1] (トラック内クランプ＋最小幅保証)。"""
        d_min, d_max, total, vis_px = self._bounds()
        vis_frames = vis_px / max(PPF_MIN, self._ppf)
        lo = max(d_min, min(d_max, self._scroll))
        hi = max(d_min, min(d_max, self._scroll + vis_frames))
        tx0 = _PAD_X + (lo - d_min) / total * self._track_w()
        tx1 = _PAD_X + (hi - d_min) / total * self._track_w()
        min_x = _PAD_X
        max_x = _PAD_X + self._track_w()
        if tx1 - tx0 < _MIN_THUMB_W:
            c = (tx0 + tx1) * 0.5
            tx0 = c - _MIN_THUMB_W * 0.5
            tx1 = c + _MIN_THUMB_W * 0.5
        if tx0 < min_x:
            tx1 = min(max_x, tx1 + (min_x - tx0))
            tx0 = min_x
        if tx1 > max_x:
            tx0 = max(min_x, tx0 - (tx1 - max_x))
            tx1 = max_x
        return tx0, tx1

    def _hit(self, x: float) -> str | None:
        if self._n_frames <= 0:
            return None
        tx0, tx1 = self._thumb_span()
        lc = tx0 + _HANDLE_R + 0.5
        rc = tx1 - _HANDLE_R - 0.5
        dl = abs(x - lc)
        dr = abs(x - rc)
        if dl <= _HANDLE_HIT and dl <= dr:
            return "left"
        if dr <= _HANDLE_HIT:
            return "right"
        if tx0 <= x <= tx1:
            return "body"
        return None

    # ---------------------------------------------------------------- 描画
    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        p.fillRect(self.rect(), _BG_COLOR)
        p.setPen(QPen(_TOP_BORDER, 1))
        p.drawLine(QPointF(0, 0.5), QPointF(w, 0.5))

        tw = self._track_w()
        trough = QRectF(_PAD_X, 3.0, tw, h - 6.0)
        tpath = QPainterPath()
        tpath.addRoundedRect(trough, 6.0, 6.0)

        p.save()
        p.setClipPath(tpath)
        p.fillRect(trough, _TROUGH_BG)

        # ミニマップ (クリップ配置 & ブレンド/すき間)
        tx0, tx1 = self._thumb_span() if self._n_frames > 0 else (_PAD_X, _PAD_X + tw)
        if self._n_frames > 0:
            for d0, d1, col in self._clips:
                x0 = self._d_to_x(d0)
                x1 = self._d_to_x(d1)
                c = QColor(col)
                c.setAlpha(150)
                p.setPen(Qt.NoPen)
                p.setBrush(c)
                p.drawRoundedRect(QRectF(x0, 5.0, max(1.5, x1 - x0), h - 10.0), 1.5, 1.5)
            for d0, d1, kind in self._junctions:
                x0 = self._d_to_x(d0)
                x1 = self._d_to_x(d1)
                jrect = QRectF(x0, 5.0, max(1.5, x1 - x0), h - 10.0)
                if kind == "blend":
                    p.fillRect(jrect, QColor(251, 191, 36, 155))
                elif kind == "gap:generated":
                    p.fillRect(jrect, QColor(20, 184, 166, 150))
                elif kind in ("gap:failed", "gap:unsupported"):
                    p.fillRect(jrect, QColor("#451d24"))
                    p.fillRect(jrect, QBrush(QColor(248, 113, 113, 95), Qt.BDiagPattern))
                else:
                    p.fillRect(jrect, QColor("#2c3240"))
                    p.fillRect(jrect, QBrush(QColor(148, 163, 184, 90), Qt.BDiagPattern))
            # 表示範囲 (サム) の外側を暗くマスクして現在の表示窓をくっきり浮かび上がらせる
            if tx0 > _PAD_X:
                p.fillRect(QRectF(_PAD_X, 3.0, tx0 - _PAD_X, h - 6.0), _OUTSIDE_SCRIM)
            if tx1 < _PAD_X + tw:
                p.fillRect(QRectF(tx1, 3.0, (_PAD_X + tw) - tx1, h - 6.0), _OUTSIDE_SCRIM)
            # 再生位置の微小インジケータ
            px = self._d_to_x(float(self._frame))
            if _PAD_X <= px <= _PAD_X + tw:
                p.setPen(QPen(_PLAYHEAD_COLOR, 1.5))
                p.drawLine(QPointF(px, 3.0), QPointF(px, h - 3.0))
        p.restore()

        p.setPen(QPen(_TROUGH_BORDER, 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(trough, 6.0, 6.0)

        if self._n_frames <= 0:
            p.end()
            return

        # 表示窓サム (明確なブルー輪郭)
        thumb = QRectF(tx0, 2.5, max(_MIN_THUMB_W, tx1 - tx0), h - 5.0)
        is_active = self._drag is not None
        is_hover = self._hover is not None
        fill = _THUMB_ACTIVE if is_active else (_THUMB_HOVER if is_hover else _THUMB_BG)
        border = _THUMB_BORDER_HI if (is_active or is_hover) else _THUMB_BORDER
        p.setPen(QPen(border, 1.5 if (is_active or is_hover) else 1.3))
        p.setBrush(fill)
        p.drawRoundedRect(thumb, 6.5, 6.5)

        # 左右の丸ハンドル (収縮/拡大)
        cy = h * 0.5
        for side, cx in (("left", thumb.left() + _HANDLE_R + 0.5), ("right", thumb.right() - _HANDLE_R - 0.5)):
            if self._drag == side:
                hcol = _HANDLE_ACTIVE
            elif self._hover == side:
                hcol = _HANDLE_HI
            else:
                hcol = _HANDLE_BG
            p.setPen(QPen(_BG_COLOR, 1.0))
            p.setBrush(hcol)
            p.drawEllipse(QPointF(cx, cy), _HANDLE_R, _HANDLE_R)

        p.end()

    # ---------------------------------------------------------------- 操作
    def _update_cursor(self, hit: str | None) -> None:
        if hit in ("left", "right"):
            self.setCursor(Qt.SizeHorCursor)
        elif hit == "body":
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.PointingHandCursor if self._n_frames > 0 else Qt.ArrowCursor)

    def mousePressEvent(self, ev) -> None:
        if ev.button() != Qt.LeftButton or self._n_frames <= 0:
            return
        x = ev.position().x()
        hit = self._hit(x)
        d_min, d_max, _total, vis_px = self._bounds()
        vis_frames = vis_px / max(PPF_MIN, self._ppf)
        self._press_x = x
        self._press_ppf = self._ppf
        self._press_scroll = self._scroll
        self._press_lo = self._scroll
        self._press_hi = self._scroll + vis_frames

        if hit in ("left", "right"):
            self._drag = hit
            self.setCursor(Qt.SizeHorCursor)
            self.update()
            return
        if hit == "body":
            self._drag = "pan"
            self.setCursor(Qt.ClosedHandCursor)
            self.update()
            return
        # 空き領域クリック: クリック位置へ表示窓を中央ジャンプし、そのままドラッグ可能に
        click_d = self._x_to_d(x)
        lo_bound = d_min - 2.0
        hi_bound = max(lo_bound, (d_max - 1.0) - vis_frames + 2.0)
        new_scroll = max(lo_bound, min(hi_bound, click_d - vis_frames * 0.5))
        self._scroll = new_scroll
        self._press_scroll = new_scroll
        self._press_lo = new_scroll
        self._press_hi = new_scroll + vis_frames
        self._drag = "pan"
        self.setCursor(Qt.ClosedHandCursor)
        self.viewRangeChanged.emit(self._ppf, new_scroll)
        self.update()

    def mouseMoveEvent(self, ev) -> None:
        x = ev.position().x()
        if self._drag is None:
            hit = self._hit(x)
            self._update_cursor(hit)
            if hit != self._hover:
                self._hover = hit
                self.update()
            return
        if not (ev.buttons() & Qt.LeftButton):
            self._drag = None
            self.unsetCursor()
            self.update()
            return

        d_min, d_max, total, vis_px = self._bounds()
        delta_d = (x - self._press_x) / self._track_w() * total

        if self._drag == "pan":
            vis_frames = vis_px / max(PPF_MIN, self._press_ppf)
            lo_bound = d_min - 2.0
            hi_bound = max(lo_bound, (d_max - 1.0) - vis_frames + 2.0)
            new_scroll = max(lo_bound, min(hi_bound, self._press_scroll + delta_d))
            self._scroll = new_scroll
            self.viewRangeChanged.emit(self._press_ppf, new_scroll)
            self.update()
            return

        min_vis = vis_px / PPF_MAX
        max_vis = vis_px / PPF_MIN
        if self._drag == "left":
            anchor_hi = self._press_hi
            new_lo = max(d_min - 2.0, min(anchor_hi - min_vis, self._press_lo + delta_d))
            new_vis = max(min_vis, min(max_vis, anchor_hi - new_lo))
            new_ppf = max(PPF_MIN, min(PPF_MAX, vis_px / new_vis))
            new_scroll = anchor_hi - vis_px / new_ppf
            self._ppf, self._scroll = new_ppf, new_scroll
            self.viewRangeChanged.emit(new_ppf, new_scroll)
            self.update()
            return

        if self._drag == "right":
            anchor_lo = self._press_lo
            new_hi = max(anchor_lo + min_vis, min(d_max + 2.0, self._press_hi + delta_d))
            new_vis = max(min_vis, min(max_vis, new_hi - anchor_lo))
            new_ppf = max(PPF_MIN, min(PPF_MAX, vis_px / new_vis))
            self._ppf, self._scroll = new_ppf, anchor_lo
            self.viewRangeChanged.emit(new_ppf, anchor_lo)
            self.update()

    def mouseReleaseEvent(self, ev) -> None:
        if ev.button() == Qt.LeftButton and self._drag is not None:
            self._drag = None
            hit = self._hit(ev.position().x())
            self._hover = hit
            self._update_cursor(hit)
            self.update()

    def mouseDoubleClickEvent(self, ev) -> None:
        if ev.button() == Qt.LeftButton:
            self.fitRequested.emit()

    def leaveEvent(self, ev) -> None:
        if self._drag is None and self._hover is not None:
            self._hover = None
            self.unsetCursor()
            self.update()
        super().leaveEvent(ev)
