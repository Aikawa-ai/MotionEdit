"""タイムライン(自前描画)。目盛り、クリップの帯、重なりの網かけ、再生位置、範囲ハンドル。"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget

_COLORS = [
    QColor("#3b6ea5"),  # Steel Blue
    QColor("#2f856b"),  # Emerald Teal
    QColor("#b87333"),  # Warm Amber
    QColor("#7c5295"),  # Muted Violet
    QColor("#2b7a8c"),  # Deep Cyan
    QColor("#a64b64"),  # Dusty Rose
]

_BG_COLOR = QColor("#181a1f")
_RULER_BG = QColor("#1e2128")
_RULER_BORDER = QColor("#2e333e")
_TRACK_BG = QColor("#1c1f26")
_GRID_LINE = QColor(255, 255, 255, 11)
_PLAYHEAD_COLOR = QColor("#ef4444")
_HANDLE_COLOR = QColor("#fbbf24")
_HANDLE_HOVER = QColor("#fde68a")
_ACCENT_BLUE = QColor("#60a5fa")
_MARKER_COLOR = QColor("#10b981")
_MARKER_BORDER = QColor("#a7f3d0")
_RULER_H = 22


class TimelineWidget(QWidget):
    frameChanged = Signal(int)
    rangeChanged = Signal(int, int)
    markersChanged = Signal(object)   # dict[int, str]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(80)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.n_frames = 0
        self.frame = 0
        self.segments: list[tuple[int, int, str]] = []   # (開始, 終了, ラベル)
        self.overlaps: list[tuple[int, int]] = []        # 重なり区間(両端を含む)
        self.handles: tuple[int, int] | None = None      # 素材表示のときの切り出し範囲
        self.marker: int | None = None                   # ループの閉じのフレーム
        self.markers: dict[int, str] = {}                # ソースマーカー (フレーム -> ラベル)
        self._drag = None
        self._hover_handle: str | None = None            # "start" | "end" | None

    # ---------------------------------------------------------------- 設定
    def set_content(self, n_frames: int, segments, overlaps, handles=None, marker: int | None = None) -> None:
        self.marker = marker
        self.n_frames = int(n_frames)
        self.segments = list(segments)
        self.overlaps = list(overlaps)
        self.handles = handles
        self.frame = max(0, min(self.frame, self.n_frames - 1)) if self.n_frames > 0 else 0
        self.update()

    def set_frame(self, f: int) -> None:
        self.frame = int(f)
        self.update()

    def set_markers(self, markers: dict[int, str]) -> None:
        self.markers = {int(k): str(v) for k, v in markers.items()}
        self.markersChanged.emit(dict(self.markers))
        self.update()

    def toggle_marker(self, frame: int | None = None, label: str = "") -> bool:
        """指定フレーム(省略時は現在フレーム)のソースマーカーを追加/削除する。追加したら True。"""
        f = self.frame if frame is None else int(frame)
        if self.n_frames > 0:
            f = max(0, min(self.n_frames - 1, f))
        if f in self.markers:
            del self.markers[f]
            added = False
        else:
            self.markers[f] = str(label)
            added = True
        self.markersChanged.emit(dict(self.markers))
        self.update()
        return added

    def goto_marker(self, direction: int) -> int | None:
        """現在フレームから前後(direction > 0 / < 0)のマーカーへ移動する。移動先がなければ None。"""
        if not self.markers or direction == 0:
            return None
        frames = sorted(self.markers)
        if direction > 0:
            cands = [f for f in frames if f > self.frame]
            target = cands[0] if cands else None
        else:
            cands = [f for f in frames if f < self.frame]
            target = cands[-1] if cands else None
        if target is None:
            return None
        if self.n_frames > 0:
            target = max(0, min(self.n_frames - 1, target))
        self.frame = target
        self.update()
        self.frameChanged.emit(target)
        return target

    # ---------------------------------------------------------------- 座標
    def _x(self, f: float) -> float:
        m = 12
        w = self.width() - 2 * m
        if self.n_frames <= 1:
            return m
        return m + w * f / (self.n_frames - 1)

    def _f(self, x: float) -> int:
        m = 12
        w = max(1, self.width() - 2 * m)
        if self.n_frames <= 1:
            return 0
        f = round((x - m) / w * (self.n_frames - 1))
        return max(0, min(self.n_frames - 1, f))

    # ---------------------------------------------------------------- 描画
    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        # 背景・ルーラー・トラックレーン
        p.fillRect(self.rect(), _BG_COLOR)
        p.fillRect(QRectF(0, 0, w, _RULER_H), _RULER_BG)
        band_top = _RULER_H + 6
        band_h = max(24, h - _RULER_H - 28)
        band_bot = band_top + band_h
        p.fillRect(QRectF(0, _RULER_H, w, max(0, band_bot - _RULER_H + 4)), _TRACK_BG)
        p.setPen(QPen(_RULER_BORDER, 1))
        p.drawLine(QPointF(0, _RULER_H - 0.5), QPointF(w, _RULER_H - 0.5))
        p.setPen(QPen(QColor("#252933"), 1))
        p.drawLine(QPointF(0, band_bot + 4.5), QPointF(w, band_bot + 4.5))

        if self.n_frames <= 0:
            p.end()
            return

        # 目盛り & 背景グリッド (上段に中央揃え数字、下段に目盛り・再生ヘッドキャップ)
        ruler_font = QFont(self.font())
        ruler_font.setPointSizeF(7.5)
        p.setFont(ruler_font)
        step = self._tick_step()
        f = 0
        while f < self.n_frames:
            x = self._x(f)
            big = f % (step * 5) == 0
            if big:
                p.setPen(QPen(_GRID_LINE, 1))
                p.drawLine(QPointF(x, _RULER_H), QPointF(x, band_bot + 4))
                p.setPen(QPen(QColor("#94a3b8"), 1))
                p.drawLine(QPointF(x, _RULER_H - 8), QPointF(x, _RULER_H - 1))
                p.setPen(QColor("#a8b2c4"))
                if x < 22:
                    p.drawText(QRectF(x + 2, 0.5, 44, 11), Qt.AlignLeft | Qt.AlignVCenter, str(f))
                else:
                    p.drawText(QRectF(x - 24, 0.5, 48, 11), Qt.AlignHCenter | Qt.AlignVCenter, str(f))
            else:
                p.setPen(QPen(QColor(115, 122, 136), 1))
                p.drawLine(QPointF(x, _RULER_H - 4), QPointF(x, _RULER_H - 1))
            f += step

        # クリップの帯
        title_font = QFont(self.font())
        title_font.setPointSizeF(9.0)
        title_font.setBold(True)
        badge_font = QFont(self.font())
        badge_font.setPointSizeF(7.6)
        badge_font.setBold(True)

        for k, (s, e, label) in enumerate(self.segments):
            x0, x1 = self._x(s), self._x(e)
            bw = max(2.0, x1 - x0)
            col = _COLORS[k % len(_COLORS)]
            rect = QRectF(x0, band_top, bw, band_h)
            cpath = QPainterPath()
            cpath.addRoundedRect(rect, 4.0, 4.0)

            p.save()
            p.setClipPath(cpath)
            grad = QLinearGradient(x0, rect.top(), x0, rect.bottom())
            grad.setColorAt(0.0, col.darker(106))
            grad.setColorAt(1.0, col.darker(142))
            p.fillRect(rect, grad)

            # 上端 3px アクセントストリップ
            p.fillRect(QRectF(x0, rect.top(), bw, 3.0), col.lighter(142))
            p.fillRect(QRectF(x0, rect.top() + 3.0, bw, 1.0), QColor(255, 255, 255, 24))
            p.restore()

            p.setPen(QPen(col.darker(175), 1.0))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(rect, 4.0, 4.0)

            tx0 = x0 + 7.0
            tx1 = x1 - 7.0
            if self.handles is not None and len(self.segments) == 1:
                hs, he = self.handles
                xs_h, xe_h = self._x(hs), self._x(he)
                if xe_h - xs_h >= 60.0:
                    tx0 = max(tx0, xs_h + 8.0)
                    tx1 = min(tx1, xe_h - 8.0)
            avail = int(tx1 - tx0)
            if avail > 12:
                p.setFont(title_font)
                p.setPen(QColor("#f8fafc"))
                p.drawText(
                    QRectF(tx0, band_top + 3, avail, band_h - 4),
                    Qt.AlignVCenter | Qt.AlignLeft,
                    p.fontMetrics().elidedText(label, Qt.ElideMiddle, avail),
                )

        # 重なり
        for s, e in self.overlaps:
            x0, x1 = self._x(s - 0.5), self._x(e + 0.5)
            orect = QRectF(x0, band_top, max(2.0, x1 - x0), band_h)
            ograd = QLinearGradient(x0, orect.top(), x0, orect.bottom())
            ograd.setColorAt(0.0, QColor(245, 178, 60, 68))
            ograd.setColorAt(1.0, QColor(245, 178, 60, 40))
            p.fillRect(orect, ograd)
            p.setPen(QPen(QColor(255, 214, 102, 200), 1.3))
            p.drawLine(QPointF(x0 + 1, orect.top() + 3), QPointF(x1 - 1, orect.bottom() - 3))
            p.drawLine(QPointF(x0 + 1, orect.bottom() - 3), QPointF(x1 - 1, orect.top() + 3))

        # ループの閉じのフレーム
        if self.marker is not None:
            x = self._x(self.marker)
            p.setPen(QPen(QColor("#38bdf8"), 1.5, Qt.DashLine))
            p.drawLine(QPointF(x, _RULER_H), QPointF(x, band_bot + 4))
            p.setFont(badge_font)
            txt = "閉じ (= 先頭)"
            tw = p.fontMetrics().horizontalAdvance(txt) + 10
            tx = max(4.0, min(w - tw - 4.0, x - tw / 2))
            trect = QRectF(tx, h - 18, tw, 15)
            p.setPen(QPen(QColor("#38bdf8"), 0.8))
            p.setBrush(QColor(15, 23, 42, 210))
            p.drawRoundedRect(trect, 3.5, 3.5)
            p.setPen(QColor("#7dd3fc"))
            p.drawText(trect, Qt.AlignCenter, txt)

        # 範囲ハンドル (In / Out)
        if self.handles is not None:
            s, e = self.handles
            xs, xe = self._x(s), self._x(e)
            x_min, x_max = self._x(0), self._x(self.n_frames - 1)
            # 範囲外の暗いシェーディング
            p.setPen(Qt.NoPen)
            dim = QColor(10, 12, 16, 160)
            if xs > x_min:
                r_left = QRectF(x_min, band_top, xs - x_min, band_h)
                p.fillRect(r_left, dim)
                p.fillRect(r_left, QBrush(QColor(148, 163, 184, 24), Qt.BDiagPattern))
            if x_max > xe:
                r_right = QRectF(xe, band_top, x_max - xe, band_h)
                p.fillRect(r_right, dim)
                p.fillRect(r_right, QBrush(QColor(148, 163, 184, 24), Qt.BDiagPattern))

            # 選択範囲の上下ハイライトライン
            if xe > xs:
                p.setPen(QPen(QColor(251, 191, 36, 175), 1.6))
                p.drawLine(QPointF(xs, band_top + 0.8), QPointF(xe, band_top + 0.8))
                p.drawLine(QPointF(xs, band_bot - 0.8), QPointF(xe, band_bot - 0.8))

            # In / Out ハンドル本体 & ラベルピル
            p.setFont(badge_font)
            fm = p.fontMetrics()
            pill_rects: list[tuple[QRectF, str, QColor]] = []
            from .i18n import t
            for kind, f_val, label in (("start", s, f"◀ {t('tl.in_tag')}"), ("end", e, f"{t('tl.out_tag')} ▶")):
                hx = self._x(f_val)
                active = self._drag == kind or self._hover_handle == kind
                hcol = _HANDLE_HOVER if active else _HANDLE_COLOR
                p.setPen(QPen(hcol, 2.6 if active else 2.2))
                p.drawLine(QPointF(hx, band_top - 3), QPointF(hx, band_bot + 3))
                # 上下の小さなブラケットつまみ
                p.setPen(Qt.NoPen)
                p.setBrush(hcol)
                if kind == "start":
                    p.drawRoundedRect(QRectF(hx - 1.5, band_top - 4, 7.0, 5.0), 1.5, 1.5)
                    p.drawRoundedRect(QRectF(hx - 1.5, band_bot - 1, 7.0, 5.0), 1.5, 1.5)
                else:
                    p.drawRoundedRect(QRectF(hx - 5.5, band_top - 4, 7.0, 5.0), 1.5, 1.5)
                    p.drawRoundedRect(QRectF(hx - 5.5, band_bot - 1, 7.0, 5.0), 1.5, 1.5)

                txt = f"{label} {f_val}"
                tw = fm.horizontalAdvance(txt) + 10
                tx = hx if kind == "start" else hx - tw
                tx = max(4.0, min(w - tw - 4.0, tx))
                pill_rects.append((QRectF(tx, h - 18, tw, 15), txt, hcol))

            # 左右ラベルピルが重なる場合は左右にずらす
            if len(pill_rects) == 2:
                r0, t0, c0 = pill_rects[0]
                r1, t1, c1 = pill_rects[1]
                if r0.right() + 4 > r1.left():
                    mid = (r0.left() + r1.right()) / 2
                    nx0 = max(4.0, mid - r0.width() - 2)
                    nx1 = min(w - r1.width() - 4.0, nx0 + r0.width() + 4)
                    r0 = QRectF(nx0, r0.top(), r0.width(), r0.height())
                    r1 = QRectF(nx1, r1.top(), r1.width(), r1.height())
                    pill_rects = [(r0, t0, c0), (r1, t1, c1)]

            for prect, txt, hcol in pill_rects:
                p.setPen(QPen(hcol, 0.9))
                p.setBrush(QColor(18, 21, 28, 225))
                p.drawRoundedRect(prect, 3.5, 3.5)
                p.setPen(hcol)
                p.drawText(prect, Qt.AlignCenter, txt)

        # ソースマーカー (ルーラー下段の小型エメラルドフラグ + 薄いガイド線; 数字と重ならない)
        if self.markers:
            p.setFont(badge_font)
            for mf, mlabel in sorted(self.markers.items()):
                if 0 <= mf < self.n_frames:
                    mx = self._x(mf)
                    p.setPen(QPen(QColor(45, 212, 191, 85), 1.0, Qt.DashLine))
                    p.drawLine(QPointF(mx, _RULER_H), QPointF(mx, band_bot + 4))
                    flag = QPolygonF([
                        QPointF(mx - 4.0, _RULER_H - 8.5),
                        QPointF(mx + 4.0, _RULER_H - 8.5),
                        QPointF(mx + 4.0, _RULER_H - 5.0),
                        QPointF(mx, _RULER_H - 1.0),
                        QPointF(mx - 4.0, _RULER_H - 5.0),
                    ])
                    p.setPen(QPen(_MARKER_BORDER, 0.8))
                    p.setBrush(_MARKER_COLOR)
                    p.drawPolygon(flag)
                    if mlabel:
                        fm_m = p.fontMetrics()
                        mw = fm_m.horizontalAdvance(mlabel) + 8
                        lx = min(w - mw - 4.0, mx + 5.0)
                        lrect = QRectF(lx, _RULER_H - 10, mw, 9.5)
                        p.setPen(Qt.NoPen)
                        p.setBrush(QColor(16, 185, 129, 200))
                        p.drawRoundedRect(lrect, 2.0, 2.0)
                        p.setPen(QColor("#062c22"))
                        p.drawText(lrect, Qt.AlignCenter, mlabel)

        # 再生ヘッド (ルーラー下段の五角形キャップ + 1.5px 縦線; 上段の数字を隠さない)
        x = self._x(self.frame)
        p.setPen(QPen(_PLAYHEAD_COLOR, 1.5))
        p.drawLine(QPointF(x, _RULER_H - 1), QPointF(x, band_bot + 4))
        cap = QPolygonF([
            QPointF(x - 5.5, _RULER_H - 10.5),
            QPointF(x + 5.5, _RULER_H - 10.5),
            QPointF(x + 5.5, _RULER_H - 5.0),
            QPointF(x, _RULER_H + 0.5),
            QPointF(x - 5.5, _RULER_H - 5.0),
        ])
        p.setPen(QPen(QColor("#7f1d1d"), 0.9))
        p.setBrush(_PLAYHEAD_COLOR)
        p.drawPolygon(cap)
        p.setPen(QPen(QColor("#fca5a5"), 0.9))
        p.drawLine(QPointF(x - 4.0, _RULER_H - 9.4), QPointF(x + 4.0, _RULER_H - 9.4))

        p.end()

    def _tick_step(self) -> int:
        px_per_frame = (self.width() - 24) / max(1, self.n_frames - 1)
        for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
            if s * px_per_frame >= 8:
                return s
        return 2000

    # ---------------------------------------------------------------- 操作
    def _handle_at(self, x: float) -> str | None:
        if self.handles is None:
            return None
        s, e = self.handles
        near_s = abs(x - self._x(s)) < 7
        near_e = abs(x - self._x(e)) < 7
        if near_s and near_e:
            return "both"
        if near_s:
            return "start"
        if near_e:
            return "end"
        return None

    def mousePressEvent(self, ev) -> None:
        if self.n_frames <= 0:
            return
        x = ev.position().x()
        if self.handles is not None:
            s, e = self.handles
            near_s = abs(x - self._x(s)) < 7
            near_e = abs(x - self._x(e)) < 7
            if near_s and near_e:
                # 2 つのハンドルが重なっているときは、動かした向きで決める(左なら開始、右なら終了)
                self._drag = "pending"
                self._press_x = x
                return
            if near_s:
                self._drag = "start"
                self.update()
                return
            if near_e:
                self._drag = "end"
                self.update()
                return
        self._drag = "frame"
        self._set_frame_from(x)

    def mouseMoveEvent(self, ev) -> None:
        x = ev.position().x()
        if not self._drag:
            h = self._handle_at(x)
            new_hover = "start" if h in ("start", "both") else ("end" if h == "end" else None)
            self.setCursor(Qt.SizeHorCursor if h is not None else Qt.ArrowCursor)
            if new_hover != self._hover_handle:
                self._hover_handle = new_hover
                self.update()
            return
        if self._drag == "pending":
            if abs(x - self._press_x) < 2:
                return
            self._drag = "start" if x < self._press_x else "end"
        f = self._f(x)
        if self._drag == "frame":
            self._set_frame_from(x)
        elif self.handles is not None:
            s, e = self.handles
            if self._drag == "start":
                s = min(f, e)
            else:
                e = max(f, s)
            if (s, e) != self.handles:
                self.handles = (s, e)
                self.rangeChanged.emit(s, e)
                self.frame = f
                self.frameChanged.emit(f)
                self.update()

    def mouseReleaseEvent(self, _ev) -> None:
        self._drag = None
        self.update()

    def leaveEvent(self, ev) -> None:
        if self._hover_handle is not None:
            self._hover_handle = None
            self.unsetCursor()
            self.update()
        super().leaveEvent(ev)

    def _set_frame_from(self, x: float) -> None:
        f = self._f(x)
        if f != self.frame:
            self.frame = f
            self.update()
            self.frameChanged.emit(f)
