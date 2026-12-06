"""シーケンスのタイムライン(docs/design_timeline.md §6.2〜§6.5)。

部品は編集状態を自分では書き換えず、意図をシグナルで出す(MainWindow が core.sequence の関数で
新しい SeqSpec を作って set_content で戻す)。ドラッグ中だけ、仮の SeqSpec で描き直す。

座標: 表示フレーム d = 連結結果のフレーム c − offset(ループ化したときの N)。d は出力のフレーム番号。
x(d) = M + (d − scroll)·ppf。フレーム d は [x(d − 0.5), x(d + 0.5)) を占める。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget

from ..core import audio as aud
from ..core import sequence as sq
from ..core.motion import is_motion_path

M = 12
RULER_H = 22
LANE_H = 16
MIN_CLIP_H = 44
AUDIO_H = 34
PPF_MIN, PPF_MAX = 0.25, 48.0
DRAG_START_PX = 4
SNAP_PLAYHEAD_PX = 8.0   # 再生位置への吸着の許容
SNAP_VALUE_PX = 3.0      # 押した時点の値・0・既定・上限への吸着の許容(監査3 #13)

# プロ向け NLE クリップパレット (彩度を抑えつつ識別しやすい 6 色)
COLORS = [
    QColor("#3b6ea5"),  # Steel Blue
    QColor("#2f856b"),  # Emerald Teal
    QColor("#b87333"),  # Warm Amber
    QColor("#7c5295"),  # Muted Violet
    QColor("#2b7a8c"),  # Deep Cyan
    QColor("#a64b64"),  # Dusty Rose
]

# ダーク NLE 配色トークン
_BG_COLOR = QColor("#181a1f")
_RULER_BG = QColor("#1e2128")
_RULER_BORDER = QColor("#2e333e")
_LANE_BG = QColor("#191c22")
_TRACK_BG = QColor("#1c1f26")
_GRID_LINE = QColor(255, 255, 255, 11)
_PLAYHEAD_COLOR = QColor("#ef4444")
_MARKER_COLOR = QColor("#10b981")
_MARKER_BRIGHT = QColor("#34d399")
_ACCENT_BLUE = QColor("#60a5fa")


# ---------------------------------------------------------------- 座標とヒットテスト(Qt に依存しない)

@dataclass(frozen=True)
class ViewGeom:
    ppf: float
    scroll: float
    offset: int
    width: int
    height: int
    has_audio: bool = False

    def x(self, d: float) -> float:
        return M + (d - self.scroll) * self.ppf

    def d(self, x: float) -> int:
        return int(math.floor((x - M) / self.ppf + self.scroll + 0.5))

    @property
    def clip_top(self) -> float:
        return RULER_H + LANE_H

    @property
    def clip_bottom(self) -> float:
        if self.has_audio:
            return max(self.clip_top + MIN_CLIP_H, self.height - AUDIO_H - 6)
        return max(self.height - 4, self.clip_top + MIN_CLIP_H)

    @property
    def audio_top(self) -> float:
        return self.clip_bottom + 3.0

    @property
    def audio_bottom(self) -> float:
        return max(self.audio_top + 18.0, float(self.height) - 3.0)


@dataclass(frozen=True)
class Zone:
    kind: str     # 'ruler' | 'pill' | 'trim_in' | 'trim_out' | 'body' | 'gap' | 'none'
    index: int


def block_rect(lay: sq.Layout, v: ViewGeom, k: int) -> tuple[float, float]:
    d0 = lay.pos[k] - v.offset
    return v.x(d0 - 0.5), v.x(d0 + lay.length[k] - 1 + 0.5)


def pill_rect(lay: sq.Layout, v: ViewGeom, k: int) -> tuple[float, float]:
    g = lay.junctions[k]
    if g.kind in ("blend", "gap"):
        x0, x1 = v.x(g.x0 - v.offset - 0.5), v.x(g.x1 - v.offset + 0.5)
        if x1 - x0 < 14:
            c = (x0 + x1) / 2
            x0, x1 = c - 7, c + 7
        return x0, x1
    c = v.x(g.x0 - v.offset - 0.5)
    w = 8 if g.kind == "through" else 10
    return c - w / 2, c + w / 2


def hit_test(lay: sq.Layout, v: ViewGeom, x: float, y: float) -> Zone:
    if y < RULER_H:
        return Zone("ruler", -1)
    if y < RULER_H + LANE_H:
        best = None
        for k in range(len(lay.junctions)):
            x0, x1 = pill_rect(lay, v, k)
            if x0 - 4 <= x <= x1 + 4:
                dist = abs(x - (x0 + x1) / 2)
                if best is None or dist < best[0]:
                    best = (dist, k)
        return Zone("pill", best[1]) if best else Zone("none", -1)
    if y < v.clip_top or y > v.clip_bottom:
        return Zone("none", -1)
    rects = [block_rect(lay, v, k) for k in range(len(lay.pos))]
    tols = [6.0 if xr - xl >= 24 else (xr - xl) / 4 for xl, xr in rects]

    def tol_at(exclude: int) -> float:
        # x が別のブロックの中にあるときは、そのブロックの許容(幅の狭いブロックを隣の端が覆わない)
        ts = [tols[j] for j, (xl, xr) in enumerate(rects) if j != exclude and xl <= x <= xr]
        return min(ts) if ts else 6.0

    cands = []
    for k, (xl, xr) in enumerate(rects):
        t_in = tols[k]
        if xl <= x <= xl + t_in or (xl - tol_at(k) <= x < xl):
            cands.append((abs(x - xl), 0 if x >= xl else 1, "trim_in", k))
        if xr - t_in <= x <= xr or (xr < x <= xr + tol_at(k)):
            cands.append((abs(x - xr), 0 if x < xr else 1, "trim_out", k))
    if cands:
        cands.sort()
        return Zone(cands[0][2], cands[0][3])
    inside = [k for k, (xl, xr) in enumerate(rects) if xl <= x <= xr]
    if not inside:
        for k, g in enumerate(lay.junctions):
            if g.kind == "gap" and v.x(g.x0 - v.offset - 0.5) <= x <= v.x(g.x1 - v.offset + 0.5):
                return Zone("gap", k)
        return Zone("none", -1)
    if len(inside) == 1:
        return Zone("body", inside[0])
    a, b = inside[0], inside[-1]
    g = lay.junctions[a]
    mid = v.x((g.x0 + g.x1) / 2 - v.offset)
    return Zone("body", a if x < mid else b)


def snap_gap(g: float) -> int:
    """すき間の長さの吸着(§7.9): 8 未満 → 0、8〜18 未満 → 16、以降は最も近い値(上限 56)。"""
    return sq.snap_gap(g)


TOOLS = ("select", "razor", "slip", "roll", "slide")


GAP_STYLE = {    # 状態 → (塗り, 斜線か)
    "generated": (QColor("#0f766e"), False),
    "needed": (QColor("#475569"), True),
    "blocked": (QColor("#475569"), True),
    "generating": (QColor("#0284c7"), True),
    "unsupported": (QColor("#991b1b"), True),
    "failed": (QColor("#b91c1c"), True),
}


def tick_step(ppf: float) -> int:
    for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000):
        if s * ppf >= 8:
            return s
    return 10000


# ---------------------------------------------------------------- 部品

class SequenceTimeline(QWidget):
    frameChanged = Signal(int)
    selectionChanged = Signal(str, int)
    selectionSetChanged = Signal(object)       # 選択中のブロック番号のソート済み tuple[int, ...]
    toolChanged = Signal(str)
    splitRequested = Signal(int)               # 連結結果フレーム c での分割(レーザーツール)
    trimPreview = Signal(int, int, int, str)   # k, start, end, 動かしている端 "start"|"end"
    trimCommitted = Signal(int, int, int)
    rollCommitted = Signal(int, int)           # joint_index, delta
    lapPreview = Signal(int, int)
    lapCommitted = Signal(int, int)
    moveCommitted = Signal(int, int)
    moveManyCommitted = Signal(object, int)    # (tuple[int, ...], dst)
    mediaDropped = Signal(str, int)            # (path, insert_index)
    dragCancelled = Signal()
    sourceRequested = Signal(int)
    contextRequested = Signal(str, int, QPoint)
    gapRefused = Signal(str)          # すき間にできないつなぎ目を負に引こうとした(理由)
    viewChanged = Signal()
    markersChanged = Signal(object)   # dict[int, str] (表示フレーム → ラベル)
    audioDropped = Signal(str, int)           # (audio_path, offset_frame)
    audioMoved = Signal(int, int)             # (audio_uid, new_offset_frame)
    audioContextRequested = Signal(int, QPoint)
    audioSelected = Signal(int)               # audio_uid or -1

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(96)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setAcceptDrops(True)
        self.spec = sq.SeqSpec()
        self.lay = sq.layout(self.spec)
        self.labels: list[str] = []
        self.colors: list[QColor] = []
        self.offset = 0
        self.n_out = 0                       # 結果(出力)のフレーム数
        self.closing: int | None = None      # ループの閉じのフレーム(表示フレーム)
        self.loop_tail: tuple[int, int] | None = None
        self.frame = 0
        self.sel_kind, self.sel_index = "none", -1
        self.sel_indices: set[int] = set()
        self._sel_anchor: int | None = None
        self.tool = "select"
        self.ppf = 4.0
        self.scroll = 0.0
        self.snap_enabled = True
        # ドラッグ
        self._state = "idle"
        self._press = None                   # (zone, x0, spec0, lay0, scroll0)
        self._pv_spec: sq.SeqSpec | None = None
        self._pv_lay: sq.Layout | None = None
        self._pv_value = None
        self._reorder = None                 # (indices_tuple, dst, x)
        self._marquee = None                 # (x0, y0, x1, y1, additive, base_set)
        self._drop_dst: int | None = None    # メディアビンからのドロップ先インデックス
        self._razor_c: int | None = None     # レーザーツールのホバー中フレーム(連結結果 c)
        self._razor_ok: bool = False
        self._snap_x: float | None = None
        # すき間(第 2 段)
        self.gap_states: dict[int, tuple[str, str]] = {}   # つなぎ目 → (状態, 文字)
        self.gap_ok = None                   # callable(k) -> (bool, 理由)。None なら負に引けない
        self._gap_refused = False
        self._blink = False
        # タイムラインマーカー (表示フレーム d -> ラベル)
        self.markers: dict[int, str] = {}
        # クリップマーカー (正規化素材パス -> {素材フレーム: ラベル})
        self.clip_markers: dict[str, dict[int, str]] = {}
        # ホバー・ドラッグ HUD 用
        self._hover_zone = Zone("none", -1)
        self._drag_pos: QPointF | None = None
        # オーディオトラック (A1)
        self.audio_data: dict[str, aud.AudioData] = {}
        self.fps: float = 30.0
        self.sel_audio_uid: int | None = None
        self._audio_drag: tuple[int, float, int] | None = None   # (uid, x0, offset0)
        self._audio_drag_offset: int | None = None

    # ---------------------------------------------------------------- 設定
    def set_content(self, spec: sq.SeqSpec, lay: sq.Layout, labels: list[str], colors: list[QColor], *,
                    offset: int = 0, n_out: int | None = None, closing: int | None = None,
                    loop_tail: tuple[int, int] | None = None) -> None:
        self.spec, self.lay = spec, lay
        self.labels, self.colors = list(labels), list(colors)
        self.offset = int(offset)
        self.n_out = lay.n_frames if n_out is None else int(n_out)
        self.closing, self.loop_tail = closing, loop_tail
        if self._state == "idle":
            self._pv_spec = self._pv_lay = None
        self._clamp_scroll()
        self.update()

    def set_frame(self, d: int, follow: bool = False) -> None:
        self.frame = int(d)
        if follow and self.width() > 2 * M:
            x = self.geom().x(self.frame)
            if x > self.width() - M or x < M:
                self.scroll = self.frame - 0.1 * (self.width() - 2 * M) / self.ppf
                self._clamp_scroll()
                self.viewChanged.emit()
        self.update()

    def set_gap_states(self, states: dict[int, tuple[str, str]]) -> None:
        self.gap_states = dict(states)
        self.update()

    def toggle_marker(self, frame: int | None = None, label: str = "") -> bool:
        """指定フレーム(省略時は現在の再生位置)のマーカーを追加/削除する。追加したら True。"""
        f = self.frame if frame is None else int(frame)
        if f in self.markers:
            del self.markers[f]
            added = False
        else:
            self.markers[f] = str(label)
            added = True
        self.markersChanged.emit(dict(self.markers))
        self.update()
        return added

    def set_markers(self, markers: dict[int, str]) -> None:
        self.markers = {int(k): str(v) for k, v in markers.items()}
        self.markersChanged.emit(dict(self.markers))
        self.update()

    def set_clip_markers(self, markers_by_path: dict[str, dict[int, str]]) -> None:
        """素材ごとのソースマーカーをクリップマーカーとして反映する。"""
        norm: dict[str, dict[int, str]] = {}
        for path, mdict in (markers_by_path or {}).items():
            if not path or not mdict:
                continue
            key = os.path.normcase(os.path.abspath(path))
            norm[key] = {int(f): str(lbl) for f, lbl in mdict.items()}
        self.clip_markers = norm
        self.update()

    def set_audio_data(self, audio_map: dict[str, aud.AudioData], fps: float = 30.0) -> None:
        self.audio_data = {sq.norm_path(k): v for k, v in (audio_map or {}).items()}
        self.fps = max(1.0, float(fps))
        self.update()

    def set_selection(self, kind: str, index: int) -> None:
        self.sel_kind, self.sel_index = kind, index
        if kind == "seg" and 0 <= index < len(self.spec.segs):
            self.sel_indices = {index}
            self._sel_anchor = index
        else:
            self.sel_indices = set()
            if kind != "seg":
                self._sel_anchor = None
        self.update()

    def set_selected_indices(self, indices) -> None:
        n = len(self.spec.segs)
        idxs = sorted({int(i) for i in indices if 0 <= int(i) < n})
        self.sel_indices = set(idxs)
        if idxs:
            self.sel_kind, self.sel_index = "seg", idxs[0]
            if self._sel_anchor not in self.sel_indices:
                self._sel_anchor = idxs[0]
        else:
            self.sel_kind, self.sel_index = "none", -1
            self._sel_anchor = None
        self.update()

    def set_tool(self, tool: str) -> None:
        if tool not in TOOLS:
            raise ValueError(f"不明なツール: {tool}")
        if self.dragging:
            self.cancel_drag()
        if self.tool != tool:
            self.tool = tool
            self._razor_c = None
            self._razor_ok = False
            self.unsetCursor()
            self.toolChanged.emit(tool)
            self.update()

    def set_view(self, ppf: float, scroll: float) -> None:
        self.ppf = max(PPF_MIN, min(PPF_MAX, float(ppf)))
        self.scroll = float(scroll)
        self._clamp_scroll()
        self.viewChanged.emit()
        self.update()

    def fit(self) -> None:
        n = max(1, self.lay.n_frames - 1)
        self.set_view((self.width() - 2 * M) / n if self.width() > 2 * M else 4.0, -self.offset)
        self.scroll = -self.offset
        self.viewChanged.emit()
        self.update()

    def zoom(self, steps: float, anchor_x: float | None = None) -> None:
        if anchor_x is None:
            anchor_x = self.geom().x(self.frame)
        d_anchor = (anchor_x - M) / self.ppf + self.scroll
        self.ppf = max(PPF_MIN, min(PPF_MAX, self.ppf * (1.25 ** steps)))
        self.scroll = d_anchor - (anchor_x - M) / self.ppf
        self._clamp_scroll()
        self.viewChanged.emit()
        self.update()

    def scroll_range(self) -> tuple[float, float]:
        vis = max(1.0, (self.width() - 2 * M) / self.ppf)
        lo = -self.offset - 2
        hi = max(lo, (self.lay.n_frames - 1 - self.offset) - vis + 2)
        return lo, hi

    def _clamp_scroll(self) -> None:
        lo, hi = self.scroll_range()
        self.scroll = max(lo, min(hi, self.scroll))

    def geom(self) -> ViewGeom:
        has_a = bool(self.spec.audio_clips)
        return ViewGeom(self.ppf, self.scroll, self.offset, self.width(), self.height(), has_audio=has_a)

    def _audio_rect(self, a: sq.AudioClipSpec, v: ViewGeom, offset_override: int | None = None) -> tuple[float, float]:
        off = a.offset_frame if offset_override is None else offset_override
        data = self.audio_data.get(sq.norm_path(a.path))
        if data is not None:
            dur_s = max(0.0, data.duration_sec - max(0.0, a.trim_in))
            if a.trim_out is not None:
                dur_s = min(dur_s, max(0.0, a.trim_out - max(0.0, a.trim_in)))
            n_f = max(1.0, dur_s * self.fps)
        else:
            n_f = max(30.0, self.fps * 2.0)
        d0 = off - v.offset
        return v.x(d0 - 0.5), v.x(d0 + n_f - 0.5)

    def _audio_hit(self, x: float, y: float) -> sq.AudioClipSpec | None:
        v = self.geom()
        if not v.has_audio or not (v.audio_top <= y <= v.audio_bottom):
            return None
        for a in reversed(self.spec.audio_clips):
            xl, xr = self._audio_rect(a, v)
            if xl <= x <= xr:
                return a
        return None

    def _hit_keyframe_diamond(self, x: float, y: float) -> int | None:
        """クリップ上のキーフレームダイヤ(Transform / Time)をクリックしたらその表示フレーム d を返す。"""
        v = self.geom()
        if not (v.clip_top <= y <= v.clip_bottom):
            return None
        y_kf = v.clip_bottom - 9.0
        if abs(y - y_kf) > 7.5:
            return None
        for k, s in enumerate(self.spec.segs):
            if not s.xf_keys and not s.time_keys:
                continue
            p0 = self.lay.pos[k] - self.offset
            frames = {kf.frame for kf in s.xf_keys} | {tk.out_frame for tk in s.time_keys}
            for f_loc in sorted(frames):
                dx = abs(v.x(p0 + f_loc) - x)
                if dx <= 6.0:
                    return p0 + f_loc
        return None

    def shown(self) -> tuple[sq.SeqSpec, sq.Layout]:
        if self._pv_lay is not None:
            return self._pv_spec, self._pv_lay
        return self.spec, self.lay

    @property
    def dragging(self) -> bool:
        return self._state not in ("idle", "scrub", "pending", "marquee_pending")

    def _razor_frame_at(self, x: float, alt: bool) -> tuple[int, bool]:
        """レーザーツール用: x 座標に対応する連結結果フレーム c と分割可否。"""
        v = self.geom()
        d = v.d(x)
        c = d + self.offset
        if self.snap_enabled and not alt:
            play_c = self.frame + self.offset
            cands = [(play_c, v.x(self.frame - 0.5), True)]
            for mf in self.markers:
                cands.append((mf + self.offset, v.x(mf - 0.5), True))
            c = self._snap(c, cands, alt)
        else:
            self._snap_x = None
        try:
            sq.split_point(self.spec, c, self.lay)
            return c, True
        except ValueError:
            return c, False

    def _roll_joint_at(self, x: float, z: Zone) -> int:
        """ロール編集で対象にするつなぎ目番号(なければ -1)。"""
        if not self.spec.joints:
            return -1
        if z.kind in ("pill", "gap"):
            return z.index
        if z.kind == "trim_in" and z.index > 0:
            return z.index - 1
        if z.kind == "trim_out" and z.index < len(self.spec.joints):
            return z.index
        v = self.geom()
        best = None
        for k, g in enumerate(self.lay.junctions):
            cx = v.x((g.x0 + g.x1) / 2.0 - self.offset) if g.kind in ("blend", "gap") else v.x(g.x0 - self.offset - 0.5)
            dist = abs(x - cx)
            if best is None or dist < best[0]:
                best = (dist, k)
        return best[1] if best is not None else -1

    def _slide_joint_for(self, seg_idx: int) -> tuple[int, int]:
        """ブロック seg_idx を左右スライドするときに動かす (つなぎ目番号, 符号)。なければ (-1, 1)。"""
        if not self.spec.joints:
            return -1, 1
        if seg_idx > 0:
            return seg_idx - 1, 1     # 右へ引くと gap 増(lap 減)
        return 0, -1                  # 先頭ブロックは右へ引くと後ろと重なる(lap 増)

    def _marquee_hits(self, x0: float, y0: float, x1: float, y1: float) -> set[int]:
        v = self.geom()
        rx0, rx1 = min(x0, x1), max(x0, x1)
        ry0, ry1 = min(y0, y1), max(y0, y1)
        if ry1 < v.clip_top or ry0 > v.clip_bottom:
            return set()
        hits = set()
        for k in range(len(self.lay.pos)):
            xl, xr = block_rect(self.lay, v, k)
            if xr >= rx0 and xl <= rx1:
                hits.add(k)
        return hits

    def _update_idle_cursor(self, x: float, y: float, alt: bool = False) -> None:
        z = hit_test(self.lay, self.geom(), x, y)
        hover_changed = z != self._hover_zone
        self._hover_zone = z
        if z.kind == "ruler":
            self._razor_c = None
            self.setCursor(Qt.ArrowCursor)
            if hover_changed:
                self.update()
            return
        if self.tool == "razor":
            self._razor_c, self._razor_ok = self._razor_frame_at(x, alt)
            self.setCursor(Qt.CrossCursor)
            self.update()
            return
        self._razor_c = None
        if self.tool == "slip":
            self.setCursor(Qt.SizeHorCursor if z.kind in ("body", "trim_in", "trim_out") else Qt.ArrowCursor)
            if hover_changed:
                self.update()
            return
        if self.tool == "roll":
            self.setCursor(Qt.SizeHorCursor if self.spec.joints else Qt.ArrowCursor)
            if hover_changed:
                self.update()
            return
        if self.tool == "slide":
            self.setCursor(Qt.SizeHorCursor if z.kind in ("body", "trim_in", "trim_out", "gap", "pill") else Qt.ArrowCursor)
            if hover_changed:
                self.update()
            return
        self.setCursor({"trim_in": Qt.SizeHorCursor, "trim_out": Qt.SizeHorCursor, "pill": Qt.SizeHorCursor,
                        "gap": Qt.SizeHorCursor, "body": Qt.OpenHandCursor}.get(z.kind, Qt.ArrowCursor))
        if hover_changed:
            self.update()

    # ---------------------------------------------------------------- マウス
    def mousePressEvent(self, ev) -> None:
        x, y = ev.position().x(), ev.position().y()
        mods = ev.modifiers()
        alt = bool(mods & Qt.AltModifier)
        ctrl = bool(mods & Qt.ControlModifier)
        shift = bool(mods & Qt.ShiftModifier)
        if ev.button() == Qt.RightButton:
            if self._state != "idle":
                quiet = self._state in ("pending", "scrub", "marquee_pending")
                self.cancel_drag(emit=not quiet)
                if not quiet:
                    return
            ah = self._audio_hit(x, y)
            if ah is not None:
                self.sel_audio_uid = ah.uid
                self.audioSelected.emit(ah.uid)
                self.update()
                self.audioContextRequested.emit(ah.uid, ev.globalPosition().toPoint())
                return
            z = hit_test(self.lay, self.geom(), x, y)
            kind = {"pill": "joint", "gap": "joint", "body": "seg", "trim_in": "seg", "trim_out": "seg"}.get(z.kind, "none")
            if kind == "seg":
                if z.index not in self.sel_indices:
                    self._select("seg", z.index)
            elif kind != "none":
                self._select(kind, z.index)
            self.contextRequested.emit(kind, z.index, ev.globalPosition().toPoint())
            return
        if ev.button() != Qt.LeftButton:
            return
        ah = self._audio_hit(x, y)
        if ah is not None:
            self.sel_audio_uid = ah.uid
            self.audioSelected.emit(ah.uid)
            self._state = "audio_drag"
            self._audio_drag = (ah.uid, x, ah.offset_frame)
            self._audio_drag_offset = ah.offset_frame
            self.setCursor(Qt.ClosedHandCursor)
            self.update()
            return
        if self.sel_audio_uid is not None:
            self.sel_audio_uid = None
            self.audioSelected.emit(-1)
        kf_d = self._hit_keyframe_diamond(x, y)
        if kf_d is not None and self.tool == "select":
            if self.n_out > 0:
                self.frameChanged.emit(max(0, min(self.n_out - 1, kf_d)))
        z = hit_test(self.lay, self.geom(), x, y)
        if z.kind == "ruler":
            self._state = "scrub"
            self._scrub(x)
            return
        if self.tool == "razor":
            c, _ok = self._razor_frame_at(x, alt)
            self._snap_x = None
            self.splitRequested.emit(c)
            self.update()
            return
        if self.tool == "slip":
            if z.kind in ("body", "trim_in", "trim_out"):
                self._state = "pending"
                self._press = (z, x, self.spec, self.lay, self.scroll, mods, "slip")
                self.setCursor(Qt.SizeHorCursor)
            else:
                self._select("none", -1)
            return
        if self.tool == "roll":
            jk = self._roll_joint_at(x, z)
            if jk >= 0:
                self._state = "pending"
                self._press = (Zone("pill", jk), x, self.spec, self.lay, self.scroll, mods, "roll")
                self.setCursor(Qt.SizeHorCursor)
            return
        if self.tool == "slide":
            if z.kind in ("body", "trim_in", "trim_out"):
                jk, sign = self._slide_joint_for(z.index)
                if jk >= 0:
                    self._state = "pending"
                    self._gap_refused = False
                    self._press = (Zone("pill", jk), x, self.spec, self.lay, self.scroll, mods, ("slide", sign, z.index))
                    self.setCursor(Qt.SizeHorCursor)
                else:
                    self._select("seg", z.index)
                return
            if z.kind in ("gap", "pill"):
                self._state = "pending"
                self._gap_refused = False
                self._press = (Zone("pill", z.index), x, self.spec, self.lay, self.scroll, mods, "lap")
                self.setCursor(Qt.SizeHorCursor)
                return
            self._select("none", -1)
            return
        # 選択ツール(select)
        if z.kind == "none":
            self._state = "marquee_pending"
            self._marquee = (x, y, x, y, ctrl, set(self.sel_indices))
            return
        if z.kind == "gap":
            self._state = "pending"
            self._gap_refused = False
            self._press = (z, x, self.spec, self.lay, self.scroll, mods, "lap")
            self.setCursor(Qt.SizeHorCursor)
            return
        self._state = "pending"
        self._gap_refused = False
        mode = None
        press_z = z
        if z.kind == "body" and shift and self.spec.joints:
            jk, sign = self._slide_joint_for(z.index)
            if jk >= 0:
                mode = ("slide", sign, z.index)
                press_z = Zone("pill", jk)
        self._press = (press_z, x, self.spec, self.lay, self.scroll, mods, mode)
        self.setCursor(Qt.ClosedHandCursor if z.kind == "body" and mode is None else Qt.SizeHorCursor)

    def mouseMoveEvent(self, ev) -> None:
        x, y = ev.position().x(), ev.position().y()
        alt = bool(ev.modifiers() & Qt.AltModifier)
        if self._state == "idle":
            self._update_idle_cursor(x, y, alt)
            return
        if not (ev.buttons() & Qt.LeftButton):
            # 左ボタンの解放を取りこぼした(メニューなど)。ボタンなしでドラッグを始めない(監査3 #10)
            self.cancel_drag(emit=self.dragging)
            return
        if self._state == "scrub":
            self._scrub(x)
            return
        if self._state == "audio_drag" and self._audio_drag is not None:
            uid, x0, off0 = self._audio_drag
            delta = int(round((x - x0) / self.ppf))
            want = off0 + delta
            v = self.geom()
            cands = [(0, v.x(-self.offset - 0.5)), (self.frame + self.offset, v.x(self.frame - 0.5), True)]
            for mf in self.markers:
                cands.append((mf + self.offset, v.x(mf - 0.5), True))
            self._audio_drag_offset = self._snap(want, cands, alt)
            self._drag_pos = QPointF(x, y)
            self.update()
            return
        if self._state in ("marquee_pending", "marquee"):
            x0, y0, _x1, _y1, additive, base = self._marquee
            if self._state == "marquee_pending":
                if max(abs(x - x0), abs(y - y0)) < DRAG_START_PX:
                    return
                self._state = "marquee"
            self._marquee = (x0, y0, x, y, additive, base)
            hits = self._marquee_hits(x0, y0, x, y)
            self._select_set((base | hits) if additive else hits)
            self.update()
            return
        z, x0, spec0, lay0, scroll0, mods, mode = self._press
        if self._state == "pending":
            if abs(x - x0) < DRAG_START_PX:
                return
            if mode == "slip":
                self._state = "slip"
                self._select("seg", z.index)
            elif mode == "roll":
                self._state = "roll"
                self._select("joint", z.index)
            elif isinstance(mode, tuple) and mode[0] == "slide":
                self._state = "slide"
                self._select("seg", mode[2])
            elif mode == "lap":
                self._state = "lap"
                self._select("joint", z.index)
            else:
                self._state = {"trim_in": "trim_in", "trim_out": "trim_out", "pill": "lap", "body": "reorder"}[z.kind]
                if self._state == "reorder":
                    if z.index not in self.sel_indices or len(self.sel_indices) <= 1:
                        self._select("seg", z.index)
                else:
                    self._select("joint" if z.kind == "pill" else "seg", z.index)
        self._drag_pos = QPointF(x, y)
        self._drag_to(x, alt)

    def mouseReleaseEvent(self, ev) -> None:
        if ev.button() != Qt.LeftButton:
            return
        st = self._state
        self._state = "idle"
        self.unsetCursor()
        if st == "audio_drag":
            if self._audio_drag is not None and self._audio_drag_offset is not None:
                uid, _x0, off0 = self._audio_drag
                new_off = self._audio_drag_offset
                self._audio_drag = None
                self._audio_drag_offset = None
                if new_off != off0:
                    self.audioMoved.emit(uid, new_off)
            else:
                self._audio_drag = None
                self._audio_drag_offset = None
        elif st == "marquee_pending":
            self._marquee = None
            if not (ev.modifiers() & Qt.ControlModifier):
                self._select("none", -1)
        elif st == "marquee":
            self._marquee = None
        elif st == "pending":
            z, _x0, _spec0, _lay0, _scroll0, mods, mode = self._press
            self._finish_preview()
            if isinstance(mode, tuple) and mode[0] == "slide":
                self._click_select_seg(mode[2], mods)
            elif z.kind in ("pill", "gap") or mode == "roll":
                self._select("joint", z.index)
            else:
                self._click_select_seg(z.index, mods)
        elif st in ("trim_in", "trim_out", "slip") and self._pv_value is not None:
            k, s, e = self._pv_value
            self._finish_preview()
            z0 = self._press[2].segs[k]
            if (s, e) != (z0.start, z0.end):
                self.trimCommitted.emit(k, s, e)
            else:
                self.scroll = self._press[4]
                self.dragCancelled.emit()
        elif st == "roll" and self._pv_value is not None:
            jk, d = self._pv_value
            self._finish_preview()
            if d != 0:
                self.rollCommitted.emit(jk, d)
            else:
                self.dragCancelled.emit()
        elif st in ("lap", "slide") and self._pv_value is not None:
            k, lap = self._pv_value
            self._finish_preview()
            j0 = self._press[2].joints[k]
            lap0 = self._press[3].eff[k] if j0.gap == 0 else -j0.gap
            if lap != lap0:  # 押した時点の実効値に戻したなら何もしない(指定値を保つ。監査3 #6)
                self.lapCommitted.emit(k, lap)
            else:
                self.dragCancelled.emit()
        elif st == "reorder" and self._reorder is not None:
            picked, dst, _ = self._reorder
            self._reorder = None
            if len(picked) == 1:
                if dst != picked[0]:
                    self.moveCommitted.emit(picked[0], dst)
            else:
                self.moveManyCommitted.emit(picked, dst)
        elif st in ("trim_in", "trim_out", "slip", "roll", "lap", "slide", "reorder"):
            self.dragCancelled.emit()
        self._snap_x = None
        self._press = None
        self._drag_pos = None
        self._clamp_scroll()
        self.update()

    def leaveEvent(self, ev) -> None:
        need = self._razor_c is not None or self._hover_zone.kind != "none"
        self._razor_c = None
        self._hover_zone = Zone("none", -1)
        if need:
            self.update()
        super().leaveEvent(ev)

    def _drop_paths(self, mime) -> list[str]:
        if mime.hasFormat("application/x-motionedit-media"):
            raw = bytes(mime.data("application/x-motionedit-media")).decode("utf-8", errors="ignore").strip()
            return [raw] if raw else []
        if mime.hasUrls():
            return [u.toLocalFile() for u in mime.urls() if is_motion_path(u.toLocalFile())]
        return []

    def _drop_index_at(self, x: float) -> int:
        if not self.lay.pos:
            return 0
        v = self.geom()
        centers = [sum(block_rect(self.lay, v, i)) / 2 for i in range(len(self.lay.pos))]
        return sum(1 for c in centers if c < x)

    def _drop_audio_paths(self, mime) -> list[str]:
        if mime.hasUrls():
            return [u.toLocalFile() for u in mime.urls() if aud.is_audio_path(u.toLocalFile())]
        return []

    def dragEnterEvent(self, ev) -> None:
        if self._drop_audio_paths(ev.mimeData()):
            ev.acceptProposedAction()
            return
        if self._drop_paths(ev.mimeData()):
            self._drop_dst = self._drop_index_at(ev.position().x())
            ev.acceptProposedAction()
            self.update()
            return
        ev.ignore()

    def dragMoveEvent(self, ev) -> None:
        if self._drop_audio_paths(ev.mimeData()):
            ev.acceptProposedAction()
            return
        if self._drop_paths(ev.mimeData()):
            dst = self._drop_index_at(ev.position().x())
            if dst != self._drop_dst:
                self._drop_dst = dst
                self.update()
            ev.acceptProposedAction()
            return
        ev.ignore()

    def dragLeaveEvent(self, ev) -> None:
        if self._drop_dst is not None:
            self._drop_dst = None
            self.update()
        super().dragLeaveEvent(ev)

    def dropEvent(self, ev) -> None:
        apaths = self._drop_audio_paths(ev.mimeData())
        if apaths:
            drop_f = max(0, self.geom().d(ev.position().x()) + self.offset)
            for ap in apaths:
                self.audioDropped.emit(ap, drop_f)
            ev.acceptProposedAction()
            return
        paths = self._drop_paths(ev.mimeData())
        dst = self._drop_index_at(ev.position().x()) if paths else None
        self._drop_dst = None
        self.update()
        if paths and dst is not None:
            for offset, p in enumerate(paths):
                self.mediaDropped.emit(p, dst + offset)
            ev.acceptProposedAction()
            return
        ev.ignore()

    def mouseDoubleClickEvent(self, ev) -> None:
        if self.tool == "razor":
            return
        z = hit_test(self.lay, self.geom(), ev.position().x(), ev.position().y())
        if z.kind in ("body", "trim_in", "trim_out"):
            self.sourceRequested.emit(z.index)

    def wheelEvent(self, ev) -> None:
        dy = ev.angleDelta().y() or ev.angleDelta().x()
        if not dy:
            return
        if ev.modifiers() & Qt.ControlModifier:
            self.zoom(dy / 120.0, ev.position().x())
        else:
            self.scroll -= (dy / 120.0) * 0.1 * (self.width() - 2 * M) / self.ppf
            self._clamp_scroll()
            self.viewChanged.emit()
            self.update()
        ev.accept()

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key_Escape and self.dragging:
            self.cancel_drag()
            return
        super().keyPressEvent(ev)

    def focusOutEvent(self, ev) -> None:
        if self.dragging:
            self.cancel_drag()
        super().focusOutEvent(ev)

    def cancel_drag(self, emit: bool = True) -> None:
        if self._press is not None and self._state in ("trim_in", "trim_out", "slip", "roll", "lap", "slide", "reorder"):
            self.scroll = self._press[4]
        self._state = "idle"
        self._finish_preview()
        self._reorder = None
        self._marquee = None
        self._audio_drag = None
        self._audio_drag_offset = None
        self._press = None
        self._snap_x = None
        self._drag_pos = None
        self.unsetCursor()
        if emit:
            self.dragCancelled.emit()
        self.viewChanged.emit()
        self.update()

    def _finish_preview(self) -> None:
        self._pv_spec = self._pv_lay = None
        self._pv_value = None

    def _click_select_seg(self, idx: int, mods) -> None:
        if mods & Qt.ControlModifier:
            s = set(self.sel_indices)
            if idx in s:
                s.remove(idx)
            else:
                s.add(idx)
                self._sel_anchor = idx
            self._select_set(s)
        elif mods & Qt.ShiftModifier:
            anc = self._sel_anchor if self._sel_anchor is not None else (self.sel_index if self.sel_kind == "seg" and self.sel_index >= 0 else idx)
            lo, hi = min(anc, idx), max(anc, idx)
            self._select_set(set(range(lo, hi + 1)))
        else:
            self._sel_anchor = idx
            self._select("seg", idx)

    def _select_set(self, indices: set[int]) -> None:
        n = len(self.spec.segs)
        idxs = tuple(sorted(i for i in indices if 0 <= i < n))
        new_set = set(idxs)
        new_kind, new_idx = ("seg", idxs[0]) if idxs else ("none", -1)
        changed_set = new_set != self.sel_indices or new_kind != self.sel_kind or new_idx != self.sel_index
        self.sel_indices = new_set
        self.sel_kind, self.sel_index = new_kind, new_idx
        if changed_set:
            self.selectionSetChanged.emit(idxs)
            self.selectionChanged.emit(new_kind, new_idx)
            self.update()

    def _select(self, kind: str, index: int) -> None:
        new_set = {index} if kind == "seg" and 0 <= index < len(self.spec.segs) else set()
        if kind == "seg" and new_set:
            self._sel_anchor = index
        elif kind != "seg":
            self._sel_anchor = None
        if (kind, index) != (self.sel_kind, self.sel_index) or new_set != self.sel_indices:
            self.sel_kind, self.sel_index = kind, index
            self.sel_indices = new_set
            self.selectionSetChanged.emit(tuple(sorted(new_set)))
            self.selectionChanged.emit(kind, index)
            self.update()

    def _scrub(self, x: float) -> None:
        d = max(0, min(self.n_out - 1, self.geom().d(x))) if self.n_out > 0 else 0
        self.frameChanged.emit(d)

    # ---------------------------------------------------------------- ドラッグの式(§6.4)
    def _snap(self, value: int, cands: list[tuple], alt: bool) -> int:
        """cands = [(吸着先の値, その値のときの線の x[, 再生位置か])]。

        許容は再生位置が 8 px(1 フレーム未満なら吸着しない)、それ以外の値(押した時点の値・0・既定・上限)が
        3 px(2 フレーム未満なら吸着しない)。隣の値に届かなくならないように(監査3 #13)。"""
        self._snap_x = None
        if not self.snap_enabled or alt:
            return value
        best = None
        for c in cands:
            v, sx = c[0], c[1]
            playhead = len(c) > 2 and c[2]
            tol = (SNAP_PLAYHEAD_PX if playhead else SNAP_VALUE_PX) / self.ppf
            if tol < (1.0 if playhead else 2.0):
                continue  # 値への吸着は 1 フレームが 1.5 px 以下のときだけ(隣の値に届くように)
            dist = abs(v - value)
            if dist <= tol and (best is None or dist < best[0]):
                best = (dist, v, sx)
        if best is None:
            return value
        self._snap_x = best[2]
        return best[1]

    def _drag_to(self, x: float, alt: bool) -> None:
        z, x0, spec0, lay0, scroll0, _mods, mode = self._press
        delta = int(round((x - x0) / self.ppf))
        k = z.index
        play_c = self.frame + self.offset
        v0 = ViewGeom(self.ppf, scroll0, self.offset, self.width(), self.height())
        if self._state == "trim_out":
            s0 = spec0.segs[k]
            want = s0.end + delta
            cands = [(s0.end, v0.x(lay0.pos[k] + s0.end - s0.start - self.offset + 0.5))]
            pv = play_c - lay0.pos[k] + s0.start  # 端(末尾)が再生位置に重なる値
            cands.append((pv, v0.x(self.frame + 0.5), True))
            for mf in self.markers:
                mc = mf + self.offset
                cands.append((mc - lay0.pos[k] + s0.start, v0.x(mf + 0.5), True))
            end = max(s0.start, min(s0.src_frames - 1, self._snap(want, cands, alt)))
            self._set_preview(sq.trim(spec0, k, s0.start, end), (k, s0.start, end))
            self.trimPreview.emit(k, s0.start, end, "end")
        elif self._state == "trim_in":
            s0 = spec0.segs[k]
            want = s0.start + delta
            cands = [(s0.start, 0.0)]  # 線の x は下で今のスクロールから求め直す
            h = sq.locate(spec0, play_c, lay0)
            if h.kind == "body" and h.index == k:
                cands.append((h.source_frame, 0.0, True))
            for mf in self.markers:
                hm = sq.locate(spec0, mf + self.offset, lay0)
                if hm.kind == "body" and hm.index == k:
                    cands.append((hm.source_frame, 0.0, True))
            start = max(0, min(s0.end, self._snap(want, cands, alt)))
            self.scroll = scroll0 - (start - s0.start)
            if self._snap_x is not None:
                self._snap_x = self.geom().x(lay0.pos[k] - self.offset - 0.5)
            self._set_preview(sq.trim(spec0, k, start, s0.end), (k, start, s0.end))
            self.trimPreview.emit(k, start, s0.end, "start")
            self.viewChanged.emit()
        elif self._state == "slip":
            s0 = spec0.segs[k]
            spec1 = sq.slip(spec0, k, -delta)
            s1 = spec1.segs[k]
            self._set_preview(spec1, (k, s1.start, s1.end))
            self.trimPreview.emit(k, s1.start, s1.end, "start")
        elif self._state == "roll":
            a0 = spec0.segs[k]
            b0 = spec0.segs[k + 1]
            lo = max(a0.start - a0.end, -b0.start)
            hi = min((a0.src_frames - 1) - a0.end, b0.end - b0.start)
            end_a0 = lay0.pos[k] + lay0.length[k] - 1
            cands = [(0, v0.x(end_a0 - self.offset + 0.5)), (play_c - end_a0, v0.x(self.frame + 0.5), True)]
            for mf in self.markers:
                mc = mf + self.offset
                cands.append((mc - end_a0, v0.x(mf + 0.5), True))
            d = max(lo, min(hi, self._snap(delta, cands, alt)))
            spec1 = sq.roll(spec0, k, d)
            a1 = spec1.segs[k]
            self._set_preview(spec1, (k, a1.end - a0.end))
            self.trimPreview.emit(k, a1.start, a1.end, "end")
        elif self._state in ("lap", "slide"):
            sign = mode[1] if (self._state == "slide" and isinstance(mode, tuple)) else 1
            lap0 = lay0.eff[k] if spec0.joints[k].gap == 0 else -spec0.joints[k].gap
            hi = sq.max_blend(spec0, k, list(lay0.eff))
            end_a = lay0.pos[k] + lay0.length[k]
            cands = [(0, None), (hi, None)]
            if sq.DEFAULT_BLEND <= hi:
                cands.append((sq.DEFAULT_BLEND, None))
            cands.append((end_a - play_c, v0.x(self.frame - 0.5), True))
            for mf in self.markers:
                mc = mf + self.offset
                cands.append((end_a - mc, v0.x(mf - 0.5), True))
            raw = lap0 - delta * sign
            if raw < 0:
                ok, why = self.gap_ok(k) if self.gap_ok is not None else (False, "")
                if ok:
                    lap = -snap_gap(-raw)
                else:
                    lap = 0
                    if not self._gap_refused:
                        self._gap_refused = True
                        self.gapRefused.emit(why)
                self._snap_x = None
            else:
                lap = max(0, min(hi, self._snap(raw, cands, alt)))
            spec1 = sq.set_lap(spec0, k, lap)
            self._set_preview(spec1, (k, lap))
            snap_is_marker = any(lap == end_a - (mf + self.offset) for mf in self.markers)
            if self._snap_x is not None and lap >= 0 and lap != end_a - play_c and not snap_is_marker:
                self._snap_x = v0.x(end_a - lap - self.offset - 0.5)
            self.lapPreview.emit(k, lap)
        elif self._state == "reorder":
            v = self.geom()
            picked = tuple(sorted(self.sel_indices)) if (k in self.sel_indices and len(self.sel_indices) > 1) else (k,)
            pset = set(picked)
            centers = [(sum(block_rect(lay0, v, i)) / 2) for i in range(len(lay0.pos)) if i not in pset]
            dst = sum(1 for c in centers if c < x)
            self._reorder = (picked, dst, x)
        self.update()

    def _set_preview(self, spec: sq.SeqSpec, value) -> None:
        self._pv_spec, self._pv_lay, self._pv_value = spec, sq.layout(spec), value

    # ---------------------------------------------------------------- 描画(§6.3)
    def _drag_hud_text(self) -> str | None:
        if not self.dragging:
            return None
        st = self._state
        if st == "audio_drag" and self._audio_drag is not None and self._audio_drag_offset is not None:
            off = self._audio_drag_offset
            sec = off / max(1.0, self.fps)
            return f"Audio: {off:+d}f ({sec:+.2f}s)"
        if st == "trim_out" and self._pv_value is not None and self._press is not None:
            k, _s, e = self._pv_value
            delta = e - self._press[2].segs[k].end
            return f"終了: {e} ({delta:+d}f)"
        if st == "trim_in" and self._pv_value is not None and self._press is not None:
            k, s, _e = self._pv_value
            delta = s - self._press[2].segs[k].start
            return f"開始: {s} ({delta:+d}f)"
        if st == "slip" and self._pv_value is not None:
            _k, s, e = self._pv_value
            return f"スリップ: {s}–{e}"
        if st == "roll" and self._pv_value is not None:
            _jk, d = self._pv_value
            return f"ロール: {d:+d}f"
        if st in ("lap", "slide") and self._pv_value is not None:
            _k, lap = self._pv_value
            if lap > 0:
                return f"ブレンド: {lap}f"
            if lap < 0:
                return f"すき間: {-lap}f"
            return "カット: 0f"
        if st == "reorder" and self._reorder is not None:
            picked, dst, _mx = self._reorder
            return f"{len(picked)}件 → #{dst + 1}" if len(picked) > 1 else f"移動先: #{dst + 1}"
        return None

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        spec, lay = self.shown()
        v = self.geom()
        top, bot = v.clip_top, v.clip_bottom

        # 背景・ルーラー・レーン帯
        p.fillRect(self.rect(), _BG_COLOR)
        p.fillRect(QRectF(0, 0, w, RULER_H), _RULER_BG)
        p.fillRect(QRectF(0, RULER_H, w, LANE_H), _LANE_BG)
        p.fillRect(QRectF(0, top, w, max(0.0, bot - top)), _TRACK_BG)
        p.setPen(QPen(_RULER_BORDER, 1))
        p.drawLine(QPointF(0, RULER_H - 0.5), QPointF(w, RULER_H - 0.5))
        p.setPen(QPen(QColor("#252933"), 1))
        p.drawLine(QPointF(0, top - 0.5), QPointF(w, top - 0.5))
        p.drawLine(QPointF(0, bot + 0.5), QPointF(w, bot + 0.5))

        # ルーラー目盛り & 背景グリッド線 (上段に中央揃え数字、下段に目盛り・マーカー・再生ヘッドキャップ)
        step = tick_step(self.ppf)
        d_lo = int(math.floor(v.d(0) / step) * step)
        d_hi = v.d(w) + step
        ruler_font = QFont(self.font())
        ruler_font.setPointSizeF(7.5)
        p.setFont(ruler_font)
        d = d_lo
        while d <= d_hi:
            x = v.x(d)
            if M - 2 <= x <= w:
                big = d % (step * 5) == 0
                if big:
                    p.setPen(QPen(_GRID_LINE, 1))
                    p.drawLine(QPointF(x, top), QPointF(x, bot))
                    p.setPen(QPen(QColor("#94a3b8"), 1))
                    p.drawLine(QPointF(x, RULER_H - 8), QPointF(x, RULER_H - 1))
                    p.setPen(QColor("#a8b2c4"))
                    if x < 22:
                        p.drawText(QRectF(x + 2, 0.5, 44, 11), Qt.AlignLeft | Qt.AlignVCenter, str(d))
                    else:
                        p.drawText(QRectF(x - 24, 0.5, 48, 11), Qt.AlignHCenter | Qt.AlignVCenter, str(d))
                else:
                    p.setPen(QPen(QColor(115, 122, 136), 1))
                    p.drawLine(QPointF(x, RULER_H - 4), QPointF(x, RULER_H - 1))
            d += step

        # 空タイムライン時のガイド
        if not lay.pos:
            empty_font = QFont(self.font())
            empty_font.setPointSizeF(9.0)
            p.setFont(empty_font)
            p.setPen(QColor("#525a6e"))
            p.drawText(QRectF(0, top, w, max(20.0, bot - top)), Qt.AlignCenter,
                       "メディアビンから FBX をドロップ、またはクリップを追加")

        # ループで単独では残らない先頭(d < 0)
        if self.offset > 0 and lay.n_frames:
            x0, x1 = v.x(-self.offset - 0.5), v.x(-0.5)
            p.fillRect(QRectF(x0, top, x1 - x0, bot - top), QColor(14, 16, 20, 180))

        # クリップブロック描画
        title_font = QFont(self.font())
        title_font.setPointSizeF(9.0)
        title_font.setBold(True)
        meta_font = QFont(self.font())
        meta_font.setPointSizeF(7.8)
        badge_font = QFont(self.font())
        badge_font.setPointSizeF(7.5)
        badge_font.setBold(True)

        for k in range(len(lay.pos)):
            xl, xr = block_rect(lay, v, k)
            bw_rect = max(2.0, xr - xl)
            bh_rect = max(8.0, bot - top - 4)
            col = QColor(self.colors[k] if k < len(self.colors) else COLORS[k % len(COLORS)])
            rect = QRectF(xl, top + 2, bw_rect, bh_rect)
            reordering_this = self._reorder is not None and k in self._reorder[0]
            alpha = 85 if reordering_this else 255

            clip_path = QPainterPath()
            clip_path.addRoundedRect(rect, 4.0, 4.0)
            p.save()
            p.setClipPath(clip_path)

            # 微細な縦グラデーション
            s = spec.segs[k]
            c_top = col.darker(106)
            c_bot = col.darker(142)
            c_top.setAlpha(alpha)
            c_bot.setAlpha(alpha)
            grad = QLinearGradient(xl, rect.top(), xl, rect.bottom())
            grad.setColorAt(0.0, c_top)
            grad.setColorAt(1.0, c_bot)
            p.fillRect(rect, grad)

            # 上端 3px の鮮やかなカラーアクセントストリップ
            accent = col.lighter(142)
            accent.setAlpha(alpha)
            p.fillRect(QRectF(xl, rect.top(), bw_rect, 3.0), accent)

            # 微細な内側上端ハイライト
            p.fillRect(QRectF(xl, rect.top() + 3.0, bw_rect, 1.0), QColor(255, 255, 255, 26 if not reordering_this else 10))

            # ホバー時の微かなハイライト & 左右トリムハンドル強調
            if self._state == "idle" and self._hover_zone.index == k and self._hover_zone.kind in ("body", "trim_in", "trim_out"):
                p.fillRect(rect, QColor(255, 255, 255, 16))
                if self._hover_zone.kind == "trim_in" and bw_rect >= 12:
                    p.fillRect(QRectF(xl, rect.top(), 5.0, bh_rect), QColor(96, 165, 250, 210))
                    cy = rect.center().y()
                    p.setPen(QPen(QColor(255, 255, 255, 230), 1.2))
                    p.drawLine(QPointF(xl + 2.5, cy - 6), QPointF(xl + 2.5, cy + 6))
                elif self._hover_zone.kind == "trim_out" and bw_rect >= 12:
                    p.fillRect(QRectF(xr - 5.0, rect.top(), 5.0, bh_rect), QColor(96, 165, 250, 210))
                    cy = rect.center().y()
                    p.setPen(QPen(QColor(255, 255, 255, 230), 1.2))
                    p.drawLine(QPointF(xr - 2.5, cy - 6), QPointF(xr - 2.5, cy + 6))
            p.restore()

            # 外枠 1px
            edge_col = col.darker(175)
            edge_col.setAlpha(alpha)
            p.setPen(QPen(edge_col, 1.0))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(rect, 4.0, 4.0)

            # ブレンド区間およびビューポート端とテキスト/バッジが重ならないように内側余白を調整
            text_xl = max(xl + 7.0, 6.0)
            text_xr = min(xr - 5.0, float(w) - 6.0)
            if k > 0 and k - 1 < len(lay.junctions) and lay.junctions[k - 1].kind == "blend":
                bx1 = v.x(lay.junctions[k - 1].x1 - self.offset + 0.5)
                if text_xr - (bx1 + 6.0) >= 28.0:
                    text_xl = max(text_xl, bx1 + 6.0)
            if k < len(lay.junctions) and lay.junctions[k].kind == "blend":
                bx0 = v.x(lay.junctions[k].x0 - self.offset - 0.5)
                if (bx0 - 5.0) - text_xl >= 28.0:
                    text_xr = min(text_xr, bx0 - 5.0)
            inner_w = max(0.0, text_xr - text_xl)

            # 長さバッジ + タイムリマップ/速度バッジ (右上)
            dur_frames = lay.length[k]
            if s.time_keys:
                dur_txt = f"⏱ {dur_frames}f"
            elif abs(float(s.speed) - 1.0) > 1e-6:
                dur_txt = f"{s.speed:g}x · {dur_frames}f"
            else:
                dur_txt = f"{dur_frames}f"
            p.setFont(badge_font)
            fm_badge = p.fontMetrics()
            badge_w = fm_badge.horizontalAdvance(dur_txt) + 10
            show_badge = inner_w >= badge_w + 22 and bh_rect >= 24
            if show_badge:
                brect = QRectF(text_xr - badge_w, rect.top() + 7, badge_w, 15)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(15, 18, 24, 155))
                p.drawRoundedRect(brect, 3.0, 3.0)
                p.setPen(QColor("#e2e8f0"))
                p.drawText(brect, Qt.AlignCenter, dur_txt)

            # タイトル (太字) & 範囲 (下部・読みやすい暗めピル付き)
            label = self.labels[k] if k < len(self.labels) else str(k + 1)
            p.setFont(title_font)
            fm_title = p.fontMetrics()
            avail = int(inner_w - (badge_w + 6 if show_badge else 2))
            if avail > 12:
                p.setPen(QColor("#f8fafc"))
                p.drawText(QRectF(text_xl, rect.top() + 6, avail, 18), Qt.AlignLeft | Qt.AlignVCenter,
                           fm_title.elidedText(label, Qt.ElideMiddle, avail))
            bot_xl = text_xl + (5.0 if s.start == 0 and text_xl < xl + 12.0 else 0.0)
            avail_bot = int(text_xr - bot_xl)
            if avail_bot > 18 and bh_rect > 38:
                p.setFont(meta_font)
                fm_meta = p.fontMetrics()
                rng = f"{s.start}–{s.end}"
                rw_txt = fm_meta.horizontalAdvance(rng)
                if avail_bot >= rw_txt + 8:
                    rrect = QRectF(bot_xl, rect.bottom() - 18, rw_txt + 8, 14)
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(15, 18, 24, 130))
                    p.drawRoundedRect(rrect, 3.0, 3.0)
                    p.setPen(QColor("#e2e8f0"))
                    p.drawText(rrect, Qt.AlignCenter, rng)

            # 素材の端(これ以上伸ばせない印)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(248, 250, 252, 165))
            if s.start == 0:
                p.drawPolygon(QPolygonF([QPointF(xl + 2, rect.bottom() - 2), QPointF(xl + 8, rect.bottom() - 2), QPointF(xl + 2, rect.bottom() - 8)]))
            if s.end == s.src_frames - 1:
                p.drawPolygon(QPolygonF([QPointF(xr - 2, rect.bottom() - 2), QPointF(xr - 8, rect.bottom() - 2), QPointF(xr - 2, rect.bottom() - 8)]))

            # クリップマーカー (ソースマーカーからの引き継ぎ: アクセントストリップ直下の小型エメラルドダイヤ)
            if self.clip_markers and s.path:
                cm = self.clip_markers.get(os.path.normcase(os.path.abspath(s.path)))
                if cm:
                    p.save()
                    p.setClipPath(clip_path)
                    for src_f in sorted(cm):
                        if s.start <= src_f <= s.end:
                            d_f = lay.pos[k] + (src_f - s.start) - self.offset
                            mx = v.x(d_f)
                            if xl + 1.5 <= mx <= xr - 1.5:
                                p.setPen(QPen(QColor(52, 211, 153, 85), 1.0, Qt.DashLine))
                                p.drawLine(QPointF(mx, rect.top() + 8.0), QPointF(mx, rect.bottom() - 2.0))
                                cy = rect.top() + 7.5
                                r = 3.8
                                diamond = QPolygonF([
                                    QPointF(mx, cy - r),
                                    QPointF(mx + r, cy),
                                    QPointF(mx, cy + r),
                                    QPointF(mx - r, cy),
                                ])
                                p.setPen(QPen(QColor("#a7f3d0"), 0.9))
                                p.setBrush(_MARKER_COLOR)
                                p.drawPolygon(diamond)
                    p.restore()

            # キーフレームダイヤ (Transform=ゴールド / Time Remap=シアン)
            if s.xf_keys or s.time_keys:
                p.save()
                p.setClipPath(clip_path)
                ky = rect.bottom() - 7.0
                if s.xf_keys:
                    # キー間を結ぶ細いライン
                    kf_xs = [v.x(lay.pos[k] + kf.frame - self.offset) for kf in s.xf_keys]
                    if len(kf_xs) >= 2:
                        p.setPen(QPen(QColor(251, 191, 36, 150), 1.2))
                        p.drawLine(QPointF(kf_xs[0], ky), QPointF(kf_xs[-1], ky))
                    for kx in kf_xs:
                        if xl + 1.0 <= kx <= xr - 1.0:
                            r = 4.2
                            dm = QPolygonF([
                                QPointF(kx, ky - r), QPointF(kx + r, ky),
                                QPointF(kx, ky + r), QPointF(kx - r, ky),
                            ])
                            p.setPen(QPen(QColor("#78350f"), 0.9))
                            p.setBrush(QColor("#fbbf24"))
                            p.drawPolygon(dm)
                if s.time_keys:
                    tky = ky - (8.0 if s.xf_keys else 0.0)
                    tk_xs = [v.x(lay.pos[k] + tk.out_frame - self.offset) for tk in s.time_keys]
                    if len(tk_xs) >= 2:
                        p.setPen(QPen(QColor(56, 189, 248, 150), 1.2))
                        p.drawLine(QPointF(tk_xs[0], tky), QPointF(tk_xs[-1], tky))
                    for kx in tk_xs:
                        if xl + 1.0 <= kx <= xr - 1.0:
                            r = 4.0
                            dm = QPolygonF([
                                QPointF(kx, tky - r), QPointF(kx + r, tky),
                                QPointF(kx, tky + r), QPointF(kx - r, tky),
                            ])
                            p.setPen(QPen(QColor("#0c4a6e"), 0.9))
                            p.setBrush(QColor("#38bdf8"))
                            p.drawPolygon(dm)
                p.restore()

        # トランジション(ブレンド)・通し編集・すき間区間
        p.setFont(meta_font)
        for k, g in enumerate(lay.junctions):
            if g.kind == "blend":
                x0, x1 = v.x(g.x0 - self.offset - 0.5), v.x(g.x1 - self.offset + 0.5)
                brect = QRectF(x0, top + 2, max(2.0, x1 - x0), max(8.0, bot - top - 4))
                bgrad = QLinearGradient(x0, brect.top(), x0, brect.bottom())
                bgrad.setColorAt(0.0, QColor(245, 178, 60, 68))
                bgrad.setColorAt(0.5, QColor(255, 224, 130, 38))
                bgrad.setColorAt(1.0, QColor(245, 178, 60, 52))
                p.fillRect(brect, bgrad)
                # 美しい X 字クロスフェード線
                p.setPen(QPen(QColor(255, 214, 102, 210), 1.4))
                p.drawLine(QPointF(x0 + 1, brect.top() + 4), QPointF(x1 - 1, brect.bottom() - 4))
                p.drawLine(QPointF(x0 + 1, brect.bottom() - 4), QPointF(x1 - 1, brect.top() + 4))
                p.setPen(QPen(QColor(251, 191, 36, 135), 1.0))
                p.drawLine(QPointF(x0 + 0.5, brect.top() + 2), QPointF(x0 + 0.5, brect.bottom() - 2))
                p.drawLine(QPointF(x1 - 0.5, brect.top() + 2), QPointF(x1 - 0.5, brect.bottom() - 2))
            elif g.kind == "through":
                x = v.x(g.x0 - self.offset - 0.5)
                p.setPen(QPen(QColor(203, 213, 225, 185), 1.0, Qt.DashLine))
                p.drawLine(QPointF(x, RULER_H + 2), QPointF(x, bot))
            elif g.kind == "gap":
                st, text = self.gap_states.get(k, ("needed", "未生成(仮の補間)"))
                fill, hatch = GAP_STYLE.get(st, GAP_STYLE["needed"])
                x0, x1 = v.x(g.x0 - self.offset - 0.5), v.x(g.x1 - self.offset + 0.5)
                gw = max(2.0, x1 - x0)
                gh = max(8.0, bot - top - 4)
                rect = QRectF(x0, top + 2, gw, gh)
                gpath = QPainterPath()
                gpath.addRoundedRect(rect, 4.0, 4.0)

                if st == "generated":
                    p.save()
                    p.setClipPath(gpath)
                    ggrad = QLinearGradient(x0, rect.top(), x0, rect.bottom())
                    ggrad.setColorAt(0.0, QColor("#0f766e"))
                    ggrad.setColorAt(1.0, QColor("#115e59"))
                    p.fillRect(rect, ggrad)
                    p.fillRect(QRectF(x0, rect.top(), gw, 3.0), QColor("#2dd4bf"))
                    p.restore()
                    p.setPen(QPen(QColor("#14b8a6"), 1.0))
                    p.setBrush(Qt.NoBrush)
                    p.drawRoundedRect(rect, 4.0, 4.0)
                    # AI バッジ
                    if gw >= 30 and gh >= 22:
                        ai_rect = QRectF(x0 + 5, rect.top() + 7, 22, 14)
                        p.setPen(QPen(QColor("#5eead4"), 0.8))
                        p.setBrush(QColor(15, 23, 42, 150))
                        p.drawRoundedRect(ai_rect, 3.0, 3.0)
                        p.setFont(badge_font)
                        p.setPen(QColor("#5eead4"))
                        p.drawText(ai_rect, Qt.AlignCenter, "AI")
                    avail = int(gw - 10)
                    if avail > 20:
                        p.setFont(meta_font)
                        p.setPen(QColor("#e2e8f0"))
                        ty = rect.top() + 23 if gh >= 38 else rect.top() + 6
                        p.drawText(QRectF(x0 + 5, ty, avail, max(12.0, rect.bottom() - ty - 3)),
                                   Qt.AlignLeft | Qt.AlignVCenter,
                                   p.fontMetrics().elidedText(text, Qt.ElideRight, avail))
                else:
                    is_err = st in ("unsupported", "failed")
                    base_bg = QColor("#361b22") if is_err else QColor("#222632")
                    hatch_col = QColor(248, 113, 113, 45) if is_err else QColor(148, 163, 184, 38)
                    if st == "generating" and self._blink:
                        edge = QColor("#38bdf8")
                    elif is_err:
                        edge = QColor("#ef4444")
                    else:
                        edge = QColor("#64748b")
                    p.save()
                    p.setClipPath(gpath)
                    p.fillRect(rect, base_bg)
                    p.fillRect(rect, QBrush(hatch_col, Qt.BDiagPattern))
                    p.restore()
                    p.setPen(QPen(edge, 1.4 if st == "generating" else 1.0, Qt.DashLine))
                    p.setBrush(Qt.NoBrush)
                    p.drawRoundedRect(rect, 4.0, 4.0)
                    avail = int(gw - 8)
                    if avail > 12:
                        p.setFont(meta_font)
                        p.setPen(QColor("#fca5a5") if is_err else QColor("#cbd5e1"))
                        p.drawText(QRectF(x0 + 4, rect.top() + 4, avail, max(12.0, gh - 8)),
                                   Qt.AlignCenter | Qt.TextWordWrap,
                                   p.fontMetrics().elidedText(text, Qt.ElideRight, avail * 2))

        # つなぎ目レーンのつまみ (ピル)
        p.setFont(badge_font)
        for k, g in enumerate(lay.junctions):
            x0, x1 = pill_rect(lay, v, k)
            y0 = RULER_H + 2
            ph = LANE_H - 4
            selected = self.sel_kind == "joint" and self.sel_index == k
            hovered = self._state == "idle" and self._hover_zone.kind in ("pill", "gap") and self._hover_zone.index == k
            border_pen = QPen(QColor("#ffffff") if selected else (QColor("#93c5fd") if hovered else QColor("#0f1117")),
                              1.5 if (selected or hovered) else 0.9)
            p.setPen(border_pen)
            if g.kind == "blend":
                pw = max(14.0, x1 - x0)
                pgrad = QLinearGradient(x0, y0, x0, y0 + ph)
                pgrad.setColorAt(0.0, QColor("#fbbf24"))
                pgrad.setColorAt(1.0, QColor("#d97706"))
                p.setBrush(pgrad)
                p.drawRoundedRect(QRectF(x0, y0, pw, ph), 5.0, 5.0)
                p.setPen(QColor("#181a1f"))
                txt = f"{lay.eff[k]}f" if pw >= 26 else str(lay.eff[k])
                p.drawText(QRectF(x0, y0 - 0.5, pw, ph + 1), Qt.AlignCenter, txt)
            elif g.kind == "butt":
                c, cy = (x0 + x1) / 2, y0 + ph / 2
                p.setBrush(QColor("#60a5fa") if (selected or hovered) else QColor("#94a3b8"))
                p.drawPolygon(QPolygonF([QPointF(c, cy - 4.5), QPointF(c + 4.5, cy), QPointF(c, cy + 4.5), QPointF(c - 4.5, cy)]))
            elif g.kind == "through":
                p.setBrush(QColor("#60a5fa") if (selected or hovered) else QColor("#64748b"))
                p.drawEllipse(QPointF((x0 + x1) / 2, y0 + ph / 2), 3.5, 3.5)
            else:
                st = self.gap_states.get(k, ("needed", ""))[0]
                pw = max(14.0, x1 - x0)
                if st == "generated":
                    pcol = QColor("#14b8a6")
                    tcol = QColor("#0f172a")
                elif st in ("unsupported", "failed"):
                    pcol = QColor("#ef4444")
                    tcol = QColor("#ffffff")
                else:
                    pcol = QColor("#64748b")
                    tcol = QColor("#f8fafc")
                p.setBrush(pcol.lighter(115) if hovered else pcol)
                p.drawRoundedRect(QRectF(x0, y0, pw, ph), 5.0, 5.0)
                p.setPen(tcol)
                gap_len = g.x1 - g.x0 + 1
                txt = f"{gap_len}f" if pw >= 26 else str(gap_len)
                p.drawText(QRectF(x0, y0 - 0.5, pw, ph + 1), Qt.AlignCenter, txt)

        # ループの印
        if self.loop_tail is not None:
            a, b = self.loop_tail
            x0, x1 = v.x(a - 0.5), v.x(b + 0.5)
            p.fillRect(QRectF(x0, top + 2, x1 - x0, bot - top - 4), QBrush(QColor(56, 189, 248, 65), Qt.FDiagPattern))
        if self.closing is not None:
            x = v.x(self.closing)
            p.setPen(QPen(QColor("#38bdf8"), 1.2, Qt.DashLine))
            p.drawLine(QPointF(x, RULER_H), QPointF(x, bot))
            p.setFont(meta_font)
            p.drawText(QPointF(x + 4, top + 14), "閉じ(= 先頭)")

        # つなぎ目選択の強調枠 (ブレンド帯 / すき間帯 + つまみを一組としてクリップ選択と明確に区別)
        if self.sel_kind == "joint" and 0 <= self.sel_index < len(lay.junctions):
            jk = self.sel_index
            jg = lay.junctions[jk]
            px0, px1 = pill_rect(lay, v, jk)
            py0, ph = RULER_H + 2, LANE_H - 4
            if jg.kind == "blend":
                jx0, jx1 = v.x(jg.x0 - self.offset - 0.5), v.x(jg.x1 - self.offset + 0.5)
                jrect = QRectF(jx0, top + 2, max(2.0, jx1 - jx0), max(8.0, bot - top - 4))
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(251, 191, 36, 105), 3.6))
                p.drawRoundedRect(jrect, 3.0, 3.0)
                p.setPen(QPen(QColor("#fbbf24"), 1.8))
                p.drawRoundedRect(jrect, 3.0, 3.0)
                p.setPen(QPen(QColor(254, 243, 199, 210), 0.9))
                p.drawRoundedRect(jrect.adjusted(1.5, 1.5, -1.5, -1.5), 2.0, 2.0)
                p.setPen(QPen(QColor("#fef08a"), 1.6))
                p.drawRoundedRect(QRectF(px0 - 1, py0 - 1, max(14.0, px1 - px0) + 2, ph + 2), 6.0, 6.0)
            elif jg.kind == "gap":
                st = self.gap_states.get(jk, ("needed", ""))[0]
                if st == "generated":
                    jcol, jglow = QColor("#2dd4bf"), QColor(45, 212, 191, 100)
                elif st in ("unsupported", "failed"):
                    jcol, jglow = QColor("#f87171"), QColor(248, 113, 113, 100)
                else:
                    jcol, jglow = QColor("#38bdf8"), QColor(56, 189, 248, 100)
                jx0, jx1 = v.x(jg.x0 - self.offset - 0.5), v.x(jg.x1 - self.offset + 0.5)
                jrect = QRectF(jx0, top + 2, max(2.0, jx1 - jx0), max(8.0, bot - top - 4))
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(jglow, 3.6))
                p.drawRoundedRect(jrect, 4.0, 4.0)
                p.setPen(QPen(jcol, 1.8))
                p.drawRoundedRect(jrect, 4.0, 4.0)
                p.setPen(QPen(QColor(255, 255, 255, 190), 0.9))
                p.drawRoundedRect(jrect.adjusted(1.5, 1.5, -1.5, -1.5), 3.0, 3.0)
                p.setPen(QPen(jcol, 1.6))
                p.drawRoundedRect(QRectF(px0 - 1, py0 - 1, max(14.0, px1 - px0) + 2, ph + 2), 6.0, 6.0)
            else:
                jx = v.x(jg.x0 - self.offset - 0.5)
                p.setPen(QPen(QColor(251, 191, 36, 110), 4.0))
                p.drawLine(QPointF(jx, RULER_H + 2), QPointF(jx, bot))
                p.setPen(QPen(QColor("#fbbf24"), 1.8))
                p.drawLine(QPointF(jx, RULER_H + 2), QPointF(jx, bot))

        # 選択枠 (発光感のあるブルー + 内側ハイライト)
        if self.sel_kind == "seg":
            draw_sel = self.sel_indices if self.sel_indices else ({self.sel_index} if 0 <= self.sel_index < len(lay.pos) else set())
            for sk in sorted(draw_sel):
                if 0 <= sk < len(lay.pos):
                    xl, xr = block_rect(lay, v, sk)
                    srect = QRectF(xl, top + 2, max(2.0, xr - xl), max(8.0, bot - top - 4))
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(QColor(96, 165, 250, 95), 3.6))
                    p.drawRoundedRect(srect, 4.0, 4.0)
                    p.setPen(QPen(_ACCENT_BLUE, 1.8))
                    p.drawRoundedRect(srect, 4.0, 4.0)
                    p.setPen(QPen(QColor(255, 255, 255, 190), 0.9))
                    p.drawRoundedRect(srect.adjusted(1.5, 1.5, -1.5, -1.5), 3.0, 3.0)

        # 並べ替えの影と挿入位置
        if self._reorder is not None:
            picked, dst, mx = self._reorder
            k0 = picked[0]
            xl, xr = block_rect(lay, v, k0)
            rw = sum(block_rect(lay, v, i)[1] - block_rect(lay, v, i)[0] for i in picked)
            col = QColor(self.colors[k0] if k0 < len(self.colors) else COLORS[0])
            col.setAlpha(155)
            p.setPen(QPen(_ACCENT_BLUE, 1.2))
            p.setBrush(col)
            p.drawRoundedRect(QRectF(mx - rw / 2, top + 6, rw, max(8.0, bot - top - 12)), 4.0, 4.0)
            if len(picked) > 1:
                p.setFont(title_font)
                p.setPen(QColor("#ffffff"))
                p.drawText(QRectF(mx - rw / 2, top + 6, rw, max(8.0, bot - top - 12)), Qt.AlignCenter, f"{len(picked)} ブロック")
            pset = set(picked)
            others = [i for i in range(len(lay.pos)) if i not in pset]
            if dst < len(others):
                lx = block_rect(lay, v, others[dst])[0]
            else:
                lx = block_rect(lay, v, others[-1])[1] if others else xl
            p.setPen(QPen(_ACCENT_BLUE, 2.5))
            p.drawLine(QPointF(lx, RULER_H), QPointF(lx, bot))

        # マーキー(矩形選択)
        if self._state == "marquee" and self._marquee is not None:
            mx0, my0, mx1, my1, _add, _base = self._marquee
            mrect = QRectF(QPointF(mx0, my0), QPointF(mx1, my1)).normalized()
            p.setPen(QPen(_ACCENT_BLUE, 1.2, Qt.DashLine))
            p.setBrush(QColor(96, 165, 250, 42))
            p.drawRect(mrect)

        # メディアビンからのドロップ先プレビュー線
        if self._drop_dst is not None:
            if not lay.pos:
                dx = M
            elif self._drop_dst < len(lay.pos):
                dx = block_rect(lay, v, self._drop_dst)[0]
            else:
                dx = block_rect(lay, v, len(lay.pos) - 1)[1]
            p.setPen(QPen(QColor("#38bdf8"), 2.5))
            p.drawLine(QPointF(dx, RULER_H), QPointF(dx, bot))

        # レーザーツールのカットガイド線
        if self.tool == "razor" and self._razor_c is not None and lay.n_frames:
            rx = v.x(self._razor_c - self.offset - 0.5)
            rcol = QColor("#f87171") if self._razor_ok else QColor(180, 120, 120, 140)
            p.setPen(QPen(rcol, 1.5, Qt.SolidLine if self._razor_ok else Qt.DashLine))
            p.drawLine(QPointF(rx, RULER_H), QPointF(rx, bot))

        # タイムラインマーカー (ルーラー下端寄りの小型逆三角フラグ + 薄いガイド線; 数字と重ならない)
        if self.markers:
            p.setFont(badge_font)
            for mf, mlabel in sorted(self.markers.items()):
                mx = v.x(mf)
                if M - 12 <= mx <= w + 12:
                    p.setPen(QPen(QColor(45, 212, 191, 85), 1.0, Qt.DashLine))
                    p.drawLine(QPointF(mx, RULER_H), QPointF(mx, bot))
                    flag = QPolygonF([
                        QPointF(mx - 4.0, RULER_H - 8.5),
                        QPointF(mx + 4.0, RULER_H - 8.5),
                        QPointF(mx + 4.0, RULER_H - 5.0),
                        QPointF(mx, RULER_H - 1.0),
                        QPointF(mx - 4.0, RULER_H - 5.0),
                    ])
                    p.setPen(QPen(QColor("#a7f3d0"), 0.8))
                    p.setBrush(_MARKER_COLOR)
                    p.drawPolygon(flag)
                    if mlabel:
                        fm_m = p.fontMetrics()
                        mw = fm_m.horizontalAdvance(mlabel) + 8
                        lrect = QRectF(mx + 5, RULER_H - 10, mw, 9.5)
                        p.setPen(Qt.NoPen)
                        p.setBrush(QColor(16, 185, 129, 200))
                        p.drawRoundedRect(lrect, 2.0, 2.0)
                        p.setPen(QColor("#062c22"))
                        p.drawText(lrect, Qt.AlignCenter, mlabel)

        # オーディオトラック (A1) 描画
        play_bot = v.audio_bottom if v.has_audio else bot
        if v.has_audio:
            atop, abot = v.audio_top, v.audio_bottom
            ah = max(16.0, abot - atop)
            p.fillRect(QRectF(0, atop - 2.0, w, ah + 5.0), QColor("#15181e"))
            p.setPen(QPen(QColor("#2b303c"), 1.0))
            p.drawLine(QPointF(0, atop - 1.5), QPointF(w, atop - 1.5))

            for a in spec.audio_clips:
                off_ov = self._audio_drag_offset if (self._audio_drag is not None and self._audio_drag[0] == a.uid) else None
                axl, axr = self._audio_rect(a, v, offset_override=off_ov)
                aw = max(4.0, axr - axl)
                arect = QRectF(axl, atop + 1.0, aw, ah - 2.0)
                if arect.right() < 0 or arect.left() > w:
                    continue
                apath = QPainterPath()
                apath.addRoundedRect(arect, 4.0, 4.0)
                p.save()
                p.setClipPath(apath)
                bg_a = QColor("#29303d") if a.muted else QColor("#12352c")
                accent_a = QColor("#64748b") if a.muted else QColor("#10b981")
                wave_col = QColor(148, 163, 184, 110) if a.muted else QColor(52, 211, 153, 185)
                p.fillRect(arect, bg_a)
                p.fillRect(QRectF(axl, arect.top(), aw, 2.5), accent_a)

                # 波形バーを描画
                adata = self.audio_data.get(sq.norm_path(a.path))
                if adata is not None and adata.n_samples > 0:
                    vis_l = max(arect.left(), 0.0)
                    vis_r = min(arect.right(), float(w))
                    vis_w = vis_r - vis_l
                    if vis_w >= 2.0:
                        n_bins = max(2, min(int(vis_w / 2.0), 600))
                        # 可視範囲のクリップ内時刻 [t0, t1]
                        off_cur = a.offset_frame if off_ov is None else off_ov
                        t_in = max(0.0, a.trim_in)
                        t0 = t_in + ((vis_l - axl) / max(1e-6, self.ppf)) / self.fps
                        t1 = t_in + ((vis_r - axl) / max(1e-6, self.ppf)) / self.fps
                        peaks = adata.peaks(t0, t1, n_bins)
                        cy = arect.center().y() + 3.0
                        max_amp = max(3.0, (arect.height() - 10.0) * 0.5)
                        bar_w = vis_w / float(n_bins)
                        p.setPen(QPen(wave_col, max(1.0, min(2.0, bar_w * 0.7))))
                        for bi, pk in enumerate(peaks):
                            bh = max(1.0, float(pk) * max_amp * min(1.5, a.volume))
                            bx = vis_l + (bi + 0.5) * bar_w
                            p.drawLine(QPointF(bx, cy - bh), QPointF(bx, cy + bh))

                # オーディオクリップ名 & ミュート表示
                p.setFont(badge_font)
                aname = os.path.basename(a.path)
                if a.muted:
                    aname = f"🔇 {aname}"
                elif abs(a.volume - 1.0) > 0.01:
                    aname = f"♪ {aname} ({int(round(a.volume * 100))}%)"
                else:
                    aname = f"♪ {aname}"
                tx0 = max(arect.left() + 6.0, 26.0)
                tavail = int(min(arect.right() - 4.0, float(w) - 4.0) - tx0)
                if tavail > 16:
                    p.setPen(QColor("#cbd5e1") if a.muted else QColor("#d1fae5"))
                    p.drawText(QRectF(tx0, arect.top() + 2.5, tavail, 13.0), Qt.AlignLeft | Qt.AlignVCenter,
                               p.fontMetrics().elidedText(aname, Qt.ElideMiddle, tavail))
                p.restore()

                # 外枠
                is_asel = self.sel_audio_uid == a.uid
                p.setPen(QPen(QColor("#34d399") if is_asel else QColor("#1f4d3f"), 1.6 if is_asel else 1.0))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(arect, 4.0, 4.0)

            # 左端の A1 トラックバッジ
            a1_rect = QRectF(3.0, atop + 4.0, 20.0, 15.0)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(16, 185, 129, 190))
            p.drawRoundedRect(a1_rect, 3.0, 3.0)
            p.setFont(badge_font)
            p.setPen(QColor("#052e16"))
            p.drawText(a1_rect, Qt.AlignCenter, "A1")

        # 吸着の線
        if self._snap_x is not None:
            p.setPen(QPen(QColor("#facc15"), 1.2))
            p.drawLine(QPointF(self._snap_x, 0), QPointF(self._snap_x, play_bot))

        # 再生ヘッド (ルーラー下段の五角形キャップ + シャープな 1.5px 縦線; 上段の数字を隠さない)
        if lay.n_frames or v.has_audio:
            x = v.x(self.frame)
            p.setPen(QPen(_PLAYHEAD_COLOR, 1.5))
            p.drawLine(QPointF(x, RULER_H - 1), QPointF(x, play_bot))
            cap = QPolygonF([
                QPointF(x - 5.5, RULER_H - 10.5),
                QPointF(x + 5.5, RULER_H - 10.5),
                QPointF(x + 5.5, RULER_H - 5.0),
                QPointF(x, RULER_H + 0.5),
                QPointF(x - 5.5, RULER_H - 5.0),
            ])
            p.setPen(QPen(QColor("#7f1d1d"), 0.9))
            p.setBrush(_PLAYHEAD_COLOR)
            p.drawPolygon(cap)
            p.setPen(QPen(QColor("#fca5a5"), 0.9))
            p.drawLine(QPointF(x - 4.0, RULER_H - 9.4), QPointF(x + 4.0, RULER_H - 9.4))

        # ドラッグ中のフローティング HUD バッジ
        hud = self._drag_hud_text()
        if hud and self._drag_pos is not None:
            p.setFont(badge_font)
            fm_h = p.fontMetrics()
            hw = fm_h.horizontalAdvance(hud) + 16
            hh = 22
            hx = self._drag_pos.x() + 14
            if hx + hw > w - 6:
                hx = self._drag_pos.x() - hw - 14
            hx = max(6.0, min(w - hw - 6.0, hx))
            hy = max(RULER_H + 2.0, min(bot - hh - 4.0, top + 6.0))
            hrect = QRectF(hx, hy, hw, hh)
            p.setPen(QPen(_ACCENT_BLUE, 1.1))
            p.setBrush(QColor(15, 18, 24, 232))
            p.drawRoundedRect(hrect, 5.0, 5.0)
            p.setPen(QColor("#f8fafc"))
            p.drawText(hrect, Qt.AlignCenter, hud)

        p.end()


def color_for_path(path: str, order: list[str]) -> QColor:
    """素材のパスごとの色(同じ素材を割ったものは同じ色)。order は出てきた順のパス(normcase 済み)。"""
    key = os.path.normcase(os.path.abspath(path))
    if key not in order:
        order.append(key)
    return COLORS[order.index(key) % len(COLORS)]
