"""3D ビューポート(SOMA キャラクターメッシュ + ボーン表示)。"""
from __future__ import annotations

import math
import os

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QSurfaceFormat
from PySide6.QtWidgets import QWidget

from ..core.motion import MotionClip, fk
from ..core.soma_mesh import SomaMesh, compute_skin_matrices

_USE_GL = os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"
if _USE_GL:
    try:
        from PySide6.QtOpenGLWidgets import QOpenGLWidget
        from .soma_gl import SomaGLRenderer
        _BaseView = QOpenGLWidget
    except Exception:  # noqa: BLE001
        _USE_GL = False
        _BaseView = QWidget
else:
    _BaseView = QWidget

DISPLAY_MODES = ("mesh", "both", "bones")


class SkeletonView(_BaseView):
    """fk() の結果をキャッシュし、SOMA キャラクターメッシュやボーンを描画する。"""

    boneClicked = Signal(int)
    displayModeChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        if _USE_GL:
            fmt = QSurfaceFormat()
            fmt.setDepthBufferSize(24)
            fmt.setSamples(4)
            fmt.setVersion(3, 3)
            fmt.setProfile(QSurfaceFormat.CompatibilityProfile)
            self.setFormat(fmt)
            self._gl = SomaGLRenderer()
        else:
            self._gl = None
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(False)
        self._clip: MotionClip | None = None
        self._pos: np.ndarray | None = None   # [F,B,3](表示座標: Y が上)
        self._rot: np.ndarray | None = None   # [F,B,3,3]
        self._soma_mesh: SomaMesh | None = None
        self._skin_mats: np.ndarray | None = None  # float32[F, 77, 4, 4]
        self.display_mode = "mesh"            # 'mesh' | 'both' | 'bones'
        self._edges: list[tuple[int, int]] = []
        self._joints: list[int] = []
        self._root = -1
        self.frame = 0
        self.selected = -1
        self.yaw = math.radians(30)
        self.pitch = math.radians(15)
        self.distance = 4.0
        self.target = np.array([0.0, 1.0, 0.0])
        self.grid_step = 1.0
        self._drag = None
        self._trail = True

    def initializeGL(self) -> None:
        if self._gl is not None:
            ctx = self.context()
            if ctx is not None and self._gl.initialize(ctx) and self._soma_mesh is not None:
                self._gl.upload_mesh(self._soma_mesh)

    # ---------------------------------------------------------------- データ
    def set_soma_mesh(self, mesh: SomaMesh | None) -> None:
        self._soma_mesh = mesh
        self._recompute_skin()
        self.update()

    def set_display_mode(self, mode: str) -> None:
        if mode not in DISPLAY_MODES:
            raise ValueError(f"不明な表示モード: {mode}")
        if self.display_mode != mode:
            self.display_mode = mode
            self.displayModeChanged.emit(mode)
            self.update()

    @property
    def has_soma_mesh(self) -> bool:
        return self._soma_mesh is not None and self._skin_mats is not None

    def _recompute_skin(self) -> None:
        if self._clip is None or self._soma_mesh is None or self._pos is None or self._rot is None:
            self._skin_mats = None
            return
        self._skin_mats = compute_skin_matrices(self._clip, self._soma_mesh, self._pos, self._rot)

    def set_clip(self, clip: MotionClip | None, keep_camera: bool = True) -> None:
        first = self._clip is None
        self._clip = clip
        if clip is None:
            self._pos = None
            self._rot = None
            self._skin_mats = None
            self.update()
            return
        P, W = fk(clip)
        sk = clip.skeleton
        # 上方向を表示の Y に合わせる
        up = sk.up_axis
        if up == 1:
            Pv = P.copy()
        elif up == 2:
            Pv = np.stack([P[..., 0], P[..., 2], -P[..., 1]], -1)
        else:
            Pv = np.stack([-P[..., 1], P[..., 0], P[..., 2]], -1)
        if sk.up_sign < 0:
            Pv[..., 1] *= -1
        scale = sk.unit_scale / 100.0  # 1 単位 = unit_scale cm → m
        self._pos = Pv * scale
        self._rot = W
        self._recompute_skin()
        self.grid_step = 1.0
        limbs = set(sk.limb_indices())
        self._joints = sorted(limbs)
        self._edges = [(int(sk.parents[i]), i) for i in limbs if sk.parents[i] in limbs]
        self._root = clip.root_index
        self.frame = min(self.frame, clip.n_frames - 1)
        if first or not keep_camera:
            self.frame_all()
        self.update()

    def set_frame(self, f: int) -> None:
        self.frame = int(f)
        self.update()

    def set_selected(self, b: int) -> None:
        self.selected = b
        self.update()

    def frame_all(self) -> None:
        if self._pos is None or not self._joints:
            return
        pts = self._pos[:, self._joints].reshape(-1, 3)
        lo, hi = pts.min(0), pts.max(0)
        self.target = (lo + hi) / 2
        radius = max(float(np.linalg.norm(hi - lo)) / 2, 0.5)
        self.distance = radius / math.tan(math.radians(22.5)) * 1.1
        self.update()

    # ---------------------------------------------------------------- 投影
    def _camera(self):
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        fwd = np.array([-sy * cp, -sp, -cy * cp])  # カメラからターゲットへ
        eye = self.target - fwd * self.distance
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        n = np.linalg.norm(right)
        right = right / n if n > 1e-9 else np.array([1.0, 0, 0])
        up = np.cross(right, fwd)
        return eye, fwd, right, up

    def _project(self, pts: np.ndarray):
        eye, fwd, right, up = self._camera()
        d = pts - eye
        z = d @ fwd
        x = d @ right
        y = d @ up
        f = (self.height() / 2) / math.tan(math.radians(22.5))
        zz = np.maximum(z, 1e-3)
        sx = self.width() / 2 + f * x / zz
        sy = self.height() / 2 - f * y / zz
        return sx, sy, z > 0.05

    # ---------------------------------------------------------------- 描画
    def paintGL(self) -> None:
        self._paint_scene(use_gl=True)

    def paintEvent(self, ev) -> None:
        if _USE_GL:
            super().paintEvent(ev)
        else:
            self._paint_scene(use_gl=False)

    def _paint_scene(self, *, use_gl: bool) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(38, 40, 46))
        self._draw_grid(p)
        if self._pos is None:
            p.setPen(QColor(170, 170, 170))
            p.drawText(self.rect(), Qt.AlignCenter, "FBX ファイルを開くか、ここにドラッグしてください")
            p.end()
            return
        F = self._pos.shape[0]
        f = max(0, min(self.frame, F - 1))
        # ルートの軌跡
        if self._trail and self._root >= 0:
            tr = self._pos[:, self._root].copy()
            tr[:, 1] = 0.0
            tx, ty, tv = self._project(tr)
            p.setPen(QPen(QColor(90, 140, 200, 140), 1.5))
            for k in range(F - 1):
                if tv[k] and tv[k + 1]:
                    p.drawLine(QPointF(tx[k], ty[k]), QPointF(tx[k + 1], ty[k + 1]))

        draw_mesh = (use_gl and self._gl is not None and self._gl.ready
                     and self.display_mode in ("mesh", "both")
                     and self._soma_mesh is not None and self._skin_mats is not None)
        if draw_mesh:
            self._gl.upload_mesh(self._soma_mesh)
            eye, _fwd, _right, up = self._camera()
            p.beginNativePainting()
            self._gl.draw(self.width(), self.height(), eye, self.target, up, self._skin_mats[f], alpha=1.0)
            p.endNativePainting()

        draw_bones = (not draw_mesh) or self.display_mode in ("both", "bones")
        if draw_bones:
            pts = self._pos[f]
            sx, sy, vis = self._project(pts)
            bone_alpha = 200 if draw_mesh else 255
            for a, b in self._edges:
                if not (vis[a] and vis[b]):
                    continue
                col = QColor(240, 200, 90, bone_alpha) if b == self.selected else QColor(225, 228, 235, bone_alpha)
                p.setPen(QPen(col, 3 if b == self.selected else 2, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(QPointF(sx[a], sy[a]), QPointF(sx[b], sy[b]))
            p.setPen(Qt.NoPen)
            for j in self._joints:
                if not vis[j]:
                    continue
                if j == self.selected:
                    p.setBrush(QColor(255, 210, 80))
                    r = 5
                elif j == self._root:
                    p.setBrush(QColor(255, 110, 90))
                    r = 5
                else:
                    p.setBrush(QColor(110, 180, 255, bone_alpha))
                    r = 3
                p.drawEllipse(QPointF(sx[j], sy[j]), r, r)

        mode_tag = "SOMA" if draw_mesh and not draw_bones else ("SOMA+ボーン" if draw_mesh else "ボーン")
        hud = f"f {f} / {F - 1}  ·  {mode_tag}"
        p.setFont(QFont(self.font().family(), 9))
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(hud)
        th = fm.height()
        box = QRectF(8, self.height() - th - 12, tw + 16, th + 6)
        p.setPen(QPen(QColor(60, 66, 78, 180), 1))
        p.setBrush(QColor(20, 22, 27, 200))
        p.drawRoundedRect(box, 4, 4)
        p.setPen(QColor(215, 220, 228))
        p.drawText(box, Qt.AlignCenter, hud)
        p.end()

    def _draw_grid(self, p: QPainter) -> None:
        n = 10
        step = self.grid_step
        cx = round(self.target[0] / step) * step
        cz = round(self.target[2] / step) * step
        lines = []
        for k in range(-n, n + 1):
            lines.append(((cx + k * step, cz - n * step), (cx + k * step, cz + n * step), k))
            lines.append(((cx - n * step, cz + k * step), (cx + n * step, cz + k * step), k))
        for (x0, z0), (x1, z1), k in lines:
            seg = np.linspace([x0, 0, z0], [x1, 0, z1], 21)
            sx, sy, v = self._project(seg)
            p.setPen(QPen(QColor(70, 74, 84) if k else QColor(95, 100, 112), 1))
            for i in range(20):
                if v[i] and v[i + 1]:
                    p.drawLine(QPointF(sx[i], sy[i]), QPointF(sx[i + 1], sy[i + 1]))
        # ワールド軸
        o = np.zeros((1, 3))
        for axis, col in ((0, QColor(220, 80, 80)), (1, QColor(80, 200, 80)), (2, QColor(80, 120, 230))):
            e = np.zeros((1, 3))
            e[0, axis] = 0.3
            sx, sy, v = self._project(np.vstack([o, e]))
            if v.all():
                p.setPen(QPen(col, 2))
                p.drawLine(QPointF(sx[0], sy[0]), QPointF(sx[1], sy[1]))

    # ---------------------------------------------------------------- 操作
    def mousePressEvent(self, ev) -> None:
        self._drag = (ev.button(), ev.position(), self.yaw, self.pitch, self.target.copy())
        if ev.button() == Qt.LeftButton and self._pos is not None:
            self._click_pos = ev.position()

    def mouseMoveEvent(self, ev) -> None:
        if not self._drag:
            return
        btn, start, yaw, pitch, target = self._drag
        d = ev.position() - start
        if btn == Qt.LeftButton:
            self.yaw = yaw - d.x() * 0.01
            self.pitch = max(-1.5, min(1.5, pitch + d.y() * 0.01))
        else:
            _, _, right, up = self._camera()
            k = self.distance * 0.0015
            self.target = target - right * d.x() * k + up * d.y() * k
        self.update()

    def mouseReleaseEvent(self, ev) -> None:
        if self._drag and self._drag[0] == Qt.LeftButton:
            d = ev.position() - self._drag[1]
            if abs(d.x()) + abs(d.y()) < 3:
                self._pick(ev.position())
        self._drag = None

    def _pick(self, pos) -> None:
        if self._pos is None:
            return
        f = max(0, min(self.frame, self._pos.shape[0] - 1))
        sx, sy, vis = self._project(self._pos[f])
        best, bd = -1, 12.0 ** 2
        for j in self._joints:
            if vis[j]:
                d = (sx[j] - pos.x()) ** 2 + (sy[j] - pos.y()) ** 2
                if d < bd:
                    best, bd = j, d
        if best >= 0:
            self.boneClicked.emit(best)

    def wheelEvent(self, ev) -> None:
        k = 0.9 if ev.angleDelta().y() > 0 else 1 / 0.9
        self.distance = max(0.2, min(500.0, self.distance * k))
        self.update()

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key_F:
            self.frame_all()
            return
        super().keyPressEvent(ev)
