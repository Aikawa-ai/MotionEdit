"""SOMA キャラクターの OpenGL GPU スキニング描画(PySide6 標準の QtOpenGL のみ)。"""
from __future__ import annotations

import ctypes
import math

import numpy as np
from PySide6.QtGui import QMatrix4x4, QSurfaceFormat, QVector3D
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFunctions_3_3_Compatibility,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVersionFunctionsFactory,
    QOpenGLVersionProfile,
)

from ..core.soma_mesh import SomaMesh

MAX_BONES = 80

_VERT_SRC = f"""#version 130
in vec3 a_pos;
in vec3 a_norm;
in vec4 a_jids;
in vec4 a_jw;

uniform mat4 u_mvp;
uniform vec4 u_bones[{MAX_BONES * 3}];

out vec3 v_world_pos;
out vec3 v_world_norm;

vec3 skinPos(int j, vec4 p) {{
    int k = j * 3;
    return vec3(dot(u_bones[k], p), dot(u_bones[k + 1], p), dot(u_bones[k + 2], p));
}}

vec3 skinNorm(int j, vec3 n) {{
    int k = j * 3;
    return vec3(dot(u_bones[k].xyz, n), dot(u_bones[k + 1].xyz, n), dot(u_bones[k + 2].xyz, n));
}}

void main() {{
    int j0 = int(a_jids.x + 0.5);
    int j1 = int(a_jids.y + 0.5);
    int j2 = int(a_jids.z + 0.5);
    int j3 = int(a_jids.w + 0.5);
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 wp = a_jw.x * skinPos(j0, p4)
            + a_jw.y * skinPos(j1, p4)
            + a_jw.z * skinPos(j2, p4)
            + a_jw.w * skinPos(j3, p4);
    vec3 wn = normalize(
              a_jw.x * skinNorm(j0, a_norm)
            + a_jw.y * skinNorm(j1, a_norm)
            + a_jw.z * skinNorm(j2, a_norm)
            + a_jw.w * skinNorm(j3, a_norm));
    v_world_pos = wp;
    v_world_norm = wn;
    gl_Position = u_mvp * vec4(wp, 1.0);
}}
"""

_FRAG_SRC = """#version 130
in vec3 v_world_pos;
in vec3 v_world_norm;

uniform vec3 u_eye;
uniform float u_alpha;

out vec4 fragColor;

void main() {
    vec3 N = normalize(v_world_norm);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(u_eye - v_world_pos);

    // 3 点スタジオライト + 半球アンビエント
    vec3 L1 = normalize(vec3(0.55, 0.80, 0.60));
    vec3 L2 = normalize(vec3(-0.70, 0.30, -0.45));
    float d1 = max(dot(N, L1), 0.0);
    float d2 = max(dot(N, L2), 0.0);
    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.5);

    vec3 hemi = mix(vec3(0.22, 0.22, 0.26), vec3(0.36, 0.40, 0.48), N.y * 0.5 + 0.5);
    vec3 base = vec3(0.76, 0.79, 0.85);
    vec3 lit = base * (hemi + 0.72 * d1 + 0.24 * d2) + vec3(0.18, 0.22, 0.28) * rim;
    fragColor = vec4(clamp(lit, 0.0, 1.0), u_alpha);
}
"""

_GL_DEPTH_TEST = 0x0B71
_GL_DEPTH_BUFFER_BIT = 0x00000100
_GL_TRIANGLES = 0x0004
_GL_UNSIGNED_INT = 0x1405
_GL_FLOAT = 0x1406
_GL_BLEND = 0x0BE2
_GL_SRC_ALPHA = 0x0302
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_CULL_FACE = 0x0B44


class SomaGLRenderer:
    """SOMA スキンメッシュを OpenGL シェーダーで描画する。"""

    def __init__(self) -> None:
        self.ready = False
        self.error = ""
        self._gl = None
        self._prog: QOpenGLShaderProgram | None = None
        self._vbo: QOpenGLBuffer | None = None
        self._ebo: QOpenGLBuffer | None = None
        self._n_indices = 0
        self._mesh_id: int | None = None
        self._loc_pos = -1
        self._loc_norm = -1
        self._loc_jids = -1
        self._loc_jw = -1
        self._loc_mvp = -1
        self._loc_eye = -1
        self._loc_alpha = -1
        self._loc_bones = -1

    def initialize(self, ctx) -> bool:
        try:
            prof = QOpenGLVersionProfile()
            prof.setVersion(3, 3)
            prof.setProfile(QSurfaceFormat.CompatibilityProfile)
            gl = QOpenGLVersionFunctionsFactory.get(prof, ctx)
            if gl is None:
                gl = QOpenGLFunctions_3_3_Compatibility()
            if not gl.initializeOpenGLFunctions():
                self.error = "OpenGL 関数の初期化に失敗しました"
                return False
            prog = QOpenGLShaderProgram()
            if not prog.addShaderFromSourceCode(QOpenGLShader.Vertex, _VERT_SRC):
                self.error = f"頂点シェーダー: {prog.log()}"
                return False
            if not prog.addShaderFromSourceCode(QOpenGLShader.Fragment, _FRAG_SRC):
                self.error = f"フラグメントシェーダー: {prog.log()}"
                return False
            if not prog.link():
                self.error = f"シェーダーリンク: {prog.log()}"
                return False
            self._gl = gl
            self._prog = prog
            self._loc_pos = prog.attributeLocation("a_pos")
            self._loc_norm = prog.attributeLocation("a_norm")
            self._loc_jids = prog.attributeLocation("a_jids")
            self._loc_jw = prog.attributeLocation("a_jw")
            self._loc_mvp = prog.uniformLocation("u_mvp")
            self._loc_eye = prog.uniformLocation("u_eye")
            self._loc_alpha = prog.uniformLocation("u_alpha")
            self._loc_bones = prog.uniformLocation("u_bones")
            self.ready = True
            return True
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
            self.ready = False
            return False

    def upload_mesh(self, mesh: SomaMesh) -> None:
        if not self.ready or self._mesh_id == id(mesh):
            return
        self._release_buffers()
        # インデックス展開して glDrawArrays で描画(ポインタ引数不要で PySide6 で完全安定)
        idx = mesh.indices.ravel()
        n_v = int(idx.size)
        inter = np.empty((n_v, 14), dtype=np.float32)
        inter[:, 0:3] = mesh.vertices[idx]
        inter[:, 3:6] = mesh.normals[idx]
        inter[:, 6:10] = mesh.joint_ids[idx].astype(np.float32)
        inter[:, 10:14] = mesh.joint_weights[idx]
        vbytes = np.ascontiguousarray(inter).tobytes()

        vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        vbo.create()
        vbo.bind()
        vbo.allocate(vbytes, len(vbytes))
        vbo.release()

        self._vbo = vbo
        self._n_indices = n_v
        self._mesh_id = id(mesh)

    def draw(self, width: int, height: int, eye: np.ndarray, target: np.ndarray, up: np.ndarray,
             skin_mats: np.ndarray, alpha: float = 1.0) -> None:
        if not self.ready or self._vbo is None or self._n_indices == 0:
            return
        gl = self._gl
        prog = self._prog
        aspect = max(width, 1) / max(height, 1)
        proj = QMatrix4x4()
        proj.perspective(45.0, aspect, 0.05, 500.0)
        view = QMatrix4x4()
        view.lookAt(
            QVector3D(float(eye[0]), float(eye[1]), float(eye[2])),
            QVector3D(float(target[0]), float(target[1]), float(target[2])),
            QVector3D(float(up[0]), float(up[1]), float(up[2])),
        )
        mvp = proj * view

        gl.glEnable(_GL_DEPTH_TEST)
        gl.glDepthMask(True)
        gl.glDisable(_GL_CULL_FACE)
        gl.glClear(_GL_DEPTH_BUFFER_BIT)
        if alpha < 0.999:
            gl.glEnable(_GL_BLEND)
            gl.glBlendFunc(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA)
        else:
            gl.glDisable(_GL_BLEND)

        prog.bind()
        prog.setUniformValue(self._loc_mvp, mvp)
        prog.setUniformValue(self._loc_eye, QVector3D(float(eye[0]), float(eye[1]), float(eye[2])))
        prog.setUniformValue1f(self._loc_alpha, float(alpha))

        n_bones = min(skin_mats.shape[0], MAX_BONES)
        # 3x4 行優先行列を vec4 配列として渡す(PySide6 公式 API)
        if self._loc_bones >= 0:
            vals = np.ascontiguousarray(skin_mats[:n_bones, :3, :], dtype=np.float32).ravel()
            prog.setUniformValueArray(self._loc_bones, vals, n_bones * 3, 4)

        stride = 14 * 4
        self._vbo.bind()
        for loc, comps, off in (
            (self._loc_pos, 3, 0),
            (self._loc_norm, 3, 12),
            (self._loc_jids, 4, 24),
            (self._loc_jw, 4, 40),
        ):
            if loc >= 0:
                prog.enableAttributeArray(loc)
                prog.setAttributeBuffer(loc, _GL_FLOAT, off, comps, stride)

        gl.glDrawArrays(_GL_TRIANGLES, 0, self._n_indices)

        for loc in (self._loc_pos, self._loc_norm, self._loc_jids, self._loc_jw):
            if loc >= 0:
                prog.disableAttributeArray(loc)
        self._vbo.release()
        prog.release()
        gl.glDisable(_GL_DEPTH_TEST)
        gl.glDisable(_GL_BLEND)

    def _release_buffers(self) -> None:
        if self._vbo is not None:
            self._vbo.destroy()
            self._vbo = None
        if self._ebo is not None:
            self._ebo.destroy()
            self._ebo = None
        self._n_indices = 0
        self._mesh_id = None

    def cleanup(self) -> None:
        self._release_buffers()
        self._prog = None
        self._gl = None
        self.ready = False
