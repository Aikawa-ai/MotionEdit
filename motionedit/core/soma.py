"""SOMA 骨格の判定と、FBX ⇔ SOMA のローカル姿勢の変換(docs/design_timeline.md §7.2, §7.3)。純 numpy。

SOMA のローカル姿勢は float32[F, 77, 7] = 位置 xyz(m)+ クォータニオン xyzw(MotionBricks の wp.transform と同じ並び)。
MotionEdit の中のクォータニオンは wxyz なので、受け渡しのときだけ並べ替える。

確認済みの事実(§1.2): MotionBricks の書き出した FBX のワールド座標(自前 FK の結果)は SOMA のモデル空間と同じ
(Y 上・メートル)。違うのは関節の軸だけで、休止姿勢のワールド回転の差 O_j = Wf_restᵀ · Ws_ref が関節ごとの定数。
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

import numpy as np

from .motion import MotionClip, find_root_bone, fk
from .ops import rest_fk
from .rotation import euler_to_quat, mat_to_quat, quat_conj, quat_mul, quat_to_euler, quat_to_mat

SOMA_MODEL_JOINTS: tuple[str, ...] = (
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd",
    "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase",
)
SOMA_FPS = 30.0
REST_TOL_M = 1e-3          # 休止姿勢の関節位置の許容(1 mm)
SCALE_TOL = 1e-4


@dataclass(frozen=True, eq=False)
class SomaRef:
    """SOMA の基準骨格。ワーカーの 'skeleton' 命令で得る(§7.8)。"""
    names: tuple[str, ...]
    parents: tuple[int, ...]
    local_pos: np.ndarray          # float64[J,3] m
    local_quat: np.ndarray         # float64[J,4] (w,x,y,z)
    model: str = ""

    @classmethod
    def from_arrays(cls, names, parents, local7, model: str = "") -> "SomaRef":
        loc = np.asarray(local7, dtype=np.float64)
        q = np.concatenate([loc[:, 6:7], loc[:, 3:6]], axis=1)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        return cls(tuple(str(n) for n in names), tuple(int(p) for p in parents), loc[:, :3].copy(), q, str(model))

    @classmethod
    def load(cls, path: str) -> "SomaRef":
        with np.load(path, allow_pickle=False) as d:
            model = str(d["model"]) if "model" in d.files else ""
            return cls.from_arrays(d["names"], d["parents"], d["local"], model)

    def save(self, path: str) -> None:
        local = np.concatenate([self.local_pos, self.local_quat[:, 1:], self.local_quat[:, :1]], axis=1)
        tmp = path + ".tmp.npz"
        np.savez(tmp, names=np.array(self.names), parents=np.array(self.parents, dtype=np.int32),
                 local=local.astype(np.float32), model=np.array(self.model))
        os.replace(tmp, path)

    @property
    def n_joints(self) -> int:
        return len(self.names)

    def world(self) -> tuple[np.ndarray, np.ndarray]:
        """基準姿勢のワールド位置 [J,3] と回転 [J,3,3]。"""
        cached = self.__dict__.get("_world")
        if cached is not None:
            return cached
        R = quat_to_mat(self.local_quat)
        J = self.n_joints
        P = np.empty((J, 3))
        W = np.empty((J, 3, 3))
        for j, p in enumerate(self.parents):
            if p < 0:
                P[j], W[j] = self.local_pos[j], R[j]
            else:
                W[j] = W[p] @ R[j]
                P[j] = P[p] + W[p] @ self.local_pos[j]
        object.__setattr__(self, "_world", (P, W))
        return P, W


# ---------------------------------------------------------------- 判定(§7.2)

def soma_precheck(clip: MotionClip) -> str | None:
    """基準骨格なしでできる検査。問題があれば理由の文、なければ None。"""
    sk = clip.skeleton
    limbs = {sk.names[i] for i in sk.limb_indices()}
    missing = [n for n in SOMA_MODEL_JOINTS if n not in limbs]
    if missing:
        more = f" ほか {len(missing) - 5} 個" if len(missing) > 5 else ""
        return f"SOMA 骨格ではありません(ない関節: {', '.join(missing[:5])}{more})"
    ra = find_root_bone(clip)
    if ra < 0 or sk.names[ra] != "Hips":
        return "ルートが Hips ではありません"
    if sk.up_axis != 1 or sk.up_sign < 0:
        return "上方向が +Y ではありません"
    if abs(float(clip.fps) - SOMA_FPS) > 1e-6:
        return f"30 fps ではありません({clip.fps:g} fps。生成モデルは 30 fps)"
    return None


def _is_native_soma_bvh(clip: MotionClip, ref: SomaRef) -> bool:
    """SOMA 77 関節構造を持ち、休止回転が単位行列の BVH クリップかを判定する。"""
    if os.path.splitext(clip.source_path)[1].lower() != ".bvh":
        return False
    sk = clip.skeleton
    im = sk.index_map()
    if any(n not in im or sk.kinds[im[n]] != "LimbNode" for n in ref.names):
        return False
    idx = np.array([im[n] for n in ref.names], dtype=np.int64)
    Wr = _rest_world_rot(sk)[idx]
    return float(np.abs(Wr - np.eye(3, dtype=np.float64)).max()) < 1e-5


def soma_check(clip: MotionClip, ref: SomaRef) -> str | None:
    """基準骨格との照合まで含む検査。"""
    msg = soma_precheck(clip)
    if msg:
        return msg
    sk = clip.skeleton
    im = sk.index_map()
    for j, n in enumerate(ref.names):
        i = im.get(n)
        if i is None or sk.kinds[i] != "LimbNode":
            return "SOMA 骨格と関節・親子が一致しません"
        p = ref.parents[j]
        pi = int(sk.parents[i])
        if p < 0:
            if pi >= 0 and sk.kinds[pi] == "LimbNode":
                return "SOMA 骨格と関節・親子が一致しません"
        elif pi < 0 or sk.names[pi] != ref.names[p]:
            return "SOMA 骨格と関節・親子が一致しません"
    m = _map(clip, ref)
    if not _is_native_soma_bvh(clip, ref):
        Pf = rest_fk(sk)[m.idx] * m.sigma
        Pr, _ = ref.world()
        err = float(np.abs(Pf - Pr).max()) if len(Pf) else 0.0
        if err > REST_TOL_M:
            return f"休止姿勢が SOMA の基準姿勢と違います(最大 {err * 1000:.1f} mm)"
    if np.abs(clip.s[:, m.idx] - 1.0).max(initial=0.0) > SCALE_TOL:
        return "スケールのあるボーンは扱えません"
    root = im["Hips"]
    for a in sk.ancestors(root):     # カーブがあっても値が一定なら静止とみなす
        for arr, tol in ((clip.t, 1e-5), (clip.r, 1e-4), (clip.s, 1e-6)):
            if np.ptp(arr[:, a], axis=0).max(initial=0.0) > tol:
                return "ルートの祖先が動いています"
    return None


# ---------------------------------------------------------------- 変換(§7.3)

@dataclass(frozen=True, eq=False)
class _SomaMap:
    idx: np.ndarray        # int[J]  SOMA の関節 j → クリップのモデル番号
    O: np.ndarray          # float64[J,3,3]  FBX のボーンの軸 → SOMA の関節の軸
    sigma: float           # m / ファイルの単位


_MAPS: dict = {}


def _rest_world_rot(sk) -> np.ndarray:
    B = sk.n_bones
    W = np.empty((B, 3, 3))
    for i in range(B):
        q = euler_to_quat(sk.rest_r[i], sk.rot_order[i])
        g = quat_mul(quat_mul(sk.pre_q[i], q), quat_conj(sk.post_q[i]))
        p = int(sk.parents[i])
        W[i] = quat_to_mat(g) if p < 0 else W[p] @ quat_to_mat(g)
    return W


def _map(clip: MotionClip, ref: SomaRef) -> _SomaMap:
    sk = clip.skeleton
    key = (id(sk), id(ref))
    hit = _MAPS.get(key)
    if hit is not None and hit[0] is sk and hit[1] is ref:
        return hit[2]
    im = sk.index_map()
    idx = np.array([im[n] for n in ref.names], dtype=np.int64)
    Wr = _rest_world_rot(sk)
    if (os.path.splitext(clip.source_path)[1].lower() == ".bvh"
            and float(np.abs(Wr[idx] - np.eye(3, dtype=np.float64)).max()) < 1e-5):
        # SOMA BVH は PreRotation/rest_r が無く、各フレームの回転自体が USD と同じボーン軸系
        O = np.broadcast_to(np.eye(3, dtype=np.float64), (len(idx), 3, 3)).copy()
    else:
        _, Ws = ref.world()
        O = np.einsum("jba,jbc->jac", Wr[idx], Ws)
    m = _SomaMap(idx, O, float(sk.unit_scale) / 100.0)
    if len(_MAPS) > 64:
        _MAPS.clear()
    _MAPS[key] = (sk, ref, m)
    return m


def _frames(clip: MotionClip, frames) -> MotionClip:
    if frames is None:
        return clip
    f = np.asarray(frames, dtype=np.int64)
    return dataclasses.replace(clip, t=clip.t[f], r=clip.r[f], s=clip.s[f])


def soma_world_of_clip(clip: MotionClip, ref: SomaRef, frames=None) -> tuple[np.ndarray, np.ndarray]:
    """クリップの SOMA 関節のワールド位置 [F,J,3](m)と、SOMA の関節軸でのワールド回転 [F,J,3,3]。"""
    m = _map(clip, ref)
    P, W = fk(_frames(clip, frames))
    return P[:, m.idx] * m.sigma, np.einsum("fjab,jbc->fjac", W[:, m.idx], m.O)


def fbx_to_soma(clip: MotionClip, ref: SomaRef, frames=None) -> np.ndarray:
    """クリップ → SOMA のローカル姿勢 float32[F,J,7](位置 m + クォータニオン xyzw)。"""
    pw, Ws = soma_world_of_clip(clip, ref, frames)
    F, J = pw.shape[:2]
    out = np.empty((F, J, 7), np.float64)
    for j, p in enumerate(ref.parents):
        if p < 0:
            lp, lR = pw[:, j], Ws[:, j]
        else:
            lp = np.einsum("fba,fb->fa", Ws[:, p], pw[:, j] - pw[:, p])
            lR = np.einsum("fba,fbc->fac", Ws[:, p], Ws[:, j])
        q = mat_to_quat(lR)                       # wxyz
        if F > 1:                                 # 前のフレームと同じ半球に(見やすさのため。回転は同じ)
            for f in range(1, F):
                if np.dot(q[f], q[f - 1]) < 0:
                    q[f] = -q[f]
        out[:, j, :3] = lp
        out[:, j, 3:6] = q[:, 1:]
        out[:, j, 6] = q[:, 0]
    return out.astype(np.float32)


def soma_world(poses: np.ndarray, parents) -> tuple[np.ndarray, np.ndarray]:
    """SOMA のローカル姿勢 [F,J,7] → ワールド位置 [F,J,3] と回転 [F,J,3,3]。"""
    poses = np.asarray(poses, dtype=np.float64)
    F, J = poses.shape[:2]
    q = np.concatenate([poses[..., 6:7], poses[..., 3:6]], axis=-1)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    R = quat_to_mat(q)
    pw = np.empty((F, J, 3))
    Ws = np.empty((F, J, 3, 3))
    for j, p in enumerate(parents):
        if p < 0:
            pw[:, j], Ws[:, j] = poses[:, j, :3], R[:, j]
        else:
            Ws[:, j] = Ws[:, p] @ R[:, j]
            pw[:, j] = pw[:, p] + np.einsum("fab,fb->fa", Ws[:, p], poses[:, j, :3])
    return pw, Ws


def soma_to_clip(poses: np.ndarray, template: MotionClip, ref: SomaRef) -> MotionClip:
    """SOMA のローカル姿勢 → template の骨格のクリップ(77 個以外のモデルは休止姿勢の値)。"""
    sk = template.skeleton
    m = _map(template, ref)
    pw, Ws = soma_world(poses, ref.parents)
    G = pw.shape[0]
    Wf = np.einsum("fjab,jcb->fjac", Ws, m.O)            # Ws · Oᵀ
    t = np.repeat(sk.rest_t[None], G, 0).astype(np.float64)
    r = np.repeat(sk.rest_r[None], G, 0).astype(np.float64)
    s = np.repeat(sk.rest_s[None], G, 0).astype(np.float64)
    pos_of = {int(i): j for j, i in enumerate(m.idx)}
    P0 = W0 = None
    for j in range(len(ref.names)):
        i = int(m.idx[j])
        pi = int(sk.parents[i])
        if pi >= 0 and pi in pos_of:
            pj = pos_of[pi]
            Wp = Wf[:, pj]
            tp = pw[:, pj] / m.sigma
        else:
            if P0 is None:
                P0, W0 = fk(_frames(template, [0]))
            if pi >= 0:
                Wp = np.repeat(W0[:, pi], G, 0)
                tp = np.repeat(P0[:, pi], G, 0)
            else:
                Wp = np.repeat(np.eye(3)[None], G, 0)
                tp = np.zeros((G, 3))
        t[:, i] = np.einsum("fba,fb->fa", Wp, pw[:, j] / m.sigma - tp)
        g = mat_to_quat(np.einsum("fba,fbc->fac", Wp, Wf[:, j]))
        q = quat_mul(quat_mul(quat_conj(sk.pre_q[i])[None], g), sk.post_q[i][None])
        r[:, i] = quat_to_euler(q, sk.rot_order[i])
    out = template.copy()
    out.t, out.r, out.s = t, r, s
    out.animated = template.animated.copy()
    out.animated[m.idx, :2] = True          # 生成された T・R(テンプレートで静的だったチャンネルも)
    for e in out.extras:
        e.values = np.full(G, e.values[-1] if len(e.values) else 0.0)
    out.warnings = []
    out.loop = None
    return out
