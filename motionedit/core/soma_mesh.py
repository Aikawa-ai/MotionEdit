"""SOMA キャラクターメッシュの読み込みとスキニング行列の計算(純 numpy)。"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .motion import MotionClip
from .rotation import euler_to_quat, quat_conj, quat_mul, quat_to_mat


def _rest_world_rot(sk) -> np.ndarray:
    """休止姿勢のワールド回転行列 [B, 3, 3]。"""
    B = sk.n_bones
    W = np.empty((B, 3, 3), dtype=np.float64)
    for i in range(B):
        q = euler_to_quat(sk.rest_r[i], sk.rot_order[i])
        g = quat_mul(quat_mul(sk.pre_q[i], q), quat_conj(sk.post_q[i]))
        L = quat_to_mat(g)
        p = int(sk.parents[i])
        W[i] = L if p < 0 else (W[p] @ L)
    return W


@dataclass(frozen=True, eq=False)
class SomaMesh:
    """SOMA キャラクターのスキンメッシュ(Y 上・メートル単位)。"""
    names: tuple[str, ...]          # 77 関節名
    bind_pos: np.ndarray            # float32[77, 3] バインド姿勢のワールド位置(m)
    rest_to_bind: np.ndarray        # float32[77, 3, 3] W_s_rest @ R_bind^T
    vertices: np.ndarray            # float32[V, 3] バインド姿勢の頂点位置(m)
    normals: np.ndarray             # float32[V, 3] バインド姿勢の頂点法線
    indices: np.ndarray             # uint32[T, 3] 三角形インデックス
    joint_ids: np.ndarray           # int16[V, 4] 関節番号(0..76)
    joint_weights: np.ndarray       # float32[V, 4] 正規化済みウェイト
    bind_rot: np.ndarray | None = None   # float32[77, 3, 3] バインド姿勢のワールド回転 R_bind

    @classmethod
    def load(cls, path: str) -> "SomaMesh":
        with np.load(path, allow_pickle=False) as d:
            J = len(d["names"])
            r2b = (np.asarray(d["rest_to_bind"], dtype=np.float32) if "rest_to_bind" in d.files
                   else np.broadcast_to(np.eye(3, dtype=np.float32), (J, 3, 3)).copy())
            brot = np.asarray(d["bind_rot"], dtype=np.float32) if "bind_rot" in d.files else None
            return cls(
                names=tuple(str(n) for n in d["names"]),
                bind_pos=np.asarray(d["bind_pos"], dtype=np.float32),
                rest_to_bind=r2b,
                vertices=np.asarray(d["vertices"], dtype=np.float32),
                normals=np.asarray(d["normals"], dtype=np.float32),
                indices=np.asarray(d["indices"], dtype=np.uint32),
                joint_ids=np.asarray(d["joint_ids"], dtype=np.int16),
                joint_weights=np.asarray(d["joint_weights"], dtype=np.float32),
                bind_rot=brot,
            )

    @property
    def n_joints(self) -> int:
        return len(self.names)

    @property
    def n_verts(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_tris(self) -> int:
        return int(self.indices.shape[0])


def compute_skin_matrices(clip: MotionClip, mesh: SomaMesh, P: np.ndarray, W: np.ndarray) -> np.ndarray | None:
    """クリップの FK 結果 (P [F,B,3], W [F,B,3,3]) から SOMA スキニング行列 float32[F,J,4,4] を計算する。

    SOMA 骨格と一致しないクリップなら None を返す。
    P, W は表示座標系(Y 上・メートル単位)で渡す。
    """
    sk = clip.skeleton
    if sk.up_axis != 1 or sk.up_sign < 0:
        return None
    im = sk.index_map()
    idx = []
    for n in mesh.names:
        bi = im.get(n)
        if bi is None or sk.kinds[bi] != "LimbNode":
            return None
        idx.append(bi)
    idx_arr = np.asarray(idx, dtype=np.int32)
    W_rest = _rest_world_rot(sk)
    Wr = W_rest[idx_arr]                       # [J, 3, 3]
    Wf = W[:, idx_arr]                         # [F, J, 3, 3]
    Pf = P[:, idx_arr]                         # [F, J, 3]
    # 回転差分:
    # - SOMA BVH は PreRotation/rest_r が無く W_rest == I で、Wf 自体が USD と同じボーン軸系。
    #   そのため R_skin = W_f @ R_bind^T で直接スキニングする。
    # - SOMA FBX は W_rest に FBX の休止回転が入っているため R_skin = W_f @ W_rest^T @ (W_s_rest @ R_bind^T)。
    eye3 = np.eye(3, dtype=np.float64)
    is_bvh_native = (
        mesh.bind_rot is not None
        and os.path.splitext(clip.source_path)[1].lower() == ".bvh"
        and float(np.abs(Wr - eye3).max()) < 1e-5
    )
    if is_bvh_native:
        Rb = mesh.bind_rot.astype(np.float64)      # [J, 3, 3]
        R_skin = np.einsum("fjik,jlk->fjil", Wf, Rb)
    else:
        D = mesh.rest_to_bind.astype(np.float64)   # [J, 3, 3]
        Wr_D = np.einsum("jki,jkl->jil", Wr, D)    # W_rest^T @ D : [J, 3, 3]
        R_skin = np.einsum("fjik,jkl->fjil", Wf, Wr_D)
    # 並進: t_skin = P_f - R_skin @ bind_pos
    bp = mesh.bind_pos.astype(np.float64)      # [J, 3]
    t_skin = Pf - np.einsum("fjik,jk->fji", R_skin, bp)

    F, J = Pf.shape[0], len(idx)
    M = np.zeros((F, J, 4, 4), dtype=np.float32)
    M[:, :, :3, :3] = R_skin.astype(np.float32)
    M[:, :, :3, 3] = t_skin.astype(np.float32)
    M[:, :, 3, 3] = 1.0
    return M
