"""MotionBricks の USD から SOMA キャラクターのスキンメッシュを抽出し npz に保存する。

MotionBricks の .venv の Python(-B)で実行する。motionedit は import しない。
MotionBricks のフォルダは読むだけで、出力は呼び出し側が指定する MotionEdit 側のパスに書く。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def extract(usd_path: str, out_path: str) -> None:
    from pxr import Usd, UsdGeom, UsdSkel

    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise RuntimeError(f"USD を開けません: {usd_path}")
    unit_scale = float(UsdGeom.GetStageMetersPerUnit(stage) or 0.01)

    skel_prim = None
    mesh_prim = None
    for p in stage.Traverse():
        if skel_prim is None and p.IsA(UsdSkel.Skeleton):
            skel_prim = p
        if mesh_prim is None and p.IsA(UsdGeom.Mesh):
            mesh_prim = p
    if skel_prim is None or mesh_prim is None:
        raise RuntimeError("USD に SOMA の骨格またはメッシュが見つかりません")

    skel = UsdSkel.Skeleton(skel_prim)
    sk_joints = [str(j) for j in skel.GetJointsAttr().Get()]
    names = [j.split("/")[-1] for j in sk_joints]
    sk_map = {j: i for i, j in enumerate(sk_joints)}
    sk_base = {n: i for i, n in enumerate(names)}

    bind_mats = np.asarray(skel.GetBindTransformsAttr().Get(), dtype=np.float64)
    # USD の行ベクトル規約: 並進は row 3 (cm → m)、列ベクトル回転は M[:3, :3].T
    bind_pos = (bind_mats[:, 3, :3] * unit_scale).astype(np.float32)
    R_bind = np.transpose(bind_mats[:, :3, :3], (0, 2, 1))

    # USD の restTransforms(T-pose、FBX の休止姿勢と一致)を FK してワールド回転 W_s_rest を求める
    rest_mats = np.asarray(skel.GetRestTransformsAttr().Get(), dtype=np.float64)
    topo = UsdSkel.Topology(sk_joints)
    w_rest = np.zeros_like(rest_mats)
    for i in range(len(sk_joints)):
        p = topo.GetParent(i)
        w_rest[i] = rest_mats[i] if p < 0 else (rest_mats[i] @ w_rest[p])
    W_s_rest = np.transpose(w_rest[:, :3, :3], (0, 2, 1))
    # T-pose(rest) → A-pose(bind) の回転差 D_j = W_s_rest @ R_bind^T
    rest_to_bind = np.einsum("jik,jlk->jil", W_s_rest, R_bind).astype(np.float32)

    mesh = UsdGeom.Mesh(mesh_prim)
    verts = (np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64) * unit_scale).astype(np.float32)
    fvc = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    fvi = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)

    # ファン分割で三角形化(クワッドなら 2 三角形)
    if np.all(fvc == 4):
        q = fvi.reshape(-1, 4)
        tris = np.empty((len(q) * 2, 3), dtype=np.uint32)
        tris[0::2] = q[:, [0, 1, 2]]
        tris[1::2] = q[:, [0, 2, 3]]
    elif np.all(fvc == 3):
        tris = fvi.reshape(-1, 3).astype(np.uint32)
    else:
        tri_list = []
        off = 0
        for c in fvc:
            v0 = int(fvi[off])
            for i in range(1, int(c) - 1):
                tri_list.append((v0, int(fvi[off + i]), int(fvi[off + i + 1])))
            off += int(c)
        tris = np.asarray(tri_list, dtype=np.uint32)

    # 頂点法線(面積重み付き平均)
    v0 = verts[tris[:, 0]].astype(np.float64)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    norms = np.zeros((len(verts), 3), dtype=np.float64)
    np.add.at(norms, tris[:, 0], fn)
    np.add.at(norms, tris[:, 1], fn)
    np.add.at(norms, tris[:, 2], fn)
    nl = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = np.where(nl > 1e-12, norms / np.maximum(nl, 1e-12), np.array([0.0, 1.0, 0.0])).astype(np.float32)

    # スキンウェイト(メッシュ側のジョイント表 → 骨格の 0..76 へ写像し、上位 4 インフルエンスを正規化)
    binding = UsdSkel.BindingAPI(mesh_prim)
    m_joints_attr = binding.GetJointsAttr().Get()
    if m_joints_attr:
        m_joints = [str(j) for j in m_joints_attr]
        remap = np.array([sk_map[j] if j in sk_map else sk_base[j.split("/")[-1]] for j in m_joints], dtype=np.int32)
    else:
        remap = np.arange(len(sk_joints), dtype=np.int32)

    ji_pv = binding.GetJointIndicesPrimvar()
    jw_pv = binding.GetJointWeightsPrimvar()
    es = int(ji_pv.GetElementSize())
    ji = np.asarray(ji_pv.Get(), dtype=np.int32).reshape(len(verts), es)
    jw = np.asarray(jw_pv.Get(), dtype=np.float32).reshape(len(verts), es)
    ji = remap[np.clip(ji, 0, len(remap) - 1)]

    if es > 4:
        order = np.argsort(-jw, axis=1)[:, :4]
        rows = np.arange(len(verts))[:, None]
        ji4 = ji[rows, order].astype(np.int16)
        jw4 = np.maximum(jw[rows, order], 0.0).astype(np.float32)
    else:
        ji4 = np.zeros((len(verts), 4), dtype=np.int16)
        jw4 = np.zeros((len(verts), 4), dtype=np.float32)
        ji4[:, :es] = ji
        jw4[:, :es] = np.maximum(jw, 0.0)
    wsum = jw4.sum(axis=1, keepdims=True)
    jw4 = np.where(wsum > 1e-8, jw4 / np.maximum(wsum, 1e-8), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        names=np.array(names),
        bind_pos=bind_pos,
        bind_rot=R_bind.astype(np.float32),
        rest_to_bind=rest_to_bind,
        vertices=verts,
        normals=norms,
        indices=tris,
        joint_ids=ji4,
        joint_weights=jw4,
    )
    os.replace(tmp, out_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    extract(a.usd, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
