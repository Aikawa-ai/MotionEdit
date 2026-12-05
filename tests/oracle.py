"""Blender オラクル(テスト専用)。設計書 §7.1。"""
from __future__ import annotations

import glob
import hashlib
import os
import subprocess

import numpy as np

from .samples import OUT_ROOT, ROOT


def blender_path() -> str | None:
    p = os.environ.get("BLENDER_PATH")
    if p and os.path.exists(p):
        return p
    cands = glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe")
    if not cands:
        return None

    def ver(c):
        v = os.path.basename(os.path.dirname(c)).split()[-1]
        try:
            return tuple(int(x) for x in v.split("."))
        except ValueError:
            return (0,)
    return max(cands, key=ver)


def available() -> bool:
    return blender_path() is not None


def blender_dump(fbx: str) -> dict:
    """FBX を Blender で読み、全フレームのボーンのワールド位置・回転を返す(キャッシュつき)。"""
    h = hashlib.sha1()
    with open(fbx, "rb") as f:
        h.update(f.read())
    with open(os.path.join(ROOT, "tools", "blender_dump.py"), "rb") as f:
        h.update(f.read())  # ダンプの中身が変わったらキャッシュを使わない
    key = h.hexdigest()
    cache = os.path.join(OUT_ROOT, "_cache")
    os.makedirs(cache, exist_ok=True)
    npz = os.path.join(cache, key + ".npz")
    if not os.path.exists(npz):
        exe = blender_path()
        if exe is None:
            raise RuntimeError("Blender がありません")
        script = os.path.join(ROOT, "tools", "blender_dump.py")
        r = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python", script,
                            "--", fbx, npz], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=600)
        if r.returncode != 0 or "DUMP_OK" not in r.stdout:
            raise RuntimeError(f"Blender のインポートに失敗: {fbx}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    d = np.load(npz)
    return {k: d[k] for k in d.files}


def fbx_to_blender(p: np.ndarray) -> np.ndarray:
    """FBX(Y-up)の位置を Blender 座標(Z-up)へ。"""
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def common(a_names, b_names):
    a_names, b_names = list(a_names), list(b_names)
    names = [n for n in a_names if n in b_names]
    return names, [a_names.index(n) for n in names], [b_names.index(n) for n in names]


def rot_angle_deg(ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
    """2 つの回転行列の間の角度(度)。

    arccos((trace-1)/2) は 0 付近で条件が悪く、同じ行列でも 0.02° ほど返すことがあるので、
    弦の長さから求める: θ = 2·asin(‖Ra − Rb‖_F / (2√2))。
    """
    d = np.linalg.norm(np.asarray(ra) - np.asarray(rb), axis=(-2, -1)) / (2 * np.sqrt(2))
    return np.degrees(2 * np.arcsin(np.clip(d, 0, 1)))


def normalize_columns(m: np.ndarray) -> np.ndarray:
    """スケールを含む線形部分(FK の W)から回転だけを取り出す(列を正規化)。"""
    return m / np.linalg.norm(m, axis=-2, keepdims=True)
