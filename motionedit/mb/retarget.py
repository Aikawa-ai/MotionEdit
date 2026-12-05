"""RGB MoCap(Mixamo 風) FBX → SOMA 骨格 FBX 変換の MotionEdit 側ラッパー。

変換済み FBX は `%LOCALAPPDATA%\\MotionEdit\\mb\\retarget\\` にキャッシュし、
元の FBX や MotionBricks のフォルダには一切書き込まない。
"""
from __future__ import annotations

import hashlib
import os
import subprocess

from . import paths

RETARGET_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "retarget_to_soma.py")


def retarget_cache_dir() -> str:
    d = os.path.join(paths.data_dir(), "retarget")
    os.makedirs(d, exist_ok=True)
    return d


def cached_soma_path(src_path: str) -> str:
    """入力ファイルのパス・サイズ・更新時刻から一意なキャッシュ出力先を決める。"""
    p = os.path.abspath(src_path)
    st = os.stat(p)
    sig = f"{os.path.normcase(p)}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
    h = hashlib.sha1(sig).hexdigest()[:10]
    stem = os.path.splitext(os.path.basename(p))[0]
    return os.path.join(retarget_cache_dir(), f"{stem}_{h}_SOMA.fbx")


def retarget_fbx_to_soma(src_path: str, root: str | None = None, *, out_path: str | None = None,
                         force: bool = False, timeout: float = 120.0) -> str:
    """RGB MoCap 等の FBX を SOMA 骨格 FBX へ変換し、出力パスを返す。"""
    src = os.path.abspath(src_path)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"入力ファイルが見つかりません: {src}")
    mb_root = paths.mb_root(root)
    err = paths.check_installation(mb_root)
    if err:
        raise RuntimeError(err)
    dst = os.path.abspath(out_path) if out_path else cached_soma_path(src)
    if paths.is_inside(dst, mb_root):
        raise ValueError("出力先が MotionBricks のフォルダの中にあります")
    if os.path.normcase(dst) == os.path.normcase(src):
        raise ValueError("入力ファイルと同じパスには書き出せません")
    if not force and os.path.isfile(dst):
        return dst

    py = paths.mb_python(mb_root)
    cmd = [py, "-B", "-X", "utf8", RETARGET_SCRIPT, "--input", src, "--output", dst]
    kw = {"cwd": paths.worker_cwd(), "env": paths.worker_env(), "capture_output": True, "text": True, "timeout": timeout}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cp = subprocess.run(cmd, **kw)
    if cp.returncode != 0 or not os.path.isfile(dst):
        detail = (cp.stderr or cp.stdout or "").strip()
        raise RuntimeError(f"SOMA 骨格への変換に失敗しました:\n{detail}")
    return dst
