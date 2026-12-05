"""テスト用サンプルのパスと共通の補助。

環境変数 `MOTIONEDIT_SAMPLES_DIR` または未追跡の `tests/local_samples.py` で
ローカルの FBX サンプルを指定できる。サンプルがない環境では該当テストを自動スキップする。
"""
from __future__ import annotations

import glob
import hashlib
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT = os.path.join(ROOT, "test_output")

SAMPLES_DIR = os.environ.get("MOTIONEDIT_SAMPLES_DIR", "")
RGB_DIR = os.environ.get("MOTIONEDIT_RGB_DIR", SAMPLES_DIR)
MB_ASSET_DIR = os.environ.get("MOTIONEDIT_MB_ASSET_DIR", "")
MB_OUT_DIR = os.environ.get("MOTIONEDIT_MB_OUT_DIR", SAMPLES_DIR)
SOMA_DIR = os.environ.get("MOTIONEDIT_SOMA_DIR", SAMPLES_DIR)

WALK = os.path.join(RGB_DIR, "walk.fbx") if RGB_DIR else ""
RIGHT = os.path.join(RGB_DIR, "right.fbx") if RGB_DIR else ""
LEFT = os.path.join(RGB_DIR, "left.fbx") if RGB_DIR else ""
GUARD1 = os.path.join(RGB_DIR, "guard.fbx") if RGB_DIR else ""
AIR = os.path.join(RGB_DIR, "air.fbx") if RGB_DIR else ""
MB = os.path.join(MB_OUT_DIR, "soma_clip.fbx") if MB_OUT_DIR else ""
IDLE = os.path.join(RGB_DIR, "idle.fbx") if RGB_DIR else ""
SHOCHO1 = os.path.join(RGB_DIR, "alt_rig_1.fbx") if RGB_DIR else ""
SEINEN = os.path.join(RGB_DIR, "alt_rig_2.fbx") if RGB_DIR else ""
SOMA_WALK = os.path.join(SOMA_DIR, "walk_soma.fbx") if SOMA_DIR else ""
SOMA_IDLE = os.path.join(SOMA_DIR, "idle_soma.fbx") if SOMA_DIR else ""
JUMP_ATTACK = os.path.join(RGB_DIR, "jump_attack.fbx") if RGB_DIR else ""

try:
    from . import local_samples as _local  # type: ignore  # 未追跡のローカル設定(任意)
    for _name in (
        "RGB_DIR", "MB_ASSET_DIR", "MB_OUT_DIR", "SOMA_DIR",
        "WALK", "RIGHT", "LEFT", "GUARD1", "AIR", "MB", "IDLE",
        "SHOCHO1", "SEINEN", "SOMA_WALK", "SOMA_IDLE", "JUMP_ATTACK",
    ):
        if hasattr(_local, _name):
            globals()[_name] = getattr(_local, _name)
except ImportError:
    pass


def all_inputs() -> list[str]:
    files: list[str] = []
    for d in (RGB_DIR, MB_ASSET_DIR, MB_OUT_DIR):
        if d and os.path.isdir(d):
            files += sorted(glob.glob(os.path.join(d, "*.fbx")))
    return files


def sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def have(*paths: str) -> bool:
    return all(bool(p) and os.path.exists(p) for p in paths)


def need(*paths: str):
    return unittest.skipUnless(have(*paths), "サンプル FBX が配置されていません")


def out_dir(name: str) -> str:
    d = os.path.join(OUT_ROOT, name)
    os.makedirs(d, exist_ok=True)
    return d


# テスト開始時の入力ファイルの SHA-1(T30 で最後に比べる)
INITIAL_HASHES = {p: sha1(p) for p in all_inputs()}
