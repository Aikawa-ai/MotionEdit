"""第 3 版 第 2 段(MotionBricks)のテストの共通の補助。

- 基準骨格の写し: test_output/soma_ref_fixture.npz(本物のワーカーで 1 回取ったもの)。なければ need_ref で飛ばす。
- 偽ワーカー: tests/fake_mb_worker.py。fake_env() で環境変数を入れる(作業フォルダは test_output の下)。
- 本物の MotionBricks: need_mb(.venv があるとき)。GPU は ready の engine を見る(need_gpu はテストの中で)。
"""
from __future__ import annotations

import os
import shutil
import unittest

import numpy as np

from .samples import OUT_ROOT, ROOT, out_dir

REF_FIXTURE = os.path.join(OUT_ROOT, "soma_ref_fixture.npz")
FAKE_WORKER = os.path.join(ROOT, "tests", "fake_mb_worker.py")
MB_ROOT = os.environ.get("MOTIONEDIT_MB_ROOT", "")
try:
    from . import local_samples as _local  # type: ignore
    if not MB_ROOT and hasattr(_local, "MB_ROOT"):
        MB_ROOT = _local.MB_ROOT
except ImportError:
    pass
MB_PY = os.path.join(MB_ROOT, ".venv", "Scripts", "python.exe") if MB_ROOT else ""

_ENV_KEYS = ("MOTIONEDIT_MB_DATA", "MOTIONEDIT_MB_WORKER", "MOTIONEDIT_MB_WORKER_ARGS", "MOTIONEDIT_FAKE_REF",
             "MOTIONEDIT_MB_ROOT")


def have_ref() -> bool:
    return os.path.isfile(REF_FIXTURE)


def need_ref(f):
    return unittest.skipUnless(have_ref(), "基準骨格の写し(test_output/soma_ref_fixture.npz)がありません")(f)


def have_mb() -> bool:
    return os.path.isfile(MB_PY)


def need_mb(f):
    return unittest.skipUnless(have_mb(), "MotionBricks の .venv がありません")(f)


def ref():
    from motionedit.core.soma import SomaRef
    return SomaRef.load(REF_FIXTURE)


class EnvPatch:
    """環境変数を一時的に変える(with で使う)。"""

    def __init__(self, **kv):
        self.kv = kv
        self.old: dict = {}

    def __enter__(self):
        for k in set(_ENV_KEYS) | set(self.kv):
            self.old[k] = os.environ.get(k)
            os.environ.pop(k, None)
        for k, v in self.kv.items():
            if v is not None:
                os.environ[k] = v
        return self

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def fake_env(name: str, args: str = "", with_ref: bool = True) -> EnvPatch:
    """偽ワーカーで動かす環境。作業フォルダは test_output/<name>/mb(毎回空から)。"""
    d = os.path.join(out_dir(name), "mb")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    if with_ref and have_ref():
        shutil.copyfile(REF_FIXTURE, os.path.join(d, "soma_ref.npz"))
    return EnvPatch(MOTIONEDIT_MB_DATA=d, MOTIONEDIT_MB_WORKER=FAKE_WORKER, MOTIONEDIT_MB_WORKER_ARGS=args or None,
                    MOTIONEDIT_FAKE_REF=REF_FIXTURE)


def real_env(name: str) -> EnvPatch:
    """本物の MotionBricks で動かす環境。作業フォルダは test_output/<name>/mb(プランのコピーは残す)。"""
    d = os.path.join(out_dir(name), "mb")
    os.makedirs(d, exist_ok=True)
    return EnvPatch(MOTIONEDIT_MB_DATA=d, MOTIONEDIT_MB_ROOT=MB_ROOT)


def fake_result(req, meta=None):
    """偽の生成結果: context の最後から target の最初へ、V フレームの線形補間(クォータニオンは正規化)。"""
    from motionedit.core.gen import GenResult
    V = req.frames
    a = req.context[-1].astype(np.float64)
    b = req.target[0].astype(np.float64)
    qb = b[:, 3:].copy()
    flip = (a[:, 3:] * qb).sum(-1) < 0
    qb[flip] *= -1
    b = np.concatenate([b[:, :3], qb], 1)
    w = np.linspace(0.0, 1.0, V)[:, None, None]
    p = (1 - w) * a[None] + w * b[None]
    p[..., 3:] /= np.linalg.norm(p[..., 3:], axis=-1, keepdims=True)
    return GenResult(req, p.astype(np.float32), np.zeros((V, 4), np.float32), dict(meta or {"fake": True}))


# ---------------------------------------------------------------- T76: MotionBricks のフォルダの一覧
MB_WATCH = (".trt-cache", "motionbricks", "app", "tools", "output", os.path.join("assets", "motions"))


def mb_snapshot() -> dict:
    """MotionBricks の直下のファイルと、見張るフォルダ以下の全ファイルの (サイズ, 更新時刻)。"""
    snap: dict = {}
    if not os.path.isdir(MB_ROOT):
        return snap
    for fn in os.listdir(MB_ROOT):
        p = os.path.join(MB_ROOT, fn)
        if os.path.isfile(p):
            st = os.stat(p)
            snap[fn] = (st.st_size, st.st_mtime_ns)
        else:
            snap[fn + os.sep] = None        # 直下の新しいフォルダ(jobs\ や warp-cache\ など)にも気づく(監査4 A10)
    # .venv は重いので、site-packages の .pyc の数だけ(-B で動かしているので増えないはず)
    sp = os.path.join(MB_ROOT, ".venv", "Lib", "site-packages")
    n = 0
    for dp, _dns, fns in os.walk(sp):
        n += sum(1 for f in fns if f.endswith(".pyc"))
    snap[".venv pyc count"] = n
    for sub in MB_WATCH:
        base = os.path.join(MB_ROOT, sub)
        for dp, dns, fns in os.walk(base):
            for d in dns:
                snap[os.path.relpath(os.path.join(dp, d), MB_ROOT) + os.sep] = None   # 新しいフォルダ(__pycache__ など)も見る
            for fn in fns:
                p = os.path.join(dp, fn)
                st = os.stat(p)
                snap[os.path.relpath(p, MB_ROOT)] = (st.st_size, st.st_mtime_ns)
    return snap


# テストの読み込み時(どのテストよりも前)に一覧を取る。T76 が最後に比べる
MB_INITIAL = mb_snapshot()
