"""MotionBricks の場所と、MotionEdit 側の作業フォルダ(docs/design_timeline.md §7.8)。

書き込みはすべて MotionEdit 側(%LOCALAPPDATA%\\MotionEdit\\mb\\、テストは MOTIONEDIT_MB_DATA)。
MotionBricks のフォルダは読むだけ。
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys

DEFAULT_MB_ROOT = ""
PLAN_GLOB = "mmm_v6_soma_{precision}-*.plan"
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")


def mb_root(setting: str | None = None) -> str:
    raw = os.environ.get("MOTIONEDIT_MB_ROOT") or setting or DEFAULT_MB_ROOT
    return os.path.abspath(raw) if raw else ""


def mb_python(root: str) -> str:
    return os.path.join(root, ".venv", "Scripts", "python.exe")


def data_dir() -> str:
    d = os.environ.get("MOTIONEDIT_MB_DATA")
    if not d:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        d = os.path.join(base, "MotionEdit", "mb")
    d = os.path.abspath(d)
    for sub in ("", "jobs", "warp-cache", "trt-cache"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    return d


def is_inside(path: str, root: str) -> bool:
    p = os.path.normcase(os.path.abspath(path))
    r = os.path.normcase(os.path.abspath(root))
    return p == r or p.startswith(r + os.sep)


def worker_command(root: str, *, engine: bool = True, precision: str = "fp32") -> list[str]:
    """ワーカーの起動コマンド。MOTIONEDIT_MB_WORKER(テストの偽ワーカーのスクリプト)があればそれを今の Python で動かす。"""
    cache = os.path.join(data_dir(), "trt-cache")
    fake = os.environ.get("MOTIONEDIT_MB_WORKER")
    if fake:
        cmd = [sys.executable, "-B", "-X", "utf8", fake, "--cache-dir", cache]
        extra = os.environ.get("MOTIONEDIT_MB_WORKER_ARGS", "")
        cmd += [a for a in extra.split(" ") if a]
    else:
        cmd = [mb_python(root), "-B", "-X", "utf8", WORKER_SCRIPT, "--cache-dir", cache, "--precision", precision]
    if not engine:
        cmd.append("--no-engine")
    return cmd


def worker_env() -> dict:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["WARP_CACHE_PATH"] = os.path.join(data_dir(), "warp-cache")
    env.pop("PYTHONPATH", None)
    return env


def worker_cwd() -> str:
    return os.path.join(data_dir(), "jobs")


def check_installation(root: str) -> str | None:
    """MotionBricks を起動できるか(起動はしない)。だめなら理由。"""
    if os.environ.get("MOTIONEDIT_MB_WORKER"):
        return None
    if not root:
        return "MotionBricks の場所が設定されていません(メニュー「生成 → MotionBricks の場所…」または環境変数 MOTIONEDIT_MB_ROOT で指定してください)"
    if not os.path.isdir(root):
        return f"MotionBricks が見つかりません(場所: {root})。設定で場所を指定してください"
    if not os.path.isfile(mb_python(root)):
        return f"MotionBricks の Python が見つかりません({mb_python(root)})"
    if is_inside(data_dir(), root):
        return "作業フォルダが MotionBricks のフォルダの中にあります"
    return None


# ---------------------------------------------------------------- TensorRT のプラン

def mb_plans(root: str, precision: str = "fp32") -> list[str]:
    return sorted(glob.glob(os.path.join(root, ".trt-cache", PLAN_GLOB.format(precision=precision))))


def local_plans(precision: str = "fp32") -> list[str]:
    return sorted(glob.glob(os.path.join(data_dir(), "trt-cache", PLAN_GLOB.format(precision=precision))))


def copy_plan(src_plan: str, progress=None) -> str:
    """MotionBricks 側のプラン(.plan と .json)を MotionEdit 側へコピーする(読むだけ)。コピー先の .plan を返す。"""
    dst_dir = os.path.join(data_dir(), "trt-cache")
    dst = os.path.join(dst_dir, os.path.basename(src_plan))
    js = os.path.splitext(src_plan)[0] + ".json"
    if os.path.isfile(js):
        shutil.copyfile(js, os.path.join(dst_dir, os.path.basename(js)))
    tmp = dst + ".copying"
    total = os.path.getsize(src_plan)
    done = 0
    with open(src_plan, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            b = fi.read(8 * 1024 * 1024)
            if not b:
                break
            fo.write(b)
            done += len(b)
            if progress is not None:
                progress(done / total if total else 1.0)
    os.replace(tmp, dst)
    return dst


# ---------------------------------------------------------------- SOMA の基準骨格の置き場所

def soma_ref_path() -> str:
    return os.path.join(data_dir(), "soma_ref.npz")


def soma_ref_stamp(ready: dict) -> dict:
    return {k: ready.get(k) for k in ("motionbricks", "model", "usd_size", "usd_mtime")}


def soma_ref_valid(ready: dict | None) -> bool:
    """保存済みの基準骨格が今の MotionBricks のものか(ready が None なら、あるかどうかだけ)。"""
    p = soma_ref_path()
    if not os.path.isfile(p):
        return False
    if ready is None:
        return True
    try:
        with open(p + ".json", encoding="utf-8") as f:
            return json.load(f) == soma_ref_stamp(ready)
    except (OSError, ValueError):
        return False


def write_soma_ref_stamp(ready: dict) -> None:
    with open(soma_ref_path() + ".json", "w", encoding="utf-8") as f:
        json.dump(soma_ref_stamp(ready), f)


# ---------------------------------------------------------------- SOMA のキャラクターメッシュ

EXTRACT_MESH_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extract_mesh.py")


def soma_usd_path(root: str) -> str:
    return os.path.join(root, "motionbricks", "assets", "human", "soma_base_skel_minimal_no_root.usd")


def soma_mesh_path() -> str:
    env_p = os.environ.get("MOTIONEDIT_SOMA_MESH")
    if env_p:
        return os.path.abspath(env_p)
    return os.path.join(data_dir(), "soma_mesh.npz")


def _mesh_cache_valid(path: str) -> bool:
    import zipfile
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return "bind_rot.npy" in zf.namelist()
    except Exception:  # noqa: BLE001
        return False


def extract_soma_mesh(root: str, *, force: bool = False, timeout: float = 30.0) -> str:
    """SOMA キャラクターメッシュのキャッシュを用意してパスを返す(MotionBricks フォルダには書かない)。"""
    import subprocess

    out = soma_mesh_path()
    if not force and os.path.isfile(out) and _mesh_cache_valid(out):
        return out
    usd = soma_usd_path(root)
    if not os.path.isfile(usd):
        raise FileNotFoundError(f"SOMA の USD が見つかりません: {usd}")
    py = mb_python(root)
    if not os.path.isfile(py):
        raise FileNotFoundError(f"MotionBricks の Python が見つかりません: {py}")
    if is_inside(out, root):
        raise ValueError("メッシュの保存先が MotionBricks のフォルダの中にあります")
    cmd = [py, "-B", "-X", "utf8", EXTRACT_MESH_SCRIPT, "--usd", usd, "--out", out]
    kw = {"cwd": worker_cwd(), "env": worker_env(), "capture_output": True, "text": True, "timeout": timeout}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cp = subprocess.run(cmd, **kw)
    if cp.returncode != 0 or not os.path.isfile(out):
        raise RuntimeError(f"SOMA メッシュの抽出に失敗しました: {(cp.stderr or cp.stdout).strip()}")
    return out
