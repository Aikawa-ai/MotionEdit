"""MotionBricks の生成ワーカー(docs/design_timeline.md §7.8)。

MotionBricks の .venv の Python で常駐させる。motionedit パッケージは import しない
(標準ライブラリ・numpy・warp・motionbricks だけ)。

約束: 標準入力に 1 行 1 JSON の命令、標準出力に 1 行 1 JSON の出来事。大きいデータは npz ファイル。
ライブラリの print が約束に混ざらないよう、起動直後に sys.stdout を標準エラーへ向ける。

MotionBricks のフォルダに書かないための守り:
- 起動は `python -B`(.pyc を書かない)。作業フォルダとキャッシュは呼び出し側(MotionEdit 側)が決める。
- --cache-dir は絶対パスで、motionbricks パッケージのあるフォルダの配下ではないこと(配下なら CACHE_IN_MB)。
- 保存系の関数(save_fbx など)は呼ばない。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback

PROTOCOL = 1
_OUT = sys.stdout
sys.stdout = sys.stderr          # ライブラリの出力は標準エラーへ
_LOCK = threading.Lock()


def emit(**ev) -> None:
    line = json.dumps(ev, ensure_ascii=False)
    with _LOCK:
        _OUT.write(line + "\n")
        _OUT.flush()


class WorkerError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _heartbeat(stage: str, stop: threading.Event) -> None:
    t0 = time.perf_counter()
    while not stop.wait(1.0):
        emit(event="status", stage=stage, fraction=-1.0, elapsed=round(time.perf_counter() - t0, 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--precision", default="fp32", choices=("fp32", "fp16"))
    ap.add_argument("--no-engine", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    emit(event="status", stage="import", fraction=0.0)
    try:
        import numpy as np
        import warp as wp

        import motionbricks
        from motionbricks.io.usd import load_skeleton_from_usd
        from motionbricks.io.utils import SOMA_SKELETON_PRIM_PATH, get_asset_file
        from motionbricks.model.config import MotionBricksInferenceConfig
        from motionbricks.model.soma.contract import SOMA_N1_FP16_ONNX_PATH, SOMA_N1_FP32_ONNX_PATH
    except Exception as e:  # noqa: BLE001
        emit(event="error", id=None, code="INTERNAL", message=f"import に失敗しました: {e}")
        return 1

    cache_dir = os.path.abspath(a.cache_dir)
    mb_root = os.path.dirname(os.path.dirname(os.path.abspath(motionbricks.__file__)))
    if not os.path.isabs(a.cache_dir) or os.path.normcase(cache_dir).startswith(os.path.normcase(mb_root) + os.sep) \
            or os.path.normcase(cache_dir) == os.path.normcase(mb_root):
        emit(event="error", id=None, code="CACHE_IN_MB",
             message=f"キャッシュの場所が MotionBricks のフォルダの中です: {cache_dir}")
        return 2

    try:
        wp.config.log_level = wp.LOG_WARNING
    except Exception:  # noqa: BLE001
        wp.config.quiet = True
    wp.init()
    emit(event="status", stage="skeleton", fraction=0.0)
    usd = get_asset_file("human", "soma_base_skel_minimal_no_root.usd")
    engine = None
    device = "cpu"
    if not a.no_engine:
        try:
            wp.set_device("cuda:0")
        except Exception as e:  # noqa: BLE001
            emit(event="error", id=None, code="NO_CUDA", message=f"CUDA の機器が使えません: {e}")
            return 3
    skeleton = load_skeleton_from_usd(usd, SOMA_SKELETON_PRIM_PATH)
    names = [str(n) for n in skeleton.joint_names]
    parents = [int(skeleton.joint_parent(j)) for j in range(skeleton.num_joints)]
    ref_local = np.asarray(skeleton.reference_local_transforms.numpy(), dtype=np.float32)
    onnx = SOMA_N1_FP32_ONNX_PATH if a.precision == "fp32" else SOMA_N1_FP16_ONNX_PATH
    model = os.path.splitext(os.path.basename(str(onnx)))[0]
    trt_version = ""
    if not a.no_engine:
        from motionbricks.model.soma.engine import MotionBricksSOMAEngine
        try:
            import tensorrt
            trt_version = str(tensorrt.__version__)
        except Exception:  # noqa: BLE001
            trt_version = "?"
        os.makedirs(cache_dir, exist_ok=True)
        stop = threading.Event()
        hb = threading.Thread(target=_heartbeat, args=("engine", stop), daemon=True)
        hb.start()
        try:
            engine = MotionBricksSOMAEngine(onnx, cache_dir=cache_dir, logger_severity="WARNING")
        except Exception as e:  # noqa: BLE001
            stop.set()
            msg = f"{type(e).__name__}: {e}"
            emit(event="error", id=None, code="BUILD" if "build" in msg.lower() else "TRT", message=msg)
            return 4
        stop.set()
        device = str(engine.device.name) if hasattr(engine.device, "name") else str(engine.device)
    emit(event="ready", protocol=PROTOCOL, motionbricks=str(getattr(motionbricks, "__version__", "?")),
         model=model, tensorrt=trt_version, device=device, engine=engine is not None,
         startup_s=round(time.perf_counter() - t0, 3), usd=str(usd),
         usd_size=os.path.getsize(usd), usd_mtime=os.path.getmtime(usd))

    bufs = {}

    def buffers():
        if not bufs:
            with wp.ScopedStream(engine.stream):
                bufs["context"] = engine.create_input(skeleton)
                bufs["target"] = engine.create_input(skeleton)
                bufs["output"] = engine.create_output(skeleton)
        return bufs

    def do_generate(cmd: dict) -> dict:
        if engine is None:
            raise WorkerError("NO_CUDA", "生成エンジンを起動していません(--no-engine)")
        try:
            with np.load(cmd["request"], allow_pickle=False) as req:
                ctx = np.asarray(req["context"], dtype=np.float32)
                tgt = np.asarray(req["target"], dtype=np.float32)
                K = int(req["tokens"])
                heading = tuple(float(v) for v in np.asarray(req["heading"], dtype=np.float64).reshape(2))
                rnames = [str(n) for n in req["names"]]
        except Exception as e:  # noqa: BLE001
            raise WorkerError("BAD_REQUEST", f"要求を読めません: {e}") from e
        J = len(names)
        if rnames != names:
            raise WorkerError("BAD_REQUEST", "関節の名前・並びが SOMA の基準と違います")
        if ctx.shape != (4, J, 7) or tgt.ndim != 3 or not (1 <= tgt.shape[0] <= 4) or tgt.shape[1:] != (J, 7):
            raise WorkerError("BAD_REQUEST", f"形が不正です: context {ctx.shape}, target {tgt.shape}")
        if not (np.isfinite(ctx).all() and np.isfinite(tgt).all()):
            raise WorkerError("BAD_REQUEST", "値に非有限が含まれています")
        if not (6 <= K <= 16):
            raise WorkerError("BAD_REQUEST", f"トークン数 {K} は 6〜16 にしてください")
        b = buffers()
        t = time.perf_counter()
        try:
            with wp.ScopedStream(engine.stream):
                b["context"].update_from_poses(wp.array(ctx, dtype=wp.transform, device=engine.device),
                                               stream=engine.stream)
                b["target"].update_from_poses(wp.array(tgt, dtype=wp.transform, device=engine.device),
                                              stream=engine.stream)
                engine.generate_animation(b["context"], b["target"], b["output"],
                                          config=MotionBricksInferenceConfig(allowed_token_counts=(K,),
                                                                             heading_alignment=heading))
                V = int(b["output"].num_frames)
                poses = np.array(b["output"].poses[:V].numpy(), dtype=np.float32)
                contacts = np.array(b["output"].foot_contacts[:V].numpy(), dtype=np.float32)
        except Exception as e:  # noqa: BLE001
            raise WorkerError("EXEC", f"{type(e).__name__}: {e}") from e
        if V != 4 * K - 6:
            raise WorkerError("CONTRACT", f"有効フレーム数 {V} が 4K−6 = {4 * K - 6} と違います")
        if not np.isfinite(poses).all():
            raise WorkerError("EXEC", "生成結果に非有限の値があります")
        np.savez(cmd["response"], poses=poses, foot_contacts=contacts)
        ms = {k: round(float(v), 4) for k, v in dict(getattr(engine.timer, "milliseconds", {})).items()}
        ms["total"] = round((time.perf_counter() - t) * 1000.0, 3)
        return {"frames": V, "tokens": K, "ms": ms}

    def do_load_fbx(cmd: dict) -> dict:
        from motionbricks.io.fbx import load_fbx
        anim = load_fbx(cmd["path"], skeleton)
        poses = np.array(anim.poses.numpy(), dtype=np.float32)
        np.savez(cmd["out"], poses=poses, sample_rate=float(getattr(anim, "sample_rate", 30.0)))
        return {"out": cmd["out"], "frames": int(poses.shape[0])}

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        cid = None
        try:
            cmd = json.loads(line)
            cid = cmd.get("id")
            c = cmd.get("cmd")
            if c == "quit":
                break
            if c == "skeleton":
                np.savez(cmd["out"], names=np.array(names), parents=np.array(parents, dtype=np.int32),
                         local=ref_local, model=np.array(model))
                emit(event="skeleton", id=cid, out=cmd["out"], model=model)
            elif c == "generate":
                emit(event="done", id=cid, **do_generate(cmd))
            elif c == "load_fbx":
                emit(event="loaded", id=cid, **do_load_fbx(cmd))
            else:
                raise WorkerError("BAD_REQUEST", f"知らない命令です: {c!r}")
        except WorkerError as e:
            emit(event="error", id=cid, code=e.code, message=str(e))
        except Exception as e:  # noqa: BLE001
            last = traceback.format_exc().strip().splitlines()[-1]
            emit(event="error", id=cid, code="INTERNAL", message=f"{type(e).__name__}: {e} ({last})")
    if engine is not None:
        try:
            engine.close()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
