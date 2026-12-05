"""偽の MotionBricks ワーカー(docs/design_timeline.md §10)。普通の Python で動き、同じ約束を話す。

skeleton: MOTIONEDIT_FAKE_REF(本物のワーカーで 1 回取った基準骨格の写し)を返す。
generate: context の最後と target の最初を、ローカル姿勢の線形補間(回転は正規化)でつないだ V = 4K − 6 フレーム。
引数で遅延・エラー・途中終了・無応答を起こせる。
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cache-dir", required=True)
ap.add_argument("--precision", default="fp32")
ap.add_argument("--no-engine", action="store_true")
ap.add_argument("--delay", type=float, default=0.0)
ap.add_argument("--startup", type=float, default=0.0)
ap.add_argument("--fail-on", type=int, default=0)      # n 件目の generate をエラーにする
ap.add_argument("--crash-on", type=int, default=0)     # n 件目の generate で終了する
ap.add_argument("--hang", action="store_true")          # ready を出さない
ap.add_argument("--startup-error", default="")          # 起動中にこのコードの error を出して終了する(NO_CUDA など)
a = ap.parse_args()
out = sys.stdout


def emit(**ev):
    out.write(json.dumps(ev, ensure_ascii=False) + "\n")
    out.flush()


REF = os.environ.get("MOTIONEDIT_FAKE_REF", "")
emit(event="status", stage="import", fraction=0.0)
if a.hang:
    time.sleep(3600)
if a.startup_error:
    emit(event="error", id=None, code=a.startup_error, message="fake startup error")
    sys.exit(3)
if a.startup:
    for _ in range(int(a.startup * 2)):
        time.sleep(0.5)
        emit(event="status", stage="engine", fraction=-1.0)
emit(event="ready", protocol=1, motionbricks="fake", model="mmm_v6_soma_fp32", tensorrt="fake", device="fake",
     engine=not a.no_engine, startup_s=0.01, usd="fake", usd_size=1, usd_mtime=1.0)
n = 0
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    cmd = json.loads(line)
    c = cmd.get("cmd")
    cid = cmd.get("id")
    if c == "quit":
        break
    if c == "skeleton":
        shutil.copyfile(REF, cmd["out"])
        emit(event="skeleton", id=cid, out=cmd["out"], model="mmm_v6_soma_fp32")
        continue
    if c != "generate":
        emit(event="error", id=cid, code="BAD_REQUEST", message=f"unknown {c}")
        continue
    n += 1
    if a.crash_on and n == a.crash_on:
        sys.exit(9)
    if a.delay:
        time.sleep(a.delay)
    if a.fail_on and n == a.fail_on:
        emit(event="error", id=cid, code="EXEC", message="fake failure")
        continue
    with np.load(cmd["request"]) as req:
        ctx, tgt, K = req["context"], req["target"], int(req["tokens"])
    V = 4 * K - 6
    w = np.linspace(0.0, 1.0, V)[:, None, None]
    poses = ((1 - w) * ctx[-1][None] + w * tgt[0][None]).astype(np.float32)
    q = poses[..., 3:]
    poses[..., 3:] = q / np.linalg.norm(q, axis=-1, keepdims=True)
    poses[0], poses[-1] = ctx[-1], tgt[0]
    np.savez(cmd["response"], poses=poses, foot_contacts=np.zeros((V, 4), np.float32))
    emit(event="done", id=cid, frames=V, tokens=K, ms={"total": 0.1})
