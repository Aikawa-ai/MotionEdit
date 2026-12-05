"""第 3 版 第 2 段: ワーカーとの約束(偽ワーカー)と本物の生成(T74, T75)。T76 は test_zz_mb_unchanged.py。"""
import os
import time
import unittest

import numpy as np

from motionedit.core import sequence as sq
from motionedit.core.gen import GenStore

from .mbfix import EnvPatch, fake_env, have_mb, need_ref, real_env, ref
from .samples import MB, need
from .test_timeline_gui import app


def wait_until(cond, timeout=10.0):
    from PySide6.QtTest import QTest
    t = time.monotonic()
    while time.monotonic() - t < timeout:
        if cond():
            return True
        QTest.qWait(20)
    return cond()


def gap_request(r, gap=28, targets=4):
    from motionedit.core.motion import load_clip
    c = load_clip(MB)
    p = os.path.abspath(MB)
    spec = sq.SeqSpec((sq.Seg(1, p, 0, 13, c.n_frames), sq.Seg(2, p, 25, 37, c.n_frames)),
                      (sq.Junction(gap=gap, gap_targets=targets),))
    res = sq.assemble(spec, {p: c}, gens=GenStore(), soma_ref=r)
    return spec, {p: c}, res.gaps[0].request


class Recorder:
    def __init__(self, cl):
        self.ev = []
        cl.ready.connect(lambda d: self.ev.append(("ready", d.get("engine"))))
        cl.failed.connect(lambda c, m: self.ev.append(("failed", c)))
        cl.skeletonReady.connect(lambda r: self.ev.append(("skeleton", len(r.names))))
        cl.generated.connect(lambda i, res: self.ev.append(("generated", i, res)))
        cl.generateFailed.connect(lambda i, c, m: self.ev.append(("generateFailed", i, c)))

    def kinds(self, k):
        return [e for e in self.ev if e[0] == k]


@need_ref
@need(MB)
class TestWorkerProtocol(unittest.TestCase):
    def setUp(self):
        app()
        self.r = ref()

    def client(self, **t):
        from motionedit.mb.client import MbClient
        cl = MbClient()
        for k, v in t.items():
            setattr(cl, k, v)
        self.addCleanup(cl.stop)
        return cl, Recorder(cl)

    def test_t74_protocol(self):
        from PySide6.QtCore import QTimer
        _, _, req = gap_request(self.r)
        with fake_env("t74", "--delay 0.3", with_ref=False):
            cl, rec = self.client()
            ticks = []
            tm = QTimer()
            tm.timeout.connect(lambda: ticks.append(1))
            tm.start(20)
            i1 = cl.generate(req)
            i2 = cl.generate(req)
            # 基準骨格がない → ready のあと skeleton を取り、続けて 2 件を順に
            self.assertTrue(wait_until(lambda: len(rec.kinds("generated")) == 2, 15))
            tm.stop()
            kinds = [e[0] for e in rec.ev]
            self.assertEqual(kinds[:2], ["ready", "skeleton"])
            self.assertEqual([e[1] for e in rec.kinds("generated")], [i1, i2])
            res = rec.kinds("generated")[0][2]
            self.assertEqual(res.poses.shape, (req.frames, 77, 7))
            self.assertGreaterEqual(len(ticks), 15)          # 待っている間もイベントループが回る
            self.assertEqual(cl.state, "ready")
            # 契約違反の要求(K の範囲外は偽ワーカーでもエラーにならないので、壊れた要求ファイルで)
            import dataclasses
            bad = dataclasses.replace(req, names=req.names[:-1])
            cl.generate(bad)
            self.assertTrue(wait_until(lambda: rec.kinds("generateFailed"), 10))
            cl.stop()
            self.assertTrue(wait_until(lambda: cl.state == "stopped", 5))

    def test_t74_errors_restart(self):
        _, _, req = gap_request(self.r)
        with fake_env("t74b", "--fail-on 1"):           # 1 件目がエラー → 2 件目はふつうに返る
            cl, rec = self.client()
            ids = [cl.generate(req) for _ in range(2)]
            self.assertTrue(wait_until(lambda: len(rec.ev) >= 4, 15))
            self.assertEqual(rec.kinds("generateFailed"), [("generateFailed", ids[0], "EXEC")])
            self.assertEqual([e[1] for e in rec.kinds("generated")], [ids[1]])
            cl.stop()
        with fake_env("t74b2", "--crash-on 2"):         # 2 件目で落ちる → 1 回だけ起動し直して 3 件目
            cl, rec = self.client()
            ids = [cl.generate(req) for _ in range(3)]
            self.assertTrue(wait_until(lambda: len(rec.kinds("generated")) + len(rec.kinds("generateFailed")) >= 3,
                                       20))
            self.assertEqual(rec.kinds("generateFailed"), [("generateFailed", ids[1], "CRASH")])
            self.assertEqual([e[1] for e in rec.kinds("generated")], [ids[0], ids[2]])
            self.assertEqual(len(rec.kinds("ready")), 2)

    def test_t74_timeout(self):
        _, _, req = gap_request(self.r)
        with fake_env("t74c", "--hang"):
            cl, rec = self.client(ready_timeout_s=2, status_grace_s=0.5)
            i = cl.generate(req)
            self.assertTrue(wait_until(lambda: rec.kinds("failed"), 10))
            self.assertEqual(rec.kinds("failed")[0][1], "TIMEOUT")
            self.assertIn(("generateFailed", i, "TIMEOUT"), rec.ev)
            self.assertTrue(wait_until(lambda: cl.state == "stopped", 5))
        with fake_env("t74d", "--delay 3"):
            cl, rec = self.client(generate_timeout_s=1)
            i = cl.generate(req)
            self.assertTrue(wait_until(lambda: rec.kinds("generateFailed"), 10))
            self.assertEqual(rec.kinds("generateFailed")[0][1:], (i, "TIMEOUT"))

    def test_t74_startup_error_and_user_stop(self):
        """監査4 A04 / A07: 起動中のエラーは 1 回だけ報告し、自分で止めたときは失敗にしない。"""
        _, _, req = gap_request(self.r)
        with fake_env("t74f", "--startup-error NO_CUDA"):
            cl, rec = self.client()
            i = cl.generate(req)
            self.assertTrue(wait_until(lambda: cl.state == "stopped" and rec.kinds("failed"), 10))
            from PySide6.QtTest import QTest
            QTest.qWait(300)
            self.assertEqual(rec.kinds("failed"), [("failed", "NO_CUDA")])
            self.assertEqual(rec.kinds("generateFailed"), [("generateFailed", i, "NO_CUDA")])
            self.assertEqual(len(rec.kinds("ready")), 0)
        with fake_env("t74g", "--delay 3"):
            cl, rec = self.client()
            cl.generate(req)
            self.assertTrue(wait_until(lambda: cl.state == "busy", 10))
            cl.stop()
            self.assertTrue(wait_until(lambda: cl.state == "stopped", 10))
            from PySide6.QtTest import QTest
            QTest.qWait(300)
            self.assertEqual((rec.kinds("failed"), rec.kinds("generateFailed")), ([], []))
            self.assertEqual(len(rec.kinds("ready")), 1)        # 起動し直さない

    def test_t74_not_found(self):
        from motionedit.mb.client import MbClient
        with EnvPatch(MOTIONEDIT_MB_ROOT=os.path.join(os.path.dirname(__file__), "no_such_mb"),
                      MOTIONEDIT_MB_DATA=os.path.join(os.path.dirname(__file__), "..", "test_output", "t74e")):
            cl = MbClient()
            rec = Recorder(cl)
            cl.start()
            self.assertEqual(rec.kinds("failed"), [("failed", "NOT_FOUND")])


@unittest.skipUnless(have_mb(), "MotionBricks の .venv がありません")
class TestRealWorkerGuard(unittest.TestCase):
    def test_cache_in_mb_refused(self):
        """本物のワーカーは --cache-dir が MotionBricks の中なら何もせずに CACHE_IN_MB で終わる(監査4 A11 e)。"""
        import json
        import subprocess
        from motionedit.mb import paths
        from .mbfix import MB_PY, MB_ROOT
        bad = os.path.join(MB_ROOT, "me-test-cache-should-not-exist")
        with real_env("tguard"):
            r = subprocess.run([MB_PY, "-B", "-X", "utf8", paths.WORKER_SCRIPT, "--cache-dir", bad, "--no-engine"],
                               cwd=paths.worker_cwd(), env=paths.worker_env(), input="", capture_output=True,
                               text=True, encoding="utf-8", timeout=300)
        evs = [json.loads(x) for x in r.stdout.splitlines() if x.strip().startswith("{")]
        self.assertIn("CACHE_IN_MB", [e.get("code") for e in evs if e.get("event") == "error"], r.stdout + r.stderr)
        self.assertFalse(os.path.exists(bad))


def accel_max(P):
    """全関節のフレーム間の速度の変化の大きさ [F-2] の最大(m/フレーム²)。"""
    return np.linalg.norm(P[2:] - 2 * P[1:-1] + P[:-2], axis=-1).max(axis=-1)


@need_ref
@need(MB)
@unittest.skipUnless(have_mb(), "MotionBricks の .venv がありません")
class TestRealGeneration(unittest.TestCase):
    def test_t75_real(self):
        from motionedit.core.soma import soma_world, soma_world_of_clip
        from motionedit.mb.client import BlockingEngine, MbError
        r = ref()
        with real_env("t75"):
            from motionedit.mb import paths
            src = paths.mb_plans(paths.mb_root())
            if src and not paths.local_plans():
                paths.copy_plan(src[-1])          # MotionBricks 側は読むだけ
            try:
                eng = BlockingEngine()
            except MbError as e:
                self.skipTest(f"生成エンジンを起動できません: {e}")
            with eng:
                if not eng.ready.get("engine"):
                    self.skipTest("GPU がありません")
                times = []
                for gap in (16, 28, 56):
                    spec, media, req = gap_request(r, gap=gap)
                    K = (gap + 8) // 4
                    t0 = time.perf_counter()
                    res = eng.generate(req)
                    times.append(time.perf_counter() - t0)
                    V = 4 * K - 6
                    self.assertEqual(res.poses.shape, (V, 77, 7))
                    self.assertTrue(np.isfinite(res.poses).all())
                    a = np.stack([res.poses[0], res.poses[-1]])
                    b = np.stack([req.context[-1], req.target[0]])
                    pa, Ra = soma_world(a, r.parents)
                    pb, Rb = soma_world(b, r.parents)
                    self.assertLessEqual(np.abs(pa - pb).max(), 1e-4)
                    ch = np.linalg.norm(Ra - Rb, axis=(-2, -1)) / (2 * np.sqrt(2))
                    self.assertLessEqual(np.degrees(2 * np.arcsin(np.clip(ch, 0, 1))).max(), 0.01)
                    again = eng.generate(req)
                    self.assertEqual(res.poses.tobytes(), again.poses.tobytes())     # 決定的
                    # 境目の指標: 組み立てた結果の境目の加速度 ≤ 素材の中の最大の 2 倍
                    gens = GenStore()
                    gens.put(res)
                    out = sq.assemble(spec, media, gens=gens, soma_ref=r)
                    self.assertEqual(out.gaps[0].status, "generated")
                    jg = sq.layout(spec).junctions[0]
                    P, _ = soma_world_of_clip(out.clip, r)
                    acc = accel_max(P)
                    near = [f - 1 for f in (jg.x0 - 1, jg.x0, jg.x1, jg.x1 + 1) if 1 <= f < len(P) - 1]
                    Pm, _ = soma_world_of_clip(next(iter(media.values())), r)
                    ref_acc = accel_max(Pm).max()
                    self.assertLessEqual(acc[near].max(), 2.0 * ref_acc, f"gap {gap}")
                print(f"\n  T75: 起動 {eng.startup_s:.1f} 秒、1 件 {min(times) * 1000:.0f}〜{max(times) * 1000:.0f} ms "
                      f"({eng.ready.get('tensorrt')}, {eng.ready.get('device')})")


if __name__ == "__main__":
    unittest.main()
