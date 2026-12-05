"""第 2 版の監査(docs/audit2.md)で、テストがないと指摘された条件の確認。T46〜T53。"""
import dataclasses
import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from motionedit.core import api, fbx_binary as fb
from motionedit.core import rotation as rot
from motionedit.core.motion import load_clip
from motionedit.core.ops import concat, cut, make_loop

from .samples import GUARD1, IDLE, LEFT, MB, RIGHT, SEINEN, SHOCHO1, WALK, need, out_dir
from .test_cut import run_cli
from .test_v2 import _names, hdist, world

N = 10


def independent_loop_refs(c, n=N):
    """元クリップだけから、ループ化の基準量(θ 度・高さの差 m・ka・kb)を求める。"""
    F, h = c.n_frames, c.root_index
    ka, kb = F - n + n // 2, n // 2
    Pc, Qc = world(c)
    q = rot.quat_mul(Qc[ka, h], rot.quat_conj(Qc[kb, h]))
    th, _ = rot.twist_angle(q, [0, 1, 0])  # サンプルはすべて Y-up
    m = 100.0 / c.skeleton.unit_scale
    return np.degrees(th), abs(Pc[ka, h, 1] - Pc[kb, h, 1]) / m, ka, kb


class TestLoopFormulas(unittest.TestCase):
    @need(WALK, RIGHT, LEFT, IDLE)
    def test_t46_inplace_linear(self):
        """inplace のルート = travel の出力 − (j/L)·(1 周の水平移動)(監査2 #2)。"""
        for p in (WALK, RIGHT, LEFT, IDLE):
            with self.subTest(file=os.path.basename(p)):
                c = load_clip(p)
                h = c.root_index
                ot = make_loop(c, blend_frames=N, root="travel")
                oi = make_loop(c, blend_frames=N, root="inplace")
                L = ot.loop["period"]
                Pt, _ = world(ot)
                Pi, _ = world(oi)
                dcyc = hdist(Pt[L, h] - Pt[0, h])
                j = np.arange(L + 1)[:, None]
                exp = Pt[:, h] - (j / L) * dcyc[None]
                self.assertLessEqual(np.abs(Pi[:, h] - exp).max(), 1e-9)
                # ルート以外はルートと一緒に動くだけ(ルート相対の位置は travel と同じ)
                sk = c.skeleton
                desc = [i for i in range(sk.n_bones) if h in sk.ancestors(i)]
                self.assertGreater(len(desc), 10)
                self.assertLessEqual(np.abs((Pi[:, desc] - Pi[:, h:h + 1]) - (Pt[:, desc] - Pt[:, h:h + 1])).max(),
                                     1e-9)
                m = 100.0 / c.skeleton.unit_scale
                self.assertAlmostEqual(oi.loop["travel"], float(np.linalg.norm(dcyc)) / m, places=9)
                self.assertAlmostEqual(ot.loop["travel"], float(np.linalg.norm(dcyc)) / m, places=9)

    @need(RIGHT, LEFT, WALK)
    def test_t47_travel_yaw_independent(self):
        """travel+yaw の θ を元クリップから独立に求め、閉じのフレームが先頭の剛体変換か見る(監査2 #9, #4)。"""
        for p in (RIGHT, LEFT, WALK):
            with self.subTest(file=os.path.basename(p)):
                c = load_clip(p)
                h = c.root_index
                th, _, _, _ = independent_loop_refs(c)
                o = make_loop(c, blend_frames=N, root="travel+yaw")
                L = o.loop["period"]
                self.assertAlmostEqual(o.loop["yaw_deg"], th, places=6)
                Po, Qo = world(o)
                qth = rot.axis_angle_quat([0, 1, 0], np.radians(th))
                limbs = c.skeleton.limb_indices()
                rel0 = Po[0, limbs] - Po[0, h]
                relL = Po[L, limbs] - Po[L, h]
                rot0 = rot.quat_rotate(np.broadcast_to(qth, rel0.shape[:-1] + (4,)), rel0)
                self.assertLessEqual(np.abs(relL - rot0).max(), 1e-6)
                self.assertLessEqual(abs(Po[L, h, 1] - Po[0, h, 1]), 1e-9)
                self.assertLessEqual(np.degrees(rot.quat_angle(Qo[L, h], rot.quat_mul(qth, Qo[0, h]))), 1e-4)
                # 表示する 1 周の移動は、出力のルートの実際の水平移動
                m = 100.0 / c.skeleton.unit_scale
                self.assertAlmostEqual(o.loop["travel"], float(np.linalg.norm(hdist(Po[L, h] - Po[0, h]))) / m,
                                       places=9)

    @need(WALK, RIGHT, LEFT, IDLE, GUARD1, MB)
    def test_t48_loop_warnings(self):
        """向き 15° と高さ 0.10 m の警告が、独立に求めた値のとおりに出る(監査2 #3b)。"""
        seen_yaw = seen_h = False
        for p in (WALK, RIGHT, LEFT, IDLE, GUARD1, MB, SHOCHO1, SEINEN):
            if not os.path.exists(p):
                continue
            c = load_clip(p)
            th, hd, _, _ = independent_loop_refs(c)
            for root in ("inplace", "travel", "travel+yaw"):
                with self.subTest(file=os.path.basename(p), root=root):
                    ws = make_loop(c, blend_frames=N, root=root).warnings
                    yaw_w = any("向きが" in w for w in ws)
                    h_w = any("腰の高さが" in w for w in ws)
                    self.assertEqual(yaw_w, abs(th) > 15.0 and root != "travel+yaw", (th, ws))
                    self.assertEqual(h_w, hd > 0.10, (hd, ws))
            seen_yaw |= abs(th) > 15.0
            seen_h |= hd > 0.10
        self.assertTrue(seen_yaw and seen_h, "警告が出る素材がサンプルにない")


class TestHipAndTakeEdges(unittest.TestCase):
    @need(WALK, RIGHT)
    def test_t49_hip_k_out_of_range(self):
        """k が 0.5〜2.0 の外なら補正しない(監査2 #3c)。範囲内なら k = hA/hB で補正する。"""
        a = load_clip(WALK)
        b = load_clip(RIGHT)
        ref = concat(a, b, blend_frames=N, hip_height=False)
        for scale, applied in ((3.0, False), (0.3, False), (1.5, True)):
            with self.subTest(scale=scale):
                b2 = b.copy()
                b2.skeleton = dataclasses.replace(b.skeleton, rest_t=b.skeleton.rest_t * scale)
                out = concat(a, b2, blend_frames=N, hip_height=True)
                ws = [w for w in out.warnings if "腰の高さ" in w]
                if applied:
                    self.assertTrue(any("倍にしました" in w for w in ws), ws)
                    self.assertGreater(np.abs(out.t[:, a.root_index] - ref.t[:, a.root_index]).max(), 1e-3)
                else:
                    self.assertTrue(any("行いませんでした" in w for w in ws), ws)
                    np.testing.assert_array_equal(out.t[:, a.root_index], ref.t[:, a.root_index])

    @need(MB)
    def test_t50_take_only_when_old_name(self):
        """Take・FileName・Current は旧名と同じときだけ変える(監査2 #3a)。"""
        d = out_dir("t50")
        src = os.path.join(d, "take_mismatch_src.fbx")
        doc = fb.read(MB)
        tk = doc.find("Takes")
        take = tk.find_all("Take")[0]
        take.set_props([(take.typecodes()[0], "OtherTake")] + list(take.props[1:]))
        fn = take.find("FileName")
        fn.set_props([(fn.typecodes()[0], "OtherTake.tak")])
        cur = tk.find("Current")
        cur.set_props([(cur.typecodes()[0], "OtherCurrent")])
        fb.write(doc, src)
        dst = os.path.join(d, "改名_テイク不一致.fbx")
        api.cut_file(src, dst, 0, 20, overwrite=True)
        st, ly, cur_v, takes, _ = _names(dst)
        self.assertEqual(st[0][0], "改名_テイク不一致")
        self.assertEqual(ly[0][0], "改名_テイク不一致")
        self.assertEqual(cur_v, "OtherCurrent")
        self.assertEqual(takes, [("OtherTake", "OtherTake.tak")])

    @need(WALK)
    def test_t51_cli_loop_root_without_loop(self):
        """concat --loop-root を --loop なしで指定するとエラー(監査2 #11)。"""
        dst = os.path.join(out_dir("t51"), "x.fbx")
        if os.path.exists(dst):
            os.remove(dst)
        rc, _, err = run_cli("concat", WALK, "-o", dst, "--loop-root", "travel")
        self.assertEqual(rc, 2, err)
        self.assertIn("--loop", err)
        self.assertFalse(os.path.exists(dst))


class _FakeClock:
    def __init__(self):
        self.ms = 0.0

    def elapsed(self):
        return int(self.ms)


class TestGuiFinishAudit(unittest.TestCase):
    def _window(self, name):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        from motionedit.gui.main_window import MainWindow
        app = QApplication.instance() or QApplication([])
        ini = os.path.join(out_dir(name), "settings.ini")
        if os.path.exists(ini):
            os.remove(ini)
        w = MainWindow(settings=QSettings(ini, QSettings.IniFormat))
        w.quiet = True
        return app, w, ini

    @need(WALK, RIGHT)
    def test_t52_open_keeps_finish_and_play_wrap(self):
        """「開く」で仕上げの設定が保たれる(#1)。繰り返し再生は周期 L で巻き戻す(#3d)。区切りが残る(#10)。"""
        app, w, _ = self._window("t52")
        w.set_finish(loop_enabled=True, loop_blend=N, hip_height=False, rename_takes=False)
        w.open_new([WALK])
        app.processEvents()
        for k, chk in (("loop_enabled", w.loop_enable), ("hip_height", w.hip_chk), ("rename_takes", w.take_chk)):
            self.assertEqual(getattr(w.st, k), chk.isChecked(), k)
        self.assertTrue(w.st.loop_enabled)
        self.assertFalse(w.st.hip_height)
        self.assertFalse(w.st.rename_takes)
        w._recompute()
        self.assertEqual(w.result.n_frames, 68)
        # 繰り返し再生: 66 の次は 0(閉じのフレーム 67 は表示しない)
        w.seq.list.setCurrentRow(-1)
        app.processEvents()
        L, fps = w.result.loop["period"], w.result.fps
        w.loop_chk.setChecked(True)
        w._clock = _FakeClock()
        w._play_origin = 0
        for f_abs, exp in ((66, 66), (67, 0), (70, 3), (2 * L + 5, 5)):
            w._clock.ms = (f_abs + 0.5) / fps * 1000.0
            w._tick()
            self.assertEqual(w.timeline.frame, exp, f_abs)
        # 連結してからループ化しても、クリップの区切りとつなぎ目の網かけが残る
        w.add_file(RIGHT)
        w.set_joint(0, blend=8)
        w.seq.list.setCurrentRow(-1)
        w._recompute()
        lp = w.result.loop
        L, Nl = lp["period"], lp["blend"]
        segs, ovs = w.timeline.segments, w.timeline.overlaps
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0][0], 0)
        self.assertEqual(segs[-1][1], L)
        self.assertEqual(segs[1][0], 77 - 8 - Nl)          # 2 本目の先頭(連結結果の 69)を N 左へ
        self.assertIn((77 - 8 - Nl, 77 - 1 - Nl), ovs)      # つなぎ目の網かけ
        self.assertIn((L - Nl, L - 1), ovs)                 # ループの網かけ
        self.assertEqual(w.timeline.marker, L)
        w.close()

    @need(WALK)
    def test_t53_loop_blend_clamp_and_bad_settings(self):
        """結果が短いとループのブレンドを上限で切る(#3e)。読めない設定は既定値に戻す(#5)。"""
        from PySide6.QtCore import QSettings

        from motionedit.gui.main_window import MainWindow
        app, w, ini = self._window("t53")
        w.set_finish(loop_enabled=True, loop_blend=N)
        w.add_file(WALK)
        w.seq.list.setCurrentRow(0)
        app.processEvents()
        w._on_range(0, 6)  # 7 フレーム → 上限 (7−1)//2 = 3
        w._recompute()
        w._update_finish_ui()
        self.assertEqual(w.result.loop["blend"], 3)
        self.assertEqual(w.result.n_frames, 7 - 3 + 1)
        self.assertIn("ブレンドは 3 f", w.finish_hint.text())
        self.assertEqual(w.st.loop_blend, N)  # 指定値は残る
        w._on_range(0, 76)
        w._recompute()
        self.assertEqual(w.result.loop["blend"], N)
        w.close()
        # 壊れた設定
        cfg = QSettings(ini, QSettings.IniFormat)
        cfg.setValue("export/hip_height", "")
        cfg.setValue("export/rename_takes", "maybe")
        cfg.setValue("loop/enabled", "zzz")
        cfg.setValue("loop/blend", "abc")
        cfg.setValue("loop/root", "zzz")
        cfg.sync()
        w2 = MainWindow(settings=QSettings(ini, QSettings.IniFormat))
        self.assertTrue(w2.st.hip_height)
        self.assertTrue(w2.st.rename_takes)
        self.assertFalse(w2.st.loop_enabled)
        self.assertEqual(w2.st.loop_blend, 10)
        self.assertEqual(w2.st.loop_root, "inplace")
        w2.close()
        # "false" / "0" は偽として読む
        cfg.setValue("export/hip_height", "false")
        cfg.setValue("export/rename_takes", "0")
        cfg.sync()
        w3 = MainWindow(settings=QSettings(ini, QSettings.IniFormat))
        self.assertFalse(w3.st.hip_height)
        self.assertFalse(w3.st.rename_takes)
        w3.close()


if __name__ == "__main__":
    unittest.main()
