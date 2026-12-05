"""第 3 版 第 2 段: GUI のすき間(T78)、すき間入りの書き出しの Blender 照合(T79)、GUI のプロジェクト。"""
import os
import shutil
import time
import unittest

from motionedit.core import sequence as sq

from . import oracle
from .mbfix import fake_env, need_ref
from .samples import RIGHT, SOMA_IDLE, SOMA_WALK, WALK, need, out_dir
from .test_timeline_gui import app, mouse, window


def setUpModule():
    app()


def wait_until(cond, timeout=15.0):
    from PySide6.QtTest import QTest
    t = time.monotonic()
    while time.monotonic() - t < timeout:
        if cond():
            return True
        QTest.qWait(20)
    return cond()


def drag_knob(w, k, dxs):
    from motionedit.gui.sequence_timeline import RULER_H, pill_rect
    tl = w.seq_timeline
    x0, x1 = pill_rect(tl.lay, tl.geom(), k)
    c = (x0 + x1) / 2
    y = RULER_H + 6
    mouse(tl, "press", c, y)
    seen = []
    for dx in dxs:
        mouse(tl, "move", c + dx, y)
        seen.append(None if tl._pv_value is None else tl._pv_value[1])     # (つなぎ目, lap)
    mouse(tl, "release", c + dxs[-1], y)
    return seen


@need_ref
@need(SOMA_WALK, SOMA_IDLE)
class TestGapGui(unittest.TestCase):
    def test_t78_gap_gui(self):
        with fake_env("t78"):
            w = window("t78")
            self.addCleanup(w.close)
            self.addCleanup(w.stop_engine)
            w.open_new([SOMA_WALK, SOMA_IDLE])
            w.seq.list.setCurrentRow(-1)
            w._recompute()
            self.assertTrue(w.gap_ok(0)[0])
            tl = w.seq_timeline
            tl.set_view(4.0, tl.scroll_range()[0])
            # つまみを右へ: 0 → 16 → 20 …(4 フレーム = 16 px 刻み)
            seen = drag_knob(w, 0, [20, 60, 100, 113, 129, 145])
            gaps = [-v for v in seen if v is not None and v < 0]
            self.assertTrue(gaps, seen)
            self.assertTrue(all(g in sq.GAP_FRAMES for g in gaps), seen)
            self.assertIn(20, gaps)
            g0 = w.spec.joints[0].gap
            self.assertIn(g0, sq.GAP_FRAMES)
            self.assertEqual([g.status for g in w.gap_infos], ["needed"])
            # 未生成 → 書き出さない。allow_placeholder なら書ける
            d = out_dir("t78")
            dst = os.path.join(d, "gap.fbx")
            self.assertIsNone(w.export_to(dst, overwrite=True))
            wk = w.export_to(os.path.join(d, "placeholder.fbx"), overwrite=True, allow_placeholder=True)
            self.assertIsNotNone(wk)
            wk.wait()
            # エンジンを起動すると、自動生成で needed → generated
            self.assertTrue(w.start_engine())
            self.assertTrue(wait_until(lambda: w.gap_infos and w.gap_infos[0].status == "generated"))
            self.assertEqual(tl.gap_states.get(0)[0], "generated")     # (状態, 表示)
            self.assertEqual(w.result.n_frames, w.seq_layout.n_frames)
            # 設定を変える → 自動で生成し直す
            w.set_gap(0, gap_travel=0.5)
            self.assertTrue(wait_until(lambda: w.gap_infos[0].status == "generated"
                                       and w.spec.joints[0].gap_travel == 0.5))
            wk = w.export_to(dst, overwrite=True)
            self.assertIsNotNone(wk)
            wk.wait()
            from PySide6.QtTest import QTest
            QTest.qWait(50)
            self.assertTrue(os.path.isfile(dst))

    @need(WALK, RIGHT)
    def test_t78_non_soma_stops_at_zero(self):
        with fake_env("t78b"):
            w = window("t78b")
            self.addCleanup(w.close)
            w.open_new([WALK, RIGHT])
            w.seq.list.setCurrentRow(-1)
            w._recompute()
            ok, why = w.gap_ok(0)
            self.assertFalse(ok)
            self.assertTrue(why)
            tl = w.seq_timeline
            tl.set_view(4.0, tl.scroll_range()[0])
            seen = drag_knob(w, 0, [40, 120, 200])
            self.assertTrue(all(v is None or v >= 0 for v in seen), seen)
            self.assertEqual(w.spec.joints[0].gap, 0)
            with self.assertRaises(ValueError):
                w.set_gap(0, gap=28)

    def test_project_in_gui(self):
        """保存・開く・未保存の印・Ctrl+S が保存・Ctrl+E が書き出し(手動確認 4 の自動化できる部分)。"""
        with fake_env("tproj"):
            w = window("tproj")
            self.addCleanup(w.close)
            self.addCleanup(w.stop_engine)
            keys = {a.text(): [s.toString() for s in a.shortcuts()] for a in w.findChildren(type(w.act["mb_auto"]))}
            save = [t for t, ks in keys.items() if "Ctrl+S" in ks]
            exp = [t for t, ks in keys.items() if "Ctrl+E" in ks]
            self.assertEqual(len(save), 1)
            self.assertIn("プロジェクト", save[0])
            self.assertEqual(len(exp), 1)
            self.assertIn("書き出し", exp[0])
            w.open_new([SOMA_WALK, SOMA_IDLE])
            self.assertNotIn("*", w.windowTitle())
            w._lap_committed(0, -28)
            w._recompute()
            self.assertIn("*", w.windowTitle())
            w.start_engine()
            self.assertTrue(wait_until(lambda: w.gap_infos and w.gap_infos[0].status == "generated"))
            d = out_dir("tproj")
            path = os.path.join(d, "gui.meproj")
            shutil.rmtree(path + ".gen", ignore_errors=True)
            self.assertTrue(w.save_project_to(path))
            self.assertNotIn("*", w.windowTitle())
            self.assertIn("gui.meproj", w.windowTitle())
            spec0, n0 = w.spec, w.result.n_frames
            w2 = window("tproj2")
            self.addCleanup(w2.close)
            self.assertTrue(w2.open_project(path))
            w2._recompute()
            self.assertEqual(w2.spec, spec0)
            self.assertEqual([g.status for g in w2.gap_infos], ["generated"])
            self.assertEqual(w2.result.n_frames, n0)
            self.assertEqual(w2.undo_stack.count(), 0)
            self.assertFalse(w2.open_project(os.path.join(d, "nothing.meproj")))
            self.assertTrue(w2.project_error)


@need_ref
@need(SOMA_WALK, SOMA_IDLE)
class TestAudit4Gui(unittest.TestCase):
    """監査4 の GUI の指摘(A01, A02, A03, A05, A08)。"""

    def test_a01_first_generate_without_ref(self):
        with fake_env("a01", with_ref=False):
            w = window("a01")
            self.addCleanup(w.close)
            self.addCleanup(w.stop_engine)
            w._ref_tried = True            # 自動の基準骨格の取得はここでは試さない([生成] の経路を見る)
            w.open_new([SOMA_WALK, SOMA_IDLE])
            w._lap_committed(0, -28)
            w._recompute()
            self.assertIsNone(w.soma_ref)
            self.assertEqual(w.gap_infos[0].status, "unsupported")
            text, can = w.gap_status_text(0)
            self.assertTrue(can, text)
            w.generate_gap(0)               # 起動 → 基準骨格 → 再計算 → このすき間を生成
            self.assertTrue(wait_until(lambda: w.gap_infos and w.gap_infos[0].status == "generated"))
            self.assertIsNotNone(w.soma_ref)

    def test_a01_light_fetch(self):
        with fake_env("a01b", with_ref=False):
            w = window("a01b")
            self.addCleanup(w.close)
            self.addCleanup(w.stop_engine)
            w.open_new([SOMA_WALK, SOMA_IDLE])
            w._lap_committed(0, -28)
            w._recompute()                  # 基準骨格がない → エンジンなしのワーカーで取る
            self.assertTrue(wait_until(lambda: w.soma_ref is not None))
            self.assertTrue(wait_until(lambda: w.gap_infos and w.gap_infos[0].status == "needed"))
            self.assertIsNone(w.mb)          # 生成エンジンは起動していない(最初の起動は手動)

    def test_a02_a03_a05_a08(self):
        with fake_env("a02"):
            w = window("a02")
            self.addCleanup(w.close)
            self.addCleanup(w.stop_engine)
            w.settings.setValue("mb/auto", False)
            # 3 本(中は 3 フレーム)・すき間 2 つ → needed, blocked。自動生成オフでも「すべて生成」で最後まで(A05)
            w.open_new([SOMA_WALK, SOMA_IDLE, SOMA_WALK])
            w.commit(sq.trim(w.spec, 1, 10, 12), "範囲")
            w._lap_committed(0, -28)
            w._lap_committed(1, -16)
            w._recompute()
            self.assertEqual([g.status for g in w.gap_infos], ["needed", "blocked"])
            d = out_dir("a02")
            path = os.path.join(d, "a02.meproj")
            shutil.rmtree(path + ".gen", ignore_errors=True)
            self.assertTrue(w.save_project_to(path))
            self.assertFalse(w.is_dirty())
            w.generate_all()
            self.assertTrue(wait_until(lambda: [g.status for g in w.gap_infos] == ["generated", "generated"]))
            # 保存の後に届いた生成結果 → 未保存(A02)
            self.assertTrue(w.is_dirty())
            self.assertIn("*", w.windowTitle())
            self.assertTrue(w.save_project_to(path))
            self.assertFalse(w.is_dirty())
            # 使っていない結果を作る(移動量を変えて生成 → 戻す)
            w.set_gap(1, gap_travel=0.5)
            w.generate_all()
            self.assertTrue(wait_until(lambda: w.gap_infos[1].status == "generated"
                                       and w.spec.joints[1].gap_travel == 0.5))
            w.undo_stack.undo()
            w._recompute()
            self.assertEqual([g.status for g in w.gap_infos], ["generated", "generated"])
            self.assertTrue(w.save_project_to(path))
            gd = path + ".gen"
            self.assertEqual(len(os.listdir(gd)), 3)
            # 削除は使っていない 1 個だけ、メモリからも消える(次の保存で戻らない)(A03)
            w.prune_generated()
            self.assertEqual(len(os.listdir(gd)), 2)
            self.assertEqual(len(w.gens), 2)
            self.assertTrue(w.save_project_to(path))
            self.assertEqual(len(os.listdir(gd)), 2)
            self.assertEqual([g.status for g in w.gap_infos], ["generated", "generated"])
            # 判定できない状態では消さない(A03 a)
            w.soma_ref = None
            w._recompute()
            w.prune_generated()
            self.assertEqual(len(os.listdir(gd)), 2)
            # 別のファイルを開くと、前の生成結果は持ち越さない(A08)
            w.open_new([SOMA_WALK, SOMA_IDLE])
            self.assertEqual(len(w.gens), 0)

    def test_a06_align_keeps_blend(self):
        with fake_env("a06"):
            w = window("a06")
            self.addCleanup(w.close)
            w.open_new([SOMA_WALK, SOMA_IDLE, SOMA_WALK])
            w.commit(sq.set_joint(w.spec, 0, blend=10), "b")
            w.commit(sq.set_joint(w.spec, 1, blend=25), "b")
            w.commit(sq.set_joint(w.spec, 1, gap=28), "g")
            w.joint_combo.setCurrentIndex(0)
            w.joint_combo.setCurrentIndex(1)
            btn = next(b for b in w.align_group.buttons() if b.property("mode") == "position+yaw")
            btn.click()
            w._joint_changed()
            self.assertEqual((w.spec.joints[1].blend, w.spec.joints[1].align, w.spec.joints[1].gap),
                             (25, "position+yaw", 28))


@unittest.skipUnless(oracle.available(), "Blender がありません")
@need_ref
@need(SOMA_WALK, SOMA_IDLE)
class TestGapOracle(unittest.TestCase):
    def test_t79_blender(self):
        from motionedit.core.motion import load_clip

        from .test_motion import _fk_vs_blender
        with fake_env("t79"):
            w = window("t79")
            self.addCleanup(w.close)
            self.addCleanup(w.stop_engine)
            w.open_new([SOMA_WALK, SOMA_IDLE])
            w._lap_committed(0, -28)
            w._recompute()
            w.start_engine()
            self.assertTrue(wait_until(lambda: w.gap_infos and w.gap_infos[0].status == "generated"))
            dst = os.path.join(out_dir("t79"), "gap_generated.fbx")
            wk = w.export_to(dst, overwrite=True)
            wk.wait()
            from PySide6.QtTest import QTest
            QTest.qWait(50)
        self.assertEqual(load_clip(dst).n_frames, w.seq_layout.n_frames)
        # 書き出したファイルが画面の結果と同じ(監査4 A11 d)
        import numpy as np
        from motionedit.core.soma import soma_world_of_clip
        from .mbfix import ref
        pa, _ = soma_world_of_clip(load_clip(dst), ref())
        pb, _ = soma_world_of_clip(w.result, ref())
        self.assertLessEqual(np.abs(pa - pb).max(), 1e-5)
        names, dp, dr = _fk_vs_blender(dst)
        self.assertLessEqual(dp.max(), 1e-4)
        self.assertEqual(len(oracle.blender_dump(dst)["pos"]), w.seq_layout.n_frames)


if __name__ == "__main__":
    unittest.main()
