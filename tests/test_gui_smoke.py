"""T31: GUI スモーク(QT_QPA_PLATFORM=offscreen)。"""
import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from motionedit.core.motion import load_clip

from .samples import LEFT, RIGHT, WALK, need, out_dir


class TestGuiSmoke(unittest.TestCase):
    @need(RIGHT, LEFT)
    def test_t31(self):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        from motionedit.gui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        # 本物の設定(レジストリ)には書かない
        ini = os.path.join(out_dir("t31"), "settings.ini")
        if os.path.exists(ini):
            os.remove(ini)
        w = MainWindow(settings=QSettings(ini, QSettings.IniFormat))
        w.quiet = True
        w.resize(1100, 700)
        w.show()
        self.assertTrue(w.add_file(RIGHT))
        self.assertTrue(w.add_file(LEFT))
        w.set_joint(0, blend=10, align="position")
        w.seq.list.setCurrentRow(-1)
        app.processEvents()
        self.assertIsNotNone(w.result)
        self.assertEqual(w.result.n_frames, 122)
        w.set_frame(57)
        app.processEvents()
        img = w.view.grab().toImage()
        colors = {img.pixel(x, y) for x in range(0, img.width(), 7) for y in range(0, img.height(), 7)}
        self.assertGreater(len(colors), 5, "3D ビューが単色")
        tl = w.timeline.grab().toImage()
        self.assertGreater(tl.width(), 0)
        # 素材表示に切り替えて範囲を変えると結果が変わる
        w.seq.list.setCurrentRow(1)
        app.processEvents()
        self.assertIsNotNone(w.timeline.handles)
        w._on_range(0, 59)
        w._recompute()
        self.assertEqual(w.result.n_frames, 62 + 60 - 10)
        w._on_range(0, 69)
        w._recompute()
        dst = os.path.join(out_dir("t31"), "gui_export.fbx")
        if os.path.exists(dst):
            os.remove(dst)
        worker = w.export_to(dst, overwrite=True)
        self.assertIsNotNone(worker)
        t0 = time.time()
        while worker.isRunning() and time.time() - t0 < 60:
            app.processEvents()
            time.sleep(0.02)
        worker.wait()
        app.processEvents()
        self.assertTrue(os.path.exists(dst))
        out = load_clip(dst)
        self.assertEqual(out.n_frames, 122)
        a = load_clip(RIGHT)
        np.testing.assert_array_equal(out.r[:52].astype(np.float32), a.r[:52].astype(np.float32))
        # 入力と同じパスには書き出せない
        bad = w.export_to(RIGHT, overwrite=True)
        bad.wait()
        app.processEvents()
        # 範囲を一時的に短くしても、ブレンドの指定値は失われない(監査 #4)
        w.seq.list.setCurrentRow(0)
        w._on_range(30, 30)
        w._recompute()
        self.assertEqual(w.effective_blends(), [0])
        w._on_range(0, 61)
        w._recompute()
        self.assertEqual(w.effective_blends(), [10])
        self.assertEqual(w.result.n_frames, 122)
        # 設定変更の直後(デバウンス中)に書き出しても最新の結果になる(監査 #10)
        w.st.joints[0].blend = 3
        w.schedule_recompute()
        dst2 = os.path.join(out_dir("t31"), "gui_export_b3.fbx")
        worker = w.export_to(dst2, overwrite=True)
        worker.wait()
        app.processEvents()
        self.assertEqual(load_clip(dst2).n_frames, 62 + 70 - 3)
        w.close()
        self.assertTrue(os.path.exists(ini))

    @need(WALK, RIGHT)
    def test_t45(self):
        """仕上げ欄: ループ化・腰の高さの補正・テイク名(設計書 §11.5 T45)。"""
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        from motionedit.gui.main_window import MainWindow

        from .test_v2 import _names

        app = QApplication.instance() or QApplication([])
        d = out_dir("t45")
        ini = os.path.join(d, "settings.ini")
        if os.path.exists(ini):
            os.remove(ini)
        w = MainWindow(settings=QSettings(ini, QSettings.IniFormat))
        w.quiet = True
        w.resize(1100, 700)
        w.show()
        self.assertFalse(w.st.loop_enabled)        # 既定はオフ
        self.assertTrue(w.st.hip_height)
        self.assertTrue(w.st.rename_takes)
        self.assertTrue(w.add_file(WALK))
        app.processEvents()
        self.assertEqual(w.result.n_frames, 77)
        self.assertIsNone(w.result.loop)

        # ループ化: 77 f・ブレンド 10 → 周期 67、閉じフレームを含めて 68 f
        w.loop_enable.setChecked(True)
        w.loop_blend_spin.setValue(10)
        w._recompute()
        w._update_finish_ui()
        self.assertTrue(w.st.loop_enabled)
        self.assertEqual(w.result.n_frames, 68)
        self.assertEqual(w.result.loop["period"], 67)
        self.assertIn("周期 67", w.finish_hint.text())
        self.assertTrue(w.loop_blend_spin.isEnabled())
        # 設定は ini に保存される
        w.settings.sync()
        self.assertEqual(str(QSettings(ini, QSettings.IniFormat).value("loop/blend")), "10")

        # 休止姿勢の腰の高さが違うクリップ(0.908 m / 0.918 m)を連結すると、補正の警告が出る
        self.assertTrue(w.add_file(RIGHT))
        w._recompute()
        self.assertTrue(any("腰の高さの補正" in x for x in w.result.warnings))
        self.hip_chk_off(w)
        self.assertFalse(any("腰の高さの補正" in x for x in w.result.warnings))

        # 書き出し: テイク名は出力ファイル名になる
        dst = os.path.join(d, "GUI_ループ.fbx")
        self._export(w, app, dst)
        st, ly, cur, _, _ = _names(dst)
        self.assertEqual(st[0][0], "GUI_ループ")
        self.assertEqual(ly[0][0], "GUI_ループ")
        out = load_clip(dst)
        self.assertEqual(out.n_frames, w.result.n_frames)

        # テイク名のチェックを外すと元の名前のまま
        w.take_chk.setChecked(False)
        self.assertFalse(w.st.rename_takes)
        dst2 = os.path.join(d, "GUI_ループ_元の名前.fbx")
        self._export(w, app, dst2)
        self.assertEqual(_names(dst2)[0][0][0], _names(WALK)[0][0][0])

        # ループ化を外すと元の長さに戻る
        w.loop_enable.setChecked(False)
        w._recompute()
        w._update_finish_ui()
        self.assertIsNone(w.result.loop)
        self.assertEqual(w.finish_hint.text(), "")
        self.assertFalse(w.loop_blend_spin.isEnabled())
        w.close()

        # 次に開いたときも設定が残っている
        w2 = MainWindow(settings=QSettings(ini, QSettings.IniFormat))
        self.assertFalse(w2.st.loop_enabled)
        self.assertEqual(w2.st.loop_blend, 10)
        self.assertFalse(w2.st.hip_height)
        self.assertFalse(w2.st.rename_takes)
        w2.close()

    @staticmethod
    def hip_chk_off(w):
        w.hip_chk.setChecked(False)
        w._recompute()

    def _export(self, w, app, dst):
        if os.path.exists(dst):
            os.remove(dst)
        worker = w.export_to(dst, overwrite=True)
        self.assertIsNotNone(worker)
        t0 = time.time()
        while worker.isRunning() and time.time() - t0 < 60:
            app.processEvents()
            time.sleep(0.02)
        worker.wait()
        app.processEvents()
        self.assertTrue(os.path.exists(dst), dst)

    def test_timeline_overlapping_handles(self):
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtWidgets import QApplication

        from motionedit.gui.timeline import TimelineWidget

        app = QApplication.instance() or QApplication([])
        t = TimelineWidget()
        t.resize(500, 80)
        got = []
        t.rangeChanged.connect(lambda s, e: got.append((s, e)))

        def drag(x0, x1):
            for kind, x in ((QMouseEvent.MouseButtonPress, x0), (QMouseEvent.MouseMove, x1),
                            (QMouseEvent.MouseButtonRelease, x1)):
                ev = QMouseEvent(kind, QPointF(x, 40), QPointF(x, 40), Qt.LeftButton, Qt.LeftButton,
                                 Qt.NoModifier)
                {QMouseEvent.MouseButtonPress: t.mousePressEvent, QMouseEvent.MouseMove: t.mouseMoveEvent,
                 QMouseEvent.MouseButtonRelease: t.mouseReleaseEvent}[kind](ev)

        for s0 in (0, 76, 40):
            t.set_content(77, [(0, 76, "x")], [], (s0, s0))
            x = t._x(s0)
            if s0 < 76:
                drag(x, x + 60)   # 右へ → 終了ハンドル
                self.assertEqual(t.handles[0], s0)
                self.assertGreater(t.handles[1], s0)
            t.set_content(77, [(0, 76, "x")], [], (s0, s0))
            if s0 > 0:
                drag(x, x - 60)   # 左へ → 開始ハンドル
                self.assertEqual(t.handles[1], s0)
                self.assertLess(t.handles[0], s0)


if __name__ == "__main__":
    unittest.main()
