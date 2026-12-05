"""第 3 版 第 1 段の監査(docs/audit3.md)の指摘の回帰テスト: T81〜T87。

T69〜T80 は第 2 段(すき間の生成)用に空けてある。
"""
import os
import shutil
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from motionedit.core import sequence as sq

from .samples import LEFT, RIGHT, SOMA_WALK, WALK, need, out_dir
from .test_sequence import assert_same, media, old_compute, spec_of
from .test_timeline_gui import app, mouse, window


def setUpModule():
    app()  # window() は QApplication を作る前にウィジェットを作るので、先に作っておく


def _focus(w, widget):
    from PySide6.QtWidgets import QApplication
    w.activateWindow()
    widget.setFocus()
    app().processEvents()
    return QApplication.focusWidget() is widget


def _names(w):
    return [(os.path.basename(s.path), s.start, s.end) for s in w.spec.segs]


class TestKeys(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t81_key_routing(self):
        """#1 #2 #14: ↑↓ は入力欄・一覧に届く。数値欄の Ctrl+Z / Y はアプリの元に戻す/やり直し。"""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        w = window("t81")
        w.open_new([WALK, RIGHT, LEFT])
        w.seq.list.setCurrentRow(-1)
        w._recompute()
        w.set_frame(20)
        if not _focus(w, w.frame_spin):
            w.close()
            self.skipTest("この環境ではフォーカスを取れない")
        QTest.keyClick(w.frame_spin, Qt.Key_Up)
        self.assertEqual(w.timeline.frame, 21)                  # 欄に届く(編集点へ飛ばない)
        QTest.keyClick(w.frame_spin, Qt.Key_Down)
        self.assertEqual(w.timeline.frame, 20)
        # 数値欄で入力 → Ctrl+Z はアプリの履歴を 1 つ戻し、やり直しもできる
        w.joint_combo.setCurrentIndex(0)
        self.assertTrue(_focus(w, w.blend_spin))
        w.blend_spin.lineEdit().selectAll()
        QTest.keyClicks(w.blend_spin, "7")
        app().processEvents()
        self.assertEqual(w.spec.joints[0].blend, 7)
        self.assertEqual((w.undo_stack.count(), w.undo_stack.index()), (1, 1))
        QTest.keyClick(w.blend_spin, Qt.Key_Z, Qt.ControlModifier)
        app().processEvents()
        self.assertEqual(w.spec.joints[0].blend, 10)
        self.assertEqual(w.undo_stack.index(), 0)
        self.assertTrue(w.undo_stack.canRedo())
        QTest.keyClick(w.blend_spin, Qt.Key_Y, Qt.ControlModifier)
        app().processEvents()
        self.assertEqual(w.spec.joints[0].blend, 7)
        # 数値欄で Delete / Q はブロックを変えない
        before = w.spec.segs
        QTest.keyClick(w.blend_spin, Qt.Key_Delete)
        QTest.keyClick(w.blend_spin, Qt.Key_Q)
        self.assertEqual(w.spec.segs, before)
        # 一覧の ↓ は行を動かす。素材表示中の Delete はタイムラインの隠れた選択を消さない
        w.select_block(2)
        w.seq.list.setCurrentRow(0)
        self.assertTrue(_focus(w, w.seq.list))
        QTest.keyClick(w.seq.list, Qt.Key_Down)
        self.assertEqual(w.seq.list.currentRow(), 1)
        QTest.keyClick(w.seq.list, Qt.Key_Delete)
        self.assertEqual(len(w.spec.segs), 3)
        w.close()


class TestFiles(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t82_add_order(self):
        """#3 #15: 複数の追加は選んだブロックの後ろにこの順で入り、1 手になる。全部失敗なら手は積まない。"""
        w = window("t82")
        w.open_new([WALK, WALK])
        w.seq.list.setCurrentRow(-1)
        w.select_block(0)
        self.assertEqual(w.add_files([RIGHT, LEFT]), 2)
        self.assertEqual([n for n, _, _ in _names(w)],
                         [os.path.basename(p) for p in (WALK, RIGHT, LEFT, WALK)])
        self.assertEqual(w.undo_stack.count(), 1)
        # 続けて 1 本ずつ追加しても順に並ぶ(追加したブロックが選ばれる)
        w.add_file(RIGHT)
        w.add_file(LEFT)
        self.assertEqual([n for n, _, _ in _names(w)][:5],
                         [os.path.basename(p) for p in (WALK, RIGHT, LEFT, RIGHT, LEFT)])
        w.close()

    @need(WALK, RIGHT, SOMA_WALK)
    def test_t82b_failed_add_no_history(self):
        w = window("t82b")
        w.open_new([WALK])
        with mock.patch("motionedit.gui.main_window.QMessageBox.warning") as warn:
            self.assertEqual(w.add_files([SOMA_WALK]), 0)
        self.assertTrue(warn.called)
        self.assertEqual(w.undo_stack.count(), 0)
        w.close()

    @need(WALK, RIGHT)
    def test_t83_reopen_rereads(self):
        """#4: 同じパスのファイルを書き直して開き直すと、新しい内容になる。"""
        d = out_dir("t83")
        p = os.path.join(d, "reopen.fbx")
        shutil.copyfile(WALK, p)
        w = window("t83")
        w.open_new([p])
        self.assertEqual(w.spec.segs[0].src_frames, media()[os.path.abspath(WALK)].n_frames)
        shutil.copyfile(RIGHT, p)
        w.open_new([p])
        self.assertEqual(w.spec.segs[0].src_frames, media()[os.path.abspath(RIGHT)].n_frames)
        w.close()


class TestDrag(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t84_undo_during_drag(self):
        """#5: ドラッグ中に元に戻すと、ドラッグは取り消され、離しても何も起きない。"""
        from motionedit.gui.sequence_timeline import LANE_H, RULER_H, block_rect
        w = window("t84")
        w.open_new([WALK, RIGHT, LEFT])
        w.seq.list.setCurrentRow(-1)
        w.add_file(WALK)
        w._recompute()
        tl = w.seq_timeline
        tl.set_view(2.0, tl.scroll_range()[0])
        y = RULER_H + LANE_H + 20
        _, xr = block_rect(tl.lay, tl.geom(), 3)
        mouse(tl, "press", xr - 1, y)
        mouse(tl, "move", xr - 20, y)
        self.assertEqual(tl._state, "trim_out")
        w.undo_stack.undo()
        self.assertEqual(tl._state, "idle")
        mouse(tl, "move", xr - 30, y)
        mouse(tl, "release", xr - 30, y)
        self.assertEqual(len(w.spec.segs), 3)
        self.assertEqual(w.undo_stack.index(), 0)
        w.close()

    @need(WALK, RIGHT)
    def test_t85_lap_wiggle_and_rightclick(self):
        """#6: 上限で切られたつまみを揺らして戻しても指定値は変わらない。#10: 右クリック後にボタンなしで動かしてもドラッグしない。"""
        from PySide6.QtCore import Qt

        from motionedit.gui.sequence_timeline import LANE_H, RULER_H, pill_rect
        w = window("t85")
        w.open_new([WALK, RIGHT])
        w.seq.list.setCurrentRow(-1)
        w.set_frame(0)
        w.select_block(1)
        w.commit(sq.trim(w.spec, 1, 0, 10), "範囲")
        w.set_joint(0, blend=40)
        tl = w.seq_timeline
        self.assertEqual(w.spec.joints[0].blend, 40)
        self.assertLess(tl.lay.eff[0], 40)  # 上限で切られている
        n = w.undo_stack.count()
        x0, x1 = pill_rect(tl.lay, tl.geom(), 0)
        c = (x0 + x1) / 2
        mouse(tl, "press", c, RULER_H + 6)
        mouse(tl, "move", c + 6, RULER_H + 6)
        mouse(tl, "move", c, RULER_H + 6)
        mouse(tl, "release", c, RULER_H + 6)
        self.assertEqual(w.spec.joints[0].blend, 40)
        self.assertEqual(w.undo_stack.count(), n)
        # 左を押したまま右クリック → ボタンなしの移動ではドラッグが始まらない
        y = RULER_H + LANE_H + 20
        mouse(tl, "press", 40, y)
        tl.mousePressEvent(_press_event(40, y, Qt.RightButton))
        mouse(tl, "move", 120, y, button=Qt.NoButton)
        self.assertEqual(tl._state, "idle")
        self.assertIsNone(tl._pv_lay)
        w.close()


def _press_event(x, y, button):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    return QMouseEvent(QMouseEvent.MouseButtonPress, QPointF(x, y), QPointF(x, y), button,
                       button | Qt.LeftButton, Qt.NoModifier)


class TestMisc(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t86_window_state(self):
        """#8 #9 #12: 元に戻した設定の保存、消したブロックの後の再生位置、つなぎ目の選択でクリップ欄が無効。"""
        w = window("t86")
        w.open_new([WALK, RIGHT, LEFT])
        w.seq.list.setCurrentRow(-1)
        w._recompute()
        # #12 つなぎ目のコンボで選ぶと、クリップ欄は無効
        w.select_block(2)
        self.assertTrue(w.clip_start.isEnabled())
        w.joint_combo.setCurrentIndex(1 if w.joint_combo.currentIndex() != 1 else 0)
        self.assertEqual(w.sel_kind, "joint")
        self.assertFalse(w.clip_start.isEnabled())
        # #9 再生位置のあるブロックを消すと、消した場所の直後へ
        lay = w.seq_layout
        w.set_frame(lay.pos[1] + 30)
        w.select_block(1)
        w.delete_selected()
        self.assertEqual(w.timeline.frame, w.seq_layout.pos[1])
        # #8 元に戻した仕上げの設定が保存される
        w.set_finish(loop_enabled=True, loop_blend=7)
        self.assertEqual(w.settings.value("loop/blend"), 7)
        w.undo_stack.undo()
        w.settings.sync()
        self.assertFalse(w.spec.loop_enabled)
        self.assertIn(str(w.settings.value("loop/enabled")).lower(), ("false", "0"))
        w.close()

    @need(WALK, RIGHT, LEFT)
    def test_t87_clamped_blends_match_v2(self):
        """#17: 指定値が上限で切られる組み合わせでも、第 2 版の経路とビット一致。"""
        cache = sq.AssembleCache()
        cases = [
            ([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 69)], [100, 100], {}),
            ([(WALK, 10, 20), (RIGHT, 0, 61), (LEFT, 30, 34)], [40, 40], {"loop_enabled": True, "loop_blend": 100}),
            ([(WALK, 0, 76), (RIGHT, 50, 61)], [60], {"loop_enabled": True, "loop_root": "travel"}),
        ]
        for items, blends, kw in cases:
            spec = spec_of(items, blends, **kw)
            res = sq.assemble(spec, media(), cache=cache)
            assert_same(self, res.clip, old_compute(spec), str(items))


if __name__ == "__main__":
    unittest.main()
