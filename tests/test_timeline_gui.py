"""第 3 版 第 1 段の GUI(docs/design_timeline.md §6): T62〜T68。"""
import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from motionedit.core import sequence as sq
from motionedit.core.anim_writer import save_clip
from motionedit.core.motion import load_clip

from . import oracle
from .samples import LEFT, RIGHT, WALK, need, out_dir
from .test_sequence import assert_same, media, spec_of


def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def window(name):
    from PySide6.QtCore import QSettings

    from motionedit.gui.main_window import MainWindow
    ini = os.path.join(out_dir(name), "settings.ini")
    if os.path.exists(ini):
        os.remove(ini)
    w = MainWindow(settings=QSettings(ini, QSettings.IniFormat))
    w.quiet = True
    w.resize(1200, 760)
    w.show()
    app().processEvents()
    return w


def mouse(widget, kind, x, y, button=None, mods=None):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    button = Qt.LeftButton if button is None else button
    mods = Qt.NoModifier if mods is None else mods
    t = {"press": QMouseEvent.MouseButtonPress, "move": QMouseEvent.MouseMove,
         "release": QMouseEvent.MouseButtonRelease, "dbl": QMouseEvent.MouseButtonDblClick}[kind]
    buttons = Qt.NoButton if kind == "release" else button
    ev = QMouseEvent(t, QPointF(x, y), QPointF(x, y), button if kind != "move" else Qt.NoButton, buttons, mods)
    {"press": widget.mousePressEvent, "move": widget.mouseMoveEvent, "release": widget.mouseReleaseEvent,
     "dbl": widget.mouseDoubleClickEvent}[kind](ev)


class Recorder:
    def __init__(self, tl):
        self.ev = []
        for name in ("frameChanged", "selectionChanged", "trimPreview", "trimCommitted", "lapPreview",
                     "lapCommitted", "moveCommitted", "dragCancelled", "sourceRequested"):
            getattr(tl, name).connect(lambda *a, n=name: self.ev.append((n,) + a))

    def of(self, name):
        return [e[1:] for e in self.ev if e[0] == name]


def make_timeline(spec, width=800, ppf=4.0, scroll=0.0):
    from motionedit.gui.sequence_timeline import COLORS, SequenceTimeline
    app()
    tl = SequenceTimeline()
    tl.resize(width, 120)
    lay = sq.layout(spec)
    tl.set_content(spec, lay, [str(k) for k in range(len(spec.segs))], COLORS[:len(spec.segs)], n_out=lay.n_frames)
    tl.set_view(ppf, scroll)
    return tl, lay


def zt(z):
    return (z.kind, z.index)


class TestGeometry(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t62_hit_test(self):
        from motionedit.gui.sequence_timeline import RULER_H, LANE_H, ViewGeom, block_rect, hit_test, pill_rect
        for ppf in (0.5, 4.0, 17.3):
            for scroll in (-5.0, 0.0, 33.7):
                v = ViewGeom(ppf, scroll, 0, 800, 120)
                for d in range(-5, 300, 7):
                    self.assertEqual(v.d(v.x(d)), d, (ppf, scroll, d))
        spec = spec_of([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 1), (WALK, 0, 40)], [10, 0, 0])
        lay = sq.layout(spec)
        v = ViewGeom(4.0, 0.0, 0, 1200, 120)
        y = RULER_H + LANE_H + 20
        self.assertEqual(hit_test(lay, v, 100, 5).kind, "ruler")
        x0, x1 = pill_rect(lay, v, 0)
        self.assertEqual(zt(hit_test(lay, v, (x0 + x1) / 2, RULER_H + 5)), ("pill", 0))
        self.assertEqual(zt(hit_test(lay, v, x1 + 3, RULER_H + 5)), ("pill", 0))      # 左右 4 px 広げる
        xl, xr = block_rect(lay, v, 0)
        self.assertEqual(zt(hit_test(lay, v, xr - 2, y)), ("trim_out", 0))
        self.assertEqual(zt(hit_test(lay, v, (xl + xr) / 2 - 60, y)), ("body", 0))
        bl1, br1 = block_rect(lay, v, 1)
        self.assertEqual(zt(hit_test(lay, v, bl1 + 2, y)), ("trim_in", 1))
        # 重なり区間の本体: 中央より左は前、右は後ろ
        g = lay.junctions[0]
        mid = v.x((g.x0 + g.x1) / 2)
        self.assertEqual(zt(hit_test(lay, v, mid - 8, y)), ("body", 0))
        self.assertEqual(zt(hit_test(lay, v, mid + 8, y)), ("body", 1))
        # 突き合わせの境界: 左は前の trim_out、右(境界を含む)は後ろの trim_in
        _, br = block_rect(lay, v, 1)
        self.assertEqual(zt(hit_test(lay, v, br - 1, y)), ("trim_out", 1))
        self.assertEqual(zt(hit_test(lay, v, br, y)), ("trim_in", 2))
        # 幅の狭いブロック(2 フレーム = 8 px)は端の幅を 1/4 に
        nl, nr = block_rect(lay, v, 2)
        self.assertAlmostEqual(nr - nl, 8.0)
        self.assertEqual(zt(hit_test(lay, v, (nl + nr) / 2, y)), ("body", 2))
        self.assertEqual(hit_test(lay, v, 1190, y).kind, "none")
        self.assertEqual(hit_test(lay, v, 100, 118).kind, "none")


class TestDrags(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t63_drags(self):
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QKeyEvent

        from motionedit.gui.sequence_timeline import RULER_H, LANE_H, block_rect, pill_rect
        spec = spec_of([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 69)], [10, 10])
        y = RULER_H + LANE_H + 20
        # 右端を左へ 30 px → Δ = −8
        tl, lay = make_timeline(spec)
        rec = Recorder(tl)
        _, xr = block_rect(lay, tl.geom(), 0)
        mouse(tl, "press", xr - 1, y)
        mouse(tl, "move", xr - 16, y)
        mouse(tl, "move", xr - 31, y)
        self.assertEqual(rec.of("trimPreview")[-1], (0, 0, 68, "end"))
        self.assertEqual(rec.of("trimCommitted"), [])
        mouse(tl, "release", xr - 31, y)
        self.assertEqual(rec.of("trimCommitted"), [(0, 0, 68)])
        # 左端を右へ 20 px → start 5、スクロールを同じだけ戻す(左端がマウスに付いてくる)
        tl, lay = make_timeline(spec, ppf=8.0, scroll=20.0)
        self.assertAlmostEqual(tl.scroll, 20.0)
        rec = Recorder(tl)
        xl, _ = block_rect(lay, tl.geom(), 1)
        nxt0 = block_rect(lay, tl.geom(), 2)[0]
        mouse(tl, "press", xl + 1, y)
        mouse(tl, "move", xl + 25, y)                                           # Δ = 3
        self.assertEqual(rec.of("trimPreview")[-1], (1, 3, 61, "start"))
        self.assertAlmostEqual(tl.scroll, 17.0)
        _, lay_pv = tl.shown()
        self.assertAlmostEqual(block_rect(lay_pv, tl.geom(), 1)[0], xl + 24)    # 左端がマウスに付く
        self.assertAlmostEqual(block_rect(lay_pv, tl.geom(), 2)[0], nxt0)       # 後ろは画面上で動かない
        mouse(tl, "release", xl + 25, y)
        self.assertEqual(rec.of("trimCommitted"), [(1, 3, 61)])
        # つまみを左へ 20 px → 重なりが 5 増える
        tl, lay = make_timeline(spec)
        rec = Recorder(tl)
        x0, x1 = pill_rect(lay, tl.geom(), 0)
        c = (x0 + x1) / 2
        mouse(tl, "press", c, RULER_H + 6)
        mouse(tl, "move", c - 20, RULER_H + 6)
        mouse(tl, "release", c - 20, RULER_H + 6)
        self.assertEqual(rec.of("lapCommitted"), [(0, 15)])
        # ブロックを 2 つ先へ
        tl, lay = make_timeline(spec)
        rec = Recorder(tl)
        b0 = sum(block_rect(lay, tl.geom(), 0)) / 2
        b2 = sum(block_rect(lay, tl.geom(), 2)) / 2
        mouse(tl, "press", b0, y)
        mouse(tl, "move", b0 + 10, y)
        mouse(tl, "move", b2 + 20, y)
        mouse(tl, "release", b2 + 20, y)
        self.assertEqual(rec.of("moveCommitted"), [(0, 2)])
        # クリック(しきい値未満)は選択だけ
        rec.ev.clear()
        mouse(tl, "press", b2, y)
        mouse(tl, "move", b2 + 2, y)
        mouse(tl, "release", b2 + 2, y)
        self.assertEqual(rec.of("selectionChanged"), [("seg", 2)])
        self.assertEqual(rec.of("moveCommitted"), [])
        # 途中で Esc → 取り消し、確定なし
        tl, lay = make_timeline(spec, ppf=8.0, scroll=3.0)
        rec = Recorder(tl)
        _, xr = block_rect(lay, tl.geom(), 0)
        mouse(tl, "press", xr - 1, y)
        mouse(tl, "move", xr - 81, y)
        tl.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
        mouse(tl, "release", xr - 41, y)
        self.assertEqual(len(rec.of("dragCancelled")), 1)
        self.assertEqual(rec.of("trimCommitted"), [])
        self.assertIsNone(tl._pv_lay)
        self.assertAlmostEqual(tl.scroll, 3.0)
        # 再生位置へのスナップ(許容 2 フレーム)と、Alt で一時的にオフ
        for mods, want in ((None, 60), (Qt.AltModifier, 61)):
            tl, lay = make_timeline(spec)
            tl.set_frame(60)
            rec = Recorder(tl)
            _, xr = block_rect(lay, tl.geom(), 0)
            mouse(tl, "press", xr - 1, y)
            mouse(tl, "move", xr - 1 - 60, y, mods=mods)     # end 76 − 15 = 61
            mouse(tl, "release", xr - 61, y)
            self.assertEqual(rec.of("trimCommitted"), [(0, 0, want)], mods)
        # 目盛りのクリックは再生位置
        tl, lay = make_timeline(spec)
        rec = Recorder(tl)
        mouse(tl, "press", tl.geom().x(33), 5)
        mouse(tl, "release", tl.geom().x(33), 5)
        self.assertEqual(rec.of("frameChanged"), [(33,)])
        # ダブルクリックは素材表示
        mouse(tl, "dbl", b2, y)
        self.assertEqual(rec.of("sourceRequested"), [(2,)])


class TestWindowEditing(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t64_undo_redo(self):
        w = window("t64")
        w.open_new([WALK])
        self.assertEqual(w.undo_stack.count(), 0)
        s0 = w.spec
        r0 = w.result
        self.assertTrue(w.add_file(RIGHT))
        self.assertTrue(w.add_file(LEFT))
        w.seq.list.setCurrentRow(-1)
        w.set_frame(30)
        w.split_at_playhead()
        self.assertEqual(len(w.spec.segs), 4)
        w.seq_timeline.trimCommitted.emit(1, 0, 40)            # ドラッグの確定 = 1 手
        self.assertEqual(w.spec.segs[1].end, 40)
        w.seq_timeline.moveCommitted.emit(2, 3)
        w.joint_combo.setCurrentIndex(0)
        for v in (11, 12, 13):                                 # スピンの連続変更は 1 手
            w.blend_spin.setValue(v)
        w.loop_enable.setChecked(True)
        w._recompute()
        final = w.spec
        res_final = w.result
        self.assertEqual(w.undo_stack.count(), 2 + 1 + 1 + 1 + 1 + 1)
        self.assertEqual(final.joints[0].blend, 13)
        while w.undo_stack.canUndo():
            w.undo_stack.undo()
        w._recompute()
        self.assertEqual(w.spec, s0)
        assert_same(self, w.result, r0)
        while w.undo_stack.canRedo():
            w.undo_stack.redo()
        w._recompute()
        self.assertEqual(w.spec, final)
        assert_same(self, w.result, res_final)
        # 表示(st と一覧)も spec と食い違わない
        self.assertEqual([(e.start, e.end) for e in w.st.entries], [(s.start, s.end) for s in final.segs])
        self.assertEqual(w.seq.list.count(), len(final.segs))
        self.assertTrue(w.loop_enable.isChecked())
        w.open_new([WALK])
        self.assertEqual(w.undo_stack.count(), 0)
        w.close()

    @need(WALK, RIGHT, LEFT)
    def test_t65_keys(self):
        w = window("t65")
        w.open_new([WALK, RIGHT, LEFT])
        w.seq.list.setCurrentRow(-1)
        w._recompute()
        n0 = len(w.spec.segs)
        w.set_frame(30)
        w.act["split"].trigger()
        self.assertEqual(len(w.spec.segs), n0 + 1)
        self.assertTrue(sq.is_through(w.spec, 0))
        w.select_block(1)
        uid = w.spec.segs[1].uid
        w.act["copy"].trigger()
        w.act["paste"].trigger()                               # 選んだブロックの後ろ
        self.assertEqual(w.spec.segs[2].path, w.spec.segs[1].path)
        self.assertEqual((w.spec.segs[2].start, w.spec.segs[2].end), (w.spec.segs[1].start, w.spec.segs[1].end))
        w.act["dup"].trigger()
        self.assertEqual(len(w.spec.segs), n0 + 3)
        w.act["delete"].trigger()
        self.assertEqual(len(w.spec.segs), n0 + 2)
        self.assertNotIn(uid, [s.uid for s in w.spec.segs])
        w.undo_stack.undo()
        self.assertIn(uid, [s.uid for s in w.spec.segs])
        # Q / W: 再生位置のブロックを詰める
        w._recompute()
        w.select_block(0)
        w.set_frame(10)
        w.act["trim_start"].trigger()
        self.assertEqual(w.spec.segs[0].start, 10)
        w._recompute()
        self.assertEqual(w.timeline.frame, 0)
        w.set_frame(5)
        w.act["trim_end"].trigger()
        self.assertEqual((w.spec.segs[0].start, w.spec.segs[0].end), (10, 15))
        # Alt+→: 選んだブロックを後ろへ
        w.select_block(0)
        u0 = w.spec.segs[0].uid
        w.act["move_right"].trigger()
        self.assertEqual(w.spec.segs[1].uid, u0)
        # ↓ / ↑: 編集点
        w._recompute()
        w.set_frame(0)
        w.goto_edit_point(1)
        self.assertEqual(w.timeline.frame, w.seq_layout.pos[1])
        w.goto_edit_point(-1)
        self.assertEqual(w.timeline.frame, 0)
        # 入力欄にフォーカスがあるときは Delete でブロックを消さない
        w.select_block(0)
        n1 = len(w.spec.segs)
        w.activateWindow()
        w.clip_start.setFocus()
        app().processEvents()
        from PySide6.QtWidgets import QApplication
        if QApplication.focusWidget() is w.clip_start:
            w.act["delete"].trigger()
            self.assertEqual(len(w.spec.segs), n1)
        else:
            self.assertTrue(isinstance(w._typing(), bool))
        w.close()

    @need(WALK, RIGHT)
    def test_t66_source_handles_undo(self):
        w = window("t66")
        w.open_new([WALK, RIGHT])
        w.seq.list.setCurrentRow(1)
        app().processEvents()
        self.assertEqual(w.stack.currentIndex(), 0)            # タイムラインは常にシーケンス結果を表示
        self.assertEqual(w.sel_kind, "seg")
        self.assertEqual(w._sel_index(), 1)
        w.show_source(1)
        app().processEvents()
        self.assertEqual(w.stack.currentIndex(), 0)            # ソース表示でも下部タイムラインはシーケンス結果のまま
        self.assertTrue(w.source_monitor.isVisible())
        w._on_range(5, 40)
        w._recompute()
        self.assertEqual((w.spec.segs[1].start, w.spec.segs[1].end), (5, 40))
        w.undo_stack.undo()
        self.assertEqual((w.spec.segs[1].start, w.spec.segs[1].end), (0, 61))
        w.escape()
        self.assertFalse(w.source_monitor.isVisible())         # Esc でソースモニターを閉じる
        self.assertEqual(w.stack.currentIndex(), 0)
        w.close()


class TestZoom(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t67_zoom(self):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent

        from motionedit.gui.sequence_timeline import M
        spec = spec_of([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 69)], [10, 10])
        tl, lay = make_timeline(spec, ppf=6.0, scroll=10.0)
        xm = 300.0
        before = (xm - M) / tl.ppf + tl.scroll
        ev = QWheelEvent(QPointF(xm, 60), QPointF(xm, 60), QPoint(0, 0), QPoint(0, 240), Qt.NoButton,
                         Qt.ControlModifier, Qt.NoScrollPhase, False)
        tl.wheelEvent(ev)
        self.assertAlmostEqual(tl.ppf, 6.0 * 1.25 ** 2)
        self.assertAlmostEqual((xm - M) / tl.ppf + tl.scroll, before, places=6)
        tl.fit()
        v = tl.geom()
        self.assertGreaterEqual(v.x(0), M - 1e-6)
        self.assertLessEqual(v.x(lay.n_frames - 1), tl.width() - M + 1e-6)
        tl.set_view(8.0, 0.0)
        tl.set_frame(150, follow=True)
        x = tl.geom().x(150)
        self.assertTrue(M <= x <= tl.width() - M, x)
        # 修飾なしのホイールは横スクロール
        tl.set_view(8.0, 10.0)
        s0 = tl.scroll
        tl.wheelEvent(QWheelEvent(QPointF(xm, 60), QPointF(xm, 60), QPoint(0, 0), QPoint(0, -120), Qt.NoButton,
                                  Qt.NoModifier, Qt.NoScrollPhase, False))
        self.assertGreater(tl.scroll, s0)


@unittest.skipUnless(oracle.available(), "Blender がありません")
class TestTimelineOracle(unittest.TestCase):
    @need(WALK, RIGHT)
    def test_t68_blender(self):
        from .test_motion import _fk_vs_blender
        m = media()
        spec = spec_of([(WALK, 0, 76)], [])
        spec = sq.split(spec, 40, sq.next_uid(spec))           # 分割
        spec = sq.move(spec, 1, 0)                              # 後半を先に
        spec = sq.insert(spec, 1, sq.make_seg(sq.next_uid(spec), RIGHT, 62))
        spec = sq.trim(spec, 1, 5, 50)                          # 範囲を詰める
        spec = sq.set_joint(spec, 0, blend=8)
        spec = sq.set_joint(spec, 1, blend=0)
        res = sq.assemble(spec, m)
        dst = os.path.join(out_dir("t68"), "timeline_edit.fbx")
        save_clip(res.clip, dst, overwrite=True)
        out = load_clip(dst)
        self.assertEqual(out.n_frames, sq.layout(spec).n_frames)
        names, dp, dr = _fk_vs_blender(dst)
        self.assertLessEqual(dp.max(), 1e-4)
        self.assertEqual(len(oracle.blender_dump(dst)["pos"]), sq.layout(spec).n_frames)


if __name__ == "__main__":
    unittest.main()
