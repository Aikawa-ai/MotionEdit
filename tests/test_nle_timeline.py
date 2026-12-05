"""FilmCraft 風タイムライン切り貼り操作のテスト(ツール・複数選択・自由なすき間配置・JKL)。"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from motionedit.core import sequence as sq

from .samples import LEFT, MB, RIGHT, WALK, need
from .test_sequence import assert_same, media, spec_of
from .test_timeline_gui import Recorder, make_timeline, mouse, window


class TestNleCore(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_slip_and_roll(self):
        spec = spec_of([(WALK, 10, 40), (RIGHT, 10, 40), (LEFT, 0, 50)], [0, 0])
        # slip: 長さ(31)を保ったまま範囲だけずらす
        s1 = sq.slip(spec, 0, 5)
        self.assertEqual((s1.segs[0].start, s1.segs[0].end), (15, 45))
        self.assertEqual(sq.seg_len(s1.segs[0]), sq.seg_len(spec.segs[0]))
        # 上下限クランプ
        s_lo = sq.slip(spec, 0, -999)
        self.assertEqual((s_lo.segs[0].start, s_lo.segs[0].end), (0, 30))
        s_hi = sq.slip(spec, 0, 999)
        self.assertEqual(s_hi.segs[0].end, spec.segs[0].src_frames - 1)
        self.assertEqual(sq.seg_len(s_hi.segs[0]), 31)

        # roll: 合計フレーム数を保ったまま境界を移動
        lay0 = sq.layout(spec)
        r1 = sq.roll(spec, 0, 6)
        self.assertEqual(r1.segs[0].end, 46)
        self.assertEqual(r1.segs[1].start, 16)
        self.assertEqual(sq.layout(r1).n_frames, lay0.n_frames)
        r2 = sq.roll(spec, 0, -999)
        self.assertEqual(r2.segs[1].start, 0)
        self.assertEqual(r2.segs[0].end, 30)
        self.assertEqual(sq.layout(r2).n_frames, lay0.n_frames)

    @need(WALK, RIGHT, LEFT)
    def test_remove_many_and_move_many(self):
        spec = spec_of([(WALK, 0, 20), (RIGHT, 0, 20), (LEFT, 0, 20), (WALK, 21, 40)], [0, 0, 0])
        uids = [s.uid for s in spec.segs]
        rm = sq.remove_many(spec, [0, 2])
        self.assertEqual([s.uid for s in rm.segs], [uids[1], uids[3]])
        self.assertEqual(len(rm.joints), 1)

        mv = sq.move_many(spec, [0, 2], 2)
        self.assertEqual([s.uid for s in mv.segs], [uids[1], uids[3], uids[0], uids[2]])
        mv0 = sq.move_many(spec, [1, 3], 0)
        self.assertEqual([s.uid for s in mv0.segs], [uids[1], uids[3], uids[0], uids[2]])

    @need(WALK, RIGHT, LEFT)
    def test_remove_leave_gap(self):
        # 中間ブロックが 28 フレーム → 削除後に 28 フレームのすき間が残る
        spec = spec_of([(WALK, 0, 20), (RIGHT, 0, 27), (LEFT, 0, 20)], [0, 0])
        out = sq.remove_leave_gap(spec, 1)
        self.assertEqual(len(out.segs), 2)
        self.assertEqual(out.joints[0].gap, 28)
        # 端のブロックは通常の削除
        edge = sq.remove_leave_gap(spec, 0)
        self.assertEqual(len(edge.segs), 2)
        self.assertEqual(edge.joints[0].gap, 0)
        # 短すぎる中間ブロック(5 f)は gap=0
        short = spec_of([(WALK, 0, 20), (RIGHT, 0, 4), (LEFT, 0, 20)], [0, 0])
        out_s = sq.remove_leave_gap(short, 1)
        self.assertEqual(out_s.joints[0].gap, 0)


class TestNleTimelineWidget(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_razor_slip_roll_slide(self):
        from motionedit.gui.sequence_timeline import RULER_H, LANE_H, block_rect
        spec = spec_of([(WALK, 10, 50), (RIGHT, 10, 50), (LEFT, 10, 50)], [0, 0])
        y = RULER_H + LANE_H + 20

        # レーザーツール: ホバーとクリックで splitRequested
        tl, lay = make_timeline(spec)
        splits = []
        tl.splitRequested.connect(splits.append)
        tl.set_tool("razor")
        x_cut = tl.geom().x(20 - 0.5)
        mouse(tl, "move", x_cut, y)
        self.assertTrue(tl._razor_ok)
        mouse(tl, "press", x_cut, y)
        mouse(tl, "release", x_cut, y)
        self.assertEqual(len(splits), 1)
        self.assertEqual(splits[0], 20)

        # スリップツール: 左へ 20 px (= 5 f) ドラッグ → start/end が +5
        tl, lay = make_timeline(spec)
        rec = Recorder(tl)
        tl.set_tool("slip")
        cx = sum(block_rect(lay, tl.geom(), 0)) / 2
        mouse(tl, "press", cx, y)
        mouse(tl, "move", cx - 20, y)
        mouse(tl, "release", cx - 20, y)
        self.assertEqual(rec.of("trimCommitted"), [(0, 15, 55)])

        # ロールツール: 境界を右へ 16 px (= 4 f) ドラッグ → rollCommitted(0, 4)
        tl, lay = make_timeline(spec)
        rolls = []
        tl.rollCommitted.connect(lambda k, d: rolls.append((k, d)))
        tl.set_tool("roll")
        _, xr0 = block_rect(lay, tl.geom(), 0)
        mouse(tl, "press", xr0, y)
        mouse(tl, "move", xr0 + 16, y)
        mouse(tl, "release", xr0 + 16, y)
        self.assertEqual(rolls, [(0, 4)])

        # すき間配置ツール(slide): ブロック 1 を右へ 80 px (= 20 f) ドラッグ → lapCommitted(0, -20)
        tl, lay = make_timeline(spec)
        tl.gap_ok = lambda _k: (True, "")
        rec = Recorder(tl)
        tl.set_tool("slide")
        c1 = sum(block_rect(lay, tl.geom(), 1)) / 2
        mouse(tl, "press", c1, y)
        mouse(tl, "move", c1 + 80, y)
        mouse(tl, "release", c1 + 80, y)
        self.assertEqual(rec.of("lapCommitted"), [(0, -20)])

        # 選択ツール + Shift+本体ドラッグでも同様にすき間配置
        from PySide6.QtCore import Qt
        tl, lay = make_timeline(spec)
        tl.gap_ok = lambda _k: (True, "")
        rec = Recorder(tl)
        c1 = sum(block_rect(lay, tl.geom(), 1)) / 2
        mouse(tl, "press", c1, y, mods=Qt.ShiftModifier)
        mouse(tl, "move", c1 + 112, y, mods=Qt.ShiftModifier)   # 28 f
        mouse(tl, "release", c1 + 112, y, mods=Qt.ShiftModifier)
        self.assertEqual(rec.of("lapCommitted"), [(0, -28)])

    @need(WALK, RIGHT, LEFT)
    def test_multi_select_and_marquee(self):
        from PySide6.QtCore import Qt
        from motionedit.gui.sequence_timeline import RULER_H, LANE_H, block_rect
        spec = spec_of([(WALK, 0, 30), (RIGHT, 0, 30), (LEFT, 0, 30)], [0, 0])
        y = RULER_H + LANE_H + 20
        tl, lay = make_timeline(spec, width=800, ppf=4.0)
        c0 = sum(block_rect(lay, tl.geom(), 0)) / 2
        c2 = sum(block_rect(lay, tl.geom(), 2)) / 2

        # Ctrl+クリックで非連続複数選択
        mouse(tl, "press", c0, y)
        mouse(tl, "release", c0, y)
        self.assertEqual(tl.sel_indices, {0})
        mouse(tl, "press", c2, y, mods=Qt.ControlModifier)
        mouse(tl, "release", c2, y, mods=Qt.ControlModifier)
        self.assertEqual(tl.sel_indices, {0, 2})

        # Shift+クリックで範囲選択
        mouse(tl, "press", c0, y)
        mouse(tl, "release", c0, y)
        mouse(tl, "press", c2, y, mods=Qt.ShiftModifier)
        mouse(tl, "release", c2, y, mods=Qt.ShiftModifier)
        self.assertEqual(tl.sel_indices, {0, 1, 2})

        # 複数選択中のドラッグで moveManyCommitted
        moved = []
        tl.moveManyCommitted.connect(lambda p, d: moved.append((p, d)))
        tl.set_selected_indices([0, 1])
        mouse(tl, "press", c0, y)
        mouse(tl, "move", c2 + 40, y)
        mouse(tl, "release", c2 + 40, y)
        self.assertEqual(moved, [((0, 1), 1)])

        # 空き領域からのマーキー選択
        tl.set_selection("none", -1)
        x_empty = block_rect(lay, tl.geom(), 2)[1] + 40
        mouse(tl, "press", x_empty, y)
        mouse(tl, "move", c0, y)
        mouse(tl, "release", c0, y)
        self.assertEqual(tl.sel_indices, {0, 1, 2})


class TestNleWindow(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_window_nle_workflows(self):
        w = window("nle_win")
        w.open_new([WALK])
        w.add_file(RIGHT)
        w.add_file(LEFT)
        w.seq.list.setCurrentRow(-1)
        r0 = w.result

        # ツール切替と Esc で選択ツールへ戻る
        w.set_tool("razor")
        self.assertEqual(w.seq_timeline.tool, "razor")
        self.assertTrue(w.tool_buttons["razor"].isChecked())
        w.escape()
        self.assertEqual(w.seq_timeline.tool, "select")
        self.assertTrue(w.tool_buttons["select"].isChecked())

        # レーザーツールによる任意フレーム分割 → 結果ビット一致
        w.split_at_frame(25)
        self.assertEqual(len(w.spec.segs), 4)
        assert_same(self, w.result, r0)
        w.undo_stack.undo()
        self.assertEqual(len(w.spec.segs), 3)

        # 全選択 → 複製 → 複数削除 → Undo 1 回で戻る
        w.select_all()
        self.assertEqual(len(w._sel_indices()), 3)
        w.duplicate_selected()
        self.assertEqual(len(w.spec.segs), 6)
        w.seq_timeline._select_set({1, 3, 5})
        w.delete_selected()
        self.assertEqual(len(w.spec.segs), 3)
        w.undo_stack.undo()
        self.assertEqual(len(w.spec.segs), 6)
        w.undo_stack.undo()
        self.assertEqual(len(w.spec.segs), 3)

        # JKL シャトル
        w.shuttle(1)
        self.assertTrue(w.timer.isActive())
        self.assertEqual(w._play_rate, 1.0)
        w.shuttle(1)
        self.assertEqual(w._play_rate, 2.0)
        w.shuttle(-1)
        self.assertEqual(w._play_rate, -1.0)
        w.stop()
        self.assertFalse(w.timer.isActive())
        self.assertEqual(w._play_rate, 1.0)
        w.close()

    @need(MB)
    def test_delete_leave_gap_soma(self):
        w = window("nle_gap")
        w.open_new([MB])
        w.add_file(MB)
        w.add_file(MB)
        w.seq.list.setCurrentRow(-1)
        # SOMA 判定を許可して中間ブロックをすき間を残して削除
        w.gap_ok = lambda _k: (True, "")
        w.select_block(1)
        w.delete_leave_gap()
        self.assertEqual(len(w.spec.segs), 2)
        self.assertIn(w.spec.joints[0].gap, sq.GAP_FRAMES)
        w.undo_stack.undo()
        self.assertEqual(len(w.spec.segs), 3)
        w.close()


if __name__ == "__main__":
    unittest.main()
