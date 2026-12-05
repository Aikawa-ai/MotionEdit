"""メディアビン(素材一覧)・ソースプレビュー・I/O 3 点編集・ドロップ挿入のテスト。"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from .samples import LEFT, RIGHT, WALK, need
from .test_timeline_gui import app, window


class TestMediaBin(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_bin_import_preview_io_and_insert(self):
        app()
        w = window("media_bin_io")
        # ビンに追加してもタイムラインは空のまま、最初の素材が独立ソースモニターに開く（下段タイムラインは維持）
        n = w.import_to_bin([WALK, RIGHT, LEFT])
        self.assertEqual(n, 3)
        self.assertEqual(len(w.spec.segs), 0)
        self.assertEqual(w.media_bin.list.count(), 3)
        self.assertIsNotNone(w._bin_preview_path)
        self.assertTrue(w.source_monitor.isVisible())
        self.assertEqual(w.stack.currentIndex(), 0)

        # フィルタリング
        w.media_bin.filter_edit.setText(os.path.basename(WALK))
        self.assertEqual(w.media_bin.list.count(), 1)
        w.media_bin.filter_edit.setText("")
        self.assertEqual(w.media_bin.list.count(), 3)

        # WALK をソースモニターで開き、I/O で 10..40 に設定して 3 点挿入
        walk_abs = os.path.abspath(WALK)
        w.preview_bin_media(walk_abs)
        self.assertTrue(w.source_monitor.isVisible())
        self.assertEqual(w.source_monitor.path, walk_abs)
        w.source_monitor.set_frame(10)
        w.mark_in()
        w.source_monitor.set_frame(40)
        w.mark_out()
        self.assertEqual(w.bin_marks[walk_abs], (10, 40))
        self.assertEqual((w.source_monitor.in_frame, w.source_monitor.out_frame), (10, 40))

        w.insert_preview_to_timeline()
        self.assertEqual(w.stack.currentIndex(), 0)
        self.assertEqual(len(w.spec.segs), 1)
        self.assertEqual((w.spec.segs[0].start, w.spec.segs[0].end), (10, 40))
        # 挿入後もソースモニターは開いたまま続けて範囲指定できる
        self.assertTrue(w.source_monitor.isVisible())

        # タイムラインへのドロップ挿入(先頭 0、末尾 2)
        w.seq_timeline.mediaDropped.emit(os.path.abspath(RIGHT), 0)
        self.assertEqual(len(w.spec.segs), 2)
        self.assertEqual(os.path.normcase(w.spec.segs[0].path), os.path.normcase(os.path.abspath(RIGHT)))

        # Undo で戻る
        w.undo_stack.undo()
        self.assertEqual(len(w.spec.segs), 1)

        # 使用中(WALK)はビンから削除不可、未使用(LEFT)は削除可
        self.assertFalse(w.remove_from_bin(WALK))
        self.assertTrue(w.remove_from_bin(LEFT))
        self.assertEqual(w.media_bin.list.count(), 2)

        # In/Out リセット & Esc でソースモニターを閉じる
        w.reset_bin_marks(WALK)
        self.assertEqual(w.bin_marks[walk_abs], (0, w.media[walk_abs].n_frames - 1))
        self.assertEqual((w.source_monitor.in_frame, w.source_monitor.out_frame),
                         (0, w.media[walk_abs].n_frames - 1))
        w.preview_bin_media(walk_abs)
        self.assertTrue(w.source_monitor.isVisible())
        w.escape()
        self.assertFalse(w.source_monitor.isVisible())
        self.assertIsNone(w._bin_preview_path)
        self.assertEqual(w.stack.currentIndex(), 0)
        w.close()

    @need(WALK, RIGHT)
    def test_source_markers_clip_markers_and_zoom_bar(self):
        from motionedit.core import sequence as sq
        app()
        w = window("media_bin_markers_zoom")
        w.import_to_bin([WALK, RIGHT])
        walk_abs = os.path.abspath(WALK)
        w.preview_bin_media(walk_abs)

        # ソースマーカー追加 → bin_markers & seq_timeline.clip_markers へ同期
        w.source_monitor.set_frame(15)
        self.assertTrue(w.source_monitor.toggle_marker())
        self.assertIn(15, w.bin_markers.get(walk_abs, {}))
        self.assertIn(15, w.source_monitor.timeline.markers)
        norm_walk = sq.norm_path(walk_abs)
        self.assertIn(15, w.seq_timeline.clip_markers.get(norm_walk, {}))

        # 10..40 を切り出して挿入 → ソースマーカー 15 がクリップ範囲内として引き継がれる
        w.source_monitor.set_frame(10)
        w.mark_in()
        w.source_monitor.set_frame(40)
        w.mark_out()
        w.insert_preview_to_timeline()
        self.assertEqual(len(w.spec.segs), 1)
        self.assertIn(15, w.seq_timeline.clip_markers.get(norm_walk, {}))

        # 同じフレームでトグルすると削除
        w.source_monitor.set_frame(15)
        self.assertFalse(w.source_monitor.toggle_marker())
        self.assertNotIn(15, w.bin_markers.get(walk_abs, {}))
        self.assertNotIn(15, w.seq_timeline.clip_markers.get(norm_walk, {}))

        # 下部ズームバーが統合され、viewRangeChanged / fitRequested でタイムラインと同期
        self.assertIsNotNone(w.zoom_bar)
        self.assertFalse(w.seq_scroll.isVisible())
        w.zoom_bar.viewRangeChanged.emit(40.0, 5.0)
        self.assertAlmostEqual(w.seq_timeline.ppf, 40.0, places=3)
        self.assertAlmostEqual(w.seq_timeline.scroll, 5.0, places=3)
        w.zoom_bar.fitRequested.emit()
        app().processEvents()
        w.close()


if __name__ == "__main__":
    unittest.main()
