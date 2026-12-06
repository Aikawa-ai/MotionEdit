"""BVH 読み込み・FK・タイムライン編集・書き出しの単体テスト。"""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from motionedit.core import anim_writer, bvh, ops
from motionedit.core import sequence as sq
from motionedit.core.motion import fk, load_clip

_SAMPLE_BVH = """\
HIERARCHY
ROOT Root
{
  OFFSET 0.000000 0.000000 0.000000
  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
  JOINT Hips
  {
    OFFSET 0.000000 95.000000 0.000000
    CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
    JOINT Spine1
    {
      OFFSET 0.000000 15.000000 0.000000
      CHANNELS 3 Zrotation Yrotation Xrotation
      JOINT Head
      {
        OFFSET 0.000000 35.000000 0.000000
        CHANNELS 3 Zrotation Yrotation Xrotation
        End Site
        {
          OFFSET 0.000000 15.000000 0.000000
        }
      }
    }
  }
}
MOTION
Frames: 5
Frame Time: 0.0333333
0 0 0 0 0 0  0 95 0 0 0 0   0 10 0   0 0 5
0 0 0 0 0 0  2 95 0 0 5 0   0 20 0   0 0 10
0 0 0 0 0 0  4 95 0 0 10 0  0 30 0   0 0 15
0 0 0 0 0 0  6 95 0 0 15 0  0 40 0   0 0 20
0 0 0 0 0 0  8 95 0 0 20 0  0 50 0   0 0 25
"""


class TestBvhSupport(unittest.TestCase):
    def test_load_fk_edit_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "sample.bvh")
            with open(src, "w", encoding="utf-8") as f:
                f.write(_SAMPLE_BVH)

            clip = load_clip(src)
            self.assertEqual(clip.n_frames, 5)
            self.assertAlmostEqual(clip.fps, 30.0, places=3)
            self.assertEqual(clip.skeleton.names, ("Root", "Hips", "Spine1", "Head"))
            self.assertEqual(clip.skeleton.unit_scale, 1.0)
            self.assertEqual(clip.root_index, 1)  # Hips

            # FK 確認: フレーム 0 の Head は Y = 95 + 15 + 35 = 145 cm
            pts, _ = fk(clip)
            self.assertEqual(pts.shape, (5, 4, 3))
            self.assertAlmostEqual(float(pts[0, 1, 1]), 95.0, places=3)
            self.assertAlmostEqual(float(pts[0, 3, 1]), 145.0, places=3)

            # トリム & 連結 & BVH 書き出しの往復検証
            seg = sq.make_seg(1, src, clip.n_frames, 1, 4)
            spec = sq.SeqSpec((seg,), ())
            res = sq.assemble(spec, {seg.path: clip})
            self.assertEqual(res.clip.n_frames, 4)

            dst = os.path.join(td, "out.bvh")
            anim_writer.save_clip(res.clip, dst, overwrite=True)
            reloaded = load_clip(dst)
            self.assertEqual(reloaded.n_frames, 4)
            self.assertTrue(np.allclose(fk(reloaded)[0], fk(res.clip)[0], atol=1e-2))

    def test_bvh_gui_import(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from motionedit.gui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        w = MainWindow()
        w.quiet = True
        try:
            with tempfile.TemporaryDirectory() as td:
                src = os.path.join(td, "gui_sample.bvh")
                with open(src, "w", encoding="utf-8") as f:
                    f.write(_SAMPLE_BVH)
                w.handle_dropped_fbx([src], target="timeline")
                app.processEvents()
                self.assertEqual(len(w.spec.segs), 1)
                self.assertIsNotNone(w.result)
                self.assertEqual(w.result.n_frames, 5)
        finally:
            w.audio_player.stop()
            w.undo_stack.setClean()
            w.close()

    def test_auto_unit_and_fps_conversion_between_fbx_and_bvh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_bvh = os.path.join(td, "bvh_120_cm.bvh")
            # 120 fps, cm (unit_scale=1.0), 9 frames (= 8/120 = 1/15 s -> 30fps で 3 フレーム)
            bvh_text = _SAMPLE_BVH.replace("Frames: 5", "Frames: 9").replace("Frame Time: 0.0333333", "Frame Time: 0.00833333")
            extra_rows = "\n".join([
                "0 0 0 0 0 0  10 95 0 0 25 0  0 55 0   0 0 28",
                "0 0 0 0 0 0  12 95 0 0 30 0  0 60 0   0 0 30",
                "0 0 0 0 0 0  14 95 0 0 35 0  0 65 0   0 0 32",
                "0 0 0 0 0 0  16 95 0 0 40 0  0 70 0   0 0 35",
            ]) + "\n"
            with open(src_bvh, "w", encoding="utf-8") as f:
                f.write(bvh_text + extra_rows)

            clip_bvh = load_clip(src_bvh)
            self.assertAlmostEqual(clip_bvh.fps, 120.0, places=2)
            self.assertEqual(clip_bvh.skeleton.unit_scale, 1.0)

            # メートル単位 (unit_scale=100.0)・30 fps・Root ラッパー無しの参照クリップを作成
            clip_m30 = ops.convert_clip_units(ops.resample_clip_fps(clip_bvh, 30.0), 100.0)
            self.assertAlmostEqual(clip_m30.fps, 30.0, places=2)
            self.assertEqual(clip_m30.skeleton.unit_scale, 100.0)
            self.assertEqual(clip_m30.n_frames, 3)

            # 単位(100.0 vs 1.0)と FPS(30 vs 120)が違っても自動変換して連結できる
            merged = ops.concat(clip_m30, clip_bvh, blend_frames=1, align="position")
            self.assertEqual(merged.skeleton.unit_scale, 100.0)
            self.assertAlmostEqual(merged.fps, 30.0, places=2)
            self.assertEqual(merged.n_frames, 5)
            pts, _ = fk(merged)
            # Hips の高さがメートル単位 (0.95m) に揃っていること
            self.assertAlmostEqual(float(pts[-1, 1, 1]), 0.95, places=2)


if __name__ == "__main__":
    unittest.main()
