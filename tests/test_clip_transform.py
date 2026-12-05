"""クリップの 3D 位置・回転トランスフォーム(コア・プロジェクト保存・GUI プロパティ)のテスト。"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from motionedit.core import ops
from motionedit.core import sequence as sq
from motionedit.core.motion import fk, load_clip
from motionedit.core.project import load_project, save_project

from .samples import MB, WALK, need, out_dir
from .test_timeline_gui import app, window


class TestClipTransform(unittest.TestCase):
    @need(MB)
    def test_apply_clip_transform_and_assemble(self):
        c = load_clip(MB)
        # すべて 0 なら同じクリップ
        self.assertIs(ops.apply_clip_transform(c), c)
        # X=+0.5m, Y=+0.3m, Z=-0.4m, Yaw=90°
        c2 = ops.apply_clip_transform(c, tx=0.5, ty=0.3, tz=-0.4, ry=90.0)
        P1, _ = fk(c)
        P2, _ = fk(c2)
        scale = c.skeleton.unit_scale / 100.0
        r = c.root_index
        # フレーム 0 はピボットなので正確に (+0.5, +0.3, -0.4) m 移動
        np.testing.assert_allclose((P2[0, r] - P1[0, r]) * scale, [0.5, 0.3, -0.4], atol=1e-4)

        # SeqSpec の set_transform + assemble + プロジェクト保存/復元
        seg = sq.make_seg(1, MB, c.n_frames)
        spec = sq.SeqSpec((seg,), ())
        spec2 = sq.set_transform(spec, 0, tx=0.5, ty=0.3, tz=-0.4, rx=5.0, ry=90.0, rz=-3.0)
        self.assertTrue(sq.has_transform(spec2.segs[0]))
        res = sq.assemble(spec2, {os.path.abspath(MB): c})
        self.assertIsNotNone(res.clip)
        self.assertEqual(res.clip.n_frames, c.n_frames)

        # .meproj ラウンドトリップ
        proj = os.path.join(out_dir("clip_xf"), "xf.meproj")
        save_project(proj, spec2)
        loaded = load_project(proj)
        self.assertEqual(sq.seg_transform(loaded.spec.segs[0]), sq.seg_transform(spec2.segs[0]))

    @need(MB, WALK)
    def test_clip_inspector_gui(self):
        app()
        w = window("clip_xf_gui")
        w.open_new([MB])
        w.add_file(MB)
        w.seq.list.setCurrentRow(-1)
        w.select_block(1)
        ins = w.clip_inspector
        self.assertTrue(ins.pos_x.spin.isEnabled())
        ins.pos_x.spin.setValue(0.75)
        ins.rot_y.spin.setValue(90.0)
        self.assertAlmostEqual(w.spec.segs[1].tx, 0.75, places=4)
        self.assertAlmostEqual(w.spec.segs[1].ry, 90.0, places=4)
        self.assertTrue(ins.reset_xf_btn.isEnabled())
        # クイック +90°
        ins._nudge_yaw(90.0)
        self.assertAlmostEqual(w.spec.segs[1].ry, 180.0, places=4)
        # リセット → Undo で戻る
        ins.reset_xf_btn.click()
        self.assertFalse(sq.has_transform(w.spec.segs[1]))
        w.undo_stack.undo()
        self.assertAlmostEqual(w.spec.segs[1].ry, 180.0, places=4)
        w.close()


if __name__ == "__main__":
    unittest.main()
