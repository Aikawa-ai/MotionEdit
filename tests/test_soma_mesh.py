"""SOMA キャラクターメッシュの抽出・スキニング行列・表示モード切替のテスト。"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from motionedit.core.motion import fk, load_clip
from motionedit.core.soma_mesh import SomaMesh, compute_skin_matrices
from motionedit.mb import paths

from .samples import MB, WALK, need, out_dir
from .test_timeline_gui import window


class TestSomaMesh(unittest.TestCase):
    @need(MB, WALK)
    def test_extract_and_skin_matrices(self):
        root = paths.mb_root()
        if not os.path.isfile(paths.soma_usd_path(root)) or not os.path.isfile(paths.mb_python(root)):
            self.skipTest("MotionBricks が見つかりません")
        d = out_dir("soma_mesh_unit")
        old_data = os.environ.get("MOTIONEDIT_MB_DATA")
        old_mesh = os.environ.get("MOTIONEDIT_SOMA_MESH")
        try:
            os.environ["MOTIONEDIT_MB_DATA"] = d
            os.environ.pop("MOTIONEDIT_SOMA_MESH", None)
            p = paths.extract_soma_mesh(root, force=True)
            self.assertTrue(os.path.isfile(p))
            mesh = SomaMesh.load(p)
            self.assertEqual(mesh.n_joints, 77)
            self.assertEqual(mesh.n_verts, 18056)
            self.assertEqual(mesh.n_tris, 36108)
            # ウェイト和 = 1.0
            np.testing.assert_allclose(mesh.joint_weights.sum(axis=1), 1.0, atol=1e-5)
            # rest_to_bind は直交行列
            eye = np.broadcast_to(np.eye(3, dtype=np.float32), (77, 3, 3))
            np.testing.assert_allclose(np.einsum("jik,jlk->jil", mesh.rest_to_bind, mesh.rest_to_bind), eye, atol=1e-4)

            # SOMA クリップでスキニング行列を計算
            c = load_clip(MB)
            P, W = fk(c)
            P = P * (c.skeleton.unit_scale / 100.0)
            M = compute_skin_matrices(c, mesh, P, W)
            self.assertIsNotNone(M)
            self.assertEqual(M.shape, (c.n_frames, 77, 4, 4))
            self.assertTrue(np.isfinite(M).all())

            # 非 SOMA クリップでは None
            cw = load_clip(WALK)
            Pw, Ww = fk(cw)
            self.assertIsNone(compute_skin_matrices(cw, mesh, Pw, Ww))
        finally:
            if old_data is None:
                os.environ.pop("MOTIONEDIT_MB_DATA", None)
            else:
                os.environ["MOTIONEDIT_MB_DATA"] = old_data
            if old_mesh is None:
                os.environ.pop("MOTIONEDIT_SOMA_MESH", None)
            else:
                os.environ["MOTIONEDIT_SOMA_MESH"] = old_mesh

    @need(MB)
    def test_display_mode_switcher(self):
        w = window("soma_mode")
        self.assertEqual(w.view.display_mode, "mesh")
        w.set_display_mode("both")
        self.assertEqual(w.view.display_mode, "both")
        self.assertEqual(w.display_combo.currentData(), "both")
        w.set_display_mode("bones")
        self.assertEqual(w.view.display_mode, "bones")
        self.assertEqual(w.display_combo.currentData(), "bones")
        w.set_display_mode("mesh")
        self.assertEqual(w.view.display_mode, "mesh")
        w.close()


if __name__ == "__main__":
    unittest.main()
