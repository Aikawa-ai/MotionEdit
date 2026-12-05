"""T05〜T09: 読み込み、FK、回転ユーティリティ。"""
import unittest

import numpy as np

from motionedit.core import rotation as rot
from motionedit.core.motion import fk, load_clip

from . import oracle
from .samples import MB, WALK, need


class TestLoad(unittest.TestCase):
    @need(WALK, MB)
    def test_t05_load(self):
        c = load_clip(WALK)
        sk = c.skeleton
        self.assertEqual(c.n_frames, 77)
        self.assertEqual(c.fps, 30.0)
        self.assertEqual(len(sk.limb_indices()), 65)
        self.assertEqual(int(c.animated[:, 1].any(axis=1).sum()), 52)
        self.assertEqual(int(c.animated[:, 0].any(axis=1).sum()), 1)
        self.assertEqual(sk.names[c.root_index], "Hips")
        m = load_clip(MB)
        self.assertEqual(m.n_frames, 39)
        self.assertEqual(len(m.skeleton.limb_indices()), 77)
        limbs = m.skeleton.limb_indices()
        self.assertTrue(m.animated[limbs].all())
        self.assertEqual(m.skeleton.names[m.root_index], "Hips")


def _fk_vs_blender(path):
    c = load_clip(path)
    P, W = fk(c)
    d = oracle.blender_dump(path)
    names, ia, ib = oracle.common(c.skeleton.names, d["names"])
    pa = oracle.fbx_to_blender(P[:, ia])
    pb = d["pos"][:, ib]
    # 回転: FBX 座標の行列を Blender 座標へ(C = 基底変換)、ボーン軸の違いは無視して差分の変化で比べる
    C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    ra = np.einsum("ij,fbjk->fbik", C, oracle.normalize_columns(W[:, ia]))
    rb = d["rot"][:, ib]
    # Blender のボーン行列は休止時のボーン軸ぶんずれるので、フレーム 0 からの相対回転で比べる
    rel_a = np.einsum("fbij,bkj->fbik", ra, ra[0])
    rel_b = np.einsum("fbij,bkj->fbik", rb, rb[0])
    return names, np.linalg.norm(pa - pb, axis=-1), oracle.rot_angle_deg(rel_a, rel_b)


@unittest.skipUnless(oracle.available(), "Blender がありません")
class TestFkOracle(unittest.TestCase):
    @need(WALK)
    def test_t06_walk(self):
        names, dp, dr = _fk_vs_blender(WALK)
        self.assertLessEqual(dp.max(), 1e-5)

    @need(MB)
    def test_t07_mb(self):
        names, dp, dr = _fk_vs_blender(MB)
        self.assertLessEqual(dp.max(), 5e-3)
        for n in ("Hips", "Spine1", "Spine2"):
            if n in names:
                self.assertLessEqual(dp[:, names.index(n)].max(), 1e-5, n)
        self.assertLessEqual(dr.max(), 0.01)  # 実測 0.00035°

    @need(WALK)
    def test_t06_walk_rotation(self):
        names, dp, dr = _fk_vs_blender(WALK)
        self.assertLessEqual(dr.max(), 1e-3)  # 実測 0.00033°(指を含む全ボーン)


class TestRotation(unittest.TestCase):
    def test_t08_roundtrip(self):
        rng = np.random.default_rng(0)
        e = rng.uniform(-180, 180, (1000, 3))
        e[:, 1] = rng.uniform(-89, 89, 1000)
        for order in rot.ORDERS:
            with self.subTest(order=order):
                q = rot.euler_to_quat(e, order)
                m = rot.quat_to_mat(q)
                e2 = rot.quat_to_euler(q, order)
                m2 = rot.euler_to_mat(e2, order)
                self.assertLess(np.abs(m - m2).max(), 1e-12)
                # 主値の範囲では角度そのものも一致する(中間軸が ±90° 未満の場合)
                j = "XYZ".index(order[1])
                ok = np.abs(e[:, j]) < 89
                ee = e.copy()
                if j != 1:
                    continue
                self.assertLess(np.abs(e2[ok] - ee[ok]).max(), 1e-9)

    def test_t08_gimbal(self):
        for order in rot.ORDERS:
            e = np.zeros(3)
            e["XYZ".index(order[1])] = 90.0
            e["XYZ".index(order[0])] = 30.0
            m = rot.euler_to_mat(e, order)
            e2 = rot.mat_to_euler(m, order)
            self.assertLess(np.abs(rot.euler_to_mat(e2, order) - m).max(), 1e-6, order)

    def test_t08_mat_quat(self):
        rng = np.random.default_rng(1)
        q = rot.quat_normalize(rng.normal(size=(500, 4)))
        q2 = rot.mat_to_quat(rot.quat_to_mat(q))
        self.assertLess(np.abs(np.abs(np.sum(q * q2, -1)) - 1).max(), 1e-12)

    def test_t08_slerp_twist(self):
        a = rot.axis_angle_quat([0, 1, 0], 0.0)
        b = rot.axis_angle_quat([0, 1, 0], 1.2)
        np.testing.assert_allclose(rot.slerp(a, b, 0.0), a, atol=1e-12)
        np.testing.assert_allclose(rot.slerp(a, b, 1.0), b, atol=1e-12)
        mid = rot.slerp(a, b, 0.5)
        self.assertAlmostEqual(float(rot.quat_angle(a, mid)), 0.6, places=12)
        # 符号反転(最短経路)
        mid2 = rot.slerp(a, -b, 0.5)
        self.assertAlmostEqual(float(rot.quat_angle(a, mid2)), 0.6, places=12)
        th, unstable = rot.twist_angle(rot.axis_angle_quat([0, 1, 0], 2.5), [0, 1, 0])
        self.assertAlmostEqual(th, 2.5, places=12)
        self.assertFalse(unstable)
        # ひねり以外の回転が混ざっても、上軸まわりの成分を取り出せる
        q = rot.quat_mul(rot.axis_angle_quat([0, 1, 0], -1.0), rot.axis_angle_quat([1, 0, 0], 0.3))
        th, _ = rot.twist_angle(q, [0, 1, 0])
        self.assertAlmostEqual(th, -1.0, places=9)

    def test_t09_unroll(self):
        # Y 軸まわりに 3 周回る回転 + ゆっくり X
        F = 400
        ang = np.linspace(0, 3 * 360, F)
        e = np.stack([np.linspace(0, 40, F), np.zeros(F), ang], -1)
        for order in rot.ORDERS:
            with self.subTest(order=order):
                q = rot.euler_to_quat(e, order)
                principal = rot.quat_to_euler(q, order)
                un = rot.unroll_euler(principal, order, None)
                step = np.abs(np.diff(un, axis=0)).max()
                true_step = np.degrees(rot.quat_angle(q[1:], q[:-1])).max()
                self.assertLess(step, 3 * true_step + 1e-6)
                np.testing.assert_allclose(rot.euler_to_mat(un, order), rot.quat_to_mat(q), atol=1e-9)

    def test_t09_alternate_solution(self):
        # 等価な別解(X+180, 180-Y, Z+180)を混ぜたデータを連続に戻せる
        F = 50
        e = np.stack([np.linspace(10, 20, F), np.linspace(30, 40, F), np.linspace(-5, 5, F)], -1)
        mixed = e.copy()
        mixed[::2] = np.stack([e[::2, 0] + 180, 180 - e[::2, 1], e[::2, 2] + 180], -1)
        un = rot.unroll_euler(mixed, "XYZ", e[0])
        np.testing.assert_allclose(un, e, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
