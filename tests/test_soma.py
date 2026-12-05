"""第 3 版 第 2 段: SOMA の変換・すき間の配置・入力と結果の対応・仮の補間(T69〜T73)。"""
import os
import unittest

import numpy as np

from motionedit.core import ops
from motionedit.core import sequence as sq
from motionedit.core.gen import GenStore, GapRequest
from motionedit.core.motion import find_root_bone, fk, load_clip

from .mbfix import fake_result, have_mb, have_ref, need_ref, real_env, ref
from .samples import MB, RIGHT, WALK, need

_CLIPS: dict = {}


def clip(p):
    if p not in _CLIPS:
        _CLIPS[p] = load_clip(p)
    return _CLIPS[p]


def media(*ps):
    return {os.path.abspath(p): clip(p) for p in ps}


def seg(uid, p, s, e):
    return sq.Seg(uid, os.path.abspath(p), s, e, clip(p).n_frames)


def rot_deg(Ra, Rb):
    """弦の長さからの角度(arccos は 0 付近で条件が悪い)。"""
    d = np.linalg.norm(np.asarray(Ra, float) - np.asarray(Rb, float), axis=(-2, -1)) / (2 * np.sqrt(2))
    return np.degrees(2 * np.arcsin(np.clip(d, 0, 1)))


class TestSomaConvert(unittest.TestCase):
    @need_ref
    @need(MB, WALK)
    def test_t69_roundtrip(self):
        from motionedit.core.soma import _map, fbx_to_soma, soma_check, soma_to_clip, soma_world_of_clip
        r = ref()
        c = clip(MB)
        self.assertIsNone(soma_check(c, r))
        self.assertIsNotNone(soma_check(clip(WALK), r))
        poses = fbx_to_soma(c, r)
        self.assertEqual(poses.shape, (c.n_frames, 77, 7))
        back = soma_to_clip(poses, c, r)
        pa, Ra = soma_world_of_clip(c, r)
        pb, Rb = soma_world_of_clip(back, r)
        self.assertLessEqual(np.abs(pa - pb).max(), 1e-5)
        self.assertLessEqual(rot_deg(Ra, Rb).max(), 1e-3)
        # ルート以外のローカル位置は基準のとおり(骨の長さが変わらない)
        nonroot = [j for j, p in enumerate(r.parents) if p >= 0]
        self.assertLessEqual(np.abs(poses[:, nonroot, :3] - r.local_pos[None, nonroot]).max(), 5e-3)
        O = _map(c, r).O
        self.assertLessEqual(np.abs(np.einsum("jab,jac->jbc", O, O) - np.eye(3)).max(), 1e-6)

    @need_ref
    @need(MB)
    @unittest.skipUnless(have_mb(), "MotionBricks の .venv がありません")
    def test_t70_against_motionbricks_loader(self):
        from motionedit.core.soma import soma_world, soma_world_of_clip
        from motionedit.mb.client import MbError, load_fbx_with_mb
        r = ref()
        with real_env("t70"):
            try:
                mbp = load_fbx_with_mb(MB)
            except MbError as e:
                self.skipTest(f"MotionBricks の FBX 読み込みが使えません: {e}")
        c = clip(MB)
        n = min(len(mbp), c.n_frames)
        self.assertGreaterEqual(n, c.n_frames - 1)
        pw, Rw = soma_world(mbp[:n], r.parents)
        pc, Rc = soma_world_of_clip(c, r, frames=range(n))
        self.assertLessEqual(np.abs(pw - pc).max(), 1e-4)
        self.assertLessEqual(rot_deg(Rw, Rc).max(), 0.05)


class TestGapPlacement(unittest.TestCase):
    @need(WALK, RIGHT)
    def test_t71_formula(self):
        a = ops.cut(clip(WALK), 0, 40)
        b = ops.cut(clip(RIGHT), 10, 50)
        sk = a.skeleton
        u = sk.up_vector()
        ra = find_root_bone(a)
        rb = b.skeleton.index_map()[sk.names[ra]]
        Pa, _ = fk(a)
        Pb, _ = fk(b)
        pA, pB = Pa[:, ra], Pb[:, rb]

        def h(x):
            return x - np.dot(x, u) * u
        vA = h(pA[-1] - pA[-4]) / 3
        for align in ("none", "position", "position+yaw"):
            for targets in (1, 4):
                for travel in (0.0, 1.0, 2.0):
                    for G in (0, 16, 28):
                        th, d, c, info = ops.gap_placement(a, b, gap=G, align=align, targets=targets, travel=travel)
                        self.assertAlmostEqual(float(np.dot(d, u)), 0.0, places=9)
                        if align == "none":
                            self.assertEqual(float(np.abs(d).max()), 0.0)
                            continue
                        if align == "position":
                            self.assertEqual(th, 0.0)
                        vB = h(pB[targets - 1] - pB[0]) / (targets - 1) if targets > 1 else np.zeros(3)
                        q = ops.axis_angle_quat(u, th)
                        delta = vA + G * (vA + ops.quat_rotate(q, vB)) / 2
                        if G == 0:
                            np.testing.assert_allclose(delta, vA, atol=1e-12)
                        exp = h(pA[-1] - pB[0]) + travel * delta
                        np.testing.assert_allclose(d, exp, atol=1e-9, err_msg=f"{align} {targets} {travel} {G}")
                        np.testing.assert_allclose(c, pB[0], atol=1e-9)
                        # transform_root を掛けた後の B の先頭は pB(0) + d、高さは同じ(監査4 A11 b)
                        bp = ops.transform_root(b, th, d, c)
                        P2, _ = fk(bp)
                        np.testing.assert_allclose(P2[0, rb], pB[0] + d, atol=1e-9)
                        np.testing.assert_allclose(np.dot(P2[:, rb] - Pb[:, rb], u), 0.0, atol=1e-9)


@need_ref
@need(MB)
class TestGapStatus(unittest.TestCase):
    def spec(self, s0=(0, 13), s1=(25, 37), **jk):
        j = sq.Junction(**dict(dict(gap=28, align="position"), **jk))
        return sq.SeqSpec((seg(1, MB, *s0), seg(2, MB, *s1)), (j,))

    def run_(self, spec, gens):
        return sq.assemble(spec, media(MB), gens=gens, soma_ref=self.r)

    def setUp(self):
        self.r = ref()

    def test_t72_input_result_mapping(self):
        gens = GenStore()
        base = self.spec()
        res = self.run_(base, gens)
        g = res.gaps[0]
        self.assertEqual(g.status, "needed")
        self.assertEqual(res.clip.n_frames, sq.layout(base).n_frames)
        fr = fake_result(g.request)
        gens.put(fr)
        res = self.run_(base, gens)
        self.assertEqual(res.gaps[0].status, "generated")
        self.assertIs(res.gaps[0].result, fr)
        self.assertEqual(res.clip.n_frames, sq.layout(base).n_frames)
        # 後ろのブロックの末尾を詰める・後ろを途中で分割 → 有効のまま
        self.assertEqual(self.run_(sq.trim(base, 1, 25, 33), gens).gaps[0].status, "generated")
        lay = sq.layout(base)
        sp = sq.split(base, lay.pos[1] + 6, sq.next_uid(base))
        self.assertEqual(len(sp.segs), 3)
        self.assertEqual(self.run_(sp, gens).gaps[0].status, "generated")
        # 前の末尾を 1 フレーム詰める・長さを変える・target の枚数を変える → needed
        self.assertEqual(self.run_(sq.trim(base, 0, 0, 12), gens).gaps[0].status, "needed")
        self.assertEqual(self.run_(sq.set_joint(base, 0, gap=32), gens).gaps[0].status, "needed")
        self.assertEqual(self.run_(sq.set_joint(base, 0, gap_targets=2), gens).gaps[0].status, "needed")
        self.assertEqual(self.run_(sq.set_joint(base, 0, gap_variation=1), gens).gaps[0].status, "needed")
        # 元に戻す → generated
        self.assertEqual(self.run_(base, gens).gaps[0].status, "generated")
        # 丸めの境目: 入力に 1e-7 の雑音
        q = fr.request
        rng = np.random.default_rng(0)
        noisy = GapRequest.make(q.context + rng.normal(0, 1e-7, q.context.shape).astype(np.float32),
                                q.target + rng.normal(0, 1e-7, q.target.shape).astype(np.float32),
                                q.tokens, q.heading, q.model, q.names)
        self.assertNotEqual(noisy.key, q.key)         # 許容つきの照合の経路を通っている(監査4 A11 c)
        self.assertIs(gens.find(noisy), fr)

    def test_t72_blocked_chain(self):
        """前のすき間が未生成で、後ろのすき間の context に仮の補間が入るとき → blocked。前を入れると needed。"""
        j = sq.Junction(gap=28)
        spec = sq.SeqSpec((seg(1, MB, 0, 13), seg(2, MB, 20, 22), seg(3, MB, 25, 37)), (j, j))   # 中は 3 フレーム
        gens = GenStore()
        res = self.run_(spec, gens)
        self.assertEqual([g.status for g in res.gaps], ["needed", "blocked"])
        k_before = res.gaps[1].request.key
        gens.put(fake_result(res.gaps[0].request))
        res = self.run_(spec, gens)
        self.assertEqual([g.status for g in res.gaps], ["generated", "needed"])
        self.assertNotEqual(res.gaps[1].request.key, k_before)       # 前の結果で後ろの入力が決まる
        spec4 = sq.SeqSpec((seg(1, MB, 0, 13), seg(2, MB, 20, 23), seg(3, MB, 25, 37)), (j, j))  # 4 フレーム
        res = self.run_(spec4, GenStore())
        self.assertEqual([g.status for g in res.gaps], ["needed", "needed"])

    def test_t73_placeholder(self):
        base = self.spec()
        res = self.run_(base, None)
        lay = sq.layout(base)
        self.assertEqual(res.clip.n_frames, lay.n_frames)
        jg = lay.junctions[0]
        self.assertEqual((jg.kind, jg.x1 - jg.x0 + 1), ("gap", 28))
        from motionedit.core.soma import soma_world_of_clip
        P, _ = soma_world_of_clip(res.clip, self.r, frames=[jg.x0 - 1, jg.x0, jg.x1 + 1])
        w = ops.blend_weights(28, "smoothstep")[0]
        root = 0
        exp = (1 - w) * P[0, root] + w * P[2, root]
        np.testing.assert_allclose(P[1, root], exp, atol=1e-6)


class TestPlaceholderNonSoma(unittest.TestCase):
    @need(WALK, RIGHT)
    def test_t73_non_soma(self):
        spec = sq.SeqSpec((seg(1, WALK, 0, 40), seg(2, RIGHT, 0, 40)), (sq.Junction(gap=20),))
        for r in ([ref()] if have_ref() else []) + [None]:
            res = sq.assemble(spec, media(WALK, RIGHT), gens=GenStore(), soma_ref=r)
            self.assertEqual(res.gaps[0].status, "unsupported")
            self.assertTrue(res.gaps[0].message)
            self.assertEqual(res.clip.n_frames, sq.layout(spec).n_frames)


if __name__ == "__main__":
    unittest.main()
