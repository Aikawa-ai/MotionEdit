"""第 3 版 第 1 段のコア(docs/design_timeline.md §3〜§5): T54〜T61。"""
import os
import random
import unittest

import numpy as np

from motionedit.core import ops
from motionedit.core import sequence as sq
from motionedit.core.errors import MotionEditError
from motionedit.core.motion import load_clip
from motionedit.core.ops import concat_many, cut, make_loop

from .samples import LEFT, RIGHT, WALK, need

_MEDIA = {}


def media():
    if not _MEDIA:
        for p in (WALK, RIGHT, LEFT):
            if os.path.exists(p):
                _MEDIA[os.path.abspath(p)] = load_clip(p)
    return _MEDIA


def spec_of(items, blends=(), aligns=None, **kw):
    """items = [(path, start, end)]。blends / aligns はつなぎ目ごと。"""
    m = media()
    segs = tuple(sq.Seg(i + 1, os.path.abspath(p), s, e, m[os.path.abspath(p)].n_frames)
                 for i, (p, s, e) in enumerate(items))
    nj = max(0, len(items) - 1)
    aligns = aligns or ["position"] * nj
    joints = tuple(sq.Junction(blend=blends[k], align=aligns[k]) for k in range(nj))
    return sq.SeqSpec(segs, joints, **kw)


def old_effective(lens, blends):
    """第 2 版の MainWindow.effective_blends の式(独立に書いたもの)。"""
    eff = list(blends)
    for k in range(len(eff)):
        before = eff[k - 1] if k > 0 else 0
        mx = max(0, min(lens[k] - before, lens[k + 1] - 1, lens[k] - 1))
        eff[k] = max(0, min(eff[k], mx))
    return eff


def old_max(lens, eff, k):
    before = eff[k - 1] if k > 0 else 0
    after = eff[k + 1] if k + 1 < len(eff) else 0
    return max(0, min(lens[k] - before, lens[k + 1] - after, lens[k + 1] - 1, lens[k] - 1))


def old_compute(spec):
    """第 2 版の MainWindow._recompute と同じ経路(concat_many + make_loop)。"""
    m = media()
    clips = [cut(m[s.path], s.start, s.end) for s in spec.segs]
    lens = [s.end - s.start + 1 for s in spec.segs]
    eff = old_effective(lens, [j.blend for j in spec.joints])
    res = concat_many(clips, blend_frames=eff, align=[j.align for j in spec.joints], easing=spec.easing,
                      root_bone=spec.root_bone, hip_height=spec.hip_height)
    if spec.loop_enabled:
        n = max(0, min(spec.loop_blend, (res.n_frames - 1) // 2))
        if n >= 1:
            res = make_loop(res, blend_frames=n, root=spec.loop_root, easing=spec.easing, root_bone=spec.root_bone)
    return res


def assert_same(tc, a, b, msg=""):
    tc.assertEqual(a.n_frames, b.n_frames, msg)
    for name in ("t", "r", "s", "animated"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=f"{msg} {name}")
    tc.assertEqual(list(a.warnings), list(b.warnings), msg)
    tc.assertEqual(a.loop, b.loop, msg)


class TestLayout(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t54_layout(self):
        cases = [
            ([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 69)], [10, 10]),
            ([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 69)], [0, 0]),
            ([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 69)], [100, 100]),
            ([(WALK, 10, 20), (RIGHT, 0, 61), (LEFT, 30, 31)], [10, 10]),
            ([(WALK, 0, 5), (RIGHT, 0, 3), (LEFT, 0, 69)], [8, 8]),
            ([(WALK, 0, 76)], []),
        ]
        rng = random.Random(54)
        for _ in range(14):  # 乱数で 20 通りにそろえる
            items = []
            for p in rng.sample([WALK, RIGHT, LEFT], 3):
                n = media()[os.path.abspath(p)].n_frames
                s = rng.randrange(0, n)
                items.append((p, s, rng.randrange(s, n)))
            cases.append((items, [rng.randrange(0, 40) for _ in range(2)]))
        for items, blends in cases:
            with self.subTest(items=items, blends=blends):
                spec = spec_of(items, blends)
                lay = sq.layout(spec)
                lens = [e - s + 1 for _, s, e in items]
                eff = old_effective(lens, blends)
                self.assertEqual(list(lay.eff), eff)
                self.assertEqual(sq.effective_blends(spec), eff)
                for k in range(len(blends)):
                    self.assertEqual(sq.max_blend(spec, k), old_max(lens, eff, k))
                # 位置
                p = 0
                for k in range(len(items)):
                    self.assertEqual(lay.pos[k], p)
                    if k < len(eff):
                        g = lay.junctions[k]
                        if eff[k]:
                            self.assertEqual((g.kind, g.x0, g.x1), ("blend", p + lens[k] - eff[k], p + lens[k] - 1))
                        p += lens[k] - eff[k]
                res = sq.assemble(spec, media())
                self.assertEqual(lay.n_frames, res.clip.n_frames)
                self.assertEqual(lay.n_frames, old_compute(spec).n_frames)

    @need(WALK, RIGHT, LEFT)
    def test_t55_same_as_v2(self):
        combos = [
            ([(WALK, 0, 76), (RIGHT, 0, 61)], [10], ["position"], {}),
            ([(WALK, 0, 76), (RIGHT, 0, 61)], [0], ["position+yaw"], {}),
            ([(WALK, 5, 70), (RIGHT, 3, 50), (LEFT, 0, 69)], [8, 12], ["position", "none"], {}),
            ([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 69), (WALK, 10, 40)], [10, 0, 5],
             ["position+yaw", "position", "position"], {"hip_height": False}),
            ([(WALK, 0, 76), (RIGHT, 0, 61)], [10], ["position"], {"easing": "linear"}),
            ([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 69)], [10, 10], ["position", "position"],
             {"loop_enabled": True, "loop_blend": 10, "loop_root": "inplace"}),
            ([(WALK, 0, 76), (RIGHT, 0, 61)], [10], ["position"],
             {"loop_enabled": True, "loop_blend": 8, "loop_root": "travel"}),
            ([(RIGHT, 0, 61), (LEFT, 0, 69)], [6], ["position+yaw"],
             {"loop_enabled": True, "loop_blend": 12, "loop_root": "travel+yaw"}),
            ([(WALK, 0, 76)], [], [], {"loop_enabled": True, "loop_blend": 10}),
            ([(WALK, 0, 76)], [], [], {}),
            ([(WALK, 0, 1)], [], [], {"loop_enabled": True}),  # 短すぎてループ化しない
        ]
        for items, blends, aligns, kw in combos:
            with self.subTest(items=items, kw=kw):
                spec = spec_of(items, blends, aligns, **kw)
                res = sq.assemble(spec, media())
                assert_same(self, res.clip, old_compute(spec))
                if kw.get("loop_enabled") and res.clip.loop:
                    self.assertEqual(res.loop_offset, res.clip.loop["blend"])
        res = sq.assemble(spec_of([(WALK, 0, 1)], [], loop_enabled=True), media())
        self.assertIn("ループ化できません", res.loop_note)


class TestEdits(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t56_split_identity(self):
        m = media()
        s1 = spec_of([(WALK, 0, 76)], [])
        a = sq.assemble(s1, m).clip
        s2 = sq.split(s1, 31, sq.next_uid(s1))
        self.assertEqual([(s.start, s.end) for s in s2.segs], [(0, 30), (31, 76)])
        self.assertTrue(sq.is_through(s2, 0))
        assert_same(self, sq.assemble(s2, m).clip, a, "1 本")
        s3 = sq.split(s2, 50, sq.next_uid(s2))
        assert_same(self, sq.assemble(s3, m).clip, a, "2 回")
        # 3 本(ブレンド 10)の 2 本目を途中で分割
        t1 = spec_of([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 69)], [10, 10], loop_enabled=True)
        b = sq.assemble(t1, m).clip
        lay = sq.layout(t1)
        mid = lay.pos[1] + 30
        t2 = sq.split(t1, mid, sq.next_uid(t1))
        assert_same(self, sq.assemble(t2, m).clip, b, "3 本の中")
        # 指定値が上限で切られている右側のつなぎ目(後ろのブロックが短い)でも結果が変わらない
        u1 = spec_of([(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 9)], [10, 40])
        c = sq.assemble(u1, m).clip
        lay = sq.layout(u1)
        self.assertEqual(lay.eff[1], 9)
        u2 = sq.split(u1, lay.pos[1] + 20, sq.next_uid(u1))
        self.assertEqual(sq.effective_blends(u2), [10, 0, 9])
        assert_same(self, sq.assemble(u2, m).clip, c, "上限で切られたブレンド")
        # 重なり区間の中・ブロックの端は分割できない
        lay = sq.layout(t1)
        for f in (lay.pos[1], lay.pos[1] + 3, lay.pos[1] + lay.eff[0], 0):
            with self.assertRaises(ValueError, msg=str(f)):
                sq.split(t1, f, 99)
        with self.assertRaises(ValueError):
            sq.split(t1, lay.n_frames, 99)

    @need(WALK, RIGHT, LEFT)
    def test_t57_insert_remove_move(self):
        J = sq.Junction
        s = spec_of([(WALK, 0, 76)], [])
        r = sq.make_seg(10, RIGHT, 62)
        lft = sq.make_seg(11, LEFT, 70)
        a = sq.insert(s, 1, r, J(blend=3))           # 末尾
        self.assertEqual([x.uid for x in a.segs], [1, 10])
        self.assertEqual([j.blend for j in a.joints], [3])
        b = sq.insert(a, 0, lft, J(blend=4))         # 先頭 → つなぎ目も先頭に
        self.assertEqual([x.uid for x in b.segs], [11, 1, 10])
        self.assertEqual([j.blend for j in b.joints], [4, 3])
        c = sq.insert(b, 2, sq.make_seg(12, WALK, 77), J(blend=5))  # 中 → 新しいブロックの前に新しいつなぎ目
        self.assertEqual([x.uid for x in c.segs], [11, 1, 12, 10])
        self.assertEqual([j.blend for j in c.joints], [4, 5, 3])
        # 削除: 後ろのつなぎ目を消す。末尾は前のつなぎ目
        self.assertEqual([j.blend for j in sq.remove(c, 1).joints], [4, 3])
        self.assertEqual([j.blend for j in sq.remove(c, 0).joints], [5, 3])
        self.assertEqual([j.blend for j in sq.remove(c, 3).joints], [4, 5])
        self.assertEqual(sq.remove(s, 0).joints, ())
        # 並べ替え: つなぎ目は場所に付く
        mv = sq.move(c, 0, 3)
        self.assertEqual([x.uid for x in mv.segs], [1, 12, 10, 11])
        self.assertEqual([j.blend for j in mv.joints], [4, 5, 3])
        self.assertIs(sq.move(c, 2, 2), c)
        # 複製は新しい uid
        d = sq.insert(c, 2, sq.Seg(sq.next_uid(c), c.segs[1].path, 5, 9, 77))
        self.assertEqual(len({x.uid for x in d.segs}), 5)
        # 範囲外
        for bad in (lambda: sq.insert(c, 9, sq.make_seg(20, WALK, 77)),
                    lambda: sq.insert(c, 0, sq.make_seg(1, WALK, 77)),
                    lambda: sq.remove(c, 4), lambda: sq.move(c, 0, 4),
                    lambda: sq.trim(c, 0, 5, 4), lambda: sq.trim(c, 0, 0, 70),
                    lambda: sq.trim(c, 7, 0, 1), lambda: sq.set_joint(c, 0, blend=-1),
                    lambda: sq.set_joint(c, 0, align="x"), lambda: sq.set_lap(c, 0, -17)):  # 第 2 段: -16 は正しいすき間
            with self.assertRaises(ValueError):
                bad()
        t = sq.trim(c, 0, 2, 9).segs[0]
        self.assertEqual((t.start, t.end), (2, 9))

    @need(WALK, RIGHT, LEFT)
    def test_t58_random_edits(self):
        m = media()
        paths = [os.path.abspath(p) for p in (WALK, RIGHT, LEFT)]
        rng = random.Random(58)
        spec = sq.SeqSpec()
        cache = sq.AssembleCache()
        for step in range(300):
            op = rng.choice(["ins", "ins", "rem", "mov", "trim", "split", "lap", "align"])
            try:
                if op == "ins" or not spec.segs:
                    p = rng.choice(paths)
                    spec = sq.insert(spec, rng.randrange(0, len(spec.segs) + 1),
                                     sq.make_seg(sq.next_uid(spec), p, m[p].n_frames))
                elif op == "rem" and len(spec.segs) > 1:
                    spec = sq.remove(spec, rng.randrange(len(spec.segs)))
                elif op == "mov":
                    spec = sq.move(spec, rng.randrange(len(spec.segs)), rng.randrange(len(spec.segs)))
                elif op == "trim":
                    k = rng.randrange(len(spec.segs))
                    n = spec.segs[k].src_frames
                    s0 = rng.randrange(n)
                    spec = sq.trim(spec, k, s0, rng.randrange(s0, n))
                elif op == "split":
                    spec = sq.split(spec, rng.randrange(0, sq.layout(spec).n_frames + 1), sq.next_uid(spec))
                elif op == "lap" and spec.joints:
                    spec = sq.set_lap(spec, rng.randrange(len(spec.joints)), rng.randrange(0, 30))
                elif op == "align" and spec.joints:
                    spec = sq.set_joint(spec, rng.randrange(len(spec.joints)), align=rng.choice(sq.ALIGN_MODES))
            except ValueError:
                continue
            if len(spec.segs) > 6:
                spec = sq.remove(spec, 0)
            sq.validate(spec)
            try:
                res = sq.assemble(spec, m, cache=cache)
            except MotionEditError:
                continue  # 骨格の互換エラー(同じ骨格なので出ないはず)
            self.assertEqual(sq.layout(spec).n_frames, res.clip.n_frames, f"step {step}")
            if step % 25 == 0:
                assert_same(self, sq.assemble(spec, m).clip, res.clip, f"cache step {step}")

    @need(WALK, RIGHT, LEFT)
    def test_t59_cache(self):
        m = media()
        items = [(WALK, 0, 76), (RIGHT, 0, 61), (LEFT, 0, 69), (WALK, 0, 40), (RIGHT, 5, 60), (LEFT, 0, 50),
                 (WALK, 30, 76), (RIGHT, 0, 61)]
        spec = spec_of(items, [10] * 7)
        cache = sq.AssembleCache()
        a = sq.assemble(spec, m, cache=cache).clip
        assert_same(self, a, sq.assemble(spec, m).clip)

        def h(c):
            return hash(c.t.tobytes()) ^ hash(c.r.tobytes())
        before = h(a)
        calls = []
        orig = sq.concat

        def counting(*args, **kw):
            calls.append(1)
            return orig(*args, **kw)
        sq.concat = counting
        try:
            import time
            t0 = time.perf_counter()
            spec2 = sq.set_joint(spec, 6, blend=4)
            b = sq.assemble(spec2, m, cache=cache).clip
            dt = time.perf_counter() - t0
        finally:
            sq.concat = orig
        self.assertEqual(len(calls), 1)
        assert_same(self, b, sq.assemble(spec2, m).clip)
        self.assertEqual(h(a), before)  # キャッシュのクリップは書き換わらない
        print(f"\n  T59: 8 本・末尾の編集 {dt * 1000:.0f} ms")
        # 設定が違えば別のキー
        c = sq.assemble(sq.replace_settings(spec, hip_height=False), m, cache=cache).clip
        assert_same(self, c, sq.assemble(sq.replace_settings(spec, hip_height=False), m).clip)

    @need(WALK, RIGHT)
    def test_t60_through_in_out(self):
        m = media()
        s1 = spec_of([(WALK, 0, 76)], [])
        one = sq.assemble(s1, m).clip
        s2 = sq.split(s1, 40, sq.next_uid(s1))
        self.assertTrue(sq.is_through(s2, 0))
        s3 = sq.set_joint(s2, 0, blend=5)
        self.assertFalse(sq.is_through(s3, 0))
        self.assertEqual(sq.layout(s3).n_frames, 77 - 5)
        s4 = sq.set_joint(s3, 0, blend=0)
        self.assertTrue(sq.is_through(s4, 0))
        assert_same(self, sq.assemble(s4, m).clip, one)
        # 間にブロックを入れて削除、範囲を離して戻す
        r = sq.make_seg(sq.next_uid(s2), RIGHT, 62)
        s5 = sq.insert(s2, 1, r)
        self.assertFalse(sq.is_through(s5, 0))
        s6 = sq.remove(s5, 1)                     # 残るのは挿入で出来たつなぎ目(ブレンド 10)
        self.assertEqual(s6.joints[0].blend, 10)
        self.assertFalse(sq.is_through(s6, 0))
        s6 = sq.set_joint(s6, 0, blend=0)
        self.assertTrue(sq.is_through(s6, 0))
        assert_same(self, sq.assemble(s6, m).clip, one)
        s7 = sq.trim(s6, 1, 45, 76)
        self.assertFalse(sq.is_through(s7, 0))
        s8 = sq.trim(s7, 1, 40, 76)
        self.assertTrue(sq.is_through(s8, 0))
        assert_same(self, sq.assemble(s8, m).clip, one)
        # 大文字小文字だけ違うパスも同じ素材
        seg = s8.segs[1]
        s9 = sq.SeqSpec((s8.segs[0], sq.Seg(seg.uid, seg.path.upper(), seg.start, seg.end, seg.src_frames)),
                        s8.joints)
        self.assertTrue(sq.is_through(s9, 0))

    @need(WALK, RIGHT)
    def test_t61_trim_to(self):
        spec = spec_of([(WALK, 0, 76), (RIGHT, 0, 61)], [10])
        lay = sq.layout(spec)
        a = sq.trim_to(spec, 20, "start")
        self.assertEqual((a.segs[0].start, a.segs[0].end), (20, 76))
        b = sq.trim_to(spec, 20, "end")
        self.assertEqual((b.segs[0].start, b.segs[0].end), (0, 20))
        f = lay.pos[1] + 15
        c = sq.trim_to(spec, f, "start")
        self.assertEqual(c.segs[1].start, 15)
        with self.assertRaises(ValueError):
            sq.trim_to(spec, lay.pos[1] + 2, "start")  # 重なり区間
        with self.assertRaises(ValueError):
            sq.trim_to(spec, lay.n_frames + 3, "end")


if __name__ == "__main__":
    unittest.main()
