"""第 2 版(設計書 §11): ループ化 T32〜T38、テイク名 T39、CLI T40、N=0 の配置 T41、腰の高さ T42〜T44。"""
import os
import unittest

import numpy as np

from motionedit.core import api, fbx_binary as fb
from motionedit.core import rotation as rot
from motionedit.core.fbx_scene import Scene, split_name
from motionedit.core.motion import fk, load_clip
from motionedit.core.ops import concat, cut, make_loop, rest_hip_height

from . import oracle
from .samples import GUARD1, IDLE, LEFT, MB, RIGHT, SEINEN, SHOCHO1, WALK, need, out_dir
from .test_cut import assert_structure_unchanged, run_cli


def world(clip):
    P, W = fk(clip)
    return P, rot.mat_to_quat(oracle.normalize_columns(W))


def lcl_quats(clip):
    sk = clip.skeleton
    out = np.empty(clip.r.shape[:2] + (4,))
    for i in range(sk.n_bones):
        out[:, i] = rot.euler_to_quat(clip.r[:, i], sk.rot_order[i])
    return out


def hdist(v):
    v = np.array(v, float)
    v[..., 1] = 0.0  # 上方向は Y(サンプルはすべて Y-up)
    return v


def max_step(P):
    return np.linalg.norm(np.diff(P, axis=0), axis=-1).max(axis=1)


# ---------------------------------------------------------------- ループ化

class TestLoop(unittest.TestCase):
    @need(WALK)
    def test_t32_frames_and_raw(self):
        c = load_clip(WALK)
        for root in ("inplace", "travel"):
            with self.subTest(root=root):
                o = make_loop(c, blend_frames=10, root=root)
                self.assertEqual(o.n_frames, 68)
                self.assertEqual(o.loop["period"], 67)
                h = c.root_index
                np.testing.assert_array_equal(o.r[:57], c.r[10:67])
                np.testing.assert_array_equal(o.s[:57], c.s[10:67])
                others = [i for i in range(c.skeleton.n_bones) if i != h]
                np.testing.assert_array_equal(o.t[:57, others], c.t[10:67, others])
                if root == "travel":
                    np.testing.assert_array_equal(o.t[:57, h], c.t[10:67, h])

    @need(WALK, RIGHT, LEFT, IDLE)
    def test_t33_closing_frame(self):
        d = out_dir("t33")
        for p in (WALK, RIGHT, LEFT, IDLE):
            with self.subTest(file=os.path.basename(p)):
                c = load_clip(p)
                o = make_loop(c, blend_frames=10, root="inplace")
                L = o.loop["period"]
                q = lcl_quats(o)
                self.assertLessEqual(np.degrees(rot.quat_angle(q[L], q[0])).max(), 1e-4)
                h = o.root_index
                others = [i for i in range(o.skeleton.n_bones) if i != h]
                np.testing.assert_array_equal(o.r[L, others], o.r[0, others])
                np.testing.assert_array_equal(o.t[L], o.t[0])
                np.testing.assert_array_equal(o.s[L], o.s[0])
                dst = os.path.join(d, os.path.basename(p))
                api.save_clip(o, dst, overwrite=True)
                sc = Scene(fb.read(dst))
                for cid in sc.of_type("AnimationCurve"):
                    v = sc.objects[cid].find("KeyValueFloat").values()[0]
                    self.assertEqual(v[0], v[-1], f"カーブ {cid}")

    @need(WALK, RIGHT)
    def test_t34_travel(self):
        c = load_clip(WALK)
        o = make_loop(c, blend_frames=10, root="travel")
        L, h = o.loop["period"], c.root_index
        Pc, _ = world(c)
        Po, Qo = world(o)
        exp = hdist(Pc[72, h] - Pc[5, h])
        self.assertLessEqual(np.abs((Po[L, h] - Po[0, h]) - exp).max(), 1e-6)
        self.assertAlmostEqual(o.loop["travel"], float(np.linalg.norm(exp)), places=9)
        self.assertLessEqual(abs(Po[L, h, 1] - Po[0, h, 1]), 1e-9)
        self.assertLessEqual(np.degrees(rot.quat_angle(Qo[L, h], Qo[0, h])), 1e-4)
        # travel+yaw
        r = load_clip(RIGHT)
        o = make_loop(r, blend_frames=10, root="travel+yaw")
        L, h = o.loop["period"], r.root_index
        th = np.radians(o.loop["yaw_deg"])
        self.assertTrue(20 <= abs(o.loop["yaw_deg"]) <= 32, o.loop["yaw_deg"])
        Po, Qo = world(o)
        limbs = r.skeleton.limb_indices()
        rel0 = Po[0, limbs] - Po[0, h]
        relL = Po[L, limbs] - Po[L, h]
        qth = rot.axis_angle_quat([0, 1, 0], th)
        self.assertLessEqual(np.abs(relL - rot.quat_rotate(np.broadcast_to(qth, rel0.shape[:-1] + (4,)), rel0)).max(),
                             1e-5)

    @need(WALK, RIGHT, LEFT, IDLE)
    def test_t35_smooth(self):
        for p in (WALK, RIGHT, LEFT, IDLE):
            c = load_clip(p)
            Pc, _ = world(c)
            nat = max_step(Pc).max()
            naive = np.linalg.norm(Pc[-1] - Pc[0], axis=-1).max()
            h = c.root_index
            Qc = Pc - Pc[:, h:h + 1]
            nat_acc = np.linalg.norm(Qc[2:] - 2 * Qc[1:-1] + Qc[:-2], axis=-1).max()
            for root in ("inplace", "travel"):
                with self.subTest(file=os.path.basename(p), root=root):
                    o = make_loop(c, blend_frames=10, root=root)
                    L, N = o.loop["period"], 10
                    Po, _ = world(o)
                    st = max_step(Po)[L - N - 1:L]
                    self.assertLessEqual(st.max(), 1.5 * nat + 0.02)
                    self.assertLess(st.max(), naive / 2)
                    Q = Po - Po[:, h:h + 1]
                    acc = np.linalg.norm((Q[1] - Q[0]) - (Q[L] - Q[L - 1]), axis=-1).max()
                    self.assertLessEqual(acc, 2 * nat_acc + 0.005)

    @need(WALK)
    def test_t36_errors(self):
        c = load_clip(WALK)
        self.assertEqual(make_loop(c, blend_frames=38).n_frames, 40)
        for bad in (39, 0, 2.5):
            with self.assertRaises(ValueError, msg=str(bad)):
                make_loop(c, blend_frames=bad)
        with self.assertRaises(ValueError):
            make_loop(c, blend_frames=10, root="x")
        with self.assertRaises(ValueError):
            make_loop(cut(c, 0, 1), blend_frames=1)
        # ループ済みを切ったりつないだりしたら loop は消える
        o = make_loop(c, blend_frames=10)
        self.assertIsNone(cut(o, 0, 10).loop)
        self.assertIsNone(concat(o, o).loop)

    @need(RIGHT, LEFT)
    def test_t37_sequence(self):
        dst = os.path.join(out_dir("t37"), "seq_loop.fbx")
        res = api.concat_files([RIGHT, LEFT], dst, blend_frames=10, loop=8, overwrite=True)
        self.assertEqual(res["frames"], (62 + 70 - 10) - 8 + 1)
        o = load_clip(dst)
        L = res["loop"]["period"]
        np.testing.assert_array_equal(o.t[L], o.t[0])
        q = lcl_quats(o)
        self.assertLessEqual(np.degrees(rot.quat_angle(q[L], q[0])).max(), 1e-4)
        if oracle.available():
            self.assertEqual(len(oracle.blender_dump(dst)["pos"]), 115)

    @unittest.skipUnless(oracle.available(), "Blender がありません")
    @need(WALK)
    def test_t38_blender(self):
        dst = os.path.join(out_dir("t38"), "walk_loop.fbx")
        api.loop_file(WALK, dst, blend_frames=10, overwrite=True)
        o = oracle.blender_dump(dst)
        w = oracle.blender_dump(WALK)
        self.assertEqual(len(o["pos"]), 68)
        self.assertLessEqual(np.abs(o["pos"][-1] - o["pos"][0]).max(), 1e-5)
        self.assertLessEqual(oracle.rot_angle_deg(o["rot"][-1], o["rot"][0]).max(), 0.01)
        names, io, iw = oracle.common(o["names"], w["names"])
        h = names.index("Hips")
        rel_o = o["pos"][:57, io] - o["pos"][:57, io[h]][:, None]
        rel_w = w["pos"][10:67, iw] - w["pos"][10:67, iw[h]][:, None]
        self.assertLessEqual(np.abs(rel_o - rel_w).max(), 1e-5)
        assert_structure_unchanged(self, WALK, dst)
        c = load_clip(dst)
        for i in range(c.skeleton.n_bones):
            if c.animated[i, 1].any():
                self.assertLess(np.abs(np.diff(c.r[:, i], axis=0)).max(), 90.0, c.skeleton.names[i])


# ---------------------------------------------------------------- テイク名

def _names(path):
    doc = fb.read(path)
    sc = Scene(doc)
    st = [split_name(sc.objects[i].values()[1]) for i in sc.of_type("AnimationStack")]
    ly = [split_name(sc.objects[i].values()[1]) for i in sc.of_type("AnimationLayer")]
    tk = doc.find("Takes")
    cur = tk.find("Current").values()[0] if tk is not None and tk.find("Current") is not None else None
    takes = [(t.values()[0], (t.find("FileName").values()[0] if t.find("FileName") is not None else None))
             for t in (tk.find_all("Take") if tk is not None else [])]
    docname = doc.find("Documents").find("Document").values()[1] if doc.find("Documents") else None
    return st, ly, cur, takes, docname


class TestTakeNames(unittest.TestCase):
    @need(WALK, MB)
    def test_t39(self):
        d = out_dir("t39")
        w0 = _names(WALK)
        m0 = _names(MB)
        pw = os.path.join(d, "テイク名_歩行.fbx")
        pm = os.path.join(d, "テイク名_下降.fbx")
        api.cut_file(WALK, pw, 0, 76, overwrite=True)
        api.cut_file(MB, pm, 0, 38, overwrite=True)
        st, ly, cur, takes, _ = _names(pw)
        self.assertEqual(st, [("テイク名_歩行", w0[0][0][1])])
        self.assertEqual(ly, [("テイク名_歩行", w0[1][0][1])])
        self.assertEqual(cur, "テイク名_歩行")
        self.assertEqual(takes, w0[3])  # Take は増えない
        st, ly, cur, takes, docname = _names(pm)
        self.assertEqual(st[0][0], "テイク名_下降")
        self.assertEqual(ly[0][0], "テイク名_下降")
        self.assertEqual(cur, m0[2])  # "" のまま
        self.assertEqual(takes, [("テイク名_下降", "テイク名_下降.tak")])
        self.assertEqual(docname, m0[4])
        assert_structure_unchanged(self, WALK, pw)
        assert_structure_unchanged(self, MB, pm)
        # 名前を保つ
        pk = os.path.join(d, "keep.fbx")
        api.cut_file(WALK, pk, 0, 76, overwrite=True, rename_takes=False)
        self.assertEqual(_names(pk), w0)
        with open(pk, "rb") as f1, open(WALK, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())
        if oracle.available():
            self.assertIn("Person 1|テイク名_歩行", list(oracle.blender_dump(pw)["actions"]))
            self.assertIn("SOMA|テイク名_下降", list(oracle.blender_dump(pm)["actions"]))


class TestCliV2(unittest.TestCase):
    @need(WALK, RIGHT, LEFT)
    def test_t40(self):
        d = out_dir("t40_日本語")
        dst = os.path.join(d, "歩行ループ.fbx")
        rc, out, err = run_cli("loop", WALK, dst, "--blend", "10", "--overwrite")
        self.assertEqual(rc, 0, err)
        self.assertIn("ループ化:", out)
        self.assertEqual(load_clip(dst).n_frames, 68)
        dst2 = os.path.join(d, "連結ループ.fbx")
        rc, out, err = run_cli("concat", RIGHT, LEFT, "-o", dst2, "--blend", "10", "--loop", "8", "--loop-root",
                               "travel", "--no-hip-height", "--keep-take-names", "--overwrite")
        self.assertEqual(rc, 0, err)
        self.assertIn("ループ化:", out)
        self.assertEqual(load_clip(dst2).n_frames, 115)
        self.assertEqual(_names(dst2)[0][0][0], _names(RIGHT)[0][0][0])
        self.assertNotIn("腰の高さの補正:", err)
        dst3 = os.path.join(d, "cut.fbx")
        rc, out, err = run_cli("cut", WALK, dst3, "--start", "0", "--end", "9", "--keep-take-names", "--overwrite")
        self.assertEqual(rc, 0, err)
        self.assertEqual(_names(dst3)[0], _names(WALK)[0])
        bad = os.path.join(d, "bad.fbx")
        if os.path.exists(bad):
            os.remove(bad)
        rc, out, err = run_cli("loop", WALK, bad, "--blend", "0")
        self.assertEqual(rc, 2)
        self.assertFalse(os.path.exists(bad))


# ---------------------------------------------------------------- N=0 の配置

class TestPlacement(unittest.TestCase):
    @need(RIGHT, LEFT)
    def test_t41(self):
        a, b = load_clip(RIGHT), load_clip(LEFT)
        h = a.root_index
        Pb, _ = world(b)
        for align in ("position", "position+yaw"):
            for aa in (a, cut(a, 61, 61), cut(a, 60, 61)):
                with self.subTest(align=align, frames=aa.n_frames):
                    out = concat(aa, b, blend_frames=0, align=align, hip_height=False)
                    nA = aa.n_frames
                    Pa, Qa = world(aa)
                    Po, Qo = world(out)
                    v = Pa[-1, h] - Pa[-2, h] if nA >= 2 else np.zeros(3)
                    exp = Pa[-1, h] + v
                    self.assertLessEqual(np.abs(Po[nA, h, [0, 2]] - exp[[0, 2]]).max(), 1e-5)
                    self.assertLessEqual(abs(Po[nA, h, 1] - Pb[0, h, 1]), 1e-5)
                    if align == "position+yaw":
                        th, _ = rot.twist_angle(rot.quat_mul(Qa[-1, h], rot.quat_conj(Qo[nA, h])), [0, 1, 0])
                        self.assertLessEqual(abs(th), 1e-6)
        # N≥1 は従来どおり(基準は重なり区間の中央、v なし)
        N = 10
        out = concat(a, b, blend_frames=N, align="position", hip_height=False)
        ref = concat(a, b, blend_frames=0, align="none", hip_height=False)
        Pa, _ = world(a)
        Pr, _ = world(ref)
        nA = a.n_frames
        ka, kb = nA - N + N // 2, N // 2
        d = hdist(Pa[ka, h] - Pr[nA + kb, h])
        Po, _ = world(out)
        np.testing.assert_allclose(Po[nA:, h], Pr[nA + N:, h] + d, atol=1e-5)


# ---------------------------------------------------------------- 腰の高さ

def _h_m(path):
    c = load_clip(path)
    return rest_hip_height(c.skeleton, c.root_index) * c.skeleton.unit_scale / 100.0


def _feet(clip):
    names = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
    return [clip.skeleton.index(n) for n in names if n in clip.skeleton.names]


class TestHipHeight(unittest.TestCase):
    @need(WALK, GUARD1, SEINEN, SHOCHO1, MB)
    def test_t42_values(self):
        for p, v in ((WALK, 0.9078), (GUARD1, 0.9909), (SEINEN, 0.8677), (SHOCHO1, 0.9127), (MB, 1.0083)):
            self.assertAlmostEqual(_h_m(p), v, delta=1e-3, msg=os.path.basename(p))

    @need(WALK, GUARD1, MB)
    def test_t43_formula(self):
        a, b = load_clip(WALK), load_clip(GUARD1)
        nA, h = a.n_frames, a.root_index
        out = concat(a, b, blend_frames=0, align="none")
        k = _h_m(WALK) / _h_m(GUARD1)
        self.assertAlmostEqual(k, 0.9161, delta=1e-3)
        self.assertTrue(any("0.916" in w and "腰の高さの補正" in w for w in out.warnings), out.warnings)
        off = concat(a, b, blend_frames=0, align="none", hip_height=False)
        Po, Qo = world(out)
        Pf, Qf = world(off)
        Pb, _ = world(b)
        pw = Pf[nA:, h]
        g = hdist(pw[0])
        np.testing.assert_allclose(Po[nA:, h], g + k * (pw - g), atol=1e-5)
        self.assertLessEqual(np.abs(Po[nA, h, [0, 2]] - Pb[0, h, [0, 2]]).max(), 1e-6)
        self.assertLessEqual(np.degrees(rot.quat_angle(Qo, Qf)).max(), 1e-6)
        self.assertLessEqual(np.abs(Pf[nA:, h] - Pb[:, h]).max(), 1e-5)
        # 同じファイルどうしは補正なし(値も警告も)
        for p in (WALK, MB):
            c1, c2 = load_clip(p), load_clip(p)
            o1 = concat(c1, c2, blend_frames=0, align="none")
            o2 = concat(c1, c2, blend_frames=0, align="none", hip_height=False)
            np.testing.assert_array_equal(o1.t, o2.t)
            self.assertFalse(any("腰の高さ" in w for w in o1.warnings))
        # position・N=10 でも基準フレームで水平位置が合う
        N = 10
        o = concat(a, b, blend_frames=N, align="position")
        Pa, _ = world(a)
        P10, _ = world(o)
        ka = nA - N + N // 2
        # 基準フレームでは A 側と B' 側の水平位置が一致 → 出力も A と一致
        self.assertLessEqual(np.abs(P10[ka, h, [0, 2]] - Pa[ka, h, [0, 2]]).max(), 1e-5)

    def _foot_err(self, A, B, hip):
        a, b = load_clip(A), load_clip(B)
        out = concat(a, b, blend_frames=0, align="none", hip_height=hip)
        Po, _ = world(out)
        Pb, _ = world(b)
        fa, fb_ = _feet(a), _feet(b)
        lo_o = Po[a.n_frames:, fa, 1].min(axis=1)
        lo_b = Pb[:, fb_, 1].min(axis=1)
        return np.abs(lo_o - lo_b).mean(), out, b

    @need(WALK, GUARD1, SHOCHO1, SEINEN)
    def test_t44_effect(self):
        for A, B, lo, hi in ((WALK, GUARD1, 0.04, 0.025), (GUARD1, SHOCHO1, 0.045, 0.016), (SEINEN, SHOCHO1, 0.025, 0.007)):
            with self.subTest(A=os.path.basename(A), B=os.path.basename(B)):
                e0, _, _ = self._foot_err(A, B, False)
                e1, _, _ = self._foot_err(A, B, True)
                self.assertGreaterEqual(e0, lo)
                self.assertLessEqual(e1, hi)
        # 接地中の足の水平速度(A=GUARD1, B=WALK)
        res = {}
        for hip in (False, True):
            _, out, b = self._foot_err(GUARD1, WALK, hip)
            Po, _ = world(out)
            Pb, _ = world(b)
            nA = out.n_frames - b.n_frames
            sp = []
            for j_o, j_b in zip(_feet(out), _feet(b)):
                hb = Pb[:, j_b, 1]
                vb = np.linalg.norm(np.diff(hdist(Pb[:, j_b]), axis=0), axis=-1)
                contact = (hb[1:] < hb.min() + 0.03) & (vb < 0.01)
                vo = np.linalg.norm(np.diff(hdist(Po[nA:, j_o]), axis=0), axis=-1)
                sp.append(vo[contact])
            res[hip] = np.concatenate(sp).mean()
        self.assertLessEqual(res[True], 0.8 * res[False])


if __name__ == "__main__":
    unittest.main()
