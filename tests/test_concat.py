"""T14〜T24, T27〜T29: 連結・位置合わせ・ブレンド・カーブの新規作成。"""
import os
import unittest

import numpy as np

from motionedit.core import api, fbx_binary as fb
from motionedit.core.errors import IncompatibleSkeletonError
from motionedit.core.fbx_scene import Scene
from motionedit.core.motion import fk, load_clip, local_quats
from motionedit.core.ops import concat, concat_many, retarget_rotations
from motionedit.core import rotation as rot

from . import oracle
from .samples import AIR, GUARD1, LEFT, MB, RIGHT, WALK, need, out_dir
from .test_cut import assert_structure_unchanged


def world(clip):
    P, W = fk(clip)
    return P, rot.mat_to_quat(W)


def ang_deg(a, b):
    return np.degrees(rot.quat_angle(a, b))


def lcl_quats(clip):
    """各ボーンの Lcl Rotation のクォータニオン [F,B,4]。"""
    sk = clip.skeleton
    out = np.empty(clip.r.shape[:2] + (4,))
    for i in range(sk.n_bones):
        out[:, i] = rot.euler_to_quat(clip.r[:, i], sk.rot_order[i])
    return out


def max_step(P):
    """フレーム間の全関節の移動量の最大 [F-1]。"""
    return np.linalg.norm(np.diff(P, axis=0), axis=-1).max(axis=1)


class TestConcatBasic(unittest.TestCase):
    @need(WALK)
    def test_t14_same_file(self):
        a = load_clip(WALK)
        out = concat(a, a, blend_frames=0, align="none")
        self.assertEqual(out.n_frames, 154)
        np.testing.assert_array_equal(out.r[:77], a.r)
        np.testing.assert_array_equal(out.t[:77], a.t)
        Po, Qo = world(out)
        Pa, Qa = world(a)
        self.assertLessEqual(np.abs(Po[77:] - Pa).max(), 1e-5)
        self.assertLessEqual(ang_deg(Qo[77:], Qa).max(), 1e-3)

    @need(AIR, GUARD1)
    def test_t15_retarget(self):
        a, b = load_clip(AIR), load_clip(GUARD1)
        out = concat(a, b, blend_frames=0, align="none", hip_height=False)
        nA = a.n_frames
        Po, Qo = world(out)
        Pb, Qb = world(b)
        limbs = [i for i in a.skeleton.limb_indices()]
        ib = b.skeleton.index_map()
        jb = [ib[a.skeleton.names[i]] for i in limbs]
        self.assertLessEqual(ang_deg(Qo[nA:, limbs], Qb[:, jb]).max(), 0.01)
        hips = a.skeleton.index("Hips")
        self.assertLessEqual(np.abs(Po[nA:, hips] - Pb[:, ib["Hips"]]).max(), 1e-5)
        # 載せ替えをしない(B のオイラーをそのまま貼る)と 5° 以上ずれる
        naive = out.copy()
        for i in limbs:
            naive.r[nA:, i] = b.r[:, ib[a.skeleton.names[i]]]
        Pn, Qn = world(naive)
        self.assertGreater(ang_deg(Qn[nA:, limbs], Qb[:, jb]).max(), 5.0)
        if oracle.available():
            dst = os.path.join(out_dir("t15"), "air_guard.fbx")
            api.save_clip(out, dst, overwrite=True)
            o, g = oracle.blender_dump(dst), oracle.blender_dump(GUARD1)
            names, io, ig = oracle.common(o["names"], g["names"])
            k = names.index("Hips")
            self.assertLessEqual(np.abs(o["pos"][nA:, io[k]] - g["pos"][:, ig[k]]).max(), 1e-5)
            # 全ボーンのワールド回転(Blender の骨の向きは休止姿勢のぶん違うので、ボーンごとに
            # 一定の補正 U をフレーム 0 で求めてから比べる)
            ro, rg = o["rot"][nA:, io], g["rot"][:, ig]
            U = np.einsum("bji,bjk->bik", rg[0], ro[0])  # rg0ᵀ·ro0
            self.assertLessEqual(oracle.rot_angle_deg(ro, np.einsum("fbij,bjk->fbik", rg, U)).max(), 0.01)

    @need(WALK, MB)
    def test_t24_incompatible(self):
        with self.assertRaises(IncompatibleSkeletonError) as cm:
            concat(load_clip(WALK), load_clip(MB))
        msg = str(cm.exception)
        self.assertIn("LeftUpLeg", msg)  # A にだけある(名前順に最大 10 個を表示)
        self.assertIn("Jaw", msg)        # B にだけある
        dst = os.path.join(out_dir("t24"), "bad.fbx")
        if os.path.exists(dst):
            os.remove(dst)
        with self.assertRaises(IncompatibleSkeletonError):
            api.concat_files([WALK, MB], dst)
        self.assertFalse(os.path.exists(dst))


class TestAlign(unittest.TestCase):
    @need(RIGHT, LEFT)
    def test_t17_position_yaw(self):
        a, b = load_clip(RIGHT), load_clip(LEFT)
        out = concat(a, b, blend_frames=0, align="position+yaw", hip_height=False)
        nA = a.n_frames
        sk = a.skeleton
        h = sk.index("Hips")
        u = sk.up_vector()
        Po, Qo = world(out)
        Pa, Qa = world(a)
        Pb, Qb = world(b)
        hb = b.skeleton.index("Hips")
        th, _ = rot.twist_angle(rot.quat_mul(Qa[-1, h], rot.quat_conj(Qo[nA, h])), u)
        self.assertLessEqual(abs(th), 1e-6)
        theta, _ = rot.twist_angle(rot.quat_mul(Qo[nA, h], rot.quat_conj(Qb[0, hb])), u)
        qth = rot.axis_angle_quat(u, theta)
        limbs = sk.limb_indices()
        ib = b.skeleton.index_map()
        jb = [ib[sk.names[i]] for i in limbs]
        # 骨の長さは A のものなので、A の骨格に載せ替えた B(位置合わせなし)と比べる
        ref = concat(a, b, blend_frames=0, align="none", hip_height=False)
        Pr, _ = world(ref)
        rel_o = Po[nA:, limbs] - Po[nA:, h][:, None]
        rel_r = Pr[nA:, limbs] - Pr[nA:, h][:, None]
        rel_rot = rot.quat_rotate(np.broadcast_to(qth, rel_r.shape[:-1] + (4,)), rel_r)
        self.assertLessEqual(np.abs(rel_o - rel_rot).max(), 1e-5)
        self.assertLessEqual(np.abs(Po[nA:, limbs, 1] - Pr[nA:, limbs, 1]).max(), 1e-5)
        # §11.3: 水平位置は A の最終フレーム + 最後の 1 フレーム分の移動
        exp = Pa[-1, h] + (Pa[-1, h] - Pa[-2, h])
        self.assertLessEqual(np.abs(Po[nA, h, [0, 2]] - exp[[0, 2]]).max(), 1e-5)

    @need(MB)
    def test_t18_motionbricks(self):
        a = load_clip(MB)
        a2 = load_clip(MB)
        # 向きを変えた B を作るため、B を途中から使う
        from motionedit.core.ops import cut
        b = cut(a2, 10, a2.n_frames - 1)
        out = concat(a, b, blend_frames=0, align="position+yaw", hip_height=False)
        nA = a.n_frames
        h = a.skeleton.index("Hips")
        Po, _ = world(out)
        Pa, _ = world(a)
        Pb, _ = world(b)
        limbs = a.skeleton.limb_indices()
        self.assertLessEqual(np.abs(Po[nA:, limbs, 1] - Pb[:, limbs, 1]).max(), 1e-5)  # 高さ(Y)
        exp = Pa[-1, h] + (Pa[-1, h] - Pa[-2, h])  # §11.3: 1 フレーム先
        self.assertLessEqual(np.abs(Po[nA, h, [0, 2]] - exp[[0, 2]]).max(), 1e-5)  # 水平
        # Hips のローカル Z は高さ。ローカル軸で水平を取る誤実装ならここが変わる
        np.testing.assert_allclose(out.t[nA:, h, 2], b.t[:, h, 2], atol=1e-6)


class TestBlend(unittest.TestCase):
    @need(RIGHT, LEFT)
    def test_t19_t21_blend(self):
        a, b = load_clip(RIGHT), load_clip(LEFT)
        N = 10
        out = concat(a, b, blend_frames=N, align="position", hip_height=False)
        nA = a.n_frames
        self.assertEqual(out.n_frames, 62 + 70 - 10)
        np.testing.assert_array_equal(out.r[:nA - N], a.r[:nA - N])
        np.testing.assert_array_equal(out.t[:nA - N], a.t[:nA - N])
        rq_b = retarget_rotations(a, b)
        qo = lcl_quats(out)
        sk = a.skeleton
        animated_r = [i for i in range(sk.n_bones) if out.animated[i, 1].any()]
        self.assertLessEqual(ang_deg(qo[nA:, animated_r], rq_b[N:, animated_r]).max(), 1e-3)
        # T21: 重なり区間の回転は qA と qB' の最短弧の上
        qa = lcl_quats(a)[nA - N:]
        qb = rq_b[:N]
        qm = qo[nA - N:nA]
        lhs = rot.quat_angle(qm, qa) + rot.quat_angle(qm, qb)
        rhs = rot.quat_angle(qa, qb) + 1e-6
        self.assertTrue(np.all(lhs[:, animated_r] <= rhs[:, animated_r]))

    def _smooth_check(self, a_part, b, N):
        """T20: a_part の後ろに b を N フレームでブレンド(align=position)した出力の滑らかさ。

        1) N=0 版のつなぎ目の移動量より小さい。
        2) 設計書の上限 1.5×(前後の自然な移動量)+0.02 m に、2 つの姿勢の差 D がクロスフェードで
           動かす分 1.1·max|Δw|·D を足したもの以下(設計書の式は姿勢が似ている前提だったため)。
           D は出力を使わずに求める: B' は align=none・N=0 の出力の B 区間(載せ替え済み・
           A の骨の長さ)に、テスト側で計算した水平の平行移動 d を足したもの。
        """
        nA = a_part.n_frames
        out = concat(a_part, b, blend_frames=N, align="position", hip_height=False)
        out0 = concat(a_part, b, blend_frames=0, align="position", hip_height=False)
        ref_none = concat(a_part, b, blend_frames=0, align="none", hip_height=False)
        P, _ = world(out)
        P0, _ = world(out0)
        Pa, _ = world(a_part)
        Pn, _ = world(ref_none)
        h = a_part.root_index
        ka, kb = nA - N + N // 2, N // 2
        diff = Pa[ka, h] - Pn[nA + kb, h]
        d = diff.copy()
        d[1] = 0.0  # 上方向は Y
        Pb = Pn[nA:nA + N] + d
        D = np.linalg.norm(Pa[nA - N:nA] - Pb, axis=-1).max()
        s_ = (np.arange(N) + 1.0) / (N + 1.0)
        w = 3 * s_ ** 2 - 2 * s_ ** 3
        dw = np.abs(np.diff(np.concatenate([[0.0], w, [1.0]]))).max()
        st, st0 = max_step(P), max_step(P0)
        j = nA - N
        seg = st[j - 2: j + N + 2]
        self.assertLess(seg.max(), st0[nA - 1], "N=0 のつなぎ目より滑らかでない")
        ref = max(st[max(0, j - N):j].max(), st[j + N:j + 2 * N].max())
        self.assertLessEqual(seg.max(), 1.5 * ref + 0.02 + 1.1 * dw * D)
        return out

    def _weight_check(self, a, b, N, easing):
        """重みの値そのものを確かめる: 重なり区間で angle(q_out, q_A) / angle(q_A, q_B') = w_k。"""
        nA = a.n_frames
        out = concat(a, b, blend_frames=N, align="position", easing=easing, hip_height=False)
        s_ = (np.arange(N) + 1.0) / (N + 1.0)
        w = (3 * s_ ** 2 - 2 * s_ ** 3) if easing == "smoothstep" else s_
        qa = lcl_quats(a)[nA - N:]
        qb = retarget_rotations(a, b)[:N]
        qo = lcl_quats(out)[nA - N:nA]
        sk = a.skeleton
        bones = [i for i in range(sk.n_bones) if out.animated[i, 1].any() and i != out.root_index]
        full = rot.quat_angle(qa[:, bones], qb[:, bones])
        part = rot.quat_angle(qo[:, bones], qa[:, bones])
        ok = full > np.radians(1.0)
        ratio = part[ok] / full[ok]
        wk = np.broadcast_to(w[:, None], full.shape)[ok]
        self.assertLess(np.abs(ratio - wk).max(), 1e-4, easing)
        # ルートの移動(水平)も重みどおりの線形補間: t_out = (1-w) t_A + w t_B'
        # (t_B' は重なり区間の先頭と末尾の 2 点から逆算せず、ここでは高さ成分で確かめる。
        #  position モードでは高さは変えないので t_B' の高さ = B の生の値)
        h = out.root_index
        hb = b.skeleton.index(a.skeleton.names[h])
        ty = (1 - w) * a.t[nA - N:, h, 1] + w * b.t[:N, hb, 1]
        np.testing.assert_allclose(out.t[nA - N:nA, h, 1], ty, atol=1e-9)

    @need(RIGHT, LEFT)
    def test_t20_smooth(self):
        a, b = load_clip(RIGHT), load_clip(LEFT)
        self._smooth_check(a, b, 10)

    @need(RIGHT, LEFT)
    def test_blend_weights_exact(self):
        a, b = load_clip(RIGHT), load_clip(LEFT)
        for easing in ("smoothstep", "linear"):
            self._weight_check(a, b, 10, easing)
        self._weight_check(a, b, 61, "smoothstep")  # 上限 N = min(nA, nB) - 1

    @need(RIGHT, LEFT, WALK, AIR, GUARD1)
    def test_t22_euler_continuity(self):
        cases = [
            (concat(load_clip(AIR), load_clip(GUARD1), blend_frames=0, align="none", hip_height=False), 0),
            (concat(load_clip(RIGHT), load_clip(LEFT), blend_frames=10), 10),
            (concat(load_clip(GUARD1), load_clip(WALK), blend_frames=8), 8),
        ]
        for out, N in cases:
            sk = out.skeleton
            nA_minus = None
            for i in range(sk.n_bones):
                if not out.animated[i, 1].any():
                    continue
                order = sk.rot_order[i]
                j = "XYZ".index(order[1])
                r = out.r[:, i]
                d = np.abs(np.diff(r, axis=0))
                self.assertLess(d.max(), 90.0, sk.names[i])
                q = rot.euler_to_quat(r, order)
                true = np.degrees(rot.quat_angle(q[1:], q[:-1]))
                ok = (np.abs(r[1:, j]) <= 85) & (np.abs(r[:-1, j]) <= 85)
                # 中間軸がジンバルに近くなければ、成分の変化は実際の回転角から大きく外れない
                lim = true / np.cos(np.radians(85)) + 1.0
                self.assertTrue(np.all(d.max(axis=1)[ok] <= lim[ok]), sk.names[i])

    @need(RIGHT, LEFT, WALK)
    def test_t23_three_clips(self):
        a, b, c = load_clip(RIGHT), load_clip(LEFT), load_clip(WALK)
        out = concat_many([a, b, c], blend_frames=[8, 6], align="position", hip_height=False)
        self.assertEqual(out.n_frames, 62 + 70 + 77 - 14)
        ab = self._smooth_check(a, b, 8)
        abc = self._smooth_check(ab, c, 6)
        np.testing.assert_array_equal(abc.r, out.r)
        with self.assertRaises(ValueError):
            concat_many([a, b, c], blend_frames=[60, 30])
        with self.assertRaises(ValueError):  # 真ん中のクリップも N ≤ フレーム数 − 1
            from motionedit.core.ops import cut as _cut
            concat_many([a, _cut(b, 0, 2), c], blend_frames=[0, 3])
        with self.assertRaises(ValueError):
            concat(a, b, blend_frames=2.7)


@unittest.skipUnless(oracle.available(), "Blender がありません")
class TestConcatBlender(unittest.TestCase):
    @need(RIGHT, LEFT, WALK)
    def test_t27_t28(self):
        d = out_dir("t27")
        p19 = os.path.join(d, "right_left_b10.fbx")
        p23 = os.path.join(d, "right_left_walk.fbx")
        api.concat_files([RIGHT, LEFT], p19, blend_frames=10, overwrite=True)
        api.concat_files([RIGHT, LEFT, WALK], p23, blend_frames=[8, 6], overwrite=True)
        src = oracle.blender_dump(RIGHT)
        for p, n in ((p19, 122), (p23, 195)):
            o = oracle.blender_dump(p)
            self.assertEqual(len(o["pos"]), n)
            self.assertEqual(len(o["names"]), len(src["names"]))
            self.assertLessEqual(np.abs(o["pos"][:62 - 10] - src["pos"][:62 - 10]).max(), 1e-6)
        assert_structure_unchanged(self, RIGHT, p19)


class TestCurveCreation(unittest.TestCase):
    @need(WALK)
    def test_t29(self):
        d = out_dir("t29")
        # WALK から LeftArm の R カーブ(ノード・カーブ・接続)を取り除いたファイルを作る
        doc = fb.read(WALK)
        sc = Scene(doc)
        arm = next(i for i in sc.of_type("Model") if sc.obj_name(i)[0] == "LeftArm")
        cn = next(c[1] for c in sc.connections if c[0] == "OP" and c[2] == arm and c[3] == "Lcl Rotation")
        curves = [c[1] for c in sc.connections if c[0] == "OP" and c[2] == cn]
        drop = {cn, *curves}
        sc.objects_node.children = [o for o in sc.objects_node.children if o.values()[0] not in drop]
        sc.connections_node.children = [c for c in sc.connections_node.children
                                         if c.values()[1] not in drop and c.values()[2] not in drop]
        stripped = os.path.join(d, "walk_no_leftarm_r.fbx")
        fb.write(doc, stripped)
        a, b = load_clip(stripped), load_clip(WALK)
        i = a.skeleton.index("LeftArm")
        self.assertFalse(a.animated[i, 1].any())
        old_max = Scene(fb.read(stripped)).max_id()
        out = concat(a, b, blend_frames=0, align="none")
        self.assertTrue(out.animated[i, 1].all())
        dst = os.path.join(d, "created.fbx")
        api.save_clip(out, dst, overwrite=True)
        sc2 = Scene(fb.read(dst))
        new_ids = [k for k in sc2.objects if k > old_max]
        self.assertEqual(len(new_ids), 4)  # カーブノード 1 + カーブ 3
        # 新しいカーブ・カーブノードは同じファイルの既存のものと同じ書き方(監査 #7)
        old_curve = sc2.objects[next(k for k in sc2.of_type("AnimationCurve") if k <= old_max)]
        old_cn = sc2.objects[next(k for k in sc2.of_type("AnimationCurveNode") if k <= old_max)]
        for k in new_ids:
            n = sc2.objects[k]
            if n.name == "AnimationCurve":
                self.assertEqual(n.find("KeyVer").typecodes(), old_curve.find("KeyVer").typecodes())
            else:
                flags = [c.values()[3] for c in n.find("Properties70").children]
                old_flags = [c.values()[3] for c in old_cn.find("Properties70").children]
                self.assertEqual(flags, old_flags)
        self.assertEqual(len(set(sc2.objects)), len(sc2.object_order))
        back = load_clip(dst)
        self.assertTrue(back.animated[i, 1].all())
        nA = a.n_frames
        np.testing.assert_allclose(back.r[nA:, i], b.r[:, i], atol=1e-4)
        np.testing.assert_allclose(back.r[:nA, i], np.repeat(a.skeleton.rest_r[i][None], nA, 0), atol=1e-6)
        # 同じクリップを 2 回書き出しても同じ結果
        # (テイク名はファイル名で変わるので、名前を保つ設定で比べる)
        dst1 = os.path.join(d, "same1.fbx")
        dst2 = os.path.join(d, "same2.fbx")
        api.save_clip(out, dst1, overwrite=True, rename_takes=False)
        api.save_clip(out, dst2, overwrite=True, rename_takes=False)
        with open(dst1, "rb") as f1, open(dst2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())
        _, Qo = world(back)
        _, Qw = world(b)
        self.assertLessEqual(ang_deg(Qo[nA:, i], Qw[:, i]).max(), 0.01)
        if oracle.available():
            o, w = oracle.blender_dump(dst), oracle.blender_dump(WALK)
            names, io, iw = oracle.common(o["names"], w["names"])
            k = names.index("LeftArm")
            self.assertLessEqual(oracle.rot_angle_deg(o["rot"][nA:, io[k]], w["rot"][:, iw[k]]).max(), 0.01)
            self.assertLessEqual(np.abs(o["pos"][nA:, io[k]] - w["pos"][:, iw[k]]).max(), 1e-5)


if __name__ == "__main__":
    unittest.main()
