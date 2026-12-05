"""T02, T10〜T13, T25, T26: 書き戻し・カット・出力パス・CLI。"""
import os
import subprocess
import sys
import unittest

import numpy as np

from motionedit.core import api, fbx_binary as fb
from motionedit.core.errors import OutputPathError
from motionedit.core.fbx_binary import KTIME_PER_SEC
from motionedit.core.fbx_scene import Scene
from motionedit.core.motion import load_clip
from motionedit.core.ops import cut

from . import oracle
from .samples import LEFT, MB, RIGHT, ROOT, WALK, need, out_dir

# アニメーションに関係して書き換えてよいノード
ANIM_CHILDREN = {"KeyTime", "KeyValueFloat", "KeyAttrRefCount", "KeyAttrFlags", "KeyAttrDataFloat"}
TIME_PROPS = {"LocalStart", "LocalStop", "ReferenceStart", "ReferenceStop", "TimeSpanStart", "TimeSpanStop"}


def assert_structure_unchanged(tc, src: str, dst: str):
    """T12/T28: アニメーション以外は名前・生プロパティ・子の並び・終端がすべて同じ。"""
    a, b = fb.read(src), fb.read(dst)

    def cmp(x: fb.FbxNode, y: fb.FbxNode, path: str, in_curve=False, in_take=False):
        tc.assertEqual(x.name, y.name, path)
        tc.assertEqual(len(x.children), len(y.children), path)
        tc.assertEqual(bool(x.sentinel), bool(y.sentinel), path + " の終端")
        allowed = (in_curve and x.name in ANIM_CHILDREN) or (in_take and x.name in ("LocalTime", "ReferenceTime"))
        # §11.2: テイク名(Stack・Layer の名前、Takes/Current、Take の名前と FileName)
        if x.name in ("AnimationStack", "AnimationLayer"):
            xv, yv = x.values(), y.values()
            tc.assertEqual(xv[0], yv[0], path)
            tc.assertEqual(xv[1].split("\x00\x01")[-1], yv[1].split("\x00\x01")[-1], path)
            tc.assertEqual(xv[2:], yv[2:], path)
            allowed = True
        if path.endswith("/Takes") and x.name == "Current":
            allowed = True
        if in_take and x.name == "FileName":
            allowed = True
        if x.name == "Take":
            allowed = True
        if x.name == "P" and x.values() and x.values()[0] in TIME_PROPS:
            allowed = True
            tc.assertEqual(x.typecodes(), y.typecodes(), path)
        if not allowed:
            tc.assertEqual(x.raw_props, y.raw_props, path + "/" + x.name)
        for cx, cy in zip(x.children, y.children):
            cmp(cx, cy, path + "/" + x.name, in_curve or x.name == "AnimationCurve", in_take or x.name == "Take")

    tc.assertEqual(len(a.nodes), len(b.nodes))
    for x, y in zip(a.nodes, b.nodes):
        cmp(x, y, "")
    sa, sb = Scene(a), Scene(b)
    tc.assertEqual(len(sa.objects), len(sb.objects))
    tc.assertEqual(len(sa.connections), len(sb.connections))


def curve_arrays(path):
    sc = Scene(fb.read(path))
    out = {}
    for i in sc.of_type("AnimationCurve"):
        n = sc.objects[i]
        out[i] = (n.find("KeyTime").values()[0], n.find("KeyValueFloat").values()[0])
    return out


class TestCut(unittest.TestCase):
    @need(WALK, MB)
    def test_t10_t12_values_and_structure(self):
        d = out_dir("t10")
        for src, s, e, n in ((WALK, 10, 50, 41), (MB, 5, 30, 26)):
            with self.subTest(file=os.path.basename(src)):
                dst = os.path.join(d, os.path.basename(src))
                res = api.cut_file(src, dst, s, e, overwrite=True)
                self.assertEqual(res["frames"], n)
                a, b = curve_arrays(src), curve_arrays(dst)
                self.assertEqual(a.keys(), b.keys())
                tick = KTIME_PER_SEC / 30.0
                for cid in a:
                    np.testing.assert_array_equal(b[cid][1], a[cid][1][s:e + 1])  # ビット一致
                    np.testing.assert_array_equal(b[cid][0], np.rint(np.arange(n) * tick).astype(np.int64))
                assert_structure_unchanged(self, src, dst)

    @need(WALK)
    def test_t13_bounds(self):
        d = out_dir("t13")
        c = load_clip(WALK)
        one = os.path.join(d, "one.fbx")
        api.cut_file(WALK, one, 20, 20, overwrite=True)
        self.assertEqual(load_clip(one).n_frames, 1)
        full = os.path.join(d, "full.fbx")
        # 既定ではテイク名が変わるので、バイト一致は rename_takes=False で確かめる
        api.cut_file(WALK, full, 0, c.n_frames - 1, overwrite=True, rename_takes=False)
        with open(full, "rb") as f1, open(WALK, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())
        full2 = os.path.join(d, "full_renamed.fbx")
        api.cut_file(WALK, full2, 0, c.n_frames - 1, overwrite=True)
        np.testing.assert_array_equal(load_clip(full2).r, c.r)
        for s, e in ((-1, 5), (5, c.n_frames), (10, 9)):
            with self.assertRaises(ValueError):
                cut(c, s, e)

    @unittest.skipUnless(oracle.available(), "Blender がありません")
    @need(WALK, MB)
    def test_t02_t11_blender(self):
        d = out_dir("t11")
        for src, s, e in ((WALK, 10, 50), (MB, 5, 30)):
            with self.subTest(file=os.path.basename(src)):
                # T02: 無変更の書き戻し
                rt = os.path.join(d, "rt_" + os.path.basename(src))
                fb.write(fb.read(src), rt)
                o, r = oracle.blender_dump(src), oracle.blender_dump(rt)
                self.assertEqual(o["pos"].shape, r["pos"].shape)
                self.assertEqual(np.abs(o["pos"] - r["pos"]).max(), 0.0)
                self.assertEqual(np.abs(o["rot"] - r["rot"]).max(), 0.0)
                # T11: カット
                dst = os.path.join(d, os.path.basename(src))
                api.cut_file(src, dst, s, e, overwrite=True)
                c = oracle.blender_dump(dst)
                self.assertEqual(len(c["pos"]), e - s + 1)
                self.assertLessEqual(np.abs(c["pos"] - o["pos"][s:e + 1]).max(), 1e-6)


class TestOutputPath(unittest.TestCase):
    @need(WALK)
    def test_t25(self):
        d = out_dir("t25")
        with self.assertRaises(OutputPathError):
            api.cut_file(WALK, WALK, 0, 5, overwrite=True)
        with self.assertRaises(OutputPathError):
            api.cut_file(WALK, WALK.replace("\\", "/").upper(), 0, 5, overwrite=True)
        dst = os.path.join(d, "exists.fbx")
        with open(dst, "wb") as f:
            f.write(b"x")
        with self.assertRaises(OutputPathError):
            api.cut_file(WALK, dst, 0, 5)
        api.cut_file(WALK, dst, 0, 5, overwrite=True)
        with self.assertRaises(OutputPathError):
            api.cut_file(WALK, os.path.join(d, "bad.txt"), 0, 5)
        with self.assertRaises(ValueError):
            api.cut_file(WALK, os.path.join(d, "range.fbx"), 0, 999, overwrite=True)
        self.assertFalse(os.path.exists(os.path.join(d, "range.fbx")))
        self.assertEqual([f for f in os.listdir(d) if ".tmp-" in f], [])


def run_cli(*args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-m", "motionedit", *args], cwd=ROOT, capture_output=True,
                       env=env, timeout=300)
    return r.returncode, r.stdout.decode("utf-8"), r.stderr.decode("utf-8")


class TestCli(unittest.TestCase):
    @need(WALK, RIGHT, LEFT, MB)
    def test_t26(self):
        d = out_dir("t26_日本語")
        rc, out, err = run_cli("info", WALK)
        self.assertEqual(rc, 0, err)
        self.assertIn("77", out)
        self.assertIn("Hips", out)
        rc, out, err = run_cli("info", WALK, "--json", "--bones")
        self.assertEqual(rc, 0, err)
        import json
        self.assertEqual(json.loads(out)["frames"], 77)
        dst = os.path.join(d, "カット.fbx")
        rc, out, err = run_cli("cut", WALK, dst, "--start", "10", "--end", "50", "--overwrite")
        self.assertEqual(rc, 0, err)
        self.assertEqual(load_clip(dst).n_frames, 41)
        dst2 = os.path.join(d, "連結.fbx")
        rc, out, err = run_cli("concat", RIGHT, LEFT, "-o", dst2, "--blend", "10", "--range", "0:", "--range", ":69",
                               "--overwrite")
        self.assertEqual(rc, 0, err)
        self.assertEqual(load_clip(dst2).n_frames, 122)
        # T24 の CLI 部分: 非互換は終了コード 2、出力なし
        bad = os.path.join(d, "bad.fbx")
        if os.path.exists(bad):
            os.remove(bad)
        rc, out, err = run_cli("concat", WALK, MB, "-o", bad)
        self.assertEqual(rc, 2)
        self.assertIn("骨格が一致しません", err)
        self.assertFalse(os.path.exists(bad))
        # 入力がない・出力先がフォルダ → 入力の誤りとして終了コード 2(監査 #8)
        rc, out, err = run_cli("cut", os.path.join(d, "ない.fbx"), os.path.join(d, "x.fbx"),
                               "--start", "0", "--end", "1", "--overwrite")
        self.assertEqual(rc, 2, err)
        os.makedirs(os.path.join(d, "dir.fbx"), exist_ok=True)
        rc, out, err = run_cli("cut", WALK, os.path.join(d, "dir.fbx"), "--start", "0", "--end", "1", "--overwrite")
        self.assertEqual(rc, 2, err)
        self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
