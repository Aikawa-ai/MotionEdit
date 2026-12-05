"""第 3 版 第 2 段: プロジェクトファイル(T77)と CLI render(T80)。"""
import dataclasses
import io
import json
import os
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np

from motionedit.core import project as pj
from motionedit.core import sequence as sq
from motionedit.core.gen import GenStore
from motionedit.core.motion import load_clip

from .mbfix import fake_env, fake_result, need_ref, ref
from .samples import MB, need, out_dir


def rd(path, mode="r"):
    with open(path, mode, **({} if "b" in mode else {"encoding": "utf-8"})) as f:
        return f.read()


def rdjson(path):
    return json.loads(rd(path))


def wrjson(doc, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f)


def make_case(folder):
    """folder/media/mb.fbx(MB の写し)で、すき間 2 つ(1 つ目だけ生成済み)の spec と gens。"""
    md = os.path.join(folder, "media")
    os.makedirs(md, exist_ok=True)
    src = os.path.join(md, "mb.fbx")
    shutil.copyfile(MB, src)
    c = load_clip(src)
    p = os.path.abspath(src)
    n = c.n_frames
    spec = sq.SeqSpec((sq.Seg(1, p, 0, 13, n), sq.Seg(2, p, 25, 37, n), sq.Seg(3, p, 5, 20, n)),
                      (sq.Junction(gap=28), sq.Junction(gap=16, gap_targets=2, gap_travel=0.5, gap_variation=3)))
    r = ref()
    gens = GenStore()
    res = sq.assemble(spec, {p: c}, gens=gens, soma_ref=r)
    fr = fake_result(res.gaps[0].request)
    gens.put(fr)
    res = sq.assemble(spec, {p: c}, gens=gens, soma_ref=r)
    assert [g.status for g in res.gaps] == ["generated", "needed"], [g.status for g in res.gaps]
    return spec, {p: c}, gens, res


def open_case(path):
    data = pj.load_project(path)
    found, missing = pj.resolve_media(data, path)
    clips = {mid: load_clip(p) for mid, p in found.items()}
    spec, warns = pj.build_spec(data, found, {mid: c.n_frames for mid, c in clips.items()})
    media = {os.path.abspath(found[mid]): c for mid, c in clips.items()}
    return data, spec, media, missing, warns


def same_but_paths(a, b):
    strip = lambda s: dataclasses.replace(s, segs=tuple(dataclasses.replace(x, path="") for x in s.segs))
    return strip(a) == strip(b)


@need_ref
@need(MB)
class TestProject(unittest.TestCase):
    def test_t77_roundtrip(self):
        base = out_dir("t77")
        shutil.rmtree(base)
        a = os.path.join(base, "a")
        spec, media, gens, res = make_case(a)
        path = os.path.join(a, "edit.meproj")
        used = {g.joint: g.result for g in res.gaps if g.status == "generated"}
        pj.save_project(path, spec, gens=gens, rename_takes=False, view={"ppf": 3.0}, gen_used=used)
        self.assertTrue(os.path.isfile(os.path.join(pj.gen_dir(path), res.gaps[0].request.key[:16] + ".npz")))
        doc = rdjson(path)
        self.assertEqual(doc["junctions"][0]["gen"]["key"], res.gaps[0].request.key)
        self.assertNotIn("gen", doc["junctions"][1])
        data, spec2, media2, missing, warns = open_case(path)
        self.assertEqual((missing, warns), ([], []))
        self.assertEqual(spec2, spec)
        self.assertFalse(data.rename_takes)
        self.assertEqual(data.view, {"ppf": 3.0})
        res2 = sq.assemble(spec2, media2, gens=data.gens, soma_ref=ref())
        self.assertEqual([g.status for g in res2.gaps], ["generated", "needed"])
        self.assertTrue(np.array_equal(res2.gaps[0].result.poses, res.gaps[0].result.poses))
        self.assertTrue(np.array_equal(res2.clip.t, res.clip.t))
        # プロジェクトと素材を一緒に別フォルダへ動かす → 相対パスで開ける
        b = os.path.join(base, "b")
        shutil.move(a, b)
        data, spec3, media3, missing, _ = open_case(os.path.join(b, "edit.meproj"))
        self.assertEqual(missing, [])
        self.assertTrue(spec3.segs[0].path.startswith(os.path.abspath(b)))
        self.assertTrue(same_but_paths(spec3, spec))
        res3 = sq.assemble(spec3, media3, gens=data.gens, soma_ref=ref())
        self.assertEqual(res3.gaps[0].status, "generated")
        # 素材を消す → 見つからない(ブロックを外すと、すき間も消える)
        os.remove(os.path.join(b, "media", "mb.fbx"))
        data = pj.load_project(os.path.join(b, "edit.meproj"))
        found, missing = pj.resolve_media(data, os.path.join(b, "edit.meproj"))
        self.assertEqual((found, missing), ({}, ["m1"]))
        self.assertEqual(pj.build_spec(data, found, {})[0].segs, ())

    def test_t77_atomic_and_version(self):
        base = out_dir("t77b")
        shutil.rmtree(base)
        spec, media, gens, res = make_case(base)
        path = os.path.join(base, "x.meproj")
        pj.save_project(path, spec)
        before = rd(path, "rb")
        with mock.patch.object(pj.json, "dump", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                pj.save_project(path, sq.set_joint(spec, 0, gap=32))
        self.assertEqual(rd(path, "rb"), before)       # 元のファイルが残る
        self.assertFalse(os.path.exists(path + ".tmp"))
        doc = rdjson(path)
        doc["version"] = 99
        p99 = os.path.join(base, "v99.meproj")
        wrjson(doc, p99)
        with self.assertRaises(pj.ProjectError):
            pj.load_project(p99)
        with self.assertRaises(pj.ProjectError):
            pj.save_project(os.path.join(base, "x.fbx"), spec)
        # フレーム数が変わった素材 → 範囲を収めて警告
        doc["version"] = 1
        doc["media"][0]["frames"] = 999
        pf = os.path.join(base, "frames.meproj")
        wrjson(doc, pf)
        _, spec4, _, _, warns = open_case(pf)
        self.assertEqual(len(warns), 1)
        self.assertEqual(spec4, spec)


@need_ref
@need(MB)
class TestRenderCli(unittest.TestCase):
    def run_cli(self, *args):
        from motionedit.cli import main
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(args))
        return code, out.getvalue() + err.getvalue()

    def test_t80_render(self):
        base = out_dir("t80")
        shutil.rmtree(base)
        spec, media, gens, res = make_case(base)
        one = dataclasses.replace(spec, segs=spec.segs[:2], joints=spec.joints[:1])       # 生成済みのすき間だけ
        p1 = os.path.join(base, "done.meproj")
        pj.save_project(p1, one, gens=gens)
        p2 = os.path.join(base, "todo.meproj")
        pj.save_project(p2, spec, gens=gens)
        o = lambda n: os.path.join(base, n)
        with fake_env("t80"):
            code, msg = self.run_cli("render", p1, "-o", o("done.fbx"))
            self.assertEqual(code, 0, msg)
            self.assertEqual(load_clip(o("done.fbx")).n_frames, sq.layout(one).n_frames)
            code, msg = self.run_cli("render", p2, "-o", o("todo.fbx"))
            self.assertEqual(code, 2, msg)
            self.assertIn("未生成", msg)
            self.assertFalse(os.path.exists(o("todo.fbx")))
            code, msg = self.run_cli("render", p2, "-o", o("todo.fbx"), "--allow-placeholder")
            self.assertEqual(code, 0, msg)
            self.assertEqual(load_clip(o("todo.fbx")).n_frames, sq.layout(spec).n_frames)
            code, msg = self.run_cli("render", p2, "-o", o("todo.fbx"))           # 上書きしない
            self.assertEqual(code, 2, msg)
            # --generate(偽ワーカー)→ 書ける。生成結果は .gen に足される
            n0 = len(os.listdir(pj.gen_dir(p2)))
            code, msg = self.run_cli("render", p2, "-o", o("gen.fbx"), "--generate")
            self.assertEqual(code, 0, msg)
            self.assertIn("1 個生成", msg)
            self.assertEqual(len(os.listdir(pj.gen_dir(p2))), n0 + 1)
            code, msg = self.run_cli("render", p2, "-o", o("gen2.fbx"))           # 2 回目は生成なしで書ける
            self.assertEqual(code, 0, msg)
            code, msg = self.run_cli("mbcheck")
            self.assertEqual(code, 0, msg)
        # 基準骨格がまだない PC でも、生成済みのプロジェクトは --generate なしで書ける(監査4 A12)
        with fake_env("t80b", with_ref=False):
            code, msg = self.run_cli("render", p1, "-o", o("noref.fbx"))
            self.assertEqual(code, 0, msg)


if __name__ == "__main__":
    unittest.main()
