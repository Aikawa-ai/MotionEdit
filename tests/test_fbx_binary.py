"""T01, T03, T04: バイナリ FBX の読み書き。"""
import os
import unittest

import numpy as np

from motionedit.core import fbx_binary as fb
from motionedit.core.anim_writer import build_document
from motionedit.core.motion import load_clip
from motionedit.core.ops import cut

from .samples import AIR, GUARD1, JUMP_ATTACK, MB, RIGHT, WALK, all_inputs, need, out_dir


class TestRoundTrip(unittest.TestCase):
    def test_t01_byte_identical(self):
        files = all_inputs()
        if not files:
            self.skipTest("サンプルがありません")
        self.assertGreaterEqual(len(files), 18)
        for p in files:
            with self.subTest(file=os.path.basename(p)):
                with open(p, "rb") as f:
                    data = f.read()
                self.assertEqual(fb.to_bytes(fb.read_bytes(data, p)), data)

    def test_read_values_does_not_dirty(self):
        if not os.path.exists(WALK):
            self.skipTest("サンプルがありません")
        doc = fb.read(WALK)
        def walk(n):
            n.values()
            for c in n.children:
                walk(c)
        for n in doc.nodes:
            walk(n)
        with open(WALK, "rb") as f:
            self.assertEqual(fb.to_bytes(doc), f.read())


def _synthetic(version: int) -> fb.FbxDocument:
    doc = fb.FbxDocument()
    doc.version = version
    doc.foot_id = bytes(range(16))
    doc.foot_style = "standard"
    big = np.arange(100, dtype=np.float64)
    leaf = fb.FbxNode("Leaf", [
        ("Y", -3), ("C", True), ("I", -123456), ("F", 1.5), ("D", -2.25), ("L", 2 ** 40),
        ("S", "名前\x00\x01Model"), ("R", b"\x00\x01raw"),
        ("f", np.array([1, 2, 3], np.float32)), ("d", big), ("l", np.arange(5, dtype=np.int64)),
        ("i", np.arange(200, dtype=np.int32)), ("b", np.array([True, False, True])),
    ])
    empty_with_sentinel = fb.FbxNode("EmptySentinel", [("I", 1)], sentinel=True)
    empty_without = fb.FbxNode("EmptyNoSentinel", [], sentinel=False)
    mid = fb.FbxNode("Middle", [("S", "x")], children=[leaf, empty_with_sentinel, empty_without])
    doc.nodes = [fb.FbxNode("Top", [], children=[mid]), fb.FbxNode("Second", [("I", 7)])]
    return doc


def _tree_equal(tc, a: fb.FbxNode, b: fb.FbxNode):
    tc.assertEqual(a.name, b.name)
    tc.assertEqual(a.typecodes(), b.typecodes())
    for (t1, v1), (t2, v2) in zip(a.props, b.props):
        if isinstance(v1, np.ndarray):
            np.testing.assert_array_equal(v1, v2)
        else:
            tc.assertEqual(v1, v2)
    tc.assertEqual(len(a.children), len(b.children))
    for x, y in zip(a.children, b.children):
        _tree_equal(tc, x, y)


class TestSynthetic(unittest.TestCase):
    def test_t03_versions(self):
        for ver in (7400, 7500):
            with self.subTest(version=ver):
                doc = _synthetic(ver)
                data = fb.to_bytes(doc)
                doc2 = fb.read_bytes(data)
                self.assertEqual(doc2.version, ver)
                self.assertEqual(doc2.foot_style, "standard")
                for a, b in zip(doc.nodes, doc2.nodes):
                    _tree_equal(self, a, b)
                empty = doc2.nodes[0].children[0].children
                self.assertTrue(empty[1].sentinel)
                self.assertFalse(empty[2].sentinel)
                self.assertEqual(fb.to_bytes(doc2), data)

    def test_ascii_rejected(self):
        from motionedit.core.errors import UnsupportedFormatError
        with self.assertRaises(UnsupportedFormatError):
            fb.read_bytes(b"; FBX 7.4.0 project file\nFBXHeaderExtension:  {\n}\n")


class TestFooter(unittest.TestCase):
    @need(JUMP_ATTACK, GUARD1, WALK, RIGHT, MB)
    def test_t04_styles(self):
        expected = {JUMP_ATTACK: "rgbmocap", GUARD1: "rgbmocap", WALK: "rgbmocap", RIGHT: "rgbmocap",
                    MB: "standard"}
        for p, style in expected.items():
            with self.subTest(file=os.path.basename(p)):
                doc = fb.read(p)
                self.assertEqual(doc.foot_style, style)
                # カット後も同じ様式で書かれ、読み直して同じ様式と判定される
                c = load_clip(p)
                out = build_document(cut(c, 1, c.n_frames - 2))
                data = fb.to_bytes(out)
                self.assertEqual(fb.read_bytes(data, p).foot_style, style)


if __name__ == "__main__":
    unittest.main()
